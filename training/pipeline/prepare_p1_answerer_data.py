#!/usr/bin/env python3
"""
Phase 6-P1 Stage 1 Data Prep:
Build Real-Pipeline-Aligned & GPU-Batched Answerer v2 SFT Dataset.

Key improvements over Phase 4:
  1. Uses GPU-batched BM25 + Ruri/BGE Dense + fine-tuned Ruri/BGE Reranker (w_ruri=0.80)
     across BOTH Pass-1 (question) and Pass-2 (hop2_question) so training contexts match
     the actual P0+P2 retrieval distribution.
  2. GDN-aligned ordering (`ascending` / `hop_tail_adjacent`) mixed with light diversity
     so Qwen3.5-0.8B reads the primary evidence right before `\n\n質問:`.
  3. Target Relabeling (~10%): when `primary_chunk_id` is omitted (including partial-evidence
     2-hop cases where only hop-1 is present), supervises
     `{"answer":"資料からは特定できません","chunk_id":null}`.
  4. Optional `--extra_qa_jsonl` support for corpus-filtered JEMHopQA / NIILC / JSQuAD mixing.

Compliance (Rule 6.2): Never prints or logs raw QA text.
"""

import argparse
from collections import Counter, defaultdict
import gc
import json
import os
import random
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
FALLBACK_DRIVE_DIR = "/content/drive/MyDrive/5_大規模言語モデル2026/2"
for _p in (SCRIPT_DIR, FALLBACK_DRIVE_DIR):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

from benchmark_rag_retrieval import (
    BM25Searcher,
    ChunkStore,
    EMBED_CONFIGS,
    EMB_INDICES,
    HF_REPO,
    HF_REVISION,
    RERANKER_CONFIGS,
    free_gpu,
    rrf_fuse,
    search_dense_index,
)
from prepare_phase4_reader_sft_data import answer_prompt


_P1_SUDACHI = None


def _sudachi_tok(text: str) -> List[str]:
    global _P1_SUDACHI
    from sudachipy import Dictionary, Tokenizer
    if _P1_SUDACHI is None:
        _P1_SUDACHI = Dictionary().create()
    return [
        m.dictionary_form()
        for m in _P1_SUDACHI.tokenize(text, Tokenizer.SplitMode.C)
        if m.part_of_speech()[0] not in {"空白", "補助記号"}
    ]


def _pick_dtype(torch_mod: Any) -> Any:
    if not torch_mod.cuda.is_available():
        return torch_mod.float32
    major, _ = torch_mod.cuda.get_device_capability(0)
    return torch_mod.bfloat16 if major >= 8 else torch_mod.float16


def run_bm25_gpu_batch(
    bm25: Any,
    queries: Sequence[str],
    k: int = 30,
    batch_size: int = 512,
    log_interval: int = 5000,
) -> Dict[str, List[Tuple[int, float]]]:
    """GPU sparse-matrix BM25 batch search using an on-device query buffer (zero dense PCIe transfer)."""
    if not queries:
        return {}
    out: Dict[str, List[Tuple[int, float]]] = {}
    try:
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA not available")

        t0 = time.time()
        n_docs = int(bm25.n)
        n_vocab = int(getattr(bm25, "n_vocab", len(bm25.indptr) - 1))
        term = getattr(bm25, "_term", None)
        if term is None:
            df = np.diff(bm25.indptr)
            term = np.repeat(np.arange(len(df), dtype=np.int32), df)

        torch.cuda.reset_peak_memory_stats()
        print(f"  [BM25-GPU] Building transposed CSR on GPU ({n_docs:,} x {n_vocab:,})...", flush=True)
        row_gpu = torch.from_numpy(bm25.indices.astype(np.int64)).to("cuda")
        col_gpu = torch.from_numpy(term.astype(np.int64)).to("cuda")
        val_gpu = torch.from_numpy(bm25.weights).to("cuda")
        coo_gpu = torch.sparse_coo_tensor(
            torch.stack([row_gpu, col_gpu]), val_gpu, size=(n_docs, n_vocab), device="cuda"
        ).coalesce()
        csr_gpu = coo_gpu.to_sparse_csr()
        del row_gpu, col_gpu, val_gpu, coo_gpu
        print(
            f"  [BM25-GPU] CSR ready ({time.time() - t0:.1f}s, VRAM={torch.cuda.memory_allocated() / 1e9:.1f}G). "
            f"Searching {len(queries):,} queries (batch={batch_size})...",
            flush=True,
        )

        total = len(queries)
        top_k = min(k, n_docs)
        q_gpu_full = torch.zeros((n_vocab, min(batch_size, total)), dtype=torch.float32, device="cuda")
        next_log = log_interval
        for start in range(0, total, batch_size):
            bq = queries[start:start + batch_size]
            b_len = len(bq)
            q_buf = q_gpu_full[:, :b_len]
            q_buf.zero_()
            nz_rows: List[int] = []
            nz_cols: List[int] = []
            has_terms: List[bool] = []
            for bi, q in enumerate(bq):
                terms = list(dict.fromkeys(bm25.vocab[t] for t in _sudachi_tok(q) if t in bm25.vocab))
                has_terms.append(bool(terms))
                if terms:
                    nz_rows.extend(terms)
                    nz_cols.extend([bi] * len(terms))
            if nz_rows:
                r_t = torch.tensor(nz_rows, dtype=torch.long, device="cuda")
                c_t = torch.tensor(nz_cols, dtype=torch.long, device="cuda")
                q_buf[r_t, c_t] = 1.0
                del r_t, c_t

            scores = torch.sparse.mm(csr_gpu, q_buf).T
            vals, idxs = torch.topk(scores, k=top_k, dim=1)
            vals_cpu = vals.cpu().tolist()
            idxs_cpu = idxs.cpu().tolist()
            for bi, q in enumerate(bq):
                if not has_terms[bi]:
                    out[q] = []
                else:
                    out[q] = [(int(d), float(v)) for d, v in zip(idxs_cpu[bi], vals_cpu[bi]) if v > 0.0]

            done = min(start + b_len, total)
            if done >= next_log or done == total:
                alloc_gb = torch.cuda.memory_allocated() / 1e9
                peak_gb = torch.cuda.max_memory_allocated() / 1e9
                print(
                    f"  [BM25-GPU] {done:,}/{total:,} ({time.time() - t0:.1f}s, VRAM={alloc_gb:.1f}G/peak={peak_gb:.1f}G)",
                    flush=True,
                )
                while next_log <= done:
                    next_log += log_interval

        del csr_gpu, q_gpu_full, scores, vals, idxs
        free_gpu()
        return out
    except Exception as exc:
        print(f"  [BM25] GPU batch fallback to CPU ({exc})", flush=True)
        t0 = time.time()
        for idx_q, q in enumerate(queries, 1):
            out[q] = bm25.search(q, k=k)
            if idx_q % log_interval == 0 or idx_q == len(queries):
                print(f"  [BM25-CPU] {idx_q:,}/{len(queries):,} ({time.time() - t0:.1f}s)", flush=True)
        return out


class _PairDataset:
    def __init__(self, queries: Sequence[str], passages: Sequence[str]) -> None:
        self.queries = queries
        self.passages = passages

    def __len__(self) -> int:
        return len(self.passages)

    def __getitem__(self, idx: int) -> Tuple[str, str]:
        return self.queries[idx], self.passages[idx]


class _RerankCollator:
    def __init__(self, tokenizer: Any, max_length: int) -> None:
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __call__(self, batch_pairs: Sequence[Tuple[str, str]]) -> Dict[str, Any]:
        bq, bp = zip(*batch_pairs)
        return dict(self.tokenizer(
            list(bq),
            list(bp),
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        ))


def score_reranker_pairs_gpu_fast(
    spec: Dict[str, Any],
    queries: Sequence[str],
    passages: Sequence[str],
    batch_size: Optional[int] = None,
    num_workers: int = 4,
    log_interval: int = 100000,
    label: str = "Reranker",
) -> List[float]:
    """Score (query, passage) pairs with SDPA, parallel DataLoader tokenization prefetch, and VRAM logs."""
    import torch
    from torch.utils.data import DataLoader
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    if not passages:
        return []

    total = len(passages)
    bs = batch_size or spec.get("batch_size", 512)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = _pick_dtype(torch)
    fp32 = dtype == torch.float32

    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    kw = {"revision": spec.get("revision")} if spec.get("revision") else {}
    tokenizer = AutoTokenizer.from_pretrained(spec["model"], **kw)
    try:
        model = AutoModelForSequenceClassification.from_pretrained(
            spec["model"], dtype=dtype, attn_implementation="sdpa", **kw
        ).to(device).eval()
    except Exception:
        model = AutoModelForSequenceClassification.from_pretrained(
            spec["model"], dtype=dtype, **kw
        ).to(device).eval()

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    order = sorted(range(total), key=lambda idx: len(passages[idx]) + len(queries[idx]))
    sorted_q = [queries[idx] for idx in order]
    sorted_p = [passages[idx] for idx in order]
    ds = _PairDataset(sorted_q, sorted_p)
    collator = _RerankCollator(tokenizer, spec["max_length"])

    use_workers = num_workers if (device == "cuda" and total >= bs * 2 and os.name != "nt") else 0
    try:
        loader = DataLoader(
            ds,
            batch_size=bs,
            shuffle=False,
            num_workers=use_workers,
            pin_memory=(device == "cuda"),
            prefetch_factor=2 if use_workers > 0 else None,
            collate_fn=collator,
        )
    except Exception:
        loader = DataLoader(ds, batch_size=bs, shuffle=False, num_workers=0, collate_fn=collator)

    print(
        f"  [{label}] Scoring {total:,} pairs (batch={bs}, workers={use_workers}, dtype={dtype}, sdpa=on)...",
        flush=True,
    )
    sorted_scores: List[float] = []
    t_start = time.time()
    next_log = log_interval if log_interval > 0 else total + 1
    done = 0

    with torch.inference_mode():
        for tok in loader:
            tok_dev = {k: v.to(device, non_blocking=(device == "cuda")) for k, v in tok.items()}
            logits = model(**tok_dev).logits.float()
            if not torch.isfinite(logits).all() and not fp32:
                model.float()
                fp32 = True
                logits = model(**tok_dev).logits.float()
            col = logits[:, 0] if logits.shape[-1] == 1 else logits[:, -1]
            sorted_scores.extend(col.cpu().tolist())
            done += col.shape[0]
            if done >= next_log or done == total:
                elapsed = time.time() - t_start
                eta = elapsed * (total - done) / max(done, 1)
                if device == "cuda":
                    alloc_gb = torch.cuda.memory_allocated() / 1e9
                    peak_gb = torch.cuda.max_memory_allocated() / 1e9
                    vram_str = f", VRAM={alloc_gb:.1f}G/peak={peak_gb:.1f}G"
                else:
                    vram_str = ""
                print(
                    f"  [{label}] {done:,}/{total:,} ({elapsed:.1f}s, ETA {eta:.0f}s{vram_str})",
                    flush=True,
                )
                while next_log <= done:
                    next_log += log_interval

    del model, tokenizer, loader
    free_gpu()

    scores = [0.0] * total
    for orig_idx, sc in zip(order, sorted_scores):
        scores[orig_idx] = sc
    return scores


def zscore_scores(score_map: Dict[int, float]) -> Dict[int, float]:
    if not score_map:
        return {}
    vals = np.array(list(score_map.values()), dtype=np.float64)
    mu = float(vals.mean())
    sd = float(vals.std())
    if sd < 1e-6:
        return {k: 0.0 for k in score_map}
    return {k: (v - mu) / sd for k, v in score_map.items()}


def select_p1_pool(items: Sequence[Dict[str, Any]], max_items: int = 24000, seed: int = 42) -> List[Dict[str, Any]]:
    rng = random.Random(seed)
    by_type: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for it in items:
        by_type[it.get("q_type", "single_hop")].append(it)
    for lst in by_type.values():
        rng.shuffle(lst)

    # Prioritize hard 2-hop & comparison types, then fill remaining quota with single_hop
    quotas = {
        "bridge_strict": len(by_type.get("bridge_strict", [])),
        "bridge_relational": len(by_type.get("bridge_relational", [])),
        "comparison_same_pred": len(by_type.get("comparison_same_pred", [])),
        "comparison_cross_date": min(len(by_type.get("comparison_cross_date", [])), 5000),
        "bridge_normal": min(len(by_type.get("bridge_normal", [])), 5000),
    }
    selected: List[Dict[str, Any]] = []
    for qt, cap in quotas.items():
        selected.extend(by_type.get(qt, [])[:cap])

    rem = max(0, max_items - len(selected))
    if rem > 0:
        selected.extend(by_type.get("single_hop", [])[:rem])

    if len(selected) > max_items:
        rng.shuffle(selected)
        selected = selected[:max_items]
    rng.shuffle(selected)
    return selected


def order_contexts_p1(
    ranked_cids: List[int],
    p1_top_cid: Optional[int],
    p2_top_cid: Optional[int],
    rng: random.Random,
) -> List[int]:
    """Order K chunks matching P0 GDN inference (`ascending` dominant + light robustness mix)."""
    r = rng.random()
    if r < 0.70:
        # Ascending: lowest score first, highest score right before question
        return list(reversed(ranked_cids))
    if r < 0.85 and p1_top_cid in ranked_cids and p2_top_cid in ranked_cids and p1_top_cid != p2_top_cid:
        # Hop-tail adjacent: distractors first, then [p1_top, p2_top] at tail
        rest = [c for c in ranked_cids if c not in (p1_top_cid, p2_top_cid)]
        return list(reversed(rest)) + [p1_top_cid, p2_top_cid]
    shuffled = list(ranked_cids)
    rng.shuffle(shuffled)
    return shuffled


def build_p1_sft_records(
    selected_items: Sequence[Dict[str, Any]],
    p1_scores_by_qid: Dict[str, Dict[int, float]],
    p2_scores_by_qid: Dict[str, Dict[int, float]],
    chunk_map: Dict[int, Dict[str, Any]],
    neg_ratio: float = 0.10,
    seed: int = 42,
) -> Tuple[List[Dict[str, Any]], Counter]:
    rng = random.Random(seed)
    records: List[Dict[str, Any]] = []
    stats = Counter()

    for it in selected_items:
        qid = it["q_id"]
        qt = it.get("q_type", "single_hop")
        q = it["question"]
        ans = (it.get("answer") or "").strip()
        if not ans:
            continue

        supp = [int(c) for c in it.get("supporting_chunk_ids", []) if int(c) in chunk_map]
        if it.get("primary_chunk_id") is None:
            continue
        prim = int(it["primary_chunk_id"])
        if prim not in chunk_map or prim not in supp:
            continue

        s1 = p1_scores_by_qid.get(qid, {})
        s2 = p2_scores_by_qid.get(qid, {})
        all_cands = set(s1) | set(s2)
        combined = {c: max(s1.get(c, -9.0), s2.get(c, -9.0)) for c in all_cands if c in chunk_map}
        ranked_all = sorted(combined, key=lambda c: (-combined[c], c))

        k_ctx = rng.choice([4, 5, 5, 5, 7]) if qt == "single_hop" else rng.choice([5, 5, 6, 7])
        supp_set = set(supp)
        pool_neg = [c for c in ranked_all if c not in supp_set]

        # Target Relabeling (~10%): either omit all gold chunks, or for 2-hop keep hop-1 only (omit primary_chunk_id)
        make_unans = (rng.random() < neg_ratio) and (len(pool_neg) >= k_ctx)
        if make_unans:
            if len(supp) >= 2 and rng.random() < 0.6:
                non_prim = [c for c in supp if c != prim][:1]
                chosen_ranked = (non_prim + pool_neg)[:k_ctx]
                stats["unans_partial_missing_prim"] += 1
            else:
                chosen_ranked = pool_neg[:k_ctx]
                stats["unans_all_missing"] += 1
            chosen_ranked.sort(key=lambda c: (-combined.get(c, -9.0), c))
            ordered_cids = order_contexts_p1(chosen_ranked, None, None, rng)
            target_obj = {"answer": "資料からは特定できません", "chunk_id": None}
            is_unans = 1
        else:
            # Keep natural retrieved ranking while guaranteeing all gold supporting chunks are included
            top_natural = ranked_all[:k_ctx]
            missing_gold = [c for c in supp if c not in top_natural]
            if missing_gold:
                kept = [c for c in top_natural if c not in supp_set][: max(0, k_ctx - len(supp))]
                merged = list(dict.fromkeys(supp + kept))
            else:
                merged = top_natural
            merged.sort(key=lambda c: (-combined.get(c, -9.0), c))
            p1_top = max(merged, key=lambda c: s1.get(c, -9.0)) if merged else None
            p2_top = max(merged, key=lambda c: s2.get(c, -9.0)) if (merged and s2) else None
            ordered_cids = order_contexts_p1(merged, p1_top, p2_top, rng)
            target_obj = {"answer": ans, "chunk_id": prim}
            is_unans = 0
            stats[f"pos_{qt}"] += 1

        contexts = [chunk_map[c] for c in ordered_cids if c in chunk_map]
        if not contexts:
            continue

        records.append({
            "q_id": qid,
            "q_type": qt,
            "supporting_titles": it.get("supporting_titles", []),
            "n_contexts": len(contexts),
            "is_unanswerable": is_unans,
            "primary_chunk_id": None if is_unans else prim,
            "prompt": answer_prompt(q, contexts),
            "target": json.dumps(target_obj, ensure_ascii=False, separators=(",", ":")),
        })

    return records, stats


def split_disjoint_by_title(
    records: List[Dict[str, Any]],
    val_ratio: float = 0.05,
    max_val: int = 1000,
    seed: int = 42,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    rng = random.Random(seed)
    titles = sorted({t for r in records for t in r.get("supporting_titles", []) if t})
    rng.shuffle(titles)
    val_titles = set(titles[: max(1, int(len(titles) * val_ratio))])

    val_recs, train_recs = [], []
    for r in records:
        rt = set(r.get("supporting_titles", []))
        if rt and (rt & val_titles) and len(val_recs) < max_val:
            val_recs.append(r)
        else:
            train_recs.append(r)

    used_val_titles = {t for r in val_recs for t in r.get("supporting_titles", []) if t}
    train_recs = [r for r in train_recs if not (set(r.get("supporting_titles", [])) & used_val_titles)]
    rng.shuffle(train_recs)
    rng.shuffle(val_recs)
    return train_recs, val_recs


def run_self_test() -> None:
    mock_chunks = {
        i: {"chunk_id": i, "title": f"記事{i}", "text": f"本文{i}です。"}
        for i in range(1, 20)
    }
    items = [
        {"q_id": "q1", "q_type": "single_hop", "question": "Q1?", "answer": "A1", "supporting_chunk_ids": [1], "primary_chunk_id": 1, "supporting_titles": ["記事1"]},
        {"q_id": "q2", "q_type": "bridge_strict", "question": "Q2?", "answer": "A2", "supporting_chunk_ids": [2, 3], "primary_chunk_id": 3, "supporting_titles": ["記事2", "記事3"]},
    ]
    p1 = {"q1": {i: float(20 - i) for i in range(1, 15)}, "q2": {i: float(20 - i) for i in range(1, 15)}}
    p2 = {"q2": {3: 5.0, 5: 2.0, 6: 1.0}}
    recs_pos, st_pos = build_p1_sft_records(items, p1, p2, mock_chunks, neg_ratio=0.0, seed=42)
    assert len(recs_pos) == 2
    assert json.loads(recs_pos[1]["target"]) == {"answer": "A2", "chunk_id": 3}

    recs_neg, st_neg = build_p1_sft_records(items, p1, p2, mock_chunks, neg_ratio=1.0, seed=42)
    assert len(recs_neg) == 2
    assert all(json.loads(r["target"]) == {"answer": "資料からは特定できません", "chunk_id": None} for r in recs_neg)
    print(f"P1_DATA_PREP_SELF_TEST_PASSED (pos={dict(st_pos)}, neg={dict(st_neg)})", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 6-P1: GPU-Batched Real-Pipeline Answerer SFT Data Prep")
    parser.add_argument("--pool_path", required=False, default="")
    parser.add_argument("--extra_qa_jsonl", default="", help="Optional corpus-filtered external QA jsonl")
    parser.add_argument("--ruri_reranker_path", required=False, default="", help="Fine-tuned best_ruri_reranker path")
    parser.add_argument("--ruri_weight", type=float, default=0.80)
    parser.add_argument("--out_dir", default="p1_answerer_data")
    parser.add_argument("--local_data", default="/content/rag_data")
    parser.add_argument("--max_items", type=int, default=24000)
    parser.add_argument("--neg_ratio", type=float, default=0.10)
    parser.add_argument("--top_k_rerank", type=int, default=20)
    parser.add_argument("--embed_batch_size", type=int, default=256)
    parser.add_argument("--rerank_batch_size", type=int, default=1024)
    parser.add_argument("--download_if_missing", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--self_test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        run_self_test()
        return

    if not args.pool_path or not os.path.isfile(args.pool_path):
        raise FileNotFoundError(f"--pool_path not found: {args.pool_path}")

    if args.ruri_reranker_path:
        RERANKER_CONFIGS["ruri"] = {
            **RERANKER_CONFIGS["ruri"],
            "model": args.ruri_reranker_path,
            "revision": None,
        }
        print(f"[Config] Using fine-tuned Ruri reranker: {args.ruri_reranker_path}", flush=True)

    os.makedirs(args.out_dir, exist_ok=True)
    t0 = time.time()

    pool_items: List[Dict[str, Any]] = []
    with open(args.pool_path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                pool_items.append(json.loads(line))
    if args.extra_qa_jsonl and os.path.isfile(args.extra_qa_jsonl):
        with open(args.extra_qa_jsonl, encoding="utf-8") as f:
            extra = [json.loads(line) for line in f if line.strip()]
        print(f"[PrepP1] Loaded {len(extra):,} extra QA records from {args.extra_qa_jsonl}", flush=True)
        pool_items.extend(extra)

    selected = select_p1_pool(pool_items, max_items=args.max_items, seed=args.seed)
    print(f"[PrepP1] Selected {len(selected):,} items: {dict(Counter(x.get('q_type') for x in selected))}", flush=True)

    chunks_dir = os.path.join(args.local_data, "data", "chunks")
    index_root = os.path.join(args.local_data, "index")
    selected_indices = ["bm25-sudachi-c", EMB_INDICES["ruri"], EMB_INDICES["bge"]]
    missing = (
        not os.path.isdir(chunks_dir)
        or not any(f.startswith("chunks-") and f.endswith(".jsonl") for f in os.listdir(chunks_dir))
        or not os.path.isfile(os.path.join(index_root, "chunk_offsets.npy"))
        or any(not os.path.isfile(os.path.join(index_root, s, "index_config.json")) for s in selected_indices)
    )
    if missing:
        if not args.download_if_missing:
            raise FileNotFoundError(f"Missing chunks/indices under {args.local_data}. Pass --download_if_missing.")
        from huggingface_hub import get_token, snapshot_download
        token = os.environ.get("HF_READ_TOKEN") or os.environ.get("HF_TOKEN") or get_token()
        snapshot_download(
            repo_id=HF_REPO, repo_type="dataset", revision=HF_REVISION, local_dir=args.local_data,
            allow_patterns=["data/chunks/chunks-*.jsonl", "index/chunk_offsets.npy"] + [f"index/{s}/*" for s in selected_indices],
            token=token,
        )

    # Collect Pass-1 queries and Pass-2 hop2_question queries
    q1_unique = list(dict.fromkeys(it["question"] for it in selected))
    q2_unique = list(dict.fromkeys(it["hop2_question"] for it in selected if it.get("hop2_question")))
    all_queries = list(dict.fromkeys(q1_unique + q2_unique))
    print(f"[PrepP1] Unique queries: Q1={len(q1_unique):,}, Q2={len(q2_unique):,}, Union={len(all_queries):,}", flush=True)

    bm25 = BM25Searcher(os.path.join(index_root, "bm25-sudachi-c"))
    bm25_res = run_bm25_gpu_batch(bm25, all_queries, k=30, batch_size=512)
    del bm25
    gc.collect()

    dense_res = {}
    for dname in ("ruri", "bge"):
        dense_res[dname] = search_dense_index(
            os.path.join(index_root, EMB_INDICES[dname]),
            EMBED_CONFIGS[dname],
            all_queries,
            top_k=30,
            embed_bs=args.embed_batch_size,
            query_bs=2048,
            name=f"p1prep_{dname}",
        )

    # Build RRF candidates per (pass, qid)
    p1_cands: Dict[str, List[int]] = {}
    p2_cands: Dict[str, List[int]] = {}
    needed_cids = set()
    for it in selected:
        qid = it["q_id"]
        q1 = it["question"]
        supp = [int(c) for c in it.get("supporting_chunk_ids", [])]
        needed_cids.update(supp)

        f1 = rrf_fuse({
            "bm25": bm25_res.get(q1, []),
            "ruri": dense_res["ruri"].get(q1, []),
            "bge": dense_res["bge"].get(q1, []),
        }, k=60)
        c1 = [int(c) for c, _ in f1[:args.top_k_rerank]]
        for c in supp:
            if c not in c1:
                c1.append(c)
        p1_cands[qid] = c1
        needed_cids.update(c1)

        q2 = it.get("hop2_question")
        if q2:
            f2 = rrf_fuse({
                "bm25": bm25_res.get(q2, []),
                "ruri": dense_res["ruri"].get(q2, []),
                "bge": dense_res["bge"].get(q2, []),
            }, k=60)
            c2 = [int(c) for c, _ in f2[:args.top_k_rerank]]
            for c in supp:
                if c not in c2:
                    c2.append(c)
            p2_cands[qid] = c2
            needed_cids.update(c2)

    print(f"[PrepP1] Fetching {len(needed_cids):,} candidate chunks...", flush=True)
    cs = ChunkStore(chunks_dir, index_root)
    chunk_map = {int(c["chunk_id"]): c for c in cs.get_chunks(sorted(needed_cids))}
    cs.close()

    # Flatten all (pass, qid, query, cid) for GPU full-batch reranking
    flat_meta: List[Tuple[str, str, int]] = []
    flat_queries: List[str] = []
    flat_passages: List[str] = []
    for it in selected:
        qid, q1 = it["q_id"], it["question"]
        for c in p1_cands[qid]:
            if c in chunk_map:
                flat_meta.append(("p1", qid, c))
                flat_queries.append(q1)
                flat_passages.append(chunk_map[c]["title"] + "\n" + chunk_map[c]["text"])
        q2 = it.get("hop2_question")
        if q2 and qid in p2_cands:
            for c in p2_cands[qid]:
                if c in chunk_map:
                    flat_meta.append(("p2", qid, c))
                    flat_queries.append(q2)
                    flat_passages.append(chunk_map[c]["title"] + "\n" + chunk_map[c]["text"])

    print(f"[PrepP1] GPU batch reranking {len(flat_queries):,} pairs (batch={args.rerank_batch_size})...", flush=True)
    raw_by_model = {}
    for rname in ("ruri", "bge"):
        tr = time.time()
        raw_by_model[rname] = score_reranker_pairs_gpu_fast(
            RERANKER_CONFIGS[rname],
            flat_queries,
            flat_passages,
            batch_size=args.rerank_batch_size,
            num_workers=4,
            log_interval=100000,
            label=f"Rerank:{rname}",
        )
        print(f"  [Rerank:{rname}] Done in {time.time() - tr:.1f}s", flush=True)

    # Aggregate Z-normalized weighted scores (w_ruri * z(Ruri) + (1-w_ruri) * z(BGE))
    p1_ruri_map: Dict[str, Dict[int, float]] = defaultdict(dict)
    p1_bge_map: Dict[str, Dict[int, float]] = defaultdict(dict)
    p2_ruri_map: Dict[str, Dict[int, float]] = defaultdict(dict)
    p2_bge_map: Dict[str, Dict[int, float]] = defaultdict(dict)
    for (pass_tag, qid, cid), sr, sb in zip(flat_meta, raw_by_model["ruri"], raw_by_model["bge"]):
        if pass_tag == "p1":
            p1_ruri_map[qid][cid] = sr
            p1_bge_map[qid][cid] = sb
        else:
            p2_ruri_map[qid][cid] = sr
            p2_bge_map[qid][cid] = sb

    w_r = float(args.ruri_weight)
    w_b = 1.0 - w_r
    p1_scores_by_qid: Dict[str, Dict[int, float]] = {}
    p2_scores_by_qid: Dict[str, Dict[int, float]] = {}
    for it in selected:
        qid = it["q_id"]
        rz1 = zscore_scores(p1_ruri_map.get(qid, {}))
        bz1 = zscore_scores(p1_bge_map.get(qid, {}))
        p1_scores_by_qid[qid] = {c: w_r * rz1.get(c, 0.0) + w_b * bz1.get(c, 0.0) for c in rz1}
        if qid in p2_ruri_map:
            rz2 = zscore_scores(p2_ruri_map[qid])
            bz2 = zscore_scores(p2_bge_map[qid])
            p2_scores_by_qid[qid] = {c: w_r * rz2.get(c, 0.0) + w_b * bz2.get(c, 0.0) for c in rz2}

    records, stats = build_p1_sft_records(
        selected, p1_scores_by_qid, p2_scores_by_qid, chunk_map, neg_ratio=args.neg_ratio, seed=args.seed
    )
    train_recs, val_recs = split_disjoint_by_title(records, val_ratio=0.05, max_val=1000, seed=args.seed)

    train_out = os.path.join(args.out_dir, "p1_answerer_train.jsonl")
    val_out = os.path.join(args.out_dir, "p1_answerer_val.jsonl")
    for p, rows in ((train_out, train_recs), (val_out, val_recs)):
        with open(p, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    summary = {
        "train_count": len(train_recs),
        "val_count": len(val_recs),
        "ruri_weight": w_r,
        "build_stats": dict(stats),
        "train_by_type": dict(Counter(r["q_type"] for r in train_recs)),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    with open(os.path.join(args.out_dir, "p1_data_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"[Done] Saved P1 Answerer SFT data to {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
