#!/usr/bin/env python3
"""
Phase 6-P3 Data Prep & Shared Verifier:
  1. Reproduces Pass-1 (GPU BM25 + Ruri/BGE Dense + fine-tuned Ruri/BGE Reranker w=0.80)
     and builds Top-4 (title_cap=2) Q2 prompts matching `phase2b_twopass_eval.py`.
  2. Applies Top-4 coverage rules: drops any@4==0 and 5-7 gray-zone items so `covered`
     and `missing_cids` are 100% consistent with what the Q2 generator actually sees.
  3. Runs vLLM pre-rollout (G=6, T=0.7, max_tokens=48) + `PersistentBM25GpuVerifier`
     to select high-variance questions (max_keep=2400, single_hop capped <=20%) and
     title-disjoint Val (200 items balanced across covered=True/False).

Compliance (Rule 6.2): Never prints or logs raw QA text.
"""

import argparse
from collections import Counter, defaultdict
import gc
import json
import os
import random
import re
import sys
import time
import unicodedata
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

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
from prepare_p1_answerer_data import (
    _sudachi_tok,
    run_bm25_gpu_batch,
    score_reranker_pairs_gpu_fast,
    zscore_scores,
)
from prepare_phase2b_q2_sft_data import format_q2_sft_prompt


def _norm_q_text(s: str) -> str:
    t = unicodedata.normalize("NFKC", str(s or "")).strip().lower()
    t = re.sub(r"[\s\u3000]+", "", t)
    return re.sub(r"[。、．，,\.！？!?\(\)（）「」『』\[\]【】\"'`]+", "", t)


def _char_bigrams(s: str) -> Set[str]:
    t = _norm_q_text(s)
    if len(t) < 2:
        return {t} if t else set()
    return {t[i:i + 2] for i in range(len(t) - 1)}


def clean_and_validate_q2_output(raw_text: str) -> Tuple[str, bool, bool]:
    """
    Validate raw Q2 generator output before normalizing.
    Returns (cleaned_text, is_none, format_ok).
    """
    s = (raw_text or "").strip()
    if not s:
        return "", False, False
    # Multi-line explanations or overly long outputs violate format
    lines = [ln.strip() for ln in s.splitlines() if ln.strip()]
    if len(lines) != 1:
        return lines[0] if lines else "", False, False
    line = lines[0]
    if len(line) > 40 or any(ch in line for ch in ('"', "'", "{", "}", "「", "」")):
        return line, False, False
    up = line.upper()
    if up == "NONE" or up.startswith("NONE ") or ("不要" in line and len(line) <= 8):
        return "NONE", True, True
    return line, False, True


class PersistentBM25GpuVerifier:
    """Keeps BM25 transposed CSR resident on GPU for sub-millisecond batch Top-20 scoring."""

    def __init__(self, index_dir: str, k1: float = 1.2, b: float = 0.75, max_batch: int = 512) -> None:
        import torch
        self.bm25 = BM25Searcher(index_dir, k1=k1, b=b)
        self.n_docs = int(self.bm25.n)
        self.n_vocab = int(getattr(self.bm25, "n_vocab", len(self.bm25.indptr) - 1))
        self.max_batch = max_batch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.csr_gpu = None
        self.q_gpu_full = None

        if self.device == "cuda":
            t0 = time.time()
            term = getattr(self.bm25, "_term", None)
            if term is None:
                df = np.diff(self.bm25.indptr)
                term = np.repeat(np.arange(len(df), dtype=np.int32), df)
            row_gpu = torch.from_numpy(self.bm25.indices.astype(np.int64)).to("cuda")
            col_gpu = torch.from_numpy(term.astype(np.int64)).to("cuda")
            val_gpu = torch.from_numpy(self.bm25.weights).to("cuda")
            coo_gpu = torch.sparse_coo_tensor(
                torch.stack([row_gpu, col_gpu]), val_gpu, size=(self.n_docs, self.n_vocab), device="cuda"
            ).coalesce()
            self.csr_gpu = coo_gpu.to_sparse_csr()
            del row_gpu, col_gpu, val_gpu, coo_gpu
            self.q_gpu_full = torch.zeros((self.n_vocab, max_batch), dtype=torch.float32, device="cuda")
            print(
                f"  [BM25-Verifier] Resident CSR ({self.n_docs:,}x{self.n_vocab:,}) ready in {time.time() - t0:.1f}s "
                f"(VRAM={torch.cuda.memory_allocated() / 1e9:.1f}G)",
                flush=True,
            )

    def search_batch_cids(self, queries: Sequence[str], top_k: int = 20) -> List[List[int]]:
        if not queries:
            return []
        if self.csr_gpu is None:
            return [[cid for cid, _ in self.bm25.search(q, k=top_k)] for q in queries]

        import torch
        out: List[List[int]] = []
        k_eff = min(top_k, self.n_docs)
        with torch.no_grad():
            for start in range(0, len(queries), self.max_batch):
                bq = queries[start:start + self.max_batch]
                b_len = len(bq)
                q_buf = self.q_gpu_full[:, :b_len]
                q_buf.zero_()
                nz_rows, nz_cols, has_terms = [], [], []
                for bi, q in enumerate(bq):
                    terms = list(dict.fromkeys(self.bm25.vocab[t] for t in _sudachi_tok(q) if t in self.bm25.vocab))
                    has_terms.append(bool(terms))
                    if terms:
                        nz_rows.extend(terms)
                        nz_cols.extend([bi] * len(terms))
                if nz_rows:
                    r_t = torch.tensor(nz_rows, dtype=torch.long, device="cuda")
                    c_t = torch.tensor(nz_cols, dtype=torch.long, device="cuda")
                    q_buf[r_t, c_t] = 1.0
                    del r_t, c_t
                scores = torch.sparse.mm(self.csr_gpu, q_buf).T
                vals, idxs = torch.topk(scores, k=k_eff, dim=1)
                vals_cpu = vals.cpu().tolist()
                idxs_cpu = idxs.cpu().tolist()
                for bi in range(b_len):
                    if not has_terms[bi]:
                        out.append([])
                    else:
                        out.append([int(d) for d, v in zip(idxs_cpu[bi], vals_cpu[bi]) if v > 0.0])
                del scores, vals, idxs
        return out

    def close(self) -> None:
        self.csr_gpu = None
        self.q_gpu_full = None
        self.bm25 = None
        free_gpu()


def compute_q2_grpo_reward(
    raw_output: str,
    q1: str,
    covered: bool,
    missing_cids: Sequence[int],
    retrieved_cids: Optional[Sequence[int]] = None,
) -> Dict[str, Any]:
    """
    Verified reward in [-0.35, +1.00] shared between Step 1 pre-filtering and Step 2 GRPO:
      1. Format error (empty, multiline, >40 chars, quotes/braces): -0.30
      2. Q1 echo / parrot (covered=False and normalized match or Jaccard>=0.85): -0.25
      3. covered=True (all supporting chunks already in Top-4):
           "NONE" -> +1.00, unnecessary Q2 -> -0.05
      4. covered=False (missing_cids non-empty):
           "NONE" (false NONE) -> -0.35
           all missing_cids in Top-7 -> +1.00
           some missing_cid in Top-7 -> +0.65
           any missing_cid in Top-8..20 -> +0.40
           miss -> 0.00
    """
    cleaned, is_none, fmt_ok = clean_and_validate_q2_output(raw_output)
    if not fmt_ok:
        return {"reward": -0.30, "fmt_ok": 0, "is_none": 0, "hit7": 0, "hit20": 0}

    if covered:
        if is_none:
            return {"reward": 1.00, "fmt_ok": 1, "is_none": 1, "hit7": 1, "hit20": 1}
        return {"reward": -0.05, "fmt_ok": 1, "is_none": 0, "hit7": 0, "hit20": 0}

    if is_none:
        return {"reward": -0.35, "fmt_ok": 1, "is_none": 1, "hit7": 0, "hit20": 0}

    # Parrot / Q1 echo check
    if _norm_q_text(cleaned) == _norm_q_text(q1):
        return {"reward": -0.25, "fmt_ok": 1, "is_none": 0, "hit7": 0, "hit20": 0}
    bg_q1 = _char_bigrams(q1)
    bg_q2 = _char_bigrams(cleaned)
    if bg_q1 and bg_q2:
        jacc = len(bg_q1 & bg_q2) / len(bg_q1 | bg_q2)
        if jacc >= 0.85:
            return {"reward": -0.25, "fmt_ok": 1, "is_none": 0, "hit7": 0, "hit20": 0}

    miss_set = set(int(c) for c in missing_cids)
    ret_list = [int(c) for c in (retrieved_cids or [])]
    top7 = set(ret_list[:7])
    top20 = set(ret_list[:20])

    hits7 = miss_set & top7
    if miss_set and hits7 == miss_set:
        return {"reward": 1.00, "fmt_ok": 1, "is_none": 0, "hit7": 1, "hit20": 1}
    if hits7:
        return {"reward": 0.65, "fmt_ok": 1, "is_none": 0, "hit7": 1, "hit20": 1}
    if miss_set & top20:
        return {"reward": 0.40, "fmt_ok": 1, "is_none": 0, "hit7": 0, "hit20": 1}
    return {"reward": 0.00, "fmt_ok": 1, "is_none": 0, "hit7": 0, "hit20": 0}


def score_q2_rollouts_with_verifier(
    verifier: Any,
    items: Sequence[Dict[str, Any]],
    rollout_texts_per_item: Sequence[Sequence[str]],
) -> List[List[Dict[str, Any]]]:
    """Batch all valid non-NONE Q2 queries through the shared verifier and compute rewards."""
    q2_to_search: List[str] = []
    q2_locs: List[Tuple[int, int]] = []
    parsed_cache: List[List[Tuple[str, bool, bool]]] = []

    for i, (it, gens) in enumerate(zip(items, rollout_texts_per_item)):
        row_parsed = []
        covered = bool(it["covered"])
        q1 = it["question"]
        for g_idx, raw in enumerate(gens):
            cleaned, is_none, fmt_ok = clean_and_validate_q2_output(raw)
            row_parsed.append((cleaned, is_none, fmt_ok))
            if fmt_ok and (not is_none) and (not covered) and _norm_q_text(cleaned) != _norm_q_text(q1):
                q2_to_search.append(cleaned)
                q2_locs.append((i, g_idx))
        parsed_cache.append(row_parsed)

    unique_q2 = list(dict.fromkeys(q2_to_search))
    cids_by_q2 = dict(zip(unique_q2, verifier.search_batch_cids(unique_q2, top_k=20))) if unique_q2 else {}

    all_infos: List[List[Dict[str, Any]]] = []
    for i, (it, gens) in enumerate(zip(items, rollout_texts_per_item)):
        row_infos = []
        for g_idx, raw in enumerate(gens):
            cleaned, is_none, fmt_ok = parsed_cache[i][g_idx]
            ret_cids = cids_by_q2.get(cleaned) if (fmt_ok and not is_none and not it["covered"]) else None
            info = compute_q2_grpo_reward(
                raw, it["question"], bool(it["covered"]), it["missing_cids"], ret_cids
            )
            row_infos.append(info)
        all_infos.append(row_infos)
    return all_infos


def select_p3_pool(items: Sequence[Dict[str, Any]], max_candidates: int = 5000, seed: int = 42) -> List[Dict[str, Any]]:
    rng = random.Random(seed)
    by_type: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for it in items:
        by_type[it.get("q_type", "single_hop")].append(it)
    for lst in by_type.values():
        rng.shuffle(lst)

    # Prioritize all bridge_strict, then bridge_normal / relational / comparison, moderate single_hop
    quotas = {
        "bridge_strict": len(by_type.get("bridge_strict", [])),
        "bridge_relational": min(len(by_type.get("bridge_relational", [])), 600),
        "bridge_normal": 2000,
        "comparison_cross_date": 450,
        "comparison_same_pred": 350,
    }
    selected: List[Dict[str, Any]] = []
    for qt, cap in quotas.items():
        selected.extend(by_type.get(qt, [])[:cap])
    rem = max(0, max_candidates - len(selected))
    if rem > 0:
        selected.extend(by_type.get("single_hop", [])[:rem])
    rng.shuffle(selected)
    return selected[:max_candidates]


def pick_p1_top4_with_cap(ranked_cids: Sequence[int], chunk_map: Dict[int, Dict[str, Any]], title_cap: int = 2) -> List[int]:
    top4: List[int] = []
    t_cnt: Counter = Counter()
    for c in ranked_cids:
        t = (chunk_map.get(c, {}).get("title") or "").strip()
        if title_cap > 0 and t and t_cnt[t] >= title_cap:
            continue
        top4.append(c)
        if t:
            t_cnt[t] += 1
        if len(top4) >= 4:
            break
    if len(top4) < 4:
        for c in ranked_cids:
            if c not in top4:
                top4.append(c)
                if len(top4) >= 4:
                    break
    return top4


def build_clean_top4_records(
    items: Sequence[Dict[str, Any]],
    p1_ranked_by_qid: Dict[str, List[int]],
    chunk_map: Dict[int, Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """Keep only any@4>=1 items and exclude 5-7 gray-zone items for clean Top-4 supervision."""
    out: List[Dict[str, Any]] = []
    st: Counter = Counter()
    for it in items:
        qid = it["q_id"]
        ranked = p1_ranked_by_qid.get(qid, [])
        top4 = pick_p1_top4_with_cap(ranked, chunk_map, title_cap=2)
        if len(top4) < 4:
            st["drop_short_top4"] += 1
            continue
        top4_set = set(top4)
        top7_set = set(ranked[:7])
        supp = [int(c) for c in it.get("supporting_chunk_ids", [])]
        if not (top4_set & set(supp)):
            st["drop_any4_zero"] += 1
            continue
        missing = [c for c in supp if c not in top4_set]
        if missing and any(c in top7_set for c in missing):
            st["drop_top5_7_gray"] += 1
            continue

        covered = len(missing) == 0
        prompt = format_q2_sft_prompt(it["question"], [chunk_map[c] for c in top4])
        out.append({
            "q_id": qid,
            "q_type": it.get("q_type", "single_hop"),
            "question": it["question"],
            "supporting_titles": it.get("supporting_titles", []),
            "supporting_chunk_ids": supp,
            "missing_cids": missing,
            "covered": int(covered),
            "prompt": prompt,
        })
        st["kept_covered" if covered else "kept_uncovered"] += 1
    return out, dict(st)


def split_and_filter_q2_grpo(
    clean_items: Sequence[Dict[str, Any]],
    infos_per_item: Sequence[Sequence[Dict[str, Any]]],
    max_keep: int = 2400,
    max_val: int = 200,
    single_hop_cap_ratio: float = 0.20,
    seed: int = 42,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, int]]:
    rng = random.Random(seed)
    all_titles = sorted({t for it in clean_items for t in it.get("supporting_titles", []) if t})
    rng.shuffle(all_titles)
    val_titles = set(all_titles[: max(1, int(len(all_titles) * 0.08))])

    val_cov, val_uncov, train_pool = [], [], []
    for it, infos in zip(clean_items, infos_per_item):
        it_titles = set(it.get("supporting_titles", []))
        if it_titles and (it_titles & val_titles):
            (val_cov if it["covered"] else val_uncov).append(it)
        else:
            train_pool.append((it, infos))

    # Balance Val between covered=True and covered=False (strictly title-disjoint from train)
    rng.shuffle(val_cov)
    rng.shuffle(val_uncov)
    n_cov_tgt = min(len(val_cov), int(max_val * 0.40))
    val_rows = val_cov[:n_cov_tgt] + val_uncov[: max_val - n_cov_tgt]
    used_val_titles = {t for r in val_rows for t in r.get("supporting_titles", []) if t}
    rng.shuffle(val_rows)

    var_rows, salvage_rows = [], []
    st: Counter = Counter()
    for it, infos in train_pool:
        if set(it.get("supporting_titles", [])) & used_val_titles:
            continue
        rewards = [x["reward"] for x in infos]
        spread = max(rewards) - min(rewards) if rewards else 0.0
        mean_r = sum(rewards) / max(1, len(rewards))
        rec = {**it, "pre_mean_reward": round(mean_r, 4), "pre_spread": round(spread, 4)}
        if spread >= 1e-4:
            st["kept_variance"] += 1
            var_rows.append(rec)
        elif mean_r >= 0.90:
            st["dropped_all_perfect"] += 1
        elif it["q_type"] == "bridge_strict" and any(x["fmt_ok"] == 1 and x["is_none"] == 0 for x in infos):
            st["salvage_bridge_strict"] += 1
            salvage_rows.append(rec)
        else:
            st["dropped_hopeless_zero"] += 1

    rng.shuffle(var_rows)
    rng.shuffle(salvage_rows)
    sh_cap = int(max_keep * single_hop_cap_ratio)
    train_rows: List[Dict[str, Any]] = []
    sh_cnt = 0
    for rec in var_rows + salvage_rows:
        if len(train_rows) >= max_keep:
            break
        if rec["q_type"] == "single_hop":
            if sh_cnt >= sh_cap:
                st["dropped_single_hop_cap"] += 1
                continue
            sh_cnt += 1
        train_rows.append(rec)
    rng.shuffle(train_rows)
    st["final_train"] = len(train_rows)
    st["final_val"] = len(val_rows)
    return train_rows, val_rows, dict(st)


def run_self_test() -> None:
    # 1. Reward rules & anti-hacking tests
    assert compute_q2_grpo_reward("", "Aの監督は？", False, [2], [2])["reward"] == -0.30
    assert compute_q2_grpo_reward("行1\n行2", "Aの監督は？", False, [2], [2])["reward"] == -0.30
    assert compute_q2_grpo_reward('{"q":"x"}', "Aの監督は？", False, [2], [2])["reward"] == -0.30
    assert compute_q2_grpo_reward("NONE", "Aの監督は？", True, [], None)["reward"] == 1.00
    assert compute_q2_grpo_reward("余計な検索語", "Aの監督は？", True, [], [1])["reward"] == -0.05
    assert compute_q2_grpo_reward("NONE", "Aの監督は？", False, [2], None)["reward"] == -0.35
    assert compute_q2_grpo_reward("Aの監督は？", "Aの監督は？", False, [2], [2])["reward"] == -0.25
    assert compute_q2_grpo_reward("山田太郎の出身地", "Aの監督は？", False, [2], [9, 2, 3])["reward"] == 1.00
    assert compute_q2_grpo_reward("山田太郎の出身地", "Aの監督は？", False, [2, 3], [9, 2, 4])["reward"] == 0.65
    assert compute_q2_grpo_reward("山田太郎の出身地", "Aの監督は？", False, [2], list(range(10, 22)) + [2])["reward"] == 0.40
    assert compute_q2_grpo_reward("外れクエリ", "Aの監督は？", False, [2], [5, 6])["reward"] == 0.00

    # 2. Top-4 gray-zone & any@4==0 filtering test
    mock_cmap = {i: {"chunk_id": i, "title": f"記事{i}", "text": f"本文{i}"} for i in range(1, 15)}
    mock_items = [
        {"q_id": "ok_uncov", "q_type": "bridge_strict", "question": "Q1", "supporting_chunk_ids": [1, 10], "supporting_titles": ["記事1", "記事10"]},
        {"q_id": "gray_5_7", "q_type": "bridge_strict", "question": "Q2", "supporting_chunk_ids": [1, 6], "supporting_titles": ["記事1", "記事6"]},
        {"q_id": "any4_zero", "q_type": "bridge_strict", "question": "Q3", "supporting_chunk_ids": [9, 10], "supporting_titles": ["記事9", "記事10"]},
        {"q_id": "ok_cov", "q_type": "single_hop", "question": "Q4", "supporting_chunk_ids": [1], "supporting_titles": ["記事1"]},
    ]
    ranked = {it["q_id"]: list(range(1, 13)) for it in mock_items}
    clean, cst = build_clean_top4_records(mock_items, ranked, mock_cmap)
    assert [x["q_id"] for x in clean] == ["ok_uncov", "ok_cov"], f"Unexpected clean: {clean}, stats={cst}"
    print(f"P3_Q2_GRPO_PREP_SELF_TEST_PASSED (stats={cst})", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 6-P3: Prepare Q2 GRPO Data with BM25-GPU Verifier")
    parser.add_argument("--pool_path", required=False, default="")
    parser.add_argument("--ruri_reranker_path", required=False, default="")
    parser.add_argument("--q2_sft_model_dir", required=False, default="")
    parser.add_argument("--ruri_weight", type=float, default=0.80)
    parser.add_argument("--out_dir", default="p3_q2_grpo_data")
    parser.add_argument("--local_data", default="/content/rag_data")
    parser.add_argument("--max_candidates", type=int, default=5000)
    parser.add_argument("--max_keep", type=int, default=2400)
    parser.add_argument("--max_val", type=int, default=200)
    parser.add_argument("--group_size", type=int, default=6)
    parser.add_argument("--embed_batch_size", type=int, default=256)
    parser.add_argument("--rerank_batch_size", type=int, default=1024)
    parser.add_argument("--download_if_missing", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--self_test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        run_self_test()
        return

    for req_name, req_val in (("--pool_path", args.pool_path), ("--q2_sft_model_dir", args.q2_sft_model_dir)):
        if not req_val or not os.path.exists(req_val):
            raise FileNotFoundError(f"{req_name} not found: {req_val}")

    if args.ruri_reranker_path:
        RERANKER_CONFIGS["ruri"] = {**RERANKER_CONFIGS["ruri"], "model": args.ruri_reranker_path, "revision": None}
        print(f"[Config] Fine-tuned Ruri reranker: {args.ruri_reranker_path}", flush=True)

    os.makedirs(args.out_dir, exist_ok=True)
    t0 = time.time()

    with open(args.pool_path, encoding="utf-8") as f:
        pool_items = [json.loads(line) for line in f if line.strip()]
    selected = select_p3_pool(pool_items, max_candidates=args.max_candidates, seed=args.seed)
    print(f"[P3-Prep] Sampled {len(selected):,} items: {dict(Counter(x['q_type'] for x in selected))}", flush=True)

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

    q1_unique = list(dict.fromkeys(it["question"] for it in selected))
    bm25_dir = os.path.join(index_root, "bm25-sudachi-c")
    bm25 = BM25Searcher(bm25_dir)
    bm25_res = run_bm25_gpu_batch(bm25, q1_unique, k=50, batch_size=512)
    del bm25
    gc.collect()

    dense_res = {}
    for dname in ("ruri", "bge"):
        dense_res[dname] = search_dense_index(
            os.path.join(index_root, EMB_INDICES[dname]),
            EMBED_CONFIGS[dname],
            q1_unique,
            top_k=50,
            embed_bs=args.embed_batch_size,
            query_bs=2048,
            name=f"p3prep_{dname}",
        )

    cands_by_qid: Dict[str, List[int]] = {}
    needed_cids = set()
    for it in selected:
        qid, q1 = it["q_id"], it["question"]
        fused = rrf_fuse({
            "bm25": bm25_res.get(q1, []),
            "ruri": dense_res["ruri"].get(q1, []),
            "bge": dense_res["bge"].get(q1, []),
        }, k=60)
        cands = [int(c) for c, _ in fused[:30]]
        cands_by_qid[qid] = cands
        needed_cids.update(cands)

    cs = ChunkStore(chunks_dir, index_root)
    chunk_map = {int(c["chunk_id"]): c for c in cs.get_chunks(sorted(needed_cids))}
    cs.close()

    flat_meta, flat_q, flat_p = [], [], []
    for it in selected:
        qid, q1 = it["q_id"], it["question"]
        for c in cands_by_qid[qid]:
            if c in chunk_map:
                flat_meta.append((qid, c))
                flat_q.append(q1)
                flat_p.append(chunk_map[c]["title"] + "\n" + chunk_map[c]["text"])

    raw_rr = {}
    for rname in ("ruri", "bge"):
        raw_rr[rname] = score_reranker_pairs_gpu_fast(
            RERANKER_CONFIGS[rname], flat_q, flat_p,
            batch_size=args.rerank_batch_size, num_workers=4, log_interval=100000, label=f"P3-Rerank:{rname}",
        )

    r_map: Dict[str, Dict[int, float]] = defaultdict(dict)
    b_map: Dict[str, Dict[int, float]] = defaultdict(dict)
    for (qid, cid), sr, sb in zip(flat_meta, raw_rr["ruri"], raw_rr["bge"]):
        r_map[qid][cid] = sr
        b_map[qid][cid] = sb

    w_r = float(args.ruri_weight)
    w_b = 1.0 - w_r
    p1_ranked_by_qid: Dict[str, List[int]] = {}
    for it in selected:
        qid = it["q_id"]
        rz = zscore_scores(r_map.get(qid, {}))
        bz = zscore_scores(b_map.get(qid, {}))
        comb = {c: w_r * rz.get(c, 0.0) + w_b * bz.get(c, 0.0) for c in rz}
        p1_ranked_by_qid[qid] = sorted(comb, key=lambda c: (-comb[c], c))

    clean_items, clean_stats = build_clean_top4_records(selected, p1_ranked_by_qid, chunk_map)
    print(f"[P3-Prep] Clean Top-4 records: {len(clean_items):,} | {clean_stats}", flush=True)

    # Pre-rollout with vLLM
    from vllm import LLM, SamplingParams
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.q2_sft_model_dir)
    prompts_fmt = []
    for it in clean_items:
        msgs = [{"role": "user", "content": it["prompt"]}]
        try:
            txt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            txt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        prompts_fmt.append(txt)

    llm = LLM(
        model=args.q2_sft_model_dir, dtype="bfloat16", max_model_len=2048,
        gpu_memory_utilization=0.75, trust_remote_code=False,
    )
    sp = SamplingParams(n=args.group_size, temperature=0.7, top_p=0.95, max_tokens=48)
    print(f"[P3-Prep] vLLM pre-rollout {len(prompts_fmt):,} x G={args.group_size}...", flush=True)
    outs = llm.generate(prompts_fmt, sp, use_tqdm=True)
    rollouts = [[o.text for o in req.outputs] for req in outs]
    del llm
    free_gpu()

    # Verify with identical BM25-GPU Verifier used in Step 2
    verifier = PersistentBM25GpuVerifier(bm25_dir, max_batch=512)
    infos_per_item = score_q2_rollouts_with_verifier(verifier, clean_items, rollouts)
    verifier.close()

    train_rows, val_rows, filter_stats = split_and_filter_q2_grpo(
        clean_items, infos_per_item, max_keep=args.max_keep, max_val=args.max_val, seed=args.seed
    )

    for fname, rows in (("p3_q2_grpo_train.jsonl", train_rows), ("p3_q2_grpo_val.jsonl", val_rows)):
        with open(os.path.join(args.out_dir, fname), "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    summary = {
        "clean_stats": clean_stats,
        "filter_stats": filter_stats,
        "train_by_type": dict(Counter(r["q_type"] for r in train_rows)),
        "train_covered_cnt": sum(int(r["covered"]) for r in train_rows),
        "val_covered_cnt": sum(int(r["covered"]) for r in val_rows),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    with open(os.path.join(args.out_dir, "p3_q2_prep_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"[Done] Saved P3 Q2 GRPO dataset to {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
