#!/usr/bin/env python3
"""
Phase 9 Step 9B-2a: G4 Batched Multi-Encoder, Pair-CE & Bridge Feature Extractor.

Extracts enhanced Node & Pass1-x-Pass2 Pair features over winning Q2 (18309929) outputs:
  1. Existing Phase 5 30 features + missing raw Reranker scores + within_title_rank + same_title_count.
  2. Unused `Qwen3-Embedding-0.6B` query/doc cosine sims alongside `Ruri` and `BGE-M3`
     (doc embeddings sliced directly in ms via mmap from distributed `emb_*.npy` shards!).
  3. Pool-centered orthogonal residual coverage ResCov_m(c1, c2) & 2D subspace gain Delta_span
     across all 3 dense encoders (Ruri / BGE-M3 / Qwen3-Emb).
  4. Pure bridge lexical overlap (c1 ∩ c2) \\ Q1 (Sudachi-C) + mutual article title mentions
     + title_in_q2 + title_in_p1_top3.
  5. Ruri Pair Cross-Encoder synergy gain Delta_ce on top-16 candidate (c1, c2) pairs.

Supports `--mode eval_cv` (fast 1,650-item Axis B + Axis A cache for immediate OOF validation)
and `--mode full_train` (adds leak-free holdout training pool for final production bundle).

Compliance (Rule 6.2): Never prints or logs raw QA text, titles, or chunk contents.
"""

import os

os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")

import argparse
from collections import Counter, defaultdict
import gc
import glob
import json
import pickle
import random
import re
import sys
import time
import unicodedata
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
for _cand_dir in (
    _THIS_DIR,
    os.path.abspath(os.path.join(_THIS_DIR, "..", "..", "antigravity20261118", "0_handoff", "scripts")),
    "/content/drive/MyDrive/llm2026-final/antigravity20261118/0_handoff/scripts",
    "/content/drive/MyDrive/llm2026-final/Productions20261118/Phase3_train_answerer_model/Phase3_train_p1_answerer",
):
    if os.path.isdir(_cand_dir) and _cand_dir not in sys.path:
        sys.path.append(_cand_dir)

from prepare_answerer_v2_step6 import _resolve_ruri_reranker_spec, extract_eval_titles  # noqa: E402
from prepare_answerer_v3_step8 import Q2_BEST_REV, Q2_REPO, resolve_existing_path  # noqa: E402
from prepare_natural_qa_corpus_match import clean_title  # noqa: E402
from wiki_title_linker import _has_clean_boundary, is_valid_link_title  # noqa: E402

_SENT_SPLIT_RE = re.compile(r"(?<=[。！？\n])")


def ensure_local_rag_data_with_qwen(local_data: str, download_if_missing: bool = False) -> None:
    from benchmark_rag_retrieval import EMB_INDICES, HF_REPO, HF_REVISION

    chunks_dir = os.path.join(local_data, "data", "chunks")
    index_root = os.path.join(local_data, "index")
    req_indices = ["bm25-sudachi-c", EMB_INDICES["ruri"], EMB_INDICES["bge"], EMB_INDICES["qwen"]]
    missing = (
        not os.path.isdir(chunks_dir)
        or not any(f.startswith("chunks-") and f.endswith(".jsonl") for f in os.listdir(chunks_dir))
        or not os.path.isfile(os.path.join(index_root, "chunk_offsets.npy"))
        or any(not os.path.isfile(os.path.join(index_root, idx_name, "index_config.json")) for idx_name in req_indices)
    )
    if not missing:
        return
    if not download_if_missing:
        raise FileNotFoundError(f"Missing RAG data/indices (incl. qwen) in {local_data}; pass --download_if_missing")

    from huggingface_hub import get_token, snapshot_download

    token = os.environ.get("HF_READ_TOKEN") or os.environ.get("HF_TOKEN") or get_token()
    if not token:
        try:
            from google.colab import userdata  # type: ignore
            token = userdata.get("HF_READ_TOKEN")
        except Exception:
            token = None
    patterns = ["data/chunks/chunks-*.jsonl", "index/chunk_offsets.npy"] + [f"index/{s}/*" for s in req_indices]
    print(f"[Download] Fetching {patterns} to {local_data} ...", flush=True)
    snapshot_download(
        repo_id=HF_REPO, repo_type="dataset", revision=HF_REVISION,
        local_dir=local_data, allow_patterns=patterns, token=token,
    )


class ShardedMmapEmbeddings:
    """Zero-copy mmap reader for sharded `emb_*.npy` chunk embeddings."""

    def __init__(self, index_dir: str) -> None:
        files = sorted(
            (int(m.group(1)), name)
            for name in os.listdir(index_dir)
            for m in [re.fullmatch(r"emb_(\d+)\.npy", name)]
            if m
        )
        if not files:
            raise FileNotFoundError(f"No emb_*.npy shards in {index_dir}")
        self.shards: List[Tuple[int, int, np.ndarray]] = []
        offset = 0
        dim = 0
        for _, fname in files:
            arr = np.load(os.path.join(index_dir, fname), mmap_mode="r")
            dim = int(arr.shape[1])
            end = offset + int(arr.shape[0])
            self.shards.append((offset, end, arr))
            offset = end
        self.total_rows = offset
        self.dim = dim
        self.starts = np.array([s for s, _, _ in self.shards], dtype=np.int64)

    def fetch(self, cids: Sequence[int]) -> np.ndarray:
        out = np.zeros((len(cids), self.dim), dtype=np.float32)
        if not cids:
            return out
        c_arr = np.asarray(cids, dtype=np.int64)
        valid = (c_arr >= 0) & (c_arr < self.total_rows)
        if not valid.any():
            return out
        s_idxs = np.searchsorted(self.starts, c_arr[valid], side="right") - 1
        orig_positions = np.where(valid)[0]
        for shard_i in np.unique(s_idxs):
            mask = s_idxs == shard_i
            start, _, arr = self.shards[int(shard_i)]
            local_ids = c_arr[orig_positions[mask]] - start
            out[orig_positions[mask]] = np.asarray(arr[local_ids], dtype=np.float32)
        return out


def compute_centered_residual_features(
    q1_vec: np.ndarray,
    c1_vecs: np.ndarray,
    c2_vecs: np.ndarray,
    pool_vecs: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute pool-centered orthogonal residual ResCov(c1, c2), 2D subspace gain Delta_span,
    plus raw q1-c1 and q1-c2 centered similarities across vectorized (P, D) pairs.
    """
    n_p = c1_vecs.shape[0]
    if n_p == 0:
        z = np.zeros(0, dtype=np.float32)
        return z, z, z, z

    mu = pool_vecs.mean(axis=0, keepdims=True) if pool_vecs.shape[0] > 0 else np.zeros((1, q1_vec.shape[0]), dtype=np.float32)
    q1_c = q1_vec.reshape(1, -1) - mu
    q1_c /= np.linalg.norm(q1_c, axis=1, keepdims=True) + 1e-8

    v1 = c1_vecs - mu
    v1 /= np.linalg.norm(v1, axis=1, keepdims=True) + 1e-8
    v2 = c2_vecs - mu
    v2 /= np.linalg.norm(v2, axis=1, keepdims=True) + 1e-8

    sim1 = (v1 * q1_c).sum(axis=1)
    sim2 = (v2 * q1_c).sum(axis=1)

    # Orthogonal residual r = norm(q1_c - max(0, q1_c . v1) * v1)
    proj1 = np.maximum(0.0, sim1)[:, None] * v1
    r = q1_c - proj1
    r /= np.linalg.norm(r, axis=1, keepdims=True) + 1e-8
    res_cov = (r * v2).sum(axis=1)

    # 2D span projection norm ||Pi_{span(v1, v2)}(q1_c)||_2 - max(sim1, sim2)
    # Gram-Schmidt orthonormalize v2 against v1: u1 = v1, u2 = norm(v2 - (v1.v2)*v1)
    dot12 = (v1 * v2).sum(axis=1, keepdims=True)
    v2_orth = v2 - dot12 * v1
    v2_norm = np.linalg.norm(v2_orth, axis=1, keepdims=True)
    u2 = np.where(v2_norm > 1e-6, v2_orth / (v2_norm + 1e-8), 0.0)
    proj_u2 = (u2 * q1_c).sum(axis=1)
    span_norm = np.sqrt(np.clip(sim1 ** 2 + proj_u2 ** 2, 0.0, 1.0 + 1e-6))
    delta_span = span_norm - np.maximum(sim1, sim2)

    return res_cov.astype(np.float32), delta_span.astype(np.float32), sim1.astype(np.float32), sim2.astype(np.float32)


def pack_pair_ce_passage(
    c1_obj: Dict[str, Any],
    c2_obj: Dict[str, Any],
    bridge_toks: Set[str],
    max_c1_chars: int = 280,
) -> str:
    """Compactly pack (c1 lead/bridge sentences + c2 full text) for Pair Cross-Encoder."""
    t1 = c1_obj.get("title", "")
    txt1 = c1_obj.get("text", "")
    sents = [s.strip() for s in _SENT_SPLIT_RE.split(txt1) if s.strip()]
    picked: List[str] = []
    if sents:
        picked.append(sents[0])
    c2_base = clean_title(c2_obj.get("title", ""))
    for s in sents[1:]:
        if (c2_base and len(c2_base) >= 2 and c2_base in s) or any(bt in s for bt in bridge_toks):
            picked.append(s)
            if len(" ".join(picked)) >= max_c1_chars:
                break
    c1_packed = f"{t1}\n" + (" ".join(picked)[:max_c1_chars] if picked else txt1[:max_c1_chars])
    return f"{c1_packed}\n関連資料: {c2_obj.get('title', '')}\n{c2_obj.get('text', '')}"


def load_jsonl_items(path: str) -> List[Dict[str, Any]]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_holdout_train_pool(
    train_pool_path: str,
    nat_extra_path: str,
    forbidden_titles: Set[str],
    forbidden_qs: Set[str],
    store: Any,
    max_2hop: int = 2500,
    max_nat: int = 1000,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    rng = random.Random(seed)
    pool_2h, pool_nat = [], []
    seen_q = set(forbidden_qs)

    def _nq(s: str) -> str:
        return " ".join(str(s or "").split()).lower()

    if os.path.isfile(train_pool_path):
        for it in load_jsonl_items(train_pool_path):
            q = (it.get("question") or "").strip()
            nq = _nq(q)
            qt = str(it.get("q_type", "single_hop"))
            supp = [int(c) for c in it.get("supporting_chunk_ids", [])]
            prim = it.get("primary_chunk_id")
            if not q or nq in seen_q or qt == "single_hop" or not supp or prim is None:
                continue
            seen_q.add(nq)
            pool_2h.append({
                "q_id": f"tr_{it['q_id']}",
                "q_type": qt,
                "question": q,
                "supporting_chunk_ids": supp,
                "primary_chunk_id": int(prim),
            })

    if nat_extra_path and os.path.isfile(nat_extra_path):
        for it in load_jsonl_items(nat_extra_path):
            q = (it.get("question") or "").strip()
            nq = _nq(q)
            supp = [int(c) for c in it.get("supporting_chunk_ids", [])]
            prim = it.get("primary_chunk_id")
            if not q or nq in seen_q or not supp or prim is None:
                continue
            seen_q.add(nq)
            rec = {
                "q_id": f"trnat_{it['q_id']}",
                "q_type": str(it.get("q_type", "single_hop")),
                "question": q,
                "supporting_chunk_ids": supp,
                "primary_chunk_id": int(prim),
            }
            if rec["q_type"] == "single_hop":
                pool_nat.append(rec)
            else:
                pool_2h.append(rec)

    rng.shuffle(pool_2h)
    rng.shuffle(pool_nat)
    # Prioritize bridge_strict / bridge_normal in 2-hop train pool
    prio = [x for x in pool_2h if x["q_type"].startswith("bridge")]
    rest = [x for x in pool_2h if not x["q_type"].startswith("bridge")]
    cands = (prio + rest)[: int(max_2hop * 1.4)] + pool_nat[: int(max_nat * 1.4)]

    all_cids = sorted({c for it in cands for c in it["supporting_chunk_ids"]})
    cmap = {int(c["chunk_id"]): c for c in store.get_chunks(all_cids)}

    out_2h, out_nat = [], []
    for it in cands:
        titles = {clean_title(cmap[c].get("title", "")) for c in it["supporting_chunk_ids"] if c in cmap}
        if not titles or (titles & forbidden_titles):
            continue
        it["supporting_titles"] = sorted(titles)
        if it["q_type"] == "single_hop":
            if len(out_nat) < max_nat:
                out_nat.append(it)
        else:
            if len(out_2h) < max_2hop:
                out_2h.append(it)
    return out_2h + out_nat


def run_self_test() -> None:
    rng = np.random.default_rng(42)
    q1 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    v1 = np.array([[0.7, 0.7, 0.0, 0.0]], dtype=np.float32)
    v2 = np.array([[0.7, -0.7, 0.0, 0.0]], dtype=np.float32)
    # Neutral pool mean so centered = normalized
    pool = np.array([[1, 0, 0, 0], [-1, 0, 0, 0]], dtype=np.float32)
    rc, ds, s1, s2 = compute_centered_residual_features(q1, v1, v2, pool)
    # v1 and v2 are orthogonal and symmetrically span q1 -> span_norm=1.0, max(s1,s2)=0.7 => delta_span ~ 0.3, res_cov < 0 or > 0 depending on projection
    assert ds[0] > 0.25 and abs(s1[0] - 0.7071) < 0.05
    p = pack_pair_ce_passage(
        {"title": "記事A", "text": "記事Aは東京にある。橋渡し語Xを含む文である。関係ない文。"},
        {"title": "記事B", "text": "記事Bの答えは42。"},
        bridge_toks={"橋渡し語X"},
    )
    assert "記事Aは東京にある。" in p and "橋渡し語X" in p and "記事Bの答えは42。" in p
    print("STEP9B_EXTRACT_PAIR_FEATURES_SELF_TEST_PASSED", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 9 Step 9B-2a: Extract Enhanced Node & Pair Features")
    parser.add_argument("--mode", choices=("eval_cv", "full_train"), default="eval_cv")
    parser.add_argument("--local_data", default="/content/rag_data")
    parser.add_argument(
        "--eval_b",
        default="/content/drive/MyDrive/llm2026-final/Productions20261118/Phase4_train_p3_q2_grpo/Phase4_train_p3_q2_grpo/rag_eval_1200.jsonl",
    )
    parser.add_argument("--eval_nat", default="")
    parser.add_argument(
        "--train_pool",
        default="/content/drive/MyDrive/llm2026-final/Productions20261118/Phase4_train_p3_q2_grpo/Phase4_train_p3_q2_grpo/production_v3_train_splits/rag_ltr_train_pool.jsonl",
    )
    parser.add_argument("--nat_extra", default="")
    parser.add_argument(
        "--p2_ruri_dir",
        default="/content/drive/MyDrive/llm2026-final/Productions20261118/Phase3_train_answerer_model/Phase3_train_p1_answerer/p2_reranker_model/best_ruri_reranker",
    )
    parser.add_argument("--q2_repo", default=Q2_REPO)
    parser.add_argument("--q2_rev", default=Q2_BEST_REV)
    parser.add_argument(
        "--out_dir",
        default="/content/drive/MyDrive/llm2026-final/Productions20261118/Phase7_Next_Steps/step9_ltr_v3_data",
    )
    parser.add_argument("--ruri_weight", type=float, default=0.55)
    parser.add_argument("--max_train_2hop", type=int, default=2500)
    parser.add_argument("--max_train_nat", type=int, default=1000)
    parser.add_argument("--pair_ce_top_m", type=int, default=16)
    parser.add_argument("--download_if_missing", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--self_test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        run_self_test()
        return

    t0 = time.time()
    os.makedirs(args.out_dir, exist_ok=True)
    ensure_local_rag_data_with_qwen(args.local_data, download_if_missing=args.download_if_missing)

    eval_nat_path = args.eval_nat or resolve_existing_path([
        "/content/drive/MyDrive/llm2026-final/Productions20261118/Phase7_Next_Steps/features_natural_core/natural_qa_matched_v1/eval_natural_core.jsonl",
        "/content/drive/MyDrive/llm2026-final/Productions20261118/Phase7_Next_Steps/natural_qa_matched_v1/eval_natural_core.jsonl",
    ])
    nat_extra_path = args.nat_extra or resolve_existing_path([
        "/content/drive/MyDrive/llm2026-final/Productions20261118/Phase7_Next_Steps/features_natural_core/natural_qa_matched_v1/train_natural_qa_extra.jsonl",
        "/content/drive/MyDrive/llm2026-final/Productions20261118/Phase7_Next_Steps/natural_qa_matched_v1/train_natural_qa_extra.jsonl",
    ])

    eval_b = load_jsonl_items(args.eval_b)
    eval_a = load_jsonl_items(eval_nat_path)
    for it in eval_b:
        it["_split"] = "eval_b"
    for it in eval_a:
        it["_split"] = "eval_a"

    from benchmark_rag_retrieval import (
        BM25Searcher, ChunkStore, EMBED_CONFIGS, EMB_INDICES, Encoder, RERANKER_CONFIGS, free_gpu, search_dense_index
    )
    from prepare_p1_answerer_data import _sudachi_tok, run_bm25_gpu_batch, score_reranker_pairs_gpu_fast, zscore_scores
    from prepare_phase2b_q2_sft_data import format_q2_sft_prompt
    from prepare_q2_v2_step7 import (
        W_RRF, clean_q2_candidate, load_forbidden_eval_titles_and_qs, select_p1_top4_prompt_chunks, weighted_rrf_fuse
    )
    from train_lean_ltr_v2 import z_norm_arr
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    store = ChunkStore(os.path.join(args.local_data, "data", "chunks"), os.path.join(args.local_data, "index"))

    train_extra: List[Dict[str, Any]] = []
    if args.mode == "full_train":
        f_titles, f_qs = load_forbidden_eval_titles_and_qs([args.eval_b, eval_nat_path])
        train_extra = load_holdout_train_pool(
            args.train_pool, nat_extra_path, f_titles, f_qs, store,
            max_2hop=args.max_train_2hop, max_nat=args.max_train_nat, seed=args.seed,
        )
        for it in train_extra:
            it["_split"] = "train_holdout"

    all_items = eval_b + eval_a + train_extra
    print(f"[Step9B-Feat] Mode={args.mode} | eval_b={len(eval_b)}, eval_a={len(eval_a)}, train_holdout={len(train_extra)}", flush=True)

    # --- 1. Pass 1 Retrieval (BM25 + Ruri + BGE + Qwen3-Emb) ---
    q1_list = list(dict.fromkeys(x["question"] for x in all_items))
    bm25 = BM25Searcher(os.path.join(args.local_data, "index", "bm25-sudachi-c"))
    p1_bm25 = run_bm25_gpu_batch(bm25, q1_list, k=150, batch_size=512)
    del bm25
    free_gpu()

    p1_dense: Dict[str, Dict[str, List[Tuple[int, float]]]] = {}
    for dname in ("ruri", "bge", "qwen"):
        p1_dense[dname] = search_dense_index(
            os.path.join(args.local_data, "index", EMB_INDICES[dname]), EMBED_CONFIGS[dname],
            q1_list, top_k=150, embed_bs=256, name=f"f9_p1_{dname}",
        )

    p1_rrf, p1_rm, p1_cands = {}, {}, {}
    chunk_ids_need: Set[int] = set()
    for it in all_items:
        qid, q1 = it["q_id"], it["question"]
        per_r = {
            "bm25": p1_bm25.get(q1, []),
            "ruri": p1_dense["ruri"].get(q1, []),
            "bge": p1_dense["bge"].get(q1, []),
        }
        p1_rm[qid] = {r: {int(c): rk for rk, (c, _) in enumerate(lst, 1)} for r, lst in per_r.items()}
        fused = weighted_rrf_fuse(per_r, W_RRF, k=60)
        p1_rrf[qid] = fused
        cands = [c for c, _ in fused[:60]]
        p1_cands[qid] = cands
        chunk_ids_need.update(cands)
        chunk_ids_need.update(int(c) for c in it.get("supporting_chunk_ids", []))

    chunk_map: Dict[int, Dict[str, Any]] = {int(c["chunk_id"]): c for c in store.get_chunks(sorted(chunk_ids_need))}
    flat_meta_p1, flat_qs_p1, flat_ps_p1 = [], [], []
    for it in all_items:
        qid, q1 = it["q_id"], it["question"]
        for c in p1_cands[qid]:
            cobj = chunk_map.get(c)
            if cobj:
                flat_meta_p1.append((qid, c))
                flat_qs_p1.append(q1)
                flat_ps_p1.append(f"{cobj['title']}\n{cobj['text']}")

    ruri_spec = _resolve_ruri_reranker_spec(RERANKER_CONFIGS["ruri"], args.p2_ruri_dir)
    bge_spec = dict(RERANKER_CONFIGS["bge"])
    raw_p1_r = score_reranker_pairs_gpu_fast(ruri_spec, flat_qs_p1, flat_ps_p1, batch_size=1024, num_workers=4, label="F9-P1:Ruri")
    raw_p1_b = score_reranker_pairs_gpu_fast(bge_spec, flat_qs_p1, flat_ps_p1, batch_size=1024, num_workers=4, label="F9-P1:BGE")
    del flat_qs_p1, flat_ps_p1
    free_gpu()

    p1_rr_raw, p1_bg_raw = defaultdict(dict), defaultdict(dict)
    for (qid, cid), sr, sb in zip(flat_meta_p1, raw_p1_r, raw_p1_b):
        p1_rr_raw[qid][cid], p1_bg_raw[qid][cid] = float(sr), float(sb)

    w_r, w_b = float(args.ruri_weight), 1.0 - float(args.ruri_weight)
    p1_rz, p1_bz, p1_rb, p1_top4_chunks, q2_prompts = {}, {}, {}, {}, []
    for it in all_items:
        qid, q1 = it["q_id"], it["question"]
        rz, bz = zscore_scores(p1_rr_raw.get(qid, {})), zscore_scores(p1_bg_raw.get(qid, {}))
        rb = {c: w_r * rz.get(c, 0.0) + w_b * bz.get(c, 0.0) for c in p1_rr_raw.get(qid, {})}
        p1_rz[qid], p1_bz[qid], p1_rb[qid] = rz, bz, rb
        ranked = [c for c, _ in sorted(rb.items(), key=lambda kv: (-kv[1], kv[0]))]
        top4 = select_p1_top4_prompt_chunks(ranked, chunk_map, title_cap=2, top_n=4)
        p1_top4_chunks[qid] = top4
        q2_prompts.append(format_q2_sft_prompt(q1, top4))

    # --- 2. Q2 Generation ---
    tok_q2 = AutoTokenizer.from_pretrained(args.q2_repo, revision=args.q2_rev)
    fmt_q2 = []
    for p in q2_prompts:
        m = [{"role": "user", "content": p}]
        try:
            fmt_q2.append(tok_q2.apply_chat_template(m, tokenize=False, add_generation_prompt=True, enable_thinking=False))
        except TypeError:
            fmt_q2.append(tok_q2.apply_chat_template(m, tokenize=False, add_generation_prompt=True))
    llm_q2 = LLM(
        model=args.q2_repo, revision=args.q2_rev, dtype="bfloat16", max_model_len=2048,
        gpu_memory_utilization=0.45, enforce_eager=True, limit_mm_per_prompt={"image": 0, "video": 0}, seed=args.seed,
    )
    q2_outs = llm_q2.generate(fmt_q2, SamplingParams(temperature=0.0, max_tokens=48), use_tqdm=False)
    try:
        from vllm.distributed.parallel_state import destroy_distributed_environment, destroy_model_parallel
        destroy_model_parallel()
        destroy_distributed_environment()
    except Exception:
        pass
    del llm_q2
    free_gpu()

    q2_by_qid, unique_q2, seen_q2 = {}, [], set()
    for it, o in zip(all_items, q2_outs):
        cq = clean_q2_candidate(o.outputs[0].text, it["question"])
        qv = cq if cq else "NONE"
        q2_by_qid[it["q_id"]] = qv
        if qv != "NONE" and qv not in seen_q2:
            seen_q2.add(qv)
            unique_q2.append(qv)

    # --- 3. Pass 2 Retrieval & Reranking ---
    p2_bm25 = {}
    p2_dense: Dict[str, Dict[str, List[Tuple[int, float]]]] = {"ruri": {}, "bge": {}, "qwen": {}}
    if unique_q2:
        bm25 = BM25Searcher(os.path.join(args.local_data, "index", "bm25-sudachi-c"))
        p2_bm25 = run_bm25_gpu_batch(bm25, unique_q2, k=60, batch_size=512)
        del bm25
        free_gpu()
        for dname in ("ruri", "bge", "qwen"):
            p2_dense[dname] = search_dense_index(
                os.path.join(args.local_data, "index", EMB_INDICES[dname]), EMBED_CONFIGS[dname],
                unique_q2, top_k=60, embed_bs=256, name=f"f9_p2_{dname}",
            )

    p2_rrf_by_q2, p2_rm_by_q2, p2_cids_by_q2 = {}, {}, {}
    extra_cids: Set[int] = set()
    for q2 in unique_q2:
        per_r = {
            "bm25": p2_bm25.get(q2, []),
            "ruri": p2_dense["ruri"].get(q2, []),
            "bge": p2_dense["bge"].get(q2, []),
        }
        p2_rm_by_q2[q2] = {r: {int(c): rk for rk, (c, _) in enumerate(lst, 1)} for r, lst in per_r.items()}
        fused = weighted_rrf_fuse(per_r, W_RRF, k=60)[:60]
        p2_rrf_by_q2[q2] = fused
        cids = [c for c, _ in fused]
        p2_cids_by_q2[q2] = cids
        for c in cids:
            if c not in chunk_map:
                extra_cids.add(c)
    if extra_cids:
        for c in store.get_chunks(sorted(extra_cids)):
            chunk_map[int(c["chunk_id"])] = c
    store.close()

    flat_meta_p2, flat_qs_p2, flat_ps_p2 = [], [], []
    for q2 in unique_q2:
        for c in p2_cids_by_q2[q2]:
            cobj = chunk_map.get(c)
            if cobj:
                flat_meta_p2.append((q2, c))
                flat_qs_p2.append(q2)
                flat_ps_p2.append(f"{cobj['title']}\n{cobj['text']}")

    p2_rr_raw_by_q2, p2_bg_raw_by_q2 = defaultdict(dict), defaultdict(dict)
    p2_rz_by_q2, p2_bz_by_q2 = {}, {}
    if flat_meta_p2:
        raw_p2_rr = score_reranker_pairs_gpu_fast(ruri_spec, flat_qs_p2, flat_ps_p2, batch_size=1024, num_workers=4, label="F9-P2:Ruri")
        raw_p2_bg = score_reranker_pairs_gpu_fast(bge_spec, flat_qs_p2, flat_ps_p2, batch_size=1024, num_workers=4, label="F9-P2:BGE")
        del flat_qs_p2, flat_ps_p2
        free_gpu()
        for (q2, cid), sr, sb in zip(flat_meta_p2, raw_p2_rr, raw_p2_bg):
            p2_rr_raw_by_q2[q2][cid], p2_bg_raw_by_q2[q2][cid] = float(sr), float(sb)
        for q2 in unique_q2:
            p2_rz_by_q2[q2] = zscore_scores(p2_rr_raw_by_q2.get(q2, {}))
            p2_bz_by_q2[q2] = zscore_scores(p2_bg_raw_by_q2.get(q2, {}))

    # --- 4. Query Encodings + Zero-Copy Mmap Chunk Embeddings for All 3 Dense Models ---
    all_q_texts = list(dict.fromkeys(q1_list + unique_q2))
    q_idx_map = {q: i for i, q in enumerate(all_q_texts)}
    q_embs: Dict[str, np.ndarray] = {}
    doc_mmaps: Dict[str, ShardedMmapEmbeddings] = {}
    for dname in ("ruri", "bge", "qwen"):
        enc = Encoder(EMBED_CONFIGS[dname])
        q_embs[dname] = enc.encode(all_q_texts, batch_size=128)
        del enc
        free_gpu()
        doc_mmaps[dname] = ShardedMmapEmbeddings(os.path.join(args.local_data, "index", EMB_INDICES[dname]))

    # Pre-tokenize chunk texts & build Node rows + Candidate Pair Pool
    chunk_tok_cache: Dict[int, Set[str]] = {}
    chunk_title_clean_cache: Dict[int, str] = {}

    def _get_toks(cid: int) -> Set[str]:
        if cid not in chunk_tok_cache:
            co = chunk_map.get(cid, {})
            toks = {t for t in _sudachi_tok(f"{co.get('title', '')} {co.get('text', '')}") if len(t) >= 2}
            chunk_tok_cache[cid] = toks
        return chunk_tok_cache[cid]

    def _get_ctitle(cid: int) -> str:
        if cid not in chunk_title_clean_cache:
            co = chunk_map.get(cid, {})
            chunk_title_clean_cache[cid] = clean_title(co.get("title", ""))
        return chunk_title_clean_cache[cid]

    rows_by_qid: Dict[str, List[Dict[str, Any]]] = {}
    pair_candidates_by_qid: Dict[str, List[Dict[str, Any]]] = {}
    pair_ce_requests: List[Tuple[str, int, int, str]] = []  # (qid, c1, c2, passage)

    t_feat0 = time.time()
    for it in all_items:
        qid, q1 = it["q_id"], it["question"]
        q2 = q2_by_qid[qid]
        p2_act = int(q2 != "NONE")
        supp_set = {int(c) for c in it.get("supporting_chunk_ids", [])}
        prim_cid = it.get("primary_chunk_id")

        p1_d = dict(p1_rrf[qid])
        p2_d = dict(p2_rrf_by_q2.get(q2, [])) if p2_act else {}
        p1_rz_d, p1_bz_d = p1_rz[qid], p1_bz[qid]
        p1_rr_raw_d, p1_bg_raw_d = p1_rr_raw.get(qid, {}), p1_bg_raw.get(qid, {})
        p2_rz_d = p2_rz_by_q2.get(q2, {}) if p2_act else {}
        p2_bz_d = p2_bz_by_q2.get(q2, {}) if p2_act else {}
        p2_rr_raw_d = p2_rr_raw_by_q2.get(q2, {}) if p2_act else {}
        p2_bg_raw_d = p2_bg_raw_by_q2.get(q2, {}) if p2_act else {}
        p2_rm = p2_rm_by_q2.get(q2, {}) if p2_act else {}

        p1_top = p1_cands[qid]
        p2_top = p2_cids_by_q2.get(q2, []) if p2_act else []
        merged_cids = list(dict.fromkeys(p1_top + p2_top))
        if not merged_cids:
            continue

        # Dense similarity lookup from mmap (exact for all candidates, no missing top-K!)
        qi1 = q_idx_map[q1]
        qi2 = q_idx_map[q2] if p2_act else qi1
        c_arr = np.asarray(merged_cids, dtype=np.int64)
        cid_to_idx = {cid: idx for idx, cid in enumerate(merged_cids)}
        pool_vecs_by_m: Dict[str, np.ndarray] = {}
        q1_sim_by_m: Dict[str, np.ndarray] = {}
        q2_sim_by_m: Dict[str, np.ndarray] = {}
        for dname in ("ruri", "bge", "qwen"):
            dvecs = doc_mmaps[dname].fetch(merged_cids)
            pool_vecs_by_m[dname] = dvecs
            q1_sim_by_m[dname] = dvecs @ q_embs[dname][qi1]
            q2_sim_by_m[dname] = (dvecs @ q_embs[dname][qi2]) if p2_act else np.zeros(len(merged_cids), dtype=np.float32)

        q1_sim_z = {m: z_norm_arr(arr) for m, arr in q1_sim_by_m.items()}
        q2_sim_z = {m: (z_norm_arr(arr) if p2_act else np.zeros_like(arr)) for m, arr in q2_sim_by_m.items()}

        # Title-group & within-title rank (sorted by max P1/P2 rerank z)
        p1_rb_d = p1_rb[qid]
        p2_rb_d = {c: w_r * p2_rz_d.get(c, -3.0) + w_b * p2_bz_d.get(c, -3.0) for c in p2_rz_d} if p2_act else {}
        best_rb_d = {c: max(p1_rb_d.get(c, -3.0), p2_rb_d.get(c, -3.0)) for c in merged_cids}

        title_groups: Dict[str, List[int]] = defaultdict(list)
        for c in merged_cids:
            title_groups[_get_ctitle(c)].append(c)
        within_title_rk: Dict[int, int] = {}
        same_title_cnt: Dict[int, int] = {}
        for t, grp in title_groups.items():
            grp.sort(key=lambda c: -best_rb_d[c])
            for rk, c in enumerate(grp):
                within_title_rk[c] = rk
                same_title_cnt[c] = len(grp)

        p1_top3_text = " ".join(cobj.get("text", "") for cobj in p1_top4_chunks[qid][:3])
        q1_toks = {t for t in _sudachi_tok(q1) if len(t) >= 2}
        q2_toks = {t for t in _sudachi_tok(q2) if len(t) >= 2} if p2_act else set()
        q2_bridge_toks = q2_toks - q1_toks

        t_to_id: Dict[str, int] = {}
        rows: List[Dict[str, Any]] = []
        for idx_c, cid in enumerate(merged_cids):
            cobj = chunk_map.get(cid)
            if not cobj:
                continue
            title, text = cobj.get("title", ""), cobj.get("text", "")
            ct = _get_ctitle(cid)
            ctoks = _get_toks(cid)
            tgid = t_to_id.setdefault(title, len(t_to_id))
            max_sim_q1 = max(float(q1_sim_z[m][idx_c]) for m in ("ruri", "bge", "qwen"))
            mean_sim_q1 = sum(float(q1_sim_z[m][idx_c]) for m in ("ruri", "bge", "qwen")) / 3.0
            max_sim_q2 = max(float(q2_sim_z[m][idx_c]) for m in ("ruri", "bge", "qwen")) if p2_act else 0.0
            mean_sim_q2 = (sum(float(q2_sim_z[m][idx_c]) for m in ("ruri", "bge", "qwen")) / 3.0) if p2_act else 0.0

            rows.append({
                "q_id": qid,
                "chunk_id": cid,
                "q_type": it.get("q_type", "single_hop"),
                "label_supporting": int(cid in supp_set),
                "label_primary": int(prim_cid is not None and cid == int(prim_cid)),
                "title_group_id": tgid,
                "clean_title": ct,
                "pass2_active": p2_act,
                "p1_rrf": float(p1_d.get(cid, 0.0)),
                "p2_rrf": float(p2_d.get(cid, 0.0)),
                "p1_hit_count": sum(1 for r in ("bm25", "ruri", "bge") if cid in p1_rm[qid][r]),
                "p2_hit_count": sum(1 for r in ("bm25", "ruri", "bge") if cid in p2_rm.get(r, {})),
                "p1_rerank_ruri_z": float(p1_rz_d.get(cid, -3.0)),
                "p1_rerank_bge_z": float(p1_bz_d.get(cid, -3.0)),
                "p2_rerank_ruri_z": float(p2_rz_d.get(cid, -3.0)),
                "p2_rerank_bge_z": float(p2_bz_d.get(cid, -3.0)),
                "p1_rerank_ruri_raw": float(p1_rr_raw_d.get(cid, -8.0)),
                "p1_rerank_bge_raw": float(p1_bg_raw_d.get(cid, -8.0)),
                "p2_rerank_ruri_raw": float(p2_rr_raw_d.get(cid, -8.0)),
                "p2_rerank_bge_raw": float(p2_bg_raw_d.get(cid, -8.0)),
                "within_title_rank": int(within_title_rk[cid]),
                "same_title_count": int(same_title_cnt[cid]),
                "title_in_q2": int(bool(p2_act and len(ct) >= 2 and ct in q2)),
                "title_in_p1_top3": int(bool(len(ct) >= 2 and ct in p1_top3_text and ct not in q1)),
                "q1_ruri_sim": float(q1_sim_by_m["ruri"][idx_c]),
                "q1_bge_sim": float(q1_sim_by_m["bge"][idx_c]),
                "q1_qwen_sim": float(q1_sim_by_m["qwen"][idx_c]),
                "q1_qwen_sim_z": float(q1_sim_z["qwen"][idx_c]),
                "q1_dense_spread": max_sim_q1 - mean_sim_q1,
                "q2_ruri_sim": float(q2_sim_by_m["ruri"][idx_c]),
                "q2_bge_sim": float(q2_sim_by_m["bge"][idx_c]),
                "q2_qwen_sim": float(q2_sim_by_m["qwen"][idx_c]),
                "q2_qwen_sim_z": float(q2_sim_z["qwen"][idx_c]),
                "q2_dense_spread": max_sim_q2 - mean_sim_q2,
                "q1_tok_overlap": len(q1_toks & ctoks) / max(1, len(q1_toks)),
                "q2_tok_overlap": len(q2_toks & ctoks) / max(1, len(q2_toks)) if q2_toks else 0.0,
                "title_in_q1": int(bool(title and title in q1)),
                "text_len": len(text),
            })
        rows_by_qid[qid] = rows

        # Build Pass1 x Pass2 candidate pairs for Pair LTR & Pair-CE
        if p2_act:
            p1_ranked_cids = sorted(p1_rb_d.keys(), key=lambda c: -p1_rb_d[c])[:10]
            p2_ranked_cids = sorted(p2_rb_d.keys(), key=lambda c: -p2_rb_d.get(c, -3.0))[:14]
            pair_set: List[Tuple[int, int]] = []
            seen_pairs: Set[Tuple[int, int]] = set()
            for c1 in p1_ranked_cids:
                for c2 in p2_ranked_cids:
                    if c1 == c2:
                        continue
                    key = (min(c1, c2), max(c1, c2))
                    if key not in seen_pairs:
                        seen_pairs.add(key)
                        pair_set.append((c1, c2))

            # Only backfill gold pairs for holdout training split (zero label knowledge on eval splits!)
            if it.get("_split") == "train_holdout":
                supp_in_pool = [c for c in merged_cids if c in supp_set]
                if len(supp_in_pool) >= 2:
                    for a_i in range(len(supp_in_pool)):
                        for b_i in range(a_i + 1, len(supp_in_pool)):
                            c1, c2 = supp_in_pool[a_i], supp_in_pool[b_i]
                            key = (min(c1, c2), max(c1, c2))
                            if key not in seen_pairs:
                                seen_pairs.add(key)
                                pair_set.append((c1, c2))

            if pair_set:
                idx1 = np.array([cid_to_idx[c1] for c1, _ in pair_set], dtype=np.int64)
                idx2 = np.array([cid_to_idx[c2] for _, c2 in pair_set], dtype=np.int64)
                rc_m, ds_m = {}, {}
                for dname in ("ruri", "bge", "qwen"):
                    rc, ds, _, _ = compute_centered_residual_features(
                        q_embs[dname][qi1],
                        pool_vecs_by_m[dname][idx1],
                        pool_vecs_by_m[dname][idx2],
                        pool_vecs_by_m[dname],
                    )
                    rc_m[dname], ds_m[dname] = rc, ds

                pair_recs: List[Dict[str, Any]] = []
                for pi, (c1, c2) in enumerate(pair_set):
                    co1, co2 = chunk_map[c1], chunk_map[c2]
                    ct1, ct2 = _get_ctitle(c1), _get_ctitle(c2)
                    toks1, toks2 = _get_toks(c1), _get_toks(c2)
                    pure_bridge = (toks1 & toks2) - q1_toks
                    q2_bridge_ov = len(pure_bridge & q2_bridge_toks) / max(1, len(q2_bridge_toks)) if q2_bridge_toks else 0.0
                    c1_ment_c2 = int(len(ct2) >= 2 and ct2 in co1.get("text", "") and ct2 not in q1)
                    c2_ment_c1 = int(len(ct1) >= 2 and ct1 in co2.get("text", "") and ct1 not in q1)
                    rc_mean = float(rc_m["ruri"][pi] + rc_m["bge"][pi] + rc_m["qwen"][pi]) / 3.0
                    ds_mean = float(ds_m["ruri"][pi] + ds_m["bge"][pi] + ds_m["qwen"][pi]) / 3.0
                    s1_single = float(p1_rb_d.get(c1, -3.0))
                    s2_single = float(p2_rb_d.get(c2, -3.0))
                    prio_ce = (
                        0.30 * s1_single + 0.30 * s2_single
                        + 1.50 * rc_mean + 1.50 * ds_mean
                        + 0.40 * (c1_ment_c2 or c2_ment_c1)
                        + 0.05 * min(len(pure_bridge), 10)
                    )
                    pair_recs.append({
                        "c1": int(c1),
                        "c2": int(c2),
                        "y_pair": int(c1 in supp_set and c2 in supp_set),
                        "same_title": int(ct1 == ct2 and bool(ct1)),
                        "p1_rb_c1": s1_single,
                        "p2_rb_c2": s2_single,
                        "p1_ruri_raw_c1": float(p1_rr_raw_d.get(c1, -8.0)),
                        "p2_ruri_raw_c2": float(p2_rr_raw_d.get(c2, -8.0)),
                        "p1_bge_raw_c1": float(p1_bg_raw_d.get(c1, -8.0)),
                        "p2_bge_raw_c2": float(p2_bg_raw_d.get(c2, -8.0)),
                        "rescov_ruri": float(rc_m["ruri"][pi]),
                        "rescov_bge": float(rc_m["bge"][pi]),
                        "rescov_qwen": float(rc_m["qwen"][pi]),
                        "rescov_mean": rc_mean,
                        "dspan_ruri": float(ds_m["ruri"][pi]),
                        "dspan_bge": float(ds_m["bge"][pi]),
                        "dspan_qwen": float(ds_m["qwen"][pi]),
                        "dspan_mean": ds_mean,
                        "pure_bridge_cnt": len(pure_bridge),
                        "q2_bridge_ov": float(q2_bridge_ov),
                        "c1_ment_c2": c1_ment_c2,
                        "c2_ment_c1": c2_ment_c1,
                        "pair_ce_score": -8.0,
                        "pair_ce_delta": 0.0,
                        "_prio": prio_ce,
                        "_bset": pure_bridge,
                    })

                pair_recs.sort(key=lambda r: -r["_prio"])
                for prec in pair_recs[: args.pair_ce_top_m]:
                    c1, c2 = prec["c1"], prec["c2"]
                    pair_ce_requests.append((
                        qid, c1, c2,
                        pack_pair_ce_passage(chunk_map[c1], chunk_map[c2], prec["_bset"]),
                    ))
                for prec in pair_recs:
                    prec.pop("_bset", None)
                pair_candidates_by_qid[qid] = pair_recs

    print(f"[Step9B-Feat] Node+Pair precomputed in {time.time() - t_feat0:.1f}s | Pair-CE requests={len(pair_ce_requests):,}", flush=True)

    # --- 5. Ruri Pair Cross-Encoder Scoring on Top-M Candidate Pairs ---
    if pair_ce_requests:
        q_by_qid_str = {it["q_id"]: it["question"] for it in all_items}
        ce_qs = [q_by_qid_str[qid] for qid, _, _, _ in pair_ce_requests]
        ce_ps = [psg for _, _, _, psg in pair_ce_requests]
        ruri_pair_spec = {**ruri_spec, "max_length": 768}
        raw_pair_ce = score_reranker_pairs_gpu_fast(ruri_pair_spec, ce_qs, ce_ps, batch_size=512, num_workers=4, label="F9-PairCE:Ruri")
        ce_lookup: Dict[Tuple[str, int, int], float] = {
            (qid, c1, c2): float(sc)
            for (qid, c1, c2, _), sc in zip(pair_ce_requests, raw_pair_ce)
        }
        for qid, plist in pair_candidates_by_qid.items():
            r_raw = p1_rr_raw.get(qid, {})
            r2_raw = p2_rr_raw_by_q2.get(q2_by_qid[qid], {})
            for prec in plist:
                c1, c2 = prec["c1"], prec["c2"]
                sc = ce_lookup.get((qid, c1, c2))
                if sc is not None:
                    prec["pair_ce_score"] = sc
                    best_single = max(float(r_raw.get(c1, -8.0)), float(r_raw.get(c2, -8.0)), float(r2_raw.get(c2, -8.0)))
                    prec["pair_ce_delta"] = sc - best_single
                else:
                    prec["pair_ce_score"] = max(float(r_raw.get(c1, -8.0)), float(r2_raw.get(c2, -8.0)))
                    prec["pair_ce_delta"] = 0.0

    # --- 6. Save Cache ---
    out_pkl = os.path.join(args.out_dir, f"step9b_features_{args.mode}_{args.q2_rev[:8]}.pkl")
    payload = {
        "mode": args.mode,
        "q2_rev": args.q2_rev,
        "ruri_weight": args.ruri_weight,
        "items": all_items,
        "rows_by_qid": rows_by_qid,
        "pair_candidates_by_qid": pair_candidates_by_qid,
        "q2_by_qid": q2_by_qid,
        "dense_q1_vecs_by_m_qid": None,  # doc similarities already materialized; fetch embeddings if needed for SES
    }
    # Store lightweight Ruri doc vectors per query candidate pool for Adaptive KNIT+SES diversity term
    doc_ruri_pool: Dict[str, Dict[int, np.ndarray]] = {}
    for it in all_items:
        qid = it["q_id"]
        rows = rows_by_qid.get(qid, [])
        if rows:
            cids = [int(r["chunk_id"]) for r in rows]
            vecs = doc_mmaps["ruri"].fetch(cids)
            doc_ruri_pool[qid] = {cid: vecs[i].astype(np.float16) for i, cid in enumerate(cids)}
    payload["doc_ruri_pool"] = doc_ruri_pool

    with open(out_pkl, "wb") as f:
        pickle.dump(payload, f)
    print(f"[Done] Saved Step 9B feature cache -> {out_pkl} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
