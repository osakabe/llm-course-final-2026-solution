#!/usr/bin/env python3
"""
Phase 13 Production Step 13.3: Extract Unified C3 + Full FT-BGE + Asymmetric Pair-Primary-CE Features.

Combines ALL winning Retrieval pilots:
  1. Pilot 13A C3 Pool: Pass-1 (P1=100, 3-way RRF) + Disjoint Branch-B (Q2_A != NONE) + Conditional Hop-3 (Q3), P2=80.
  2. Step 13.1 Full FT-BGE-reranker-v2-m3 alongside FT-Ruri-reranker.
  3. Step 13.2 Full Ordered Pair-Primary-CE (`max_length=768`):
     Scores BOTH forward `(c1 -> c2)` (top M=24) AND reverse `(c2 -> c1)` (top M_rev=16) pairs
     to expose asymmetric Bridge-vs-Primary signals (`pair_ce_fwd`, `pair_ce_rev`, `pair_ce_asym`).

Outputs leak-free cache for `eval_b` (1,200) + `eval_a` (450) + title-disjoint `train_holdout` (4,000):
  `step13_c3_features_out/c3_features_full_train.pkl`

Compliance (Rule 6.2): Never prints or logs raw QA text, titles, or chunk contents.
"""

import os

os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")

import argparse
from collections import defaultdict
import gc
import json
import pickle
import sys
import time
import warnings
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

warnings.filterwarnings("ignore", category=UserWarning)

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

from pilot_step13a_retrieval_450 import (  # noqa: E402
    W_RRF_3,
    build_config_node_and_pair_inputs,
    compute_recall_metrics,
    merge_ranked_cids,
    select_disjoint_p1_top4,
)
from prepare_answerer_v2_step6 import _resolve_ruri_reranker_spec, extract_eval_titles  # noqa: E402
from prepare_answerer_v3_step8 import Q2_BEST_REV, Q2_REPO, _apply_chat, resolve_existing_path  # noqa: E402
from prepare_natural_qa_corpus_match import clean_title  # noqa: E402
from step9b_extract_pair_features import (  # noqa: E402
    ShardedMmapEmbeddings,
    compute_centered_residual_features,
    ensure_local_rag_data_with_qwen,
    load_holdout_train_pool,
    load_jsonl_items,
    pack_pair_ce_passage,
)


def enrich_asym_pair_ce_and_labels(
    all_items: Sequence[Dict[str, Any]],
    rows_by_qid: Dict[str, List[Dict[str, Any]]],
    pair_cands_by_qid: Dict[str, List[Dict[str, Any]]],
    p1_rr_raw: Dict[str, Dict[int, float]],
    p2_queries_by_qid: Dict[str, List[str]],
    p2_rr_raw_by_q: Dict[str, Dict[int, float]],
    p1_rb_by_qid: Dict[str, Dict[int, float]],
    p2_rb_by_qid: Dict[str, Dict[int, float]],
    chunk_map: Dict[int, Dict[str, Any]],
    q_embs: Dict[str, np.ndarray],
    q_idx_map: Dict[str, int],
    doc_mmaps: Dict[str, ShardedMmapEmbeddings],
    tok_cache: Dict[int, Set[str]],
    ctitle_cache: Dict[int, str],
    tok_fn: Any,
    pair_ce_spec: Dict[str, Any],
    score_fn: Any,
    pair_ce_top_m: int = 24,
    pair_ce_rev_top_m: int = 16,
) -> None:
    """Apply node/pair truth labels, holdout-only gold backfill, and fwd+rev Pair-Primary-CE scores."""
    item_by_qid = {it["q_id"]: it for it in all_items}

    def _get_toks(cid: int) -> Set[str]:
        if cid not in tok_cache:
            co = chunk_map.get(cid, {})
            tok_cache[cid] = {t for t in tok_fn(f"{co.get('title', '')} {co.get('text', '')}") if len(t) >= 2}
        return tok_cache[cid]

    def _get_ct(cid: int) -> str:
        if cid not in ctitle_cache:
            ctitle_cache[cid] = clean_title(chunk_map.get(cid, {}).get("title", ""))
        return ctitle_cache[cid]

    # 1. Node truth labels + Holdout-only gold pair backfill (NEVER backfill eval splits)
    ce_reqs: List[Tuple[str, int, int, str]] = []  # (qid, c_bridge, c_prim, passage)
    seen_req: Set[Tuple[str, int, int]] = set()
    for it in all_items:
        qid, q1 = it["q_id"], it["question"]
        supp_set = {int(c) for c in it.get("supporting_chunk_ids", [])}
        prim_cid = it.get("primary_chunk_id")
        rows = rows_by_qid.get(qid, [])
        for r in rows:
            cid = int(r["chunk_id"])
            r["label_supporting"] = int(cid in supp_set)
            r["label_primary"] = int(prim_cid is not None and cid == int(prim_cid))

        plist = pair_cands_by_qid.get(qid, [])
        if it.get("_split") == "train_holdout" and len(supp_set) >= 2:
            pool_cids = [int(r["chunk_id"]) for r in rows]
            supp_in = [c for c in pool_cids if c in supp_set]
            existing = {(min(p["c1"], p["c2"]), max(p["c1"], p["c2"])) for p in plist}
            need_add: List[Tuple[int, int]] = []
            for a_i in range(len(supp_in)):
                for b_i in range(a_i + 1, len(supp_in)):
                    c1, c2 = supp_in[a_i], supp_in[b_i]
                    if (min(c1, c2), max(c1, c2)) not in existing:
                        existing.add((min(c1, c2), max(c1, c2)))
                        need_add.append((c1, c2))
            if need_add and pool_cids:
                cid_to_idx = {c: i for i, c in enumerate(pool_cids)}
                qi1 = q_idx_map[q1]
                q1_toks = {t for t in tok_fn(q1) if len(t) >= 2}
                q2_list = [q for q in p2_queries_by_qid.get(qid, []) if q and q != "NONE"]
                q2_toks = {t for t in tok_fn(" ".join(q2_list)) if len(t) >= 2} if q2_list else set()
                q2_bt = q2_toks - q1_toks
                idx1 = np.array([cid_to_idx[c1] for c1, _ in need_add], dtype=np.int64)
                idx2 = np.array([cid_to_idx[c2] for _, c2 in need_add], dtype=np.int64)
                rc_m, ds_m = {}, {}
                for dname in ("ruri", "bge", "qwen"):
                    pvecs = doc_mmaps[dname].fetch(pool_cids)
                    rc, ds, _, _ = compute_centered_residual_features(q_embs[dname][qi1], pvecs[idx1], pvecs[idx2], pvecs)
                    rc_m[dname], ds_m[dname] = rc, ds
                r1_raw = p1_rr_raw.get(qid, {})
                b1_d = p1_rb_by_qid.get(qid, {})
                b2_d = p2_rb_by_qid.get(qid, {})
                for pi, (c1, c2) in enumerate(need_add):
                    co1, co2 = chunk_map[c1], chunk_map[c2]
                    ct1, ct2 = _get_ct(c1), _get_ct(c2)
                    pb = (_get_toks(c1) & _get_toks(c2)) - q1_toks
                    q2_bov = len(pb & q2_bt) / max(1, len(q2_bt)) if q2_bt else 0.0
                    c1m2 = int(len(ct2) >= 2 and ct2 in co1.get("text", "") and ct2 not in q1)
                    c2m1 = int(len(ct1) >= 2 and ct1 in co2.get("text", "") and ct1 not in q1)
                    rc_mean = float(rc_m["ruri"][pi] + rc_m["bge"][pi] + rc_m["qwen"][pi]) / 3.0
                    ds_mean = float(ds_m["ruri"][pi] + ds_m["bge"][pi] + ds_m["qwen"][pi]) / 3.0
                    plist.append({
                        "c1": int(c1), "c2": int(c2), "y_pair": 1,
                        "same_title": int(ct1 == ct2 and bool(ct1)),
                        "p1_rb_c1": float(b1_d.get(c1, -3.0)), "p2_rb_c2": float(b2_d.get(c2, -3.0)),
                        "p1_ruri_raw_c1": float(r1_raw.get(c1, -8.0)), "p2_ruri_raw_c2": -8.0,
                        "p1_bge_raw_c1": -8.0, "p2_bge_raw_c2": -8.0,
                        "rescov_ruri": float(rc_m["ruri"][pi]), "rescov_bge": float(rc_m["bge"][pi]),
                        "rescov_qwen": float(rc_m["qwen"][pi]), "rescov_mean": rc_mean,
                        "dspan_ruri": float(ds_m["ruri"][pi]), "dspan_bge": float(ds_m["bge"][pi]),
                        "dspan_qwen": float(ds_m["qwen"][pi]), "dspan_mean": ds_mean,
                        "pure_bridge_cnt": len(pb), "q2_bridge_ov": float(q2_bov),
                        "c1_ment_c2": c1m2, "c2_ment_c1": c2m1,
                        "pair_ce_score": -8.0, "pair_ce_delta": 0.0,
                        "_prio": 99.0,
                    })

        for p in plist:
            c1, c2 = int(p["c1"]), int(p["c2"])
            p["y_pair"] = int(c1 in supp_set and c2 in supp_set)

        plist.sort(key=lambda r: -float(r.get("_prio", 0.0)))
        q1_toks = {t for t in tok_fn(q1) if len(t) >= 2}
        for pi, p in enumerate(plist[: max(pair_ce_top_m, pair_ce_rev_top_m)]):
            c1, c2 = int(p["c1"]), int(p["c2"])
            if c1 not in chunk_map or c2 not in chunk_map:
                continue
            bt = (_get_toks(c1) & _get_toks(c2)) - q1_toks
            if pi < pair_ce_top_m and (qid, c1, c2) not in seen_req:
                seen_req.add((qid, c1, c2))
                ce_reqs.append((qid, c1, c2, pack_pair_ce_passage(chunk_map[c1], chunk_map[c2], bt)))
            if pi < pair_ce_rev_top_m and (qid, c2, c1) not in seen_req:
                seen_req.add((qid, c2, c1))
                ce_reqs.append((qid, c2, c1, pack_pair_ce_passage(chunk_map[c2], chunk_map[c1], bt)))

    ce_lookup: Dict[Tuple[str, int, int], float] = {}
    if ce_reqs:
        qs = [item_by_qid[qid]["question"] for qid, _, _, _ in ce_reqs]
        ps = [psg for _, _, _, psg in ce_reqs]
        scores = score_fn(pair_ce_spec, qs, ps, batch_size=512, num_workers=4, label="Step13.3-PairPrimaryCE")
        ce_lookup = {(qid, a, b): float(sc) for (qid, a, b, _), sc in zip(ce_reqs, scores)}

    for qid, plist in pair_cands_by_qid.items():
        r1_raw = p1_rr_raw.get(qid, {})
        q2_list = [q for q in p2_queries_by_qid.get(qid, []) if q and q != "NONE"]
        r2_raw_list = [p2_rr_raw_by_q.get(q, {}) for q in q2_list]
        for p in plist:
            c1, c2 = int(p["c1"]), int(p["c2"])
            best_s = max(
                [float(r1_raw.get(c1, -8.0)), float(r1_raw.get(c2, -8.0))]
                + [float(d.get(c2, -8.0)) for d in r2_raw_list]
                + [float(d.get(c1, -8.0)) for d in r2_raw_list]
            )
            sc_f = ce_lookup.get((qid, c1, c2))
            sc_r = ce_lookup.get((qid, c2, c1))
            f_val = sc_f if sc_f is not None else max(float(r1_raw.get(c1, -8.0)), max([float(d.get(c2, -8.0)) for d in r2_raw_list] or [-8.0]))
            r_val = sc_r if sc_r is not None else f_val
            m_val = max(f_val, r_val) if (sc_f is not None or sc_r is not None) else f_val
            p["pair_ce_score"] = f_val
            p["pair_ce_delta"] = (m_val - best_s) if (sc_f is not None or sc_r is not None) else 0.0
            p["pair_ce_rev"] = r_val
            p["pair_ce_max"] = m_val
            p["pair_ce_asym"] = (f_val - r_val) if (sc_f is not None and sc_r is not None) else 0.0


def run_self_test() -> None:
    items = [{"q_id": "q1", "_split": "eval_b", "question": "Q", "supporting_chunk_ids": [1, 2], "primary_chunk_id": 2}]
    rows = {"q1": [{"chunk_id": 1}, {"chunk_id": 2}]}
    pairs = {"q1": [{"c1": 1, "c2": 2, "_prio": 1.0}]}
    cmap = {1: {"chunk_id": 1, "title": "A", "text": "Bridge sentence"}, 2: {"chunk_id": 2, "title": "B", "text": "Primary answer"}}

    def _fake_score(spec, qs, ps, **kw):
        return [3.5 if "関連資料: B" in p else -1.2 for p in ps]

    enrich_asym_pair_ce_and_labels(
        items, rows, pairs, {"q1": {1: 0.5, 2: 0.2}}, {"q1": []}, {}, {}, {},
        cmap, {}, {}, {}, {}, {}, lambda s: s.split(), {"model": "x"}, _fake_score,
        pair_ce_top_m=4, pair_ce_rev_top_m=4,
    )
    pr = pairs["q1"][0]
    assert pr["y_pair"] == 1 and pr["pair_ce_score"] == 3.5 and pr["pair_ce_rev"] == -1.2 and pr["pair_ce_asym"] > 4.0
    print("STEP13_3_EXTRACT_C3_FEATURES_SELF_TEST_PASSED", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 13.3: Extract C3 + Full FT-BGE + Pair-Primary-CE Features")
    parser.add_argument("--local_data", default="/content/rag_data")
    parser.add_argument(
        "--eval_b",
        default="/content/drive/MyDrive/llm2026-final/Productions20261118/Phase4_train_p3_q2_grpo/Phase4_train_p3_q2_grpo/rag_eval_1200.jsonl",
    )
    parser.add_argument("--eval_nat", default="")
    parser.add_argument("--train_pool", default="")
    parser.add_argument("--nat_extra", default="")
    parser.add_argument(
        "--p2_ruri_dir",
        default="/content/drive/MyDrive/llm2026-final/Productions20261118/Phase3_train_answerer_model/Phase3_train_p1_answerer/p2_reranker_model/best_ruri_reranker",
    )
    parser.add_argument(
        "--ft_bge_dir",
        default="/content/drive/MyDrive/llm2026-final/Productions20261118/Phase7_Next_Steps/step13_1_full_bge_out/best_ft_bge_reranker",
    )
    parser.add_argument(
        "--pair_ce_dir",
        default="/content/drive/MyDrive/llm2026-final/Productions20261118/Phase7_Next_Steps/step13_2_full_pair_ce_out/best_pair_primary_ce",
    )
    parser.add_argument(
        "--out_dir",
        default="/content/drive/MyDrive/llm2026-final/Productions20261118/Phase7_Next_Steps/step13_c3_features_out",
    )
    parser.add_argument("--q2_repo", default=Q2_REPO)
    parser.add_argument("--q2_rev", default=Q2_BEST_REV)
    parser.add_argument("--ruri_weight", type=float, default=0.55)
    parser.add_argument("--max_train_2hop", type=int, default=3000)
    parser.add_argument("--max_train_nat", type=int, default=1000)
    parser.add_argument("--pair_ce_top_m", type=int, default=24)
    parser.add_argument("--pair_ce_rev_top_m", type=int, default=16)
    parser.add_argument("--download_if_missing", action="store_true", help="Auto-download RAG chunks & indices if missing (default ON unless --no_download)")
    parser.add_argument("--no_download", action="store_true", help="Fail instead of downloading missing RAG data/indices into --local_data")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--self_test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        run_self_test()
        return

    t0 = time.time()
    os.makedirs(args.out_dir, exist_ok=True)
    bge_summary = os.path.join(os.path.dirname(args.ft_bge_dir), "step13_1_summary.json")
    if os.path.basename(args.ft_bge_dir) == "best_ft_bge_reranker" and not os.path.isfile(bge_summary) and "step13_1_full_bge_out" in args.ft_bge_dir:
        raise FileNotFoundError(f"Step 13.1 did not finish ({bge_summary} missing). Re-run step13_1_train_full_bge_reranker.py first.")
    pce_summary = os.path.join(os.path.dirname(args.pair_ce_dir), "step13_2_summary.json")
    if os.path.basename(args.pair_ce_dir) == "best_pair_primary_ce" and "step13_2_full_pair_ce_out" in args.pair_ce_dir and not os.path.isfile(pce_summary):
        raise FileNotFoundError(f"Step 13.2 did not finish ({pce_summary} missing). Run step13_2_train_full_pair_primary_ce.py first.")
    ensure_local_rag_data_with_qwen(args.local_data, download_if_missing=not args.no_download)

    eval_nat_path = args.eval_nat or resolve_existing_path([
        "/content/drive/MyDrive/llm2026-final/Productions20261118/Phase7_Next_Steps/features_natural_core/natural_qa_matched_v1/eval_natural_core.jsonl",
        "/content/drive/MyDrive/llm2026-final/Productions20261118/Phase7_Next_Steps/natural_qa_matched_v1/eval_natural_core.jsonl",
    ])
    nat_extra_path = args.nat_extra or resolve_existing_path([
        "/content/drive/MyDrive/llm2026-final/Productions20261118/Phase7_Next_Steps/features_natural_core/natural_qa_matched_v1/train_natural_qa_extra.jsonl",
        "/content/drive/MyDrive/llm2026-final/Productions20261118/Phase7_Next_Steps/natural_qa_matched_v1/train_natural_qa_extra.jsonl",
    ])
    train_pool_path = args.train_pool or resolve_existing_path([
        "/content/drive/MyDrive/llm2026-final/Productions20261118/Phase4_train_p3_q2_grpo/Phase4_train_p3_q2_grpo/production_v3_train_splits/rag_ltr_train_pool.jsonl",
        "/content/drive/MyDrive/llm2026-final/Productions20261118/Phase1_Data_Synthesis/Phase1i_prepare_v3_train_pool/production_v3_train_splits/rag_ltr_train_pool.jsonl",
    ])

    eval_b = load_jsonl_items(args.eval_b)
    eval_a = load_jsonl_items(eval_nat_path)
    for it in eval_b:
        it["_split"] = "eval_b"
    for it in eval_a:
        it["_split"] = "eval_a"

    from benchmark_rag_retrieval import BM25Searcher, ChunkStore, EMBED_CONFIGS, EMB_INDICES, RERANKER_CONFIGS, Encoder, free_gpu, search_dense_index
    from prepare_p1_answerer_data import _sudachi_tok, run_bm25_gpu_batch, score_reranker_pairs_gpu_fast, zscore_scores
    from prepare_phase2b_q2_sft_data import format_q2_sft_prompt
    from prepare_q2_v2_step7 import clean_q2_candidate, select_p1_top4_prompt_chunks, weighted_rrf_fuse
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    store = ChunkStore(os.path.join(args.local_data, "data", "chunks"), os.path.join(args.local_data, "index"))
    forb_titles = extract_eval_titles([args.eval_b, eval_nat_path])
    forb_qs = {" ".join((it.get("question") or "").split()).lower() for it in eval_b + eval_a}
    train_hold = load_holdout_train_pool(
        train_pool_path, nat_extra_path, forb_titles, forb_qs, store,
        max_2hop=args.max_train_2hop, max_nat=args.max_train_nat, seed=args.seed,
    )
    for it in train_hold:
        it["_split"] = "train_holdout"

    all_items = eval_b + eval_a + train_hold
    print(f"[Step13.3] Total items: eval_b={len(eval_b)}, eval_a={len(eval_a)}, train_holdout={len(train_hold)}", flush=True)

    # --- 1. Pass 1 Search (3-way RRF, P1=100) + FT-Ruri & Full FT-BGE Rerank ---
    q1_list = list(dict.fromkeys(x["question"] for x in all_items))
    bm25 = BM25Searcher(os.path.join(args.local_data, "index", "bm25-sudachi-c"))
    p1_bm25 = run_bm25_gpu_batch(bm25, q1_list, k=150, batch_size=512)
    del bm25
    free_gpu()
    p1_dense = {
        dname: search_dense_index(
            os.path.join(args.local_data, "index", EMB_INDICES[dname]), EMBED_CONFIGS[dname],
            q1_list, top_k=150, embed_bs=256, name=f"s13_3_p1_{dname}",
        )
        for dname in ("ruri", "bge")
    }

    p1_rrf, p1_rm, p1_100 = {}, {}, {}
    need_cids: Set[int] = set()
    for it in all_items:
        qid, q1 = it["q_id"], it["question"]
        per3 = {"bm25": p1_bm25.get(q1, []), "ruri": p1_dense["ruri"].get(q1, []), "bge": p1_dense["bge"].get(q1, [])}
        p1_rm[qid] = {r: {int(c): rk for rk, (c, _) in enumerate(lst, 1)} for r, lst in per3.items()}
        fused = weighted_rrf_fuse(per3, W_RRF_3, k=60)
        p1_rrf[qid] = fused
        p1_100[qid] = [c for c, _ in fused[:100]]
        need_cids.update(p1_100[qid])

    chunk_map = {int(c["chunk_id"]): c for c in store.get_chunks(sorted(need_cids))}

    p1_meta, p1_qs, p1_ps = [], [], []
    for it in all_items:
        qid, q1 = it["q_id"], it["question"]
        for c in p1_100[qid]:
            co = chunk_map.get(c)
            if co:
                p1_meta.append((qid, c))
                p1_qs.append(q1)
                p1_ps.append(f"{co['title']}\n{co['text']}")

    ruri_spec = _resolve_ruri_reranker_spec(RERANKER_CONFIGS["ruri"], args.p2_ruri_dir)
    if not os.path.isdir(args.ft_bge_dir):
        raise FileNotFoundError(f"Missing Full FT-BGE dir: {args.ft_bge_dir}; run step13_1_train_full_bge_reranker.py first")
    bge_spec = {"model": args.ft_bge_dir, "revision": None, "max_length": 512, "batch_size": 128}
    pair_ce_spec = (
        {"model": args.pair_ce_dir, "revision": None, "max_length": 768, "batch_size": 128}
        if os.path.isdir(args.pair_ce_dir)
        else {**ruri_spec, "max_length": 768}
    )

    p1_ruri_l = score_reranker_pairs_gpu_fast(ruri_spec, p1_qs, p1_ps, batch_size=1024, num_workers=4, label="S13.3-P1:Ruri")
    p1_bge_l = score_reranker_pairs_gpu_fast(bge_spec, p1_qs, p1_ps, batch_size=1024, num_workers=4, label="S13.3-P1:FTBGE")
    del p1_qs, p1_ps
    free_gpu()

    p1_rr_raw, p1_bg_raw = defaultdict(dict), defaultdict(dict)
    for (qid, cid), sr, sb in zip(p1_meta, p1_ruri_l, p1_bge_l):
        p1_rr_raw[qid][cid], p1_bg_raw[qid][cid] = float(sr), float(sb)

    w_r, w_b = float(args.ruri_weight), 1.0 - float(args.ruri_weight)
    p1_ranked, top4_a, p1_rb_map = {}, {}, {}
    for it in all_items:
        qid = it["q_id"]
        rz = zscore_scores(p1_rr_raw[qid])
        bz = zscore_scores(p1_bg_raw[qid])
        rb = {c: w_r * rz.get(c, 0.0) + w_b * bz.get(c, 0.0) for c in rz}
        p1_rb_map[qid] = rb
        rk = [c for c, _ in sorted(rb.items(), key=lambda kv: (-kv[1], kv[0]))]
        p1_ranked[qid] = rk
        top4_a[qid] = select_p1_top4_prompt_chunks(rk, chunk_map, title_cap=2, top_n=4)

    # --- 2. Q2 Branch A + Disjoint Branch B ---
    tok_q2 = AutoTokenizer.from_pretrained(args.q2_repo, revision=args.q2_rev)
    llm_q2 = LLM(
        model=args.q2_repo, revision=args.q2_rev, dtype="bfloat16", max_model_len=2048,
        gpu_memory_utilization=0.45, enforce_eager=True, limit_mm_per_prompt={"image": 0, "video": 0}, seed=args.seed,
    )

    def _run_q2(prompts: Sequence[str]) -> List[str]:
        if not prompts:
            return []
        up = list(dict.fromkeys(prompts))
        outs = llm_q2.generate([_apply_chat(tok_q2, p) for p in up], SamplingParams(temperature=0.0, max_tokens=48), use_tqdm=False)
        mp = {p: o.outputs[0].text for p, o in zip(up, outs)}
        return [mp[p] for p in prompts]

    outs_a = _run_q2([format_q2_sft_prompt(it["question"], top4_a[it["q_id"]]) for it in all_items])
    q2_a = {it["q_id"]: (clean_q2_candidate(o, it["question"]) or "NONE") for it, o in zip(all_items, outs_a)}

    b_qids, b_prompts = [], []
    for it in all_items:
        qid, q1 = it["q_id"], it["question"]
        if q2_a[qid] != "NONE":
            ex_t = {clean_title(top4_a[qid][0].get("title", ""))} if top4_a[qid] else set()
            dis4 = select_disjoint_p1_top4(p1_ranked[qid], chunk_map, ex_t, title_cap=1, top_n=4)
            if dis4:
                b_qids.append(qid)
                b_prompts.append(format_q2_sft_prompt(q1, dis4))
    outs_b = _run_q2(b_prompts)
    q1_lk = {it["q_id"]: it["question"] for it in all_items}
    q2_b = {qid: (clean_q2_candidate(o, q1_lk[qid]) or "NONE") for qid, o in zip(b_qids, outs_b)}

    try:
        from vllm.distributed.parallel_state import destroy_distributed_environment, destroy_model_parallel
        destroy_model_parallel()
        destroy_distributed_environment()
    except Exception:
        pass
    del llm_q2
    free_gpu()

    def _search_and_rerank(q_list: Sequence[str], top_k: int, tag: str):
        if not q_list:
            return {}, {}, {}, {}
        bm = BM25Searcher(os.path.join(args.local_data, "index", "bm25-sudachi-c"))
        b_res = run_bm25_gpu_batch(bm, q_list, k=top_k, batch_size=512)
        del bm
        free_gpu()
        d_res = {
            dname: search_dense_index(
                os.path.join(args.local_data, "index", EMB_INDICES[dname]), EMBED_CONFIGS[dname],
                q_list, top_k=top_k, embed_bs=256, name=f"{tag}_{dname}",
            )
            for dname in ("ruri", "bge")
        }
        rrf_d, rm_d = {}, {}
        fetch: Set[int] = set()
        for q in q_list:
            per3 = {"bm25": b_res.get(q, []), "ruri": d_res["ruri"].get(q, []), "bge": d_res["bge"].get(q, [])}
            rm_d[q] = {r: {int(c): rk for rk, (c, _) in enumerate(lst, 1)} for r, lst in per3.items()}
            rrf_d[q] = weighted_rrf_fuse(per3, W_RRF_3, k=60)[:top_k]
            for c, _ in rrf_d[q]:
                if c not in chunk_map:
                    fetch.add(c)
        if fetch:
            for co in store.get_chunks(sorted(fetch)):
                chunk_map[int(co["chunk_id"])] = co

        f_meta, f_qs, f_ps = [], [], []
        for q in q_list:
            for c, _ in rrf_d[q]:
                co = chunk_map.get(c)
                if co:
                    f_meta.append((q, c))
                    f_qs.append(q)
                    f_ps.append(f"{co['title']}\n{co['text']}")
        rr_raw, bg_raw = defaultdict(dict), defaultdict(dict)
        if f_meta:
            sr_l = score_reranker_pairs_gpu_fast(ruri_spec, f_qs, f_ps, batch_size=1024, num_workers=4, label=f"{tag}:Ruri")
            sb_l = score_reranker_pairs_gpu_fast(bge_spec, f_qs, f_ps, batch_size=1024, num_workers=4, label=f"{tag}:FTBGE")
            free_gpu()
            for (q, c), sr, sb in zip(f_meta, sr_l, sb_l):
                rr_raw[q][c], bg_raw[q][c] = float(sr), float(sb)
        return rrf_d, rm_d, rr_raw, bg_raw

    # --- 3. Pass 2 + Conditional Hop-3 (Q3) ---
    u_p2 = list(dict.fromkeys(q for q in (list(q2_a.values()) + list(q2_b.values())) if q and q != "NONE"))
    print(f"[Step13.3] Unique Pass-2 queries: {len(u_p2):,} (Branch-B active={len(b_qids):,})", flush=True)
    p2_rrf, p2_rm, p2_rr_raw, p2_bg_raw = _search_and_rerank(u_p2, top_k=80, tag="S13.3-P2")

    q3_reqs: List[Tuple[str, str, str]] = []
    for it in all_items:
        qid, q1 = it["q_id"], it["question"]
        if q2_a[qid] == "NONE":
            continue
        seen_t = {clean_title(c.get("title", "")) for c in top4_a[qid]}
        c_sc: Dict[int, float] = {}
        for q in (q2_a[qid], q2_b.get(qid, "NONE")):
            if q == "NONE":
                continue
            rz = zscore_scores(p2_rr_raw.get(q, {}))
            bz = zscore_scores(p2_bg_raw.get(q, {}))
            for c in rz:
                c_sc[c] = max(c_sc.get(c, -9.0), w_r * rz.get(c, 0.0) + w_b * bz.get(c, 0.0))
        new_c = [c for c, _ in sorted(c_sc.items(), key=lambda kv: -kv[1]) if clean_title(chunk_map[c].get("title", "")) not in seen_t]
        if new_c:
            q3_reqs.append((qid, q1, format_q2_sft_prompt(q1, top4_a[qid][:2] + [chunk_map[c] for c in new_c[:2]])))

    q3_map: Dict[str, str] = {}
    if q3_reqs:
        llm_q2 = LLM(
            model=args.q2_repo, revision=args.q2_rev, dtype="bfloat16", max_model_len=2048,
            gpu_memory_utilization=0.45, enforce_eager=True, limit_mm_per_prompt={"image": 0, "video": 0}, seed=args.seed,
        )
        outs3 = _run_q2([p for _, _, p in q3_reqs])
        for (qid, q1, _), o3 in zip(q3_reqs, outs3):
            qc = clean_q2_candidate(o3, q1) or "NONE"
            if qc != "NONE":
                q3_map[qid] = qc
        try:
            from vllm.distributed.parallel_state import destroy_distributed_environment, destroy_model_parallel
            destroy_model_parallel()
            destroy_distributed_environment()
        except Exception:
            pass
        del llm_q2
        free_gpu()

    u_p3 = list(dict.fromkeys(q for q in q3_map.values() if q not in p2_rrf))
    if u_p3:
        r3, m3, rr3, bg3 = _search_and_rerank(u_p3, top_k=80, tag="S13.3-P3")
        p2_rrf.update(r3)
        p2_rm.update(m3)
        p2_rr_raw.update(rr3)
        p2_bg_raw.update(bg3)
    store.close()

    # --- 4. Merge C3 Pass-2 Candidates & Encode 3 Dense Query Sets ---
    p2_qs_by_qid, p2_cands_by_qid, p2_rrf_by_qid, p2_rm_by_qid = {}, {}, {}, {}
    p2_rb_by_qid: Dict[str, Dict[int, float]] = {}
    for it in all_items:
        qid = it["q_id"]
        qs = [q for q in (q2_a[qid], q2_b.get(qid, "NONE"), q3_map.get(qid, "NONE")) if q and q != "NONE"]
        p2_qs_by_qid[qid] = qs
        if not qs:
            p2_cands_by_qid[qid], p2_rrf_by_qid[qid], p2_rm_by_qid[qid], p2_rb_by_qid[qid] = [], {}, {}, {}
            continue
        p2_cands_by_qid[qid] = merge_ranked_cids([[c for c, _ in p2_rrf.get(q, [])] for q in qs], cap=140)
        rrf_m: Dict[int, float] = {}
        rm_m: Dict[str, Dict[int, int]] = {r: {} for r in ("bm25", "ruri", "bge")}
        rb_q: Dict[int, float] = {}
        for q in qs:
            for c, sc in p2_rrf.get(q, []):
                if sc > rrf_m.get(c, -1.0):
                    rrf_m[c] = sc
            for r in ("bm25", "ruri", "bge"):
                for c, rk in p2_rm.get(q, {}).get(r, {}).items():
                    if rk < rm_m[r].get(c, 10**9):
                        rm_m[r][c] = rk
            rz = zscore_scores(p2_rr_raw.get(q, {}))
            bz = zscore_scores(p2_bg_raw.get(q, {}))
            for c in rz:
                v = w_r * rz.get(c, 0.0) + w_b * bz.get(c, 0.0)
                if v > rb_q.get(c, -9.0):
                    rb_q[c] = v
        p2_rrf_by_qid[qid], p2_rm_by_qid[qid], p2_rb_by_qid[qid] = rrf_m, rm_m, rb_q

    all_q_texts = list(dict.fromkeys(q1_list + [q for qs in p2_qs_by_qid.values() for q in qs]))
    q_idx_map = {q: i for i, q in enumerate(all_q_texts)}
    q_embs, doc_mmaps = {}, {}
    for dname in ("ruri", "bge", "qwen"):
        enc = Encoder(EMBED_CONFIGS[dname])
        q_embs[dname] = enc.encode(all_q_texts, batch_size=128)
        del enc
        free_gpu()
        doc_mmaps[dname] = ShardedMmapEmbeddings(os.path.join(args.local_data, "index", EMB_INDICES[dname]))

    # --- 5. Build Node + Pair Features & Score Forward/Reverse Pair-Primary-CE ---
    tok_cache: Dict[int, Set[str]] = {}
    ct_cache: Dict[int, str] = {}
    rows_by_qid, pair_cands_by_qid, _ = build_config_node_and_pair_inputs(
        all_items, p1_100, p1_rrf, p1_rm, p2_qs_by_qid, p2_cands_by_qid, p2_rrf_by_qid, p2_rm_by_qid,
        p1_rr_raw, p1_bg_raw, p2_rr_raw, p2_bg_raw, chunk_map, tok_cache, ct_cache,
        q_embs, q_idx_map, doc_mmaps, _sudachi_tok, ruri_weight=args.ruri_weight, pair_ce_top_m=0,
    )
    enrich_asym_pair_ce_and_labels(
        all_items, rows_by_qid, pair_cands_by_qid, p1_rr_raw, p2_qs_by_qid, p2_rr_raw,
        p1_rb_map, p2_rb_by_qid, chunk_map, q_embs, q_idx_map, doc_mmaps, tok_cache, ct_cache,
        _sudachi_tok, pair_ce_spec, score_reranker_pairs_gpu_fast,
        pair_ce_top_m=args.pair_ce_top_m, pair_ce_rev_top_m=args.pair_ce_rev_top_m,
    )
    free_gpu()

    doc_ruri_pool = {
        it["q_id"]: {int(r["chunk_id"]): v.astype(np.float16) for r, v in zip(rows_by_qid[it["q_id"]], doc_mmaps["ruri"].fetch([int(r["chunk_id"]) for r in rows_by_qid[it["q_id"]]]))}
        for it in all_items if rows_by_qid.get(it["q_id"])
    }

    eval_items = eval_b + eval_a
    pool_map = {it["q_id"]: {int(r["chunk_id"]) for r in rows_by_qid.get(it["q_id"], [])} for it in eval_items}
    top7_dummy = {it["q_id"]: list(pool_map[it["q_id"]])[:7] for it in eval_items}
    pool_rec = compute_recall_metrics(eval_items, pool_map, top7_dummy)
    print(f"[Step13.3 C3 Pool Oracle Recall (1,650 Eval)] AxA={pool_rec['axis_a']['pool_both']:.4f} | AxB={pool_rec['axis_b']['pool_both']:.4f} | bs={pool_rec['bridge_strict']['pool_both']:.4f} | bn={pool_rec['bridge_normal']['pool_both']:.4f}", flush=True)

    out_pkl = os.path.join(args.out_dir, "c3_features_full_train.pkl")
    with open(out_pkl, "wb") as f:
        pickle.dump(
            {
                "mode": "c3_full_train",
                "q2_rev": args.q2_rev,
                "ruri_weight": args.ruri_weight,
                "ft_bge_dir": args.ft_bge_dir,
                "pair_ce_dir": pair_ce_spec["model"],
                "items": all_items,
                "rows_by_qid": rows_by_qid,
                "pair_candidates_by_qid": pair_cands_by_qid,
                "q2_by_qid": {q: "|".join(p2_qs_by_qid[q]) if p2_qs_by_qid[q] else "NONE" for q in p2_qs_by_qid},
                "p2_queries_by_qid": p2_qs_by_qid,
                "doc_ruri_pool": doc_ruri_pool,
            },
            f,
        )
    out_json = os.path.join(args.out_dir, "c3_pool_recall_summary.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump({"pool_recall_1650": pool_rec, "out_pkl": out_pkl, "elapsed_sec": round(time.time() - t0, 2)}, f, ensure_ascii=False, indent=2)
    print(f"[Done] Saved Step 13.3 C3 features -> {out_pkl} ({time.time() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
