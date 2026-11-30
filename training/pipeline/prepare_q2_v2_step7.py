#!/usr/bin/env python3
"""
Phase 7 Step 7 Stage 1: G4 Batch Full-Pipeline Q2 Data Preparation (SFT + GRPO).

1. Loads all 2-hop items from `rag_ltr_train_pool.jsonl` (~38k) + `train_natural_qa_extra.jsonl`
   (`rule_linked_*` ~1.6k + natural 1-hop ~10.8k) + balanced synthetic 1-hop, with zero title/question
   overlap against `rag_eval_1200.jsonl` and `eval_natural_core.jsonl`, plus title-disjoint train/val split.
2. Reproduces production Pass-1 retrieval (`ruri_weight=0.55`, GPU BM25 + Ruri/BGE Dense -> Weighted RRF
   -> P2 Fine-tuned Ruri + BGE Reranker) and builds Q2 Top-4 prompts (`title_cap=2`, max 360 chars/chunk).
3. Labels `covered`:
   - `covered=False`: one or more `supporting_chunk_ids` missing from `P1_Top5`.
   - `covered=True`: all `supporting_chunk_ids` already present in `P1_Top5` (and for strict 2-hop NONE,
     prefer items clearly covered in `P1_Top4`).
4. For all `covered=False` items, runs vLLM (`haruaki-lab/qwen3.5-0.8b-rag-q2-generator` @ `9d173705`,
   `temperature=1.0`, `top_p=0.95`, `n=8`) to sample candidate Q2 queries.
5. Runs G4 batch Pass-2 retrieval (BM25 + Ruri/BGE Dense -> Weighted RRF) across all unique candidates,
   reranks promising missing-hit candidates with P2 Ruri + BGE Reranker, and scores with `Old_Phase5_Bundle_e3351560`
   (`ruri_weight=0.55`, `w_lr=0.45`, `K=5/7`) to select the best Q2 per item.
6. Builds balanced SFT dataset (all winning Q2 items + ratio-matched strict NONE from natural/synthetic 1-hop
   and covered 2-hop) and GRPO dataset (70% hard covered=False + 30% strict covered=True NONE).

Compliance (Rule 6.2): Never prints raw QA text, titles, or chunk contents.
"""

import argparse
from collections import Counter, defaultdict
import gc
import json
import math
import os
import pickle
import random
import re
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
HANDOFF_SCRIPTS_DIR = "/content/drive/MyDrive/llm2026-final/antigravity20261118/0_handoff/scripts"
LOCAL_HANDOFF_DIR = r"g:\マイドライブ\llm2026-final\antigravity20261118\0_handoff\scripts"
for _p in (SCRIPT_DIR, HANDOFF_SCRIPTS_DIR, LOCAL_HANDOFF_DIR):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

from benchmark_rag_retrieval import (
    BM25Searcher,
    ChunkStore,
    EMBED_CONFIGS,
    EMB_INDICES,
    RERANKER_CONFIGS,
    free_gpu,
    search_dense_index,
)
from prepare_p1_answerer_data import (
    _sudachi_tok,
    run_bm25_gpu_batch,
    score_reranker_pairs_gpu_fast,
    zscore_scores,
)
from prepare_phase2b_q2_sft_data import QUERY_GEN_INSTRUCTION, format_q2_sft_prompt
from prepare_answerer_v2_step6 import (
    _ensure_local_rag_data,
    _resolve_ruri_reranker_spec,
    clean_title,
    extract_eval_titles,
)
from train_lean_ltr_v2 import build_phase5_30_features, predict_bundle_scores, slot_rank, z_norm_arr


def load_forbidden_eval_titles_and_qs(eval_paths: Sequence[str]) -> Tuple[Set[str], Set[str]]:
    titles = extract_eval_titles(eval_paths)
    qs: Set[str] = set()
    for p in eval_paths:
        if not p or not os.path.isfile(p):
            continue
        with open(p, encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if s:
                    q = (json.loads(s).get("question") or "").strip()
                    if q:
                        qs.add(" ".join(q.split()).lower())
    return titles, qs


BASE_Q2_REPO = "haruaki-lab/qwen3.5-0.8b-rag-q2-generator"
GRPO_Q2_REV = "9d1737051295187d705d66a4d1b46af905609a31"
PHASE5_LTR_REV = "e3351560da63dcd74cb1cbb0cdf12b7bfc63d92a"

W_RRF = {"bm25": 2.2, "bge": 1.3, "ruri": 1.0}


def weighted_rrf_fuse(
    per_ret: Dict[str, List[Tuple[int, float]]],
    weights: Dict[str, float] = W_RRF,
    k: int = 60,
) -> List[Tuple[int, float]]:
    scores: Dict[int, float] = {}
    for rname, lst in per_ret.items():
        w = float(weights.get(rname, 1.0))
        for rk, (cid, _) in enumerate(lst, 1):
            ic = int(cid)
            scores[ic] = scores.get(ic, 0.0) + w / (k + rk)
    return sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))


def select_p1_top4_prompt_chunks(
    ranked_p1: Sequence[int],
    chunk_map: Dict[int, Dict[str, Any]],
    title_cap: int = 2,
    top_n: int = 4,
) -> List[Dict[str, Any]]:
    sel: List[Dict[str, Any]] = []
    tcnt: Dict[str, int] = {}
    for cid in ranked_p1:
        c = chunk_map.get(int(cid))
        if not c:
            continue
        t = (c.get("title") or "").strip()
        if title_cap > 0 and t:
            if tcnt.get(t, 0) >= title_cap:
                continue
            tcnt[t] = tcnt.get(t, 0) + 1
        sel.append(c)
        if len(sel) >= top_n:
            break
    if len(sel) < top_n:
        seen = {int(c["chunk_id"]) for c in sel}
        for cid in ranked_p1:
            ic = int(cid)
            if ic not in seen and ic in chunk_map:
                sel.append(chunk_map[ic])
                seen.add(ic)
                if len(sel) >= top_n:
                    break
    return sel


def clean_q2_candidate(raw_text: str, q1: str) -> str:
    txt = str(raw_text or "").strip()
    if "</think>" in txt:
        txt = txt.split("</think>")[-1].strip()
    txt = txt.splitlines()[0].strip() if txt else ""
    txt = txt.strip("\"'「」`")
    if not txt:
        return ""
    if txt.upper() == "NONE":
        return "NONE"
    if len(txt) < 2 or len(txt) > 120:
        return ""
    if txt == q1.strip():
        return ""
    return txt


def compute_candidate_utility(
    cand_cids: Sequence[int],
    ltr_scores: np.ndarray,
    aux: Dict[str, Any],
    p1_rb_map: Dict[int, float],
    p2_rb_map: Dict[int, float],
    missing_set: Set[int],
    supp_set: Set[int],
    prim_cid: int,
) -> Tuple[float, Dict[str, Any]]:
    """Compute final K=7 Phase 5 LTR utility score for ranking candidate Q2 queries."""
    ranked7 = slot_rank(
        np.array(cand_cids, dtype=np.int64),
        ltr_scores,
        aux,
        h1_slots=3,
        h2_slots=3,
        max_per_title=0,
    )[:7]
    r7_set = set(ranked7)
    rank_pos = {int(c): i + 1 for i, c in enumerate(ranked7)}

    supp_hit7 = len(supp_set & r7_set)
    both7 = int(supp_set.issubset(r7_set))
    prim7 = int(prim_cid in r7_set)
    missing_hit7 = len(missing_set & r7_set)

    # Best rank & reranker margin over missing chunks across full candidate list
    order_all = [int(cand_cids[j]) for j in np.argsort(-ltr_scores)]
    pos_all = {c: i + 1 for i, c in enumerate(order_all)}
    miss_mrr = sum(1.0 / pos_all[c] for c in missing_set if c in pos_all) / max(1, len(missing_set))
    best_p2_miss = max((p2_rb_map.get(c, -3.0) for c in missing_set), default=-3.0)

    utility = (
        4.0 * both7
        + 2.0 * missing_hit7 / max(1, len(missing_set))
        + 1.0 * prim7
        + 0.8 * miss_mrr
        + 0.15 * max(0.0, best_p2_miss)
        + 0.05 * supp_hit7
    )
    info = {
        "both7": both7,
        "prim7": prim7,
        "missing_hit7": missing_hit7,
        "best_missing_rank": min((pos_all[c] for c in missing_set if c in pos_all), default=999),
        "best_p2_rb": round(float(best_p2_miss), 4),
    }
    return float(utility), info


def load_title_safe_pool(
    train_pool_path: str,
    nat_extra_path: str,
    forbidden_titles: Set[str],
    forbidden_questions: Set[str],
    chunk_store: Optional[ChunkStore],
    max_2hop: int = 0,
    max_nat: int = 0,
    max_syn_1hop: int = 6000,
    val_count: int = 1000,
    seed: int = 42,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[int, Dict[str, Any]], Counter]:
    """Load leak-free 2-hop + natural 1-hop + synthetic 1-hop and split train/val by title."""
    rng = random.Random(seed)
    stats: Counter = Counter()

    raw_2hop: List[Dict[str, Any]] = []
    raw_syn_1hop: List[Dict[str, Any]] = []
    seen_q: Set[str] = set(forbidden_questions)

    def _norm_q(s: str) -> str:
        return " ".join(str(s or "").split()).lower()

    if os.path.isfile(train_pool_path):
        with open(train_pool_path, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                it = json.loads(line)
                q = (it.get("question") or "").strip()
                nq = _norm_q(q)
                if not q or nq in seen_q:
                    continue
                supp = [int(c) for c in it.get("supporting_chunk_ids", [])]
                prim = it.get("primary_chunk_id")
                if not supp or prim is None:
                    continue
                it_norm = {
                    "q_id": str(it["q_id"]),
                    "q_type": str(it.get("q_type", "single_hop")),
                    "question": q,
                    "supporting_chunk_ids": supp,
                    "primary_chunk_id": int(prim),
                    "source": "rag_ltr_train_pool",
                }
                seen_q.add(nq)
                if it_norm["q_type"] == "single_hop":
                    raw_syn_1hop.append(it_norm)
                else:
                    raw_2hop.append(it_norm)

    raw_nat_1hop: List[Dict[str, Any]] = []
    if os.path.isfile(nat_extra_path):
        with open(nat_extra_path, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                it = json.loads(line)
                q = (it.get("question") or "").strip()
                nq = _norm_q(q)
                if not q or nq in seen_q:
                    continue
                supp = [int(c) for c in it.get("supporting_chunk_ids", [])]
                prim = it.get("primary_chunk_id")
                if not supp or prim is None:
                    continue
                src = str(it.get("source", "natural_extra"))
                it_norm = {
                    "q_id": str(it["q_id"]),
                    "q_type": str(it.get("q_type", "single_hop")),
                    "question": q,
                    "supporting_chunk_ids": supp,
                    "primary_chunk_id": int(prim),
                    "source": src,
                }
                seen_q.add(nq)
                if it_norm["q_type"] == "single_hop":
                    raw_nat_1hop.append(it_norm)
                else:
                    raw_2hop.append(it_norm)

    rng.shuffle(raw_2hop)
    rng.shuffle(raw_nat_1hop)
    rng.shuffle(raw_syn_1hop)

    if max_2hop > 0:
        # Prioritize bridge_strict & rule_linked when downsampling for quick runs
        prio = [x for x in raw_2hop if x["q_type"] == "bridge_strict" or x["source"].startswith("rule_linked")]
        rest = [x for x in raw_2hop if not (x["q_type"] == "bridge_strict" or x["source"].startswith("rule_linked"))]
        raw_2hop = (prio + rest)[:max_2hop]
    if max_nat > 0:
        raw_nat_1hop = raw_nat_1hop[:max_nat]
    if max_syn_1hop > 0:
        raw_syn_1hop = raw_syn_1hop[:max_syn_1hop]

    all_items = raw_2hop + raw_nat_1hop + raw_syn_1hop
    all_supp_cids = sorted({int(c) for it in all_items for c in it["supporting_chunk_ids"]})
    chunk_map: Dict[int, Dict[str, Any]] = {}
    if chunk_store is not None and all_supp_cids:
        for c in chunk_store.get_chunks(all_supp_cids):
            chunk_map[int(c["chunk_id"])] = c

    # Exclude any item whose supporting chunk title overlaps eval titles
    clean_items: List[Dict[str, Any]] = []
    item_titles: Dict[str, Set[str]] = {}
    for it in all_items:
        titles: Set[str] = set()
        missing_c = False
        for c in it["supporting_chunk_ids"]:
            cobj = chunk_map.get(int(c))
            if cobj is None and chunk_store is not None:
                missing_c = True
                break
            if cobj is not None:
                t = clean_title(cobj.get("title") or "")
                if t:
                    titles.add(t)
        if missing_c:
            stats["skip_missing_chunk"] += 1
            continue
        if titles & forbidden_titles:
            stats["skip_eval_title_leak"] += 1
            continue
        item_titles[it["q_id"]] = titles
        clean_items.append(it)

    # Disjoint title split for Val (~val_count items: 65% 2-hop, 25% nat 1-hop, 10% syn 1-hop)
    val_2h_target = int(round(val_count * 0.65))
    val_nat_target = int(round(val_count * 0.25))
    val_syn_target = max(0, val_count - val_2h_target - val_nat_target)

    c_2h = [x for x in clean_items if x["q_type"] != "single_hop"]
    c_nat = [x for x in clean_items if x["q_type"] == "single_hop" and x["source"] != "rag_ltr_train_pool"]
    c_syn = [x for x in clean_items if x["q_type"] == "single_hop" and x["source"] == "rag_ltr_train_pool"]

    val_items: List[Dict[str, Any]] = []
    val_titles: Set[str] = set()
    for bucket, quota in ((c_2h, val_2h_target), (c_nat, val_nat_target), (c_syn, val_syn_target)):
        taken = 0
        for it in bucket:
            if taken >= quota:
                break
            val_items.append(it)
            val_titles.update(item_titles.get(it["q_id"], set()))
            taken += 1

    val_qids = {x["q_id"] for x in val_items}
    train_items: List[Dict[str, Any]] = []
    for it in clean_items:
        if it["q_id"] in val_qids:
            continue
        if item_titles.get(it["q_id"], set()) & val_titles:
            stats["skip_train_val_title_overlap"] += 1
            continue
        train_items.append(it)

    stats["clean_total"] = len(clean_items)
    stats["train_pool"] = len(train_items)
    stats["val_pool"] = len(val_items)
    return train_items, val_items, chunk_map, stats


def build_balanced_q2_sft_records(
    pos_items_with_best_q2: Sequence[Dict[str, Any]],
    covered_2hop_none: Sequence[Dict[str, Any]],
    covered_nat_1hop_none: Sequence[Dict[str, Any]],
    covered_syn_1hop_none: Sequence[Dict[str, Any]],
    seed: int = 42,
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """
    Combine all winning Q2 items (as many as available) with balanced strict NONE items:
      - All winning Q2 (N_pos)
      - Covered 2-hop NONE <= 0.25 * N_pos
      - Covered 1-hop NONE <= 0.45 * N_pos (70% natural JSQuAD/JaQuAD, 30% synthetic 1-hop)
    Target mix: ~70% 2-hop : ~30% 1-hop; ~59% Q2 : ~41% NONE.
    """
    rng = random.Random(seed)
    n_pos = len(pos_items_with_best_q2)
    if n_pos == 0:
        return [], {"n_pos": 0}

    n_2h_none_cap = max(1, int(round(0.25 * n_pos)))
    n_1h_none_cap = max(1, int(round(0.45 * n_pos)))
    n_nat_cap = int(round(0.70 * n_1h_none_cap))
    n_syn_cap = max(0, n_1h_none_cap - n_nat_cap)

    c2 = list(covered_2hop_none)
    cnat = list(covered_nat_1hop_none)
    csyn = list(covered_syn_1hop_none)
    rng.shuffle(c2)
    rng.shuffle(cnat)
    rng.shuffle(csyn)

    sel_2h_none = c2[:n_2h_none_cap]
    sel_nat_none = cnat[:n_nat_cap]
    sel_syn_none = csyn[:n_syn_cap]
    # Backfill if one 1-hop source was shorter than quota
    short_1h = n_1h_none_cap - (len(sel_nat_none) + len(sel_syn_none))
    if short_1h > 0:
        if len(cnat) > len(sel_nat_none):
            extra = cnat[len(sel_nat_none): len(sel_nat_none) + short_1h]
            sel_nat_none.extend(extra)
            short_1h -= len(extra)
        if short_1h > 0 and len(csyn) > len(sel_syn_none):
            sel_syn_none.extend(csyn[len(sel_syn_none): len(sel_syn_none) + short_1h])

    out = list(pos_items_with_best_q2) + sel_2h_none + sel_nat_none + sel_syn_none
    rng.shuffle(out)
    counts = {
        "q2_pos": n_pos,
        "2hop_none": len(sel_2h_none),
        "nat_1hop_none": len(sel_nat_none),
        "syn_1hop_none": len(sel_syn_none),
        "total": len(out),
    }
    return out, counts


def run_self_test() -> None:
    fake_chunks = {
        1: {"chunk_id": 1, "title": "東京", "text": "日本の首都。"},
        2: {"chunk_id": 2, "title": "大阪", "text": "西日本の中心都市。"},
        3: {"chunk_id": 3, "title": "京都", "text": "古都。"},
        4: {"chunk_id": 4, "title": "東京", "text": "人口が多い。"},
        5: {"chunk_id": 5, "title": "東京", "text": "3つ目の東京チャンク。"},
    }
    top4 = select_p1_top4_prompt_chunks([1, 4, 5, 2, 3], fake_chunks, title_cap=2, top_n=4)
    assert [c["chunk_id"] for c in top4] == [1, 4, 2, 3]
    assert clean_q2_candidate("<think>\n</think>\n大阪 観光", "東京と大阪の比較") == "大阪 観光"
    assert clean_q2_candidate("NONE", "テスト質問") == "NONE"
    assert clean_q2_candidate("東京と大阪の比較", "東京と大阪の比較") == ""

    cids = [1, 2, 3, 4]
    aux = {
        "pass2_active": True,
        "p1_rb": np.array([2.0, -1.0, 0.2, 0.1]),
        "p2_rb": np.array([-0.5, 2.5, 0.3, -0.2]),
        "title_ids": np.array([0, 1, 2, 0]),
    }
    util, info = compute_candidate_utility(
        cids, np.array([1.2, 0.9, 0.1, -0.5]), aux,
        {1: 2.0, 2: -1.0}, {1: -0.5, 2: 2.5},
        missing_set={2}, supp_set={1, 2}, prim_cid=2,
    )
    assert info["both7"] == 1 and info["missing_hit7"] == 1 and util > 5.0

    pos = [{"q_id": f"p{i}", "target": "q2"} for i in range(100)]
    c2 = [{"q_id": f"c2_{i}", "target": "NONE"} for i in range(60)]
    cnat = [{"q_id": f"cn_{i}", "target": "NONE"} for i in range(60)]
    csyn = [{"q_id": f"cs_{i}", "target": "NONE"} for i in range(60)]
    mixed, counts = build_balanced_q2_sft_records(pos, c2, cnat, csyn, seed=42)
    assert counts["q2_pos"] == 100 and counts["2hop_none"] == 25
    assert counts["nat_1hop_none"] + counts["syn_1hop_none"] == 45
    assert counts["total"] == 170
    print("PREPARE_Q2_V2_STEP7_SELF_TEST_PASSED", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 7 Step 7 Stage 1: Q2 v2 Data Prep")
    parser.add_argument("--local_data", default="/content/rag_data")
    parser.add_argument(
        "--train_pool",
        default="/content/drive/MyDrive/llm2026-final/Productions20261118/Phase4_train_p3_q2_grpo/Phase4_train_p3_q2_grpo/production_v3_train_splits/rag_ltr_train_pool.jsonl",
    )
    parser.add_argument(
        "--nat_extra",
        default="/content/drive/MyDrive/llm2026-final/Productions20261118/Phase7_Next_Steps/natural_qa_matched_v1/train_natural_qa_extra.jsonl",
    )
    parser.add_argument(
        "--eval_b",
        default="/content/drive/MyDrive/llm2026-final/Productions20261118/Phase4_train_p3_q2_grpo/Phase4_train_p3_q2_grpo/rag_eval_1200.jsonl",
    )
    parser.add_argument(
        "--eval_nat",
        default="/content/drive/MyDrive/llm2026-final/Productions20261118/Phase7_Next_Steps/natural_qa_matched_v1/eval_natural_core.jsonl",
    )
    parser.add_argument(
        "--p2_ruri_dir",
        default="/content/drive/MyDrive/llm2026-final/Productions20261118/Phase3_train_answerer_model/Phase3_train_p1_answerer/p2_reranker_model/best_ruri_reranker",
    )
    parser.add_argument(
        "--out_dir",
        default="/content/drive/MyDrive/llm2026-final/Productions20261118/Phase7_Next_Steps/q2_v2_data",
    )
    parser.add_argument("--max_2hop", type=int, default=0, help="0 = use all available ~39.7k 2-hop")
    parser.add_argument("--max_nat", type=int, default=0, help="0 = use all available natural 1-hop")
    parser.add_argument("--max_syn_1hop", type=int, default=6000)
    parser.add_argument("--val_count", type=int, default=1000)
    parser.add_argument("--pass1_rerank_k", type=int, default=20, help="Top-K RRF chunks per item to rerank in Pass 1")
    parser.add_argument("--pass2_top_k", type=int, default=60)
    parser.add_argument("--max_cand_rerank_per_q", type=int, default=3)
    parser.add_argument("--group_size", type=int, default=8)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--ruri_weight", type=float, default=0.55)
    parser.add_argument("--rerank_batch_size", type=int, default=1024)
    parser.add_argument("--grpo_max_train", type=int, default=6000)
    parser.add_argument("--grpo_max_val", type=int, default=400)
    parser.add_argument("--download_if_missing", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--self_test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        run_self_test()
        return

    t0_all = time.time()
    os.makedirs(args.out_dir, exist_ok=True)
    _ensure_local_rag_data(args.local_data, full_dense=True, download_if_missing=args.download_if_missing)

    store = ChunkStore(os.path.join(args.local_data, "data", "chunks"), os.path.join(args.local_data, "index"))
    forbidden_titles, forbidden_qs = load_forbidden_eval_titles_and_qs([args.eval_b, args.eval_nat])
    print(f"[PrepQ2V2] Forbidden eval titles={len(forbidden_titles):,}", flush=True)

    train_items, val_items, chunk_map, pool_stats = load_title_safe_pool(
        args.train_pool, args.nat_extra, forbidden_titles, forbidden_qs, store,
        max_2hop=args.max_2hop, max_nat=args.max_nat, max_syn_1hop=args.max_syn_1hop,
        val_count=args.val_count, seed=args.seed,
    )
    print(f"[PrepQ2V2] Pool ready: train={len(train_items):,}, val={len(val_items):,} | {dict(pool_stats)}", flush=True)
    all_items = train_items + val_items
    val_qids = {x["q_id"] for x in val_items}

    ckpt_dir = os.path.join(args.out_dir, "_ckpt")
    os.makedirs(ckpt_dir, exist_ok=True)
    ckpt_p1_path = os.path.join(ckpt_dir, "ckpt_p1.pkl")

    if os.path.isfile(ckpt_p1_path):
        print(f"[PrepQ2V2] Resuming Pass 1 from {ckpt_p1_path}...", flush=True)
        with open(ckpt_p1_path, "rb") as f:
            _c1 = pickle.load(f)
        p1_rrf_by_qid = _c1["p1_rrf_by_qid"]
        p1_rank_maps = _c1["p1_rank_maps"]
        p1_cands_by_qid = _c1["p1_cands_by_qid"]
        p1_rz_by_qid = _c1["p1_rz_by_qid"]
        p1_bz_by_qid = _c1["p1_bz_by_qid"]
        p1_rb_by_qid = _c1["p1_rb_by_qid"]
        p1_top5_by_qid = _c1["p1_top5_by_qid"]
        p1_top4_prompt_by_qid = _c1["p1_top4_prompt_by_qid"]
        p1_top4_chunks_by_qid = _c1["p1_top4_chunks_by_qid"]
        covered_by_qid = _c1["covered_by_qid"]
        in_top4_by_qid = _c1["in_top4_by_qid"]
        missing_by_qid = _c1["missing_by_qid"]
        chunk_map.update(_c1["chunk_map"])
        cov_false_items = [it for it in all_items if not covered_by_qid[it["q_id"]]]
        cov_true_items = [it for it in all_items if covered_by_qid[it["q_id"]]]
    else:
            # --- 1. Pass 1 Retrieval (BM25 + Ruri Dense + BGE Dense -> Weighted RRF -> P2 Ruri/BGE Reranker) ---
        all_q1s = list(dict.fromkeys(it["question"] for it in all_items))
        bm25 = BM25Searcher(os.path.join(args.local_data, "index", "bm25-sudachi-c"))
        p1_bm25 = run_bm25_gpu_batch(bm25, all_q1s, k=150, batch_size=512)
        del bm25
        free_gpu()

        p1_ruri_dense = search_dense_index(
            os.path.join(args.local_data, "index", EMB_INDICES["ruri"]), EMBED_CONFIGS["ruri"],
            all_q1s, top_k=150, embed_bs=256, name="p1_ruri",
        )
        p1_bge_dense = search_dense_index(
            os.path.join(args.local_data, "index", EMB_INDICES["bge"]), EMBED_CONFIGS["bge"],
            all_q1s, top_k=150, embed_bs=256, name="p1_bge",
        )

        p1_rrf_by_qid: Dict[str, List[Tuple[int, float]]] = {}
        p1_rank_maps: Dict[str, Dict[str, Dict[int, int]]] = {}
        p1_cands_by_qid: Dict[str, List[int]] = {}
        need_cids: Set[int] = set()
        for it in all_items:
            qid, q1 = it["q_id"], it["question"]
            per_r = {
                "bm25": p1_bm25.get(q1, []),
                "ruri": p1_ruri_dense.get(q1, []),
                "bge": p1_bge_dense.get(q1, []),
            }
            p1_rank_maps[qid] = {r: {int(c): rk for rk, (c, _) in enumerate(lst, 1)} for r, lst in per_r.items()}
            fused = weighted_rrf_fuse(per_r, W_RRF, k=60)
            p1_rrf_by_qid[qid] = fused
            cands = [c for c, _ in fused[: args.pass1_rerank_k]]
            p1_cands_by_qid[qid] = cands
            for c in cands:
                if c not in chunk_map:
                    need_cids.add(c)

        if need_cids:
            print(f"[PrepQ2V2] Fetching {len(need_cids):,} Pass-1 candidate chunks...", flush=True)
            for c in store.get_chunks(sorted(need_cids)):
                chunk_map[int(c["chunk_id"])] = c

        flat_meta_p1, flat_qs_p1, flat_ps_p1 = [], [], []
        for it in all_items:
            qid, q1 = it["q_id"], it["question"]
            for c in p1_cands_by_qid[qid]:
                cobj = chunk_map.get(c)
                if cobj is None:
                    continue
                flat_meta_p1.append((qid, c))
                flat_qs_p1.append(q1)
                flat_ps_p1.append(f"{cobj['title']}\n{cobj['text']}")

        ruri_spec = _resolve_ruri_reranker_spec(RERANKER_CONFIGS["ruri"], args.p2_ruri_dir)
        bge_spec = dict(RERANKER_CONFIGS["bge"])
        raw_p1_ruri = score_reranker_pairs_gpu_fast(
            ruri_spec, flat_qs_p1, flat_ps_p1, batch_size=args.rerank_batch_size,
            num_workers=4, log_interval=100000, label="P1:P2Ruri",
        )
        raw_p1_bge = score_reranker_pairs_gpu_fast(
            bge_spec, flat_qs_p1, flat_ps_p1, batch_size=args.rerank_batch_size,
            num_workers=4, log_interval=100000, label="P1:BGE",
        )
        del flat_qs_p1, flat_ps_p1
        free_gpu()

        p1_ruri_raw: Dict[str, Dict[int, float]] = defaultdict(dict)
        p1_bge_raw: Dict[str, Dict[int, float]] = defaultdict(dict)
        for (qid, cid), sr, sb in zip(flat_meta_p1, raw_p1_ruri, raw_p1_bge):
            p1_ruri_raw[qid][cid] = sr
            p1_bge_raw[qid][cid] = sb

        p1_rz_by_qid: Dict[str, Dict[int, float]] = {}
        p1_bz_by_qid: Dict[str, Dict[int, float]] = {}
        p1_rb_by_qid: Dict[str, Dict[int, float]] = {}
        p1_top5_by_qid: Dict[str, List[int]] = {}
        p1_top4_prompt_by_qid: Dict[str, str] = {}
        p1_top4_chunks_by_qid: Dict[str, List[Dict[str, Any]]] = {}

        w_r = float(args.ruri_weight)
        w_b = 1.0 - w_r
        covered_by_qid: Dict[str, bool] = {}
        missing_by_qid: Dict[str, List[int]] = {}
        in_top4_by_qid: Dict[str, bool] = {}

        for it in all_items:
            qid, q1 = it["q_id"], it["question"]
            rz = zscore_scores(p1_ruri_raw.get(qid, {}))
            bz = zscore_scores(p1_bge_raw.get(qid, {}))
            rb = {c: w_r * rz.get(c, 0.0) + w_b * bz.get(c, 0.0) for c in p1_ruri_raw.get(qid, {})}
            p1_rz_by_qid[qid] = rz
            p1_bz_by_qid[qid] = bz
            p1_rb_by_qid[qid] = rb
            ranked = [c for c, _ in sorted(rb.items(), key=lambda kv: (-kv[1], kv[0]))]
            top5 = ranked[:5]
            p1_top5_by_qid[qid] = top5
            top4_chunks = select_p1_top4_prompt_chunks(ranked, chunk_map, title_cap=2, top_n=4)
            p1_top4_chunks_by_qid[qid] = top4_chunks
            p1_top4_prompt_by_qid[qid] = format_q2_sft_prompt(q1, top4_chunks)

            supp = [int(c) for c in it["supporting_chunk_ids"]]
            t5_set = set(top5)
            t4_set = {int(c["chunk_id"]) for c in top4_chunks}
            miss = [c for c in supp if c not in t5_set]
            covered_by_qid[qid] = (len(miss) == 0)
            in_top4_by_qid[qid] = set(supp).issubset(t4_set)
            missing_by_qid[qid] = miss

        cov_false_items = [it for it in all_items if not covered_by_qid[it["q_id"]]]
        cov_true_items = [it for it in all_items if covered_by_qid[it["q_id"]]]
        print(
            f"[PrepQ2V2] Pass 1 done: total={len(all_items):,} | "
            f"covered=False: {len(cov_false_items):,} | covered=True: {len(cov_true_items):,}",
            flush=True,
        )
        with open(ckpt_p1_path, "wb") as f:
            pickle.dump({
                "p1_rrf_by_qid": p1_rrf_by_qid, "p1_rank_maps": p1_rank_maps, "p1_cands_by_qid": p1_cands_by_qid,
                "p1_rz_by_qid": p1_rz_by_qid, "p1_bz_by_qid": p1_bz_by_qid, "p1_rb_by_qid": p1_rb_by_qid,
                "p1_top5_by_qid": p1_top5_by_qid, "p1_top4_prompt_by_qid": p1_top4_prompt_by_qid,
                "p1_top4_chunks_by_qid": p1_top4_chunks_by_qid, "covered_by_qid": covered_by_qid,
                "in_top4_by_qid": in_top4_by_qid, "missing_by_qid": missing_by_qid, "chunk_map": chunk_map,
            }, f)
        print(f"[PrepQ2V2] Saved Pass 1 checkpoint -> {ckpt_p1_path}", flush=True)

    # --- 2. Generate G candidate Q2 queries via vLLM (T=1.0) on all covered=False items ---
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    q2_tok = AutoTokenizer.from_pretrained(BASE_Q2_REPO, revision=GRPO_Q2_REV)
    vllm_prompts: List[str] = []
    for it in cov_false_items:
        msg = [{"role": "user", "content": p1_top4_prompt_by_qid[it["q_id"]]}]
        try:
            pt = q2_tok.apply_chat_template(msg, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            pt = q2_tok.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
        vllm_prompts.append(pt)

    print(
        f"[PrepQ2V2] Generating {args.group_size} Q2 candidates (T={args.temperature}) "
        f"for {len(cov_false_items):,} covered=False items...",
        flush=True,
    )
    llm = LLM(
        model=BASE_Q2_REPO,
        revision=GRPO_Q2_REV,
        dtype="bfloat16",
        max_model_len=2048,
        gpu_memory_utilization=0.45,
        enforce_eager=True,
        limit_mm_per_prompt={"image": 0, "video": 0},
        seed=args.seed,
    )
    sp = SamplingParams(
        n=args.group_size,
        temperature=args.temperature,
        top_p=0.95,
        max_tokens=48,
    )
    outs = llm.generate(vllm_prompts, sp, use_tqdm=True)
    del llm
    free_gpu()

    cands_q2_by_qid: Dict[str, List[str]] = {}
    unique_q2_list: List[str] = []
    seen_q2_global: Set[str] = set()
    for it, out in zip(cov_false_items, outs):
        qid, q1 = it["q_id"], it["question"]
        local_seen: Set[str] = set()
        cands: List[str] = []
        for comp in out.outputs:
            cq = clean_q2_candidate(comp.text, q1)
            if cq and cq != "NONE" and cq not in local_seen:
                local_seen.add(cq)
                cands.append(cq)
                if cq not in seen_q2_global:
                    seen_q2_global.add(cq)
                    unique_q2_list.append(cq)
        cands_q2_by_qid[qid] = cands
    print(f"[PrepQ2V2] Unique non-NONE Q2 candidates to score: {len(unique_q2_list):,}", flush=True)

    # --- 3. Batch Pass-2 Retrieval (BM25 + Ruri Dense + BGE Dense -> Weighted RRF Top-60) ---
    p2_bm25: Dict[str, List[Tuple[int, float]]] = {}
    p2_ruri_dense: Dict[str, List[Tuple[int, float]]] = {}
    p2_bge_dense: Dict[str, List[Tuple[int, float]]] = {}
    if unique_q2_list:
        bm25 = BM25Searcher(os.path.join(args.local_data, "index", "bm25-sudachi-c"))
        p2_bm25 = run_bm25_gpu_batch(bm25, unique_q2_list, k=args.pass2_top_k, batch_size=512)
        del bm25
        free_gpu()

        p2_ruri_dense = search_dense_index(
            os.path.join(args.local_data, "index", EMB_INDICES["ruri"]), EMBED_CONFIGS["ruri"],
            unique_q2_list, top_k=args.pass2_top_k, embed_bs=256, name="p2_ruri",
        )
        p2_bge_dense = search_dense_index(
            os.path.join(args.local_data, "index", EMB_INDICES["bge"]), EMBED_CONFIGS["bge"],
            unique_q2_list, top_k=args.pass2_top_k, embed_bs=256, name="p2_bge",
        )

    # Pre-filter candidate Q2 queries per item: keep top candidates that actually hit missing_cids in Pass-2 RRF Top-60
    promising_pairs: List[Tuple[Dict[str, Any], str, List[Tuple[int, float]], Dict[str, Dict[int, int]]]] = []
    p2_extra_cids: Set[int] = set()
    items_with_zero_miss_hit = 0

    for it in cov_false_items:
        qid = it["q_id"]
        miss_set = set(missing_by_qid[qid])
        scored_q2s: List[Tuple[float, str, List[Tuple[int, float]], Dict[str, Dict[int, int]]]] = []
        for q2 in cands_q2_by_qid.get(qid, []):
            per_r2 = {
                "bm25": p2_bm25.get(q2, []),
                "ruri": p2_ruri_dense.get(q2, []),
                "bge": p2_bge_dense.get(q2, []),
            }
            rm2 = {r: {int(c): rk for rk, (c, _) in enumerate(lst, 1)} for r, lst in per_r2.items()}
            fused2 = weighted_rrf_fuse(per_r2, W_RRF, k=60)[: args.pass2_top_k]
            pos_d2 = {c: i + 1 for i, (c, _) in enumerate(fused2)}
            hits_miss = sum(1 for mc in miss_set if mc in pos_d2)
            if hits_miss == 0:
                continue
            rrf_mrr = sum(1.0 / pos_d2[mc] for mc in miss_set if mc in pos_d2)
            scored_q2s.append((hits_miss * 10.0 + rrf_mrr, q2, fused2, rm2))
        if not scored_q2s:
            items_with_zero_miss_hit += 1
            continue
        scored_q2s.sort(key=lambda x: -x[0])
        for _, q2, fused2, rm2 in scored_q2s[: args.max_cand_rerank_per_q]:
            promising_pairs.append((it, q2, fused2, rm2))
            for c, _ in fused2:
                if c not in chunk_map:
                    p2_extra_cids.add(c)

    if p2_extra_cids:
        print(f"[PrepQ2V2] Fetching {len(p2_extra_cids):,} Pass-2 candidate chunks...", flush=True)
        for c in store.get_chunks(sorted(p2_extra_cids)):
            chunk_map[int(c["chunk_id"])] = c

    print(
        f"[PrepQ2V2] Promising (item, q2) pairs for P2 Reranker + Phase 5 LTR: {len(promising_pairs):,} "
        f"(zero_miss_hit_items={items_with_zero_miss_hit:,})",
        flush=True,
    )

    # --- 4. Score promising pairs with P2 Ruri/BGE Reranker & Old_Phase5_Bundle_e3351560 ---
    from huggingface_hub import hf_hub_download
    import lightgbm  # noqa: F401

    ltr_path = hf_hub_download(repo_id=BASE_Q2_REPO, revision=PHASE5_LTR_REV, filename="phase3_ltr_bundle.pkl")
    with open(ltr_path, "rb") as pf:
        ltr_bundle = pickle.load(pf)

    flat_meta_p2: List[Tuple[int, int]] = []
    flat_qs_p2: List[str] = []
    flat_ps_p2: List[str] = []
    for pair_idx, (it, q2, fused2, _) in enumerate(promising_pairs):
        for c, _ in fused2:
            cobj = chunk_map.get(c)
            if cobj is None:
                continue
            flat_meta_p2.append((pair_idx, c))
            flat_qs_p2.append(q2)
            flat_ps_p2.append(f"{cobj['title']}\n{cobj['text']}")

    p2_ruri_raw: Dict[int, Dict[int, float]] = defaultdict(dict)
    p2_bge_raw: Dict[int, Dict[int, float]] = defaultdict(dict)
    if flat_meta_p2:
        raw_p2_ruri = score_reranker_pairs_gpu_fast(
            ruri_spec, flat_qs_p2, flat_ps_p2, batch_size=args.rerank_batch_size,
            num_workers=4, log_interval=100000, label="P2:P2Ruri",
        )
        raw_p2_bge = score_reranker_pairs_gpu_fast(
            bge_spec, flat_qs_p2, flat_ps_p2, batch_size=args.rerank_batch_size,
            num_workers=4, log_interval=100000, label="P2:BGE",
        )
        for (pair_idx, cid), sr, sb in zip(flat_meta_p2, raw_p2_ruri, raw_p2_bge):
            p2_ruri_raw[pair_idx][cid] = sr
            p2_bge_raw[pair_idx][cid] = sb
    del flat_qs_p2, flat_ps_p2
    free_gpu()

    # Evaluate every promising (item, q2) using exact Phase 5 30-feature LTR + slot_rank K=7
    best_q2_by_qid: Dict[str, Tuple[float, str, Dict[str, Any]]] = {}
    rows_batch: Dict[str, List[Dict[str, Any]]] = {}
    meta_batch: Dict[str, Tuple[int, str, Dict[int, float], Dict[int, float], Dict[str, Any]]] = {}

    def _flush_ltr_batch() -> None:
        if not rows_batch:
            return
        qkeys, _, _, X_list, _, _, aux_list = build_phase5_30_features(rows_batch, ruri_weight=args.ruri_weight)
        for qkey, X_q, aux in zip(qkeys, X_list, aux_list):
            pair_idx, q2, p1_rb_d, p2_rb_d, it = meta_batch[qkey]
            qid = it["q_id"]
            s_ltr = predict_bundle_scores(ltr_bundle, X_q, w_lr=0.45)
            cids_arr = [int(r["chunk_id"]) for r in rows_batch[qkey]]
            util, info = compute_candidate_utility(
                cids_arr, s_ltr, aux, p1_rb_d, p2_rb_d,
                set(missing_by_qid[qid]), set(it["supporting_chunk_ids"]), int(it["primary_chunk_id"]),
            )
            prev = best_q2_by_qid.get(qid)
            if prev is None or util > prev[0]:
                best_q2_by_qid[qid] = (util, q2, info)
        rows_batch.clear()
        meta_batch.clear()

    for pair_idx, (it, q2, fused2, rm2) in enumerate(promising_pairs):
        qid, q1 = it["q_id"], it["question"]
        p1_cids = p1_cands_by_qid[qid]
        p2_cids = [c for c, _ in fused2]
        cand_cids = list(dict.fromkeys(p1_cids + p2_cids))

        p1_rrf_d = dict(p1_rrf_by_qid[qid])
        p2_rrf_d = dict(fused2)
        p1_rz_d = p1_rz_by_qid[qid]
        p1_bz_d = p1_bz_by_qid[qid]
        p2_rz_d = zscore_scores(p2_ruri_raw.get(pair_idx, {}))
        p2_bz_d = zscore_scores(p2_bge_raw.get(pair_idx, {}))
        p2_rb_d = {c: w_r * p2_rz_d.get(c, -3.0) + w_b * p2_bz_d.get(c, -3.0) for c in p2_rz_d}

        q1_toks = set(_sudachi_tok(q1))
        q2_toks = set(_sudachi_tok(q2))
        supp_set = set(it["supporting_chunk_ids"])
        prim_cid = int(it["primary_chunk_id"])
        title_to_gid: Dict[str, int] = {}
        empty_gid = -1

        rows = []
        for cid in cand_cids:
            cobj = chunk_map.get(cid, {})
            title = (cobj.get("title") or "").strip()
            text = cobj.get("text") or ""
            if title:
                if title not in title_to_gid:
                    title_to_gid[title] = len(title_to_gid)
                tgid = title_to_gid[title]
            else:
                tgid = empty_gid
                empty_gid -= 1
            ctoks = set(_sudachi_tok(f"{title} {text}"))
            rows.append({
                "chunk_id": cid,
                "q_type": it["q_type"],
                "label_supporting": int(cid in supp_set),
                "label_primary": int(cid == prim_cid),
                "title_group_id": tgid,
                "pass2_active": 1,
                "p1_rrf": float(p1_rrf_d.get(cid, 0.0)),
                "p2_rrf": float(p2_rrf_d.get(cid, 0.0)),
                "p1_hit_count": sum(1 for r in ("bm25", "ruri", "bge") if cid in p1_rank_maps[qid][r]),
                "p2_hit_count": sum(1 for r in ("bm25", "ruri", "bge") if cid in rm2[r]),
                "p1_rerank_ruri_z": float(p1_rz_d.get(cid, -3.0)),
                "p1_rerank_bge_z": float(p1_bz_d.get(cid, -3.0)),
                "p2_rerank_ruri_z": float(p2_rz_d.get(cid, -3.0)),
                "p2_rerank_bge_z": float(p2_bz_d.get(cid, -3.0)),
                "q1_tok_overlap": len(q1_toks & ctoks) / max(1, len(q1_toks)),
                "q2_tok_overlap": len(q2_toks & ctoks) / max(1, len(q2_toks)) if q2_toks else 0.0,
                "title_in_q1": int(bool(title and title in q1)),
                "text_len": len(text),
            })

        qkey = f"{qid}__cand{pair_idx}"
        rows_batch[qkey] = rows
        meta_batch[qkey] = (pair_idx, q2, p1_rb_by_qid[qid], p2_rb_d, it)
        if len(rows_batch) >= 2000:
            _flush_ltr_batch()
    _flush_ltr_batch()

    # --- 5. Assemble SFT Train/Val (all winning Q2 items + ratio-balanced NONE) & GRPO Train/Val ---
    sft_pos_tr, sft_pos_val = [], []
    cov_2h_tr, cov_2h_val = [], []
    cov_nat_tr, cov_nat_val = [], []
    cov_syn_tr, cov_syn_val = [], []
    accept_stats: Counter = Counter()

    for it in all_items:
        qid = it["q_id"]
        is_val = qid in val_qids
        rec_base = {
            "q_id": qid,
            "q_type": it["q_type"],
            "source": it["source"],
            "prompt": p1_top4_prompt_by_qid[qid],
            "supporting_chunk_ids": it["supporting_chunk_ids"],
            "primary_chunk_id": it["primary_chunk_id"],
            "missing_cids": missing_by_qid[qid],
            "p1_top4_cids": [int(c["chunk_id"]) for c in p1_top4_chunks_by_qid[qid]],
            "covered": covered_by_qid[qid],
        }
        if not covered_by_qid[qid]:
            best = best_q2_by_qid.get(qid)
            if best is None:
                accept_stats["skip_no_candidate_hit"] += 1
                continue
            util, best_q2, info = best
            if info["missing_hit7"] < 1 and info["best_missing_rank"] > 15:
                accept_stats["skip_rank_too_low"] += 1
                continue
            accept_stats[f"accepted_both7_{info['both7']}"] += 1
            rec = dict(rec_base, target=best_q2, ltr_utility=round(util, 4), ltr_info=info)
            (sft_pos_val if is_val else sft_pos_tr).append(rec)
        else:
            # For 2-hop NONE, only use clear cases already covered in P1 Top-4 to avoid borderline false-NONE
            if it["q_type"] != "single_hop" and not in_top4_by_qid[qid]:
                accept_stats["skip_borderline_2hop_none"] += 1
                continue
            rec = dict(rec_base, target="NONE")
            if it["q_type"] != "single_hop":
                (cov_2h_val if is_val else cov_2h_tr).append(rec)
            elif it["source"] != "rag_ltr_train_pool":
                (cov_nat_val if is_val else cov_nat_tr).append(rec)
            else:
                (cov_syn_val if is_val else cov_syn_tr).append(rec)

    sft_train, sft_tr_counts = build_balanced_q2_sft_records(
        sft_pos_tr, cov_2h_tr, cov_nat_tr, cov_syn_tr, seed=args.seed,
    )
    sft_val, sft_val_counts = build_balanced_q2_sft_records(
        sft_pos_val, cov_2h_val, cov_nat_val, cov_syn_val, seed=args.seed + 1,
    )

    # Assemble GRPO train & val (70% hard covered=False + 30% strict NONE across nat/syn/2hop)
    def _build_grpo_split(items_split: Sequence[Dict[str, Any]], max_n: int, sp_seed: int) -> List[Dict[str, Any]]:
        srng = random.Random(sp_seed)
        hard_f, none_nat, none_syn, none_2h = [], [], [], []
        for it in items_split:
            qid = it["q_id"]
            row = {
                "q_id": qid,
                "q_type": it["q_type"],
                "source": it["source"],
                "prompt": p1_top4_prompt_by_qid[qid],
                "question": it["question"],
                "supporting_chunk_ids": it["supporting_chunk_ids"],
                "primary_chunk_id": it["primary_chunk_id"],
                "missing_cids": missing_by_qid[qid],
                "p1_top4_cids": [int(c["chunk_id"]) for c in p1_top4_chunks_by_qid[qid]],
                "covered": covered_by_qid[qid],
            }
            if not covered_by_qid[qid]:
                hard_f.append(row)
            elif it["q_type"] != "single_hop":
                if in_top4_by_qid[qid]:
                    none_2h.append(row)
            elif it["source"] != "rag_ltr_train_pool":
                none_nat.append(row)
            else:
                none_syn.append(row)

        # Prioritize bridge_strict & rule_linked & items where Q2 succeeded or was borderline
        hard_f.sort(key=lambda r: (
            0 if (r["q_type"] == "bridge_strict" or r["source"].startswith("rule_linked")) else 1,
            0 if r["q_id"] in best_q2_by_qid else 1,
        ))
        n_pos_cap = int(round(max_n * 0.70))
        sel_pos = hard_f[:n_pos_cap]
        n_none_total = max_n - len(sel_pos)
        srng.shuffle(none_nat)
        srng.shuffle(none_syn)
        srng.shuffle(none_2h)
        q_nat = int(round(n_none_total * 0.50))
        q_syn = int(round(n_none_total * 0.25))
        q_2h = max(0, n_none_total - q_nat - q_syn)
        out_g = sel_pos + none_nat[:q_nat] + none_syn[:q_syn] + none_2h[:q_2h]
        srng.shuffle(out_g)
        return out_g

    grpo_train = _build_grpo_split(train_items, args.grpo_max_train, args.seed)
    grpo_val = _build_grpo_split(val_items, args.grpo_max_val, args.seed + 1)

    for fname, rows in (
        ("q2_v2_sft_train.jsonl", sft_train),
        ("q2_v2_sft_val.jsonl", sft_val),
        ("q2_v2_grpo_train.jsonl", grpo_train),
        ("q2_v2_grpo_val.jsonl", grpo_val),
    ):
        with open(os.path.join(args.out_dir, fname), "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    summary = {
        "pool_stats": dict(pool_stats),
        "accept_stats": dict(accept_stats),
        "sft_train_counts": sft_tr_counts,
        "sft_val_counts": sft_val_counts,
        "grpo_train_count": len(grpo_train),
        "grpo_train_covered_false": sum(1 for r in grpo_train if not r["covered"]),
        "grpo_val_count": len(grpo_val),
        "grpo_val_covered_false": sum(1 for r in grpo_val if not r["covered"]),
        "ruri_weight": args.ruri_weight,
        "temperature": args.temperature,
        "group_size": args.group_size,
        "elapsed_sec": round(time.time() - t0_all, 2),
    }
    with open(os.path.join(args.out_dir, "q2_v2_prep_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
