#!/usr/bin/env python3
"""
Phase 13 Pilot 13A (Zero Training, Stratified 450 Items, ~5-7 min on G4):
Tests Retrieval pool expansion & Multi-Hypothesis Q2 levers apples-to-apples against Step 9B
(`LTR_v3_Lean55_SurgicalSlot33`) on a bridge-focused 450-item benchmark (AxA=100 + AxB=350):

  - C0_step9b_base:       Exact Step 9B (`P1=60`, 3-RRF, single `Q2_A`, `P2=60`, `Pair-CE top16`)
  - C1_p1_100_p2_80:      `P1=100` + `P2=80` + `Pair-CE top24`
  - C2_disjoint_2branch:  `C1` + Gate-preserving Disjoint `Branch B` (`Q2_A != NONE` -> mask top-1 article -> `Q2_B`)
  - C3_c2_plus_cond_p3:   `C2` + Conditional Hop-3 (`Q3` from Pass-1 top-2 + Pass-2 top unseen-title chunks)
  - C4_c2_plus_4rrf:      `C2` with `Qwen3-Embedding-0.6B` added into Pass-1 & Pass-2 RRF (`4-way RRF`)
  - C5_c2_plus_lowconf:   `C2` + Non-LLM Sudachi rescue query when `Q2_A == NONE` & low Pass-1 rerank confidence

Evaluates BOTH Pool Oracle Recall & `LTR_v3` Selected K=5/7 Recall across every subset, plus
single-load vLLM E2E (`Soup_v4sft_50_v3_50`) on `C0` vs the top configs (`--eval_e2e`, default ON).

Compliance (Rule 6.2): Never prints or logs raw QA text, titles, or chunk contents.
"""

import os

os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")

import argparse
from collections import defaultdict
import gc
import json
import pickle
import random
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

from eval_answerer_v2_dual_axis import generate_answerer_outputs_v2, score_axis_predictions  # noqa: E402
from pilot_step12a_zero_train_prompt_and_slot import summarize_dual_metrics  # noqa: E402
from prepare_answerer_v2_step6 import _resolve_ruri_reranker_spec, format_answer_prompt  # noqa: E402
from prepare_answerer_v3_step8 import Q2_BEST_REV, Q2_REPO, _apply_chat, resolve_existing_path  # noqa: E402
from prepare_answerer_v4_step10 import score_and_select_ltr_v3_bundle  # noqa: E402
from prepare_natural_qa_corpus_match import clean_title  # noqa: E402
from step9b_extract_pair_features import (  # noqa: E402
    ShardedMmapEmbeddings,
    compute_centered_residual_features,
    ensure_local_rag_data_with_qwen,
    load_jsonl_items,
    pack_pair_ce_passage,
)
from train_lean_ltr_v2 import z_norm_arr  # noqa: E402


W_RRF_3 = {"bm25": 2.2, "bge": 1.3, "ruri": 1.0}
W_RRF_4 = {"bm25": 2.2, "bge": 1.3, "ruri": 1.0, "qwen": 0.9}


def sample_stratified_450(
    eval_a: Sequence[Dict[str, Any]],
    eval_b: Sequence[Dict[str, Any]],
    seed: int = 42,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Sample a deterministic bridge-heavy 450-item subset (AxA=100 + AxB=350)."""
    rng = random.Random(seed)
    a_targets = {"natural_jaquad_val": 35, "natural_jsquad_val": 65}
    b_targets = {
        "bridge_strict": 100,
        "bridge_normal": 80,
        "bridge_relational": 30,
        "comparison_cross_date": 45,
        "comparison_same_pred": 45,
        "single_hop": 50,
    }

    def _pick(items: Sequence[Dict[str, Any]], key: str, targets: Dict[str, int]) -> List[Dict[str, Any]]:
        buckets: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for it in items:
            buckets[str(it.get(key, "unknown"))].append(dict(it))
        chosen: List[Dict[str, Any]] = []
        for gname, cap in sorted(targets.items()):
            grp = buckets.get(gname, [])
            rng.shuffle(grp)
            chosen.extend(grp[:cap])
        return chosen

    sub_a = _pick(eval_a, "synthesis_source", a_targets)
    sub_b = _pick(eval_b, "q_type", b_targets)
    for it in sub_a:
        it["_split"] = "eval_a"
    for it in sub_b:
        it["_split"] = "eval_b"
    return sub_a, sub_b


def select_disjoint_p1_top4(
    ranked_p1: Sequence[int],
    chunk_map: Dict[int, Dict[str, Any]],
    exclude_titles: Set[str],
    title_cap: int = 1,
    top_n: int = 4,
) -> List[Dict[str, Any]]:
    """Select top_n Pass-1 chunks excluding top-1 Branch-A article(s) to form a disjoint hypothesis."""
    sel: List[Dict[str, Any]] = []
    tcnt: Dict[str, int] = {}
    for cid in ranked_p1:
        c = chunk_map.get(int(cid))
        if not c:
            continue
        ct = clean_title(c.get("title", ""))
        if ct and ct in exclude_titles:
            continue
        if title_cap > 0 and ct:
            if tcnt.get(ct, 0) >= title_cap:
                continue
            tcnt[ct] = tcnt.get(ct, 0) + 1
        sel.append(c)
        if len(sel) >= top_n:
            break
    if len(sel) < top_n:
        seen = {int(c["chunk_id"]) for c in sel}
        for cid in ranked_p1:
            ic = int(cid)
            if ic not in seen and ic in chunk_map:
                ct = clean_title(chunk_map[ic].get("title", ""))
                if ct and ct in exclude_titles:
                    continue
                sel.append(chunk_map[ic])
                seen.add(ic)
                if len(sel) >= top_n:
                    break
    return sel


def build_lex_rescue_query(
    q1: str,
    top_chunks: Sequence[Dict[str, Any]],
    tok_fn: Any,
    max_terms: int = 2,
) -> str:
    """Non-LLM Sudachi token bridge query for low-confidence NONE items (Rule Q&A #59)."""
    q1_toks = {t for t in tok_fn(q1) if len(t) >= 2}
    added: List[str] = []
    seen = set(q1_toks)
    for c in top_chunks[:2]:
        ct = clean_title(c.get("title", ""))
        for t in tok_fn(f"{ct} {c.get('text', '')[:260]}"):
            if len(t) >= 2 and t not in seen:
                seen.add(t)
                added.append(t)
                if len(added) >= max_terms:
                    return f"{q1} " + " ".join(added)
    return f"{q1} " + " ".join(added) if added else "NONE"


def merge_ranked_cids(lists: Sequence[Sequence[int]], cap: int) -> List[int]:
    out: List[int] = []
    seen: Set[int] = set()
    max_len = max((len(lst) for lst in lists), default=0)
    for rk in range(max_len):
        for lst in lists:
            if rk < len(lst):
                c = int(lst[rk])
                if c not in seen:
                    seen.add(c)
                    out.append(c)
                    if len(out) >= cap:
                        return out
    return out


def compute_recall_metrics(
    items: Sequence[Dict[str, Any]],
    pool_cids_by_qid: Dict[str, Set[int]],
    selected_by_qid: Dict[str, List[int]],
) -> Dict[str, Any]:
    """Compute Pool Oracle Recall and Selected Top-5/7 Recall across AxA, AxB, and subtypes."""
    buckets: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for it in items:
        sp = it.get("_split", "eval_b")
        if sp == "eval_a":
            buckets["axis_a"].append(it)
        else:
            buckets["axis_b"].append(it)
            qt = str(it.get("q_type", "unknown"))
            buckets[qt].append(it)
            if len(it.get("supporting_chunk_ids", [])) >= 2:
                buckets["all_2hop"].append(it)
            if qt.startswith("comparison_"):
                buckets["comparison_all"].append(it)

    out: Dict[str, Any] = {}
    for bname, grp in buckets.items():
        n = len(grp)
        if n == 0:
            continue
        p_both = p_prim = s_both = s_prim = 0
        for it in grp:
            qid = it["q_id"]
            supp = {int(c) for c in it.get("supporting_chunk_ids", [])}
            prim = int(it["primary_chunk_id"])
            pool = pool_cids_by_qid.get(qid, set())
            sel = set(selected_by_qid.get(qid, []))
            if supp and supp.issubset(pool):
                p_both += 1
            if prim in pool:
                p_prim += 1
            if supp and supp.issubset(sel):
                s_both += 1
            if prim in sel:
                s_prim += 1
        out[bname] = {
            "n": n,
            "pool_both": round(p_both / n, 4),
            "pool_prim": round(p_prim / n, 4),
            "sel_both": round(s_both / n, 4),
            "sel_prim": round(s_prim / n, 4),
        }
    return out


def build_config_node_and_pair_inputs(
    all_items: Sequence[Dict[str, Any]],
    p1_cands_by_qid: Dict[str, List[int]],
    p1_rrf_by_qid: Dict[str, List[Tuple[int, float]]],
    p1_rm_by_qid: Dict[str, Dict[str, Dict[int, int]]],
    p2_queries_by_qid: Dict[str, List[str]],
    p2_cands_by_qid: Dict[str, List[int]],
    p2_rrf_by_qid: Dict[str, Dict[int, float]],
    p2_rm_by_qid: Dict[str, Dict[str, Dict[int, int]]],
    p1_rr_raw: Dict[str, Dict[int, float]],
    p1_bg_raw: Dict[str, Dict[int, float]],
    p2_rr_raw_by_q: Dict[str, Dict[int, float]],
    p2_bg_raw_by_q: Dict[str, Dict[int, float]],
    chunk_map: Dict[int, Dict[str, Any]],
    tok_cache: Dict[int, Set[str]],
    ctitle_cache: Dict[int, str],
    q_embs: Dict[str, np.ndarray],
    q_idx_map: Dict[str, int],
    doc_mmaps: Dict[str, ShardedMmapEmbeddings],
    tok_fn: Any,
    ruri_weight: float = 0.55,
    pair_ce_top_m: int = 24,
) -> Tuple[Dict[str, List[Dict[str, Any]]], Dict[str, List[Dict[str, Any]]], List[Tuple[str, int, int, str]]]:
    """Build leakage-free Node rows & Pair-CE requests normalized strictly within each config's own candidate set."""
    from prepare_q2_v2_step7 import select_p1_top4_prompt_chunks

    w_r, w_b = float(ruri_weight), 1.0 - float(ruri_weight)
    rows_by_qid: Dict[str, List[Dict[str, Any]]] = {}
    pair_cands_by_qid: Dict[str, List[Dict[str, Any]]] = {}
    pair_ce_reqs: List[Tuple[str, int, int, str]] = []

    def _get_toks(cid: int) -> Set[str]:
        if cid not in tok_cache:
            co = chunk_map.get(cid, {})
            tok_cache[cid] = {t for t in tok_fn(f"{co.get('title', '')} {co.get('text', '')}") if len(t) >= 2}
        return tok_cache[cid]

    def _get_ct(cid: int) -> str:
        if cid not in ctitle_cache:
            ctitle_cache[cid] = clean_title(chunk_map.get(cid, {}).get("title", ""))
        return ctitle_cache[cid]

    for it in all_items:
        qid, q1 = it["q_id"], it["question"]
        p1_list = p1_cands_by_qid.get(qid, [])
        q2_list = [q for q in p2_queries_by_qid.get(qid, []) if q and q != "NONE"]
        p2_act = int(len(q2_list) > 0)
        p2_list = p2_cands_by_qid.get(qid, []) if p2_act else []

        p1_rr_d = {c: p1_rr_raw.get(qid, {}).get(c, -8.0) for c in p1_list if c in p1_rr_raw.get(qid, {})}
        p1_bg_d = {c: p1_bg_raw.get(qid, {}).get(c, -8.0) for c in p1_list if c in p1_bg_raw.get(qid, {})}
        # Local z-score over this config's Pass-1 pool
        from prepare_p1_answerer_data import zscore_scores
        p1_rz_d = zscore_scores(p1_rr_d)
        p1_bz_d = zscore_scores(p1_bg_d)
        p1_rb_d = {c: w_r * p1_rz_d.get(c, 0.0) + w_b * p1_bz_d.get(c, 0.0) for c in p1_rr_d}

        p2_rr_d: Dict[int, float] = {}
        p2_bg_d: Dict[int, float] = {}
        if p2_act and p2_list:
            for c in p2_list:
                rs = [p2_rr_raw_by_q.get(q, {}).get(c) for q in q2_list if c in p2_rr_raw_by_q.get(q, {})]
                bs = [p2_bg_raw_by_q.get(q, {}).get(c) for q in q2_list if c in p2_bg_raw_by_q.get(q, {})]
                if rs:
                    p2_rr_d[c] = max(rs)
                if bs:
                    p2_bg_d[c] = max(bs)
        p2_rz_d = zscore_scores(p2_rr_d) if p2_rr_d else {}
        p2_bz_d = zscore_scores(p2_bg_d) if p2_bg_d else {}
        p2_rb_d = {c: w_r * p2_rz_d.get(c, -3.0) + w_b * p2_bz_d.get(c, -3.0) for c in p2_rr_d}

        merged_cids = list(dict.fromkeys(p1_list + p2_list))
        if not merged_cids:
            continue

        qi1 = q_idx_map[q1]
        q2_idxs = [q_idx_map[q] for q in q2_list if q in q_idx_map] if p2_act else []
        cid_to_idx = {c: idx for idx, c in enumerate(merged_cids)}
        pool_vecs_by_m: Dict[str, np.ndarray] = {}
        q1_sim_by_m: Dict[str, np.ndarray] = {}
        q2_sim_by_m: Dict[str, np.ndarray] = {}
        for dname in ("ruri", "bge", "qwen"):
            dvecs = doc_mmaps[dname].fetch(merged_cids)
            pool_vecs_by_m[dname] = dvecs
            q1_sim_by_m[dname] = dvecs @ q_embs[dname][qi1]
            if q2_idxs:
                sims = np.stack([dvecs @ q_embs[dname][qi] for qi in q2_idxs], axis=0)
                q2_sim_by_m[dname] = sims.max(axis=0)
            else:
                q2_sim_by_m[dname] = np.zeros(len(merged_cids), dtype=np.float32)

        q1_sim_z = {m: z_norm_arr(arr) for m, arr in q1_sim_by_m.items()}
        q2_sim_z = {m: (z_norm_arr(arr) if p2_act else np.zeros_like(arr)) for m, arr in q2_sim_by_m.items()}

        best_rb_d = {c: max(p1_rb_d.get(c, -3.0), p2_rb_d.get(c, -3.0)) for c in merged_cids}
        title_groups: Dict[str, List[int]] = defaultdict(list)
        for c in merged_cids:
            title_groups[_get_ct(c)].append(c)
        within_rk: Dict[int, int] = {}
        same_cnt: Dict[int, int] = {}
        for grp in title_groups.values():
            grp.sort(key=lambda c: (-best_rb_d[c], c))
            for rk, c in enumerate(grp):
                within_rk[c] = rk
                same_cnt[c] = len(grp)

        ranked_p1 = sorted(p1_rb_d.keys(), key=lambda c: (-p1_rb_d[c], c))
        top4_p1 = select_p1_top4_prompt_chunks(ranked_p1, chunk_map, title_cap=2, top_n=4)
        p1_top3_text = " ".join(cobj.get("text", "") for cobj in top4_p1[:3])

        q1_toks = {t for t in tok_fn(q1) if len(t) >= 2}
        q2_joined = " ".join(q2_list)
        q2_toks = {t for t in tok_fn(q2_joined) if len(t) >= 2} if p2_act else set()
        q2_bridge_toks = q2_toks - q1_toks

        p1_d = dict(p1_rrf_by_qid.get(qid, []))
        p2_d = p2_rrf_by_qid.get(qid, {}) if p2_act else {}
        p1_rm = p1_rm_by_qid.get(qid, {})
        p2_rm = p2_rm_by_qid.get(qid, {}) if p2_act else {}

        t_to_id: Dict[str, int] = {}
        rows: List[Dict[str, Any]] = []
        for idx_c, cid in enumerate(merged_cids):
            co = chunk_map.get(cid)
            if not co:
                continue
            title, text = co.get("title", ""), co.get("text", "")
            ct = _get_ct(cid)
            ctoks = _get_toks(cid)
            max_sim_q1 = max(float(q1_sim_z[m][idx_c]) for m in ("ruri", "bge", "qwen"))
            mean_sim_q1 = sum(float(q1_sim_z[m][idx_c]) for m in ("ruri", "bge", "qwen")) / 3.0
            max_sim_q2 = max(float(q2_sim_z[m][idx_c]) for m in ("ruri", "bge", "qwen")) if p2_act else 0.0
            mean_sim_q2 = (sum(float(q2_sim_z[m][idx_c]) for m in ("ruri", "bge", "qwen")) / 3.0) if p2_act else 0.0

            rows.append({
                "q_id": qid, "chunk_id": cid, "q_type": it.get("q_type", "single_hop"),
                "label_supporting": 0, "label_primary": 0,
                "title_group_id": t_to_id.setdefault(title, len(t_to_id)),
                "clean_title": ct, "pass2_active": p2_act,
                "p1_rrf": float(p1_d.get(cid, 0.0)), "p2_rrf": float(p2_d.get(cid, 0.0)),
                "p1_hit_count": sum(1 for r in ("bm25", "ruri", "bge") if cid in p1_rm.get(r, {})),
                "p2_hit_count": sum(1 for r in ("bm25", "ruri", "bge") if cid in p2_rm.get(r, {})),
                "p1_rerank_ruri_z": float(p1_rz_d.get(cid, -3.0)), "p1_rerank_bge_z": float(p1_bz_d.get(cid, -3.0)),
                "p2_rerank_ruri_z": float(p2_rz_d.get(cid, -3.0)), "p2_rerank_bge_z": float(p2_bz_d.get(cid, -3.0)),
                "p1_rerank_ruri_raw": float(p1_rr_d.get(cid, -8.0)), "p1_rerank_bge_raw": float(p1_bg_d.get(cid, -8.0)),
                "p2_rerank_ruri_raw": float(p2_rr_d.get(cid, -8.0)), "p2_rerank_bge_raw": float(p2_bg_d.get(cid, -8.0)),
                "within_title_rank": int(within_rk[cid]), "same_title_count": int(same_cnt[cid]),
                "title_in_q2": int(bool(p2_act and len(ct) >= 2 and ct in q2_joined)),
                "title_in_p1_top3": int(bool(len(ct) >= 2 and ct in p1_top3_text and ct not in q1)),
                "q1_ruri_sim": float(q1_sim_by_m["ruri"][idx_c]), "q1_bge_sim": float(q1_sim_by_m["bge"][idx_c]),
                "q1_qwen_sim": float(q1_sim_by_m["qwen"][idx_c]), "q1_qwen_sim_z": float(q1_sim_z["qwen"][idx_c]),
                "q1_dense_spread": max_sim_q1 - mean_sim_q1,
                "q2_ruri_sim": float(q2_sim_by_m["ruri"][idx_c]), "q2_bge_sim": float(q2_sim_by_m["bge"][idx_c]),
                "q2_qwen_sim": float(q2_sim_by_m["qwen"][idx_c]), "q2_qwen_sim_z": float(q2_sim_z["qwen"][idx_c]),
                "q2_dense_spread": max_sim_q2 - mean_sim_q2,
                "q1_tok_overlap": len(q1_toks & ctoks) / max(1, len(q1_toks)),
                "q2_tok_overlap": len(q2_toks & ctoks) / max(1, len(q2_toks)) if q2_toks else 0.0,
                "title_in_q1": int(bool(title and title in q1)), "text_len": len(text),
            })
        rows_by_qid[qid] = rows

        if p2_act:
            p1_rc = sorted(p1_rb_d.keys(), key=lambda c: -p1_rb_d[c])[:10]
            p2_rc = sorted(p2_rb_d.keys(), key=lambda c: -p2_rb_d.get(c, -3.0))[:14]
            pair_set: List[Tuple[int, int]] = []
            seen_p: Set[Tuple[int, int]] = set()
            for c1 in p1_rc:
                for c2 in p2_rc:
                    if c1 == c2:
                        continue
                    key = (min(c1, c2), max(c1, c2))
                    if key not in seen_p:
                        seen_p.add(key)
                        pair_set.append((c1, c2))
            if pair_set:
                idx1 = np.array([cid_to_idx[c1] for c1, _ in pair_set], dtype=np.int64)
                idx2 = np.array([cid_to_idx[c2] for _, c2 in pair_set], dtype=np.int64)
                rc_m, ds_m = {}, {}
                for dname in ("ruri", "bge", "qwen"):
                    rc, ds, _, _ = compute_centered_residual_features(
                        q_embs[dname][qi1], pool_vecs_by_m[dname][idx1], pool_vecs_by_m[dname][idx2], pool_vecs_by_m[dname],
                    )
                    rc_m[dname], ds_m[dname] = rc, ds
                pair_recs: List[Dict[str, Any]] = []
                for pi, (c1, c2) in enumerate(pair_set):
                    co1, co2 = chunk_map[c1], chunk_map[c2]
                    ct1, ct2 = _get_ct(c1), _get_ct(c2)
                    toks1, toks2 = _get_toks(c1), _get_toks(c2)
                    pure_bridge = (toks1 & toks2) - q1_toks
                    q2_bov = len(pure_bridge & q2_bridge_toks) / max(1, len(q2_bridge_toks)) if q2_bridge_toks else 0.0
                    c1m2 = int(len(ct2) >= 2 and ct2 in co1.get("text", "") and ct2 not in q1)
                    c2m1 = int(len(ct1) >= 2 and ct1 in co2.get("text", "") and ct1 not in q1)
                    rc_mean = float(rc_m["ruri"][pi] + rc_m["bge"][pi] + rc_m["qwen"][pi]) / 3.0
                    ds_mean = float(ds_m["ruri"][pi] + ds_m["bge"][pi] + ds_m["qwen"][pi]) / 3.0
                    s1s = float(p1_rb_d.get(c1, -3.0))
                    s2s = float(p2_rb_d.get(c2, -3.0))
                    prio = 0.30 * s1s + 0.30 * s2s + 1.50 * rc_mean + 1.50 * ds_mean + 0.40 * (c1m2 or c2m1) + 0.05 * min(len(pure_bridge), 10)
                    pair_recs.append({
                        "c1": int(c1), "c2": int(c2), "y_pair": 0,
                        "same_title": int(ct1 == ct2 and bool(ct1)),
                        "p1_rb_c1": s1s, "p2_rb_c2": s2s,
                        "p1_ruri_raw_c1": float(p1_rr_d.get(c1, -8.0)), "p2_ruri_raw_c2": float(p2_rr_d.get(c2, -8.0)),
                        "p1_bge_raw_c1": float(p1_bg_d.get(c1, -8.0)), "p2_bge_raw_c2": float(p2_bg_d.get(c2, -8.0)),
                        "rescov_ruri": float(rc_m["ruri"][pi]), "rescov_bge": float(rc_m["bge"][pi]),
                        "rescov_qwen": float(rc_m["qwen"][pi]), "rescov_mean": rc_mean,
                        "dspan_ruri": float(ds_m["ruri"][pi]), "dspan_bge": float(ds_m["bge"][pi]),
                        "dspan_qwen": float(ds_m["qwen"][pi]), "dspan_mean": ds_mean,
                        "pure_bridge_cnt": len(pure_bridge), "q2_bridge_ov": float(q2_bov),
                        "c1_ment_c2": c1m2, "c2_ment_c1": c2m1,
                        "pair_ce_score": -8.0, "pair_ce_delta": 0.0,
                        "_prio": prio, "_bset": pure_bridge,
                    })
                pair_recs.sort(key=lambda r: -r["_prio"])
                for prec in pair_recs[:pair_ce_top_m]:
                    c1, c2 = prec["c1"], prec["c2"]
                    pair_ce_reqs.append((qid, c1, c2, pack_pair_ce_passage(chunk_map[c1], chunk_map[c2], prec["_bset"])))
                for prec in pair_recs:
                    prec.pop("_bset", None)
                pair_cands_by_qid[qid] = pair_recs

    return rows_by_qid, pair_cands_by_qid, pair_ce_reqs


def run_self_test() -> None:
    ea = [{"q_id": f"a{i}", "synthesis_source": "natural_jaquad_val" if i < 40 else "natural_jsquad_val"} for i in range(120)]
    eb = [
        {"q_id": f"b{i}", "q_type": qt, "supporting_chunk_ids": [1, 2], "primary_chunk_id": 2}
        for qt in ("bridge_strict", "bridge_normal", "bridge_relational", "comparison_cross_date", "comparison_same_pred", "single_hop")
        for i in range(110)
    ]
    sa, sb = sample_stratified_450(ea, eb, seed=42)
    assert len(sa) == 100 and len(sb) == 350

    cmap = {
        1: {"chunk_id": 1, "title": "東京（都市）", "text": "東京は日本の首都。"},
        2: {"chunk_id": 2, "title": "東京", "text": "東京の別チャンク。"},
        3: {"chunk_id": 3, "title": "京都", "text": "京都は古都。"},
        4: {"chunk_id": 4, "title": "大阪", "text": "大阪は商業都市。"},
    }
    dis = select_disjoint_p1_top4([1, 2, 3, 4], cmap, exclude_titles={"東京"}, title_cap=1, top_n=2)
    assert [int(c["chunk_id"]) for c in dis] == [3, 4]
    assert merge_ranked_cids([[1, 2, 3], [2, 4, 5]], cap=4) == [1, 2, 4, 3]

    rec = compute_recall_metrics(
        [{"q_id": "x1", "_split": "eval_b", "q_type": "bridge_strict", "supporting_chunk_ids": [1, 3], "primary_chunk_id": 3}],
        {"x1": {1, 2, 3}},
        {"x1": [1, 3]},
    )
    assert rec["bridge_strict"]["pool_both"] == 1.0 and rec["bridge_strict"]["sel_both"] == 1.0
    print("PILOT_STEP13A_RETRIEVAL_450_SELF_TEST_PASSED", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 13 Pilot 13A: Stratified 450-Item Retrieval & Multi-Q2 Pilot")
    parser.add_argument("--local_data", default="/content/rag_data")
    parser.add_argument("--eval_b", default="/content/drive/MyDrive/llm2026-final/Productions20261118/Phase4_train_p3_q2_grpo/Phase4_train_p3_q2_grpo/rag_eval_1200.jsonl")
    parser.add_argument("--eval_nat", default="")
    parser.add_argument("--ltr_v3_bundle", default="/content/drive/MyDrive/llm2026-final/Productions20261118/Phase7_Next_Steps/step9_ltr_v3_full_out/ltr_v3_bundle.pkl")
    parser.add_argument("--p2_ruri_dir", default="/content/drive/MyDrive/llm2026-final/Productions20261118/Phase3_train_answerer_model/Phase3_train_p1_answerer/p2_reranker_model/best_ruri_reranker")
    parser.add_argument("--champ_dir", default="/content/drive/MyDrive/llm2026-final/Productions20261118/Phase7_Next_Steps/answerer_v4_sft_soup_out/soup_v4sft_50_v3_50")
    parser.add_argument("--out_dir", default="/content/drive/MyDrive/llm2026-final/Productions20261118/Phase7_Next_Steps/pilot_step13a_out")
    parser.add_argument("--q2_repo", default=Q2_REPO)
    parser.add_argument("--q2_rev", default=Q2_BEST_REV)
    parser.add_argument("--ruri_weight", type=float, default=0.55)
    parser.add_argument("--lowconf_tau", type=float, default=0.85)
    parser.add_argument("--skip_e2e", action="store_true")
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
    eval_a, eval_b = sample_stratified_450(load_jsonl_items(eval_nat_path), load_jsonl_items(args.eval_b), seed=args.seed)
    all_items = eval_b + eval_a
    n_b = len(eval_b)
    print(f"[Pilot13A] Stratified subset: AxB={len(eval_b)}, AxA={len(eval_a)} (Total={len(all_items)})", flush=True)

    from benchmark_rag_retrieval import BM25Searcher, ChunkStore, EMBED_CONFIGS, EMB_INDICES, RERANKER_CONFIGS, Encoder, free_gpu, search_dense_index
    from prepare_p1_answerer_data import _sudachi_tok, run_bm25_gpu_batch, score_reranker_pairs_gpu_fast, zscore_scores
    from prepare_phase2b_q2_sft_data import format_q2_sft_prompt
    from prepare_q2_v2_step7 import clean_q2_candidate, select_p1_top4_prompt_chunks, weighted_rrf_fuse
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    with open(args.ltr_v3_bundle, "rb") as f:
        ltr_bundle = pickle.load(f)

    # --- 1. Unified Pass 1 Search (BM25 + Ruri + BGE + Qwen3-Emb) ---
    q1_list = list(dict.fromkeys(x["question"] for x in all_items))
    bm25 = BM25Searcher(os.path.join(args.local_data, "index", "bm25-sudachi-c"))
    p1_bm25 = run_bm25_gpu_batch(bm25, q1_list, k=150, batch_size=512)
    del bm25
    free_gpu()

    p1_dense: Dict[str, Dict[str, List[Tuple[int, float]]]] = {}
    for dname in ("ruri", "bge", "qwen"):
        p1_dense[dname] = search_dense_index(
            os.path.join(args.local_data, "index", EMB_INDICES[dname]), EMBED_CONFIGS[dname],
            q1_list, top_k=150, embed_bs=256, name=f"p13_p1_{dname}",
        )

    p1_rrf3, p1_rrf4, p1_rm = {}, {}, {}
    p1_60, p1_100, p1_4_100 = {}, {}, {}
    need_cids: Set[int] = set()
    for it in all_items:
        qid, q1 = it["q_id"], it["question"]
        per3 = {"bm25": p1_bm25.get(q1, []), "ruri": p1_dense["ruri"].get(q1, []), "bge": p1_dense["bge"].get(q1, [])}
        per4 = {**per3, "qwen": p1_dense["qwen"].get(q1, [])}
        p1_rm[qid] = {r: {int(c): rk for rk, (c, _) in enumerate(lst, 1)} for r, lst in per4.items()}
        f3 = weighted_rrf_fuse(per3, W_RRF_3, k=60)
        f4 = weighted_rrf_fuse(per4, W_RRF_4, k=60)
        p1_rrf3[qid], p1_rrf4[qid] = f3, f4
        p1_60[qid] = [c for c, _ in f3[:60]]
        p1_100[qid] = [c for c, _ in f3[:100]]
        p1_4_100[qid] = [c for c, _ in f4[:100]]
        need_cids.update(p1_100[qid])
        need_cids.update(p1_4_100[qid])

    store = ChunkStore(os.path.join(args.local_data, "data", "chunks"), os.path.join(args.local_data, "index"))
    chunk_map = {int(c["chunk_id"]): c for c in store.get_chunks(sorted(need_cids))}

    # Rerank union of Pass-1 candidates once
    p1_union_pairs, flat_qs_p1, flat_ps_p1 = [], [], []
    for it in all_items:
        qid, q1 = it["q_id"], it["question"]
        u_cids = list(dict.fromkeys(p1_100[qid] + p1_4_100[qid]))
        for c in u_cids:
            co = chunk_map.get(c)
            if co:
                p1_union_pairs.append((qid, c))
                flat_qs_p1.append(q1)
                flat_ps_p1.append(f"{co['title']}\n{co['text']}")

    ruri_spec = _resolve_ruri_reranker_spec(RERANKER_CONFIGS["ruri"], args.p2_ruri_dir)
    bge_spec = dict(RERANKER_CONFIGS["bge"])
    raw_p1_r = score_reranker_pairs_gpu_fast(ruri_spec, flat_qs_p1, flat_ps_p1, batch_size=1024, num_workers=4, label="P13-P1:Ruri")
    raw_p1_b = score_reranker_pairs_gpu_fast(bge_spec, flat_qs_p1, flat_ps_p1, batch_size=1024, num_workers=4, label="P13-P1:BGE")
    del flat_qs_p1, flat_ps_p1
    free_gpu()

    p1_rr_raw, p1_bg_raw = defaultdict(dict), defaultdict(dict)
    for (qid, cid), sr, sb in zip(p1_union_pairs, raw_p1_r, raw_p1_b):
        p1_rr_raw[qid][cid], p1_bg_raw[qid][cid] = float(sr), float(sb)

    w_r, w_b = float(args.ruri_weight), 1.0 - float(args.ruri_weight)
    top4_60, top4_100, top4_4_100, max_p1_rb100 = {}, {}, {}, {}
    for it in all_items:
        qid = it["q_id"]
        for c_src, dst in ((p1_60[qid], top4_60), (p1_100[qid], top4_100), (p1_4_100[qid], top4_4_100)):
            rz = zscore_scores({c: p1_rr_raw[qid][c] for c in c_src if c in p1_rr_raw[qid]})
            bz = zscore_scores({c: p1_bg_raw[qid][c] for c in c_src if c in p1_bg_raw[qid]})
            rb = {c: w_r * rz.get(c, 0.0) + w_b * bz.get(c, 0.0) for c in rz}
            ranked = [c for c, _ in sorted(rb.items(), key=lambda kv: (-kv[1], kv[0]))]
            dst[qid] = (ranked, select_p1_top4_prompt_chunks(ranked, chunk_map, title_cap=2, top_n=4))
            if dst is top4_100:
                max_p1_rb100[qid] = max(rb.values()) if rb else 0.0

    # --- 2. Q2 Branch A (P1=60, P1=100, P1_4RRF=100) + Disjoint Branch B ---
    tok_q2 = AutoTokenizer.from_pretrained(args.q2_repo, revision=args.q2_rev)
    llm_q2 = LLM(
        model=args.q2_repo, revision=args.q2_rev, dtype="bfloat16", max_model_len=2048,
        gpu_memory_utilization=0.45, enforce_eager=True, limit_mm_per_prompt={"image": 0, "video": 0}, seed=args.seed,
    )

    def _run_q2_batch(raw_prompts: Sequence[str]) -> List[str]:
        if not raw_prompts:
            return []
        unique_p = list(dict.fromkeys(raw_prompts))
        fmts = [_apply_chat(tok_q2, p) for p in unique_p]
        outs = llm_q2.generate(fmts, SamplingParams(temperature=0.0, max_tokens=48), use_tqdm=False)
        mp = {p: o.outputs[0].text for p, o in zip(unique_p, outs)}
        return [mp[p] for p in raw_prompts]

    prompts_60 = [format_q2_sft_prompt(it["question"], top4_60[it["q_id"]][1]) for it in all_items]
    prompts_100 = [format_q2_sft_prompt(it["question"], top4_100[it["q_id"]][1]) for it in all_items]
    prompts_4_100 = [format_q2_sft_prompt(it["question"], top4_4_100[it["q_id"]][1]) for it in all_items]
    outs_60 = _run_q2_batch(prompts_60)
    outs_100 = _run_q2_batch(prompts_100)
    outs_4_100 = _run_q2_batch(prompts_4_100)

    q2_a60, q2_a100, q2_a4 = {}, {}, {}
    for it, o1, o2, o3 in zip(all_items, outs_60, outs_100, outs_4_100):
        qid, q1 = it["q_id"], it["question"]
        q2_a60[qid] = clean_q2_candidate(o1, q1) or "NONE"
        q2_a100[qid] = clean_q2_candidate(o2, q1) or "NONE"
        q2_a4[qid] = clean_q2_candidate(o3, q1) or "NONE"

    # Disjoint Branch B (only when Q2_A != NONE)
    b_qids, b_prompts, lex_q = [], [], {}
    for it in all_items:
        qid, q1 = it["q_id"], it["question"]
        if q2_a100[qid] != "NONE":
            top_a = top4_100[qid][1]
            ex_t = {clean_title(top_a[0].get("title", ""))} if top_a else set()
            dis4 = select_disjoint_p1_top4(top4_100[qid][0], chunk_map, ex_t, title_cap=1, top_n=4)
            if dis4:
                b_qids.append(qid)
                b_prompts.append(format_q2_sft_prompt(q1, dis4))
        elif max_p1_rb100[qid] < args.lowconf_tau:
            lex_q[qid] = build_lex_rescue_query(q1, top4_100[qid][1], _sudachi_tok, max_terms=2)

    outs_b = _run_q2_batch(b_prompts)
    q1_lookup = {it["q_id"]: it["question"] for it in all_items}
    q2_b100 = {qid: (clean_q2_candidate(o, q1_lookup[qid]) or "NONE") for qid, o in zip(b_qids, outs_b)}

    # Free Q2 briefly so Pass-2 search & rerank uses full GPU, then generate Q3
    try:
        from vllm.distributed.parallel_state import destroy_distributed_environment, destroy_model_parallel
        destroy_model_parallel()
        destroy_distributed_environment()
    except Exception:
        pass
    del llm_q2
    free_gpu()

    # --- 3. Pass 2 Search & Rerank over union of Q2 queries ---
    all_p2_qs = list(dict.fromkeys(
        q for q in (
            list(q2_a60.values()) + list(q2_a100.values()) + list(q2_a4.values()) + list(q2_b100.values()) + list(lex_q.values())
        ) if q and q != "NONE"
    ))
    print(f"[Pilot13A] Unique Pass-2 queries: {len(all_p2_qs):,} (Branch-B active={len(b_qids)}, LexRescue={len(lex_q)})", flush=True)

    def _search_and_rerank_queries(q_list: Sequence[str], top_k: int, tag_prefix: str) -> Tuple[
        Dict[str, List[Tuple[int, float]]], Dict[str, List[Tuple[int, float]]], Dict[str, Dict[str, Dict[int, int]]],
        Dict[str, Dict[int, float]], Dict[str, Dict[int, float]],
    ]:
        if not q_list:
            return {}, {}, {}, {}, {}
        bm = BM25Searcher(os.path.join(args.local_data, "index", "bm25-sudachi-c"))
        b_res = run_bm25_gpu_batch(bm, q_list, k=top_k, batch_size=512)
        del bm
        free_gpu()
        d_res = {}
        for dname in ("ruri", "bge", "qwen"):
            d_res[dname] = search_dense_index(
                os.path.join(args.local_data, "index", EMB_INDICES[dname]), EMBED_CONFIGS[dname],
                q_list, top_k=top_k, embed_bs=256, name=f"{tag_prefix}_{dname}",
            )
        rrf3_d, rrf4_d, rm_d = {}, {}, {}
        fetch_need: Set[int] = set()
        for q in q_list:
            per3 = {"bm25": b_res.get(q, []), "ruri": d_res["ruri"].get(q, []), "bge": d_res["bge"].get(q, [])}
            per4 = {**per3, "qwen": d_res["qwen"].get(q, [])}
            rm_d[q] = {r: {int(c): rk for rk, (c, _) in enumerate(lst, 1)} for r, lst in per4.items()}
            rrf3_d[q] = weighted_rrf_fuse(per3, W_RRF_3, k=60)[:top_k]
            rrf4_d[q] = weighted_rrf_fuse(per4, W_RRF_4, k=60)[:top_k]
            for c, _ in rrf3_d[q]:
                if c not in chunk_map:
                    fetch_need.add(c)
            for c, _ in rrf4_d[q]:
                if c not in chunk_map:
                    fetch_need.add(c)
        if fetch_need:
            for co in store.get_chunks(sorted(fetch_need)):
                chunk_map[int(co["chunk_id"])] = co

        f_meta, f_qs, f_ps = [], [], []
        for q in q_list:
            uc = list(dict.fromkeys([c for c, _ in rrf3_d[q]] + [c for c, _ in rrf4_d[q]]))
            for c in uc:
                co = chunk_map.get(c)
                if co:
                    f_meta.append((q, c))
                    f_qs.append(q)
                    f_ps.append(f"{co['title']}\n{co['text']}")
        rr_raw, bg_raw = defaultdict(dict), defaultdict(dict)
        if f_meta:
            sr_l = score_reranker_pairs_gpu_fast(ruri_spec, f_qs, f_ps, batch_size=1024, num_workers=4, label=f"{tag_prefix}:Ruri")
            sb_l = score_reranker_pairs_gpu_fast(bge_spec, f_qs, f_ps, batch_size=1024, num_workers=4, label=f"{tag_prefix}:BGE")
            free_gpu()
            for (q, c), sr, sb in zip(f_meta, sr_l, sb_l):
                rr_raw[q][c], bg_raw[q][c] = float(sr), float(sb)
        return rrf3_d, rrf4_d, rm_d, rr_raw, bg_raw

    p2_rrf3, p2_rrf4, p2_rm, p2_rr_raw, p2_bg_raw = _search_and_rerank_queries(all_p2_qs, top_k=80, tag_prefix="p13_p2")

    # --- 3b. Conditional Hop-3 (Q3) when Pass-2 surfaces unseen articles ---
    q3_by_qid: Dict[str, str] = {}
    q3_reqs: List[Tuple[str, str, str]] = []
    for it in all_items:
        qid, q1 = it["q_id"], it["question"]
        if q2_a100[qid] == "NONE":
            continue
        seen_t = {clean_title(c.get("title", "")) for c in top4_100[qid][1]}
        p2_qs_item = [q for q in (q2_a100[qid], q2_b100.get(qid, "NONE")) if q != "NONE"]
        cand_scores: Dict[int, float] = {}
        for q in p2_qs_item:
            rz = zscore_scores(p2_rr_raw.get(q, {}))
            bz = zscore_scores(p2_bg_raw.get(q, {}))
            for c in rz:
                cand_scores[c] = max(cand_scores.get(c, -9.0), w_r * rz.get(c, 0.0) + w_b * bz.get(c, 0.0))
        new_cids = [c for c, _ in sorted(cand_scores.items(), key=lambda kv: -kv[1]) if clean_title(chunk_map[c].get("title", "")) not in seen_t]
        if not new_cids:
            continue
        q3_ctx = top4_100[qid][1][:2] + [chunk_map[c] for c in new_cids[:2]]
        q3_reqs.append((qid, q1, format_q2_sft_prompt(q1, q3_ctx)))

    if q3_reqs:
        llm_q2 = LLM(
            model=args.q2_repo, revision=args.q2_rev, dtype="bfloat16", max_model_len=2048,
            gpu_memory_utilization=0.45, enforce_eager=True, limit_mm_per_prompt={"image": 0, "video": 0}, seed=args.seed,
        )
        u_p3 = list(dict.fromkeys(p for _, _, p in q3_reqs))
        outs3 = llm_q2.generate([_apply_chat(tok_q2, p) for p in u_p3], SamplingParams(temperature=0.0, max_tokens=48), use_tqdm=False)
        mp3 = {p: o.outputs[0].text for p, o in zip(u_p3, outs3)}
        for qid, q1, p in q3_reqs:
            cand3 = clean_q2_candidate(mp3[p], q1) or "NONE"
            if cand3 != "NONE" and cand3 not in (q2_a100[qid], q2_b100.get(qid, "NONE")):
                q3_by_qid[qid] = cand3
        try:
            from vllm.distributed.parallel_state import destroy_distributed_environment, destroy_model_parallel
            destroy_model_parallel()
            destroy_distributed_environment()
        except Exception:
            pass
        del llm_q2
        free_gpu()

    new_q3_list = [q for q in dict.fromkeys(q3_by_qid.values()) if q not in p2_rrf3]
    print(f"[Pilot13A] Conditional Pass-3 fired={len(q3_by_qid)} (new unique Q3={len(new_q3_list)})", flush=True)
    if new_q3_list:
        r3_d, r4_d, rm3_d, rr3, bg3 = _search_and_rerank_queries(new_q3_list, top_k=40, tag_prefix="p13_p3")
        p2_rrf3.update(r3_d)
        p2_rrf4.update(r4_d)
        p2_rm.update(rm3_d)
        p2_rr_raw.update(rr3)
        p2_bg_raw.update(bg3)
    store.close()

    # --- 4. Encode all queries once & Score all 6 Retrieval Configs ---
    all_qs_enc = list(dict.fromkeys(q1_list + all_p2_qs + list(q3_by_qid.values())))
    q_idx_map = {q: i for i, q in enumerate(all_qs_enc)}
    q_embs: Dict[str, np.ndarray] = {}
    doc_mmaps: Dict[str, ShardedMmapEmbeddings] = {}
    for dname in ("ruri", "bge", "qwen"):
        enc = Encoder(EMBED_CONFIGS[dname])
        q_embs[dname] = enc.encode(all_qs_enc, batch_size=128)
        del enc
        free_gpu()
        doc_mmaps[dname] = ShardedMmapEmbeddings(os.path.join(args.local_data, "index", EMB_INDICES[dname]))

    # Prepare per-config candidate maps
    configs_spec: Dict[str, Dict[str, Any]] = {}

    def _build_cfg(name: str, use_4rrf: bool, p1_cap: int, branches: str) -> None:
        p1_map, p1_rrf_map, q2_map, p2_c_map, p2_rrf_map, p2_rm_map = {}, {}, {}, {}, {}, {}
        for it in all_items:
            qid = it["q_id"]
            p1_rrf_src = p1_rrf4[qid] if use_4rrf else p1_rrf3[qid]
            p1_rrf_map[qid] = p1_rrf_src
            p1_map[qid] = [c for c, _ in p1_rrf_src[:p1_cap]]

            qa = q2_a4[qid] if use_4rrf else (q2_a60[qid] if p1_cap == 60 else q2_a100[qid])
            qs: List[str] = []
            if qa != "NONE":
                qs.append(qa)
                if "b" in branches and q2_b100.get(qid, "NONE") not in ("NONE", qa):
                    qs.append(q2_b100[qid])
                if "p3" in branches and q3_by_qid.get(qid, "NONE") not in ("NONE", qa, q2_b100.get(qid, "NONE")):
                    qs.append(q3_by_qid[qid])
            elif "lex" in branches and qid in lex_q and lex_q[qid] != "NONE":
                qs.append(lex_q[qid])

            q2_map[qid] = qs
            if not qs:
                p2_c_map[qid] = []
                p2_rrf_map[qid] = {}
                p2_rm_map[qid] = {}
                continue

            rrf_src = p2_rrf4 if use_4rrf else p2_rrf3
            per_branch_cids: List[List[int]] = []
            rrf_agg: Dict[int, float] = {}
            rm_agg: Dict[str, Dict[int, int]] = {"bm25": {}, "ruri": {}, "bge": {}}
            for bi, q in enumerate(qs):
                cap_b = 60 if (bi == 0 and p1_cap == 60) else (80 if bi == 0 else (50 if bi == 1 else 40))
                bl = rrf_src.get(q, [])[:cap_b]
                per_branch_cids.append([c for c, _ in bl])
                for c, v in bl:
                    rrf_agg[c] = max(rrf_agg.get(c, 0.0), float(v))
                for rn in ("bm25", "ruri", "bge"):
                    for c, rk in p2_rm.get(q, {}).get(rn, {}).items():
                        if c not in rm_agg[rn] or rk < rm_agg[rn][c]:
                            rm_agg[rn][c] = rk
            p2_cap = 60 if p1_cap == 60 else (80 if len(qs) == 1 else (95 if len(qs) == 2 else 110))
            p2_c_map[qid] = merge_ranked_cids(per_branch_cids, cap=p2_cap)
            p2_rrf_map[qid] = rrf_agg
            p2_rm_map[qid] = rm_agg

        configs_spec[name] = {
            "p1_cands": p1_map, "p1_rrf": p1_rrf_map, "q2_list": q2_map,
            "p2_cands": p2_c_map, "p2_rrf": p2_rrf_map, "p2_rm": p2_rm_map,
            "pair_ce_m": 16 if p1_cap == 60 else 28,
        }

    _build_cfg("C0_step9b_base", False, 60, "a")
    _build_cfg("C1_p1_100_p2_80", False, 100, "a")
    _build_cfg("C2_disjoint_2branch", False, 100, "ab")
    _build_cfg("C3_c2_plus_cond_p3", False, 100, "abp3")
    _build_cfg("C4_c2_plus_4rrf", True, 100, "ab")
    _build_cfg("C5_c2_plus_lowconf", False, 100, "ablex")

    tok_cache: Dict[int, Set[str]] = {}
    ctitle_cache: Dict[int, str] = {}
    built_cfg_data: Dict[str, Tuple[Dict[str, List[Dict[str, Any]]], Dict[str, List[Dict[str, Any]]]]] = {}
    union_ce: Dict[Tuple[str, int, int], str] = {}
    q1_by_qid = {it["q_id"]: it["question"] for it in all_items}

    for cname, cspec in configs_spec.items():
        rbq, pbq, ce_reqs = build_config_node_and_pair_inputs(
            all_items, cspec["p1_cands"], cspec["p1_rrf"], p1_rm, cspec["q2_list"],
            cspec["p2_cands"], cspec["p2_rrf"], cspec["p2_rm"],
            p1_rr_raw, p1_bg_raw, p2_rr_raw, p2_bg_raw,
            chunk_map, tok_cache, ctitle_cache, q_embs, q_idx_map, doc_mmaps, _sudachi_tok,
            ruri_weight=args.ruri_weight, pair_ce_top_m=cspec["pair_ce_m"],
        )
        built_cfg_data[cname] = (rbq, pbq)
        for qid, c1, c2, psg in ce_reqs:
            union_ce.setdefault((qid, c1, c2), psg)

    # Deduplicated single Pair-CE GPU pass
    ce_keys = list(union_ce.keys())
    print(f"[Pilot13A] Running deduplicated Pair-CE on {len(ce_keys):,} unique pairs...", flush=True)
    ruri_pair_spec = {**ruri_spec, "max_length": 768}
    ce_scores = score_reranker_pairs_gpu_fast(
        ruri_pair_spec, [q1_by_qid[k[0]] for k in ce_keys], [union_ce[k] for k in ce_keys],
        batch_size=512, num_workers=4, label="P13-PairCE:Ruri",
    ) if ce_keys else []
    free_gpu()
    ce_lookup = {k: float(sc) for k, sc in zip(ce_keys, ce_scores)}

    # Populate Pair-CE & score LTR_v3 for each config
    retrieval_results: Dict[str, Any] = {}
    selected_by_cfg: Dict[str, Dict[str, List[int]]] = {}
    print("\n================ Pilot 13A: 450-Item Retrieval Recall Comparison ================", flush=True)
    hdr = f"{'Config':22s} | {'AxA_P':>6s} {'AxA_S':>6s} | {'AxB_P':>6s} {'AxB_S':>6s} | {'bs_P':>6s} {'bs_S':>6s} | {'bn_S':>6s} {'br_S':>6s} {'cmp_S':>6s} | {'p2%':>5s}"
    print(hdr, flush=True)
    print("-" * len(hdr), flush=True)

    for cname, cspec in configs_spec.items():
        rbq, pbq = built_cfg_data[cname]
        for qid, plist in pbq.items():
            r_raw = p1_rr_raw.get(qid, {})
            qs_act = cspec["q2_list"].get(qid, [])
            for prec in plist:
                c1, c2 = prec["c1"], prec["c2"]
                r2_best = max([float(p2_rr_raw.get(q, {}).get(c2, -8.0)) for q in qs_act] or [-8.0])
                best_s = max(float(r_raw.get(c1, -8.0)), float(r_raw.get(c2, -8.0)), r2_best)
                sc = ce_lookup.get((qid, c1, c2))
                if sc is not None:
                    prec["pair_ce_score"] = sc
                    prec["pair_ce_delta"] = sc - best_s
                else:
                    prec["pair_ce_score"] = max(float(r_raw.get(c1, -8.0)), r2_best)
                    prec["pair_ce_delta"] = 0.0

        sel_map = score_and_select_ltr_v3_bundle(ltr_bundle, rbq, pbq)
        selected_by_cfg[cname] = sel_map
        pool_map = {it["q_id"]: set(cspec["p1_cands"][it["q_id"]]) | set(cspec["p2_cands"][it["q_id"]]) for it in all_items}
        rec = compute_recall_metrics(all_items, pool_map, sel_map)
        p2_fire = sum(1 for it in all_items if cspec["q2_list"].get(it["q_id"])) / max(1, len(all_items))
        retrieval_results[cname] = {"recall": rec, "p2_fire_rate": round(p2_fire, 4)}
        print(
            f"{cname:22s} | {rec['axis_a']['pool_both']:6.4f} {rec['axis_a']['sel_both']:6.4f} | "
            f"{rec['axis_b']['pool_both']:6.4f} {rec['axis_b']['sel_both']:6.4f} | "
            f"{rec['bridge_strict']['pool_both']:6.4f} {rec['bridge_strict']['sel_both']:6.4f} | "
            f"{rec['bridge_normal']['sel_both']:6.4f} {rec['bridge_relational']['sel_both']:6.4f} "
            f"{rec['comparison_all']['sel_both']:6.4f} | {p2_fire:5.1%}",
            flush=True,
        )

    # --- 5. Optional Single-Load E2E Verification with Champion Answerer ---
    e2e_results: Dict[str, Any] = {}
    if not args.skip_e2e:
        ranked_cfgs = sorted(
            [c for c in configs_spec if c != "C0_step9b_base"],
            key=lambda c: (-retrieval_results[c]["recall"]["axis_b"]["sel_both"], -retrieval_results[c]["recall"]["bridge_strict"]["sel_both"]),
        )
        eval_cfgs = ["C0_step9b_base"] + ranked_cfgs[:2]
        mega_prompts, mega_ctxs, slices = [], [], []
        for cname in eval_cfgs:
            start_i = len(mega_prompts)
            sel_map = selected_by_cfg[cname]
            for it in all_items:
                ctxs = [chunk_map[c] for c in sel_map.get(it["q_id"], []) if c in chunk_map]
                mega_prompts.append(format_answer_prompt(it["question"], ctxs))
                mega_ctxs.append(ctxs)
            slices.append((cname, start_i, len(mega_prompts)))

        print(f"\n[Pilot13A] Running single-load vLLM E2E on {eval_cfgs} ({len(mega_prompts)} prompts)...", flush=True)
        outs_all = generate_answerer_outputs_v2(
            args.champ_dir, None, mega_prompts, mega_ctxs, dtype_str="bfloat16", max_new_tokens=128, gpu_memory_utilization=0.55,
        )
        for cname, s_i, e_i in slices:
            sub_outs = outs_all[s_i:e_i]
            ax_b = score_axis_predictions(eval_b, sub_outs[:n_b], group_key="q_type")
            ax_a = score_axis_predictions(eval_a, sub_outs[n_b:], group_key="synthesis_source")
            flat = summarize_dual_metrics(ax_a, ax_b)
            e2e_results[cname] = {"summary": flat, "axis_a": ax_a, "axis_b": ax_b}
            print(
                f"  [E2E:{cname:20s}] joint={flat['dual_joint']:.4f} | EM={flat['dual_em']:.4f} "
                f"CID={flat['dual_prim_cid']:.4f} | bs_EM={flat['ax_b_bs_em']:.4f} bs_CID={flat['ax_b_bs_cid']:.4f}",
                flush=True,
            )

    out_json = os.path.join(args.out_dir, "pilot_step13a_summary.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(
            {"retrieval": retrieval_results, "e2e": e2e_results, "elapsed_sec": round(time.time() - t0, 2)},
            f, ensure_ascii=False, indent=2,
        )
    print(f"\n[Done] Pilot 13A complete ({time.time() - t0:.1f}s) -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
