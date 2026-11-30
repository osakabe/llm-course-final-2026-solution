#!/usr/bin/env python3
"""
Phase 14C Fast Follow-up Pilot (G4 ~4-5 min): Compare I / J / K / L Gated Verbatim Pruning + PairTail.

Directly tests separating 1-hop & Comparison (`F`/`I` order-preserved pruning) from 2-hop Bridge
(`H` PairTail + low-CE drop) without any question-keyword heuristics or label leakage:
  - A_Full_Baseline     : Unpruned full chunks (`0.7981`)
  - I_F_DropLowCE       : Order-preserved `F` (Win2 + keep_lead + margin=0.6) + drop low-CE tail chunks (< -2.5)
  - J_Gate_Pass2        : `pass2_active=False` -> `F` | `pass2_active=True` -> `H` (PairTail + drop < -2.5)
  - K_Gate_Struct       : Structural gate: 1-hop -> `F`, Comparison/non-bridge Pass2 -> `I`, Bridge -> `H`
  - L_Gate_Struct_Tight : Same structural gate as `K`, but Bridge tail chunks use tight `E`-style compression (no lead/margin)

Also logs per-`q_type` `pass2_rate` and `h_rate` + Baseline-vs-Variant EM/CID Flip tables.
Compliance (Rule 6.2): Never prints or logs raw QA text, titles, or chunk contents.
"""

import os

os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")

import argparse
from collections import defaultdict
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

from eval_answerer_v2_dual_axis import generate_answerer_outputs_v2, score_axis_predictions  # noqa: E402
from pilot_step12a_zero_train_prompt_and_slot import format_prompt_variant, summarize_dual_metrics  # noqa: E402
from pilot_step14a_fresh_08b_8k_ablation import ensure_local_bm25_and_chunks  # noqa: E402
from pilot_step14c_window_pruning import (  # noqa: E402
    DEFAULT_GENERIC_TITLES,
    build_chunk_windows,
    compute_flip_counts,
    order_with_tail_chunks,
    select_pruned_chunk_text_v2,
)
from prepare_answerer_v2_step6 import DEFAULT_P2_RURI_RERANKER, _resolve_ruri_reranker_spec  # noqa: E402
from prepare_natural_qa_corpus_match import clean_title  # noqa: E402
from step13_4_train_ltr_v4 import (  # noqa: E402
    aggregate_v4_pair_to_node_features,
    build_v4_extended_node_matrix,
    build_v4_pair_matrix,
)
from train_lean_ltr_v2 import build_phase5_30_features, slot_rank, z_norm_arr  # noqa: E402
from train_ltr_v3_step9 import (  # noqa: E402
    BASE_DROP_FEATURES,
    adaptive_knit_ses_select,
    order_selected_as_slot33,
    predict_lr_lgb,
    surgical_slot_select,
)


def surgical_slot_select_k(
    cids: np.ndarray,
    s_node: np.ndarray,
    aux: Dict[str, Any],
    pair_recs: Sequence[Dict[str, Any]],
    pair_probs: np.ndarray,
    tau_bridge: float = 0.45,
    p2_k: int = 10,
    pair_rescue_only_from_8_onward: bool = False,
) -> List[int]:
    """Generalized surgical_slot_select allowing K>7 Pass-2 candidate inspection."""
    p2_act = bool(aux.get("pass2_active", False))
    base_slot = slot_rank(cids, s_node, aux, h1_slots=3, h2_slots=3, max_per_title=0)
    if not p2_act or len(base_slot) <= 5:
        return base_slot[: (p2_k if p2_act else 5)]

    score_map = {int(cids[i]): float(s_node[i]) for i in range(len(cids))}
    s_vals = np.array(list(score_map.values()), dtype=np.float64)
    span = max(1e-6, float(s_vals.max() - s_vals.min()))
    s_norm = {c: (v - float(s_vals.min())) / span for c, v in score_map.items()}

    core = list(base_slot[:5])
    core_set = set(core)
    best_partners: Dict[int, float] = defaultdict(float)
    for pi, pr in enumerate(pair_recs):
        w = float(pair_probs[pi])
        if w < tau_bridge:
            continue
        c1, c2 = int(pr["c1"]), int(pr["c2"])
        if c1 in core[:4] and c2 not in core_set:
            best_partners[c2] = max(best_partners[c2], 0.65 * w + 0.35 * s_norm.get(c2, 0.0))
        if c2 in core[:4] and c1 not in core_set:
            best_partners[c1] = max(best_partners[c1], 0.65 * w + 0.35 * s_norm.get(c1, 0.0))

    rescue = [c for c, _ in sorted(best_partners.items(), key=lambda kv: (-kv[1], kv[0])) if c not in core_set]
    merged7: List[int] = list(core)
    for c in rescue + base_slot[5:]:
        if c not in merged7:
            merged7.append(c)
        if len(merged7) >= 7:
            break

    if p2_k <= 7:
        return order_selected_as_slot33(merged7[:7], cids, s_node, aux)

    merged_ext = list(merged7)
    cand_tail = [c for c in rescue + base_slot[5:] if c not in merged_ext]
    if pair_rescue_only_from_8_onward:
        rescue_set = set(rescue)
        cand_tail = [c for c in cand_tail if c in rescue_set]
    for c in cand_tail:
        merged_ext.append(c)
        if len(merged_ext) >= p2_k:
            break
    return order_selected_as_slot33(merged_ext[:p2_k], cids, s_node, aux)


def extract_ltr_v4_routing_signals(
    ltr_v4_bundle: Dict[str, Any],
    rows_by_qid: Dict[str, List[Dict[str, Any]]],
    pair_candidates_by_qid: Dict[str, List[Dict[str, Any]]],
    qids_subset: Sequence[str],
    doc_ruri_pool: Optional[Dict[str, Dict[int, Any]]] = None,
    with_k10: bool = False,
) -> Dict[str, Dict[str, Any]]:
    """Run LTR_v4 inference and return ranked cids + structural bridge routing signals per qid."""
    sub_rows = {q: rows_by_qid[q] for q in qids_subset if q in rows_by_qid}
    ruri_w = float(ltr_v4_bundle.get("ruri_weight", 0.55))
    drop_cols = ltr_v4_bundle.get("drop_base_names", BASE_DROP_FEATURES)
    w_lr_p = float(ltr_v4_bundle.get("w_lr_pair", 0.50))
    w_lr_n = float(ltr_v4_bundle.get("w_lr_node", 0.55))
    w_supp = float(ltr_v4_bundle.get("w_supp", 0.55))
    tau_b = float(ltr_v4_bundle.get("tau_bridge", 0.45))
    sel_name = str(ltr_v4_bundle.get("best_selector", "LTR_v4_SurgicalSlot33"))

    qids, _, cids_per_q, X30_per_q, _, _, aux_per_q = build_phase5_30_features(sub_rows, ruri_weight=ruri_w)
    signals: Dict[str, Dict[str, Any]] = {}

    for i, qid in enumerate(qids):
        rs = sub_rows[qid]
        aux = aux_per_q[i]
        aux["p1_rrf_map"] = {int(r["chunk_id"]): float(r.get("p1_rrf", 0.0)) for r in rs}
        aux["p2_rrf_map"] = {int(r["chunk_id"]): float(r.get("p2_rrf", 0.0)) for r in rs}

        pr = pair_candidates_by_qid.get(qid, [])
        p_probs = (
            predict_lr_lgb(
                ltr_v4_bundle["pair_scaler"], ltr_v4_bundle["pair_lr"], ltr_v4_bundle["pair_gb"],
                build_v4_pair_matrix(pr)[0], w_lr=w_lr_p,
            )
            if pr else np.zeros(0)
        )
        p_agg10 = aggregate_v4_pair_to_node_features(cids_per_q[i], pr, p_probs)
        X_nd = build_v4_extended_node_matrix(X30_per_q[i], rs, p_agg10, drop_base_names=drop_cols)
        s_supp = predict_lr_lgb(ltr_v4_bundle["node_supp_scaler"], ltr_v4_bundle["node_supp_lr"], ltr_v4_bundle["node_supp_gb"], X_nd, w_lr=w_lr_n)
        s_prim = predict_lr_lgb(ltr_v4_bundle["node_prim_scaler"], ltr_v4_bundle["node_prim_lr"], ltr_v4_bundle["node_prim_gb"], X_nd, w_lr=w_lr_n)
        s_node = w_supp * z_norm_arr(s_supp) + (1.0 - w_supp) * z_norm_arr(s_prim)
        prim_map = {int(c): float(v) for c, v in zip(cids_per_q[i], s_prim)}
        row_by_cid = {int(r["chunk_id"]): r for r in rs}

        if sel_name == "LTR_v4_Slot33":
            k_lim = 7 if aux["pass2_active"] else 5
            sel = slot_rank(cids_per_q[i], s_node, aux, h1_slots=3, h2_slots=3, max_per_title=0)[:k_lim]
        elif sel_name == "LTR_v4_KNIT_Slot33":
            dv = doc_ruri_pool.get(qid) if doc_ruri_pool else None
            knit_sel = adaptive_knit_ses_select(cids_per_q[i], s_node, aux, rs, pr, p_probs, doc_vecs=dv, tau_bridge=tau_b)
            sel = order_selected_as_slot33(knit_sel, cids_per_q[i], s_node, aux)
        else:
            sel = surgical_slot_select(cids_per_q[i], s_node, aux, pr, p_probs, tau_bridge=tau_b)

        def _find_best_pair(sel_cids: Sequence[int]) -> Tuple[Optional[int], Optional[int], float, Optional[Dict[str, Any]]]:
            bp_l = max(sel_cids, key=lambda c: prim_map.get(int(c), -1e9)) if sel_cids else None
            part_l, b_prob_l, b_rec_l = None, 0.0, None
            if sel_cids and bp_l is not None:
                ss = set(sel_cids)
                bp_best = -1.0
                for pi, rec in enumerate(pr):
                    c1, c2 = int(rec["c1"]), int(rec["c2"])
                    prob = float(p_probs[pi])
                    if c1 == bp_l and c2 in ss and c2 != bp_l and prob > bp_best:
                        bp_best, part_l, b_rec_l = prob, c2, rec
                    elif c2 == bp_l and c1 in ss and c1 != bp_l and prob > bp_best:
                        bp_best, part_l, b_rec_l = prob, c1, rec
                b_prob_l = max(0.0, bp_best)
            return (int(bp_l) if bp_l is not None else None), (int(part_l) if part_l is not None else None), float(b_prob_l), b_rec_l

        bp, partner, best_pair_prob, best_pair_rec = _find_best_pair(sel)

        # Structural signals for Bridge vs Comparison distinction (zero query-word heuristics)
        bp_row = row_by_cid.get(int(bp), {}) if bp is not None else {}
        bp_is_p2_spec = bool(float(bp_row.get("p2_rrf", 0.0)) > float(bp_row.get("p1_rrf", 0.0)))
        has_directed_rec = bool(
            best_pair_rec is not None and (
                int(best_pair_rec.get("c1_ment_c2", 0)) == 1
                or int(best_pair_rec.get("c2_ment_c1", 0)) == 1
                or float(best_pair_rec.get("q2_bridge_ov", 0.0)) > 0.0
            )
        )
        sorted_prim = sorted((prim_map.get(int(c), -1e9) for c in sel), reverse=True)
        prim_margin = (sorted_prim[0] - sorted_prim[1]) if len(sorted_prim) >= 2 else 1.0

        sig_d: Dict[str, Any] = {
            "base_cids": list(sel),
            "pass2_active": bool(aux["pass2_active"]),
            "best_prim": bp,
            "best_partner": partner,
            "best_pair_prob": float(best_pair_prob),
            "bp_is_p2_spec": bp_is_p2_spec,
            "has_directed_rec": has_directed_rec,
            "prim_margin": float(prim_margin),
        }
        if with_k10:
            sel_k10 = surgical_slot_select_k(cids_per_q[i], s_node, aux, pr, p_probs, tau_bridge=tau_b, p2_k=10, pair_rescue_only_from_8_onward=False)
            sel_k10_p = surgical_slot_select_k(cids_per_q[i], s_node, aux, pr, p_probs, tau_bridge=tau_b, p2_k=10, pair_rescue_only_from_8_onward=True)
            bp10, pt10, pr10, _ = _find_best_pair(sel_k10)
            bp10p, pt10p, pr10p, _ = _find_best_pair(sel_k10_p)
            sig_d["k10"] = {"base_cids": list(sel_k10), "best_prim": bp10, "best_partner": pt10, "best_pair_prob": pr10}
            sig_d["k10_pair"] = {"base_cids": list(sel_k10_p), "best_prim": bp10p, "best_partner": pt10p, "best_pair_prob": pr10p}
        signals[qid] = sig_d

    return signals


def decide_struct_bridge_gate(
    sig: Dict[str, Any],
    q1: str,
    cmap: Dict[int, Dict[str, Any]],
    q_diff_toks: Set[str],
    pair_prob_thresh: float = 0.40,
) -> bool:
    """Decide structurally whether a Pass-2 query should use Bridge `H` (PairTail) vs Comparison/1-hop `I`."""
    if not sig.get("pass2_active"):
        return False
    bp = sig.get("best_prim")
    partner = sig.get("best_partner")
    if bp is None or partner is None:
        return False

    t_bp = clean_title(cmap.get(bp, {}).get("title", ""))
    t_pt = clean_title(cmap.get(partner, {}).get("title", ""))
    both_titles_in_q1 = bool(
        len(t_bp) >= 2 and len(t_pt) >= 2 and t_bp != t_pt and (t_bp in q1) and (t_pt in q1)
    )
    if both_titles_in_q1:
        return False

    if float(sig.get("best_pair_prob", 0.0)) >= pair_prob_thresh:
        return True

    part_txt = str(cmap.get(partner, {}).get("text", ""))
    bp_txt = str(cmap.get(bp, {}).get("text", ""))
    title_link = (len(t_bp) >= 3 and t_bp in part_txt) or (len(t_pt) >= 3 and t_pt in bp_txt)
    qdiff_in_partner = any(tok in part_txt for tok in q_diff_toks)
    return bool(
        sig.get("bp_is_p2_spec") and (sig.get("has_directed_rec") or title_link or qdiff_in_partner)
    )


def run_self_test() -> None:
    cmap = {
        1: {"chunk_id": 1, "title": "対象X", "text": "対象Xは2001年に設立された。"},
        2: {"chunk_id": 2, "title": "対象Y", "text": "対象Yは1999年に設立された。"},
        3: {"chunk_id": 3, "title": "作品A", "text": "作品Aの監督は人物Bである。"},
        4: {"chunk_id": 4, "title": "人物B", "text": "人物Bは1970年に生まれた。"},
    }
    # Comparison query where both titles already appear in Q1 -> must NOT fire Bridge H!
    sig_cmp = {"pass2_active": True, "best_prim": 1, "best_partner": 2, "best_pair_prob": 0.72, "bp_is_p2_spec": False, "has_directed_rec": False}
    assert decide_struct_bridge_gate(sig_cmp, "対象Xと対象Yで早いのは？", cmap, set()) is False

    # Bridge query with pair link -> must fire Bridge H!
    sig_br = {"pass2_active": True, "best_prim": 4, "best_partner": 3, "best_pair_prob": 0.55, "bp_is_p2_spec": True, "has_directed_rec": True}
    assert decide_struct_bridge_gate(sig_br, "作品Aの監督の生年は？", cmap, {"人物B"}) is True

    # 1-hop -> must NOT fire Bridge H!
    sig_1h = {"pass2_active": False, "best_prim": 1, "best_partner": 2, "best_pair_prob": 0.0, "bp_is_p2_spec": False, "has_directed_rec": False}
    assert decide_struct_bridge_gate(sig_1h, "対象Xはいつ？", cmap, set()) is False

    # Verify surgical_slot_select_k cleanly extends Pass-2 K=7 -> K=10 without mutating K=7 behavior
    cids_t = np.array([10, 11, 12, 13, 14, 15, 16, 17, 18, 19], dtype=np.int64)
    s_t = np.linspace(1.0, 0.1, 10)
    aux_t = {
        "pass2_active": True,
        "p1_rb": np.linspace(1.0, 0.1, 10),
        "p2_rb": np.array([0.5, 0.4, 0.3, 0.9, 0.8, 0.7, 0.2, 0.1, 0.05, 0.01]),
        "title_keys": [f"t{i}" for i in range(10)],
    }
    pr_t = [{"c1": 10, "c2": 17}, {"c1": 10, "c2": 18}, {"c1": 10, "c2": 19}]
    pp_t = np.array([0.90, 0.80, 0.70])
    k7 = surgical_slot_select_k(cids_t, s_t, aux_t, pr_t, pp_t, p2_k=7)
    k10 = surgical_slot_select_k(cids_t, s_t, aux_t, pr_t, pp_t, p2_k=10, pair_rescue_only_from_8_onward=False)
    k10p = surgical_slot_select_k(cids_t, s_t, aux_t, pr_t, pp_t, p2_k=10, pair_rescue_only_from_8_onward=True)
    assert len(k7) == 7 and 19 not in k7 and len(k10) == 10 and 19 in k10p and len(k10p) == 8
    print("PILOT_STEP14C_GATED_VARIANTS_SELF_TEST_PASSED", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 14C Gated Pilot: I / J / K / L Verbatim Pruning Comparison")
    parser.add_argument(
        "--model_dir",
        default="/content/drive/MyDrive/llm2026-final/Productions20261118/Phase7_Next_Steps/step14_full_footer_answerer_out/FooterFull_Seed42/merged",
    )
    parser.add_argument(
        "--c3_feat_pkl",
        default="/content/drive/MyDrive/llm2026-final/Productions20261118/Phase7_Next_Steps/step13_c3_features_out/c3_features_full_train.pkl",
    )
    parser.add_argument(
        "--ltr_v4_bundle",
        default="/content/drive/MyDrive/llm2026-final/Productions20261118/Phase7_Next_Steps/step13_ltr_v4_out/ltr_v4_bundle.pkl",
    )
    parser.add_argument("--p2_ruri_dir", default=DEFAULT_P2_RURI_RERANKER)
    parser.add_argument(
        "--out_dir",
        default="/content/drive/MyDrive/llm2026-final/Productions20261118/Phase7_Next_Steps/pilot_step14c_gated_out",
    )
    parser.add_argument("--local_data", default="/content/rag_data")
    parser.add_argument("--ce_drop_thresh", type=float, default=-2.5)
    parser.add_argument("--pair_prob_thresh", type=float, default=0.40)
    parser.add_argument("--only_l_plus", action="store_true", help="Fast ~3-min check: A_Full, L_Gate_Struct_Tight, L_plus_m30, L_plus_m25")
    parser.add_argument("--only_k_expand", action="store_true", help="Fast ~3-min check: L_plus_m25 (K=7) vs Pass-2 K=10 Cap6 / PairCap6")
    parser.add_argument("--only_body_ce", action="store_true", help="Fast ~3-min check: L_plus_K10_Cap6 + within-title 2nd+ body-only CE drop")
    parser.add_argument("--no_download", action="store_true")
    parser.add_argument("--self_test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        run_self_test()
        return

    from benchmark_rag_retrieval import ChunkStore, GENERIC_TITLES, RERANKER_CONFIGS, free_gpu, sudachi_tokenize
    from prepare_p1_answerer_data import score_reranker_pairs_gpu_fast

    t0 = time.time()
    os.makedirs(args.out_dir, exist_ok=True)
    ensure_local_bm25_and_chunks(args.local_data, download_if_missing=not args.no_download)
    generic_ban = set(GENERIC_TITLES) | DEFAULT_GENERIC_TITLES

    with open(args.c3_feat_pkl, "rb") as f:
        cc3 = pickle.load(f)
    with open(args.ltr_v4_bundle, "rb") as f:
        b4 = pickle.load(f)

    eb = [it for it in cc3["items"] if it.get("_split") == "eval_b"]
    ea = [it for it in cc3["items"] if it.get("_split") == "eval_a"]
    all_eval = eb + ea
    p2_qs_by_qid = cc3.get("p2_queries_by_qid", {})
    use_k10 = args.only_k_expand or args.only_body_ce
    sigs_by_qid = extract_ltr_v4_routing_signals(
        b4, cc3["rows_by_qid"], cc3["pair_candidates_by_qid"],
        [it["q_id"] for it in all_eval], doc_ruri_pool=cc3.get("doc_ruri_pool"),
        with_k10=use_k10,
    )

    all_cids = sorted({
        c
        for it in all_eval
        for c in (
            list(sigs_by_qid.get(it["q_id"], {}).get("base_cids", []))
            + (list(sigs_by_qid.get(it["q_id"], {}).get("k10", {}).get("base_cids", [])) if use_k10 else [])
            + (list(sigs_by_qid.get(it["q_id"], {}).get("k10_pair", {}).get("base_cids", [])) if args.only_k_expand else [])
        )
    })
    store = ChunkStore(os.path.join(args.local_data, "data", "chunks"), os.path.join(args.local_data, "index"))
    cmap = {int(c["chunk_id"]): c for c in store.get_chunks(all_cids)}
    store.close()

    # Build win2 once per unique chunk_id
    win_cache: Dict[int, Tuple[List[Tuple[int, int]], List[Tuple[int, ...]], List[str]]] = {}
    u_win_texts: List[str] = []
    win_t2i: Dict[str, int] = {}
    c2w_map: Dict[int, List[int]] = {}
    for cid, co in cmap.items():
        spans, w_idxs, w_texts = build_chunk_windows(co, win_size=2)
        win_cache[cid] = (spans, w_idxs, w_texts)
        mapped = []
        for wt in w_texts:
            if wt not in win_t2i:
                win_t2i[wt] = len(u_win_texts)
                u_win_texts.append(wt)
            mapped.append(win_t2i[wt])
        c2w_map[cid] = mapped

    unique_q_texts = list(dict.fromkeys(
        [it["question"] for it in all_eval]
        + [q for it in all_eval for q in p2_qs_by_qid.get(it["q_id"], []) if q and q != "NONE"]
    ))
    q_to_idx = {q: i for i, q in enumerate(unique_q_texts)}
    q_diff_toks_by_qid: Dict[str, Set[str]] = {}
    q1_tok_cache: Dict[str, Set[str]] = {}
    for it in all_eval:
        qid, q1 = it["q_id"], it["question"]
        if q1 not in q1_tok_cache:
            q1_tok_cache[q1] = {t for t in sudachi_tokenize(q1) if len(t) >= 2}
        qs2 = [q for q in p2_qs_by_qid.get(qid, []) if q and q != "NONE"]
        q2_toks = {t for q in qs2 for t in sudachi_tokenize(q) if len(t) >= 2}
        q_diff_toks_by_qid[qid] = {t for t in (q2_toks - q1_tok_cache[q1]) if t not in generic_ban and (len(t) >= 3 or not t.isdigit())}

    # Score unique (q, win2_text) pairs via FT-Ruri Cross-Encoder (max_length=512)
    ce_pairs_meta: List[Tuple[int, int]] = []
    seen_ce: Set[Tuple[int, int]] = set()
    for it in all_eval:
        qid, q1 = it["q_id"], it["question"]
        q_idxs = [q_to_idx[q1]] + [q_to_idx[q] for q in p2_qs_by_qid.get(qid, []) if q and q != "NONE" and q in q_to_idx]
        s_q = sigs_by_qid.get(qid, {})
        c_iter = (
            list(s_q.get("base_cids", []))
            + (list(s_q.get("k10", {}).get("base_cids", [])) if use_k10 else [])
            + (list(s_q.get("k10_pair", {}).get("base_cids", [])) if args.only_k_expand else [])
        )
        for cid in dict.fromkeys(c_iter):
            spans, _, _ = win_cache[cid]
            if len(spans) <= 2:
                continue
            for wi_g in c2w_map[cid]:
                for qi in q_idxs:
                    pair = (qi, wi_g)
                    if pair not in seen_ce:
                        seen_ce.add(pair)
                        ce_pairs_meta.append(pair)

    ruri_spec = {**_resolve_ruri_reranker_spec(RERANKER_CONFIGS["ruri"], args.p2_ruri_dir), "max_length": 512, "batch_size": 256}
    ce_qs = [unique_q_texts[qi] for qi, _ in ce_pairs_meta]
    ce_ps = [u_win_texts[wi_g] for _, wi_g in ce_pairs_meta]
    ce_scores_l = score_reranker_pairs_gpu_fast(ruri_spec, ce_qs, ce_ps, batch_size=1024, num_workers=4, label="Pilot14C-Gate:FTRuri-Win2-512")
    ce_lookup = {pair: float(sc) for pair, sc in zip(ce_pairs_meta, ce_scores_l)}
    del ce_qs, ce_ps, ce_pairs_meta, ce_scores_l
    free_gpu()

    body_ce_lookup: Dict[Tuple[int, int, int], float] = {}
    if args.only_body_ce:
        # Score body-only (without title prefix) ONLY for cids that share a clean_title in any query's K10 set
        b_pairs_meta: List[Tuple[int, int, int]] = []
        b_qs: List[str] = []
        b_ps: List[str] = []
        seen_bp: Set[Tuple[int, int, int]] = set()
        for it in all_eval:
            qid, q1 = it["q_id"], it["question"]
            cids_q = sigs_by_qid.get(qid, {}).get("k10", {}).get("base_cids") or sigs_by_qid.get(qid, {}).get("base_cids", [])
            t_cnt: Dict[str, int] = defaultdict(int)
            for c in cids_q:
                if c in cmap:
                    t_cnt[clean_title(cmap[c].get("title", ""))] += 1
            dup_cids = [c for c in cids_q if c in cmap and t_cnt.get(clean_title(cmap[c].get("title", "")), 0) >= 2]
            if not dup_cids:
                continue
            q_idxs = [q_to_idx[q1]] + [q_to_idx[q] for q in p2_qs_by_qid.get(qid, []) if q and q != "NONE" and q in q_to_idx]
            for c in dup_cids:
                spans_c, win_idxs_c, _ = win_cache[c]
                txt_c = str(cmap[c].get("text", ""))
                for wi_local, tup in enumerate(win_idxs_c):
                    key_b = (q_idxs[0], c, wi_local)
                    b_body = txt_c[spans_c[tup[0]][0]:spans_c[tup[-1]][1]].strip() if spans_c else txt_c
                    for qi in q_idxs:
                        kb = (qi, c, wi_local)
                        if kb not in seen_bp:
                            seen_bp.add(kb)
                            b_pairs_meta.append(kb)
                            b_qs.append(unique_q_texts[qi])
                            b_ps.append(b_body)
        if b_pairs_meta:
            b_scores = score_reranker_pairs_gpu_fast(ruri_spec, b_qs, b_ps, batch_size=1024, num_workers=4, label="Pilot14C-Gate:BodyCE-Only")
            body_ce_lookup = {kb: float(sc) for kb, sc in zip(b_pairs_meta, b_scores)}
            free_gpu()

    # Pre-log pass2_active & struct_bridge rate by q_type (answers firing rate cleanly!)
    gate_stats: Dict[str, Dict[str, int]] = defaultdict(lambda: {"n": 0, "p2": 0, "struct_h": 0})
    struct_h_by_qid: Dict[str, bool] = {}
    for it in all_eval:
        qid = it["q_id"]
        grp = "axis_a" if it.get("_split") == "eval_a" else str(it.get("q_type", "unknown"))
        sig = sigs_by_qid.get(qid, {})
        p2_on = bool(sig.get("pass2_active"))
        sh_on = decide_struct_bridge_gate(sig, it["question"], cmap, q_diff_toks_by_qid.get(qid, set()), args.pair_prob_thresh)
        struct_h_by_qid[qid] = sh_on
        for gk in ("overall", grp):
            gate_stats[gk]["n"] += 1
            gate_stats[gk]["p2"] += int(p2_on)
            gate_stats[gk]["struct_h"] += int(sh_on)

    print("[Pilot14C-Gate] Pass2 & Struct-Bridge Gate Rates by q_type:", flush=True)
    gate_rates = {}
    for gk, st_d in sorted(gate_stats.items()):
        n_g = max(1, st_d["n"])
        r_p2 = round(st_d["p2"] / n_g, 4)
        r_sh = round(st_d["struct_h"] / n_g, 4)
        gate_rates[gk] = {"n": st_d["n"], "pass2_rate": r_p2, "struct_h_rate": r_sh}
        print(f"  {gk:22s}: n={st_d['n']:4d} | pass2_rate={r_p2:.4f} | struct_h_rate={r_sh:.4f}", flush=True)

    # Modes: A_full, F (order-kept Win2+Lead+M0.6), I (F + drop<th on tail), H_lm (PairTail + drop<th), H_tight (PairTail + E-tight + drop<th)
    if args.only_body_ce:
        variants = ["A_Full_Baseline", "L_plus_K10_Cap6", "L_plus_K10_Cap6_BodyCE_m25", "L_plus_K10_Cap6_BodyCE_m15"]
    elif args.only_k_expand:
        variants = ["A_Full_Baseline", "L_plus_m25", "L_plus_K10_Cap6", "L_plus_K10_PairCap6"]
    elif args.only_l_plus:
        variants = ["A_Full_Baseline", "L_Gate_Struct_Tight", "L_plus_m30", "L_plus_m25"]
    else:
        variants = ["A_Full_Baseline", "I_F_DropLowCE", "J_Gate_Pass2", "K_Gate_Struct", "L_Gate_Struct_Tight"]
    mega_prompts: List[str] = []
    mega_ctxs: List[List[Dict[str, Any]]] = []
    slices: Dict[str, Tuple[int, int, Dict[str, Any]]] = {}

    for vname in variants:
        st = len(mega_prompts)
        orig_chars = pruned_chars = prim_orig = prim_kept = br_orig = br_kept = kept_chunks_tot = orig_chunks_tot = 0
        h_fired_by_type: Dict[str, int] = defaultdict(int)
        n_by_type: Dict[str, int] = defaultdict(int)

        for it in all_eval:
            qid, q1 = it["q_id"], it["question"]
            grp = "axis_a" if it.get("_split") == "eval_a" else str(it.get("q_type", "unknown"))
            n_by_type[grp] += 1
            sig = sigs_by_qid.get(qid, {})
            if vname in ("L_plus_K10_Cap6", "L_plus_K10_Cap6_BodyCE_m25", "L_plus_K10_Cap6_BodyCE_m15") and "k10" in sig:
                sub = sig["k10"]
                base_cids = list(sub["base_cids"])
                bp, b_part = sub["best_prim"], sub["best_partner"]
                sh_on = decide_struct_bridge_gate({**sig, **sub}, q1, cmap, q_diff_toks_by_qid.get(qid, set()), args.pair_prob_thresh)
                cap_max_k = 6 if sig.get("pass2_active") else 99
            elif vname == "L_plus_K10_PairCap6" and "k10_pair" in sig:
                sub = sig["k10_pair"]
                base_cids = list(sub["base_cids"])
                bp, b_part = sub["best_prim"], sub["best_partner"]
                sh_on = decide_struct_bridge_gate({**sig, **sub}, q1, cmap, q_diff_toks_by_qid.get(qid, set()), args.pair_prob_thresh)
                cap_max_k = 6 if sig.get("pass2_active") else 99
            else:
                base_cids = list(sig.get("base_cids", []))
                bp = sig.get("best_prim")
                b_part = sig.get("best_partner")
                sh_on = struct_h_by_qid.get(qid, False)
                cap_max_k = 99
            p2_on = bool(sig.get("pass2_active"))

            # Determine per-query sub-policy cleanly
            if vname == "A_Full_Baseline":
                policy = "full"
            elif vname == "I_F_DropLowCE":
                policy = "I"
            elif vname == "J_Gate_Pass2":
                policy = "H_lm" if p2_on else "F"
            elif vname == "K_Gate_Struct":
                policy = "H_lm" if sh_on else ("I" if p2_on else "F")
            elif vname == "L_Gate_Struct_Tight":
                policy = "H_tight" if sh_on else ("I" if p2_on else "F")
            elif vname == "L_plus_m30":
                policy = "H_tight" if sh_on else ("I" if p2_on else "I_top3_m30")
            else:  # L_plus_m25 / L_plus_K10_*
                policy = "H_tight" if sh_on else ("I" if p2_on else "I_top3_m25")

            if policy.startswith("H_"):
                h_fired_by_type[grp] += 1
                pair_set = {c for c in (bp, b_part) if c is not None}
                full_protect = pair_set if len(pair_set) >= 2 else set(base_cids[:2])
                ordered_cids = order_with_tail_chunks(base_cids, [b_part, bp] if b_part is not None else [bp])
                drop_th: Optional[float] = args.ce_drop_thresh
                keep_lead = (policy == "H_lm")
                margin_d = 0.6 if policy == "H_lm" else 0.0
                min_chunks = 3
                protect_for_drop = full_protect
            elif policy in ("I_top3_m30", "I_top3_m25"):
                full_protect = set()
                ordered_cids = base_cids
                drop_th = -3.0 if policy == "I_top3_m30" else -2.5
                keep_lead = True
                margin_d = 0.6
                min_chunks = 3
                protect_for_drop = set(base_cids[:3])
            elif policy == "I":
                full_protect = set()
                ordered_cids = base_cids
                drop_th = args.ce_drop_thresh
                keep_lead = True
                margin_d = 0.6
                min_chunks = 2
                protect_for_drop = set(base_cids[:2])
            elif policy == "F":
                full_protect = set()
                ordered_cids = base_cids
                drop_th = None
                keep_lead = True
                margin_d = 0.6
                min_chunks = len(base_cids)
                protect_for_drop = set(base_cids)
            else:  # full
                full_protect = set(base_cids)
                ordered_cids = base_cids
                drop_th = None
                keep_lead = True
                margin_d = 0.0
                min_chunks = len(base_cids)
                protect_for_drop = set(base_cids)

            qs2 = [q for q in p2_qs_by_qid.get(qid, []) if q and q != "NONE"]
            qi1 = q_to_idx[q1]
            qi2s = [q_to_idx[q] for q in qs2 if q in q_to_idx]
            titles_by_cid = {c: clean_title(cmap[c].get("title", "")) for c in ordered_cids if c in cmap}
            q_diff_t = q_diff_toks_by_qid.get(qid, set())

            ctxs_v: List[Dict[str, Any]] = []
            max_ce_by_cid: Dict[int, float] = {}
            pruned_by_cid: Dict[int, str] = {}

            # Within-title 2nd+ identification when Body-only CE re-scoring is enabled
            body_ce_thresh = -2.5 if vname == "L_plus_K10_Cap6_BodyCE_m25" else (-1.5 if vname == "L_plus_K10_Cap6_BodyCE_m15" else None)
            dup_secondary_cids: Set[int] = set()
            if body_ce_thresh is not None and not policy.startswith("H_"):
                by_title_cids: Dict[str, List[Tuple[float, int, int]]] = defaultdict(list)
                for pos_j, cid_j in enumerate(ordered_cids):
                    if cid_j not in cmap:
                        continue
                    t_j = titles_by_cid.get(cid_j, "")
                    if not t_j:
                        continue
                    w_rids = c2w_map.get(cid_j, [])
                    best_title_ce = 0.0
                    if w_rids:
                        best_title_ce = max(
                            [ce_lookup.get((qi1, wi_g), -8.0) for wi_g in w_rids]
                            + [ce_lookup.get((qi, wi_g), -8.0) for qi in qi2s for wi_g in w_rids]
                        )
                    by_title_cids[t_j].append((best_title_ce, -pos_j, int(cid_j)))
                for t_j, c_list in by_title_cids.items():
                    if len(c_list) >= 2:
                        c_list.sort(reverse=True)
                        for _, _, sec_cid in c_list[1:]:
                            dup_secondary_cids.add(sec_cid)

            for pos_i, cid in enumerate(ordered_cids):
                co = cmap.get(cid)
                if not co:
                    continue
                orig_txt = str(co["text"])
                if cid in full_protect:
                    new_txt: Optional[str] = orig_txt
                    max_ce_by_cid[int(cid)] = 99.0
                elif cid in dup_secondary_cids:
                    spans, w_idxs, _ = win_cache[cid]
                    if not w_idxs:
                        new_txt = orig_txt
                        max_ce_by_cid[int(cid)] = 0.0
                    else:
                        q1_sc = np.array([body_ce_lookup.get((qi1, int(cid), wi_l), -8.0) for wi_l in range(len(w_idxs))], dtype=np.float32)
                        q2_sc_l = [np.array([body_ce_lookup.get((qi, int(cid), wi_l), -8.0) for wi_l in range(len(w_idxs))], dtype=np.float32) for qi in qi2s]
                        c_best_ce = float(q1_sc.max()) if len(q1_sc) else 0.0
                        for qs_arr in q2_sc_l:
                            if len(qs_arr):
                                c_best_ce = max(c_best_ce, float(qs_arr.max()))
                        max_ce_by_cid[int(cid)] = c_best_ce
                        other_t = {t for oc, t in titles_by_cid.items() if oc != cid and len(t) >= 3 and t not in generic_ban}
                        br_terms = other_t | q_diff_t
                        rem = len(ordered_cids) - pos_i - 1
                        allow_drop = (len(ctxs_v) + rem >= 2)
                        new_txt = select_pruned_chunk_text_v2(
                            co, spans, w_idxs, q1_sc, q2_sc_l, win_size=2,
                            bridge_terms=br_terms, keep_lead=keep_lead,
                            score_threshold=body_ce_thresh, margin_delta=margin_d,
                            allow_drop_chunk=allow_drop,
                        )
                else:
                    spans, w_idxs, _ = win_cache[cid]
                    w_row_ids = c2w_map[cid]
                    if not w_row_ids or len(spans) <= 2:
                        new_txt = orig_txt
                        max_ce_by_cid[int(cid)] = 0.0
                    else:
                        q1_sc = np.array([ce_lookup.get((qi1, wi_g), -8.0) for wi_g in w_row_ids], dtype=np.float32)
                        q2_sc_l = [np.array([ce_lookup.get((qi, wi_g), -8.0) for wi_g in w_row_ids], dtype=np.float32) for qi in qi2s]
                        c_best_ce = float(q1_sc.max()) if len(q1_sc) else 0.0
                        for qs_arr in q2_sc_l:
                            if len(qs_arr):
                                c_best_ce = max(c_best_ce, float(qs_arr.max()))
                        max_ce_by_cid[int(cid)] = c_best_ce
                        other_t = {t for oc, t in titles_by_cid.items() if oc != cid and len(t) >= 3 and t not in generic_ban}
                        br_terms = other_t | q_diff_t
                        rem = len(ordered_cids) - pos_i - 1
                        allow_drop = (drop_th is not None) and (cid not in protect_for_drop) and (len(ctxs_v) + rem >= min_chunks)
                        new_txt = select_pruned_chunk_text_v2(
                            co, spans, w_idxs, q1_sc, q2_sc_l, win_size=2,
                            bridge_terms=br_terms, keep_lead=keep_lead,
                            score_threshold=drop_th, margin_delta=margin_d,
                            allow_drop_chunk=allow_drop,
                        )
                if new_txt is not None:
                    pruned_by_cid[int(cid)] = new_txt
                    ctxs_v.append({"chunk_id": int(cid), "title": co["title"], "text": new_txt})

            if len(ctxs_v) > cap_max_k:
                # Cap Pass-2 kept chunks by keeping protected chunks + highest-CE remaining chunks
                unprot = [i for i, cc in enumerate(ctxs_v) if cc["chunk_id"] not in protect_for_drop]
                unprot_sorted = sorted(unprot, key=lambda i: max_ce_by_cid.get(ctxs_v[i]["chunk_id"], 0.0))
                drop_n = len(ctxs_v) - cap_max_k
                drop_idxs = set(unprot_sorted[:drop_n])
                ctxs_v = [cc for i, cc in enumerate(ctxs_v) if i not in drop_idxs]
                kept_set = {cc["chunk_id"] for cc in ctxs_v}
                pruned_by_cid = {k: v for k, v in pruned_by_cid.items() if k in kept_set}

            for cid in sig.get("base_cids", []):
                co = cmap.get(cid)
                if co:
                    orig_chars += len(str(co["text"]))
            pruned_chars += sum(len(str(cc["text"])) for cc in ctxs_v)

            orig_chunks_tot += len(ordered_cids)
            kept_chunks_tot += len(ctxs_v)

            ans = str(it.get("answer") or "")
            prim_cid = it.get("primary_chunk_id")
            if ans and ans not in ("はい", "いいえ") and prim_cid is not None and int(prim_cid) in cmap:
                if ans in str(cmap[int(prim_cid)]["text"]):
                    prim_orig += 1
                    if int(prim_cid) in pruned_by_cid and ans in pruned_by_cid[int(prim_cid)]:
                        prim_kept += 1

            be = str(it.get("bridge_entity") or "")
            supp_cids = [int(c) for c in it.get("supporting_chunk_ids", []) if int(c) in cmap]
            if be and len(supp_cids) >= 2:
                if any(be in str(cmap[sc]["text"]) for sc in supp_cids):
                    br_orig += 1
                    if any(sc in pruned_by_cid and be in pruned_by_cid[sc] for sc in supp_cids):
                        br_kept += 1

            mega_prompts.append(format_prompt_variant(q1, ctxs_v, "p3_footer_sandwich"))
            mega_ctxs.append(ctxs_v)

        h_rate_by_type = {g: round(h_fired_by_type[g] / max(1, n_by_type[g]), 4) for g in sorted(n_by_type)}
        h_rate_by_type["overall"] = round(sum(h_fired_by_type.values()) / max(1, sum(n_by_type.values())), 4)
        slices[vname] = (
            st, len(mega_prompts),
            {
                "char_ratio": round(pruned_chars / max(1, orig_chars), 4),
                "avg_k": round(kept_chunks_tot / max(1, len(all_eval)), 2),
                "prim_ans_kept": prim_kept,
                "prim_ans_orig": prim_orig,
                "bridge_ent_kept": br_kept,
                "bridge_ent_orig": br_orig,
                "h_rate_by_type": h_rate_by_type,
            },
        )

    outs = generate_answerer_outputs_v2(
        args.model_dir, None, mega_prompts, mega_ctxs, dtype_str="bfloat16", max_new_tokens=128, gpu_memory_utilization=0.55,
    )

    n_b = len(eb)
    base_st, base_ed, _ = slices["A_Full_Baseline"]
    base_b_outs = outs[base_st:base_st + n_b]
    base_a_outs = outs[base_st + n_b:base_ed]

    results: Dict[str, Any] = {}
    for vname, (st, ed, cstats) in slices.items():
        sub_o = outs[st:ed]
        b_outs, a_outs = sub_o[:n_b], sub_o[n_b:]
        ax_b = score_axis_predictions(eb, b_outs, group_key="q_type")
        ax_a = score_axis_predictions(ea, a_outs, group_key="synthesis_source")
        sm = summarize_dual_metrics(ax_a, ax_b)
        flips_b = compute_flip_counts(eb, base_b_outs, b_outs, group_key="q_type")
        flips_a = compute_flip_counts(ea, base_a_outs, a_outs, group_key="synthesis_source")
        results[vname] = {"prune_stats": cstats, "summary": sm, "axis_a": ax_a, "axis_b": ax_b, "flips_b": flips_b, "flips_a": flips_a}
        fb_bs = flips_b.get("bridge_strict", {})
        print(
            f"  [{vname:20s}] chars={cstats['char_ratio']:.3f} k={cstats['avg_k']:.2f} "
            f"prim={cstats['prim_ans_kept']}/{cstats['prim_ans_orig']} br={cstats['bridge_ent_kept']}/{cstats['bridge_ent_orig']} | "
            f"joint={sm['dual_joint']:.4f} EM={sm['dual_em']:.4f} CID={sm['dual_prim_cid']:.4f} | "
            f"AxA=({sm['ax_a_em']:.4f}/{sm['ax_a_cid']:.4f}) | AxB=({sm['ax_b_em']:.4f}/{sm['ax_b_cid']:.4f}, "
            f"bs={sm['ax_b_bs_em']:.4f}/{sm['ax_b_bs_cid']:.4f}, cd={sm['ax_b_cmp_cd_em']:.4f}/{sm['ax_b_cmp_cd_cid']:.4f}, "
            f"1h={sm['ax_b_1h_em']:.4f}, 2h={sm['ax_b_2h_em']:.4f}) | bs_EM(+{fb_bs.get('em_gain', 0)}/-{fb_bs.get('em_loss', 0)})",
            flush=True,
        )

    out_name = (
        "pilot_step14c_bodyce_summary.json"
        if args.only_body_ce
        else (
            "pilot_step14c_kexpand_summary.json"
            if args.only_k_expand
            else ("pilot_step14c_lplus_summary.json" if args.only_l_plus else "pilot_step14c_gated_summary.json")
        )
    )
    out_json = os.path.join(args.out_dir, out_name)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(
            {"model_dir": args.model_dir, "gate_rates": gate_rates, "results": results, "elapsed_sec": round(time.time() - t0, 2)},
            f, ensure_ascii=False, indent=2,
        )
    print(f"\n[Done] Pilot 14C Gated complete ({time.time() - t0:.1f}s) -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
