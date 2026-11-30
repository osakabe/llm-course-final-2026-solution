#!/usr/bin/env python3
"""
Phase 13 Production Step 13.4: Train & Evaluate `LTR v4` on C3 + FT-BGE + Pair-Primary-CE Cache.

Upgrades Step 9B (`LTR v3`) with:
  1. C3 candidate pool (`P1=100`, Disjoint `Branch-B`, Cond `Hop-3`, `P2=80`) + Full `FT-BGE`.
  2. Asymmetric `Pair-Primary-CE` pair features (`pair_ce_rev`, `pair_ce_max`, `pair_ce_asym`).
  3. Directed Pair-to-Node aggregates (`node_max_pair_ce_as_prim`, `node_max_pair_ce_as_bridge`,
     `node_prim_minus_bridge_ce`) so `node_prim` directly distinguishes Primary vs Bridge!
  4. Exports `score_and_select_ltr_v4_bundle` for clean drop-in inference & Clean Answerer data prep,
     plus optional 1,650-item Dual-Axis E2E evaluation with Champion Answerer (`--eval_e2e`).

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
from typing import Any, Dict, List, Optional, Sequence, Tuple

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
from prepare_answerer_v2_step6 import format_answer_prompt  # noqa: E402
from train_lean_ltr_v2 import PHASE5_30_FEATURE_NAMES, build_phase5_30_features, slot_rank, z_norm_arr  # noqa: E402
from train_ltr_v3_step9 import (  # noqa: E402
    BASE_DROP_FEATURES,
    EXTRA_NODE_FEATURE_NAMES,
    PAIR_FEATURE_NAMES,
    adaptive_knit_ses_select,
    aggregate_pair_to_node_features,
    eval_ranked_dict,
    fit_binary_lr_lgb,
    make_connected_component_folds,
    order_selected_as_slot33,
    predict_lr_lgb,
    surgical_slot_select,
)

V4_EXTRA_PAIR_NAMES: List[str] = PAIR_FEATURE_NAMES + [
    "pair_ce_rev",
    "pair_ce_max",
    "pair_ce_asym",
]

V4_DIRECTED_NODE_NAMES: List[str] = [
    "node_max_pair_ce_as_prim",
    "node_max_pair_ce_as_bridge",
    "node_prim_minus_bridge_ce",
]


def build_v4_pair_matrix(pair_recs: Sequence[Dict[str, Any]]) -> Tuple[np.ndarray, np.ndarray]:
    if not pair_recs:
        return np.zeros((0, len(V4_EXTRA_PAIR_NAMES)), dtype=np.float64), np.zeros(0, dtype=np.int32)
    X = np.array([[float(r.get(fn, 0.0)) for fn in V4_EXTRA_PAIR_NAMES] for r in pair_recs], dtype=np.float64)
    y = np.array([int(r.get("y_pair", 0)) for r in pair_recs], dtype=np.int32)
    return X, y


def aggregate_v4_pair_to_node_features(
    cids: np.ndarray,
    pair_recs: Sequence[Dict[str, Any]],
    pair_probs: np.ndarray,
) -> np.ndarray:
    """Extend LTR v3 7-dim Pair-to-Node features with 3 directed Primary-vs-Bridge CE signals (10 dims total)."""
    base7 = aggregate_pair_to_node_features(cids, pair_recs, pair_probs)
    n = len(cids)
    dir3 = np.full((n, 3), -8.0, dtype=np.float64)
    dir3[:, 2] = 0.0
    if not pair_recs or len(pair_probs) == 0:
        return np.hstack([base7, dir3])

    cid_to_idx = {int(c): i for i, c in enumerate(cids)}
    for pr in pair_recs:
        c1, c2 = int(pr["c1"]), int(pr["c2"])
        fwd = float(pr.get("pair_ce_score", -8.0))
        rev = float(pr.get("pair_ce_rev", fwd))
        # Role swap: (c1 -> c2) tests c2 as Primary & c1 as Bridge; (c2 -> c1) tests c1 as Primary & c2 as Bridge
        for prim_cid, bridge_cid, sc in ((c2, c1, fwd), (c1, c2, rev)):
            ip = cid_to_idx.get(prim_cid)
            ib = cid_to_idx.get(bridge_cid)
            if ip is not None and sc > dir3[ip, 0]:
                dir3[ip, 0] = sc
            if ib is not None and sc > dir3[ib, 1]:
                dir3[ib, 1] = sc

    for i in range(n):
        if dir3[i, 0] > -7.9 or dir3[i, 1] > -7.9:
            dir3[i, 2] = dir3[i, 0] - dir3[i, 1]
    return np.hstack([base7, dir3])


def build_v4_extended_node_matrix(
    X30: np.ndarray,
    rows: Sequence[Dict[str, Any]],
    pair_agg10: np.ndarray,
    drop_base_names: Sequence[str] = BASE_DROP_FEATURES,
) -> np.ndarray:
    drop_set = set(drop_base_names)
    keep_idx = [i for i, fn in enumerate(PHASE5_30_FEATURE_NAMES) if fn not in drop_set]
    X_base = X30[:, keep_idx]
    n = len(rows)
    base_18 = np.zeros((n, 18), dtype=np.float64)
    col_names_18 = EXTRA_NODE_FEATURE_NAMES[:18]
    for ri, row in enumerate(rows):
        for ci, fn in enumerate(col_names_18):
            base_18[ri, ci] = float(row.get(fn, 0.0))
    return np.hstack([X_base, base_18, pair_agg10])


def score_and_select_ltr_v4_bundle(
    ltr_v4_bundle: Dict[str, Any],
    rows_by_qid: Dict[str, List[Dict[str, Any]]],
    pair_candidates_by_qid: Dict[str, List[Dict[str, Any]]],
    qids_subset: Optional[Sequence[str]] = None,
    selector: Optional[str] = None,
    doc_ruri_pool: Optional[Dict[str, Dict[int, Any]]] = None,
) -> Dict[str, List[int]]:
    """Run LTR v4 inference (Pair + Node Supp/Prim + Slot selection) cleanly on feature dicts."""
    sub_rows = rows_by_qid if qids_subset is None else {q: rows_by_qid[q] for q in qids_subset if q in rows_by_qid}
    ruri_w = float(ltr_v4_bundle.get("ruri_weight", 0.55))
    drop_cols = ltr_v4_bundle.get("drop_base_names", BASE_DROP_FEATURES)
    w_lr_p = float(ltr_v4_bundle.get("w_lr_pair", 0.50))
    w_lr_n = float(ltr_v4_bundle.get("w_lr_node", 0.55))
    w_supp = float(ltr_v4_bundle.get("w_supp", 0.55))
    tau_b = float(ltr_v4_bundle.get("tau_bridge", 0.45))
    sel_name = selector or str(ltr_v4_bundle.get("best_selector", "LTR_v4_SurgicalSlot33"))

    qids, _, cids_per_q, X30_per_q, _, _, aux_per_q = build_phase5_30_features(sub_rows, ruri_weight=ruri_w)
    out: Dict[str, List[int]] = {}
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
            if pr
            else np.zeros(0)
        )
        p_agg10 = aggregate_v4_pair_to_node_features(cids_per_q[i], pr, p_probs)
        X_nd = build_v4_extended_node_matrix(X30_per_q[i], rs, p_agg10, drop_base_names=drop_cols)
        s_supp = predict_lr_lgb(ltr_v4_bundle["node_supp_scaler"], ltr_v4_bundle["node_supp_lr"], ltr_v4_bundle["node_supp_gb"], X_nd, w_lr=w_lr_n)
        s_prim = predict_lr_lgb(ltr_v4_bundle["node_prim_scaler"], ltr_v4_bundle["node_prim_lr"], ltr_v4_bundle["node_prim_gb"], X_nd, w_lr=w_lr_n)
        s_node = w_supp * z_norm_arr(s_supp) + (1.0 - w_supp) * z_norm_arr(s_prim)

        if sel_name == "LTR_v4_Slot33":
            k_lim = 7 if aux["pass2_active"] else 5
            out[qid] = slot_rank(cids_per_q[i], s_node, aux, h1_slots=3, h2_slots=3, max_per_title=0)[:k_lim]
        elif sel_name == "LTR_v4_KNIT_Slot33":
            dv = doc_ruri_pool.get(qid) if doc_ruri_pool else None
            knit_sel = adaptive_knit_ses_select(cids_per_q[i], s_node, aux, rs, pr, p_probs, doc_vecs=dv, tau_bridge=tau_b)
            out[qid] = order_selected_as_slot33(knit_sel, cids_per_q[i], s_node, aux)
        else:
            out[qid] = surgical_slot_select(cids_per_q[i], s_node, aux, pr, p_probs, tau_bridge=tau_b)
    return out


def run_self_test() -> None:
    cids = np.array([10, 20, 30], dtype=np.int64)
    prs = [{"c1": 10, "c2": 20, "pair_ce_score": 4.0, "pair_ce_rev": -1.5, "pair_ce_max": 4.0, "pair_ce_asym": 5.5}]
    X_p, _ = build_v4_pair_matrix(prs)
    assert X_p.shape == (1, len(V4_EXTRA_PAIR_NAMES))
    agg10 = aggregate_v4_pair_to_node_features(cids, prs, np.array([0.9]))
    assert agg10.shape == (3, 10)
    # Chunk 20 (Primary) has +4.0 as_prim and -1.5 as_bridge -> delta +5.5; Chunk 10 (Bridge) has delta -5.5
    assert agg10[1, 7] == 4.0 and agg10[1, 9] > 5.0 and agg10[0, 9] < -5.0
    print("STEP13_4_TRAIN_LTR_V4_SELF_TEST_PASSED", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 13.4: Train & Eval LTR v4 on C3 Cache")
    parser.add_argument(
        "--feat_pkl",
        default="/content/drive/MyDrive/llm2026-final/Productions20261118/Phase7_Next_Steps/step13_c3_features_out/c3_features_full_train.pkl",
    )
    parser.add_argument(
        "--out_dir",
        default="/content/drive/MyDrive/llm2026-final/Productions20261118/Phase7_Next_Steps/step13_ltr_v4_out",
    )
    parser.add_argument("--local_data", default="/content/rag_data")
    parser.add_argument("--w_lr_pair", type=float, default=0.50)
    parser.add_argument("--w_lr_node", type=float, default=0.55)
    parser.add_argument("--w_supp", type=float, default=0.55)
    parser.add_argument("--tau_bridge", type=float, default=0.45)
    parser.add_argument("--skip_e2e", action="store_true")
    parser.add_argument("--download_if_missing", action="store_true")
    parser.add_argument("--no_download", action="store_true")
    parser.add_argument(
        "--answerer_dir",
        default="/content/drive/MyDrive/llm2026-final/Productions20261118/Phase7_Next_Steps/answerer_v4_sft_soup_out/soup_v4sft_50_v3_50",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--self_test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        run_self_test()
        return

    import lightgbm  # noqa: F401

    t0 = time.time()
    os.makedirs(args.out_dir, exist_ok=True)
    with open(args.feat_pkl, "rb") as f:
        cache = pickle.load(f)

    items = cache["items"]
    rows_by_qid = cache["rows_by_qid"]
    pair_cands_by_qid = cache["pair_candidates_by_qid"]
    doc_ruri_pool = cache.get("doc_ruri_pool", {})
    ruri_w = float(cache.get("ruri_weight", 0.55))

    eval_b_items = [it for it in items if it.get("_split") == "eval_b"]
    eval_a_items = [it for it in items if it.get("_split") == "eval_a"]
    train_hold_items = [it for it in items if it.get("_split") == "train_holdout"]
    eval_all_items = eval_b_items + eval_a_items
    print(f"[LTRv4] Loaded {args.feat_pkl} | eval_b={len(eval_b_items)}, eval_a={len(eval_a_items)}, train_holdout={len(train_hold_items)}", flush=True)

    qids, _, cids_per_q, X30_per_q, ys_per_q, yp_per_q, aux_per_q = build_phase5_30_features(rows_by_qid, ruri_weight=ruri_w)
    idx_by_qid = {qid: i for i, qid in enumerate(qids)}
    for qid, i in idx_by_qid.items():
        rs = rows_by_qid.get(qid, [])
        aux_per_q[i]["p1_rrf_map"] = {int(r["chunk_id"]): float(r.get("p1_rrf", 0.0)) for r in rs}
        aux_per_q[i]["p2_rrf_map"] = {int(r["chunk_id"]): float(r.get("p2_rrf", 0.0)) for r in rs}

    pair_kw = dict(lr_c=0.10, max_depth=3, lgb_leaves=7, min_child=80, reg_lambda=10.0, n_estimators=160, learning_rate=0.03)
    node_kw = dict(lr_c=0.05, max_depth=3, lgb_leaves=7, min_child=100, reg_lambda=10.0, n_estimators=160, learning_rate=0.03)

    oof_pair_probs: Dict[str, np.ndarray] = {}
    oof_node_scores: Dict[str, np.ndarray] = {}

    if train_hold_items:
        print(f"[LTRv4] Training on {len(train_hold_items)} holdout items -> zero-leakage eval on {len(eval_all_items)} items", flush=True)
        Xp_tr_l, yp_tr_l = [], []
        for it in train_hold_items:
            pr = pair_cands_by_qid.get(it["q_id"], [])
            if pr:
                X0, y0 = build_v4_pair_matrix(pr)
                Xp_tr_l.append(X0)
                yp_tr_l.append(y0)
        p_sc, p_lr, p_gb = fit_binary_lr_lgb(np.vstack(Xp_tr_l), np.concatenate(yp_tr_l), seed=args.seed, **pair_kw)

        th_folds = make_connected_component_folds(train_hold_items, n_splits=5, seed=args.seed + 1)
        th_pair_probs: Dict[str, np.ndarray] = {}
        for f_id in range(5):
            f_tr_X, f_tr_y = [], []
            for it in train_hold_items:
                if th_folds[it["q_id"]] != f_id:
                    pr = pair_cands_by_qid.get(it["q_id"], [])
                    if pr:
                        X0, y0 = build_v4_pair_matrix(pr)
                        f_tr_X.append(X0)
                        f_tr_y.append(y0)
            sc_f, lr_f, gb_f = fit_binary_lr_lgb(np.vstack(f_tr_X), np.concatenate(f_tr_y), seed=args.seed + f_id, **pair_kw)
            for it in train_hold_items:
                if th_folds[it["q_id"]] == f_id:
                    pr = pair_cands_by_qid.get(it["q_id"], [])
                    th_pair_probs[it["q_id"]] = predict_lr_lgb(sc_f, lr_f, gb_f, build_v4_pair_matrix(pr)[0], w_lr=args.w_lr_pair)

        Xn_tr_l, yns_tr_l, ynp_tr_l = [], [], []
        for it in train_hold_items:
            qid = it["q_id"]
            if qid not in idx_by_qid:
                continue
            i = idx_by_qid[qid]
            pr = pair_cands_by_qid.get(qid, [])
            p_agg10 = aggregate_v4_pair_to_node_features(cids_per_q[i], pr, th_pair_probs.get(qid, np.zeros(0)))
            Xn_tr_l.append(build_v4_extended_node_matrix(X30_per_q[i], rows_by_qid[qid], p_agg10))
            yns_tr_l.append(ys_per_q[i])
            ynp_tr_l.append(yp_per_q[i])

        Xn_tr = np.vstack(Xn_tr_l)
        ns_sc, ns_lr, ns_gb = fit_binary_lr_lgb(Xn_tr, np.concatenate(yns_tr_l), seed=args.seed, **node_kw)
        np_sc, np_lr, np_gb = fit_binary_lr_lgb(Xn_tr, np.concatenate(ynp_tr_l), seed=args.seed + 100, **node_kw)

        for it in eval_all_items:
            qid = it["q_id"]
            i = idx_by_qid[qid]
            pr = pair_cands_by_qid.get(qid, [])
            p_probs = predict_lr_lgb(p_sc, p_lr, p_gb, build_v4_pair_matrix(pr)[0], w_lr=args.w_lr_pair)
            oof_pair_probs[qid] = p_probs
            p_agg10 = aggregate_v4_pair_to_node_features(cids_per_q[i], pr, p_probs)
            X_ev = build_v4_extended_node_matrix(X30_per_q[i], rows_by_qid[qid], p_agg10)
            s_supp = predict_lr_lgb(ns_sc, ns_lr, ns_gb, X_ev, w_lr=args.w_lr_node)
            s_prim = predict_lr_lgb(np_sc, np_lr, np_gb, X_ev, w_lr=args.w_lr_node)
            oof_node_scores[qid] = args.w_supp * z_norm_arr(s_supp) + (1.0 - args.w_supp) * z_norm_arr(s_prim)
    else:
        raise ValueError("train_holdout split is required for LTR v4 production training")

    v4_slot33, v4_surgical, v4_knit = {}, {}, {}
    for it in eval_all_items:
        qid = it["q_id"]
        i = idx_by_qid[qid]
        sc = oof_node_scores[qid]
        p2_act = bool(aux_per_q[i]["pass2_active"])
        k_lim = 7 if p2_act else 5
        v4_slot33[qid] = slot_rank(cids_per_q[i], sc, aux_per_q[i], h1_slots=3, h2_slots=3, max_per_title=0)[:k_lim]
        v4_surgical[qid] = surgical_slot_select(
            cids_per_q[i], sc, aux_per_q[i], pair_cands_by_qid.get(qid, []),
            oof_pair_probs.get(qid, np.zeros(0)), tau_bridge=args.tau_bridge,
        )
        knit_sel = adaptive_knit_ses_select(
            cids_per_q[i], sc, aux_per_q[i], rows_by_qid[qid],
            pair_cands_by_qid.get(qid, []), oof_pair_probs.get(qid, np.zeros(0)),
            doc_vecs=doc_ruri_pool.get(qid), tau_bridge=args.tau_bridge,
        )
        v4_knit[qid] = order_selected_as_slot33(knit_sel, cids_per_q[i], sc, aux_per_q[i])

    methods = [
        ("LTR_v4_Slot33", v4_slot33),
        ("LTR_v4_SurgicalSlot33", v4_surgical),
        ("LTR_v4_KNIT_Slot33", v4_knit),
    ]
    comp_report: Dict[str, Any] = {}
    best_name, best_score, best_ranked = "", -1.0, v4_surgical
    print("\n================ [Step 13.4] LTR v4 (C3 + FT-BGE + Pair-Primary-CE) Retrieval (@5/7) ================", flush=True)
    for name, rmap in methods:
        mb = eval_ranked_dict(eval_b_items, rmap)
        ma = eval_ranked_dict(eval_a_items, rmap)
        comp_report[name] = {"axis_b": mb, "axis_a": ma}
        obj = 0.65 * mb["overall"]["both"] + 0.25 * mb.get("bridge_strict", {}).get("both", 0.0) + 0.10 * ma["overall"]["both"]
        if obj > best_score:
            best_score, best_name, best_ranked = obj, name, rmap
        print(
            f"  {name:24s} | AxB ov={mb['overall']['both']:.4f} (prim={mb['overall']['prim']:.4f}) "
            f"2hop={mb.get('all_2hop',{}).get('both',0):.4f} "
            f"bs={mb.get('bridge_strict',{}).get('both',0):.4f} bn={mb.get('bridge_normal',{}).get('both',0):.4f} "
            f"1h={mb.get('single_hop',{}).get('both',0):.4f} | AxA={ma['overall']['both']:.4f}",
            flush=True,
        )

    bundle = {
        "schema_version": "ltr_v4_c3_asym_ce",
        "pair_feature_names": V4_EXTRA_PAIR_NAMES,
        "extra_node_feature_names": EXTRA_NODE_FEATURE_NAMES + V4_DIRECTED_NODE_NAMES,
        "drop_base_names": BASE_DROP_FEATURES,
        "ruri_weight": ruri_w,
        "w_lr_pair": args.w_lr_pair,
        "w_lr_node": args.w_lr_node,
        "w_supp": args.w_supp,
        "tau_bridge": args.tau_bridge,
        "best_selector": best_name,
        "ft_bge_dir": cache.get("ft_bge_dir", ""),
        "pair_ce_dir": cache.get("pair_ce_dir", ""),
        "pair_scaler": p_sc, "pair_lr": p_lr, "pair_gb": p_gb,
        "node_supp_scaler": ns_sc, "node_supp_lr": ns_lr, "node_supp_gb": ns_gb,
        "node_prim_scaler": np_sc, "node_prim_lr": np_lr, "node_prim_gb": np_gb,
        "trained_on_holdout": True,
        "n_train_queries": len(train_hold_items),
    }
    bundle_path = os.path.join(args.out_dir, "ltr_v4_bundle.pkl")
    with open(bundle_path, "wb") as f:
        pickle.dump(bundle, f)

    e2e_report: Dict[str, Any] = {}
    if not args.skip_e2e:
        from benchmark_rag_retrieval import ChunkStore, HF_REPO, HF_REVISION

        chunks_dir = os.path.join(args.local_data, "data", "chunks")
        index_root = os.path.join(args.local_data, "index")
        if (
            not os.path.isdir(chunks_dir)
            or not any(f.startswith("chunks-") and f.endswith(".jsonl") for f in os.listdir(chunks_dir))
            or not os.path.isfile(os.path.join(index_root, "chunk_offsets.npy"))
        ):
            if args.no_download:
                raise FileNotFoundError(f"Missing chunks under {args.local_data}. Re-run without --no_download.")
            from huggingface_hub import get_token, snapshot_download

            token = os.environ.get("HF_READ_TOKEN") or os.environ.get("HF_TOKEN") or get_token()
            if not token:
                try:
                    from google.colab import userdata  # type: ignore
                    token = userdata.get("HF_READ_TOKEN")
                except Exception:
                    token = None
            snapshot_download(
                repo_id=HF_REPO, repo_type="dataset", revision=HF_REVISION,
                local_dir=args.local_data, allow_patterns=["data/chunks/chunks-*.jsonl", "index/chunk_offsets.npy"], token=token,
            )

        store = ChunkStore(chunks_dir, index_root)
        e2e_targets = [("LTR_v4_Best_" + best_name, best_ranked)]
        if best_name != "LTR_v4_SurgicalSlot33":
            e2e_targets.append(("LTR_v4_SurgicalSlot33", v4_surgical))
        all_cids = sorted({c for _, rm in e2e_targets for cl in rm.values() for c in cl})
        cmap = {int(c["chunk_id"]): c for c in store.get_chunks(all_cids)}
        store.close()

        mega_p, mega_c = [], []
        slices = {}
        for tag, rmap in e2e_targets:
            st = len(mega_p)
            for it in eval_all_items:
                ctxs = [cmap[c] for c in rmap.get(it["q_id"], []) if c in cmap]
                mega_p.append(format_answer_prompt(it["question"], ctxs))
                mega_c.append(ctxs)
            slices[tag] = (st, len(mega_p))

        outs = generate_answerer_outputs_v2(args.answerer_dir, None, mega_p, mega_c, dtype_str="bfloat16", max_new_tokens=128, gpu_memory_utilization=0.55)
        n_b = len(eval_b_items)
        for tag, (st, ed) in slices.items():
            sub_o = outs[st:ed]
            ax_b = score_axis_predictions(eval_b_items, sub_o[:n_b], group_key="q_type")
            ax_a = score_axis_predictions(eval_a_items, sub_o[n_b:], group_key="synthesis_source")
            sm = summarize_dual_metrics(ax_a, ax_b)
            e2e_report[tag] = {"summary": sm, "axis_a": ax_a, "axis_b": ax_b}
            print(
                f"  [E2E:{tag:28s}] joint={sm['dual_joint']:.4f} | EM={sm['dual_em']:.4f} CID={sm['dual_prim_cid']:.4f} | "
                f"bs=({sm['ax_b_bs_em']:.4f}/{sm['ax_b_bs_cid']:.4f}) cd=({sm['ax_b_cmp_cd_em']:.4f}/{sm['ax_b_cmp_cd_cid']:.4f})",
                flush=True,
            )

    out_json = os.path.join(args.out_dir, "ltr_v4_summary.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(
            {"feat_pkl": args.feat_pkl, "best_selector": best_name, "comparison": comp_report, "e2e_report": e2e_report, "bundle_path": bundle_path, "elapsed_sec": round(time.time() - t0, 2)},
            f, ensure_ascii=False, indent=2,
        )
    print(f"[Done] Saved Step 13.4 LTR v4 -> {out_json} (bundle -> {bundle_path})", flush=True)


if __name__ == "__main__":
    main()
