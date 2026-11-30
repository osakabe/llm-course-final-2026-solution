#!/usr/bin/env python3
"""
Step 2 & Step 5.5: Lean Regularized Dual-Pass LTR v2 (100% Drop-in Compatible with rag_baseline_phase5_hf.ipynb)

Key anti-overfitting design:
  1. Exact 30-feature schema & computation matching `rag_baseline_phase5_hf.ipynb` [step5.1 pipeline],
     so `phase3_ltr_bundle.pkl` works as a zero-code drop-in replacement in the submission notebook.
  2. Completely removes LGBMRanker and LightGBM runtime dependency; uses only L2-regularized
     LogisticRegression + shallow, strongly regularized HistGradientBoostingClassifier.
  3. Supports `--mask_features` (default: `text_len_log`) to neutralize noisy length shortcuts:
     zeros out masked columns during training and freezes scaler/coef so unmodified inference
     passing raw 30 columns produces zero contribution from masked features.
  4. Supports `--extra_p2_features_gz` (fold-safe Pass-2 active augmentation from sibling Q2 runs
     like sft_00 / soup_05, strictly gated to train fold q_ids) to counter the ~20% vs ~47% Pass-2 shift.
  5. Evaluates 5-fold OOF under both `cond_slot_3_3 (nocap)` and `cond_slot_3_3 (cap=2)` for K=5,7,8,
     and compares directly against `--old_bundle_path` (Phase 5 30-feat bundle).

Compliance (Rule 6.2): Never prints or logs raw QA text.
"""

import argparse
from collections import defaultdict
import gzip
import json
import os
import pickle
import shutil
import time
import warnings
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

warnings.filterwarnings("ignore", category=UserWarning)


PHASE5_30_FEATURE_NAMES: List[str] = [
    "pass2_active",
    "p1_rrf",
    "p1_rrf_z",
    "p2_rrf",
    "p2_rrf_z",
    "p1_hit_count",
    "p2_hit_count",
    "p1_rerank_ruri_z",
    "p1_rerank_bge_z",
    "p1_rb_mean_z",
    "p1_rb_max_z",
    "p1_rb_min_z",
    "p1_gap_top1",
    "p1_gap_top2",
    "p1_rr",
    "p2_rerank_ruri_z",
    "p2_rerank_bge_z",
    "p2_rb_mean_z",
    "p2_rb_max_z",
    "p2_gap_top1",
    "p2_rr",
    "max_p1_p2_rb",
    "mean_p1_p2_rb",
    "p2_minus_p1_rb",
    "is_pass2_specialist",
    "q1_tok_overlap",
    "q2_tok_overlap",
    "max_q_tok_overlap",
    "title_in_q1",
    "text_len_log",
]


def z_norm_arr(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr, dtype=np.float64)
    if arr.size == 0:
        return arr
    std = float(arr.std())
    return np.zeros_like(arr) if std < 1e-9 else (arr - float(arr.mean())) / std


def build_phase5_30_features(
    rows_by_qid: Dict[str, List[Dict[str, Any]]],
    ruri_weight: float = 0.55,
) -> Tuple[List[str], List[str], List[np.ndarray], List[np.ndarray], List[np.ndarray], List[np.ndarray], List[Dict[str, Any]]]:
    """Build exact 30-column feature matrix matching rag_baseline_phase5_hf.ipynb [step5.1]."""
    w_r = float(ruri_weight)
    w_b = 1.0 - w_r

    qids: List[str] = []
    qtypes: List[str] = []
    cids_per_q: List[np.ndarray] = []
    X_per_q: List[np.ndarray] = []
    y_supp_per_q: List[np.ndarray] = []
    y_prim_per_q: List[np.ndarray] = []
    aux_per_q: List[Dict[str, Any]] = []

    for qid, rows in rows_by_qid.items():
        if not rows:
            continue
        n = len(rows)
        qids.append(qid)
        qtypes.append(rows[0]["q_type"])
        cids_per_q.append(np.array([int(r["chunk_id"]) for r in rows], dtype=np.int64))
        y_supp_per_q.append(np.array([int(r["label_supporting"]) for r in rows], dtype=np.int32))
        y_prim_per_q.append(np.array([int(r["label_primary"]) for r in rows], dtype=np.int32))

        p2_act_bool = float(rows[0]["pass2_active"]) > 0.5
        p2_act_arr = np.full(n, 1.0 if p2_act_bool else 0.0, dtype=np.float64)
        p1_rrf_arr = np.array([float(r["p1_rrf"]) for r in rows], dtype=np.float64)
        p2_rrf_arr = np.array([float(r["p2_rrf"]) for r in rows], dtype=np.float64) if p2_act_bool else np.zeros(n, dtype=np.float64)
        p1_rrf_z = z_norm_arr(p1_rrf_arr)
        p2_rrf_z = z_norm_arr(p2_rrf_arr) if p2_act_bool else np.zeros(n, dtype=np.float64)

        p1_hits = np.array([float(r["p1_hit_count"]) for r in rows], dtype=np.float64)
        p2_hits = np.array([float(r["p2_hit_count"]) for r in rows], dtype=np.float64) if p2_act_bool else np.zeros(n, dtype=np.float64)

        p1_rz = np.array([float(r["p1_rerank_ruri_z"]) for r in rows], dtype=np.float64)
        p1_bz = np.array([float(r["p1_rerank_bge_z"]) for r in rows], dtype=np.float64)
        p1_rb = w_r * p1_rz + w_b * p1_bz
        p1_max = np.maximum(p1_rz, p1_bz)
        p1_min = np.minimum(p1_rz, p1_bz)
        sp1 = np.sort(p1_rb)[::-1]
        p1_gap1 = p1_rb - (sp1[0] if n >= 1 else 0.0)
        p1_gap2 = p1_rb - (sp1[1] if n >= 2 else (sp1[0] if n >= 1 else 0.0))
        p1_rr = 1.0 / (np.argsort(np.argsort(-p1_rb)) + 1.0)

        if p2_act_bool:
            p2_rz = np.array([float(r["p2_rerank_ruri_z"]) for r in rows], dtype=np.float64)
            p2_bz = np.array([float(r["p2_rerank_bge_z"]) for r in rows], dtype=np.float64)
            p2_rb = w_r * p2_rz + w_b * p2_bz
            p2_max = np.maximum(p2_rz, p2_bz)
            sp2 = np.sort(p2_rb)[::-1]
            p2_gap1 = p2_rb - (sp2[0] if n >= 1 else 0.0)
            p2_rr = 1.0 / (np.argsort(np.argsort(-p2_rb)) + 1.0)
            max_rb = np.maximum(p1_rb, p2_rb)
            mean_rb = 0.5 * (p1_rb + p2_rb)
            p2_minus_p1 = p2_rb - p1_rb
            is_p2_spec = ((p2_rb > 0.5) & (p1_rb < 0.0)).astype(np.float64)
        else:
            p2_rz, p2_bz, p2_rb, p2_max = p1_rz.copy(), p1_bz.copy(), p1_rb.copy(), p1_max.copy()
            p2_gap1, p2_rr = p1_gap1.copy(), p1_rr.copy()
            max_rb, mean_rb = p1_rb.copy(), p1_rb.copy()
            p2_minus_p1, is_p2_spec = np.zeros(n, dtype=np.float64), np.zeros(n, dtype=np.float64)

        q1_ov = np.array([float(r["q1_tok_overlap"]) for r in rows], dtype=np.float64)
        q2_ov = np.array([float(r["q2_tok_overlap"]) for r in rows], dtype=np.float64) if p2_act_bool else np.zeros(n, dtype=np.float64)
        max_ov = np.maximum(q1_ov, q2_ov)
        t_in_q1 = np.array([float(r["title_in_q1"]) for r in rows], dtype=np.float64)
        tlen_log = np.log1p(np.maximum(0.0, np.array([float(r.get("text_len", 0.0)) for r in rows], dtype=np.float64)))
        title_ids = np.array([int(r.get("title_group_id", -1 - idx)) for idx, r in enumerate(rows)], dtype=np.int64)

        X_q = np.column_stack([
            p2_act_arr, p1_rrf_arr, p1_rrf_z, p2_rrf_arr, p2_rrf_z,
            p1_hits, p2_hits,
            p1_rz, p1_bz, p1_rb, p1_max, p1_min, p1_gap1, p1_gap2, p1_rr,
            p2_rz, p2_bz, p2_rb, p2_max, p2_gap1, p2_rr,
            max_rb, mean_rb, p2_minus_p1, is_p2_spec,
            q1_ov, q2_ov, max_ov, t_in_q1, tlen_log,
        ])
        X_per_q.append(X_q)
        aux_per_q.append({
            "pass2_active": p2_act_bool,
            "p1_rb": p1_rb,
            "p2_rb": p2_rb,
            "max_rb": max_rb,
            "title_ids": title_ids,
        })

    return qids, qtypes, cids_per_q, X_per_q, y_supp_per_q, y_prim_per_q, aux_per_q


def slot_rank(
    cids: np.ndarray,
    s_ens: np.ndarray,
    aux: Dict[str, Any],
    h1_slots: int = 3,
    h2_slots: int = 3,
    max_per_title: int = 0,
) -> List[int]:
    """Match notebook [step5.1] cond_slot_3_3 ranking with optional per-title cap."""
    p2_active = aux["pass2_active"]
    title_ids = aux.get("title_ids")

    def _can_pick(j: int, title_cnt: Dict[int, int]) -> bool:
        if max_per_title <= 0 or title_ids is None:
            return True
        tid = int(title_ids[j])
        if tid < 0:
            return True
        return title_cnt[tid] < max_per_title

    def _mark(j: int, sel: List[int], seen: set, title_cnt: Dict[int, int]) -> None:
        sel.append(j)
        seen.add(j)
        if title_ids is not None:
            tid = int(title_ids[j])
            if tid >= 0:
                title_cnt[tid] += 1

    sel: List[int] = []
    seen = set()
    title_cnt: Dict[int, int] = defaultdict(int)

    if not p2_active:
        for j in np.argsort(-s_ens):
            j = int(j)
            if j not in seen and _can_pick(j, title_cnt):
                _mark(j, sel, seen, title_cnt)
        for j in np.argsort(-s_ens):
            j = int(j)
            if j not in seen:
                sel.append(j)
                seen.add(j)
        return [int(cids[j]) for j in sel]

    s1_b = 0.65 * z_norm_arr(s_ens) + 0.35 * z_norm_arr(aux["p1_rb"])
    s2_b = 0.65 * z_norm_arr(s_ens) + 0.35 * z_norm_arr(aux["p2_rb"])

    for j in np.argsort(-s1_b):
        if len(sel) >= h1_slots:
            break
        j = int(j)
        if j not in seen and _can_pick(j, title_cnt):
            _mark(j, sel, seen, title_cnt)

    p2_p = 0
    for j in np.argsort(-s2_b):
        if p2_p >= h2_slots:
            break
        j = int(j)
        if j not in seen and _can_pick(j, title_cnt):
            _mark(j, sel, seen, title_cnt)
            p2_p += 1

    for j in np.argsort(-s_ens):
        j = int(j)
        if j not in seen and _can_pick(j, title_cnt):
            _mark(j, sel, seen, title_cnt)

    for j in np.argsort(-s_ens):
        j = int(j)
        if j not in seen:
            sel.append(j)
            seen.add(j)

    return [int(cids[j]) for j in sel]


def make_stratified_folds(qtypes: Sequence[str], n_splits: int = 5, seed: int = 42) -> np.ndarray:
    rng = np.random.RandomState(seed)
    folds = np.zeros(len(qtypes), dtype=np.int32)
    by_type: Dict[str, List[int]] = defaultdict(list)
    for idx, qt in enumerate(qtypes):
        by_type[qt].append(idx)
    for qt in sorted(by_type):
        idxs = list(by_type[qt])
        rng.shuffle(idxs)
        for i, q_idx in enumerate(idxs):
            folds[q_idx] = i % n_splits
    return folds


def apply_feature_mask_matrix(X: np.ndarray, mask_indices: Sequence[int]) -> np.ndarray:
    if not mask_indices:
        return X
    X_out = X.copy()
    X_out[:, mask_indices] = 0.0
    return X_out


def fit_lean_models(
    X: np.ndarray,
    ys: np.ndarray,
    yp: np.ndarray,
    lr_c: float,
    hgb_max_iter: int,
    hgb_max_depth: int,
    hgb_max_leaf_nodes: int,
    hgb_min_samples_leaf: int,
    hgb_l2_reg: float,
    mask_indices: Sequence[int],
    seed: int,
) -> Tuple[Any, Any, Any, Any, Any]:
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    X_m = apply_feature_mask_matrix(X, mask_indices)
    scaler = StandardScaler().fit(X_m)
    for idx in mask_indices:
        scaler.mean_[idx] = 0.0
        scaler.scale_[idx] = 1e12
        scaler.var_[idx] = 1e24

    X_s = scaler.transform(X_m)
    lr_supp = LogisticRegression(C=lr_c, max_iter=500, class_weight="balanced", random_state=seed).fit(X_s, ys)
    lr_prim = LogisticRegression(C=lr_c, max_iter=500, class_weight="balanced", random_state=seed + 100).fit(X_s, yp)
    for idx in mask_indices:
        lr_supp.coef_[0, idx] = 0.0
        lr_prim.coef_[0, idx] = 0.0

    gb_supp = HistGradientBoostingClassifier(
        max_iter=hgb_max_iter,
        learning_rate=0.03,
        max_depth=hgb_max_depth,
        max_leaf_nodes=hgb_max_leaf_nodes,
        min_samples_leaf=hgb_min_samples_leaf,
        l2_regularization=hgb_l2_reg,
        random_state=seed,
    ).fit(X_m, ys)
    gb_prim = HistGradientBoostingClassifier(
        max_iter=hgb_max_iter,
        learning_rate=0.03,
        max_depth=hgb_max_depth,
        max_leaf_nodes=hgb_max_leaf_nodes,
        min_samples_leaf=hgb_min_samples_leaf,
        l2_regularization=hgb_l2_reg,
        random_state=seed + 100,
    ).fit(X_m, yp)
    return scaler, lr_supp, lr_prim, gb_supp, gb_prim


def predict_bundle_scores(bundle: Dict[str, Any], X_q: np.ndarray, w_lr: Optional[float] = None) -> np.ndarray:
    bw = bundle.get("blend_weights") or {"lr": 0.45, "gb": 0.55}
    wl = float(bw.get("lr", 0.45)) if w_lr is None else float(w_lr)
    wg = 1.0 - wl
    X_qs = bundle["scaler"].transform(X_q)
    s_lr = (
        0.70 * z_norm_arr(bundle["lr_supp"].predict_proba(X_qs)[:, 1])
        + 0.30 * z_norm_arr(bundle["lr_prim"].predict_proba(X_qs)[:, 1])
    )
    s_gb = (
        0.70 * z_norm_arr(bundle["gb_supp"].predict_proba(X_q)[:, 1])
        + 0.30 * z_norm_arr(bundle["gb_prim"].predict_proba(X_q)[:, 1])
    )
    return wl * s_lr + wg * s_gb


def evaluate_predictions(eval_items: Sequence[Dict[str, Any]], pred_map: Dict[str, List[int]]) -> Dict[str, Any]:
    groups = sorted({it["q_type"] for it in eval_items})
    group_map: Dict[str, List[Dict[str, Any]]] = {"overall": list(eval_items)}
    for g in groups:
        group_map[g] = [it for it in eval_items if it["q_type"] == g]
    group_map["all_2hop"] = [it for it in eval_items if len(it["supporting_chunk_ids"]) >= 2]

    out: Dict[str, Any] = {}
    for gname, items in group_map.items():
        if not items:
            continue
        st: Dict[str, Any] = {"n": len(items)}
        for k in (5, 7, 8):
            bh = ph = 0
            for it in items:
                preds = pred_map.get(it["q_id"], [])[:k]
                pset = set(preds)
                supp = set(it["supporting_chunk_ids"])
                prim = int(it["primary_chunk_id"])
                if supp and supp.issubset(pset):
                    bh += 1
                if prim in pset:
                    ph += 1
            st[f"both@{k}"] = round(bh / len(items), 4)
            st[f"primary@{k}"] = round(ph / len(items), 4)
        out[gname] = st
    return out


def eval_score_list(
    eval_items: Sequence[Dict[str, Any]],
    qids: Sequence[str],
    cids_per_q: Sequence[np.ndarray],
    aux_per_q: Sequence[Dict[str, Any]],
    scores_per_q: Sequence[np.ndarray],
    max_per_title: int = 0,
) -> Dict[str, Any]:
    pred_k5_7: Dict[str, List[int]] = {}
    pred_k8: Dict[str, List[int]] = {}
    for idx, qid in enumerate(qids):
        ranked = slot_rank(
            cids_per_q[idx], scores_per_q[idx], aux_per_q[idx],
            h1_slots=3, h2_slots=3, max_per_title=max_per_title,
        )
        # Apply Pass-1=5 / Pass-2=7 (or 8) matching notebook behavior
        limit = 7 if aux_per_q[idx]["pass2_active"] else 5
        pred_k5_7[qid] = ranked[:limit]
        limit8 = 8 if aux_per_q[idx]["pass2_active"] else 5
        pred_k8[qid] = ranked[:limit8]

    res57 = evaluate_predictions(eval_items, pred_k5_7)
    res8 = evaluate_predictions(eval_items, pred_k8)
    # In Pass1=5 / Pass2=7 mode, both@7 corresponds to effective delivered context recall
    return {
        "effective_k5_7": {
            "ov_both": res57["overall"]["both@7"],
            "ov_prim": res57["overall"]["primary@7"],
            "2hop_both": res57["all_2hop"]["both@7"] if "all_2hop" in res57 else 0.0,
            "bs_both": res57.get("bridge_strict", {}).get("both@7", 0.0),
        },
        "effective_k5_8": {
            "ov_both": res8["overall"]["both@8"],
            "ov_prim": res8["overall"]["primary@8"],
            "2hop_both": res8["all_2hop"]["both@8"] if "all_2hop" in res8 else 0.0,
            "bs_both": res8.get("bridge_strict", {}).get("both@8", 0.0),
        },
        "full_k5_7": res57,
        "full_k5_8": res8,
    }


def search_linear_gb_blend(
    eval_items: Sequence[Dict[str, Any]],
    qids: Sequence[str],
    cids_per_q: Sequence[np.ndarray],
    aux_per_q: Sequence[Dict[str, Any]],
    s_lr_list: Sequence[np.ndarray],
    s_gb_list: Sequence[np.ndarray],
    w_lr_grid: Sequence[float] = (0.45, 0.55, 0.65, 0.70, 0.75, 0.85, 1.00),
    max_per_title: int = 0,
) -> Tuple[float, Dict[str, Any]]:
    best_wl = 0.70
    best_obj = -1.0
    best_eval: Dict[str, Any] = {}
    for wl in w_lr_grid:
        wg = 1.0 - wl
        scores = [wl * s_lr_list[i] + wg * s_gb_list[i] for i in range(len(qids))]
        res = eval_score_list(eval_items, qids, cids_per_q, aux_per_q, scores, max_per_title=max_per_title)
        m = res["effective_k5_7"]
        # Favor overall both & primary recall equally without over-indexing on synthetic bridge_strict alone
        obj = 0.60 * m["ov_both"] + 0.25 * m["ov_prim"] + 0.15 * m["bs_both"]
        if obj > best_obj + 1e-9:
            best_obj = obj
            best_wl = float(wl)
            best_eval = res
    return best_wl, best_eval


def load_features_by_qid(path: str) -> Dict[str, List[Dict[str, Any]]]:
    rows_by_qid: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    open_fn = gzip.open if path.endswith(".gz") else open
    with open_fn(path, "rt", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            r = json.loads(s)
            rows_by_qid[r["q_id"]].append(r)
    return rows_by_qid


def run_train_lean_ltr(
    eval_items: List[Dict[str, Any]],
    rows_by_qid: Dict[str, List[Dict[str, Any]]],
    extra_p2_sets: List[Dict[str, List[Dict[str, Any]]]],
    out_dir: str,
    ruri_weight: float,
    args: argparse.Namespace,
) -> Dict[str, Any]:
    t0 = time.time()
    os.makedirs(out_dir, exist_ok=True)
    mask_names = [x.strip() for x in args.mask_features.split(",") if x.strip()]
    mask_indices = [PHASE5_30_FEATURE_NAMES.index(m) for m in mask_names if m in PHASE5_30_FEATURE_NAMES]

    qids, qtypes, cids_per_q, X_per_q, y_supp, y_prim, aux_per_q = build_phase5_30_features(
        rows_by_qid, ruri_weight=ruri_weight
    )
    n_q = len(qids)
    folds = make_stratified_folds(qtypes, n_splits=5, seed=args.seed)

    # Pre-build extra Pass-2 active augmentation matrices keyed by q_id
    extra_aug_by_qid: Dict[str, List[Tuple[np.ndarray, np.ndarray, np.ndarray]]] = defaultdict(list)
    for erows_by_qid in extra_p2_sets:
        p2_only = {qid: rs for qid, rs in erows_by_qid.items() if rs and float(rs[0]["pass2_active"]) > 0.5}
        if not p2_only:
            continue
        eqids, _, _, eX, eys, eyp, _ = build_phase5_30_features(p2_only, ruri_weight=ruri_weight)
        for eqid, xq, ysq, ypq in zip(eqids, eX, eys, eyp):
            extra_aug_by_qid[eqid].append((xq, ysq, ypq))

    s_lr_oof: List[np.ndarray] = [np.zeros(1) for _ in range(n_q)]
    s_gb_oof: List[np.ndarray] = [np.zeros(1) for _ in range(n_q)]
    lr_coefs: List[np.ndarray] = []

    for f in range(5):
        tr_idx = [i for i in range(n_q) if folds[i] != f]
        va_idx = [i for i in range(n_q) if folds[i] == f]

        X_tr_list = [X_per_q[i] for i in tr_idx]
        ys_tr_list = [y_supp[i] for i in tr_idx]
        yp_tr_list = [y_prim[i] for i in tr_idx]

        # Fold-safe Pass-2 augmentation: strictly only qids belonging to tr_idx
        for i in tr_idx:
            qid = qids[i]
            if qid in extra_aug_by_qid:
                for ax, ays, ayp in extra_aug_by_qid[qid]:
                    X_tr_list.append(ax)
                    ys_tr_list.append(ays)
                    yp_tr_list.append(ayp)

        X_tr = np.vstack(X_tr_list)
        ys_tr = np.concatenate(ys_tr_list)
        yp_tr = np.concatenate(yp_tr_list)

        scaler, lr_s, lr_p, gb_s, gb_p = fit_lean_models(
            X_tr, ys_tr, yp_tr,
            lr_c=args.lr_c,
            hgb_max_iter=args.hgb_max_iter,
            hgb_max_depth=args.hgb_max_depth,
            hgb_max_leaf_nodes=args.hgb_max_leaf_nodes,
            hgb_min_samples_leaf=args.hgb_min_samples_leaf,
            hgb_l2_reg=args.hgb_l2_reg,
            mask_indices=mask_indices,
            seed=args.seed + f,
        )
        lr_coefs.append(np.abs(lr_s.coef_[0]))

        for i in va_idx:
            X_va_s = scaler.transform(X_per_q[i])
            s_lr_oof[i] = (
                0.70 * z_norm_arr(lr_s.predict_proba(X_va_s)[:, 1])
                + 0.30 * z_norm_arr(lr_p.predict_proba(X_va_s)[:, 1])
            )
            s_gb_oof[i] = (
                0.70 * z_norm_arr(gb_s.predict_proba(X_per_q[i])[:, 1])
                + 0.30 * z_norm_arr(gb_p.predict_proba(X_per_q[i])[:, 1])
            )

    best_wl, oof_nocap = search_linear_gb_blend(
        eval_items, qids, cids_per_q, aux_per_q, s_lr_oof, s_gb_oof,
        w_lr_grid=(0.45, 0.55, 0.65, 0.70, 0.75, 0.85, 1.00), max_per_title=0,
    )
    scores_best = [best_wl * s_lr_oof[i] + (1.0 - best_wl) * s_gb_oof[i] for i in range(n_q)]
    oof_cap2 = eval_score_list(eval_items, qids, cids_per_q, aux_per_q, scores_best, max_per_title=2)

    # Fit full model on all data (+ extra Pass-2 augmentation)
    X_all_list = list(X_per_q)
    ys_all_list = list(y_supp)
    yp_all_list = list(y_prim)
    for qid in qids:
        if qid in extra_aug_by_qid:
            for ax, ays, ayp in extra_aug_by_qid[qid]:
                X_all_list.append(ax)
                ys_all_list.append(ays)
                yp_all_list.append(ayp)

    X_all = np.vstack(X_all_list)
    ys_all = np.concatenate(ys_all_list)
    yp_all = np.concatenate(yp_all_list)

    full_scaler, full_lr_s, full_lr_p, full_gb_s, full_gb_p = fit_lean_models(
        X_all, ys_all, yp_all,
        lr_c=args.lr_c,
        hgb_max_iter=args.hgb_max_iter,
        hgb_max_depth=args.hgb_max_depth,
        hgb_max_leaf_nodes=args.hgb_max_leaf_nodes,
        hgb_min_samples_leaf=args.hgb_min_samples_leaf,
        hgb_l2_reg=args.hgb_l2_reg,
        mask_indices=mask_indices,
        seed=args.seed,
    )

    bundle_path = os.path.join(out_dir, "phase3_ltr_bundle.pkl")
    bundle_obj = {
        "feature_names": PHASE5_30_FEATURE_NAMES,
        "scaler": full_scaler,
        "lr_supp": full_lr_s,
        "lr_prim": full_lr_p,
        "gb_supp": full_gb_s,
        "gb_prim": full_gb_p,
        "ruri_weight": round(ruri_weight, 4),
        "blend_weights": {"lr": round(best_wl, 4), "gb": round(1.0 - best_wl, 4)},
        "masked_features": mask_names,
    }
    with open(bundle_path, "wb") as pf:
        pickle.dump(bundle_obj, pf)

    mean_coefs = np.mean(lr_coefs, axis=0)
    top_lr = [
        {"feature": PHASE5_30_FEATURE_NAMES[idx], "abs_coef": round(float(mean_coefs[idx]), 4)}
        for idx in np.argsort(-mean_coefs)[:12]
    ]

    summary = {
        "ruri_weight": round(ruri_weight, 4),
        "n_eval": n_q,
        "pass2_active_count": int(sum(1 for a in aux_per_q if a["pass2_active"])),
        "extra_p2_aug_rows": int(len(X_all) - sum(len(x) for x in X_per_q)),
        "masked_features": mask_names,
        "hyperparams": {
            "lr_c": args.lr_c,
            "hgb_max_iter": args.hgb_max_iter,
            "hgb_max_depth": args.hgb_max_depth,
            "hgb_max_leaf_nodes": args.hgb_max_leaf_nodes,
            "hgb_min_samples_leaf": args.hgb_min_samples_leaf,
            "hgb_l2_reg": args.hgb_l2_reg,
        },
        "best_blend_weights": {"lr": round(best_wl, 4), "gb": round(1.0 - best_wl, 4)},
        "oof_nocap": oof_nocap,
        "oof_cap2": oof_cap2,
        "top_lr_features": top_lr,
        "elapsed_sec": round(time.time() - t0, 2),
        "bundle_path": bundle_path,
    }
    with open(os.path.join(out_dir, "phase3_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    summary["_bundle_obj"] = bundle_obj
    return summary


def run_self_test() -> None:
    np.random.seed(42)
    dummy_eval = []
    rows_by_qid: Dict[str, List[Dict[str, Any]]] = {}
    for qi in range(25):
        qid = f"q_{qi:03d}"
        qt = "bridge_strict" if qi % 5 == 0 else ("comparison_cross_date" if qi % 2 == 0 else "single_hop")
        p2_act = 0 if qt == "single_hop" else 1
        supp = [qi * 100 + 1] if qt == "single_hop" else [qi * 100 + 1, qi * 100 + 2]
        dummy_eval.append({
            "q_id": qid, "q_type": qt,
            "supporting_chunk_ids": supp, "primary_chunk_id": supp[-1],
        })
        rows = []
        for ci in range(1, 13):
            is_supp = 1 if ci in supp else 0
            is_prim = 1 if ci == supp[-1] else 0
            rows.append({
                "q_id": qid, "q_type": qt, "chunk_id": qi * 100 + ci,
                "label_supporting": is_supp, "label_primary": is_prim,
                "pass2_active": p2_act,
                "p1_rrf": 0.05 if is_supp else float(np.random.uniform(0.01, 0.03)),
                "p2_rrf": 0.04 if (p2_act and is_supp) else 0.01,
                "p1_hit_count": 3 if is_supp else 1, "p2_hit_count": 2 if is_supp else 0,
                "p1_rerank_ruri_z": 1.8 if is_supp else float(np.random.normal(0, 0.5)),
                "p1_rerank_bge_z": 1.5 if is_supp else float(np.random.normal(0, 0.5)),
                "p2_rerank_ruri_z": 1.9 if (p2_act and is_prim) else float(np.random.normal(0, 0.5)),
                "p2_rerank_bge_z": 1.6 if (p2_act and is_prim) else float(np.random.normal(0, 0.5)),
                "q1_tok_overlap": 0.6 if is_supp else 0.1,
                "q2_tok_overlap": 0.7 if (p2_act and is_prim) else 0.1,
                "title_in_q1": 1 if ci == 1 else 0,
                "text_len": 450 if ci % 2 == 0 else 220,
                "title_group_id": ci // 2,
            })
        rows_by_qid[qid] = rows

    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        args = argparse.Namespace(
            mask_features="text_len_log",
            lr_c=0.05, hgb_max_iter=30, hgb_max_depth=2,
            hgb_max_leaf_nodes=5, hgb_min_samples_leaf=10, hgb_l2_reg=5.0, seed=42,
        )
        res = run_train_lean_ltr(dummy_eval, rows_by_qid, [], tmp, 0.55, args)
        with open(res["bundle_path"], "rb") as pf:
            b = pickle.load(pf)
        assert len(b["feature_names"]) == 30
        idx_tlen = b["feature_names"].index("text_len_log")
        assert float(b["lr_supp"].coef_[0, idx_tlen]) == 0.0
        _, _, _, X_per_q, _, _, _ = build_phase5_30_features(rows_by_qid, ruri_weight=0.55)
        X_alt = X_per_q[0].copy()
        X_alt[:, idx_tlen] = 999.0
        s1 = predict_bundle_scores(b, X_per_q[0])
        s2 = predict_bundle_scores(b, X_alt)
        assert np.allclose(s1, s2, atol=1e-6), "Masked feature must not affect predictions"
        res.pop("_bundle_obj", None)
    print("TRAIN_LEAN_LTR_V2_SELF_TEST_PASSED", flush=True)


def load_old_30feat_bundle(old_bundle_path: str) -> Optional[Dict[str, Any]]:
    old_b = None
    if old_bundle_path and os.path.isfile(old_bundle_path):
        try:
            with open(old_bundle_path, "rb") as pf:
                cand = pickle.load(pf)
            if getattr(cand.get("scaler"), "n_features_in_", 0) == 30:
                old_b = cand
            else:
                print(
                    f"[Baseline] {old_bundle_path} has {getattr(cand.get('scaler'), 'n_features_in_', '?')} features (not 30); "
                    "fetching true Phase 5 30-feat bundle from HF...",
                    flush=True,
                )
        except Exception as exc:
            print(f"[Baseline] Failed to load {old_bundle_path}: {exc}", flush=True)

    if old_b is None:
        try:
            from huggingface_hub import hf_hub_download
            tok = os.environ.get("HF_READ_TOKEN") or os.environ.get("HF_TOKEN") or None
            hf_p = hf_hub_download(
                repo_id="haruaki-lab/qwen3.5-0.8b-rag-q2-generator",
                revision="e3351560da63dcd74cb1cbb0cdf12b7bfc63d92a",
                filename="phase3_ltr_bundle.pkl",
                token=tok,
            )
            with open(hf_p, "rb") as pf:
                cand = pickle.load(pf)
            if getattr(cand.get("scaler"), "n_features_in_", 0) == 30:
                old_b = cand
                print("[Baseline] Loaded true Phase 5 30-feat bundle from HF (e3351560).", flush=True)
        except Exception as exc:
            print(f"[Baseline] Skipping old bundle comparison (unavailable: {exc})", flush=True)
    return old_b


def eval_bundle_on_set(
    bundle: Dict[str, Any],
    eval_items: Sequence[Dict[str, Any]],
    rows_by_qid: Dict[str, List[Dict[str, Any]]],
    ruri_weight: float,
    w_lr: Optional[float] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    qids, _, cids_per_q, X_per_q, _, _, aux_per_q = build_phase5_30_features(rows_by_qid, ruri_weight=ruri_weight)
    scores = [predict_bundle_scores(bundle, X_q, w_lr=w_lr) for X_q in X_per_q]
    res_nc = eval_score_list(eval_items, qids, cids_per_q, aux_per_q, scores, max_per_title=0)
    res_c2 = eval_score_list(eval_items, qids, cids_per_q, aux_per_q, scores, max_per_title=2)
    return res_nc, res_c2


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 2: Train Drop-in Compatible Lean Regularized LTR v2")
    parser.add_argument("--eval_path", default="/content/drive/MyDrive/llm2026-final/Productions20261118/Phase4_train_p3_q2_grpo/Phase4_train_p3_q2_grpo/rag_eval_1200.jsonl")
    parser.add_argument("--features_path", default="/content/drive/MyDrive/llm2026-final/Productions20261118/Phase4_train_p3_q2_grpo/Phase4_train_p3_q2_grpo/p3_e2e_results/features_p3/ltr_features_phase2b_grpo_10.jsonl.gz")
    parser.add_argument("--natural_eval_path", default="/content/drive/MyDrive/llm2026-final/Productions20261118/Phase7_Next_Steps/natural_qa_matched_v1/eval_natural_core.jsonl")
    parser.add_argument("--natural_features_path", default="/content/drive/MyDrive/llm2026-final/Productions20261118/Phase7_Next_Steps/features_natural_core/ltr_features_phase2b_grpo_10.jsonl.gz")
    parser.add_argument("--extra_p2_features_gz", default="", help="Comma-separated sibling feature dumps to augment train folds with extra Pass-2 active examples")
    parser.add_argument("--old_bundle_path", default="/content/drive/MyDrive/llm2026-final/Productions20261118/Phase5_HF_Upload/phase3_ltr_bundle.pkl")
    parser.add_argument("--out_dir", default="lean_ltr_v2_out")
    parser.add_argument("--ruri_weights", default="0.55,0.60,0.65")
    parser.add_argument("--mask_features", default="text_len_log", help="Comma-separated features in PHASE5_30_FEATURE_NAMES to neutralize")
    parser.add_argument("--lr_c", type=float, default=0.05)
    parser.add_argument("--hgb_max_iter", type=int, default=120)
    parser.add_argument("--hgb_max_depth", type=int, default=3)
    parser.add_argument("--hgb_max_leaf_nodes", type=int, default=7)
    parser.add_argument("--hgb_min_samples_leaf", type=int, default=100)
    parser.add_argument("--hgb_l2_reg", type=float, default=10.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--self_test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        run_self_test()
        return

    def _load_eval_items(p: str) -> List[Dict[str, Any]]:
        items: List[Dict[str, Any]] = []
        with open(p, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    o = json.loads(line)
                    items.append({
                        "q_id": o["q_id"],
                        "q_type": o["q_type"],
                        "supporting_chunk_ids": o["supporting_chunk_ids"],
                        "primary_chunk_id": o["primary_chunk_id"],
                    })
        return items

    eval_items = _load_eval_items(args.eval_path)
    rows_by_qid = load_features_by_qid(args.features_path)

    nat_eval_items: List[Dict[str, Any]] = []
    nat_rows_by_qid: Dict[str, List[Dict[str, Any]]] = {}
    nat_qids: set = set()
    if (
        args.natural_eval_path and os.path.isfile(args.natural_eval_path)
        and args.natural_features_path and os.path.isfile(args.natural_features_path)
    ):
        nat_eval_items = _load_eval_items(args.natural_eval_path)
        nat_rows_by_qid = load_features_by_qid(args.natural_features_path)
        nat_qids = {it["q_id"] for it in nat_eval_items}
        print(
            f"[LeanLTR] Axis A (Holdout Natural QA): {len(nat_eval_items)} items, "
            f"{sum(len(v) for v in nat_rows_by_qid.values()):,} rows.",
            flush=True,
        )

    extra_p2_sets: List[Dict[str, List[Dict[str, Any]]]] = []
    for ep in [p.strip() for p in args.extra_p2_features_gz.split(",") if p.strip()]:
        if os.path.abspath(ep) == os.path.abspath(args.natural_features_path):
            print(f"[LeanLTR] Skipping natural holdout path from training augmentation: {ep}", flush=True)
            continue
        if os.path.isfile(ep):
            loaded = {k: v for k, v in load_features_by_qid(ep).items() if k not in nat_qids}
            extra_p2_sets.append(loaded)
            print(f"[LeanLTR] Loaded extra Pass-2 augmentation source: {ep} ({len(loaded)} qids)", flush=True)

    print(f"[LeanLTR] Axis B (Synthetic 1200): {len(eval_items)} eval items, {sum(len(v) for v in rows_by_qid.values()):,} feature rows.", flush=True)

    old_b = load_old_30feat_bundle(args.old_bundle_path)
    if old_b is not None:
        old_nc, old_c2 = eval_bundle_on_set(old_b, eval_items, rows_by_qid, ruri_weight=0.55, w_lr=0.45)
        print(f"[Old Phase5 Bundle | Axis B 1200] K=5/7 nocap={old_nc['effective_k5_7']} | cap2={old_c2['effective_k5_7']}", flush=True)
        print(f"[Old Phase5 Bundle | Axis B 1200] K=5/8 nocap={old_nc['effective_k5_8']} | cap2={old_c2['effective_k5_8']}", flush=True)
        if nat_eval_items:
            nat_old_nc, nat_old_c2 = eval_bundle_on_set(old_b, nat_eval_items, nat_rows_by_qid, ruri_weight=0.55, w_lr=0.45)
            print(f"[Old Phase5 Bundle | Axis A Nat ] K=5/7 nocap={nat_old_nc['effective_k5_7']} | cap2={nat_old_c2['effective_k5_7']}", flush=True)
            print(f"[Old Phase5 Bundle | Axis A Nat ] K=5/8 nocap={nat_old_nc['effective_k5_8']} | cap2={nat_old_c2['effective_k5_8']}", flush=True)

    weights = [float(x.strip()) for x in args.ruri_weights.split(",") if x.strip()]
    os.makedirs(args.out_dir, exist_ok=True)
    sweep_results = []
    best_res: Optional[Dict[str, Any]] = None
    best_obj = -1.0

    for w in weights:
        sub_dir = os.path.join(args.out_dir, f"sweep_ruri_{int(round(w * 100))}")
        res = run_train_lean_ltr(eval_items, rows_by_qid, extra_p2_sets, sub_dir, ruri_weight=w, args=args)
        b_obj = res.pop("_bundle_obj")
        mb = res["oof_nocap"]["effective_k5_7"]
        obj = 0.60 * mb["ov_both"] + 0.25 * mb["ov_prim"] + 0.15 * mb["bs_both"]

        if nat_eval_items:
            nat_nc, nat_c2 = eval_bundle_on_set(b_obj, nat_eval_items, nat_rows_by_qid, ruri_weight=w)
            res["natural_holdout_nocap"] = nat_nc
            res["natural_holdout_cap2"] = nat_c2
            ma = nat_nc["effective_k5_7"]
            obj = 0.50 * obj + 0.50 * (0.70 * ma["ov_both"] + 0.30 * ma["ov_prim"])
            # Update per-sweep phase3_summary.json with Axis A results
            with open(os.path.join(sub_dir, "phase3_summary.json"), "w", encoding="utf-8") as sf:
                json.dump(res, sf, ensure_ascii=False, indent=2)

        res["obj"] = round(obj, 5)
        sweep_results.append(res)
        nat_str = f" | AxisA Nat nocap={res['natural_holdout_nocap']['effective_k5_7']}" if nat_eval_items else ""
        print(
            f"[Sweep ruri={w:.2f}] lr={res['best_blend_weights']['lr']:.2f} "
            f"| AxisB 1200 K=5/7 nocap={mb} | cap2={res['oof_cap2']['effective_k5_7']}{nat_str}",
            flush=True,
        )
        if best_res is None or obj > best_obj + 1e-9:
            best_obj = obj
            best_res = res

    if best_res is not None:
        shutil.copy2(best_res["bundle_path"], os.path.join(args.out_dir, "phase3_ltr_bundle.pkl"))
        with open(os.path.join(args.out_dir, "lean_ltr_v2_summary.json"), "w", encoding="utf-8") as f:
            json.dump({"best": best_res, "sweep": sweep_results}, f, ensure_ascii=False, indent=2)
        print(
            f"\n[Done] Best ruri_weight={best_res['ruri_weight']:.2f} "
            f"(blend lr={best_res['best_blend_weights']['lr']:.2f}) saved to {os.path.join(args.out_dir, 'phase3_ltr_bundle.pkl')}",
            flush=True,
        )


if __name__ == "__main__":
    main()
