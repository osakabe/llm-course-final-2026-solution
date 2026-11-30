#!/usr/bin/env python3
"""
Phase 3: Dual-Pass (Pass-1 + Pass-2) Learning-to-Rank (LTR) Evaluation & Model Export.

Reads `ltr_features_phase2b_target.jsonl.gz` (numeric-only Pass-1 + Pass-2 features)
and `rag_eval_1200.jsonl`, engineers relative & cross-pass features, evaluates 5-fold
Stratified GroupKFold (by q_id) across LogReg / LightGBM / CatBoost / Ensemble
+ Conditional Slot Allocation (only when pass2_active == 1), and saves:
  - phase3_summary.json (metrics across K=3,5,6,7,8,10,20,100 & top features)
  - phase3_ltr_bundle.pkl (full-data trained LogReg + LightGBM models + scaler + feature list
    for direct inference in Phase 5 rag_baseline.ipynb)

Compliance (Rule 6.2):
  Never prints or logs raw QA text. Must be run by user on Colab for real data.
"""

import argparse
from collections import defaultdict
import gzip
import json
import os
import pickle
import sys
import time
import warnings

import numpy as np

warnings.filterwarnings("ignore", category=UserWarning)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

KS_EVAL = (3, 5, 6, 7, 8, 10, 20, 100)


def z_norm_array(arr):
    arr = np.asarray(arr, dtype=np.float64)
    if arr.size == 0:
        return arr
    std = float(arr.std())
    if std < 1e-9:
        return np.zeros_like(arr)
    return (arr - float(arr.mean())) / std


def build_dual_pass_features(rows_by_qid, ruri_weight=0.55):
    """Build within-query relative & cross-pass interaction features."""
    w_r = float(ruri_weight)
    w_b = 1.0 - w_r
    feature_names = [
        "pass2_active",
        "p1_rrf",
        "p1_rrf_z",
        "p2_rrf",
        "p2_rrf_z",
        "p1_hit_count",
        "p2_hit_count",
        "p1_rerank_ruri_raw",
        "p1_rerank_bge_raw",
        "p1_rb_mean_raw",
        "p1_rerank_ruri_z",
        "p1_rerank_bge_z",
        "p1_rb_mean_z",
        "p1_rb_max_z",
        "p1_rb_min_z",
        "p1_gap_top1",
        "p1_gap_top2",
        "p1_rr",
        "p2_rerank_ruri_raw",
        "p2_rerank_bge_raw",
        "p2_rb_mean_raw",
        "p2_rerank_ruri_z",
        "p2_rerank_bge_z",
        "p2_rb_mean_z",
        "p2_rb_max_z",
        "p2_gap_top1",
        "p2_rr",
        "max_p1_p2_rb",
        "max_p1_p2_rb_raw",
        "mean_p1_p2_rb",
        "p2_minus_p1_rb",
        "is_pass2_specialist",
        "within_title_rank",
        "same_title_count",
        "q1_tok_overlap",
        "q2_tok_overlap",
        "max_q_tok_overlap",
        "title_in_q1",
        "title_in_q2",
        "title_in_p1_top2_text",
        "entity_jaccard_p1_top1",
        "text_len_log",
    ]

    qids, qtypes, cids_per_q, X_per_q, y_supp_per_q, y_prim_per_q = [], [], [], [], [], []
    aux_per_q = []

    for qid, rows in rows_by_qid.items():
        if not rows:
            continue
        n = len(rows)
        qtypes.append(rows[0]["q_type"])
        qids.append(qid)
        cids_per_q.append(np.array([int(r["chunk_id"]) for r in rows], dtype=np.int64))
        y_supp_per_q.append(np.array([int(r["label_supporting"]) for r in rows], dtype=np.int32))
        y_prim_per_q.append(np.array([int(r["label_primary"]) for r in rows], dtype=np.int32))

        p2_act = np.array([float(r["pass2_active"]) for r in rows], dtype=np.float64)
        p1_rrf = np.array([float(r["p1_rrf"]) for r in rows], dtype=np.float64)
        p2_rrf = np.array([float(r["p2_rrf"]) for r in rows], dtype=np.float64)
        p1_rrf_z = z_norm_array(p1_rrf)
        p2_rrf_z = z_norm_array(p2_rrf) if p2_act[0] > 0.5 else np.zeros(n, dtype=np.float64)

        p1_hits = np.array([float(r["p1_hit_count"]) for r in rows], dtype=np.float64)
        p2_hits = np.array([float(r["p2_hit_count"]) for r in rows], dtype=np.float64)

        p1_rraw = np.clip(np.array([float(r.get("p1_rerank_ruri_raw", -15.0)) for r in rows], dtype=np.float64), -15.0, 20.0)
        p1_braw = np.clip(np.array([float(r.get("p1_rerank_bge_raw", -15.0)) for r in rows], dtype=np.float64), -15.0, 20.0)
        p1_rb_raw = w_r * p1_rraw + w_b * p1_braw

        p1_rz = np.array([float(r["p1_rerank_ruri_z"]) for r in rows], dtype=np.float64)
        p1_bz = np.array([float(r["p1_rerank_bge_z"]) for r in rows], dtype=np.float64)
        p1_rb = w_r * p1_rz + w_b * p1_bz
        p1_max = np.maximum(p1_rz, p1_bz)
        p1_min = np.minimum(p1_rz, p1_bz)

        s_p1 = np.sort(p1_rb)[::-1]
        t1_p1 = s_p1[0] if n >= 1 else 0.0
        t2_p1 = s_p1[1] if n >= 2 else t1_p1
        p1_gap1 = p1_rb - t1_p1
        p1_gap2 = p1_rb - t2_p1
        p1_rr = 1.0 / (np.argsort(np.argsort(-p1_rb)) + 1.0)

        p2_rraw_orig = np.array([float(r.get("p2_rerank_ruri_raw", -99.0)) for r in rows], dtype=np.float64)
        p2_rraw = np.clip(p2_rraw_orig, -15.0, 20.0)
        p2_braw = np.clip(np.array([float(r.get("p2_rerank_bge_raw", -15.0)) for r in rows], dtype=np.float64), -15.0, 20.0)
        p2_rb_raw = w_r * p2_rraw + w_b * p2_braw

        p2_rz = np.array([float(r["p2_rerank_ruri_z"]) for r in rows], dtype=np.float64)
        p2_bz = np.array([float(r["p2_rerank_bge_z"]) for r in rows], dtype=np.float64)
        p2_rb = w_r * p2_rz + w_b * p2_bz
        p2_max = np.maximum(p2_rz, p2_bz)

        if p2_act[0] > 0.5:
            s_p2 = np.sort(p2_rb)[::-1]
            t1_p2 = s_p2[0] if n >= 1 else 0.0
            p2_gap1 = p2_rb - t1_p2
            p2_rr = 1.0 / (np.argsort(np.argsort(-p2_rb)) + 1.0)
            max_rb = np.maximum(p1_rb, p2_rb)
            max_rb_raw = np.maximum(p1_rb_raw, p2_rb_raw)
            mean_rb = 0.5 * (p1_rb + p2_rb)
            p2_minus_p1 = p2_rb - p1_rb
            is_p2_spec = ((p2_rb > 0.5) & (p1_rb < 0.0)).astype(np.float64)
            valid_p2_raw = p2_rraw_orig[p2_rraw_orig > -50.0]
            p2_max_ruri_raw = float(np.max(valid_p2_raw)) if valid_p2_raw.size > 0 else -99.0
        else:
            # When Pass-2 is skipped (NONE), mirror Pass-1 so features stay well-calibrated
            p2_rraw = p1_rraw.copy()
            p2_braw = p1_braw.copy()
            p2_rb_raw = p1_rb_raw.copy()
            p2_rz = p1_rz.copy()
            p2_bz = p1_bz.copy()
            p2_rb = p1_rb.copy()
            p2_max = p1_max.copy()
            p2_gap1 = p1_gap1.copy()
            p2_rr = p1_rr.copy()
            max_rb = p1_rb.copy()
            max_rb_raw = p1_rb_raw.copy()
            mean_rb = p1_rb.copy()
            p2_minus_p1 = np.zeros(n, dtype=np.float64)
            is_p2_spec = np.zeros(n, dtype=np.float64)
            p2_max_ruri_raw = -99.0

        w_title_rank = np.array([float(r.get("within_title_rank", 0.0)) for r in rows], dtype=np.float64)
        same_t_cnt = np.array([float(r.get("same_title_count", 1.0)) for r in rows], dtype=np.float64)
        q1_ov = np.array([float(r["q1_tok_overlap"]) for r in rows], dtype=np.float64)
        q2_ov = np.array([float(r["q2_tok_overlap"]) for r in rows], dtype=np.float64)
        max_ov = np.maximum(q1_ov, q2_ov)
        t_in_q1 = np.array([float(r["title_in_q1"]) for r in rows], dtype=np.float64)
        t_in_q2 = np.array([float(r.get("title_in_q2", 0.0)) for r in rows], dtype=np.float64)
        t_in_p1_top2 = np.array([float(r.get("title_in_p1_top2_text", 0.0)) for r in rows], dtype=np.float64)
        ent_jacc = np.array([float(r.get("entity_jaccard_p1_top1", 0.0)) for r in rows], dtype=np.float64)
        tlen_log = np.log1p(np.maximum(0.0, np.array([float(r["text_len"]) for r in rows], dtype=np.float64)))
        title_ids = np.array([int(r.get("title_group_id", -1 - idx)) for idx, r in enumerate(rows)], dtype=np.int64)

        X_q = np.column_stack([
            p2_act, p1_rrf, p1_rrf_z, p2_rrf, p2_rrf_z,
            p1_hits, p2_hits,
            p1_rraw, p1_braw, p1_rb_raw,
            p1_rz, p1_bz, p1_rb, p1_max, p1_min, p1_gap1, p1_gap2, p1_rr,
            p2_rraw, p2_braw, p2_rb_raw,
            p2_rz, p2_bz, p2_rb, p2_max, p2_gap1, p2_rr,
            max_rb, max_rb_raw, mean_rb, p2_minus_p1, is_p2_spec,
            w_title_rank, same_t_cnt,
            q1_ov, q2_ov, max_ov, t_in_q1, t_in_q2, t_in_p1_top2, ent_jacc, tlen_log,
        ])
        X_per_q.append(X_q)
        aux_per_q.append({
            "pass2_active": bool(p2_act[0] > 0.5),
            "p1_rb": p1_rb,
            "p2_rb": p2_rb,
            "max_rb": max_rb,
            "title_ids": title_ids,
            "p2_max_ruri_raw": p2_max_ruri_raw,
            "p1_top1_gap": float(t1_p1 - t2_p1),
        })

    return qids, qtypes, cids_per_q, X_per_q, y_supp_per_q, y_prim_per_q, aux_per_q, feature_names


def conditional_slot_rank_v2(
    cids,
    ltr_score,
    aux,
    h1_slots=3,
    h2_slots=3,
    max_per_title=2,
    adaptive_p2_thresh=None,
):
    """
    Rank candidates with optional per-title cap (title_cap2) and adaptive Pass-2 slots.
    When pass2_active is False (NONE), rank by ltr_score with per-title cap.
    When pass2_active is True, ensure top h1_slots from Pass-1-aligned LTR and
    top eff_h2_slots from Pass-2-aligned LTR are both represented (respecting max_per_title),
    then fill by ltr_score. Remaining title-capped items are appended at the tail.
    """
    n = len(cids)
    title_ids = aux.get("title_ids")
    if title_ids is None:
        title_ids = np.arange(-1, -n - 1, -1, dtype=np.int64)

    def _can_pick(j, title_cnt):
        if max_per_title is None or max_per_title <= 0:
            return True
        tid = int(title_ids[j])
        if tid < 0:
            return True
        return title_cnt[tid] < max_per_title

    def _mark_picked(j, selected_idx, seen, title_cnt):
        selected_idx.append(j)
        seen.add(j)
        tid = int(title_ids[j])
        if tid >= 0:
            title_cnt[tid] += 1

    selected_idx = []
    seen = set()
    title_cnt = defaultdict(int)

    if not aux["pass2_active"]:
        for j in np.argsort(-ltr_score):
            j = int(j)
            if j not in seen and _can_pick(j, title_cnt):
                _mark_picked(j, selected_idx, seen, title_cnt)
        for j in np.argsort(-ltr_score):
            j = int(j)
            if j not in seen:
                selected_idx.append(j)
                seen.add(j)
        return [int(cids[j]) for j in selected_idx]

    eff_h2 = h2_slots
    if adaptive_p2_thresh is not None:
        p2_max_raw = aux.get("p2_max_ruri_raw", -99.0)
        if p2_max_raw > -50.0 and p2_max_raw < adaptive_p2_thresh:
            eff_h2 = max(1, h2_slots - 2)

    s1_blend = 0.65 * z_norm_array(ltr_score) + 0.35 * z_norm_array(aux["p1_rb"])
    s2_blend = 0.65 * z_norm_array(ltr_score) + 0.35 * z_norm_array(aux["p2_rb"])

    p1_picked = 0
    for j in np.argsort(-s1_blend):
        if p1_picked >= h1_slots:
            break
        j = int(j)
        if j not in seen and _can_pick(j, title_cnt):
            _mark_picked(j, selected_idx, seen, title_cnt)
            p1_picked += 1

    p2_picked = 0
    for j in np.argsort(-s2_blend):
        if p2_picked >= eff_h2:
            break
        j = int(j)
        if j not in seen and _can_pick(j, title_cnt):
            _mark_picked(j, selected_idx, seen, title_cnt)
            p2_picked += 1

    for j in np.argsort(-ltr_score):
        j = int(j)
        if j not in seen and _can_pick(j, title_cnt):
            _mark_picked(j, selected_idx, seen, title_cnt)

    for j in np.argsort(-ltr_score):
        j = int(j)
        if j not in seen:
            selected_idx.append(j)
            seen.add(j)

    return [int(cids[j]) for j in selected_idx]


def conditional_slot_rank(cids, ltr_score, aux, h1_slots=3, h2_slots=3, max_per_title=2, adaptive_p2_thresh=None):
    return conditional_slot_rank_v2(
        cids, ltr_score, aux, h1_slots=h1_slots, h2_slots=h2_slots,
        max_per_title=max_per_title, adaptive_p2_thresh=adaptive_p2_thresh,
    )


def make_stratified_group_folds(qtypes, n_splits=5, seed=42):
    rng = np.random.RandomState(seed)
    folds = np.zeros(len(qtypes), dtype=np.int32)
    by_type = defaultdict(list)
    for idx, qt in enumerate(qtypes):
        by_type[qt].append(idx)
    for qt in sorted(by_type):
        idxs = list(by_type[qt])
        rng.shuffle(idxs)
        for i, q_idx in enumerate(idxs):
            folds[q_idx] = i % n_splits
    return folds


def evaluate_predictions(eval_items, predictions_by_method, ks=KS_EVAL):
    out = {}
    groups = sorted({it["q_type"] for it in eval_items})
    group_map = {"overall": eval_items}
    for g in groups:
        group_map[g] = [it for it in eval_items if it["q_type"] == g]
    group_map["all_2hop"] = [it for it in eval_items if len(it["supporting_chunk_ids"]) >= 2]

    for method, pred_map in predictions_by_method.items():
        method_res = {}
        for gname, items in group_map.items():
            if not items:
                continue
            stats = {"n": len(items)}
            for k in ks:
                both_hits = any_hits = primary_hits = 0
                for it in items:
                    preds = pred_map.get(it["q_id"], [])[:k]
                    pset = set(preds)
                    supp = set(it["supporting_chunk_ids"])
                    prim = int(it["primary_chunk_id"])
                    if supp and supp.issubset(pset):
                        both_hits += 1
                    if supp & pset:
                        any_hits += 1
                    if prim in pset:
                        primary_hits += 1
                n = len(items)
                stats[f"both@{k}"] = round(both_hits / n, 4)
                stats[f"any@{k}"] = round(any_hits / n, 4)
                stats[f"primary@{k}"] = round(primary_hits / n, 4)
            method_res[gname] = stats
        out[method] = method_res
    return out


def score_ltr_bundle(bundle, X_q):
    """Score candidates for a single query using a saved phase3_ltr_bundle.pkl."""
    X_qs = bundle["scaler"].transform(X_q)
    s_lr = (
        0.70 * z_norm_array(bundle["lr_supp"].predict_proba(X_qs)[:, 1])
        + 0.30 * z_norm_array(bundle["lr_prim"].predict_proba(X_qs)[:, 1])
    )
    s_gb = (
        0.70 * z_norm_array(bundle["gb_supp"].predict_proba(X_q)[:, 1])
        + 0.30 * z_norm_array(bundle["gb_prim"].predict_proba(X_q)[:, 1])
    )

    ew = bundle.get("ensemble_weights")
    lgb_ranker = bundle.get("lgb_ranker")
    cb_ranker = bundle.get("cb_ranker")

    if ew is not None:
        total = float(ew.get("lr", 0.45)) * s_lr + float(ew.get("gb", 0.55)) * s_gb
        if lgb_ranker is not None and float(ew.get("lgb_ranker", 0.0)) > 0.0:
            total = total + float(ew["lgb_ranker"]) * z_norm_array(lgb_ranker.predict(X_q))
        if cb_ranker is not None and float(ew.get("cb_ranker", 0.0)) > 0.0:
            total = total + float(ew["cb_ranker"]) * z_norm_array(cb_ranker.predict(X_q))
        return total

    scores = [s_lr, s_gb]
    weights = [0.25, 0.35]
    if lgb_ranker is not None:
        scores.append(z_norm_array(lgb_ranker.predict(X_q)))
        weights.append(0.25)
    if cb_ranker is not None:
        scores.append(z_norm_array(cb_ranker.predict(X_q)))
        weights.append(0.15)
    if len(scores) == 2:
        return 0.45 * s_lr + 0.55 * s_gb
    w_sum = sum(weights)
    return sum((w / w_sum) * s for w, s in zip(weights, scores))


def search_best_blend_weights(eval_items, qids, cids_per_q, aux_per_q, s_lr_list, s_gb_list, s_rk_list=None):
    """Grid-search optimal (w_lr, w_gb, w_rk) on 5-fold OOF predictions under slot_nocap."""
    item_by_qid = {it["q_id"]: it for it in eval_items}
    supp_sets = [set(item_by_qid[q]["supporting_chunk_ids"]) for q in qids]
    is_bs = [item_by_qid[q]["q_type"] == "bridge_strict" for q in qids]
    n_q = len(qids)
    n_bs = max(1, sum(is_bs))

    grid = []
    if s_rk_list is not None:
        for i in range(11):
            for j in range(11 - i):
                k = 10 - i - j
                grid.append((round(i * 0.1, 2), round(j * 0.1, 2), round(k * 0.1, 2)))
    else:
        for i in range(11):
            grid.append((round(i * 0.1, 2), round((10 - i) * 0.1, 2), 0.0))

    best_obj = -1.0
    best_w = (0.45, 0.55, 0.0)
    best_stats = {}

    for w_lr, w_gb, w_rk in grid:
        b5 = b7 = bs7 = 0
        for idx in range(n_q):
            s = w_lr * s_lr_list[idx] + w_gb * s_gb_list[idx]
            if s_rk_list is not None and w_rk > 0.0:
                s = s + w_rk * s_rk_list[idx]
            ranked = conditional_slot_rank_v2(
                cids_per_q[idx], s, aux_per_q[idx],
                h1_slots=3, h2_slots=3, max_per_title=0, adaptive_p2_thresh=None,
            )
            supp = supp_sets[idx]
            if supp.issubset(set(ranked[:5])):
                b5 += 1
            if supp.issubset(set(ranked[:7])):
                b7 += 1
                if is_bs[idx]:
                    bs7 += 1
        ov5 = b5 / n_q
        ov7 = b7 / n_q
        bs7_r = bs7 / n_bs
        obj = 0.55 * ov7 + 0.25 * ov5 + 0.20 * bs7_r
        if obj > best_obj + 1e-9:
            best_obj = obj
            best_w = (w_lr, w_gb, w_rk)
            best_stats = {"ov_both@5": round(ov5, 4), "ov_both@7": round(ov7, 4), "bs_both@7": round(bs7_r, 4), "obj": round(obj, 5)}

    return best_w, best_stats


def run_phase3(eval_items, rows_by_qid, out_dir, ruri_weight=0.55):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    os.makedirs(out_dir, exist_ok=True)
    t0 = time.time()

    qids, qtypes, cids_per_q, X_per_q, y_supp, y_prim, aux_per_q, feat_names = build_dual_pass_features(
        rows_by_qid, ruri_weight=ruri_weight
    )
    n_q = len(qids)
    folds = make_stratified_group_folds(qtypes, n_splits=5, seed=42)

    use_lgb = False
    try:
        import lightgbm as lgb
        use_lgb = True
    except ImportError:
        from sklearn.ensemble import HistGradientBoostingClassifier

    use_cb = False  # Excluded from P0 ensemble due to lower CV & extra runtime dependency

    lr_s_oof, lr_p_oof = [None] * n_q, [None] * n_q
    gb_s_oof, gb_p_oof = [None] * n_q, [None] * n_q
    lgb_rk_oof = [None] * n_q if use_lgb else None
    cb_rk_oof = [None] * n_q if use_cb else None
    lr_coefs, gb_imps = [], []

    for f in range(5):
        tr = [i for i in range(n_q) if folds[i] != f]
        va = [i for i in range(n_q) if folds[i] == f]
        X_tr = np.vstack([X_per_q[i] for i in tr])
        ys_tr = np.concatenate([y_supp[i] for i in tr])
        yp_tr = np.concatenate([y_prim[i] for i in tr])
        y_rel_tr = ys_tr + yp_tr
        grp_tr = [len(X_per_q[i]) for i in tr]

        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr)
        clf_s = LogisticRegression(C=0.2, max_iter=500, class_weight="balanced", random_state=42 + f).fit(X_tr_s, ys_tr)
        clf_p = LogisticRegression(C=0.2, max_iter=500, class_weight="balanced", random_state=142 + f).fit(X_tr_s, yp_tr)
        lr_coefs.append(np.abs(clf_s.coef_[0]))

        if use_lgb:
            gb_s = lgb.LGBMClassifier(
                n_estimators=220, learning_rate=0.035, num_leaves=15, min_child_samples=40,
                subsample=0.8, colsample_bytree=0.8, reg_alpha=1.0, reg_lambda=5.0, random_state=42 + f, verbose=-1
            ).fit(X_tr, ys_tr)
            gb_p = lgb.LGBMClassifier(
                n_estimators=220, learning_rate=0.035, num_leaves=15, min_child_samples=40,
                subsample=0.8, colsample_bytree=0.8, reg_alpha=1.0, reg_lambda=5.0, random_state=142 + f, verbose=-1
            ).fit(X_tr, yp_tr)
            gb_imps.append(gb_s.feature_importances_)

            lgb_rk = lgb.LGBMRanker(
                objective="lambdarank",
                n_estimators=260, learning_rate=0.035, num_leaves=15, min_child_samples=40,
                subsample=0.8, colsample_bytree=0.8, reg_alpha=1.0, reg_lambda=5.0,
                label_gain=[0, 1, 3], random_state=242 + f, verbose=-1
            ).fit(X_tr, y_rel_tr, group=grp_tr)
        else:
            gb_s = HistGradientBoostingClassifier(
                max_iter=180, learning_rate=0.04, max_leaf_nodes=15, min_samples_leaf=40, l2_regularization=5.0, random_state=42 + f
            ).fit(X_tr, ys_tr)
            gb_p = HistGradientBoostingClassifier(
                max_iter=180, learning_rate=0.04, max_leaf_nodes=15, min_samples_leaf=40, l2_regularization=5.0, random_state=142 + f
            ).fit(X_tr, yp_tr)
            gb_imps.append(np.ones(X_tr.shape[1]))

        if use_cb:
            gid_tr = np.concatenate([np.full(len(X_per_q[i]), i, dtype=np.int32) for i in tr])
            tr_pool = Pool(data=X_tr, label=y_rel_tr, group_id=gid_tr)
            cb_rk = CatBoostRanker(
                loss_function="YetiRank",
                iterations=350, learning_rate=0.04, depth=5, l2_leaf_reg=5.0,
                random_seed=342 + f, verbose=0,
            )
            cb_rk.fit(tr_pool)

        for i in va:
            X_va_s = scaler.transform(X_per_q[i])
            lr_s_oof[i] = clf_s.predict_proba(X_va_s)[:, 1]
            lr_p_oof[i] = clf_p.predict_proba(X_va_s)[:, 1]
            gb_s_oof[i] = gb_s.predict_proba(X_per_q[i])[:, 1]
            gb_p_oof[i] = gb_p.predict_proba(X_per_q[i])[:, 1]
            if use_lgb:
                lgb_rk_oof[i] = lgb_rk.predict(X_per_q[i])
            if use_cb:
                cb_rk_oof[i] = cb_rk.predict(X_per_q[i])

    gb_tag = "lgbm" if use_lgb else "hgbdt"
    predictions = {
        "1_baseline_dual_max_z": {},
        "2_ltr_logreg": {},
        f"3_ltr_{gb_tag}": {},
    }
    if use_lgb:
        predictions["4_ltr_lgb_ranker"] = {}
    predictions["5_ltr_ens_cls+slot_nocap"] = {}
    predictions["6_ltr_ens_tuned+slot_nocap"] = {}
    predictions["7_ltr_ens_tuned+adap_nocap"] = {}

    s_lr_list, s_gb_list = [], []
    s_rk_list = [] if use_lgb else None
    for i in range(n_q):
        s_lr_list.append(0.70 * z_norm_array(lr_s_oof[i]) + 0.30 * z_norm_array(lr_p_oof[i]))
        s_gb_list.append(0.70 * z_norm_array(gb_s_oof[i]) + 0.30 * z_norm_array(gb_p_oof[i]))
        if use_lgb:
            s_rk_list.append(z_norm_array(lgb_rk_oof[i]))

    best_w, best_w_stats = search_best_blend_weights(
        eval_items, qids, cids_per_q, aux_per_q, s_lr_list, s_gb_list, s_rk_list
    )
    w_lr, w_gb, w_rk = best_w
    print(f"[Phase3] Tuned OOF blend weights (lr, gb, lgb_ranker) = {best_w} -> {best_w_stats}", flush=True)

    for i, qid in enumerate(qids):
        cids = cids_per_q[i]
        aux = aux_per_q[i]

        s_base = aux["max_rb"] + 0.15 * 0.5 * (aux["p1_rb"] + aux["p2_rb"])
        s_lr = s_lr_list[i]
        s_gb = s_gb_list[i]
        s_ens_cls = 0.45 * s_lr + 0.55 * s_gb
        s_tuned = w_lr * s_lr + w_gb * s_gb + (w_rk * s_rk_list[i] if use_lgb and w_rk > 0.0 else 0.0)

        predictions["1_baseline_dual_max_z"][qid] = [int(cids[j]) for j in np.argsort(-s_base)]
        predictions["2_ltr_logreg"][qid] = [int(cids[j]) for j in np.argsort(-s_lr)]
        predictions[f"3_ltr_{gb_tag}"][qid] = [int(cids[j]) for j in np.argsort(-s_gb)]
        if use_lgb:
            predictions["4_ltr_lgb_ranker"][qid] = [int(cids[j]) for j in np.argsort(-s_rk_list[i])]
        predictions["5_ltr_ens_cls+slot_nocap"][qid] = conditional_slot_rank_v2(
            cids, s_ens_cls, aux, h1_slots=3, h2_slots=3, max_per_title=0, adaptive_p2_thresh=None
        )
        predictions["6_ltr_ens_tuned+slot_nocap"][qid] = conditional_slot_rank_v2(
            cids, s_tuned, aux, h1_slots=3, h2_slots=3, max_per_title=0, adaptive_p2_thresh=None
        )
        predictions["7_ltr_ens_tuned+adap_nocap"][qid] = conditional_slot_rank_v2(
            cids, s_tuned, aux, h1_slots=3, h2_slots=3, max_per_title=0, adaptive_p2_thresh=0.05
        )

    metrics = evaluate_predictions(eval_items, predictions, ks=KS_EVAL)

    # Fit final full-data models and export bundle for Phase 5 production integration
    X_all = np.vstack(X_per_q)
    ys_all = np.concatenate(y_supp)
    yp_all = np.concatenate(y_prim)
    y_rel_all = ys_all + yp_all
    grp_all = [len(X_per_q[i]) for i in range(n_q)]

    full_scaler = StandardScaler().fit(X_all)
    X_all_s = full_scaler.transform(X_all)
    full_lr_s = LogisticRegression(C=0.2, max_iter=500, class_weight="balanced", random_state=42).fit(X_all_s, ys_all)
    full_lr_p = LogisticRegression(C=0.2, max_iter=500, class_weight="balanced", random_state=142).fit(X_all_s, yp_all)

    full_lgb_rk = None
    full_cb_rk = None
    if use_lgb:
        full_gb_s = lgb.LGBMClassifier(
            n_estimators=220, learning_rate=0.035, num_leaves=15, min_child_samples=40,
            subsample=0.8, colsample_bytree=0.8, reg_alpha=1.0, reg_lambda=5.0, random_state=42, verbose=-1
        ).fit(X_all, ys_all)
        full_gb_p = lgb.LGBMClassifier(
            n_estimators=220, learning_rate=0.035, num_leaves=15, min_child_samples=40,
            subsample=0.8, colsample_bytree=0.8, reg_alpha=1.0, reg_lambda=5.0, random_state=142, verbose=-1
        ).fit(X_all, yp_all)
        full_lgb_rk = lgb.LGBMRanker(
            objective="lambdarank",
            n_estimators=260, learning_rate=0.035, num_leaves=15, min_child_samples=40,
            subsample=0.8, colsample_bytree=0.8, reg_alpha=1.0, reg_lambda=5.0,
            label_gain=[0, 1, 3], random_state=242, verbose=-1
        ).fit(X_all, y_rel_all, group=grp_all)
    else:
        full_gb_s = HistGradientBoostingClassifier(
            max_iter=180, learning_rate=0.04, max_leaf_nodes=15, min_samples_leaf=40, l2_regularization=5.0, random_state=42
        ).fit(X_all, ys_all)
        full_gb_p = HistGradientBoostingClassifier(
            max_iter=180, learning_rate=0.04, max_leaf_nodes=15, min_samples_leaf=40, l2_regularization=5.0, random_state=142
        ).fit(X_all, yp_all)

    if use_cb:
        gid_all = np.concatenate([np.full(len(X_per_q[i]), i, dtype=np.int32) for i in range(n_q)])
        full_cb_rk = CatBoostRanker(
            loss_function="YetiRank",
            iterations=350, learning_rate=0.04, depth=5, l2_leaf_reg=5.0,
            random_seed=342, verbose=0,
        )
        full_cb_rk.fit(Pool(data=X_all, label=y_rel_all, group_id=gid_all))

    bundle_path = os.path.join(out_dir, "phase3_ltr_bundle.pkl")
    with open(bundle_path, "wb") as pf:
        pickle.dump({
            "feature_names": feat_names,
            "scaler": full_scaler,
            "lr_supp": full_lr_s,
            "lr_prim": full_lr_p,
            "gb_supp": full_gb_s,
            "gb_prim": full_gb_p,
            "lgb_ranker": full_lgb_rk,
            "cb_ranker": None,
            "gb_backend": gb_tag,
            "ensemble_weights": {
                "lr": float(w_lr),
                "gb": float(w_gb),
                "lgb_ranker": float(w_rk),
                "cb_ranker": 0.0,
            },
            "slot_config": {
                "h1_slots": 3,
                "h2_slots": 3,
                "max_per_title": 0,
                "adaptive_p2_thresh": None,
                "ruri_weight": round(float(ruri_weight), 4),
            },
        }, pf)

    mean_lr_imp = np.mean(lr_coefs, axis=0)
    mean_gb_imp = np.mean(gb_imps, axis=0)
    top_feats = {
        "logreg": [{"feature": feat_names[idx], "importance": round(float(mean_lr_imp[idx]), 4)} for idx in np.argsort(-mean_lr_imp)[:12]],
        gb_tag: [{"feature": feat_names[idx], "importance": round(float(mean_gb_imp[idx]), 4)} for idx in np.argsort(-mean_gb_imp)[:12]],
    }

    summary = {
        "n_eval": len(eval_items),
        "ruri_weight": round(float(ruri_weight), 4),
        "elapsed_sec": round(time.time() - t0, 2),
        "best_blend_weights": {"lr": float(w_lr), "gb": float(w_gb), "lgb_ranker": float(w_rk)},
        "best_blend_oof_stats": best_w_stats,
        "top_features": top_feats,
        "metrics": metrics,
    }
    summary_path = os.path.join(out_dir, "phase3_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"\n[Done] Phase 3 finished in {summary['elapsed_sec']}s -> {summary_path} & {bundle_path}", flush=True)
    print("\n=== Phase 3 Dual-Pass LTR Comparison: 1hop@5 | 2hop Both@5/@6/@7 | Bridge-Strict@7 | CompCross@7 | Prim@7 ===")
    header = f"{'Method':26s} | {'1hop@5':>6s} | {'2h_b@5':>6s} {'2h_b@6':>6s} {'2h_b@7':>6s} | {'br_st@7':>7s} | {'cmp_c@7':>7s} | {'prim@7':>6s}"
    print(header)
    print("-" * len(header))
    for m, mres in metrics.items():
        s1 = mres.get("single_hop", {})
        h2 = mres.get("all_2hop", {})
        bs = mres.get("bridge_strict", {})
        cc = mres.get("comparison_cross_date", {})
        ov = mres.get("overall", {})
        print(
            f"{m:26s} | {s1.get('both@5', 0):6.4f} | "
            f"{h2.get('both@5', 0):6.4f} {h2.get('both@6', 0):6.4f} {h2.get('both@7', 0):6.4f} | "
            f"{bs.get('both@7', 0):7.4f} | {cc.get('both@7', 0):7.4f} | {ov.get('primary@7', 0):6.4f}"
        )
    return summary


def run_self_test():
    rng = np.random.RandomState(42)
    eval_items = []
    rows_by_qid = defaultdict(list)
    qtypes = ["single_hop", "bridge_strict", "comparison_cross_date"]
    for i in range(30):
        qid = f"q_{i}"
        qt = qtypes[i % 3]
        supp = [100 + i * 10 + 1] if qt == "single_hop" else [100 + i * 10 + 1, 100 + i * 10 + 2]
        prim = supp[-1]
        eval_items.append({"q_id": qid, "q_type": qt, "supporting_chunk_ids": supp, "primary_chunk_id": prim})
        p2_act = 0 if qt == "single_hop" else 1
        for j in range(15):
            cid = 100 + i * 10 + j
            is_s = int(cid in supp)
            is_p = int(cid == prim)
            t_gid = 0 if j < 4 else j  # First 4 share title_group_id=0 to test title_cap2
            rows_by_qid[qid].append({
                "q_id": qid, "q_type": qt, "chunk_id": cid, "title_group_id": t_gid,
                "label_supporting": is_s, "label_primary": is_p,
                "pass2_active": p2_act,
                "p1_rrf": 0.03 * is_s + rng.uniform(0, 0.01),
                "p2_rrf": 0.03 * is_p * p2_act + rng.uniform(0, 0.01),
                "p1_hit_count": 2 * is_s, "p2_hit_count": 2 * is_p * p2_act,
                "p1_rerank_ruri_raw": 2.0 * (is_s and not is_p) + 0.3 * rng.randn(),
                "p1_rerank_bge_raw": 2.0 * (is_s and not is_p) + 0.3 * rng.randn(),
                "p2_rerank_ruri_raw": (3.0 * is_p - 0.5) if p2_act else -99.0,
                "p2_rerank_bge_raw": (3.0 * is_p - 0.5) if p2_act else -99.0,
                "p1_rerank_ruri_z": 1.5 * (is_s and not is_p) + 0.3 * rng.randn(),
                "p1_rerank_bge_z": 1.5 * (is_s and not is_p) + 0.3 * rng.randn(),
                "p2_rerank_ruri_z": (2.0 * is_p - 0.5) if p2_act else -3.0,
                "p2_rerank_bge_z": (2.0 * is_p - 0.5) if p2_act else -3.0,
                "within_title_rank": j if j < 4 else 0,
                "same_title_count": 4 if j < 4 else 1,
                "q1_tok_overlap": 0.3 * is_s, "q2_tok_overlap": 0.4 * is_p * p2_act,
                "title_in_q1": int(is_s and not is_p),
                "title_in_q2": int(is_p and p2_act),
                "title_in_p1_top2_text": int(is_p and p2_act),
                "entity_jaccard_p1_top1": 0.25 if is_s else 0.05,
                "text_len": 350,
            })

    # Verify title_cap2 strictly caps same title_group_id in top-7
    mock_cids = np.array([0, 1, 2, 3, 4, 5, 6, 7])
    mock_scores = np.array([10.0, 9.0, 8.0, 7.0, 6.0, 5.0, 4.0, 3.0])
    mock_aux = {
        "pass2_active": False,
        "p1_rb": mock_scores,
        "p2_rb": mock_scores,
        "title_ids": np.array([1, 1, 1, 1, 2, 3, 4, 5]),
    }
    capped = conditional_slot_rank_v2(mock_cids, mock_scores, mock_aux, max_per_title=2)
    assert capped[:6] == [0, 1, 4, 5, 6, 7], f"Expected title_cap2 on top-6, got {capped[:6]}"

    import tempfile
    with tempfile.TemporaryDirectory() as tmpdir:
        res = run_phase3(eval_items, rows_by_qid, tmpdir)
        bpath = os.path.join(tmpdir, "phase3_ltr_bundle.pkl")
        assert os.path.isfile(bpath)
        assert res["metrics"]["6_ltr_ens_tuned+slot_nocap"]["all_2hop"]["both@7"] >= 0.9
        with open(bpath, "rb") as pf:
            b = pickle.load(pf)
        _, _, _, X_per_q, _, _, _, _ = build_dual_pass_features(rows_by_qid)
        assert score_ltr_bundle(b, X_per_q[0]).shape == (15,)
    print("PHASE3_SELF_TEST_PASSED", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Phase 3: Dual-Pass LTR & Model Export")
    parser.add_argument(
        "--eval_path",
        default="/content/drive/MyDrive/llm2026-final/2. Data Spilit and Benchmark/rag_eval_splits/rag_eval_1200.jsonl",
    )
    parser.add_argument(
        "--features_path",
        default="/content/drive/MyDrive/llm2026-final/4. Multi Query(Phase2b)/phase2b_twopass_eval/eval_1200/ltr_features_phase2b_target.jsonl.gz",
    )
    parser.add_argument(
        "--out_dir",
        default="/content/drive/MyDrive/llm2026-final/5. Dual LTR (Phase3)",
    )
    parser.add_argument(
        "--ruri_weights",
        default="0.55,0.60,0.65,0.70,0.75,0.80",
        help="Comma-separated Ruri weights (vs 1-w for BGE) to sweep and auto-select best.",
    )
    parser.add_argument("--self_test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        run_self_test()
        return

    eval_items = []
    with open(args.eval_path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                o = json.loads(line)
                eval_items.append({
                    "q_id": o["q_id"],
                    "q_type": o["q_type"],
                    "supporting_chunk_ids": o["supporting_chunk_ids"],
                    "primary_chunk_id": o["primary_chunk_id"],
                })
    rows_by_qid = defaultdict(list)
    open_fn = gzip.open if args.features_path.endswith(".gz") else open
    with open_fn(args.features_path, "rt", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                rows_by_qid[r["q_id"]].append(r)

    print(f"[Phase3] Loaded {len(eval_items)} eval items & {sum(len(v) for v in rows_by_qid.values())} feature rows.", flush=True)
    weights = [float(x.strip()) for x in args.ruri_weights.split(",") if x.strip()]
    if len(weights) <= 1:
        w = weights[0] if weights else 0.55
        run_phase3(eval_items, rows_by_qid, args.out_dir, ruri_weight=w)
        return

    import shutil
    os.makedirs(args.out_dir, exist_ok=True)
    sweep_results = []
    best_entry = None
    for w in weights:
        sub_dir = os.path.join(args.out_dir, f"sweep_ruri_{int(round(w * 100))}")
        print(f"\n[Sweep] Running Phase 3 with ruri_weight={w:.2f} (bge_weight={1.0 - w:.2f}) ...", flush=True)
        res = run_phase3(eval_items, rows_by_qid, sub_dir, ruri_weight=w)
        st = res["best_blend_oof_stats"]
        entry = {
            "ruri_weight": round(w, 4),
            "bge_weight": round(1.0 - w, 4),
            "ov_both@5": st["ov_both@5"],
            "ov_both@7": st["ov_both@7"],
            "bs_both@7": st["bs_both@7"],
            "obj": st["obj"],
            "best_blend_weights": res["best_blend_weights"],
            "sub_dir": sub_dir,
        }
        sweep_results.append(entry)
        if best_entry is None or entry["obj"] > best_entry["obj"]:
            best_entry = entry

    print("\n================ Ruri/BGE Weight Sweep ================", flush=True)
    for e in sweep_results:
        mark = " <-- BEST" if e is best_entry else ""
        print(
            f"  ruri={e['ruri_weight']:.2f} bge={e['bge_weight']:.2f} | "
            f"ov@5={e['ov_both@5']:.4f} ov@7={e['ov_both@7']:.4f} bs@7={e['bs_both@7']:.4f} obj={e['obj']:.5f}{mark}",
            flush=True,
        )

    for fname in ("phase3_ltr_bundle.pkl", "phase3_summary.json"):
        src = os.path.join(best_entry["sub_dir"], fname)
        if os.path.isfile(src):
            shutil.copy2(src, os.path.join(args.out_dir, fname))
    with open(os.path.join(args.out_dir, "ruri_weight_sweep.json"), "w", encoding="utf-8") as f:
        json.dump({"best": best_entry, "results": sweep_results}, f, ensure_ascii=False, indent=2)
    print(f"[Sweep] Best ruri_weight={best_entry['ruri_weight']:.2f} copied to {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
