#!/usr/bin/env python3
"""
Phase 9 Step 9B-2b: Pair-LTR v3 + Pair-to-Node Stacking + Adaptive KNIT+SES Selector.

Trains and evaluates on the extracted Step 9B feature cache (`step9b_features_*.pkl`)
under strict article-connected-component 5-fold GroupKFold (zero title leakage):
  1. Pair Model W(c1, c2): LogReg + LightGBM predicting whether (c1, c2) is a true 2-hop pair
     using 3-encoder centered residuals, pure bridge lexical overlap, title mentions, & Ruri Pair-CE.
  2. Pair-to-Node Aggregation + Node LTR v3 (51 features: Phase 5 30 + raw/within_title +
     Qwen3-Emb + 3-emb spread + Pair-to-Node aggregates).
  3. Adaptive KNIT+SES Set Selection (fixed K=5/7, zero penalty for <=2 chunks per article,
     only penalizing 3rd+ chunk from same article, descending s_node order for Answerer v3).
  4. Optional `--eval_e2e`: runs Step 8 Winner `Soup_Ans_v3_07_old_03` via vLLM to verify real E2E EM!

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

from prepare_answerer_v2_step6 import format_answer_prompt  # noqa: E402
from prepare_answerer_v3_step8 import PHASE5_LTR_REV, Q2_REPO  # noqa: E402
from prepare_natural_qa_corpus_match import clean_title  # noqa: E402
from train_lean_ltr_v2 import (  # noqa: E402
    PHASE5_30_FEATURE_NAMES,
    build_phase5_30_features,
    evaluate_predictions,
    predict_bundle_scores,
    slot_rank,
    z_norm_arr,
)
from eval_answerer_v2_dual_axis import generate_answerer_outputs_v2, score_axis_predictions  # noqa: E402


PAIR_FEATURE_NAMES: List[str] = [
    "same_title",
    "p1_rb_c1",
    "p2_rb_c2",
    "p1_ruri_raw_c1",
    "p2_ruri_raw_c2",
    "p1_bge_raw_c1",
    "p2_bge_raw_c2",
    "rescov_ruri",
    "rescov_bge",
    "rescov_qwen",
    "rescov_mean",
    "dspan_ruri",
    "dspan_bge",
    "dspan_qwen",
    "dspan_mean",
    "pure_bridge_cnt",
    "q2_bridge_ov",
    "c1_ment_c2",
    "c2_ment_c1",
    "pair_ce_score",
    "pair_ce_delta",
]

EXTRA_NODE_FEATURE_NAMES: List[str] = [
    "p1_rerank_ruri_raw",
    "p1_rerank_bge_raw",
    "p2_rerank_ruri_raw",
    "p2_rerank_bge_raw",
    "within_title_rank",
    "same_title_count",
    "title_in_q2",
    "title_in_p1_top3",
    "q1_ruri_sim",
    "q1_bge_sim",
    "q1_qwen_sim",
    "q1_qwen_sim_z",
    "q1_dense_spread",
    "q2_ruri_sim",
    "q2_bge_sim",
    "q2_qwen_sim",
    "q2_qwen_sim_z",
    "q2_dense_spread",
    # Pair-to-Node stacked aggregates (7 dims)
    "node_max_pair_prob",
    "node_top2_pair_prob",
    "node_max_rescov",
    "node_max_dspan",
    "node_max_pair_ce",
    "node_max_pair_ce_delta",
    "node_has_title_link",
]


def make_connected_component_folds(
    items: Sequence[Dict[str, Any]],
    n_splits: int = 5,
    seed: int = 42,
) -> Dict[str, int]:
    """Group queries sharing any Wikipedia supporting title into connected components, then fold."""
    parent: Dict[str, str] = {}

    def find(x: str) -> str:
        while parent.get(x, x) != x:
            parent[x] = parent.get(parent[x], parent[x])
            x = parent[x]
        return parent.setdefault(x, x)

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    qid_anchor: Dict[str, str] = {}
    for it in items:
        qid = it["q_id"]
        ts = [clean_title(t) for t in it.get("supporting_titles", []) if t]
        if not ts:
            ts = [f"__qid_{qid}"]
        for t in ts:
            find(t)
        for t in ts[1:]:
            union(ts[0], t)
        qid_anchor[qid] = ts[0]

    comp_qids: Dict[str, List[str]] = defaultdict(list)
    for qid, anc in qid_anchor.items():
        comp_qids[find(anc)].append(qid)

    comps = list(comp_qids.values())
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(comps))
    fold_sizes = [0] * n_splits
    qid_to_fold: Dict[str, int] = {}
    for idx in order:
        grp = comps[int(idx)]
        target_f = int(np.argmin(fold_sizes))
        fold_sizes[target_f] += len(grp)
        for qid in grp:
            qid_to_fold[qid] = target_f
    return qid_to_fold


def build_pair_matrix(pair_recs: Sequence[Dict[str, Any]]) -> Tuple[np.ndarray, np.ndarray]:
    if not pair_recs:
        return np.zeros((0, len(PAIR_FEATURE_NAMES)), dtype=np.float64), np.zeros(0, dtype=np.int32)
    X = np.array([[float(r.get(fn, 0.0)) for fn in PAIR_FEATURE_NAMES] for r in pair_recs], dtype=np.float64)
    y = np.array([int(r.get("y_pair", 0)) for r in pair_recs], dtype=np.int32)
    return X, y


def fit_binary_lr_lgb(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    lr_c: float = 0.2,
    lgb_leaves: int = 15,
    min_child: int = 40,
    seed: int = 42,
    sample_weight: Optional[np.ndarray] = None,
    max_depth: int = -1,
    reg_lambda: float = 5.0,
    n_estimators: int = 200,
    learning_rate: float = 0.035,
) -> Tuple[Any, Any, Any]:
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    scaler = StandardScaler().fit(X_tr)
    Xs = scaler.transform(X_tr)
    lr = LogisticRegression(C=lr_c, max_iter=500, class_weight="balanced", random_state=seed)
    lr.fit(Xs, y_tr, sample_weight=sample_weight)

    try:
        import lightgbm as lgb

        gb = lgb.LGBMClassifier(
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            max_depth=max_depth,
            num_leaves=lgb_leaves,
            min_child_samples=min_child,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=1.5,
            reg_lambda=reg_lambda,
            random_state=seed,
            verbose=-1,
        )
        gb.fit(X_tr, y_tr, sample_weight=sample_weight)
    except ImportError:
        from sklearn.ensemble import HistGradientBoostingClassifier

        gb = HistGradientBoostingClassifier(
            max_iter=n_estimators,
            learning_rate=learning_rate,
            max_depth=None if max_depth <= 0 else max_depth,
            max_leaf_nodes=lgb_leaves,
            min_samples_leaf=min_child,
            l2_regularization=reg_lambda,
            random_state=seed,
        )
        gb.fit(X_tr, y_tr, sample_weight=sample_weight)
    return scaler, lr, gb


def predict_lr_lgb(scaler: Any, lr: Any, gb: Any, X: np.ndarray, w_lr: float = 0.40) -> np.ndarray:
    if X.shape[0] == 0:
        return np.zeros(0, dtype=np.float64)
    p_lr = lr.predict_proba(scaler.transform(X))[:, 1]
    p_gb = gb.predict_proba(X)[:, 1]
    return w_lr * p_lr + (1.0 - w_lr) * p_gb


def aggregate_pair_to_node_features(
    cids: np.ndarray,
    pair_recs: Sequence[Dict[str, Any]],
    pair_probs: np.ndarray,
) -> np.ndarray:
    """Compute 7 Pair-to-Node aggregate features for every candidate chunk in a query."""
    n = len(cids)
    out = np.zeros((n, 7), dtype=np.float64)
    out[:, 4] = -8.0  # default node_max_pair_ce
    if not pair_recs or len(pair_probs) == 0:
        return out

    cid_to_idx = {int(c): i for i, c in enumerate(cids)}
    probs_per_node: List[List[float]] = [[] for _ in range(n)]
    for pi, pr in enumerate(pair_recs):
        prob = float(pair_probs[pi])
        rc = float(pr.get("rescov_mean", 0.0))
        ds = float(pr.get("dspan_mean", 0.0))
        pce = float(pr.get("pair_ce_score", -8.0))
        pced = float(pr.get("pair_ce_delta", 0.0))
        tlink = 1.0 if (pr.get("c1_ment_c2", 0) or pr.get("c2_ment_c1", 0)) else 0.0
        for cid_k in (int(pr["c1"]), int(pr["c2"])):
            idx = cid_to_idx.get(cid_k)
            if idx is None:
                continue
            probs_per_node[idx].append(prob)
            if rc > out[idx, 2]:
                out[idx, 2] = rc
            if ds > out[idx, 3]:
                out[idx, 3] = ds
            if pce > out[idx, 4]:
                out[idx, 4] = pce
            if pced > out[idx, 5]:
                out[idx, 5] = pced
            if tlink > out[idx, 6]:
                out[idx, 6] = tlink

    for idx in range(n):
        ps = sorted(probs_per_node[idx], reverse=True)
        if ps:
            out[idx, 0] = ps[0]
            out[idx, 1] = sum(ps[:2]) / min(2, len(ps))
    return out


BASE_DROP_FEATURES: List[str] = ["text_len_log"]


def build_extended_node_matrix(
    X30: np.ndarray,
    rows: Sequence[Dict[str, Any]],
    pair_agg: np.ndarray,
    drop_base_names: Sequence[str] = BASE_DROP_FEATURES,
) -> np.ndarray:
    """Concatenate masked Phase 5 base features + 18 extra single/emb features + 7 Pair-to-Node aggregates."""
    drop_set = set(drop_base_names)
    keep_idx = [i for i, fn in enumerate(PHASE5_30_FEATURE_NAMES) if fn not in drop_set]
    X_base = X30[:, keep_idx]
    n = len(rows)
    base_18 = np.zeros((n, 18), dtype=np.float64)
    col_names_18 = EXTRA_NODE_FEATURE_NAMES[:18]
    for ri, row in enumerate(rows):
        for ci, fn in enumerate(col_names_18):
            base_18[ri, ci] = float(row.get(fn, 0.0))
    return np.hstack([X_base, base_18, pair_agg])


def order_selected_as_slot33(
    selected_cids: Sequence[int],
    cids: np.ndarray,
    s_node: np.ndarray,
    aux: Dict[str, Any],
) -> List[int]:
    """Reorder chosen subset into Answerer-v3 native `slot_rank(3,3)` order."""
    sel_set = set(int(c) for c in selected_cids)
    full_slot = slot_rank(cids, s_node, aux, h1_slots=3, h2_slots=3, max_per_title=0)
    ordered = [c for c in full_slot if c in sel_set]
    for c in selected_cids:
        if int(c) not in ordered:
            ordered.append(int(c))
    return ordered[: len(selected_cids)]


def surgical_slot_select(
    cids: np.ndarray,
    s_node: np.ndarray,
    aux: Dict[str, Any],
    pair_recs: Sequence[Dict[str, Any]],
    pair_probs: np.ndarray,
    tau_bridge: float = 0.45,
) -> List[int]:
    """Preserve `slot_rank(3,3)` top-5 anchors, rescuing strong bridge partners into slots 5..6."""
    p2_act = bool(aux.get("pass2_active", False))
    base_slot = slot_rank(cids, s_node, aux, h1_slots=3, h2_slots=3, max_per_title=0)
    if not p2_act or len(base_slot) <= 5:
        return base_slot[: (7 if p2_act else 5)]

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
    merged = list(core)
    for c in rescue + base_slot[5:]:
        if c not in merged:
            merged.append(c)
        if len(merged) >= 7:
            break
    return order_selected_as_slot33(merged[:7], cids, s_node, aux)


def adaptive_knit_ses_select(
    cids: np.ndarray,
    s_node: np.ndarray,
    aux: Dict[str, Any],
    rows: Sequence[Dict[str, Any]],
    pair_recs: Sequence[Dict[str, Any]],
    pair_probs: np.ndarray,
    doc_vecs: Optional[Dict[int, np.ndarray]] = None,
    tau_bridge: float = 0.45,
    lam_div: float = 0.12,
    gamma_mst: float = 0.65,
    same_title_3rd_pen: float = 0.14,
) -> List[int]:
    """
    Setwise selection preserving K=5/7 & descending s_node order for Answerer v3:
      - Pass 1 only: returns top-5 by s_node descending.
      - Pass 2 active: protects top-2 P1 + top-1 P2, unconditionally admits top bridge pair
        if W(c1*, c2*) >= tau_bridge, fills to K=7 with KNIT+SES (zero penalty for <=2 per title,
        only penalizes 3rd+ chunk from the same title!), and finally sorts selected 7 by s_node desc.
    """
    p2_act = bool(aux.get("pass2_active", False))
    score_map = {int(cids[i]): float(s_node[i]) for i in range(len(cids))}
    title_map = {int(r["chunk_id"]): str(r.get("clean_title", "")) for r in rows}
    ranked_all = [int(c) for c, _ in sorted(score_map.items(), key=lambda kv: (-kv[1], kv[0]))]

    if not p2_act or len(ranked_all) <= 5:
        return ranked_all[:5]

    p1_src = aux.get("p1_rrf_map", {})
    p2_src = aux.get("p2_rrf_map", {})
    p1_cands = [c for c in ranked_all if p1_src.get(c, 0.0) >= p2_src.get(c, 0.0)]
    p2_cands = [c for c in ranked_all if p2_src.get(c, 0.0) > p1_src.get(c, 0.0)]
    if not p1_cands:
        p1_cands = ranked_all
    if not p2_cands:
        p2_cands = ranked_all

    # Normalize node scores softly to [0, 1] for gating & joint weighting
    s_vals = np.array([score_map[c] for c in ranked_all], dtype=np.float64)
    s_min, s_max = float(s_vals.min()), float(s_vals.max())
    span = max(1e-6, s_max - s_min)
    s_norm = {c: (score_map[c] - s_min) / span for c in ranked_all}

    sel: List[int] = []
    seen: Set[int] = set()

    def _add(cid: int) -> None:
        if cid not in seen and cid in score_map:
            sel.append(cid)
            seen.add(cid)

    # Step A: Defense anchors (top-2 P1 + top-1 P2)
    for c in p1_cands[:2]:
        _add(c)
    if p2_cands:
        _add(p2_cands[0])

    # Step B: Best Bridge Pair simultaneous admission
    pair_lookup: Dict[Tuple[int, int], float] = {}
    best_pair: Optional[Tuple[int, int]] = None
    best_joint = -1.0
    p1_top8 = set(p1_cands[:8])
    p2_top12 = set(p2_cands[:12])
    for pi, pr in enumerate(pair_recs):
        c1, c2 = int(pr["c1"]), int(pr["c2"])
        w = float(pair_probs[pi])
        pair_lookup[(c1, c2)] = w
        pair_lookup[(c2, c1)] = w
        if (c1 in p1_top8 and c2 in p2_top12) or (c2 in p1_top8 and c1 in p2_top12):
            joint = 0.35 * s_norm.get(c1, 0.0) + 0.30 * s_norm.get(c2, 0.0) + 0.85 * w
            if w >= tau_bridge and joint > best_joint:
                best_joint = joint
                best_pair = (c1, c2)
    if best_pair is not None:
        _add(best_pair[0])
        _add(best_pair[1])

    # Step C: Greedy KNIT + SES fill up to K=7
    pool = [c for c in ranked_all[:24] if c not in seen]
    while len(sel) < 7 and pool:
        title_counts: Dict[str, int] = defaultdict(int)
        for s_cid in sel:
            t = title_map.get(s_cid, "")
            if t:
                title_counts[t] += 1

        best_c = pool[0]
        best_gain = -1e9
        for c in pool:
            link = max((pair_lookup.get((c, s_cid), 0.0) for s_cid in sel), default=0.0)
            sn = s_norm.get(c, 0.0)
            gated_link = link * min(1.0, sn / 0.15)
            max_sim = 0.0
            if doc_vecs and c in doc_vecs:
                vc = doc_vecs[c].astype(np.float32)
                for s_cid in sel:
                    vs = doc_vecs.get(s_cid)
                    if vs is not None:
                        sim = float(np.dot(vc, vs.astype(np.float32)))
                        if sim > max_sim:
                            max_sim = sim
            t_c = title_map.get(c, "")
            # Zero penalty for 1st and 2nd chunk of same article; only penalize 3rd+
            t_pen = same_title_3rd_pen if (t_c and title_counts.get(t_c, 0) >= 2) else 0.0
            gain = sn + gamma_mst * gated_link - lam_div * max_sim - t_pen
            if gain > best_gain:
                best_gain = gain
                best_c = c
        _add(best_c)
        pool.remove(best_c)

    selected = sel[:7]
    # Preserve descending s_node order so Answerer v3 sees strongest chunks first!
    selected.sort(key=lambda c: (-score_map[c], c))
    return selected


def eval_ranked_dict(
    eval_items: Sequence[Dict[str, Any]],
    ranked_by_qid: Dict[str, List[int]],
) -> Dict[str, Any]:
    by_qt: Dict[str, List[Tuple[float, float]]] = defaultdict(list)
    all_pairs: List[Tuple[float, float]] = []
    for it in eval_items:
        qid = it["q_id"]
        qt = it.get("q_type", "single_hop")
        supp = {int(c) for c in it.get("supporting_chunk_ids", [])}
        prim = it.get("primary_chunk_id")
        top = set(ranked_by_qid.get(qid, []))
        both = float(supp.issubset(top)) if supp else 0.0
        pr = float(prim is not None and int(prim) in top)
        by_qt[qt].append((both, pr))
        all_pairs.append((both, pr))

    def _agg(lst: Sequence[Tuple[float, float]]) -> Dict[str, float]:
        n = max(1, len(lst))
        return {
            "n": len(lst),
            "both": round(sum(x[0] for x in lst) / n, 4),
            "prim": round(sum(x[1] for x in lst) / n, 4),
        }

    out = {"overall": _agg(all_pairs)}
    for qt, lst in sorted(by_qt.items()):
        out[qt] = _agg(lst)
    two_h = [p for qt, lst in by_qt.items() if qt != "single_hop" for p in lst]
    if two_h:
        out["all_2hop"] = _agg(two_h)
    return out


def run_self_test() -> None:
    items = [
        {"q_id": f"q{i}", "supporting_titles": [f"T{i % 3}", f"U{i % 3}"]}
        for i in range(15)
    ]
    folds = make_connected_component_folds(items, n_splits=3, seed=42)
    # Items sharing T0/T1/T2 must be in the same fold
    assert folds["q0"] == folds["q3"] == folds["q6"]

    cids = np.array([10, 11, 20, 30, 40, 50, 60, 70], dtype=np.int64)
    s_node = np.array([0.9, 0.8, 0.7, 0.1, 0.6, 0.5, 0.4, 0.3], dtype=np.float64)
    aux = {"pass2_active": True, "p1_rrf_map": {10: 0.5, 11: 0.4, 20: 0.3}, "p2_rrf_map": {30: 0.6, 40: 0.5, 50: 0.4, 60: 0.3, 70: 0.2}}
    rows = [{"chunk_id": int(c), "clean_title": f"Art{c // 10}"} for c in cids]
    pair_recs = [{"c1": 10, "c2": 30}]  # 30 has low single score 0.1, should be rescued by pair_prob=0.9!
    pair_probs = np.array([0.9], dtype=np.float64)
    sel = adaptive_knit_ses_select(cids, s_node, aux, rows, pair_recs, pair_probs, tau_bridge=0.45)
    assert len(sel) == 7 and 30 in sel
    assert [score_c for score_c in [s_node[list(cids).index(c)] for c in sel]] == sorted([s_node[list(cids).index(c)] for c in sel], reverse=True)
    print("TRAIN_LTR_V3_STEP9_SELF_TEST_PASSED", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 9 Step 9B-2b: Train & Eval Pair-LTR v3 + KNIT+SES")
    parser.add_argument(
        "--feat_pkl",
        default="/content/drive/MyDrive/llm2026-final/Productions20261118/Phase7_Next_Steps/step9_ltr_v3_data/step9b_features_eval_cv_18309929.pkl",
    )
    parser.add_argument(
        "--out_dir",
        default="/content/drive/MyDrive/llm2026-final/Productions20261118/Phase7_Next_Steps/step9_ltr_v3_out",
    )
    parser.add_argument("--q2_repo", default=Q2_REPO)
    parser.add_argument("--w_lr_pair", type=float, default=0.50)
    parser.add_argument("--w_lr_node", type=float, default=0.55)
    parser.add_argument("--w_supp", type=float, default=0.55)
    parser.add_argument("--tau_bridge", type=float, default=0.45)
    parser.add_argument("--eval_e2e", action="store_true", help="Also run Step 8 Winner Soup_Ans_v3_07_old_03 E2E eval")
    parser.add_argument(
        "--answerer_dir",
        default="/content/drive/MyDrive/llm2026-final/Productions20261118/Phase7_Next_Steps/answerer_v3_grpo_model/soup_ans_v3_07_old_03",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--self_test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        run_self_test()
        return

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
    print(f"[LTRv3] Loaded {args.feat_pkl} | eval_b={len(eval_b_items)}, eval_a={len(eval_a_items)}, train_holdout={len(train_hold_items)}", flush=True)

    # Build Phase 5 30-dim base matrix per query & populate p1/p2 rrf maps in aux
    qids, qtypes, cids_per_q, X30_per_q, ys_per_q, yp_per_q, aux_per_q = build_phase5_30_features(rows_by_qid, ruri_weight=ruri_w)
    idx_by_qid = {qid: i for i, qid in enumerate(qids)}
    for qid, i in idx_by_qid.items():
        rs = rows_by_qid.get(qid, [])
        aux_per_q[i]["p1_rrf_map"] = {int(r["chunk_id"]): float(r.get("p1_rrf", 0.0)) for r in rs}
        aux_per_q[i]["p2_rrf_map"] = {int(r["chunk_id"]): float(r.get("p2_rrf", 0.0)) for r in rs}

    # --- Baseline: Phase 5 LTR e3351560 ---
    from huggingface_hub import hf_hub_download
    import lightgbm  # noqa: F401

    p5_path = hf_hub_download(repo_id=args.q2_repo, revision=PHASE5_LTR_REV, filename="phase3_ltr_bundle.pkl")
    with open(p5_path, "rb") as pf:
        p5_bundle = pickle.load(pf)

    p5_ranked: Dict[str, List[int]] = {}
    for qid in qids:
        i = idx_by_qid[qid]
        sc = predict_bundle_scores(p5_bundle, X30_per_q[i], w_lr=0.45)
        k_lim = 7 if aux_per_q[i]["pass2_active"] else 5
        p5_ranked[qid] = slot_rank(cids_per_q[i], sc, aux_per_q[i], h1_slots=3, h2_slots=3, max_per_title=0)[:k_lim]

    # --- Determine CV folds (Connected-Component GroupKFold over eval_b+eval_a, or holdout train -> eval) ---
    eval_all_items = eval_b_items + eval_a_items
    qid_to_fold = make_connected_component_folds(eval_all_items, n_splits=5, seed=args.seed)

    oof_pair_probs: Dict[str, np.ndarray] = {}
    oof_node_scores: Dict[str, np.ndarray] = {}
    th_pair_probs: Dict[str, np.ndarray] = {}
    pair_kw = dict(lr_c=0.10, max_depth=3, lgb_leaves=7, min_child=80, reg_lambda=10.0, n_estimators=140, learning_rate=0.03)
    node_kw = dict(lr_c=0.05, max_depth=3, lgb_leaves=7, min_child=100, reg_lambda=10.0, n_estimators=140, learning_rate=0.03)

    if train_hold_items:
        # Train on holdout_items directly, evaluate zero-leakage on eval_b + eval_a
        print(f"[LTRv3] Training Lean55 on {len(train_hold_items)} holdout items -> zero-leakage eval on {len(eval_all_items)} items", flush=True)
        Xp_tr_l, yp_tr_l = [], []
        for it in train_hold_items:
            pr = pair_cands_by_qid.get(it["q_id"], [])
            if pr:
                Xp, yp = build_pair_matrix(pr)
                Xp_tr_l.append(Xp)
                yp_tr_l.append(yp)
        Xp_tr = np.vstack(Xp_tr_l)
        yp_tr = np.concatenate(yp_tr_l)
        p_sc, p_lr, p_gb = fit_binary_lr_lgb(Xp_tr, yp_tr, seed=args.seed, **pair_kw)

        # Strict 5-fold OOF Pair->Node stacking on train_holdout
        th_folds = make_connected_component_folds(train_hold_items, n_splits=5, seed=args.seed + 1)
        for f_id in range(5):
            f_tr_X, f_tr_y = [], []
            for it in train_hold_items:
                if th_folds[it["q_id"]] != f_id:
                    pr = pair_cands_by_qid.get(it["q_id"], [])
                    if pr:
                        X0, y0 = build_pair_matrix(pr)
                        f_tr_X.append(X0)
                        f_tr_y.append(y0)
            sc_f, lr_f, gb_f = fit_binary_lr_lgb(np.vstack(f_tr_X), np.concatenate(f_tr_y), seed=args.seed + f_id, **pair_kw)
            for it in train_hold_items:
                if th_folds[it["q_id"]] == f_id:
                    pr = pair_cands_by_qid.get(it["q_id"], [])
                    th_pair_probs[it["q_id"]] = predict_lr_lgb(sc_f, lr_f, gb_f, build_pair_matrix(pr)[0], w_lr=args.w_lr_pair)

        Xn_tr_l, yns_tr_l, ynp_tr_l = [], [], []
        for it in train_hold_items:
            qid = it["q_id"]
            if qid not in idx_by_qid:
                continue
            i = idx_by_qid[qid]
            pr = pair_cands_by_qid.get(qid, [])
            p_agg = aggregate_pair_to_node_features(cids_per_q[i], pr, th_pair_probs.get(qid, np.zeros(0)))
            Xn_tr_l.append(build_extended_node_matrix(X30_per_q[i], rows_by_qid[qid], p_agg))
            yns_tr_l.append(ys_per_q[i])
            ynp_tr_l.append(yp_per_q[i])

        Xn_tr = np.vstack(Xn_tr_l)
        ns_sc, ns_lr, ns_gb = fit_binary_lr_lgb(Xn_tr, np.concatenate(yns_tr_l), seed=args.seed, **node_kw)
        np_sc, np_lr, np_gb = fit_binary_lr_lgb(Xn_tr, np.concatenate(ynp_tr_l), seed=args.seed + 100, **node_kw)

        for it in eval_all_items:
            qid = it["q_id"]
            i = idx_by_qid[qid]
            pr = pair_cands_by_qid.get(qid, [])
            p_probs = predict_lr_lgb(p_sc, p_lr, p_gb, build_pair_matrix(pr)[0], w_lr=args.w_lr_pair)
            oof_pair_probs[qid] = p_probs
            p_agg = aggregate_pair_to_node_features(cids_per_q[i], pr, p_probs)
            X_ev = build_extended_node_matrix(X30_per_q[i], rows_by_qid[qid], p_agg)
            s_supp = predict_lr_lgb(ns_sc, ns_lr, ns_gb, X_ev, w_lr=args.w_lr_node)
            s_prim = predict_lr_lgb(np_sc, np_lr, np_gb, X_ev, w_lr=args.w_lr_node)
            oof_node_scores[qid] = args.w_supp * z_norm_arr(s_supp) + (1.0 - args.w_supp) * z_norm_arr(s_prim)
    else:
        # 5-fold Article-Connected-Component OOF over eval_b + eval_a
        print(f"[LTRv3] Running Lean55 5-fold Connected-Component GroupKFold OOF on {len(eval_all_items)} items...", flush=True)
        for f_id in range(5):
            tr_qids = [it["q_id"] for it in eval_all_items if qid_to_fold[it["q_id"]] != f_id]
            va_qids = [it["q_id"] for it in eval_all_items if qid_to_fold[it["q_id"]] == f_id]

            Xp_f, yp_f = [], []
            for qid in tr_qids:
                pr = pair_cands_by_qid.get(qid, [])
                if pr:
                    X0, y0 = build_pair_matrix(pr)
                    Xp_f.append(X0)
                    yp_f.append(y0)
            p_sc, p_lr, p_gb = fit_binary_lr_lgb(np.vstack(Xp_f), np.concatenate(yp_f), seed=args.seed + f_id, **pair_kw)
            for qid in va_qids:
                pr = pair_cands_by_qid.get(qid, [])
                oof_pair_probs[qid] = predict_lr_lgb(p_sc, p_lr, p_gb, build_pair_matrix(pr)[0], w_lr=args.w_lr_pair)

        for f_id in range(5):
            tr_qids = [it["q_id"] for it in eval_all_items if qid_to_fold[it["q_id"]] != f_id and it["q_id"] in idx_by_qid]
            va_qids = [it["q_id"] for it in eval_all_items if qid_to_fold[it["q_id"]] == f_id and it["q_id"] in idx_by_qid]

            Xn_tr, yns_tr, ynp_tr = [], [], []
            for qid in tr_qids:
                i = idx_by_qid[qid]
                pr = pair_cands_by_qid.get(qid, [])
                p_agg = aggregate_pair_to_node_features(cids_per_q[i], pr, oof_pair_probs.get(qid, np.zeros(0)))
                Xn_tr.append(build_extended_node_matrix(X30_per_q[i], rows_by_qid[qid], p_agg))
                yns_tr.append(ys_per_q[i])
                ynp_tr.append(yp_per_q[i])
            Xn_mat = np.vstack(Xn_tr)
            ns_sc, ns_lr, ns_gb = fit_binary_lr_lgb(Xn_mat, np.concatenate(yns_tr), seed=args.seed + f_id, **node_kw)
            np_sc, np_lr, np_gb = fit_binary_lr_lgb(Xn_mat, np.concatenate(ynp_tr), seed=args.seed + 100 + f_id, **node_kw)

            for qid in va_qids:
                i = idx_by_qid[qid]
                pr = pair_cands_by_qid.get(qid, [])
                p_agg = aggregate_pair_to_node_features(cids_per_q[i], pr, oof_pair_probs.get(qid, np.zeros(0)))
                X_ev = build_extended_node_matrix(X30_per_q[i], rows_by_qid[qid], p_agg)
                s_supp = predict_lr_lgb(ns_sc, ns_lr, ns_gb, X_ev, w_lr=args.w_lr_node)
                s_prim = predict_lr_lgb(np_sc, np_lr, np_gb, X_ev, w_lr=args.w_lr_node)
                oof_node_scores[qid] = args.w_supp * z_norm_arr(s_supp) + (1.0 - args.w_supp) * z_norm_arr(s_prim)

    # --- Build Candidate Ranking Strategies (Slot33 Native Ordering for Answerer v3) ---
    v3_slot33_ranked: Dict[str, List[int]] = {}
    v3_surgical_slot33_ranked: Dict[str, List[int]] = {}
    v3_knit_slot33_ranked: Dict[str, List[int]] = {}

    for it in eval_all_items:
        qid = it["q_id"]
        i = idx_by_qid[qid]
        sc = oof_node_scores[qid]
        p2_act = bool(aux_per_q[i]["pass2_active"])
        k_lim = 7 if p2_act else 5
        v3_slot33_ranked[qid] = slot_rank(cids_per_q[i], sc, aux_per_q[i], h1_slots=3, h2_slots=3, max_per_title=0)[:k_lim]
        v3_surgical_slot33_ranked[qid] = surgical_slot_select(
            cids_per_q[i], sc, aux_per_q[i], pair_cands_by_qid.get(qid, []),
            oof_pair_probs.get(qid, np.zeros(0)), tau_bridge=args.tau_bridge,
        )
        knit_sel = adaptive_knit_ses_select(
            cids_per_q[i], sc, aux_per_q[i], rows_by_qid[qid],
            pair_cands_by_qid.get(qid, []), oof_pair_probs.get(qid, np.zeros(0)),
            doc_vecs=doc_ruri_pool.get(qid), tau_bridge=args.tau_bridge,
        )
        v3_knit_slot33_ranked[qid] = order_selected_as_slot33(knit_sel, cids_per_q[i], sc, aux_per_q[i])

    methods = [
        ("Phase5_e3351560", p5_ranked),
        ("LTR_v3_Lean55_Slot33", v3_slot33_ranked),
        ("LTR_v3_Lean55_SurgicalSlot33", v3_surgical_slot33_ranked),
        ("LTR_v3_Lean55_KNIT_Slot33", v3_knit_slot33_ranked),
    ]

    print("\n================ [Step 9B-2] LTR v3 Lean55 Retrieval Comparison (@5/7) ================", flush=True)
    comp_report: Dict[str, Any] = {}
    best_name, best_score, best_ranked = "", -1.0, p5_ranked
    for name, rmap in methods:
        mb = eval_ranked_dict(eval_b_items, rmap)
        ma = eval_ranked_dict(eval_a_items, rmap)
        comp_report[name] = {"axis_b": mb, "axis_a": ma}
        obj = 0.65 * mb["overall"]["both"] + 0.25 * mb.get("bridge_strict", {}).get("both", 0.0) + 0.10 * ma["overall"]["both"]
        if name != "Phase5_e3351560" and obj > best_score:
            best_score, best_name, best_ranked = obj, name, rmap
        print(
            f"  {name:28s} | AxB ov={mb['overall']['both']:.4f} (prim={mb['overall']['prim']:.4f}) "
            f"2hop={mb.get('all_2hop',{}).get('both',0):.4f} "
            f"bs={mb.get('bridge_strict',{}).get('both',0):.4f} bn={mb.get('bridge_normal',{}).get('both',0):.4f} "
            f"1h={mb.get('single_hop',{}).get('both',0):.4f} | AxA={ma['overall']['both']:.4f}",
            flush=True,
        )

    # Fit & Save Full Production Bundle when using train_holdout (or full eval_all for analysis)
    fit_items = train_hold_items if train_hold_items else eval_all_items
    if train_hold_items:
        full_p_sc, full_p_lr, full_p_gb = p_sc, p_lr, p_gb
        full_ns_sc, full_ns_lr, full_ns_gb = ns_sc, ns_lr, ns_gb
        full_np_sc, full_np_lr, full_np_gb = np_sc, np_lr, np_gb
    else:
        Xp_full_l, yp_full_l = [], []
        for it in fit_items:
            pr = pair_cands_by_qid.get(it["q_id"], [])
            if pr:
                X0, y0 = build_pair_matrix(pr)
                Xp_full_l.append(X0)
                yp_full_l.append(y0)
        full_p_sc, full_p_lr, full_p_gb = fit_binary_lr_lgb(np.vstack(Xp_full_l), np.concatenate(yp_full_l), seed=args.seed, **pair_kw)

        Xn_full_l, yns_full_l, ynp_full_l = [], [], []
        for it in fit_items:
            qid = it["q_id"]
            if qid not in idx_by_qid:
                continue
            i = idx_by_qid[qid]
            pr = pair_cands_by_qid.get(qid, [])
            p_probs = oof_pair_probs.get(qid)
            p_agg = aggregate_pair_to_node_features(cids_per_q[i], pr, p_probs if p_probs is not None else np.zeros(0))
            Xn_full_l.append(build_extended_node_matrix(X30_per_q[i], rows_by_qid[qid], p_agg))
            yns_full_l.append(ys_per_q[i])
            ynp_full_l.append(yp_per_q[i])

        Xn_full = np.vstack(Xn_full_l)
        full_ns_sc, full_ns_lr, full_ns_gb = fit_binary_lr_lgb(Xn_full, np.concatenate(yns_full_l), seed=args.seed, **node_kw)
        full_np_sc, full_np_lr, full_np_gb = fit_binary_lr_lgb(Xn_full, np.concatenate(ynp_full_l), seed=args.seed + 100, **node_kw)

    bundle = {
        "pair_feature_names": PAIR_FEATURE_NAMES,
        "extra_node_feature_names": EXTRA_NODE_FEATURE_NAMES,
        "drop_base_names": BASE_DROP_FEATURES,
        "ruri_weight": ruri_w,
        "w_lr_pair": args.w_lr_pair,
        "w_lr_node": args.w_lr_node,
        "w_supp": args.w_supp,
        "tau_bridge": args.tau_bridge,
        "best_selector": best_name,
        "pair_scaler": full_p_sc,
        "pair_lr": full_p_lr,
        "pair_gb": full_p_gb,
        "node_supp_scaler": full_ns_sc,
        "node_supp_lr": full_ns_lr,
        "node_supp_gb": full_ns_gb,
        "node_prim_scaler": full_np_sc,
        "node_prim_lr": full_np_lr,
        "node_prim_gb": full_np_gb,
        "trained_on_holdout": bool(train_hold_items),
        "n_train_queries": len(fit_items),
    }
    bundle_path = os.path.join(args.out_dir, "ltr_v3_bundle.pkl")
    with open(bundle_path, "wb") as f:
        pickle.dump(bundle, f)

    e2e_report: Dict[str, Any] = {}
    if args.eval_e2e:
        from benchmark_rag_retrieval import ChunkStore
        store = ChunkStore("/content/rag_data/data/chunks", "/content/rag_data/index")
        e2e_targets = [
            ("Phase5_e3351560", p5_ranked),
            ("LTR_v3_Lean55_Slot33", v3_slot33_ranked),
            ("LTR_v3_Lean55_SurgicalSlot33", v3_surgical_slot33_ranked),
        ]
        all_cids_needed = sorted({c for _, rmap in e2e_targets for clist in rmap.values() for c in clist})
        cmap = {int(c["chunk_id"]): c for c in store.get_chunks(all_cids_needed)}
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
            dual = round(0.5 * (ax_a["overall"]["em"] + ax_b["overall"]["em"]), 4)
            e2e_report[tag] = {"dual_em": dual, "ax_a_em": ax_a["overall"]["em"], "ax_b_em": ax_b["overall"]["em"], "axis_a": ax_a, "axis_b": ax_b}
            print(f"  [E2E:{tag}] dual_em={dual:.4f} | AxA={ax_a['overall']['em']:.4f} | AxB={ax_b['overall']['em']:.4f} (1h={ax_b['single_hop']['em']:.4f}, bs={ax_b['bridge_strict']['em']:.4f}, bn={ax_b['bridge_normal']['em']:.4f})", flush=True)

    summary_path = os.path.join(args.out_dir, "ltr_v3_step9_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "feat_pkl": args.feat_pkl,
                "best_selector": best_name,
                "comparison": comp_report,
                "e2e_report": e2e_report,
                "bundle_path": bundle_path,
                "elapsed_sec": round(time.time() - t0, 2),
            },
            f,
            ensure_ascii=False,
            indent=2,
        )
    print(f"[Saved] {summary_path} (bundle -> {bundle_path})", flush=True)


if __name__ == "__main__":
    main()
