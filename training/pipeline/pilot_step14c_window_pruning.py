#!/usr/bin/env python3
"""
Phase 14C Zero-Train Pilot (v2): Q1/Q2 Sliding-Window Pruning + Bridge Diff-Token Protection +
FT-Ruri CE Drop Threshold + GDN Hop1-Primary Pair Tail Ordering + Flip & Bridge Diagnostics.

Evaluates Rule Q&A #29-compliant verbatim context pruning / ordering strategies on all 1,650
Dual-Axis eval items (`LTR_v4_C3` + `FooterFull_Seed42`):
  - A_Full_Baseline          : Unpruned full chunks (current 0.7984 anchor)
  - B_Ruri_Win3_Top1Q1_Q2    : Ruri bi-encoder 3-sentence windows (Q1 + per-Q2 top1)
  - C_Ruri_Win2_Top1Q1_Q2    : Ruri bi-encoder 2-sentence windows (tighter compression)
  - D_Ruri_Win2_BridgeWin    : Win2 + strict bridge protection (Q2-Q1 diff tokens + len>=3 non-generic titles) expanded to containing window
  - E_FTRuriCE_Win2_BridgeW  : FT-Ruri Cross-Encoder (max_len=512) scoring Win2 + Bridge window protection
  - F_FTRuriCE_Win2_LeadMarg : FT-Ruri Win2 + Lead sentence (s0) + margin_delta=0.6
  - G_Top2Full_TailWin2_PrimL: Protect top-2 LTR_v4 chunks AND best_prim verbatim, prune tail with Win2 CE, put best_prim last
  - H_PairTail_DropLowCE     : Protect {best_partner, best_prim} verbatim adjacent at tail ([..., partner, prim]), prune tail via Win2 CE & drop low-CE distractor chunks (< -2.5)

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
from phase5_e2e_eval_k import normalize_ja_answer, parse_answer_json  # noqa: E402
from pilot_step12a_zero_train_prompt_and_slot import format_prompt_variant, summarize_dual_metrics  # noqa: E402
from pilot_step14a_fresh_08b_8k_ablation import ensure_local_bm25_and_chunks  # noqa: E402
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


_OPEN_BRACKETS = set("「『（(")
_CLOSE_BRACKETS = set("」』）)")
DEFAULT_GENERIC_TITLES: Set[str] = {
    "日本", "世界", "アメリカ", "アメリカ合衆国", "中国", "東京", "東京都", "大阪",
    "大阪府", "京都", "歴史", "地理", "音楽", "映画", "テレビ", "アニメ", "漫画",
    "スポーツ", "野球", "サッカー", "大学", "高校", "経済", "政治", "文化",
    "英語", "日本語", "一覧", "概要", "その他", "監督", "俳優", "作品", "人物",
}


def split_sentences_with_spans(text: str, max_bracket_chars: int = 160) -> List[Tuple[int, int]]:
    """Split Japanese text into verbatim `(start, end)` spans with an unclosed-bracket safety cap."""
    if not text:
        return []
    spans: List[Tuple[int, int]] = []
    n = len(text)
    depth = 0
    bracket_open_pos = -1
    start = 0
    i = 0
    while i < n:
        ch = text[i]
        if ch in _OPEN_BRACKETS:
            if depth == 0:
                bracket_open_pos = i
            depth += 1
        elif ch in _CLOSE_BRACKETS and depth > 0:
            depth -= 1

        if depth > 0 and (i - bracket_open_pos > max_bracket_chars or text[i:i + 2] == "\n\n"):
            depth = 0

        is_end = False
        if ch == "\n" and depth == 0:
            is_end = True
        elif ch in "。！？" and depth == 0:
            while i + 1 < n and text[i + 1] in "。！？」』）)":
                i += 1
            is_end = True

        if is_end:
            end = i + 1
            if text[start:end].strip():
                spans.append((start, end))
            start = end
            depth = 0
        i += 1

    if start < n and text[start:n].strip():
        spans.append((start, n))
    return spans


def build_chunk_windows(chunk: Dict[str, Any], win_size: int = 2) -> Tuple[List[Tuple[int, int]], List[Tuple[int, ...]], List[str]]:
    """Return sentence spans, window sentence index tuples, and `title\\nwindow_text` strings."""
    title = str(chunk.get("title") or "")
    text = str(chunk.get("text") or "")
    spans = split_sentences_with_spans(text)
    if len(spans) <= win_size:
        idxs = tuple(range(len(spans)))
        return spans, [idxs] if idxs else [], [f"{title}\n{text}"] if idxs else []

    win_idxs: List[Tuple[int, ...]] = []
    win_texts: List[str] = []
    for st in range(len(spans) - win_size + 1):
        idxs = tuple(range(st, st + win_size))
        s_a, s_b = spans[st][0], spans[st + win_size - 1][1]
        w_body = text[s_a:s_b].strip()
        win_idxs.append(idxs)
        win_texts.append(f"{title}\n{w_body}")
    return spans, win_idxs, win_texts


def reconstruct_verbatim_from_kept_indices(text: str, spans: Sequence[Tuple[int, int]], kept_indices: Sequence[int]) -> str:
    """Reconstruct verbatim text from deduplicated sorted sentence indices without adding non-original text."""
    if not kept_indices or not spans:
        return text
    uniq = sorted({int(i) for i in kept_indices if 0 <= int(i) < len(spans)})
    if not uniq or len(uniq) == len(spans):
        return text

    parts: List[str] = []
    grp_start = grp_prev = uniq[0]
    for idx in uniq[1:]:
        if idx == grp_prev + 1:
            grp_prev = idx
        else:
            seg = text[spans[grp_start][0]:spans[grp_prev][1]].strip()
            if seg:
                parts.append(seg)
            grp_start = grp_prev = idx
    seg = text[spans[grp_start][0]:spans[grp_prev][1]].strip()
    if seg:
        parts.append(seg)
    return "\n".join(parts) if parts else text


def select_pruned_chunk_text_v2(
    chunk: Dict[str, Any],
    spans: Sequence[Tuple[int, int]],
    win_idxs: Sequence[Tuple[int, ...]],
    q1_scores: np.ndarray,
    q2_scores_list: Sequence[np.ndarray],
    win_size: int = 2,
    bridge_terms: Optional[Set[str]] = None,
    keep_lead: bool = False,
    score_threshold: Optional[float] = None,
    margin_delta: float = 0.0,
    allow_drop_chunk: bool = False,
) -> Optional[str]:
    """Select per-query top windows, optional CE threshold drop/margin, and window-expanded bridge protection."""
    text = str(chunk.get("text") or "")
    if not spans or not win_idxs:
        return text

    all_score_arrs = [q1_scores] + [s for s in q2_scores_list if len(s) == len(win_idxs)]
    max_per_win = np.max(np.stack(all_score_arrs, axis=0), axis=0)

    if allow_drop_chunk and score_threshold is not None and float(np.max(max_per_win)) < score_threshold:
        return None

    if len(spans) <= win_size:
        return text

    kept: Set[int] = set()
    if keep_lead:
        kept.add(0)

    for q_idx, sc_arr in enumerate(all_score_arrs):
        best_i = int(np.argmax(sc_arr))
        best_v = float(sc_arr[best_i])
        if q_idx == 0 or score_threshold is None or best_v >= score_threshold:
            kept.update(win_idxs[best_i])
            if margin_delta > 0.0:
                for wi, v in enumerate(sc_arr):
                    if float(v) >= best_v - margin_delta:
                        kept.update(win_idxs[wi])

    if bridge_terms:
        for si, (a, b) in enumerate(spans):
            seg = text[a:b]
            if any(t in seg for t in bridge_terms):
                cand_wins = [wi for wi, tup in enumerate(win_idxs) if si in tup]
                if cand_wins:
                    best_w = max(cand_wins, key=lambda wi: float(max_per_win[wi]))
                    kept.update(win_idxs[best_w])
                else:
                    kept.add(si)

    if not kept:
        kept.update(win_idxs[int(np.argmax(max_per_win))])

    return reconstruct_verbatim_from_kept_indices(text, spans, sorted(kept))


def score_ltr_v4_with_prim_and_partner(
    ltr_v4_bundle: Dict[str, Any],
    rows_by_qid: Dict[str, List[Dict[str, Any]]],
    pair_candidates_by_qid: Dict[str, List[Dict[str, Any]]],
    qids_subset: Sequence[str],
    doc_ruri_pool: Optional[Dict[str, Dict[int, Any]]] = None,
) -> Tuple[Dict[str, List[int]], Dict[str, Dict[int, float]], Dict[str, int], Dict[str, int]]:
    """Run LTR_v4 inference and also return `s_prim` maps, `best_prim`, and its top `pair` partner."""
    sub_rows = {q: rows_by_qid[q] for q in qids_subset if q in rows_by_qid}
    ruri_w = float(ltr_v4_bundle.get("ruri_weight", 0.55))
    drop_cols = ltr_v4_bundle.get("drop_base_names", BASE_DROP_FEATURES)
    w_lr_p = float(ltr_v4_bundle.get("w_lr_pair", 0.50))
    w_lr_n = float(ltr_v4_bundle.get("w_lr_node", 0.55))
    w_supp = float(ltr_v4_bundle.get("w_supp", 0.55))
    tau_b = float(ltr_v4_bundle.get("tau_bridge", 0.45))
    sel_name = str(ltr_v4_bundle.get("best_selector", "LTR_v4_SurgicalSlot33"))

    qids, _, cids_per_q, X30_per_q, _, _, aux_per_q = build_phase5_30_features(sub_rows, ruri_weight=ruri_w)
    ranked_out: Dict[str, List[int]] = {}
    s_prim_out: Dict[str, Dict[int, float]] = {}
    best_prim_out: Dict[str, int] = {}
    best_partner_out: Dict[str, int] = {}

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
        s_prim_out[qid] = prim_map

        if sel_name == "LTR_v4_Slot33":
            k_lim = 7 if aux["pass2_active"] else 5
            sel = slot_rank(cids_per_q[i], s_node, aux, h1_slots=3, h2_slots=3, max_per_title=0)[:k_lim]
        elif sel_name == "LTR_v4_KNIT_Slot33":
            dv = doc_ruri_pool.get(qid) if doc_ruri_pool else None
            knit_sel = adaptive_knit_ses_select(cids_per_q[i], s_node, aux, rs, pr, p_probs, doc_vecs=dv, tau_bridge=tau_b)
            sel = order_selected_as_slot33(knit_sel, cids_per_q[i], s_node, aux)
        else:
            sel = surgical_slot_select(cids_per_q[i], s_node, aux, pr, p_probs, tau_bridge=tau_b)

        ranked_out[qid] = sel
        if sel:
            sel_set = set(sel)
            bp = max(sel, key=lambda c: prim_map.get(int(c), -1e9))
            best_prim_out[qid] = int(bp)
            partner, best_p = None, -1.0
            for pi, rec in enumerate(pr):
                c1, c2 = int(rec["c1"]), int(rec["c2"])
                prob = float(p_probs[pi])
                if c1 == bp and c2 in sel_set and c2 != bp and prob > best_p:
                    best_p, partner = prob, c2
                elif c2 == bp and c1 in sel_set and c1 != bp and prob > best_p:
                    best_p, partner = prob, c1
            if partner is not None:
                best_partner_out[qid] = int(partner)

    return ranked_out, s_prim_out, best_prim_out, best_partner_out


def order_with_tail_chunks(cids: Sequence[int], tail_order: Sequence[int]) -> List[int]:
    """Place `tail_order` chunks (e.g. `[best_partner, best_prim]`) consecutively at the very end."""
    tail_clean: List[int] = []
    cset = set(int(c) for c in cids)
    for tc in tail_order:
        if tc is not None and int(tc) in cset and int(tc) not in tail_clean:
            tail_clean.append(int(tc))
    head = [int(c) for c in cids if int(c) not in set(tail_clean)]
    return head + tail_clean


def compute_flip_counts(
    items: Sequence[Dict[str, Any]],
    base_outs: Sequence[str],
    var_outs: Sequence[str],
    group_key: str = "q_type",
) -> Dict[str, Dict[str, int]]:
    """Count Baseline->Variant EM & CID flips (`gain`, `loss`, `net`) by group without logging any raw text."""
    flips: Dict[str, Dict[str, int]] = defaultdict(lambda: {"em_gain": 0, "em_loss": 0, "cid_gain": 0, "cid_loss": 0})
    for it, bo, vo in zip(items, base_outs, var_outs):
        grp = str(it.get(group_key, "unknown"))
        g_ans = normalize_ja_answer(it["answer"])
        g_cid = int(it["primary_chunk_id"]) if it.get("primary_chunk_id") is not None else -1
        ba, bc = parse_answer_json(bo)[:2]
        va, vc = parse_answer_json(vo)[:2]
        b_em = int(ba is not None and normalize_ja_answer(ba) == g_ans)
        v_em = int(va is not None and normalize_ja_answer(va) == g_ans)
        b_cid = int(bc == g_cid)
        v_cid = int(vc == g_cid)
        for target_g in ("overall", grp):
            if v_em > b_em:
                flips[target_g]["em_gain"] += 1
            elif v_em < b_em:
                flips[target_g]["em_loss"] += 1
            if v_cid > b_cid:
                flips[target_g]["cid_gain"] += 1
            elif v_cid < b_cid:
                flips[target_g]["cid_loss"] += 1
    return dict(flips)


def encode_texts_with_spec(texts: Sequence[str], spec: Dict[str, Any], prefix_override: str, batch_size: int = 128) -> np.ndarray:
    from benchmark_rag_retrieval import Encoder, free_gpu

    run_spec = dict(spec)
    run_spec["query_prefix"] = prefix_override
    enc = Encoder(run_spec)
    arr = enc.encode(list(texts), batch_size=batch_size)
    del enc
    free_gpu()
    return arr


def run_self_test() -> None:
    unclosed = "一文目（途中で切れた括弧。二文目。三文目。四文目。五文目。"
    sp_u = split_sentences_with_spans(unclosed, max_bracket_chars=10)
    assert len(sp_u) >= 4, f"Unclosed bracket blocked split: {sp_u}"

    sample = "記事Aは人物である。彼は1990年に東京へ移った。1995年に賞を受賞した。2000年に特撮映画を制作。2010年に引退した。"
    c = {"chunk_id": 10, "title": "記事A", "text": sample}
    spans, win_idxs, _ = build_chunk_windows(c, win_size=2)
    # Multi-Q2 scores + window-expanded bridge term ("特撮映画") + threshold drop test
    res = select_pruned_chunk_text_v2(
        c, spans, win_idxs,
        np.array([0.8, 0.2, 0.1, -3.0]),
        [np.array([-3.0, -3.0, 0.9, 0.1])],
        win_size=2,
        bridge_terms={"特撮映画"},
        keep_lead=True,
        score_threshold=-2.0,
    )
    assert res is not None and "特撮映画" in res and "2010年に引退した。" not in res

    dropped = select_pruned_chunk_text_v2(
        c, spans, win_idxs, np.array([-4.0, -3.5, -5.0, -4.2]), [], win_size=2,
        score_threshold=-2.5, allow_drop_chunk=True,
    )
    assert dropped is None
    assert order_with_tail_chunks([10, 20, 30, 40], [30, 10]) == [20, 40, 30, 10]

    flips = compute_flip_counts(
        [{"q_type": "bridge_strict", "answer": "東京", "primary_chunk_id": 10}],
        ['{"answer":"大阪","chunk_id":20}'],
        ['{"answer":"東京","chunk_id":10}'],
    )
    assert flips["bridge_strict"]["em_gain"] == 1 and flips["overall"]["cid_gain"] == 1
    print("PILOT_STEP14C_WINDOW_PRUNING_SELF_TEST_PASSED", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 14C Pilot v2: Verbatim Window Pruning + CE Drop + Pair Tail + Flips")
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
        default="/content/drive/MyDrive/llm2026-final/Productions20261118/Phase7_Next_Steps/pilot_step14c_window_pruning_out",
    )
    parser.add_argument("--local_data", default="/content/rag_data")
    parser.add_argument("--ce_drop_thresh", type=float, default=-2.5)
    parser.add_argument("--no_download", action="store_true")
    parser.add_argument("--self_test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        run_self_test()
        return

    from benchmark_rag_retrieval import ChunkStore, EMBED_CONFIGS, GENERIC_TITLES, RERANKER_CONFIGS, free_gpu, sudachi_tokenize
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
    rk4, _, best_prim_by_qid, best_partner_by_qid = score_ltr_v4_with_prim_and_partner(
        b4, cc3["rows_by_qid"], cc3["pair_candidates_by_qid"],
        [it["q_id"] for it in all_eval], doc_ruri_pool=cc3.get("doc_ruri_pool"),
    )

    all_cids = sorted({c for it in all_eval for c in rk4.get(it["q_id"], [])})
    store = ChunkStore(os.path.join(args.local_data, "data", "chunks"), os.path.join(args.local_data, "index"))
    cmap = {int(c["chunk_id"]): c for c in store.get_chunks(all_cids)}
    store.close()

    # Build win2 & win3 once per unique chunk_id
    win_cache: Dict[int, Dict[int, Tuple[List[Tuple[int, int]], List[Tuple[int, ...]], List[str]]]] = {2: {}, 3: {}}
    u_texts_by_w: Dict[int, List[str]] = {2: [], 3: []}
    t2i_by_w: Dict[int, Dict[str, int]] = {2: {}, 3: {}}
    c2w_by_w: Dict[int, Dict[int, List[int]]] = {2: {}, 3: {}}
    for ws in (2, 3):
        for cid, co in cmap.items():
            spans, w_idxs, w_texts = build_chunk_windows(co, win_size=ws)
            win_cache[ws][cid] = (spans, w_idxs, w_texts)
            mapped = []
            for wt in w_texts:
                if wt not in t2i_by_w[ws]:
                    t2i_by_w[ws][wt] = len(u_texts_by_w[ws])
                    u_texts_by_w[ws].append(wt)
                mapped.append(t2i_by_w[ws][wt])
            c2w_by_w[ws][cid] = mapped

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

    print(
        f"[Pilot14C] Eval={len(all_eval)} | unique_cids={len(cmap):,} | "
        f"win2={len(u_texts_by_w[2]):,} win3={len(u_texts_by_w[3]):,} | queries={len(unique_q_texts):,}",
        flush=True,
    )

    # 1. Ruri Bi-Encoder embeddings for win2 & win3
    ruri_q = encode_texts_with_spec(unique_q_texts, EMBED_CONFIGS["ruri"], EMBED_CONFIGS["ruri"]["query_prefix"], batch_size=128)
    ruri_w = {
        ws: encode_texts_with_spec(u_texts_by_w[ws], EMBED_CONFIGS["ruri"], "検索文書: ", batch_size=128)
        for ws in (2, 3)
    }

    # 2. FT-Ruri Cross-Encoder (`max_length=512`) scores for unique (q, win2_text) pairs
    ce_pairs_meta: List[Tuple[int, int]] = []
    seen_ce: Set[Tuple[int, int]] = set()
    for it in all_eval:
        qid, q1 = it["q_id"], it["question"]
        q_idxs = [q_to_idx[q1]] + [q_to_idx[q] for q in p2_qs_by_qid.get(qid, []) if q and q != "NONE" and q in q_to_idx]
        for cid in rk4.get(qid, []):
            spans, _, _ = win_cache[2][cid]
            if len(spans) <= 2:
                continue
            for wi_g in c2w_by_w[2][cid]:
                for qi in q_idxs:
                    pair = (qi, wi_g)
                    if pair not in seen_ce:
                        seen_ce.add(pair)
                        ce_pairs_meta.append(pair)

    ruri_spec = {**_resolve_ruri_reranker_spec(RERANKER_CONFIGS["ruri"], args.p2_ruri_dir), "max_length": 512, "batch_size": 256}
    ce_qs = [unique_q_texts[qi] for qi, _ in ce_pairs_meta]
    ce_ps = [u_texts_by_w[2][wi_g] for _, wi_g in ce_pairs_meta]
    ce_scores_l = score_reranker_pairs_gpu_fast(ruri_spec, ce_qs, ce_ps, batch_size=1024, num_workers=4, label="Pilot14C:FTRuri-Win2-512")
    ce_lookup = {pair: float(sc) for pair, sc in zip(ce_pairs_meta, ce_scores_l)}
    del ce_qs, ce_ps, ce_pairs_meta
    free_gpu()
    if ce_scores_l:
        arr_ce = np.sort(np.asarray(ce_scores_l, dtype=np.float32))
        qs_ce = [round(float(arr_ce[int(q * (len(arr_ce) - 1))]), 3) for q in (0.1, 0.25, 0.5, 0.75, 0.9)]
        print(f"[Pilot14C] FT-Ruri Win2 CE quantiles (10/25/50/75/90%): {qs_ce}", flush=True)
    del ce_scores_l

    variants = [
        # (name, mode, win_size, bridge_win, keep_lead, margin_delta, protect_mode, tail_mode, drop_thresh)
        ("A_Full_Baseline", "none", 3, False, False, 0.0, "all", "none", None),
        ("B_Ruri_Win3_Top1Q1_Q2", "ruri", 3, False, False, 0.0, "none", "none", None),
        ("C_Ruri_Win2_Top1Q1_Q2", "ruri", 2, False, False, 0.0, "none", "none", None),
        ("D_Ruri_Win2_BridgeWin", "ruri", 2, True, False, 0.0, "none", "none", None),
        ("E_FTRuriCE_Win2_BridgeW", "ft_ruri", 2, True, False, 0.0, "none", "none", None),
        ("F_FTRuriCE_Win2_LeadMarg", "ft_ruri", 2, True, True, 0.6, "none", "none", None),
        ("G_Top2Full_TailWin2_PrimL", "ft_ruri", 2, True, False, 0.0, "top2_and_prim", "prim_last", None),
        ("H_PairTail_DropLowCE", "ft_ruri", 2, True, False, 0.0, "pair", "pair_last", args.ce_drop_thresh),
    ]

    mega_prompts: List[str] = []
    mega_ctxs: List[List[Dict[str, Any]]] = []
    slices: Dict[str, Tuple[int, int, Dict[str, Any]]] = {}

    for vname, mode, ws, br_win, keep_lead, margin_d, prot_mode, tail_mode, drop_th in variants:
        st = len(mega_prompts)
        orig_chars = pruned_chars = prim_orig = prim_kept = br_orig = br_kept = kept_chunks_tot = orig_chunks_tot = 0
        for it in all_eval:
            qid, q1 = it["q_id"], it["question"]
            qs2 = [q for q in p2_qs_by_qid.get(qid, []) if q and q != "NONE"]
            qi1 = q_to_idx[q1]
            qi2s = [q_to_idx[q] for q in qs2 if q in q_to_idx]

            base_cids = list(rk4.get(qid, []))
            bp = best_prim_by_qid.get(qid)
            b_part = best_partner_by_qid.get(qid)
            if prot_mode == "all":
                full_protect = set(base_cids)
            elif prot_mode == "top2_and_prim":
                full_protect = set(base_cids[:2]) | ({bp} if bp is not None else set())
            elif prot_mode == "pair":
                pair_set = {c for c in (bp, b_part) if c is not None}
                full_protect = pair_set if len(pair_set) >= 2 else set(base_cids[:2])
            else:
                full_protect = set()

            if tail_mode == "prim_last" and bp is not None:
                ordered_cids = order_with_tail_chunks(base_cids, [bp])
            elif tail_mode == "pair_last" and bp is not None:
                ordered_cids = order_with_tail_chunks(base_cids, [b_part, bp] if b_part is not None else [bp])
            else:
                ordered_cids = base_cids

            titles_by_cid = {c: clean_title(cmap[c].get("title", "")) for c in ordered_cids if c in cmap}
            q_diff_t = q_diff_toks_by_qid.get(qid, set())

            ctxs_v: List[Dict[str, Any]] = []
            pruned_by_cid: Dict[int, str] = {}
            for cid in ordered_cids:
                co = cmap.get(cid)
                if not co:
                    continue
                orig_txt = str(co["text"])
                if mode == "none" or cid in full_protect:
                    new_txt: Optional[str] = orig_txt
                else:
                    spans, w_idxs, _ = win_cache[ws][cid]
                    w_row_ids = c2w_by_w[ws][cid]
                    if not w_row_ids or len(spans) <= ws:
                        new_txt = orig_txt
                    else:
                        if mode == "ruri":
                            q1_sc = ruri_w[ws][w_row_ids] @ ruri_q[qi1]
                            q2_sc_l = [ruri_w[ws][w_row_ids] @ ruri_q[qi] for qi in qi2s]
                        else:
                            q1_sc = np.array([ce_lookup.get((qi1, wi_g), -8.0) for wi_g in w_row_ids], dtype=np.float32)
                            q2_sc_l = [np.array([ce_lookup.get((qi, wi_g), -8.0) for wi_g in w_row_ids], dtype=np.float32) for qi in qi2s]

                        br_terms: Optional[Set[str]] = None
                        if br_win:
                            other_t = {
                                t for oc, t in titles_by_cid.items()
                                if oc != cid and len(t) >= 3 and t not in generic_ban
                            }
                            br_terms = other_t | q_diff_t

                        allow_drop = (drop_th is not None) and (cid not in full_protect) and (len(ctxs_v) + (len(ordered_cids) - ordered_cids.index(cid)) > 3)
                        new_txt = select_pruned_chunk_text_v2(
                            co, spans, w_idxs, q1_sc, q2_sc_l, win_size=ws,
                            bridge_terms=br_terms, keep_lead=keep_lead,
                            score_threshold=drop_th, margin_delta=margin_d,
                            allow_drop_chunk=allow_drop,
                        )
                orig_chars += len(orig_txt)
                if new_txt is not None:
                    pruned_chars += len(new_txt)
                    pruned_by_cid[int(cid)] = new_txt
                    ctxs_v.append({"chunk_id": int(cid), "title": co["title"], "text": new_txt})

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

        slices[vname] = (
            st, len(mega_prompts),
            {
                "char_ratio": round(pruned_chars / max(1, orig_chars), 4),
                "avg_k": round(kept_chunks_tot / max(1, len(all_eval)), 2),
                "orig_avg_k": round(orig_chunks_tot / max(1, len(all_eval)), 2),
                "prim_ans_kept": prim_kept,
                "prim_ans_orig": prim_orig,
                "bridge_ent_kept": br_kept,
                "bridge_ent_orig": br_orig,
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
        fb_all = flips_b.get("overall", {})
        fb_bs = flips_b.get("bridge_strict", {})
        print(
            f"  [{vname:25s}] chars={cstats['char_ratio']:.3f} k={cstats['avg_k']:.2f} "
            f"prim={cstats['prim_ans_kept']}/{cstats['prim_ans_orig']} br={cstats['bridge_ent_kept']}/{cstats['bridge_ent_orig']} | "
            f"joint={sm['dual_joint']:.4f} EM={sm['dual_em']:.4f} CID={sm['dual_prim_cid']:.4f} | "
            f"AxA=({sm['ax_a_em']:.4f}/{sm['ax_a_cid']:.4f}) | AxB=({sm['ax_b_em']:.4f}/{sm['ax_b_cid']:.4f}, "
            f"bs={sm['ax_b_bs_em']:.4f}, cd={sm['ax_b_cmp_cd_em']:.4f}/{sm['ax_b_cmp_cd_cid']:.4f}) | "
            f"AxB_EM(+{fb_all.get('em_gain', 0)}/-{fb_all.get('em_loss', 0)}) bs_EM(+{fb_bs.get('em_gain', 0)}/-{fb_bs.get('em_loss', 0)})",
            flush=True,
        )

    out_json = os.path.join(args.out_dir, "pilot_step14c_summary.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump({"model_dir": args.model_dir, "results": results, "elapsed_sec": round(time.time() - t0, 2)}, f, ensure_ascii=False, indent=2)
    print(f"\n[Done] Pilot 14C v2 complete ({time.time() - t0:.1f}s) -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
