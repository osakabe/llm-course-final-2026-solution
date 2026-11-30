#!/usr/bin/env python3
"""
Phase 14F: Direct Staircase GRPO from `FooterFull_Seed42` (No SFT Regression) + Real `train_holdout` LTR_v4_C3.

Avoids `AdaptSFT`'s `-3.0pt` single_hop CID drop (`0.8013` in Step 14E) by starting GRPO directly
from `FooterFull_Seed42/merged` (`0.8060` @ `L_plus_K10_Cap6`) and combining:
  1. Real `LTR_v4_C3` x `L_plus_K10_Cap6` trajectories mined from `c3_features_full_train.pkl`
     `train_holdout` (4,000 items: `single_hop` 1,000 + `bridge_strict` 184 + sampled `bridge_normal` 1,200),
     title-disjoint and question-disjoint verified against both `eval_b` and `eval_a`.
  2. Balanced `step14d_grpo_train.jsonl` (`comparison_yesno <= 250`, `comparison_cross_date` 2.0x,
     `comparison_same_pred` 1.5x, `bridge_strict` 1.35x, all `single_hop` & `bridge_normal`).
  3. Cached vLLM `Pass@6` boundary filtering (`T=0.90`, `reward_spread >= 1e-4`), Deepened-CID
     Staircase GRPO (`kl_beta=0.035`, `grpo_lr=1.0e-5`), WiSE-FT Soups (plus cross-soup with
     `AdaptGRPO_14E`), and 1,650-item Dual-Axis Evaluation under `L_plus_K10_Cap6`.

Compliance (Rule 6.2): Never prints or logs raw QA text, titles, or chunk contents.
"""

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")

import argparse
from collections import Counter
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

from benchmark_rag_retrieval import ChunkStore, GENERIC_TITLES, RERANKER_CONFIGS, free_gpu  # noqa: E402
from pilot_step12a_zero_train_prompt_and_slot import format_prompt_variant  # noqa: E402
from pilot_step14a_fresh_08b_8k_ablation import ensure_local_bm25_and_chunks  # noqa: E402
from pilot_step14c_gated_variants import (  # noqa: E402
    decide_struct_bridge_gate,
    extract_ltr_v4_routing_signals,
)
from pilot_step14c_window_pruning import (  # noqa: E402
    DEFAULT_GENERIC_TITLES,
    build_chunk_windows,
    order_with_tail_chunks,
    select_pruned_chunk_text_v2,
)
from prepare_answerer_v2_step6 import (  # noqa: E402
    DEFAULT_P2_RURI_RERANKER,
    _resolve_ruri_reranker_spec,
    extract_eval_titles,
    load_jsonl,
)
from prepare_answerer_v3_step8 import resolve_existing_path  # noqa: E402
from prepare_natural_qa_corpus_match import clean_title  # noqa: E402
from prepare_p1_answerer_data import _sudachi_tok, score_reranker_pairs_gpu_fast  # noqa: E402
from step14d_2_train_lplus_sft_grpo import (  # noqa: E402
    _train_staircase_grpo,
    build_lplus_m25_eval_bundle,
    evaluate_models_lplus_m25,
)
from step14e_train_fixed_lplus_sft_grpo import filter_active_grpo_rows_pass6  # noqa: E402
from train_answerer_v3_grpo_step8 import build_wise_ft_soup_ans  # noqa: E402
from upload_phase6_hf import fetch_base_qwen_config  # noqa: E402


DEFAULT_TRAIN_POOL = (
    "/content/drive/MyDrive/llm2026-final/Productions20261118/"
    "Phase4_train_p3_q2_grpo/Phase4_train_p3_q2_grpo/production_v3_train_splits/rag_ltr_train_pool.jsonl"
)


def _norm_q(s: str) -> str:
    return " ".join(str(s or "").split()).lower()


def load_answer_and_eval_leak_maps(
    answer_sources: Sequence[str],
    eval_paths: Sequence[str],
) -> Tuple[Dict[str, str], Set[str], Set[str]]:
    """Load `q_id -> gold_answer` map and forbidden eval titles/questions."""
    ans_by_qid: Dict[str, str] = {}
    for p in answer_sources:
        if not p or not os.path.isfile(p):
            continue
        with open(p, encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if not s:
                    continue
                obj = json.loads(s)
                qid = str(obj.get("q_id") or "")
                ans = obj.get("answer")
                if ans is None:
                    ans = obj.get("gold_answer")
                if qid and ans is not None and str(ans).strip():
                    ans_by_qid.setdefault(qid, str(ans).strip())

    forbidden_titles = extract_eval_titles(eval_paths)
    forbidden_qs: Set[str] = set()
    for p in eval_paths:
        if not p or not os.path.isfile(p):
            continue
        for it in load_jsonl(p):
            q = (it.get("question") or "").strip()
            if q:
                forbidden_qs.add(_norm_q(q))
    return ans_by_qid, forbidden_titles, forbidden_qs


def sample_clean_c3_holdout_items(
    holdout_items: Sequence[Dict[str, Any]],
    ans_by_qid: Dict[str, str],
    forbidden_titles: Set[str],
    forbidden_qs: Set[str],
    max_bn: int = 1200,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Select leak-free `train_holdout` items (`single_hop` + `bridge_strict` + sampled `bridge_normal`)."""
    rng = random.Random(seed)
    clean_sh, clean_bs, clean_bn = [], [], []
    for it in holdout_items:
        qid = str(it.get("q_id") or "")
        q = (it.get("question") or "").strip()
        if not qid or qid not in ans_by_qid or _norm_q(q) in forbidden_qs:
            continue
        ts = {clean_title(t) for t in it.get("supporting_titles", []) if t}
        if ts & forbidden_titles:
            continue
        if it.get("primary_chunk_id") is None:
            continue
        qt = str(it.get("q_type", ""))
        item_c = {**it, "gold_answer": ans_by_qid[qid]}
        if qt == "single_hop":
            clean_sh.append(item_c)
        elif qt == "bridge_strict":
            clean_bs.append(item_c)
        elif qt == "bridge_normal":
            clean_bn.append(item_c)
    rng.shuffle(clean_bn)
    out = clean_sh + clean_bs + (clean_bn[:max_bn] if max_bn >= 0 else clean_bn)
    rng.shuffle(out)
    return out


def build_c3_holdout_lplus_grpo_rows(
    c3_feat_pkl: str,
    ltr_v4_bundle_path: str,
    local_data: str,
    p2_ruri_dir: str,
    answer_sources: Sequence[str],
    eval_paths: Sequence[str],
    cache_jsonl: str,
    max_bn: int = 1200,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Render `train_holdout` real LTR_v4_C3 candidates into exact `L_plus_K10_Cap6` GRPO prompts."""
    if os.path.isfile(cache_jsonl):
        rows = load_jsonl(cache_jsonl)
        if rows:
            print(f"[Step14F-C3Holdout] Loaded cached {len(rows):,} holdout GRPO rows from {cache_jsonl}", flush=True)
            return rows

    with open(c3_feat_pkl, "rb") as f:
        c3 = pickle.load(f)
    with open(ltr_v4_bundle_path, "rb") as f:
        b4 = pickle.load(f)

    holdout_raw = [it for it in c3["items"] if it.get("_split") == "train_holdout"]
    ans_by_qid, forbidden_titles, forbidden_qs = load_answer_and_eval_leak_maps(answer_sources, eval_paths)
    sel_items = sample_clean_c3_holdout_items(
        holdout_raw, ans_by_qid, forbidden_titles, forbidden_qs, max_bn=max_bn, seed=seed,
    )
    print(f"[Step14F-C3Holdout] Clean holdout items selected: {len(sel_items):,}/{len(holdout_raw):,}", flush=True)
    if not sel_items:
        return []

    sel_qids = [it["q_id"] for it in sel_items]
    sigs_by_qid = extract_ltr_v4_routing_signals(
        b4, c3["rows_by_qid"], c3["pair_candidates_by_qid"], sel_qids,
        doc_ruri_pool=c3.get("doc_ruri_pool"), with_k10=True,
    )
    all_cids = sorted({
        c for qid in sel_qids
        for c in (sigs_by_qid.get(qid, {}).get("k10", {}).get("base_cids") or sigs_by_qid.get(qid, {}).get("base_cids", []))
    })
    store = ChunkStore(os.path.join(local_data, "data", "chunks"), os.path.join(local_data, "index"))
    cmap = {int(c["chunk_id"]): c for c in store.get_chunks(all_cids)}
    store.close()

    p2_qs_by_qid = c3.get("p2_queries_by_qid", {})
    win_cache, c2w_map, u_win_texts, w_text_to_idx = {}, {}, [], {}
    for cid in all_cids:
        if cid not in cmap:
            continue
        spans, win_idxs, win_texts = build_chunk_windows(cmap[cid], win_size=2)
        win_cache[cid] = (spans, win_idxs, win_texts)
        ids_w = []
        for wt in win_texts:
            if wt not in w_text_to_idx:
                w_text_to_idx[wt] = len(u_win_texts)
                u_win_texts.append(wt)
            ids_w.append(w_text_to_idx[wt])
        c2w_map[cid] = ids_w

    u_q_texts, q_to_idx = [], {}
    for it in sel_items:
        for q in [it["question"]] + [x for x in p2_qs_by_qid.get(it["q_id"], []) if x and x != "NONE"]:
            if q not in q_to_idx:
                q_to_idx[q] = len(u_q_texts)
                u_q_texts.append(q)

    ce_pairs_meta, seen_ce = [], set()
    for it in sel_items:
        qid, q1 = it["q_id"], it["question"]
        q_idxs = [q_to_idx[q1]] + [q_to_idx[q] for q in p2_qs_by_qid.get(qid, []) if q and q != "NONE" and q in q_to_idx]
        cids_q = sigs_by_qid.get(qid, {}).get("k10", {}).get("base_cids") or sigs_by_qid.get(qid, {}).get("base_cids", [])
        for cid in cids_q:
            if cid not in win_cache or len(win_cache[cid][0]) <= 2:
                continue
            for wi_g in c2w_map[cid]:
                for qi in q_idxs:
                    pair = (qi, wi_g)
                    if pair not in seen_ce:
                        seen_ce.add(pair)
                        ce_pairs_meta.append(pair)

    ruri_spec = {**_resolve_ruri_reranker_spec(RERANKER_CONFIGS["ruri"], p2_ruri_dir), "max_length": 512, "batch_size": 256}
    ce_scores = score_reranker_pairs_gpu_fast(
        ruri_spec, [u_q_texts[qi] for qi, _ in ce_pairs_meta],
        [u_win_texts[wi] for _, wi in ce_pairs_meta], batch_size=1024, num_workers=4, label="Step14F:HoldoutWin2",
    )
    ce_lookup = {pair: float(sc) for pair, sc in zip(ce_pairs_meta, ce_scores)}
    free_gpu()

    generic_ban = set(GENERIC_TITLES) | DEFAULT_GENERIC_TITLES
    q1_tok_cache: Dict[str, Set[str]] = {}
    out_rows: List[Dict[str, Any]] = []
    for it in sel_items:
        qid, q1 = it["q_id"], it["question"]
        if q1 not in q1_tok_cache:
            q1_tok_cache[q1] = set(_sudachi_tok(q1))
        q2_toks: Set[str] = set()
        for q2 in p2_qs_by_qid.get(qid, []):
            if q2 and q2 != "NONE":
                q2_toks.update(_sudachi_tok(q2))
        q_diff_t = {t for t in (q2_toks - q1_tok_cache[q1]) if t not in generic_ban and (len(t) >= 3 or not t.isdigit())}

        sig = sigs_by_qid.get(qid, {})
        sub = sig.get("k10", sig)
        base_cids = list(sub.get("base_cids", []))
        bp, b_part = sub.get("best_prim"), sub.get("best_partner")
        p2_on = bool(sig.get("pass2_active"))
        sh_on = decide_struct_bridge_gate({**sig, **sub}, q1, cmap, q_diff_t, pair_prob_thresh=0.40)

        if sh_on:
            pair_set = {c for c in (bp, b_part) if c is not None}
            full_protect = pair_set if len(pair_set) >= 2 else set(base_cids[:2])
            ordered_cids = order_with_tail_chunks(base_cids, [b_part, bp] if b_part is not None else [bp])
            keep_lead, margin_d, min_chunks, protect_for_drop = False, 0.0, 3, full_protect
        elif p2_on:
            full_protect, ordered_cids = set(), base_cids
            keep_lead, margin_d, min_chunks, protect_for_drop = True, 0.6, 2, set(base_cids[:2])
        else:
            full_protect, ordered_cids = set(), base_cids
            keep_lead, margin_d, min_chunks, protect_for_drop = True, 0.6, 3, set(base_cids[:3])

        cap_max_k = 6 if p2_on else 99
        qi1 = q_to_idx[q1]
        qi2s = [q_to_idx[q] for q in p2_qs_by_qid.get(qid, []) if q and q != "NONE" and q in q_to_idx]
        titles_by_cid = {c: clean_title(cmap[c].get("title", "")) for c in ordered_cids if c in cmap}

        ctxs_v: List[Dict[str, Any]] = []
        max_ce_by_cid: Dict[int, float] = {}
        for pos_i, cid in enumerate(ordered_cids):
            co = cmap.get(cid)
            if not co:
                continue
            orig_txt = str(co["text"])
            if cid in full_protect:
                new_txt: Optional[str] = orig_txt
                max_ce_by_cid[int(cid)] = 99.0
            else:
                spans, w_idxs, _ = win_cache[cid]
                w_row_ids = c2w_map[cid]
                if not w_row_ids or len(spans) <= 2:
                    new_txt = orig_txt
                    max_ce_by_cid[int(cid)] = 0.0
                else:
                    q1_sc = np.array([ce_lookup.get((qi1, wi_g), -8.0) for wi_g in w_row_ids], dtype=np.float32)
                    q2_sc_l = [np.array([ce_lookup.get((qi, wi_g), -8.0) for wi_g in w_row_ids], dtype=np.float32) for qi in qi2s]
                    c_best = float(q1_sc.max()) if len(q1_sc) else 0.0
                    for qsa in q2_sc_l:
                        if len(qsa):
                            c_best = max(c_best, float(qsa.max()))
                    max_ce_by_cid[int(cid)] = c_best
                    other_t = {t for oc, t in titles_by_cid.items() if oc != cid and len(t) >= 3 and t not in generic_ban}
                    rem = len(ordered_cids) - pos_i - 1
                    allow_drop = (cid not in protect_for_drop) and (len(ctxs_v) + rem >= min_chunks)
                    new_txt = select_pruned_chunk_text_v2(
                        co, spans, w_idxs, q1_sc, q2_sc_l, win_size=2,
                        bridge_terms=(other_t | q_diff_t), keep_lead=keep_lead,
                        score_threshold=-2.5, margin_delta=margin_d, allow_drop_chunk=allow_drop,
                    )
            if new_txt is not None:
                ctxs_v.append({"chunk_id": int(cid), "title": co["title"], "text": new_txt})

        if len(ctxs_v) > cap_max_k:
            unprot = [i for i, cc in enumerate(ctxs_v) if cc["chunk_id"] not in protect_for_drop]
            unprot_sorted = sorted(unprot, key=lambda i: max_ce_by_cid.get(ctxs_v[i]["chunk_id"], 0.0))
            drop_idxs = set(unprot_sorted[: len(ctxs_v) - cap_max_k])
            ctxs_v = [cc for i, cc in enumerate(ctxs_v) if i not in drop_idxs]

        prim_cid = int(it["primary_chunk_id"])
        kept_cids = [int(c["chunk_id"]) for c in ctxs_v]
        if prim_cid not in kept_cids:
            continue

        out_rows.append({
            "q_id": qid,
            "q_type": str(it["q_type"]),
            "source": "c3_train_holdout",
            "is_unanswerable": 0,
            "gold_answer": str(it["gold_answer"]),
            "gold_cid": prim_cid,
            "supporting_chunk_ids": [int(c) for c in it.get("supporting_chunk_ids", [])],
            "allowed_cids": kept_cids,
            "prompt": format_prompt_variant(q1, ctxs_v, "p3_footer_sandwich"),
        })

    os.makedirs(os.path.dirname(cache_jsonl), exist_ok=True)
    with open(cache_jsonl, "w", encoding="utf-8") as f:
        for r in out_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(
        f"[Step14F-C3Holdout] Built {len(out_rows):,} clean GRPO rows "
        f"| types={dict(Counter(r['q_type'] for r in out_rows))}",
        flush=True,
    )
    return out_rows


def balance_14f_grpo_pool(
    step14d_grpo_rows: Sequence[Dict[str, Any]],
    c3_holdout_rows: Sequence[Dict[str, Any]],
    max_yesno: int = 250,
    bs_mult: float = 1.35,
    cmp_cd_mult: float = 2.0,
    cmp_sp_mult: float = 1.5,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Combine balanced `step14d_grpo_train` with real `train_holdout` LTR_v4_C3 rows (deduped by q_id)."""
    rng = random.Random(seed)
    by_type: Dict[str, List[Dict[str, Any]]] = {}
    seen_qids: Set[str] = set()
    for r in c3_holdout_rows:
        seen_qids.add(str(r.get("q_id", "")))
    out: List[Dict[str, Any]] = list(c3_holdout_rows)

    for r in step14d_grpo_rows:
        qid = str(r.get("q_id", ""))
        if qid in seen_qids:
            continue
        by_type.setdefault(str(r.get("q_type", "unknown")), []).append(r)

    def _add_scaled(lst: List[Dict[str, Any]], mult: float) -> None:
        c_list = list(lst)
        rng.shuffle(c_list)
        n_rep = int(mult)
        rem = int(round((mult - n_rep) * len(c_list)))
        for _ in range(n_rep):
            out.extend(c_list)
        out.extend(c_list[:rem])

    for qt, lst in by_type.items():
        rng.shuffle(lst)
        if qt == "comparison_yesno":
            out.extend(lst[:max_yesno])
        elif qt == "bridge_strict":
            _add_scaled(lst, bs_mult)
        elif qt == "comparison_cross_date":
            _add_scaled(lst, cmp_cd_mult)
        elif qt == "comparison_same_pred":
            _add_scaled(lst, cmp_sp_mult)
        else:
            out.extend(lst)
    rng.shuffle(out)
    return out


def run_self_test() -> None:
    ans_map = {"q1": "東京", "q2": "大阪", "q3": "京都", "q_leak": "奈良"}
    holdout = [
        {"q_id": "q1", "q_type": "single_hop", "question": "Q1?", "primary_chunk_id": 10, "supporting_titles": ["記事A"]},
        {"q_id": "q2", "q_type": "bridge_strict", "question": "Q2?", "primary_chunk_id": 20, "supporting_titles": ["記事B"]},
        {"q_id": "q3", "q_type": "bridge_normal", "question": "Q3?", "primary_chunk_id": 30, "supporting_titles": ["記事C"]},
        {"q_id": "q_leak", "q_type": "single_hop", "question": "LeakQ?", "primary_chunk_id": 40, "supporting_titles": ["禁止記事"]},
    ]
    sel = sample_clean_c3_holdout_items(holdout, ans_map, {"禁止記事"}, {"leakq?"}, max_bn=10, seed=42)
    assert {x["q_id"] for x in sel} == {"q1", "q2", "q3"}

    s14d = (
        [{"q_id": f"yn_{i}", "q_type": "comparison_yesno"} for i in range(40)]
        + [{"q_id": f"cd_{i}", "q_type": "comparison_cross_date"} for i in range(10)]
        + [{"q_id": "q1", "q_type": "single_hop"}]  # dup qid skipped
    )
    bal = balance_14f_grpo_pool(s14d, sel, max_yesno=10, bs_mult=1.0, cmp_cd_mult=2.0, cmp_sp_mult=1.0, seed=42)
    c = Counter(r["q_type"] for r in bal)
    assert c["comparison_yesno"] == 10 and c["comparison_cross_date"] == 20 and c["single_hop"] == 1
    print("STEP14F_DIRECT_GRPO_C3_SELF_TEST_PASSED", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 14F: Direct GRPO on FooterFull_Seed42 + C3 train_holdout")
    parser.add_argument(
        "--init_model_dir",
        default="/content/drive/MyDrive/llm2026-final/Productions20261118/Phase7_Next_Steps/step14_full_footer_answerer_out/FooterFull_Seed42/merged",
    )
    parser.add_argument(
        "--step14e_grpo_dir",
        default="/content/drive/MyDrive/llm2026-final/Productions20261118/Phase7_Next_Steps/step14e_out/AdaptGRPO/merged",
    )
    parser.add_argument(
        "--data_dir",
        default="/content/drive/MyDrive/llm2026-final/Productions20261118/Phase7_Next_Steps/step14d_lplus_data",
    )
    parser.add_argument(
        "--out_dir",
        default="/content/drive/MyDrive/llm2026-final/Productions20261118/Phase7_Next_Steps/step14f_out",
    )
    parser.add_argument(
        "--eval_b",
        default="/content/drive/MyDrive/llm2026-final/Productions20261118/Phase4_train_p3_q2_grpo/Phase4_train_p3_q2_grpo/rag_eval_1200.jsonl",
    )
    parser.add_argument("--eval_nat", default="")
    parser.add_argument("--train_pool", default=DEFAULT_TRAIN_POOL)
    parser.add_argument("--local_data", default="/content/rag_data")
    parser.add_argument(
        "--c3_feat_pkl",
        default="/content/drive/MyDrive/llm2026-final/Productions20261118/Phase7_Next_Steps/step13_c3_features_out/c3_features_full_train.pkl",
    )
    parser.add_argument(
        "--ltr_v4_bundle",
        default="/content/drive/MyDrive/llm2026-final/Productions20261118/Phase7_Next_Steps/step13_ltr_v4_out/ltr_v4_bundle.pkl",
    )
    parser.add_argument("--p2_ruri_dir", default=DEFAULT_P2_RURI_RERANKER)
    parser.add_argument("--ruri_win_cache", default="")
    parser.add_argument("--eval_p2_k", type=int, default=10)
    parser.add_argument("--eval_cap_k", type=int, default=6)
    parser.add_argument("--holdout_max_bn", type=int, default=1200)
    parser.add_argument("--grpo_epochs", type=int, default=1)
    parser.add_argument("--grpo_micro_batch", type=int, default=4)
    parser.add_argument("--grpo_grad_accum", type=int, default=4)
    parser.add_argument("--group_size", type=int, default=6)
    parser.add_argument("--logprob_chunk_size", type=int, default=4)
    parser.add_argument("--grpo_lr", type=float, default=1.0e-5)
    parser.add_argument("--kl_beta", type=float, default=0.035)
    parser.add_argument("--temperature", type=float, default=0.90)
    parser.add_argument("--grpo_max_prompt_len", type=int, default=3584)
    parser.add_argument("--max_new_tokens", type=int, default=72)
    parser.add_argument("--grpo_eval_steps", type=int, default=40)
    parser.add_argument("--lora_r", type=int, default=16)
    parser.add_argument("--lora_alpha", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval_only", action="store_true")
    parser.add_argument("--no_download", action="store_true")
    parser.add_argument("--self_test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        run_self_test()
        return

    import torch

    t0 = time.time()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)
    ensure_local_bm25_and_chunks(args.local_data, download_if_missing=not args.no_download)

    eval_nat_path = args.eval_nat or resolve_existing_path([
        "/content/drive/MyDrive/llm2026-final/Productions20261118/Phase7_Next_Steps/features_natural_core/natural_qa_matched_v1/eval_natural_core.jsonl",
        "/content/drive/MyDrive/llm2026-final/Productions20261118/Phase7_Next_Steps/natural_qa_matched_v1/eval_natural_core.jsonl",
    ])
    nat_extra_path = resolve_existing_path([
        "/content/drive/MyDrive/llm2026-final/Productions20261118/Phase7_Next_Steps/features_natural_core/natural_qa_matched_v1/train_natural_qa_extra.jsonl",
        "/content/drive/MyDrive/llm2026-final/Productions20261118/Phase7_Next_Steps/natural_qa_matched_v1/train_natural_qa_extra.jsonl",
    ])

    grpo_ckpt_dir = os.path.join(args.out_dir, "_best_direct_grpo_adapter")
    grpo_merged_dir = os.path.join(args.out_dir, "DirectGRPO_14F", "merged")
    base_cond_cfg = fetch_base_qwen_config()

    if args.eval_only and os.path.isfile(os.path.join(grpo_merged_dir, "model.safetensors")):
        print(f"[Step14F] Reusing {grpo_merged_dir}", flush=True)
        grpo_best_step, grpo_best_score, grpo_hist = -1, -1.0, []
    else:
        holdout_rows = build_c3_holdout_lplus_grpo_rows(
            args.c3_feat_pkl, args.ltr_v4_bundle, args.local_data, args.p2_ruri_dir,
            answer_sources=[args.train_pool, nat_extra_path],
            eval_paths=[args.eval_b, eval_nat_path],
            cache_jsonl=os.path.join(args.out_dir, "c3_holdout_lplus_grpo.jsonl"),
            max_bn=args.holdout_max_bn, seed=args.seed,
        )
        s14d_grpo_tr = load_jsonl(os.path.join(args.data_dir, "step14d_grpo_train.jsonl"))
        grpo_va_rows = load_jsonl(os.path.join(args.data_dir, "step14d_grpo_val.jsonl"))
        grpo_bal = balance_14f_grpo_pool(s14d_grpo_tr, holdout_rows, seed=args.seed)
        grpo_active = filter_active_grpo_rows_pass6(
            args.init_model_dir, grpo_bal, os.path.join(args.out_dir, "active_grpo_14f_pass6_cache.json"),
            temperature=args.temperature, pass_n=args.group_size,
        )
        print(
            f"[Step14F-GRPO] Pool={len(grpo_bal):,} -> Active={len(grpo_active):,} "
            f"| types={dict(Counter(r['q_type'] for r in grpo_active))}",
            flush=True,
        )
        grpo_best_step, grpo_best_score, grpo_hist = _train_staircase_grpo(
            args, args.init_model_dir, grpo_active, grpo_va_rows, grpo_ckpt_dir, grpo_merged_dir, base_cond_cfg,
        )

    soup_specs: List[Tuple[float, str, str, str]] = [
        (0.70, grpo_merged_dir, args.init_model_dir, "Soup_14F_GRPO70_Full30"),
        (0.50, grpo_merged_dir, args.init_model_dir, "Soup_14F_GRPO50_Full50"),
        (0.30, grpo_merged_dir, args.init_model_dir, "Soup_14F_GRPO30_Full70"),
    ]
    if os.path.isfile(os.path.join(args.step14e_grpo_dir, "model.safetensors")):
        soup_specs.append((0.50, grpo_merged_dir, args.step14e_grpo_dir, "Soup_14F_50_14E_50"))

    soup_dirs: Dict[str, str] = {}
    for alpha_new, new_d, old_d, sname in soup_specs:
        out_s = os.path.join(args.out_dir, sname)
        soup_dirs[sname] = out_s
        if not (args.eval_only and os.path.isfile(os.path.join(out_s, "model.safetensors"))):
            build_wise_ft_soup_ans(new_d, old_d, None, out_s, alpha_new, base_cond_cfg)

    win_cache_path = args.ruri_win_cache or resolve_existing_path([
        "/content/drive/MyDrive/llm2026-final/Productions20261118/Phase7_Next_Steps/step14d_out/ft_ruri_win2_k10_scores_1650.pkl",
        os.path.join(args.out_dir, f"ft_ruri_win2_k{args.eval_p2_k}_scores_1650.pkl"),
    ])
    eval_items, lplus_prompts, lplus_ctxs, bundle_meta = build_lplus_m25_eval_bundle(
        args.eval_b, eval_nat_path, args.local_data, args.c3_feat_pkl,
        args.ltr_v4_bundle, args.p2_ruri_dir, win_cache_path,
        eval_p2_k=args.eval_p2_k, eval_cap_k=args.eval_cap_k,
    )

    models_to_eval: List[Tuple[str, str]] = [
        ("Baseline_FooterFull_Lplus", args.init_model_dir),
        ("DirectGRPO_14F", grpo_merged_dir),
    ] + [(sname, soup_dirs[sname]) for _, _, _, sname in soup_specs]

    eval_rep = evaluate_models_lplus_m25(models_to_eval, eval_items, lplus_prompts, lplus_ctxs)
    ranked = sorted(eval_rep.items(), key=lambda kv: kv[1].get("dual_joint", 0.0), reverse=True)
    best_name = ranked[0][0] if ranked else ""
    dir_lookup = dict(models_to_eval)

    summary = {
        "init_model_dir": args.init_model_dir,
        "grpo_best_step": grpo_best_step,
        "grpo_best_val_reward": round(float(grpo_best_score), 4),
        "grpo_history": grpo_hist,
        "lplus_bundle_meta": bundle_meta,
        "best_model_name": best_name,
        "best_model_dir": dir_lookup.get(best_name, ""),
        "best_dual_joint": ranked[0][1].get("dual_joint", 0.0) if ranked else 0.0,
        "eval_results": eval_rep,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    out_summary = os.path.join(args.out_dir, "step14f_summary.json")
    with open(out_summary, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"[Step14F] Best={best_name} (dual_joint={summary['best_dual_joint']:.4f}) -> {out_summary}", flush=True)


if __name__ == "__main__":
    main()
