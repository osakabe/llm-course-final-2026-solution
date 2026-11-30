#!/usr/bin/env python3
"""
Phase 15 Step 1: Prepare Full ~53k Native `L_plus_K10_Cap6` SFT Dataset from Complete 50k Pool + Real C3 Holdout.

Builds the leak-free, full-coverage dataset for training a fresh `Qwen3.5-0.8B` (`2fc06364`)
natively in the winning `L_plus_K10_Cap6` inference distribution (`Step 15`):
  1. Assembles all ~50,098 clean records matching `FooterFull_Seed42` (`answerer_v4_sft_train.jsonl`
     35,098 items keeping ALL `comparison_cross_date`, `comparison_same_pred`, `comparison_yesno`,
     `single_hop`, `bridge_*` + `Phase1i` clean 2-hop up to 15,000 items), capping unanswerables
     strictly at `<= 0.9%` (`--max_unans_ratio 0.009`) to prevent false-abstention creep.
  2. Reuses Step 14D cached Q2 queries and FT-Ruri Win2 scores (`step14d_lplus_data/_ckpt/`)
     by `(q_id, cid)` & span-count verification, computing ONLY missing delta items via vLLM Q2
     + FT-Ruri Win2 (`max_length=512`), checkpointed under `--out_dir/_ckpt/`.
  3. Formats SFT items with `15%` Full-Context Replay, Anti-Shortcut Bridge Layout Mix (`58/17/12/13`),
     `I_top3_m25`, Gold-Answer Retention Guard, and `cap_max_k=6` matching production `L_plus_K10_Cap6`.
  4. Merges leak-verified clean `train_holdout` rows rendered with the exact `LTR_v4_C3 x L_plus_K10_Cap6`
     production pipeline (`single_hop`, `bridge_strict`, `bridge_normal`) into the SFT pool and also
     saves `step15_c3_holdout_lplus.jsonl` for downstream real-distribution GRPO.

Compliance (Rule 6.2): Never prints or logs raw QA text, titles, or chunk contents.
"""

import os

os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")

import argparse
from collections import Counter
import json
import pickle
import random
import shutil
import sys
import time
import warnings
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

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

from benchmark_rag_retrieval import RERANKER_CONFIGS, free_gpu  # noqa: E402
from pilot_step12a_zero_train_prompt_and_slot import format_prompt_variant  # noqa: E402
from pilot_step14a_fresh_08b_8k_ablation import ensure_local_bm25_and_chunks  # noqa: E402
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
    parse_answer_prompt,
)
from prepare_answerer_v3_step8 import Q2_BEST_REV, Q2_REPO, resolve_existing_path  # noqa: E402
from prepare_natural_qa_corpus_match import clean_title  # noqa: E402
from prepare_p1_answerer_data import score_reranker_pairs_gpu_fast  # noqa: E402
from prepare_phase2b_q2_sft_data import format_q2_sft_prompt  # noqa: E402
from prepare_q2_v2_step7 import clean_q2_candidate, select_p1_top4_prompt_chunks  # noqa: E402
from step14_train_full_footer_answerer import assemble_full_clean_answerer_pool  # noqa: E402
from step14d_1_prep_lplus_train_data import (  # noqa: E402
    _apply_gold_retention_guard,
    inject_same_article_hard_negatives,
)
from step14f_direct_grpo_c3 import DEFAULT_TRAIN_POOL, build_c3_holdout_lplus_grpo_rows  # noqa: E402


def cap_pool_unanswerable_ratio(
    rows: Sequence[Dict[str, Any]],
    max_unans_ratio: float = 0.009,
    seed: int = 42,
) -> Tuple[List[Dict[str, Any]], int]:
    """Keep all positive rows and cap unanswerables at `<= max_unans_ratio` of final pool."""
    pos = [r for r in rows if int(r.get("is_unanswerable", 0)) == 0]
    unans = [r for r in rows if int(r.get("is_unanswerable", 0)) == 1]
    if max_unans_ratio <= 0.0:
        kept_unans = []
    elif max_unans_ratio >= 1.0:
        kept_unans = list(unans)
    else:
        max_unans = int((len(pos) * max_unans_ratio) / max(1e-6, 1.0 - max_unans_ratio))
        rng = random.Random(seed)
        unans_c = list(unans)
        rng.shuffle(unans_c)
        kept_unans = unans_c[:max_unans]
    dropped = len(unans) - len(kept_unans)
    out = pos + kept_unans
    random.Random(seed + 1).shuffle(out)
    return out, dropped


def load_step14d_reuse_maps(
    ckpt_dir: str,
) -> Tuple[Dict[str, Optional[str]], Dict[str, Set[int]], Dict[Tuple[str, int], Dict[str, Any]]]:
    """Load Step 14D cached Q2 (`q_id -> q2`) and FT-Ruri Win2 (`(q_id, cid) -> scores`) safely."""
    q2_by_qid: Dict[str, Optional[str]] = {}
    win_cids_by_qid: Dict[str, Set[int]] = {}
    win_by_qid_cid: Dict[Tuple[str, int], Dict[str, Any]] = {}

    q2_p = os.path.join(ckpt_dir, "ckpt_q2_queries.pkl")
    if os.path.isfile(q2_p):
        with open(q2_p, "rb") as f:
            raw_q2 = pickle.load(f)
        if isinstance(raw_q2, dict):
            for k, val in raw_q2.items():
                qid = str(k).split("::")[-1]
                if qid not in q2_by_qid:
                    q2_by_qid[qid] = val

    ruri_p = os.path.join(ckpt_dir, "ckpt_ruri_win2.pkl")
    if os.path.isfile(ruri_p):
        with open(ruri_p, "rb") as f:
            raw_r = pickle.load(f)
        if isinstance(raw_r, dict):
            for k, cmap_sc in raw_r.items():
                qid = str(k).split("::")[-1]
                if not isinstance(cmap_sc, dict):
                    continue
                cids_set = win_cids_by_qid.setdefault(qid, set())
                for cid, entry in cmap_sc.items():
                    icid = int(cid)
                    cids_set.add(icid)
                    win_by_qid_cid.setdefault((qid, icid), entry)

    return q2_by_qid, win_cids_by_qid, win_by_qid_cid


def generate_q2_with_reuse(
    rows: Sequence[Dict[str, Any]],
    ckpt_path: str,
    reuse_q2_by_qid: Dict[str, Optional[str]],
    reuse_cids_by_qid: Dict[str, Set[int]],
    q2_repo: str = Q2_REPO,
    q2_rev: str = Q2_BEST_REV,
) -> Tuple[List[Optional[str]], Dict[str, int]]:
    """Generate Q2 for all rows, reusing Step 14D cache when top-4 cids are intact and Step 15 ckpt."""
    ckpt_map: Dict[str, Optional[str]] = {}
    if os.path.isfile(ckpt_path):
        with open(ckpt_path, "rb") as f:
            loaded = pickle.load(f)
        if isinstance(loaded, dict):
            ckpt_map = loaded

    results: List[Optional[str]] = [None] * len(rows)
    missing_prompts: List[str] = []
    prompt_to_idx: Dict[str, int] = {}
    missing_refs: List[Tuple[int, str, str, int]] = []
    n_reused_15 = n_reused_14d = 0

    for i, r in enumerate(rows):
        qid = str(r.get("q_id") or i)
        ctxs, q1 = parse_answer_prompt(r.get("prompt", ""))
        if qid in ckpt_map:
            results[i] = ckpt_map[qid]
            n_reused_15 += 1
            continue

        cmap = {int(c["chunk_id"]): c for c in ctxs}
        base_cids = [int(c["chunk_id"]) for c in ctxs]
        top4 = select_p1_top4_prompt_chunks(base_cids, cmap, title_cap=2, top_n=4)
        top4_cids = {int(c["chunk_id"]) for c in top4}
        if qid in reuse_q2_by_qid and top4_cids and top4_cids.issubset(reuse_cids_by_qid.get(qid, set())):
            val = reuse_q2_by_qid[qid]
            results[i] = val
            ckpt_map[qid] = val
            n_reused_14d += 1
            continue

        p_raw = format_q2_sft_prompt(q1, top4)
        if p_raw not in prompt_to_idx:
            prompt_to_idx[p_raw] = len(missing_prompts)
            missing_prompts.append(p_raw)
        missing_refs.append((i, qid, q1, prompt_to_idx[p_raw]))

    if missing_prompts:
        from transformers import AutoTokenizer
        from vllm import LLM, SamplingParams

        print(
            f"[Prep15] Generating delta Q2 via vLLM for {len(missing_prompts):,} unique prompts "
            f"(items={len(missing_refs):,}, reused_14d={n_reused_14d:,}, reused_15={n_reused_15:,})...",
            flush=True,
        )
        tok = AutoTokenizer.from_pretrained(q2_repo, revision=q2_rev)
        chat_prompts = [
            tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
            for p in missing_prompts
        ]
        llm = LLM(
            model=q2_repo, revision=q2_rev, dtype="bfloat16",
            max_model_len=2048, gpu_memory_utilization=0.80,
            enforce_eager=True, enable_prefix_caching=True,
            limit_mm_per_prompt={"image": 0, "video": 0},
            trust_remote_code=False,
        )
        sp = SamplingParams(temperature=0.0, top_p=1.0, max_tokens=48)
        outs = llm.generate(chat_prompts, sp)
        raw_texts = [o.outputs[0].text if o.outputs else "" for o in outs]
        del llm
        free_gpu()

        for row_i, qid, q1, p_idx in missing_refs:
            c = clean_q2_candidate(raw_texts[p_idx], q1)
            val = None if (not c or c.upper() == "NONE") else c
            results[row_i] = val
            ckpt_map[qid] = val

    os.makedirs(os.path.dirname(ckpt_path), exist_ok=True)
    with open(ckpt_path, "wb") as f:
        pickle.dump(ckpt_map, f, protocol=pickle.HIGHEST_PROTOCOL)
    stats = {
        "total": len(rows),
        "reused_15_ckpt": n_reused_15,
        "reused_14d_ckpt": n_reused_14d,
        "computed_delta_items": len(missing_refs),
        "computed_delta_prompts": len(missing_prompts),
    }
    print(f"[Prep15] Q2 stats: {stats}", flush=True)
    return results, stats


def score_win2_with_reuse(
    rows: Sequence[Dict[str, Any]],
    q2_list: Sequence[Optional[str]],
    ckpt_path: str,
    reuse_q2_by_qid: Dict[str, Optional[str]],
    reuse_win_by_qid_cid: Dict[Tuple[str, int], Dict[str, Any]],
    p2_ruri_dir: str,
    batch_size: int = 1024,
) -> Tuple[List[Dict[int, Dict[str, Any]]], Dict[str, int]]:
    """Score deduplicated (query, win2) pairs, reusing Step 14D span-matched scores and Step 15 ckpt."""
    ckpt_map: Dict[str, Dict[int, Dict[str, Any]]] = {}
    if os.path.isfile(ckpt_path):
        with open(ckpt_path, "rb") as f:
            loaded = pickle.load(f)
        if isinstance(loaded, dict):
            ckpt_map = loaded

    item_scores: List[Dict[int, Dict[str, Any]]] = [{} for _ in range(len(rows))]
    win_cache_by_ck: Dict[Tuple[int, str], Tuple[List[Tuple[int, int]], List[Tuple[int, ...]], List[str]]] = {}
    pair_to_idx: Dict[Tuple[str, str], int] = {}
    pair_qs: List[str] = []
    pair_ps: List[str] = []
    pending_refs: List[Tuple[int, str, int, Tuple[int, str], str, Optional[str]]] = []

    n_reused_15_c = n_reused_14d_c = n_missing_c = 0
    for i, r in enumerate(rows):
        qid = str(r.get("q_id") or i)
        if qid in ckpt_map:
            item_scores[i] = ckpt_map[qid]
            n_reused_15_c += len(ckpt_map[qid])
            continue

        ctxs, q1 = parse_answer_prompt(r.get("prompt", ""))
        q2_a = q2_list[i]
        cur_map: Dict[int, Dict[str, Any]] = {}
        for c in ctxs:
            cid = int(c["chunk_id"])
            ck = (cid, str(c.get("text", "")))
            if ck not in win_cache_by_ck:
                win_cache_by_ck[ck] = build_chunk_windows(c, win_size=2)
            spans, _, win_texts = win_cache_by_ck[ck]

            # Safe exact reuse from Step 14D only if span count and Q2 state match identically
            prev_ws = reuse_win_by_qid_cid.get((qid, cid))
            prev_q2 = reuse_q2_by_qid.get(qid)
            q2_ok = (q2_a is None and prev_q2 is None and not (prev_ws and prev_ws.get("q2"))) or (
                q2_a is not None and prev_q2 == q2_a and bool(prev_ws and prev_ws.get("q2"))
            )
            if (
                prev_ws is not None
                and len(prev_ws.get("spans", [])) == len(spans)
                and len(prev_ws.get("q1", [])) == len(win_texts)
                and q2_ok
            ):
                cur_map[cid] = prev_ws
                n_reused_14d_c += 1
                continue

            for wt in win_texts:
                if (q1, wt) not in pair_to_idx:
                    pair_to_idx[(q1, wt)] = len(pair_qs)
                    pair_qs.append(q1)
                    pair_ps.append(wt)
                if q2_a and (q2_a, wt) not in pair_to_idx:
                    pair_to_idx[(q2_a, wt)] = len(pair_qs)
                    pair_qs.append(q2_a)
                    pair_ps.append(wt)
            pending_refs.append((i, qid, cid, ck, q1, q2_a))
            n_missing_c += 1
        item_scores[i] = cur_map

    if pair_qs:
        ruri_spec = _resolve_ruri_reranker_spec(RERANKER_CONFIGS["ruri"], p2_ruri_dir)
        ruri_spec["max_length"] = 512
        print(
            f"[Prep15] Scoring {len(pair_qs):,} delta (query, win2) pairs with FT-Ruri "
            f"(reused_14d_chunks={n_reused_14d_c:,}, missing_chunks={n_missing_c:,}, bs={batch_size})...",
            flush=True,
        )
        scores = score_reranker_pairs_gpu_fast(
            ruri_spec, pair_qs, pair_ps, batch_size=batch_size, label="Step15-FTRuri-Win2-Delta",
        )
        free_gpu()
        for row_i, _, cid, ck, q1, q2_a in pending_refs:
            spans, win_idxs, win_texts = win_cache_by_ck[ck]
            q1_sc = [float(scores[pair_to_idx[(q1, wt)]]) for wt in win_texts]
            q2_sc = [[float(scores[pair_to_idx[(q2_a, wt)]]) for wt in win_texts]] if q2_a else []
            item_scores[row_i][cid] = {
                "spans": spans,
                "win_idxs": win_idxs,
                "q1": q1_sc,
                "q2": q2_sc,
            }

    for i, r in enumerate(rows):
        qid = str(r.get("q_id") or i)
        ckpt_map[qid] = item_scores[i]
    os.makedirs(os.path.dirname(ckpt_path), exist_ok=True)
    with open(ckpt_path, "wb") as f:
        pickle.dump(ckpt_map, f, protocol=pickle.HIGHEST_PROTOCOL)

    stats = {
        "total_items": len(rows),
        "reused_15_chunks": n_reused_15_c,
        "reused_14d_chunks": n_reused_14d_c,
        "delta_chunks": n_missing_c,
        "delta_unique_pairs": len(pair_qs),
    }
    print(f"[Prep15] FT-Ruri Win2 stats: {stats}", flush=True)
    return item_scores, stats


def format_step15_lplus_record(
    row: Dict[str, Any],
    win_scores_by_cid: Dict[int, Dict[str, Any]],
    q2_a: Optional[str],
    rng: random.Random,
    replay_ratio: float = 0.15,
    cap_max_k: int = 6,
) -> Tuple[Optional[Dict[str, Any]], str, bool]:
    """
    Format one SFT row into `L_plus_K10_Cap6` + Anti-Shortcut Bridge mix + `p3_footer_sandwich`.

    Applies `cap_max_k` (protecting gold `primary_chunk_id` + `supporting_chunk_ids` + top slots)
    so SFT chunk counts align closely with production `L_plus_K10_Cap6` (`avg_k ~ 4.1-4.6`).
    """
    ctxs, q1 = parse_answer_prompt(row.get("prompt", ""))
    if not ctxs or not q1:
        return None, "invalid_prompt", False

    is_unans = int(row.get("is_unanswerable", 0))
    q_type = str(row.get("q_type", "single_hop"))
    gold_answer = str(row.get("gold_answer") or "")
    prim_raw = row.get("primary_chunk_id")
    if prim_raw is None:
        prim_raw = row.get("gold_cid")
    prim_cid = int(prim_raw) if prim_raw is not None else None
    supp_cids = [int(c) for c in (row.get("supporting_chunk_ids") or [])]

    base_cids = [int(c["chunk_id"]) for c in ctxs]
    ctx_by_id = {int(c["chunk_id"]): c for c in ctxs}
    raw_chars = sum(len(str(c.get("text", ""))) for c in ctxs)

    if replay_ratio > 0.0 and rng.random() < replay_ratio:
        new_row = dict(row)
        new_row["prompt"] = format_prompt_variant(q1, ctxs, "p3_footer_sandwich")
        new_row["n_contexts"] = len(ctxs)
        new_row["allowed_cids"] = list(base_cids)
        new_row["layout_tag"] = "replay_full"
        new_row["char_ratio"] = 1.0
        return new_row, "replay_full", False

    titles_by_cid = {c: clean_title(ctx_by_id[c].get("title", "")) for c in base_cids}
    q2_terms = [q2_a] if q2_a else []

    def _br_terms(cid: int) -> List[str]:
        other_t = [t for oc, t in titles_by_cid.items() if oc != cid and len(t) >= 3 and t not in DEFAULT_GENERIC_TITLES]
        return other_t + q2_terms

    def _max_ce(cid: int) -> float:
        ws = win_scores_by_cid.get(cid)
        if ws is None:
            return 0.0
        vals = list(ws.get("q1") or [])
        for ql in ws.get("q2") or []:
            vals.extend(ql)
        return max(vals) if vals else 0.0

    def _prune_tight(cid: int) -> Optional[str]:
        ws = win_scores_by_cid.get(cid)
        c = ctx_by_id[cid]
        if ws is None:
            return str(c.get("text", ""))
        return select_pruned_chunk_text_v2(
            c, ws["spans"], ws["win_idxs"], ws["q1"], ws["q2"],
            win_size=2, bridge_terms=_br_terms(cid), keep_lead=False,
            score_threshold=-2.5, margin_delta=0.0, allow_drop_chunk=True,
        )

    def _prune_f(cid: int, score_thresh: Optional[float], allow_drop: bool) -> Optional[str]:
        ws = win_scores_by_cid.get(cid)
        c = ctx_by_id[cid]
        if ws is None:
            return str(c.get("text", ""))
        return select_pruned_chunk_text_v2(
            c, ws["spans"], ws["win_idxs"], ws["q1"], ws["q2"],
            win_size=2, bridge_terms=_br_terms(cid), keep_lead=True,
            score_threshold=score_thresh, margin_delta=0.6, allow_drop_chunk=allow_drop,
        )

    partners_in_ctx = [c for c in supp_cids if c in ctx_by_id and c != prim_cid]
    distractors_in_ctx = [c for c in base_cids if c != prim_cid and c not in partners_in_ctx]
    can_bridge_tail = (
        is_unans == 0
        and q_type.startswith("bridge_")
        and prim_cid is not None
        and prim_cid in ctx_by_id
        and len(partners_in_ctx) >= 1
    )

    out_ctxs: List[Dict[str, Any]] = []
    retention_used = False
    protect_cap: Set[int] = set()
    if is_unans == 0 and prim_cid is not None:
        protect_cap.add(prim_cid)
    protect_cap.update(supp_cids)

    u = rng.random() if can_bridge_tail else 1.0
    if can_bridge_tail and u < 0.87:
        partner_cid = partners_in_ctx[0]
        if u < 0.58:
            tail_mode = "bridge_pairtail"
        elif u < 0.75:
            tail_mode = "bridge_pairtail_rev"
        else:
            tail_mode = "bridge_faketail" if distractors_in_ctx else "bridge_pairtail_rev"

        layout_tag = tail_mode
        if tail_mode in ("bridge_pairtail", "bridge_pairtail_rev"):
            tail_cids = [partner_cid, prim_cid] if tail_mode == "bridge_pairtail" else [prim_cid, partner_cid]
            ordered = order_with_tail_chunks(base_cids, tail_cids)
            tail_set = set(tail_cids)
            protect_cap.update(tail_set)
            for cid in ordered:
                c_orig = ctx_by_id[cid]
                if cid in tail_set:
                    out_ctxs.append(dict(c_orig))
                else:
                    ptxt = _prune_tight(cid)
                    if ptxt is not None:
                        nc = dict(c_orig)
                        nc["text"] = ptxt
                        out_ctxs.append(nc)
        else:
            fake_pair = [partner_cid, distractors_in_ctx[0]]
            fake_set = set(fake_pair)
            protect_cap.update(fake_set)
            for cid in base_cids:
                if cid in fake_set:
                    continue
                c_orig = ctx_by_id[cid]
                if cid == prim_cid:
                    ptxt = _prune_f(cid, score_thresh=None, allow_drop=False) or str(c_orig.get("text", ""))
                    ptxt, used_fb = _apply_gold_retention_guard(ptxt, str(c_orig.get("text", "")), gold_answer, is_unans)
                    retention_used = retention_used or used_fb
                    nc = dict(c_orig)
                    nc["text"] = ptxt
                    out_ctxs.append(nc)
                else:
                    ptxt = _prune_tight(cid)
                    if ptxt is not None:
                        nc = dict(c_orig)
                        nc["text"] = ptxt
                        out_ctxs.append(nc)
            for cid in fake_pair:
                out_ctxs.append(dict(ctx_by_id[cid]))
    else:
        layout_tag = "bridge_orig_i_m25" if q_type.startswith("bridge_") else "non_bridge_i_m25"
        protect_set = set(base_cids[:3]) | protect_cap
        protect_cap.update(base_cids[:2])
        for cid in base_cids:
            c_orig = ctx_by_id[cid]
            allow_drop = cid not in protect_set
            ptxt = _prune_f(cid, score_thresh=(-2.5 if allow_drop else None), allow_drop=allow_drop)
            if ptxt is None:
                continue
            if cid == prim_cid:
                ptxt, used_fb = _apply_gold_retention_guard(ptxt, str(c_orig.get("text", "")), gold_answer, is_unans)
                retention_used = retention_used or used_fb
            nc = dict(c_orig)
            nc["text"] = ptxt
            out_ctxs.append(nc)

        if not out_ctxs:
            out_ctxs = [dict(ctx_by_id[base_cids[0]])]

    if cap_max_k > 0 and len(out_ctxs) > cap_max_k:
        unprot = [i for i, cc in enumerate(out_ctxs) if int(cc["chunk_id"]) not in protect_cap]
        unprot_sorted = sorted(unprot, key=lambda i: _max_ce(int(out_ctxs[i]["chunk_id"])))
        drop_idxs = set(unprot_sorted[: len(out_ctxs) - cap_max_k])
        out_ctxs = [cc for i, cc in enumerate(out_ctxs) if i not in drop_idxs]

    kept_chars = sum(len(str(c.get("text", ""))) for c in out_ctxs)
    new_row = dict(row)
    new_row["prompt"] = format_prompt_variant(q1, out_ctxs, "p3_footer_sandwich")
    new_row["n_contexts"] = len(out_ctxs)
    new_row["allowed_cids"] = [int(c["chunk_id"]) for c in out_ctxs]
    new_row["layout_tag"] = layout_tag
    new_row["char_ratio"] = round(kept_chars / max(1, raw_chars), 4)
    return new_row, layout_tag, retention_used


def convert_holdout_grpo_to_sft_rows(
    holdout_rows: Sequence[Dict[str, Any]],
    existing_norm_qs: Set[str],
) -> List[Dict[str, Any]]:
    """Convert `c3_holdout_lplus_grpo` rows into clean SFT records (`target`, `primary_chunk_id`)."""
    out: List[Dict[str, Any]] = []
    for r in holdout_rows:
        _, q1 = parse_answer_prompt(r.get("prompt", ""))
        nq = " ".join(q1.split()).lower()
        if not nq or nq in existing_norm_qs:
            continue
        ans = str(r.get("gold_answer") or "").strip()
        cid = r.get("gold_cid")
        if not ans or cid is None:
            continue
        existing_norm_qs.add(nq)
        nr = dict(r)
        nr["primary_chunk_id"] = int(cid)
        nr["target"] = json.dumps({"answer": ans, "chunk_id": int(cid)}, ensure_ascii=False, separators=(",", ":"))
        out.append(nr)
    return out


def run_self_test() -> None:
    # 1. Test unanswerable ratio capping <= 0.9%
    pos = [{"q_id": f"p{i}", "is_unanswerable": 0} for i in range(1000)]
    un = [{"q_id": f"u{i}", "is_unanswerable": 1} for i in range(40)]
    capped, dropped = cap_pool_unanswerable_ratio(pos + un, max_unans_ratio=0.009, seed=42)
    n_u = sum(int(r["is_unanswerable"]) for r in capped)
    assert n_u == 9 and dropped == 31 and len(capped) == 1009

    # 2. Test Cap6 formatting protects primary & supporting chunks while capping distractors to <= 6
    from prepare_answerer_v2_step6 import format_answer_prompt

    rng = random.Random(42)
    ctxs = [{"chunk_id": 100 + i, "title": f"記事{i}", "text": "先頭文。重要文。末尾文。"} for i in range(8)]
    ws = {
        100 + i: {
            "spans": build_chunk_windows(ctxs[i], 2)[0],
            "win_idxs": build_chunk_windows(ctxs[i], 2)[1],
            "q1": [3.0 if i < 2 else float(-i)],
            "q2": [],
        }
        for i in range(8)
    }
    row = {
        "q_id": "test_cap6",
        "q_type": "single_hop",
        "is_unanswerable": 0,
        "primary_chunk_id": 101,
        "supporting_chunk_ids": [101],
        "gold_answer": "重要文",
        "prompt": format_answer_prompt("質問？", ctxs),
    }
    nr, tag, _ = format_step15_lplus_record(row, ws, None, rng, replay_ratio=0.0, cap_max_k=6)
    assert nr is not None and tag == "non_bridge_i_m25"
    assert len(nr["allowed_cids"]) <= 6 and 101 in nr["allowed_cids"]

    # 3. Test holdout-to-SFT conversion dedupes existing questions and formats valid JSON target
    seen = {"既存の質問?"}
    h_rows = [
        {"q_id": "h1", "q_type": "single_hop", "gold_answer": "東京", "gold_cid": 55, "prompt": format_answer_prompt("新しい質問?", ctxs[:2])},
        {"q_id": "h2", "q_type": "single_hop", "gold_answer": "大阪", "gold_cid": 56, "prompt": format_answer_prompt("既存の質問?", ctxs[:2])},
    ]
    sft_h = convert_holdout_grpo_to_sft_rows(h_rows, seen)
    assert len(sft_h) == 1 and sft_h[0]["target"] == '{"answer":"東京","chunk_id":55}'
    print("STEP15_1_PREP_FULL50K_LPLUS_SELF_TEST_PASSED", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 15 Step 1: Prepare Full ~53k Native L_plus_K10_Cap6 SFT Dataset")
    parser.add_argument(
        "--v4_train",
        default="/content/drive/MyDrive/llm2026-final/Productions20261118/Phase7_Next_Steps/answerer_v4_data/answerer_v4_sft_train.jsonl",
    )
    parser.add_argument(
        "--v4_val",
        default="/content/drive/MyDrive/llm2026-final/Productions20261118/Phase7_Next_Steps/answerer_v4_data/answerer_v4_sft_val.jsonl",
    )
    parser.add_argument(
        "--phase1i_pool",
        default="/content/drive/MyDrive/llm2026-final/Productions20261118/Phase1_Data_Synthesis/Phase1i_prepare_v3_train_pool/production_v3_train_splits/rag_ltr_train_pool.jsonl",
    )
    parser.add_argument(
        "--step14d_dir",
        default="/content/drive/MyDrive/llm2026-final/Productions20261118/Phase7_Next_Steps/step14d_lplus_data",
    )
    parser.add_argument(
        "--out_dir",
        default="/content/drive/MyDrive/llm2026-final/Productions20261118/Phase7_Next_Steps/step15_lplus_50k_data",
    )
    parser.add_argument(
        "--eval_b",
        default="/content/drive/MyDrive/llm2026-final/Productions20261118/Phase4_train_p3_q2_grpo/Phase4_train_p3_q2_grpo/rag_eval_1200.jsonl",
    )
    parser.add_argument("--eval_nat", default="")
    parser.add_argument("--train_pool", default=DEFAULT_TRAIN_POOL)
    parser.add_argument(
        "--c3_feat_pkl",
        default="/content/drive/MyDrive/llm2026-final/Productions20261118/Phase7_Next_Steps/step13_c3_features_out/c3_features_full_train.pkl",
    )
    parser.add_argument(
        "--ltr_v4_bundle",
        default="/content/drive/MyDrive/llm2026-final/Productions20261118/Phase7_Next_Steps/step13_ltr_v4_out/ltr_v4_bundle.pkl",
    )
    parser.add_argument("--p2_ruri_dir", default=DEFAULT_P2_RURI_RERANKER)
    parser.add_argument("--local_data", default="/content/rag_data")
    parser.add_argument("--max_phase1i_2hop", type=int, default=15000)
    parser.add_argument("--holdout_max_bn", type=int, default=-1, help="-1 keeps all clean train_holdout bridge_normal items")
    parser.add_argument("--max_unans_ratio", type=float, default=0.009)
    parser.add_argument("--sibling_hn_prob", type=float, default=0.25)
    parser.add_argument("--replay_ratio", type=float, default=0.15)
    parser.add_argument("--cap_max_k", type=int, default=6)
    parser.add_argument("--rerank_batch_size", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no_download", action="store_true")
    parser.add_argument("--self_test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        run_self_test()
        return

    t0 = time.time()
    rng = random.Random(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)
    ckpt_dir = os.path.join(args.out_dir, "_ckpt")
    os.makedirs(ckpt_dir, exist_ok=True)

    ensure_local_bm25_and_chunks(args.local_data, download_if_missing=not args.no_download)
    eval_nat_path = args.eval_nat or resolve_existing_path([
        "/content/drive/MyDrive/llm2026-final/Productions20261118/Phase7_Next_Steps/features_natural_core/natural_qa_matched_v1/eval_natural_core.jsonl",
        "/content/drive/MyDrive/llm2026-final/Productions20261118/Phase7_Next_Steps/natural_qa_matched_v1/eval_natural_core.jsonl",
    ])
    nat_extra_path = resolve_existing_path([
        "/content/drive/MyDrive/llm2026-final/Productions20261118/Phase7_Next_Steps/features_natural_core/natural_qa_matched_v1/train_natural_qa_extra.jsonl",
        "/content/drive/MyDrive/llm2026-final/Productions20261118/Phase7_Next_Steps/natural_qa_matched_v1/train_natural_qa_extra.jsonl",
    ])
    s14d_grpo_val_src = os.path.join(args.step14d_dir, "step14d_grpo_val.jsonl")
    leak_eval_paths = [p for p in (args.eval_b, eval_nat_path, args.v4_val, s14d_grpo_val_src) if p and os.path.isfile(p)]
    forb_titles = extract_eval_titles(leak_eval_paths)

    # 1. Assemble full 50,098 clean pool (matching FooterFull_Seed42, retaining all comparison_* and single_hop)
    tr_raw, _, base_prep_sm = assemble_full_clean_answerer_pool(
        args.v4_train, args.v4_val, args.phase1i_pool, args.local_data, forb_titles,
        real_ltr_v4_path="", max_phase1i_2hop=args.max_phase1i_2hop, seed=args.seed,
    )
    tr_raw, n_unans_dropped = cap_pool_unanswerable_ratio(tr_raw, max_unans_ratio=args.max_unans_ratio, seed=args.seed)
    tr_raw, n_sib_hn = inject_same_article_hard_negatives(
        tr_raw, args.local_data, inject_prob=args.sibling_hn_prob, seed=args.seed,
    )
    print(
        f"[Prep15] Base pool ready: count={len(tr_raw):,} (unans_dropped={n_unans_dropped:,}, "
        f"sib_hn={n_sib_hn:,}, types={dict(Counter(r.get('q_type') for r in tr_raw))})",
        flush=True,
    )

    # 2. Load Step 14D caches and compute ONLY delta Q2 & FT-Ruri Win2 scores
    reuse_q2, reuse_cids, reuse_win = load_step14d_reuse_maps(os.path.join(args.step14d_dir, "_ckpt"))
    print(
        f"[Prep15] Loaded Step 14D cache: q2={len(reuse_q2):,}, ruri_pairs={len(reuse_win):,}",
        flush=True,
    )
    q2_list, q2_stats = generate_q2_with_reuse(
        tr_raw, os.path.join(ckpt_dir, "step15_q2_queries.pkl"), reuse_q2, reuse_cids,
    )
    win_scores_list, win_stats = score_win2_with_reuse(
        tr_raw, q2_list, os.path.join(ckpt_dir, "step15_ruri_win2.pkl"),
        reuse_q2, reuse_win, p2_ruri_dir=args.p2_ruri_dir, batch_size=args.rerank_batch_size,
    )

    # 3. Format into L_plus_K10_Cap6 SFT records
    sft_rows: List[Dict[str, Any]] = []
    layouts: Counter = Counter()
    n_fb = 0
    ratios: List[float] = []
    n_ctxs: List[int] = []
    seen_qs: Set[str] = set()

    for idx, row in enumerate(tr_raw):
        nr, tag, used_fb = format_step15_lplus_record(
            row, win_scores_list[idx], q2_list[idx],
            rng=rng, replay_ratio=args.replay_ratio, cap_max_k=args.cap_max_k,
        )
        layouts[tag] += 1
        if used_fb:
            n_fb += 1
        if nr is None:
            continue
        sft_rows.append(nr)
        ratios.append(float(nr.get("char_ratio", 1.0)))
        n_ctxs.append(int(nr.get("n_contexts", 0)))
        _, q1 = parse_answer_prompt(nr.get("prompt", ""))
        if q1:
            seen_qs.add(" ".join(q1.split()).lower())

    # 4. Render & merge leak-free real `train_holdout` LTR_v4_C3 x L_plus_K10_Cap6 rows
    holdout_cache = os.path.join(args.out_dir, "step15_c3_holdout_lplus.jsonl")
    holdout_grpo_rows = build_c3_holdout_lplus_grpo_rows(
        args.c3_feat_pkl, args.ltr_v4_bundle, args.local_data, args.p2_ruri_dir,
        answer_sources=[args.train_pool, nat_extra_path],
        eval_paths=leak_eval_paths,
        cache_jsonl=holdout_cache,
        max_bn=args.holdout_max_bn,
        seed=args.seed,
    )
    holdout_sft_rows = convert_holdout_grpo_to_sft_rows(holdout_grpo_rows, seen_qs)
    sft_rows.extend(holdout_sft_rows)
    rng.shuffle(sft_rows)

    train_out = os.path.join(args.out_dir, "step15_sft_train.jsonl")
    with open(train_out, "w", encoding="utf-8") as f:
        for r in sft_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Copy `step14d_sft_val.jsonl` and `step14d_grpo_val.jsonl` for consistent validation
    for src_name, dst_name in (
        ("step14d_sft_val.jsonl", "step15_sft_val.jsonl"),
        ("step14d_grpo_val.jsonl", "step15_grpo_val.jsonl"),
    ):
        sp = os.path.join(args.step14d_dir, src_name)
        dp = os.path.join(args.out_dir, dst_name)
        if os.path.isfile(sp):
            shutil.copy2(sp, dp)

    unans_final = sum(int(r.get("is_unanswerable", 0)) for r in sft_rows)
    summary = {
        "total_sft_train": len(sft_rows),
        "base_50k_count": len(tr_raw),
        "real_c3_holdout_added": len(holdout_sft_rows),
        "holdout_grpo_cached_count": len(holdout_grpo_rows),
        "unanswerable_count": unans_final,
        "unanswerable_ratio": round(unans_final / max(1, len(sft_rows)), 5),
        "unans_dropped_by_cap": n_unans_dropped,
        "sibling_hn_injected": n_sib_hn,
        "avg_char_ratio_50k": round(sum(ratios) / max(1, len(ratios)), 4),
        "avg_n_contexts_50k": round(sum(n_ctxs) / max(1, len(n_ctxs)), 3),
        "gold_retention_fallbacks": n_fb,
        "q2_cache_stats": q2_stats,
        "win2_cache_stats": win_stats,
        "layouts_50k": dict(layouts),
        "q_types_total": dict(Counter(str(r.get("q_type", "unknown")) for r in sft_rows)),
        "base_prep_summary": base_prep_sm,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    sum_path = os.path.join(args.out_dir, "step15_data_summary.json")
    with open(sum_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    print(f"[Prep15] Complete -> {args.out_dir} ({summary['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
