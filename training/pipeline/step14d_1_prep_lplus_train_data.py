#!/usr/bin/env python3
"""
Phase 14D Step 1: Prepare `L_plus_m25` + Anti-Shortcut Adaptation SFT & GRPO Datasets.

Builds cached, leak-free training & validation splits matching the winning Zero-Train
`L_plus_m25` inference format (`dual_joint=0.8020`, `char_ratio=0.3925`, `avg_k=4.10`):
  1. Samples ~16,000 high-signal SFT rows from `answerer_v4_sft_train.jsonl` (keeping
     all `bridge_strict`, all unanswerables <= 5%, real LTR_v3 multi-hop/natural QA first),
     plus all 902 SFT val, all 4,500 GRPO train, and all 400 GRPO val rows.
  2. Runs Q2 (`haruaki-lab/qwen3.5-0.8b-rag-q2-generator` @ `18309929`) and FT-Ruri Win-2 CE
     scoring (`max_length=512`) over all unique `(q, win2)` pairs, cached in `_ckpt/`.
  3. Formats prompts using `L_plus_m25` + `p3_footer_sandwich` with:
       - Anti-Shortcut Bridge Layout Mix: 58% [..., partner, primary], 17% [..., primary, partner],
         12% Fake-PairTail (primary stays in early slot, pair/distractor at tail), 13% orig I_top3_m25.
       - 15% Full-Context Replay Mix in SFT to preserve zero-regression full-chunk reading.
       - Gold-Answer Retention Guard in SFT so pruning never removes an answer span from primary.
     Non-bridge items use `I_top3_m25` (top-3 protected + `F` pruning + rank >= 4 drop < -2.5).

Compliance (Rule 6.2): Never prints or logs raw QA text, titles, or chunk contents.
"""

import os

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
from pilot_step14c_window_pruning import (  # noqa: E402
    DEFAULT_GENERIC_TITLES,
    build_chunk_windows,
    order_with_tail_chunks,
    select_pruned_chunk_text_v2,
)
from prepare_answerer_v2_step6 import (  # noqa: E402
    DEFAULT_P2_RURI_RERANKER,
    _resolve_ruri_reranker_spec,
    format_answer_prompt,
    load_jsonl,
    parse_answer_prompt,
)
from prepare_answerer_v3_step8 import Q2_BEST_REV, Q2_REPO, normalize_ja_answer  # noqa: E402
from prepare_natural_qa_corpus_match import clean_title  # noqa: E402
from prepare_p1_answerer_data import score_reranker_pairs_gpu_fast  # noqa: E402
from prepare_phase2b_q2_sft_data import format_q2_sft_prompt  # noqa: E402
from prepare_q2_v2_step7 import clean_q2_candidate, select_p1_top4_prompt_chunks  # noqa: E402


YESNO_NORMS: Set[str] = {"yes", "no", "はい", "いいえ"}


def select_curated_sft_rows(
    rows: Sequence[Dict[str, Any]],
    target_count: int = 16000,
    max_unans_ratio: float = 0.05,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Select balanced SFT subset preserving all bridge_strict + real LTR_v3 trajectories."""
    rng = random.Random(seed)
    valid_rows = [r for r in rows if parse_answer_prompt(r.get("prompt", ""))[0]]

    unans_rows = [r for r in valid_rows if int(r.get("is_unanswerable", 0)) == 1]
    pos_rows = [r for r in valid_rows if int(r.get("is_unanswerable", 0)) == 0]
    rng.shuffle(unans_rows)

    max_unans = int(round(target_count * max_unans_ratio))
    chosen_unans = unans_rows[:max_unans]
    pos_target = max(1, target_count - len(chosen_unans))

    def _prio_key(r: Dict[str, Any]) -> int:
        src = str(r.get("source", ""))
        if src.startswith("real_ltr_v3"):
            return 0
        if src.startswith("rule_linked") or src.startswith("natural_"):
            return 1
        return 2

    by_type: Dict[str, List[Dict[str, Any]]] = {}
    for r in pos_rows:
        by_type.setdefault(str(r.get("q_type", "single_hop")), []).append(r)

    for qt, lst in by_type.items():
        rng.shuffle(lst)
        lst.sort(key=_prio_key)

    quotas = {
        "bridge_strict": len(by_type.get("bridge_strict", [])),  # Keep 100% of bridge_strict (~3,987)
        "bridge_normal": 3600,
        "comparison_cross_date": 2800,
        "comparison_same_pred": 2200,
        "comparison_yesno": 1100,
        "single_hop": 2300,
    }
    scale = min(1.0, pos_target / max(1, sum(quotas.values())))
    selected: List[Dict[str, Any]] = []
    used_idx: Set[int] = set()

    for qt in ("bridge_strict", "bridge_normal", "comparison_cross_date", "comparison_same_pred", "comparison_yesno", "single_hop"):
        take_n = quotas[qt] if qt == "bridge_strict" and pos_target >= quotas[qt] else int(round(quotas[qt] * scale))
        for r in by_type.get(qt, [])[:take_n]:
            selected.append(r)
            used_idx.add(id(r))

    if len(selected) < pos_target:
        leftover: List[Dict[str, Any]] = []
        for qt in ("bridge_normal", "comparison_cross_date", "comparison_same_pred", "comparison_yesno", "single_hop"):
            leftover.extend(r for r in by_type.get(qt, []) if id(r) not in used_idx)
        for r in leftover[: pos_target - len(selected)]:
            selected.append(r)
            used_idx.add(id(r))

    out = selected[:pos_target] + chosen_unans
    rng.shuffle(out)
    return out


def inject_same_article_hard_negatives(
    rows: Sequence[Dict[str, Any]],
    local_data: str,
    inject_prob: float = 0.25,
    seed: int = 42,
) -> Tuple[List[Dict[str, Any]], int]:
    """Inject one same-title sibling (`prim±1`) without the gold answer into comparison/1-hop SFT rows lacking one."""
    chunks_dir = os.path.join(local_data, "data", "chunks")
    index_dir = os.path.join(local_data, "index")
    if not (os.path.isdir(chunks_dir) and os.path.isdir(index_dir)) or inject_prob <= 0.0:
        return list(rows), 0

    from benchmark_rag_retrieval import ChunkStore

    rng = random.Random(seed)
    cands_idx: List[int] = []
    need_cids: Set[int] = set()
    for i, r in enumerate(rows):
        if int(r.get("is_unanswerable", 0)) == 1:
            continue
        qt = str(r.get("q_type", ""))
        if not (qt == "single_hop" or qt.startswith("comparison_")):
            continue
        prim = r.get("primary_chunk_id")
        if prim is None or rng.random() >= inject_prob:
            continue
        ctxs, _ = parse_answer_prompt(r.get("prompt", ""))
        cmap = {int(c["chunk_id"]): c for c in ctxs}
        if int(prim) not in cmap:
            continue
        pt = clean_title(cmap[int(prim)].get("title", ""))
        has_sib = any(int(c["chunk_id"]) != int(prim) and clean_title(c.get("title", "")) == pt for c in ctxs)
        if has_sib:
            continue
        supp = set(int(c) for c in (r.get("supporting_chunk_ids") or []))
        for sib in (int(prim) - 1, int(prim) + 1):
            if sib >= 0 and sib not in cmap and sib not in supp:
                need_cids.add(sib)
        cands_idx.append(i)

    if not need_cids:
        return list(rows), 0

    store = ChunkStore(chunks_dir, index_dir)
    sib_map = {int(c["chunk_id"]): c for c in store.get_chunks(sorted(need_cids))}
    store.close()

    out = list(rows)
    n_injected = 0
    for i in cands_idx:
        r = out[i]
        prim = int(r["primary_chunk_id"])
        ctxs, q1 = parse_answer_prompt(r["prompt"])
        pt = clean_title(next(c for c in ctxs if int(c["chunk_id"]) == prim).get("title", ""))
        norm_ans = normalize_ja_answer(r.get("gold_answer", ""))
        supp = set(int(c) for c in (r.get("supporting_chunk_ids") or []))
        chosen = None
        for sib in (prim - 1, prim + 1):
            sc = sib_map.get(sib)
            if not sc or sib in supp:
                continue
            if clean_title(sc.get("title", "")) != pt:
                continue
            if norm_ans and norm_ans not in YESNO_NORMS and norm_ans in normalize_ja_answer(sc.get("text", "")):
                continue
            chosen = sc
            break
        if chosen is None:
            continue
        # Replace lowest-priority trailing non-supporting distractor (or append if <= 5 chunks)
        new_ctxs = list(ctxs)
        replace_pos = None
        for idx_c in range(len(new_ctxs) - 1, -1, -1):
            if int(new_ctxs[idx_c]["chunk_id"]) not in supp and int(new_ctxs[idx_c]["chunk_id"]) != prim:
                replace_pos = idx_c
                break
        if len(new_ctxs) < 6:
            ins_at = min(len(new_ctxs), rng.randint(1, len(new_ctxs)))
            new_ctxs.insert(ins_at, chosen)
        elif replace_pos is not None:
            new_ctxs[replace_pos] = chosen
        else:
            continue
        nr = dict(r)
        nr["prompt"] = format_answer_prompt(q1, new_ctxs)
        out[i] = nr
        n_injected += 1
    return out, n_injected


def _record_key(split_name: str, idx: int, row: Dict[str, Any]) -> str:
    return f"{split_name}::{idx}::{row.get('q_id', idx)}"


def _generate_q2_for_items(
    items_with_keys: Sequence[Tuple[str, Dict[str, Any]]],
    ckpt_path: str,
    q2_repo: str = Q2_REPO,
    q2_rev: str = Q2_BEST_REV,
) -> Dict[str, Optional[str]]:
    """Run deterministic vLLM Q2 generation over all (q_id, top4_chunks) prompts with checkpointing."""
    if os.path.isfile(ckpt_path):
        print(f"[Prep14D] Resuming Q2 from {ckpt_path}...", flush=True)
        with open(ckpt_path, "rb") as f:
            cached = pickle.load(f)
        if isinstance(cached, dict) and len(cached) >= len(items_with_keys):
            return cached

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    unique_prompts: List[str] = []
    prompt_idx_map: Dict[str, int] = {}
    item_prompt_refs: List[Tuple[str, str, int]] = []

    for key, row in items_with_keys:
        ctxs, q1 = parse_answer_prompt(row["prompt"])
        cmap = {int(c["chunk_id"]): c for c in ctxs}
        base_cids = [int(c["chunk_id"]) for c in ctxs]
        top4 = select_p1_top4_prompt_chunks(base_cids, cmap, title_cap=2, top_n=4)
        p_raw = format_q2_sft_prompt(q1, top4)
        if p_raw not in prompt_idx_map:
            prompt_idx_map[p_raw] = len(unique_prompts)
            unique_prompts.append(p_raw)
        item_prompt_refs.append((key, q1, prompt_idx_map[p_raw]))

    print(f"[Prep14D] Running Q2 vLLM on {len(unique_prompts):,} unique prompts (items={len(items_with_keys):,})...", flush=True)
    tok = AutoTokenizer.from_pretrained(q2_repo, revision=q2_rev)
    chat_prompts = [
        tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        for p in unique_prompts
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

    q2_by_key: Dict[str, Optional[str]] = {}
    n_none = 0
    for key, q1, p_idx in item_prompt_refs:
        c = clean_q2_candidate(raw_texts[p_idx], q1)
        if not c or c.upper() == "NONE":
            q2_by_key[key] = None
            n_none += 1
        else:
            q2_by_key[key] = c

    del llm
    free_gpu()
    os.makedirs(os.path.dirname(ckpt_path), exist_ok=True)
    with open(ckpt_path, "wb") as f:
        pickle.dump(q2_by_key, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"[Prep14D] Q2 cached: {len(q2_by_key):,} items (NONE={n_none:,}, active={len(q2_by_key) - n_none:,})", flush=True)
    return q2_by_key


def _score_chunk_windows_for_items(
    items_with_keys: Sequence[Tuple[str, Dict[str, Any]]],
    q2_by_key: Dict[str, Optional[str]],
    ckpt_path: str,
    p2_ruri_dir: str,
    batch_size: int = 1024,
) -> Dict[str, Dict[int, Dict[str, Any]]]:
    """Score deduplicated (query, win2) pairs with FT-Ruri CE (max_length=512) and cache per item."""
    if os.path.isfile(ckpt_path):
        print(f"[Prep14D] Resuming FT-Ruri win2 scores from {ckpt_path}...", flush=True)
        with open(ckpt_path, "rb") as f:
            cached = pickle.load(f)
        if isinstance(cached, dict) and len(cached) >= len(items_with_keys):
            return cached

    win_cache_by_cid: Dict[Tuple[int, str], Tuple[List[Tuple[int, int]], List[Tuple[int, ...]], List[str]]] = {}
    pair_to_idx: Dict[Tuple[str, str], int] = {}
    pair_qs: List[str] = []
    pair_ps: List[str] = []

    item_refs: List[Tuple[str, str, Optional[str], List[Tuple[int, Tuple[int, str]]]]] = []
    for key, row in items_with_keys:
        ctxs, q1 = parse_answer_prompt(row["prompt"])
        q2_a = q2_by_key.get(key)
        c_refs: List[Tuple[int, Tuple[int, str]]] = []
        for c in ctxs:
            cid = int(c["chunk_id"])
            ck = (cid, str(c.get("text", "")))
            if ck not in win_cache_by_cid:
                win_cache_by_cid[ck] = build_chunk_windows(c, win_size=2)
            _, _, win_texts = win_cache_by_cid[ck]
            for wt in win_texts:
                if (q1, wt) not in pair_to_idx:
                    pair_to_idx[(q1, wt)] = len(pair_qs)
                    pair_qs.append(q1)
                    pair_ps.append(wt)
                if q2_a and (q2_a, wt) not in pair_to_idx:
                    pair_to_idx[(q2_a, wt)] = len(pair_qs)
                    pair_qs.append(q2_a)
                    pair_ps.append(wt)
            c_refs.append((cid, ck))
        item_refs.append((key, q1, q2_a, c_refs))

    ruri_spec = _resolve_ruri_reranker_spec(RERANKER_CONFIGS["ruri"], p2_ruri_dir)
    ruri_spec["max_length"] = 512
    print(f"[Prep14D] Scoring {len(pair_qs):,} unique (query, win2) pairs with FT-Ruri (batch={batch_size})...", flush=True)
    scores = score_reranker_pairs_gpu_fast(
        ruri_spec, pair_qs, pair_ps, batch_size=batch_size, label="Step14D-FTRuri-Win2",
    )
    free_gpu()

    item_scores: Dict[str, Dict[int, Dict[str, Any]]] = {}
    for key, q1, q2_a, c_refs in item_refs:
        cmap_sc: Dict[int, Dict[str, Any]] = {}
        for cid, ck in c_refs:
            spans, win_idxs, win_texts = win_cache_by_cid[ck]
            q1_sc = [float(scores[pair_to_idx[(q1, wt)]]) for wt in win_texts]
            q2_sc = [[float(scores[pair_to_idx[(q2_a, wt)]]) for wt in win_texts]] if q2_a else []
            cmap_sc[cid] = {
                "spans": spans,
                "win_idxs": win_idxs,
                "q1": q1_sc,
                "q2": q2_sc,
            }
        item_scores[key] = cmap_sc

    os.makedirs(os.path.dirname(ckpt_path), exist_ok=True)
    with open(ckpt_path, "wb") as f:
        pickle.dump(item_scores, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"[Prep14D] Cached FT-Ruri window scores for {len(item_scores):,} items.", flush=True)
    return item_scores


def _apply_gold_retention_guard(
    pruned_text: str,
    raw_text: str,
    gold_answer: str,
    is_unans: int,
) -> Tuple[str, bool]:
    """Restore raw verbatim text on primary chunk if pruning removed a multi-char gold answer."""
    if int(is_unans) == 1:
        return pruned_text, False
    ga = str(gold_answer or "").strip()
    norm_ga = normalize_ja_answer(ga)
    if not norm_ga or norm_ga in YESNO_NORMS or len(norm_ga) < 2:
        return pruned_text, False
    norm_raw = normalize_ja_answer(raw_text)
    norm_pruned = normalize_ja_answer(pruned_text)
    if norm_ga in norm_raw and norm_ga not in norm_pruned:
        return raw_text, True
    return pruned_text, False


def format_step14d_record(
    row: Dict[str, Any],
    win_scores_by_cid: Dict[int, Dict[str, Any]],
    q2_a: Optional[str],
    mode: str,
    rng: random.Random,
    replay_ratio: float = 0.15,
) -> Tuple[Optional[Dict[str, Any]], str, bool]:
    """
    Format one SFT or GRPO record into `L_plus_m25` + Anti-Shortcut Bridge mix + `p3_footer_sandwich`.

    Returns `(new_row_or_None, layout_tag, retention_fallback_used)`.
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

    titles_by_cid = {c: clean_title(ctx_by_id[c].get("title", "")) for c in base_cids}
    q2_terms = [q2_a] if q2_a else []

    def _br_terms(cid: int) -> List[str]:
        other_t = [t for oc, t in titles_by_cid.items() if oc != cid and len(t) >= 3 and t not in DEFAULT_GENERIC_TITLES]
        return other_t + q2_terms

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

    # 15% Full-Context Replay in SFT training split
    is_sft = mode.startswith("sft")
    if mode == "sft_train" and replay_ratio > 0.0 and rng.random() < replay_ratio:
        new_row = dict(row)
        new_row["prompt"] = format_prompt_variant(q1, ctxs, "p3_footer_sandwich")
        new_row["n_contexts"] = len(ctxs)
        new_row["allowed_cids"] = list(base_cids)
        new_row["layout_tag"] = "replay_full"
        new_row["char_ratio"] = 1.0
        return new_row, "replay_full", False

    partners_in_ctx = [c for c in supp_cids if c in ctx_by_id and c != prim_cid]
    distractors_in_ctx = [c for c in base_cids if c != prim_cid and c not in partners_in_ctx]
    can_bridge_tail = (
        is_unans == 0
        and q_type.startswith("bridge_")
        and prim_cid is not None
        and prim_cid in ctx_by_id
        and len(partners_in_ctx) >= 1
    )

    layout_tag = "non_bridge_i_m25"
    out_ctxs: List[Dict[str, Any]] = []
    retention_used = False

    use_bridge_branch = False
    if can_bridge_tail:
        if mode in ("sft_val", "grpo_val"):
            use_bridge_branch = q2_a is not None
            u = 0.0 if use_bridge_branch else 0.95
        else:
            u = rng.random()
            use_bridge_branch = u < 0.87

    if can_bridge_tail and use_bridge_branch:
        partner_cid = partners_in_ctx[0]
        if mode in ("sft_val", "grpo_val"):
            tail_mode = "bridge_pairtail"
        elif u < 0.58:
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
            # Fake-pairtail: keep `prim_cid` in its original non-tail position; move `(partner_cid, top_distractor)` to tail.
            fake_pair = [partner_cid, distractors_in_ctx[0]]
            fake_set = set(fake_pair)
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
        # `I_top3_m25`: protect top-3 slots (and protect gold prim in SFT train) against drop, drop rank >= 4 with max_ce < -2.5.
        layout_tag = "bridge_orig_i_m25" if q_type.startswith("bridge_") else "non_bridge_i_m25"
        protect_set = set(base_cids[:3])
        if is_sft and is_unans == 0 and prim_cid is not None:
            protect_set.add(prim_cid)

        kept_cids: Set[int] = set()
        for cid in base_cids:
            c_orig = ctx_by_id[cid]
            allow_drop = cid not in protect_set
            ptxt = _prune_f(cid, score_thresh=(-2.5 if allow_drop else None), allow_drop=allow_drop)
            if ptxt is None:
                continue
            if cid == prim_cid and is_sft:
                ptxt, used_fb = _apply_gold_retention_guard(ptxt, str(c_orig.get("text", "")), gold_answer, is_unans)
                retention_used = retention_used or used_fb
            nc = dict(c_orig)
            nc["text"] = ptxt
            out_ctxs.append(nc)
            kept_cids.add(cid)

        if not out_ctxs:
            out_ctxs = [dict(ctx_by_id[base_cids[0]])]
            kept_cids = {base_cids[0]}

        # In GRPO, if gold primary was dropped at rank >= 4 on an answerable item, drop sample rather than reward-corrupting.
        if (not is_sft) and is_unans == 0 and prim_cid is not None and prim_cid in ctx_by_id and prim_cid not in kept_cids:
            return None, "dropped_grpo_gold_prim", retention_used

    kept_chars = sum(len(str(c.get("text", ""))) for c in out_ctxs)
    new_row = dict(row)
    new_row["prompt"] = format_prompt_variant(q1, out_ctxs, "p3_footer_sandwich")
    new_row["n_contexts"] = len(out_ctxs)
    new_row["allowed_cids"] = [int(c["chunk_id"]) for c in out_ctxs]
    new_row["layout_tag"] = layout_tag
    new_row["char_ratio"] = round(kept_chars / max(1, raw_chars), 4)
    return new_row, layout_tag, retention_used


def run_self_test() -> None:
    rng = random.Random(42)
    c1 = {"chunk_id": 101, "title": "記事A", "text": "記事Aの概要です。監督は人物Bである。"}
    c2 = {"chunk_id": 202, "title": "人物B", "text": "人物Bは俳優でもある。出身は東京府である。"}
    c3 = {"chunk_id": 303, "title": "ノイズ1", "text": "無関係な文章です。関係ない内容が続きます。"}
    c4 = {"chunk_id": 404, "title": "ノイズ2", "text": "さらに無関係な背景情報です。別の話題です。"}
    ctxs = [c1, c3, c4, c2]
    prompt = format_answer_prompt("記事Aの監督の出身地は？", ctxs)
    ws = {
        101: {"spans": build_chunk_windows(c1, 2)[0], "win_idxs": build_chunk_windows(c1, 2)[1], "q1": [2.0], "q2": [[1.5]]},
        202: {"spans": build_chunk_windows(c2, 2)[0], "win_idxs": build_chunk_windows(c2, 2)[1], "q1": [3.5], "q2": [[3.0]]},
        303: {"spans": build_chunk_windows(c3, 2)[0], "win_idxs": build_chunk_windows(c3, 2)[1], "q1": [-3.2], "q2": [[-3.1]]},
        404: {"spans": build_chunk_windows(c4, 2)[0], "win_idxs": build_chunk_windows(c4, 2)[1], "q1": [-3.8], "q2": [[-3.9]]},
    }
    base_row = {
        "q_id": "test_br_1", "q_type": "bridge_strict", "is_unanswerable": 0,
        "primary_chunk_id": 202, "supporting_chunk_ids": [101, 202],
        "gold_answer": "東京府", "prompt": prompt,
    }
    tags: Counter = Counter()
    for _ in range(120):
        r_out, tag, _ = format_step14d_record(base_row, ws, "人物B", "sft_train", rng, replay_ratio=0.15)
        assert r_out is not None
        assert 202 in r_out["allowed_cids"]
        assert "記事Aの監督の出身地は？" in r_out["prompt"]
        assert "[/chunk_id=" in r_out["prompt"]
        tags[tag] += 1
    assert tags["replay_full"] > 0 and tags["bridge_pairtail"] > 0
    assert tags["bridge_pairtail_rev"] > 0 and tags["bridge_faketail"] > 0

    # Test Gold-Answer Retention Guard
    kept, used_fb = _apply_gold_retention_guard("人物Bは俳優でもある。", "人物Bは俳優でもある。出身は東京府である。", "東京府", 0)
    assert used_fb is True and "東京府" in kept

    # Test I_top3_m25 drops rank 4 (< -2.5) while keeping top-3
    row_1h = {
        "q_id": "test_1h_1", "q_type": "single_hop", "is_unanswerable": 0,
        "primary_chunk_id": 101, "supporting_chunk_ids": [101],
        "gold_answer": "人物B", "prompt": prompt,
    }
    r_1h, tag_1h, _ = format_step14d_record(row_1h, ws, None, "grpo_train", rng, replay_ratio=0.0)
    assert r_1h is not None and tag_1h == "non_bridge_i_m25"
    assert r_1h["allowed_cids"] == [101, 303, 404, 202]
    ws_drop = dict(ws)
    ws_drop[202] = {"spans": build_chunk_windows(c2, 2)[0], "win_idxs": build_chunk_windows(c2, 2)[1], "q1": [-3.0], "q2": []}
    r_1h2, _, _ = format_step14d_record(row_1h, ws_drop, None, "sft_train", rng, replay_ratio=0.0)
    assert r_1h2 is not None and r_1h2["allowed_cids"] == [101, 303, 404]  # rank 4 (cid=202, -3.0 < -2.5) dropped; rank 2..3 (303, 404) protected!
    print("STEP14D_1_PREP_LPLUS_TRAIN_DATA_SELF_TEST_PASSED", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 14D Step 1: Prepare L_plus_m25 Training Datasets")
    parser.add_argument(
        "--data_dir",
        default="/content/drive/MyDrive/llm2026-final/Productions20261118/Phase7_Next_Steps/answerer_v4_data",
    )
    parser.add_argument(
        "--out_dir",
        default="/content/drive/MyDrive/llm2026-final/Productions20261118/Phase7_Next_Steps/step14d_lplus_data",
    )
    parser.add_argument("--p2_ruri_dir", default=DEFAULT_P2_RURI_RERANKER)
    parser.add_argument("--local_data", default="/content/rag_data")
    parser.add_argument("--sibling_hn_prob", type=float, default=0.25)
    parser.add_argument("--target_sft_count", type=int, default=16000)
    parser.add_argument("--max_sft", type=int, default=0)
    parser.add_argument("--max_grpo", type=int, default=0)
    parser.add_argument("--replay_ratio", type=float, default=0.15)
    parser.add_argument("--rerank_batch_size", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=42)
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

    sft_tr_raw = select_curated_sft_rows(
        load_jsonl(os.path.join(args.data_dir, "answerer_v4_sft_train.jsonl")),
        target_count=args.target_sft_count, seed=args.seed,
    )
    sft_va_raw = load_jsonl(os.path.join(args.data_dir, "answerer_v4_sft_val.jsonl"))
    grpo_tr_raw = load_jsonl(os.path.join(args.data_dir, "answerer_v4_grpo_train.jsonl"))
    grpo_va_raw = load_jsonl(os.path.join(args.data_dir, "answerer_v4_grpo_val.jsonl"))

    if args.max_sft > 0:
        sft_tr_raw = sft_tr_raw[: args.max_sft]
    if args.max_grpo > 0:
        grpo_tr_raw = grpo_tr_raw[: args.max_grpo]

    sft_tr_raw, n_sib_hn = inject_same_article_hard_negatives(
        sft_tr_raw, args.local_data, inject_prob=args.sibling_hn_prob, seed=args.seed,
    )
    print(f"[Prep14D] Injected same-article cid+-1 hard negatives into {n_sib_hn:,} SFT rows.", flush=True)

    split_map = {
        "sft_train": sft_tr_raw,
        "sft_val": sft_va_raw,
        "grpo_train": grpo_tr_raw,
        "grpo_val": grpo_va_raw,
    }
    items_with_keys: List[Tuple[str, Dict[str, Any]]] = [
        (_record_key(sname, idx, row), row)
        for sname, rows in split_map.items()
        for idx, row in enumerate(rows)
    ]
    print(
        f"[Prep14D] Splits loaded: sft_train={len(sft_tr_raw):,}, sft_val={len(sft_va_raw):,}, "
        f"grpo_train={len(grpo_tr_raw):,}, grpo_val={len(grpo_va_raw):,}",
        flush=True,
    )

    q2_by_key = _generate_q2_for_items(items_with_keys, os.path.join(ckpt_dir, "ckpt_q2_queries.pkl"))
    win_scores_by_key = _score_chunk_windows_for_items(
        items_with_keys, q2_by_key, os.path.join(ckpt_dir, "ckpt_ruri_win2.pkl"),
        p2_ruri_dir=args.p2_ruri_dir, batch_size=args.rerank_batch_size,
    )

    summary: Dict[str, Any] = {
        "target_sft_count": args.target_sft_count,
        "replay_ratio": args.replay_ratio,
        "seed": args.seed,
        "splits": {},
    }
    out_filenames = {
        "sft_train": "step14d_sft_train.jsonl",
        "sft_val": "step14d_sft_val.jsonl",
        "grpo_train": "step14d_grpo_train.jsonl",
        "grpo_val": "step14d_grpo_val.jsonl",
    }

    for sname, rows in split_map.items():
        formatted: List[Dict[str, Any]] = []
        layouts: Counter = Counter()
        qtypes: Counter = Counter()
        n_fb = 0
        ratios: List[float] = []
        n_ctxs: List[int] = []
        for idx, row in enumerate(rows):
            key = _record_key(sname, idx, row)
            nr, tag, used_fb = format_step14d_record(
                row, win_scores_by_key.get(key, {}), q2_by_key.get(key),
                mode=sname, rng=rng, replay_ratio=args.replay_ratio,
            )
            layouts[tag] += 1
            if used_fb:
                n_fb += 1
            if nr is None:
                continue
            formatted.append(nr)
            qtypes[str(nr.get("q_type", "unknown"))] += 1
            ratios.append(float(nr.get("char_ratio", 1.0)))
            n_ctxs.append(int(nr.get("n_contexts", 0)))

        out_p = os.path.join(args.out_dir, out_filenames[sname])
        with open(out_p, "w", encoding="utf-8") as f:
            for r in formatted:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

        summary["splits"][sname] = {
            "count": len(formatted),
            "unanswerable": int(sum(int(r.get("is_unanswerable", 0)) for r in formatted)),
            "avg_char_ratio": round(sum(ratios) / max(1, len(ratios)), 4),
            "avg_n_contexts": round(sum(n_ctxs) / max(1, len(n_ctxs)), 3),
            "gold_retention_fallbacks": n_fb,
            "layouts": dict(layouts),
            "q_types": dict(qtypes),
        }

    summary["elapsed_sec"] = round(time.time() - t0, 2)
    with open(os.path.join(args.out_dir, "step14d_data_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    print(f"[Prep14D] Done in {summary['elapsed_sec']}s -> {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
