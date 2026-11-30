#!/usr/bin/env python3
"""
Phase 8 Step 8 Stage 1: Rejection-Sampled SFT & GRPO Dataset Prep for Answerer v3 (Colab G4).

Fixes Step 6 Answerer v2's excessive abstention (`abstain_rate=0.0817 -> LB 0.72425`) and
aligns contexts to the winning Step 7 Q2 (`18309929`) + Phase 5 LTR (`e3351560`, K=5/7 desc):
  1. Builds real-pipeline 2-hop & natural 1-hop contexts using Pass 1 -> Q2 (18309929) ->
     Pass 2 -> Phase 5 LTR (`e3351560`, K=5/7 desc), keeping only verified full-coverage
     answerable items and rare strict full-unanswerable items.
  2. Merges with leak-free Step 6 base pool while replacing high-abstention 10.1% unans
     with strict full-unanswerable examples capped at <= 4.5%.
  3. Runs G4 vLLM Rejection Sampling (Baseline 3c94c3a7 + Step 6 Soup 926468c8, Greedy +
     T=0.8 G=4 each = 10 candidates/item) to:
       - Up-weight hard/false-abstain boundary questions where sampling succeeded (SFT),
       - Select 4,500 high-variance multi-hop + natural QA + strict unans prompts for GRPO.

Compliance (Rule 6.2): Never prints or logs raw QA text, titles, or chunk contents.
"""

import os

os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")

import argparse
from collections import Counter, defaultdict
import contextlib
import gc
import importlib
import json
import pickle
import random
import re
import sys
import time
import unicodedata
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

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

from prepare_natural_qa_corpus_match import clean_title  # noqa: E402
from prepare_answerer_v2_step6 import (  # noqa: E402
    ABSTAIN_TARGET,
    _ensure_local_rag_data,
    _resolve_ruri_reranker_spec,
    extract_eval_titles,
    format_answer_prompt,
    load_jsonl,
    parse_answer_prompt,
)

BASE_QWEN_ID = "Qwen/Qwen3.5-0.8B"
BASE_QWEN_REV = "2fc06364715b967f1860aea9cf38778875588b17"
Q2_REPO = "haruaki-lab/qwen3.5-0.8b-rag-q2-generator"
Q2_BEST_REV = "183099297f3c5067c931ca77b379268d9c9645b3"
ANS_REPO = "haruaki-lab/qwen3.5-0.8b-rag-answerer"
ANS_BASELINE_REV = "3c94c3a7ee1c6c68e7df53a4d9274ec227d8a757"
ANS_STEP6_REV = "926468c8f02a33033dfd252378fbaf871ad00e0d"
PHASE5_LTR_REV = "e3351560da63dcd74cb1cbb0cdf12b7bfc63d92a"

ABSTAIN_TEXT = "資料からは特定できません"


def resolve_existing_path(candidates: Sequence[str], fallback: str = "") -> str:
    for p in candidates:
        if p and os.path.exists(p):
            return p
    return fallback or (candidates[0] if candidates else "")


def normalize_ja_answer(s: Any) -> str:
    if s is None:
        return ""
    t = unicodedata.normalize("NFKC", str(s)).strip().lower()
    t = re.sub(r"[\s\u3000]+", "", t)
    t = re.sub(r"[。、．，,\.！？!?\(\)（）「」『』\[\]【】\"'`]+", "", t)
    return t


def char_f1(pred: str, gold: str) -> float:
    p = normalize_ja_answer(pred)
    g = normalize_ja_answer(gold)
    if not p or not g:
        return float(p == g)
    common = Counter(p) & Counter(g)
    n_same = sum(common.values())
    if n_same == 0:
        return 0.0
    prec = n_same / len(p)
    rec = n_same / len(g)
    return 2.0 * prec * rec / (prec + rec)


def parse_answer_json(raw_text: str) -> Tuple[Optional[str], Optional[int], bool]:
    """Parse JSON {"answer": ..., "chunk_id": ...} with fallback to trailing {...} block."""
    s = (raw_text or "").strip()
    if "</think>" in s:
        s = s.split("</think>")[-1].strip()
    candidates = [s]
    m_all = list(re.finditer(r"\{[^{}]*\}", s, flags=re.DOTALL))
    if m_all:
        candidates.append(m_all[-1].group(0))
    for cand in candidates:
        try:
            obj = json.loads(cand)
        except Exception:
            continue
        if not isinstance(obj, dict) or "answer" not in obj or "chunk_id" not in obj:
            continue
        ans = obj.get("answer")
        cid = obj.get("chunk_id")
        if ans is None:
            continue
        ans_s = str(ans).strip()
        if cid is None:
            return ans_s, None, True
        if isinstance(cid, bool):
            return ans_s, None, False
        try:
            return ans_s, int(cid), True
        except Exception:
            return ans_s, None, False
    return None, None, False


def extract_allowed_cids(prompt: str) -> Set[int]:
    return {int(m) for m in re.findall(r"\[chunk_id=(\d+)\]", prompt or "")}


def compute_answerer_v3_reward(
    raw_output: str,
    gold_answer: str,
    gold_cid: Optional[int],
    is_unanswerable: int,
    allowed_cids: Optional[Set[int]] = None,
    supp_cids: Optional[Set[int]] = None,
) -> Dict[str, Any]:
    """
    Verified reward for Step 8 Answerer v3 in [-0.45, +1.00]:
      - Invalid JSON: -0.35
      - Unanswerable item: +0.80 if exact abstention (chunk_id=None), else 0.0 (-0.20 if out-of-ctx cid)
      - Answerable item:
          * False abstention ("資料からは特定できません" / chunk_id=None): -0.45
          * Normal answer:
              cid_score = 1.0 if pred_cid == gold_cid else (0.45 if pred_cid in supp_cids else 0.0)
              both = 1.0 if (em == 1 and pred_cid == gold_cid) else 0.0
              r = 0.50 * (0.80 * em + 0.20 * f1) + 0.25 * cid_score + 0.25 * both
              - 0.20 if pred_cid not in allowed_cids
    """
    pred_ans, pred_cid, valid = parse_answer_json(raw_output)
    if not valid or pred_ans is None:
        return {
            "reward": -0.35, "valid_json": 0, "em": 0.0, "f1": 0.0,
            "prim_hit": 0.0, "supp_hit": 0.0, "in_ctx": 0,
            "abstain": 0, "false_abstain": 0, "true_abstain": 0,
        }

    norm_pred = normalize_ja_answer(pred_ans)
    norm_abs = normalize_ja_answer(ABSTAIN_TEXT)
    is_abstain = (norm_pred == norm_abs) or (pred_cid is None and "特定できません" in norm_pred)
    in_ctx = 1 if (pred_cid is None or allowed_cids is None or pred_cid in allowed_cids) else 0

    if int(is_unanswerable) == 1:
        if is_abstain and pred_cid is None:
            return {
                "reward": 0.80, "valid_json": 1, "em": 1.0, "f1": 1.0,
                "prim_hit": 1.0, "supp_hit": 1.0, "in_ctx": 1,
                "abstain": 1, "false_abstain": 0, "true_abstain": 1,
            }
        pen = -0.20 if (pred_cid is not None and not in_ctx) else 0.0
        return {
            "reward": pen, "valid_json": 1, "em": 0.0, "f1": 0.0,
            "prim_hit": 0.0, "supp_hit": 0.0, "in_ctx": in_ctx,
            "abstain": int(is_abstain), "false_abstain": 0, "true_abstain": 0,
        }

    if is_abstain:
        return {
            "reward": -0.45, "valid_json": 1, "em": 0.0, "f1": 0.0,
            "prim_hit": 0.0, "supp_hit": 0.0, "in_ctx": 1,
            "abstain": 1, "false_abstain": 1, "true_abstain": 0,
        }

    em = 1.0 if norm_pred == normalize_ja_answer(gold_answer) else 0.0
    f1 = char_f1(pred_ans, gold_answer)
    prim_hit = 1.0 if (gold_cid is not None and pred_cid == int(gold_cid)) else 0.0
    if supp_cids:
        supp_hit = 1.0 if (pred_cid is not None and int(pred_cid) in supp_cids) else prim_hit
    else:
        supp_hit = prim_hit
    cid_score = 1.0 if prim_hit > 0.5 else (0.45 if supp_hit > 0.5 else 0.0)
    both = 1.0 if (em > 0.5 and prim_hit > 0.5) else 0.0

    r = 0.50 * (0.80 * em + 0.20 * f1) + 0.25 * cid_score + 0.25 * both
    if pred_cid is not None and not in_ctx:
        r -= 0.20
    r = max(-0.45, min(1.00, r))
    return {
        "reward": float(r), "valid_json": 1, "em": em, "f1": f1,
        "prim_hit": prim_hit, "supp_hit": supp_hit, "in_ctx": in_ctx,
        "abstain": 0, "false_abstain": 0, "true_abstain": 0,
    }


def parse_target_fields(target_str: str) -> Tuple[str, Optional[int]]:
    try:
        obj = json.loads(target_str)
        ans = str(obj.get("answer", "")).strip()
        cid = obj.get("chunk_id")
        return ans, (int(cid) if cid is not None else None)
    except Exception:
        return "", None


def infer_supp_cids_in_prompt(rec: Dict[str, Any], chunks: Sequence[Dict[str, Any]]) -> List[int]:
    supp_titles = {clean_title(t) for t in rec.get("supporting_titles", []) if t}
    cids = [int(c["chunk_id"]) for c in chunks if clean_title(c.get("title", "")) in supp_titles]
    prim = rec.get("primary_chunk_id")
    if prim is not None and int(prim) not in cids:
        cids.append(int(prim))
    return sorted(set(cids))


def is_strict_full_unans(rec: Dict[str, Any]) -> bool:
    """True only if ZERO supporting-title chunks appear in the prompt context."""
    if int(rec.get("is_unanswerable", 0)) != 1:
        return False
    chunks, _ = parse_answer_prompt(rec.get("prompt", ""))
    if not chunks:
        return False
    supp_titles = {clean_title(t) for t in rec.get("supporting_titles", []) if t}
    if not supp_titles:
        return True
    ctx_titles = {clean_title(c.get("title", "")) for c in chunks}
    return len(ctx_titles & supp_titles) == 0


def _apply_chat(tokenizer: Any, prompt: str) -> str:
    msgs = [{"role": "user", "content": prompt}]
    try:
        return tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
    except TypeError:
        return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def build_real_q2_pipeline_records(
    seed_2hop_recs: Sequence[Dict[str, Any]],
    nat_extra_items: Sequence[Dict[str, Any]],
    local_data: str,
    p2_ruri_dir: str,
    q2_repo: str,
    q2_rev: str,
    ruri_weight: float,
    w_lr: float,
    ckpt_dir: str,
    max_real_2hop: int,
    max_real_nat: int,
    max_real_unans: int,
    seed: int = 42,
) -> Tuple[List[Dict[str, Any]], Counter]:
    """Run Pass 1 -> Q2 (18309929) -> Pass 2 -> Phase 5 LTR (K=5/7 desc) on G4 to build exact prod contexts."""
    stats: Counter = Counter()
    out_cache = os.path.join(ckpt_dir, "real_q2_pipeline_records.jsonl")
    if os.path.isfile(out_cache):
        cached = load_jsonl(out_cache)
        if cached:
            print(f"[PrepV3:RealQ2] Loaded cached real-pipeline records: {len(cached):,}", flush=True)
            stats["loaded_from_cache"] = len(cached)
            return cached, stats

    from benchmark_rag_retrieval import (
        BM25Searcher,
        ChunkStore,
        EMBED_CONFIGS,
        EMB_INDICES,
        RERANKER_CONFIGS,
        free_gpu,
        search_dense_index,
    )
    from huggingface_hub import hf_hub_download
    import lightgbm  # noqa: F401
    from prepare_p1_answerer_data import (
        _sudachi_tok,
        run_bm25_gpu_batch,
        score_reranker_pairs_gpu_fast,
        zscore_scores,
    )
    from prepare_phase2b_q2_sft_data import format_q2_sft_prompt
    from prepare_q2_v2_step7 import (
        W_RRF,
        clean_q2_candidate,
        select_p1_top4_prompt_chunks,
        weighted_rrf_fuse,
    )
    from train_lean_ltr_v2 import build_phase5_30_features, predict_bundle_scores, slot_rank

    rng = random.Random(seed)
    items: List[Dict[str, Any]] = []

    # 1. Sample 2-hop items prioritizing bridge_strict & bridge_normal
    by_qt: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in seed_2hop_recs:
        if int(r.get("is_unanswerable", 0)) != 0 or r.get("primary_chunk_id") is None:
            continue
        qt = r.get("q_type", "single_hop")
        if qt == "single_hop":
            continue
        chunks, q = parse_answer_prompt(r.get("prompt", ""))
        ans, cid = parse_target_fields(r.get("target", ""))
        if not q or not ans or cid is None:
            continue
        supp_titles = [t for t in r.get("supporting_titles", []) if t]
        if not supp_titles:
            continue
        by_qt[qt].append({
            "q_id": f"rq2_{r['q_id']}",
            "orig_q_id": r["q_id"],
            "q_type": qt,
            "source": "real_q2_2hop",
            "question": q,
            "gold_answer": ans,
            "primary_chunk_id": int(cid),
            "supporting_titles": supp_titles,
            "supp_cids_hint": infer_supp_cids_in_prompt(r, chunks),
        })

    for lst in by_qt.values():
        rng.shuffle(lst)

    chosen_2h: List[Dict[str, Any]] = []
    if max_real_2hop > 0:
        # Take all bridge_strict/relational first, then split remainder evenly
        for qt in ("bridge_strict", "bridge_relational"):
            take = by_qt.get(qt, [])[: max_real_2hop]
            chosen_2h.extend(take)
        rem_cap = max(0, max_real_2hop - len(chosen_2h))
        other_qts = [qt for qt in sorted(by_qt.keys()) if qt not in ("bridge_strict", "bridge_relational")]
        if other_qts and rem_cap > 0:
            per_qt = max(1, rem_cap // len(other_qts))
            leftover: List[Dict[str, Any]] = []
            for qt in other_qts:
                lst = by_qt[qt]
                chosen_2h.extend(lst[:per_qt])
                leftover.extend(lst[per_qt:])
            if len(chosen_2h) < max_real_2hop:
                rng.shuffle(leftover)
                chosen_2h.extend(leftover[: max_real_2hop - len(chosen_2h)])
        chosen_2h = chosen_2h[:max_real_2hop]
    items.extend(chosen_2h)

    # 2. Sample extra natural 1-hop items
    nat_pool = list(nat_extra_items)
    rng.shuffle(nat_pool)
    for it in nat_pool[:max_real_nat]:
        prim = it.get("primary_chunk_id")
        ans = (it.get("answer") or "").strip()
        q = (it.get("question") or "").strip()
        if prim is None or not ans or not q:
            continue
        items.append({
            "q_id": f"rnat_{it['q_id']}",
            "orig_q_id": it["q_id"],
            "q_type": it.get("q_type", "single_hop"),
            "source": f"real_q2_{it.get('synthesis_source', 'natural')}",
            "question": q,
            "gold_answer": ans,
            "primary_chunk_id": int(prim),
            "supporting_titles": list(it.get("supporting_titles", [])),
            "supp_cids_hint": [int(c) for c in it.get("supporting_chunk_ids", [prim])],
        })

    if not items:
        return [], stats

    print(f"[PrepV3:RealQ2] Running full production retrieval on {len(items):,} items...", flush=True)
    store = ChunkStore(os.path.join(local_data, "data", "chunks"), os.path.join(local_data, "index"))

    # --- Pass 1 ---
    q1_list = list(dict.fromkeys(x["question"] for x in items))
    bm25 = BM25Searcher(os.path.join(local_data, "index", "bm25-sudachi-c"))
    p1_bm25 = run_bm25_gpu_batch(bm25, q1_list, k=150, batch_size=512)
    del bm25
    free_gpu()

    p1_ruri = search_dense_index(
        os.path.join(local_data, "index", EMB_INDICES["ruri"]), EMBED_CONFIGS["ruri"],
        q1_list, top_k=150, embed_bs=256, name="v3_p1_ruri",
    )
    p1_bge = search_dense_index(
        os.path.join(local_data, "index", EMB_INDICES["bge"]), EMBED_CONFIGS["bge"],
        q1_list, top_k=150, embed_bs=256, name="v3_p1_bge",
    )

    p1_rrf: Dict[str, List[Tuple[int, float]]] = {}
    p1_rm: Dict[str, Dict[str, Dict[int, int]]] = {}
    p1_cands: Dict[str, List[int]] = {}
    needed_cids: Set[int] = set()
    for it in items:
        qid, q1 = it["q_id"], it["question"]
        per_r = {"bm25": p1_bm25.get(q1, []), "ruri": p1_ruri.get(q1, []), "bge": p1_bge.get(q1, [])}
        p1_rm[qid] = {r: {int(c): rk for rk, (c, _) in enumerate(lst, 1)} for r, lst in per_r.items()}
        fused = weighted_rrf_fuse(per_r, W_RRF, k=60)
        p1_rrf[qid] = fused
        cands = [c for c, _ in fused[:35]]
        p1_cands[qid] = cands
        needed_cids.update(cands)
        needed_cids.add(int(it["primary_chunk_id"]))
        needed_cids.update(it["supp_cids_hint"])

    chunk_map: Dict[int, Dict[str, Any]] = {}
    for c in store.get_chunks(sorted(needed_cids)):
        chunk_map[int(c["chunk_id"])] = c

    flat_meta_p1, flat_qs_p1, flat_ps_p1 = [], [], []
    for it in items:
        qid, q1 = it["q_id"], it["question"]
        for c in p1_cands[qid]:
            cobj = chunk_map.get(c)
            if cobj is None:
                continue
            flat_meta_p1.append((qid, c))
            flat_qs_p1.append(q1)
            flat_ps_p1.append(f"{cobj['title']}\n{cobj['text']}")

    ruri_spec = _resolve_ruri_reranker_spec(RERANKER_CONFIGS["ruri"], p2_ruri_dir)
    bge_spec = dict(RERANKER_CONFIGS["bge"])
    raw_p1_r = score_reranker_pairs_gpu_fast(ruri_spec, flat_qs_p1, flat_ps_p1, batch_size=1024, num_workers=4, label="V3-P1:Ruri")
    raw_p1_b = score_reranker_pairs_gpu_fast(bge_spec, flat_qs_p1, flat_ps_p1, batch_size=1024, num_workers=4, label="V3-P1:BGE")
    del flat_qs_p1, flat_ps_p1
    free_gpu()

    p1_rr_raw: Dict[str, Dict[int, float]] = defaultdict(dict)
    p1_bg_raw: Dict[str, Dict[int, float]] = defaultdict(dict)
    for (qid, cid), sr, sb in zip(flat_meta_p1, raw_p1_r, raw_p1_b):
        p1_rr_raw[qid][cid] = sr
        p1_bg_raw[qid][cid] = sb

    w_r = float(ruri_weight)
    w_b = 1.0 - w_r
    p1_rz: Dict[str, Dict[int, float]] = {}
    p1_bz: Dict[str, Dict[int, float]] = {}
    p1_rb: Dict[str, Dict[int, float]] = {}
    q2_prompts: List[str] = []
    for it in items:
        qid, q1 = it["q_id"], it["question"]
        rz = zscore_scores(p1_rr_raw.get(qid, {}))
        bz = zscore_scores(p1_bg_raw.get(qid, {}))
        rb = {c: w_r * rz.get(c, 0.0) + w_b * bz.get(c, 0.0) for c in p1_rr_raw.get(qid, {})}
        p1_rz[qid], p1_bz[qid], p1_rb[qid] = rz, bz, rb
        ranked = [c for c, _ in sorted(rb.items(), key=lambda kv: (-kv[1], kv[0]))]
        top4 = select_p1_top4_prompt_chunks(ranked, chunk_map, title_cap=2, top_n=4)
        q2_prompts.append(format_q2_sft_prompt(q1, top4))

    # --- Q2 Generation (vLLM greedy with winning Q2 18309929) ---
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tok_q2 = AutoTokenizer.from_pretrained(q2_repo, revision=q2_rev)
    fmt_q2_prompts = [_apply_chat(tok_q2, p) for p in q2_prompts]
    llm_q2 = LLM(
        model=q2_repo,
        revision=q2_rev,
        dtype="bfloat16",
        max_model_len=2048,
        gpu_memory_utilization=0.45,
        enforce_eager=True,
        limit_mm_per_prompt={"image": 0, "video": 0},
        seed=seed,
    )
    q2_outs = llm_q2.generate(fmt_q2_prompts, SamplingParams(temperature=0.0, max_tokens=48), use_tqdm=False)
    try:
        from vllm.distributed.parallel_state import destroy_distributed_environment, destroy_model_parallel
        destroy_model_parallel()
        destroy_distributed_environment()
    except Exception:
        pass
    del llm_q2
    free_gpu()

    q2_by_qid: Dict[str, str] = {}
    unique_q2: List[str] = []
    seen_q2: Set[str] = set()
    for it, out in zip(items, q2_outs):
        cq = clean_q2_candidate(out.outputs[0].text, it["question"])
        q2_val = cq if cq else "NONE"
        q2_by_qid[it["q_id"]] = q2_val
        if q2_val != "NONE" and q2_val not in seen_q2:
            seen_q2.add(q2_val)
            unique_q2.append(q2_val)
    print(f"[PrepV3:RealQ2] Active Pass-2={len(unique_q2):,} unique queries / {len(items):,} items", flush=True)

    # --- Pass 2 Retrieval ---
    p2_bm25, p2_ruri, p2_bge = {}, {}, {}
    if unique_q2:
        bm25 = BM25Searcher(os.path.join(local_data, "index", "bm25-sudachi-c"))
        p2_bm25 = run_bm25_gpu_batch(bm25, unique_q2, k=60, batch_size=512)
        del bm25
        free_gpu()
        p2_ruri = search_dense_index(
            os.path.join(local_data, "index", EMB_INDICES["ruri"]), EMBED_CONFIGS["ruri"],
            unique_q2, top_k=60, embed_bs=256, name="v3_p2_ruri",
        )
        p2_bge = search_dense_index(
            os.path.join(local_data, "index", EMB_INDICES["bge"]), EMBED_CONFIGS["bge"],
            unique_q2, top_k=60, embed_bs=256, name="v3_p2_bge",
        )

    p2_rrf_by_q2: Dict[str, List[Tuple[int, float]]] = {}
    p2_rm_by_q2: Dict[str, Dict[str, Dict[int, int]]] = {}
    p2_cids_by_q2: Dict[str, List[int]] = {}
    extra_cids: Set[int] = set()
    for q2 in unique_q2:
        per_r = {"bm25": p2_bm25.get(q2, []), "ruri": p2_ruri.get(q2, []), "bge": p2_bge.get(q2, [])}
        p2_rm_by_q2[q2] = {r: {int(c): rk for rk, (c, _) in enumerate(lst, 1)} for r, lst in per_r.items()}
        fused = weighted_rrf_fuse(per_r, W_RRF, k=60)[:60]
        p2_rrf_by_q2[q2] = fused
        cids = [c for c, _ in fused]
        p2_cids_by_q2[q2] = cids
        for c in cids:
            if c not in chunk_map:
                extra_cids.add(c)
    if extra_cids:
        for c in store.get_chunks(sorted(extra_cids)):
            chunk_map[int(c["chunk_id"])] = c
    store.close()

    flat_meta_p2, flat_qs_p2, flat_ps_p2 = [], [], []
    for q2 in unique_q2:
        for c in p2_cids_by_q2[q2]:
            cobj = chunk_map.get(c)
            if cobj is None:
                continue
            flat_meta_p2.append((q2, c))
            flat_qs_p2.append(q2)
            flat_ps_p2.append(f"{cobj['title']}\n{cobj['text']}")

    p2_rz_by_q2: Dict[str, Dict[int, float]] = {}
    p2_bz_by_q2: Dict[str, Dict[int, float]] = {}
    if flat_meta_p2:
        raw_p2_rr = score_reranker_pairs_gpu_fast(ruri_spec, flat_qs_p2, flat_ps_p2, batch_size=1024, num_workers=4, label="V3-P2:Ruri")
        raw_p2_bg = score_reranker_pairs_gpu_fast(bge_spec, flat_qs_p2, flat_ps_p2, batch_size=1024, num_workers=4, label="V3-P2:BGE")
        del flat_qs_p2, flat_ps_p2
        free_gpu()
        rr_tmp: Dict[str, Dict[int, float]] = defaultdict(dict)
        bg_tmp: Dict[str, Dict[int, float]] = defaultdict(dict)
        for (q2, cid), sr, sb in zip(flat_meta_p2, raw_p2_rr, raw_p2_bg):
            rr_tmp[q2][cid] = sr
            bg_tmp[q2][cid] = sb
        for q2 in unique_q2:
            p2_rz_by_q2[q2] = zscore_scores(rr_tmp.get(q2, {}))
            p2_bz_by_q2[q2] = zscore_scores(bg_tmp.get(q2, {}))

    # --- Phase 5 LTR Ranking -> K=5/7 descending ---
    ltr_path = hf_hub_download(repo_id=q2_repo, revision=PHASE5_LTR_REV, filename="phase3_ltr_bundle.pkl")
    with open(ltr_path, "rb") as pf:
        ltr_bundle = pickle.load(pf)

    rows_by_qid: Dict[str, List[Dict[str, Any]]] = {}
    item_by_qid: Dict[str, Dict[str, Any]] = {}
    for it in items:
        qid, q1 = it["q_id"], it["question"]
        item_by_qid[qid] = it
        q2 = q2_by_qid[qid]
        p2_act = int(q2 != "NONE")
        p1_d = dict(p1_rrf[qid])
        p2_d = dict(p2_rrf_by_q2.get(q2, [])) if p2_act else {}
        p1_rz_d, p1_bz_d = p1_rz[qid], p1_bz[qid]
        p2_rz_d = p2_rz_by_q2.get(q2, {}) if p2_act else {}
        p2_bz_d = p2_bz_by_q2.get(q2, {}) if p2_act else {}
        p2_rm = p2_rm_by_q2.get(q2, {}) if p2_act else {}

        p1_top = p1_cands[qid]
        p2_top = p2_cids_by_q2.get(q2, [])[:35] if p2_act else []
        merged_cids = list(dict.fromkeys(p1_top + p2_top))
        if not merged_cids:
            continue

        q1_toks = set(_sudachi_tok(q1))
        q2_toks = set(_sudachi_tok(q2)) if p2_act else set()
        t_to_id: Dict[str, int] = {}
        rows: List[Dict[str, Any]] = []
        for cid in merged_cids:
            cobj = chunk_map.get(cid)
            if not cobj:
                continue
            title = cobj.get("title", "")
            text = cobj.get("text", "")
            ctoks = set(_sudachi_tok(f"{title} {text}"))
            tgid = t_to_id.setdefault(title, len(t_to_id))
            rows.append({
                "q_id": qid,
                "chunk_id": cid,
                "q_type": it["q_type"],
                "label_supporting": 0,
                "label_primary": 0,
                "title_group_id": tgid,
                "pass2_active": p2_act,
                "p1_rrf": float(p1_d.get(cid, 0.0)),
                "p2_rrf": float(p2_d.get(cid, 0.0)),
                "p1_hit_count": sum(1 for r in ("bm25", "ruri", "bge") if cid in p1_rm[qid][r]),
                "p2_hit_count": sum(1 for r in ("bm25", "ruri", "bge") if cid in p2_rm.get(r, {})),
                "p1_rerank_ruri_z": float(p1_rz_d.get(cid, -3.0)),
                "p1_rerank_bge_z": float(p1_bz_d.get(cid, -3.0)),
                "p2_rerank_ruri_z": float(p2_rz_d.get(cid, -3.0)),
                "p2_rerank_bge_z": float(p2_bz_d.get(cid, -3.0)),
                "q1_tok_overlap": len(q1_toks & ctoks) / max(1, len(q1_toks)),
                "q2_tok_overlap": len(q2_toks & ctoks) / max(1, len(q2_toks)) if q2_toks else 0.0,
                "title_in_q1": int(bool(title and title in q1)),
                "text_len": len(text),
            })
        if rows:
            rows_by_qid[qid] = rows

    qids, _, cids_per_q, X_per_q, _, _, aux_per_q = build_phase5_30_features(rows_by_qid, ruri_weight=ruri_weight)

    real_records: List[Dict[str, Any]] = []
    unans_added = 0
    for i, qid in enumerate(qids):
        it = item_by_qid[qid]
        s_ens = predict_bundle_scores(ltr_bundle, X_per_q[i], w_lr=w_lr)
        ranked = slot_rank(cids_per_q[i], s_ens, aux_per_q[i], h1_slots=3, h2_slots=3, max_per_title=0)
        k_lim = 7 if aux_per_q[i]["pass2_active"] else 5
        top_cids = ranked[:k_lim]
        ctxs = [chunk_map[c] for c in top_cids if c in chunk_map]
        if not ctxs:
            continue

        prim_cid = int(it["primary_chunk_id"])
        supp_titles_clean = {clean_title(t) for t in it["supporting_titles"] if t}
        ctx_titles_clean = {clean_title(c.get("title", "")) for c in ctxs}
        prim_present = any(int(c["chunk_id"]) == prim_cid for c in ctxs)
        all_titles_present = supp_titles_clean.issubset(ctx_titles_clean) if supp_titles_clean else prim_present
        zero_titles_present = len(ctx_titles_clean & supp_titles_clean) == 0 if supp_titles_clean else (not prim_present)

        if prim_present and all_titles_present:
            supp_cids = sorted({int(c["chunk_id"]) for c in ctxs if clean_title(c.get("title", "")) in supp_titles_clean} | {prim_cid})
            real_records.append({
                "q_id": qid,
                "q_type": it["q_type"],
                "source": it["source"],
                "supporting_titles": it["supporting_titles"],
                "supporting_chunk_ids": supp_cids,
                "n_contexts": len(ctxs),
                "is_unanswerable": 0,
                "primary_chunk_id": prim_cid,
                "gold_answer": it["gold_answer"],
                "prompt": format_answer_prompt(it["question"], ctxs),
                "target": json.dumps({"answer": it["gold_answer"], "chunk_id": prim_cid}, ensure_ascii=False, separators=(",", ":")),
            })
            stats[f"pos_{it['source']}"] += 1
        elif zero_titles_present and unans_added < max_real_unans:
            real_records.append({
                "q_id": f"{qid}_unans",
                "q_type": it["q_type"],
                "source": "real_q2_full_unans",
                "supporting_titles": it["supporting_titles"],
                "supporting_chunk_ids": [],
                "n_contexts": len(ctxs),
                "is_unanswerable": 1,
                "primary_chunk_id": None,
                "gold_answer": ABSTAIN_TEXT,
                "prompt": format_answer_prompt(it["question"], ctxs),
                "target": ABSTAIN_TARGET,
            })
            unans_added += 1
            stats["unans_full_miss"] += 1
        else:
            stats["skip_partial_coverage"] += 1

    os.makedirs(ckpt_dir, exist_ok=True)
    with open(out_cache, "w", encoding="utf-8") as f:
        for r in real_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[PrepV3:RealQ2] Built {len(real_records):,} real-pipeline records | {dict(stats)}", flush=True)
    return real_records, stats


def run_vllm_rejection_sampling(
    pool_records: Sequence[Dict[str, Any]],
    models: Sequence[Tuple[str, str, Optional[str]]],
    group_size: int = 4,
    temperature: float = 0.8,
    max_tokens: int = 96,
    gpu_memory_utilization: float = 0.45,
    seed: int = 42,
) -> Dict[str, List[Tuple[str, str]]]:
    """
    Run Greedy + T=0.8 sampling for each model via vLLM structured outputs.
    Returns q_id -> list of (mode_tag, raw_output_text).
    """
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.sampling_params import StructuredOutputsParams
    from benchmark_rag_retrieval import free_gpu

    try:
        m = importlib.import_module("vllm.utils.system_utils")
        if hasattr(m, "suppress_stdout"):
            m.suppress_stdout = contextlib.nullcontext
    except ImportError:
        pass

    allowed_list: List[List[int]] = []
    prompts_raw: List[str] = []
    for r in pool_records:
        cids = sorted(extract_allowed_cids(r["prompt"]))
        allowed_list.append(cids)
        prompts_raw.append(r["prompt"])

    outputs_by_qid: Dict[str, List[Tuple[str, str]]] = defaultdict(list)

    for label, mpath, mrev in models:
        kw = {"revision": mrev} if mrev else {}
        tok = AutoTokenizer.from_pretrained(mpath, **kw)
        if not getattr(tok, "chat_template", None):
            tok.chat_template = AutoTokenizer.from_pretrained(BASE_QWEN_ID, revision=BASE_QWEN_REV).chat_template
        fmt_prompts = [_apply_chat(tok, p) for p in prompts_raw]

        llm_kw: Dict[str, Any] = {
            "model": mpath,
            "dtype": "bfloat16",
            "max_model_len": 8192,
            "gpu_memory_utilization": gpu_memory_utilization,
            "enforce_eager": True,
            "enable_prefix_caching": True,
            "limit_mm_per_prompt": {"image": 0, "video": 0},
            "seed": seed,
        }
        if mrev:
            llm_kw["revision"] = mrev

        print(f"[RS:vLLM] Loading {label} ({mpath}, rev={mrev}) for {len(fmt_prompts):,} prompts...", flush=True)
        llm = LLM(**llm_kw)

        # 1. Greedy pass (T=0.0)
        greedy_params = [
            SamplingParams(
                temperature=0.0,
                max_tokens=max_tokens,
                seed=seed,
                structured_outputs=StructuredOutputsParams(json={
                    "type": "object",
                    "properties": {
                        "answer": {"type": "string"},
                        "chunk_id": {"enum": cids + [None]},
                    },
                    "required": ["answer", "chunk_id"],
                    "additionalProperties": False,
                }),
            )
            for cids in allowed_list
        ]
        t0 = time.time()
        g_outs = llm.generate(fmt_prompts, greedy_params, use_tqdm=False)
        for rec, o in zip(pool_records, g_outs):
            outputs_by_qid[rec["q_id"]].append((f"{label}:greedy", o.outputs[0].text))
        print(f"  [RS:{label}] Greedy finished in {time.time() - t0:.1f}s", flush=True)

        # 2. Stochastic pass (T=0.8, n=group_size)
        if group_size > 0:
            samp_params = [
                SamplingParams(
                    n=group_size,
                    temperature=temperature,
                    top_p=0.95,
                    top_k=20,
                    max_tokens=max_tokens,
                    seed=seed,
                    structured_outputs=StructuredOutputsParams(json={
                        "type": "object",
                        "properties": {
                            "answer": {"type": "string"},
                            "chunk_id": {"enum": cids + [None]},
                        },
                        "required": ["answer", "chunk_id"],
                        "additionalProperties": False,
                    }),
                )
                for cids in allowed_list
            ]
            t1 = time.time()
            s_outs = llm.generate(fmt_prompts, samp_params, use_tqdm=False)
            for rec, o in zip(pool_records, s_outs):
                for cand in o.outputs:
                    outputs_by_qid[rec["q_id"]].append((f"{label}:samp", cand.text))
            print(f"  [RS:{label}] Sampling (G={group_size}, T={temperature}) finished in {time.time() - t1:.1f}s", flush=True)

        try:
            from vllm.distributed.parallel_state import destroy_distributed_environment, destroy_model_parallel
            destroy_model_parallel()
            destroy_distributed_environment()
        except Exception:
            pass
        del llm
        free_gpu()
        time.sleep(2.0)

    return outputs_by_qid


def _record_norm(rec: Dict[str, Any]) -> Dict[str, Any]:
    ans, cid = parse_target_fields(rec.get("target", ""))
    chunks, _ = parse_answer_prompt(rec.get("prompt", ""))
    supp_cids = rec.get("supporting_chunk_ids") or infer_supp_cids_in_prompt(rec, chunks)
    is_unans = int(rec.get("is_unanswerable", 0))
    return {
        "q_id": str(rec["q_id"]),
        "q_type": str(rec.get("q_type", "single_hop")),
        "source": str(rec.get("source", "unknown")),
        "supporting_titles": list(rec.get("supporting_titles", [])),
        "supporting_chunk_ids": [int(c) for c in supp_cids],
        "n_contexts": len(chunks),
        "is_unanswerable": is_unans,
        "primary_chunk_id": None if is_unans else (int(cid) if cid is not None else rec.get("primary_chunk_id")),
        "gold_answer": ABSTAIN_TEXT if is_unans else (rec.get("gold_answer") or ans),
        "prompt": rec["prompt"],
        "target": ABSTAIN_TARGET if is_unans else json.dumps(
            {"answer": rec.get("gold_answer") or ans, "chunk_id": int(cid) if cid is not None else rec.get("primary_chunk_id")},
            ensure_ascii=False,
            separators=(",", ":"),
        ),
    }


def assemble_sft_and_grpo_datasets(
    base_train_norm: Sequence[Dict[str, Any]],
    real_q2_norm: Sequence[Dict[str, Any]],
    val_norm: Sequence[Dict[str, Any]],
    rs_outputs: Dict[str, List[Tuple[str, str]]],
    max_unans_ratio: float = 0.045,
    grpo_train_max: int = 4500,
    grpo_val_max: int = 400,
    seed: int = 42,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    """Build rejection-sampled preference SFT train/val and variance-filtered GRPO train/val."""
    rng = random.Random(seed)
    stats: Counter = Counter()

    # Combine base + real_q2 (strict full-unans only for unanswerable)
    pool_pos: List[Dict[str, Any]] = []
    pool_unans: List[Dict[str, Any]] = []
    for rec in list(base_train_norm) + list(real_q2_norm):
        if int(rec["is_unanswerable"]) == 1:
            if is_strict_full_unans(rec):
                pool_unans.append(rec)
                stats["keep_strict_full_unans"] += 1
            else:
                stats["drop_partial_unans"] += 1
        else:
            pool_pos.append(rec)

    sft_pos: List[Dict[str, Any]] = []
    grpo_scored: List[Tuple[float, Dict[str, Any]]] = []

    for rec in pool_pos:
        qid = rec["q_id"]
        cands = rs_outputs.get(qid, [])
        allowed = extract_allowed_cids(rec["prompt"])
        supp = set(rec.get("supporting_chunk_ids", []))
        gold_ans = rec["gold_answer"]
        gold_cid = rec["primary_chunk_id"]

        if not cands:
            sft_pos.append(rec)
            stats["sft_pos_no_rs"] += 1
            continue

        greedy_infos = []
        all_infos = []
        win_em_cid = False
        any_false_abst = False
        for mode, txt in cands:
            inf = compute_answerer_v3_reward(txt, gold_ans, gold_cid, 0, allowed, supp)
            all_infos.append(inf)
            if mode.endswith(":greedy"):
                greedy_infos.append(inf)
            if inf["false_abstain"] == 1:
                any_false_abst = True
            if inf["em"] > 0.5 and inf["prim_hit"] > 0.5:
                win_em_cid = True

        greedy_all_ok = len(greedy_infos) > 0 and all(x["em"] > 0.5 and x["prim_hit"] > 0.5 for x in greedy_infos)
        greedy_any_fail = any(x["em"] < 0.5 or x["prim_hit"] < 0.5 or x["false_abstain"] == 1 for x in greedy_infos)

        # Preference SFT selection:
        # 1) Always include gold trajectory 1x
        # 2) Up-weight (+1x extra) hard/false-abstain questions rescued by rejection sampling!
        sft_pos.append(rec)
        if greedy_any_fail and win_em_cid:
            rec_boost = dict(rec, q_id=f"{qid}__rs2")
            sft_pos.append(rec_boost)
            stats["sft_rs_boosted_2x"] += 1
        elif greedy_all_ok:
            stats["sft_easy_1x"] += 1
        else:
            stats["sft_hard_allmiss_1x"] += 1

        # GRPO candidate scoring (prefer reward variance, boundary pass rate, multi-hop & false_abstain repairs)
        rewards = [x["reward"] for x in all_infos]
        spread = (max(rewards) - min(rewards)) if rewards else 0.0
        pass_rate = sum(1 for x in all_infos if x["em"] > 0.5 and x["prim_hit"] > 0.5) / max(1, len(all_infos))
        is_2hop = rec["q_type"] != "single_hop"
        is_real = rec["source"].startswith("real_q2")
        prio = (
            spread
            + (0.35 if 0.05 <= pass_rate <= 0.85 else 0.0)
            + (0.25 if any_false_abst else 0.0)
            + (0.20 if is_real else 0.0)
            + (0.15 if rec["q_type"] in ("bridge_strict", "bridge_normal", "bridge_relational") else 0.0)
            + (0.05 if is_2hop else 0.0)
        )
        grpo_row = {
            "q_id": qid,
            "q_type": rec["q_type"],
            "source": rec["source"],
            "supporting_titles": rec["supporting_titles"],
            "supporting_chunk_ids": rec["supporting_chunk_ids"],
            "is_unanswerable": 0,
            "gold_cid": gold_cid,
            "gold_answer": gold_ans,
            "allowed_cids": sorted(allowed),
            "prompt": rec["prompt"],
            "rs_spread": round(spread, 4),
            "rs_pass_rate": round(pass_rate, 4),
        }
        grpo_scored.append((prio, grpo_row))

    # Cap unanswerable in SFT to <= max_unans_ratio (e.g. 4.5%) so model never over-abstains
    max_unans_sft = int(len(sft_pos) * max_unans_ratio / max(1e-6, 1.0 - max_unans_ratio))
    rng.shuffle(pool_unans)
    sft_unans = pool_unans[:max_unans_sft]
    sft_train = sft_pos + sft_unans
    rng.shuffle(sft_train)

    # Strict SFT val (also capped at <= max_unans_ratio)
    val_pos = [r for r in val_norm if int(r["is_unanswerable"]) == 0]
    val_unans = [r for r in val_norm if int(r["is_unanswerable"]) == 1 and is_strict_full_unans(r)]
    max_unans_val = int(len(val_pos) * max_unans_ratio / max(1e-6, 1.0 - max_unans_ratio))
    rng.shuffle(val_unans)
    sft_val = val_pos + val_unans[:max_unans_val]
    rng.shuffle(sft_val)

    # GRPO train selection with type & domain balance
    grpo_scored.sort(key=lambda x: (-x[0], x[1]["q_id"]))
    unans_cap = max(50, int(round(grpo_train_max * max_unans_ratio)))
    pos_cap = grpo_train_max - unans_cap

    real_2h = [row for _, row in grpo_scored if row["source"].startswith("real_q2") and row["q_type"] != "single_hop"]
    syn_2h = [row for _, row in grpo_scored if not row["source"].startswith("real_q2") and row["q_type"] != "single_hop"]
    nat_1h = [row for _, row in grpo_scored if row["q_type"] == "single_hop" and "natural" in row["source"]]
    other_1h = [row for _, row in grpo_scored if row["q_type"] == "single_hop" and "natural" not in row["source"]]

    q_real = int(pos_cap * 0.42)
    q_syn2 = int(pos_cap * 0.30)
    q_nat1 = int(pos_cap * 0.24)
    q_oth1 = pos_cap - q_real - q_syn2 - q_nat1

    grpo_pos_sel: List[Dict[str, Any]] = []
    used_qids: Set[str] = set()
    for bucket, cap in ((real_2h, q_real), (syn_2h, q_syn2), (nat_1h, q_nat1), (other_1h, q_oth1)):
        for row in bucket[:cap]:
            if row["q_id"] not in used_qids:
                grpo_pos_sel.append(row)
                used_qids.add(row["q_id"])
    if len(grpo_pos_sel) < pos_cap:
        for _, row in grpo_scored:
            if row["q_id"] not in used_qids:
                grpo_pos_sel.append(row)
                used_qids.add(row["q_id"])
                if len(grpo_pos_sel) >= pos_cap:
                    break

    grpo_unans_sel: List[Dict[str, Any]] = []
    for rec in pool_unans[:unans_cap]:
        grpo_unans_sel.append({
            "q_id": rec["q_id"],
            "q_type": rec["q_type"],
            "source": rec["source"],
            "supporting_titles": rec["supporting_titles"],
            "supporting_chunk_ids": [],
            "is_unanswerable": 1,
            "gold_cid": None,
            "gold_answer": ABSTAIN_TEXT,
            "allowed_cids": sorted(extract_allowed_cids(rec["prompt"])),
            "prompt": rec["prompt"],
        })
    grpo_train = grpo_pos_sel + grpo_unans_sel
    rng.shuffle(grpo_train)

    # GRPO Val (400 items: ~150 natural 1-hop + ~210 2-hop + ~40 strict unans)
    v_nat = [r for r in val_pos if "natural" in r["source"] and r["q_type"] == "single_hop"]
    v_2h = [r for r in val_pos if r["q_type"] != "single_hop"]
    v_1h_syn = [r for r in val_pos if "natural" not in r["source"] and r["q_type"] == "single_hop"]
    rng.shuffle(v_nat)
    rng.shuffle(v_2h)
    rng.shuffle(v_1h_syn)

    gval_unans_cap = min(len(val_unans), max(20, int(round(grpo_val_max * 0.08))))
    gval_pos_cap = grpo_val_max - gval_unans_cap
    gval_nat_cap = min(len(v_nat), int(gval_pos_cap * 0.42))
    gval_2h_cap = min(len(v_2h), gval_pos_cap - gval_nat_cap)
    gval_sel_raw = v_nat[:gval_nat_cap] + v_2h[:gval_2h_cap]
    if len(gval_sel_raw) < gval_pos_cap:
        rem_pool = v_2h[gval_2h_cap:] + v_nat[gval_nat_cap:] + v_1h_syn
        gval_sel_raw.extend(rem_pool[: gval_pos_cap - len(gval_sel_raw)])
    gval_sel_raw.extend(val_unans[:gval_unans_cap])

    grpo_val: List[Dict[str, Any]] = []
    for rec in gval_sel_raw:
        is_u = int(rec["is_unanswerable"])
        grpo_val.append({
            "q_id": rec["q_id"],
            "q_type": rec["q_type"],
            "source": rec["source"],
            "supporting_titles": rec["supporting_titles"],
            "supporting_chunk_ids": rec.get("supporting_chunk_ids", []),
            "is_unanswerable": is_u,
            "gold_cid": None if is_u else rec["primary_chunk_id"],
            "gold_answer": ABSTAIN_TEXT if is_u else rec["gold_answer"],
            "allowed_cids": sorted(extract_allowed_cids(rec["prompt"])),
            "prompt": rec["prompt"],
        })
    rng.shuffle(grpo_val)

    summary = {
        "sft_train_count": len(sft_train),
        "sft_train_unans": len(sft_unans),
        "sft_train_unans_ratio": round(len(sft_unans) / max(1, len(sft_train)), 4),
        "sft_val_count": len(sft_val),
        "grpo_train_count": len(grpo_train),
        "grpo_train_unans": len(grpo_unans_sel),
        "grpo_val_count": len(grpo_val),
        "sft_train_by_source": dict(Counter(r["source"] for r in sft_train)),
        "sft_train_by_type": dict(Counter(r["q_type"] for r in sft_train)),
        "grpo_train_by_source": dict(Counter(r["source"] for r in grpo_train)),
        "grpo_train_by_type": dict(Counter(r["q_type"] for r in grpo_train)),
        "rs_stats": dict(stats),
    }
    return sft_train, sft_val, grpo_train, grpo_val, summary


def run_self_test() -> None:
    allowed = {10, 20, 30}
    supp = {10, 20}
    # 1. False abstention heavily penalized
    r_fa = compute_answerer_v3_reward('{"answer":"資料からは特定できません","chunk_id":null}', "東京", 20, 0, allowed, supp)
    assert r_fa["reward"] == -0.45 and r_fa["false_abstain"] == 1
    # 2. Exact match + primary cid = +1.0
    r_ok = compute_answerer_v3_reward('{"answer":"東京","chunk_id":20}', "東京", 20, 0, allowed, supp)
    assert abs(r_ok["reward"] - 1.0) < 1e-6 and r_ok["em"] == 1.0 and r_ok["prim_hit"] == 1.0
    # 3. Exact match + supporting other cid > wrong cid
    r_supp = compute_answerer_v3_reward('{"answer":"東京","chunk_id":10}', "東京", 20, 0, allowed, supp)
    r_badc = compute_answerer_v3_reward('{"answer":"東京","chunk_id":30}', "東京", 20, 0, allowed, supp)
    assert 1.0 > r_supp["reward"] > r_badc["reward"] > 0.0
    # 4. Unanswerable exact abstention
    r_ta = compute_answerer_v3_reward('{"answer":"資料からは特定できません","chunk_id":null}', "資料からは特定できません", None, 1, allowed, set())
    assert r_ta["reward"] == 0.80 and r_ta["true_abstain"] == 1

    # 5. Rejection sampling assembly + strict unans cap
    ctxs = [{"chunk_id": 10 + i, "title": f"記事{i}", "text": f"本文{i}"} for i in range(5)]
    base_pos = [
        _record_norm({
            "q_id": f"q_{i}", "q_type": "bridge_strict", "source": "synthetic_realigned",
            "supporting_titles": ["記事0", "記事1"], "is_unanswerable": 0, "primary_chunk_id": 11,
            "prompt": format_answer_prompt(f"Q{i}", ctxs),
            "target": '{"answer":"東京","chunk_id":11}',
        })
        for i in range(40)
    ]
    base_un = [
        _record_norm({
            "q_id": f"u_{i}", "q_type": "bridge_normal", "source": "synthetic_realigned",
            "supporting_titles": ["別記事A", "別記事B"], "is_unanswerable": 1, "primary_chunk_id": None,
            "prompt": format_answer_prompt(f"UQ{i}", ctxs),
            "target": ABSTAIN_TARGET,
        })
        for i in range(20)
    ]
    rs = {
        "q_0": [("m1:greedy", '{"answer":"資料からは特定できません","chunk_id":null}'), ("m1:samp", '{"answer":"東京","chunk_id":11}')],
        "q_1": [("m1:greedy", '{"answer":"東京","chunk_id":11}'), ("m1:samp", '{"answer":"東京","chunk_id":11}')],
    }
    sft_tr, sft_va, gr_tr, gr_va, sm = assemble_sft_and_grpo_datasets(
        base_pos + base_un, [], base_pos[:10] + base_un[:5], rs,
        max_unans_ratio=0.05, grpo_train_max=20, grpo_val_max=10, seed=42,
    )
    assert sm["sft_train_unans_ratio"] <= 0.06
    assert sm["rs_stats"]["sft_rs_boosted_2x"] == 1
    assert len(gr_tr) <= 20 and len(gr_va) <= 10
    print("PREPARE_ANSWERER_V3_STEP8_SELF_TEST_PASSED", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 8 Step 8 Stage 1: Answerer v3 RS-SFT & GRPO Data Prep")
    parser.add_argument(
        "--base_train",
        default="/content/drive/MyDrive/llm2026-final/Productions20261118/Phase7_Next_Steps/answerer_v2_data/p1_answerer_train.jsonl",
    )
    parser.add_argument(
        "--base_val",
        default="/content/drive/MyDrive/llm2026-final/Productions20261118/Phase7_Next_Steps/answerer_v2_data/p1_answerer_val.jsonl",
    )
    parser.add_argument(
        "--extra_qa_jsonl",
        default="",
    )
    parser.add_argument(
        "--rag_eval_1200",
        default="/content/drive/MyDrive/llm2026-final/Productions20261118/Phase4_train_p3_q2_grpo/Phase4_train_p3_q2_grpo/rag_eval_1200.jsonl",
    )
    parser.add_argument(
        "--natural_eval_path",
        default="",
    )
    parser.add_argument("--local_data", default="/content/rag_data")
    parser.add_argument(
        "--p2_ruri_dir",
        default="/content/drive/MyDrive/llm2026-final/Productions20261118/Phase3_train_answerer_model/Phase3_train_p1_answerer/p2_reranker_model/best_ruri_reranker",
    )
    parser.add_argument("--q2_repo", default=Q2_REPO)
    parser.add_argument("--q2_rev", default=Q2_BEST_REV)
    parser.add_argument(
        "--step6_soup_dir",
        default="/content/drive/MyDrive/llm2026-final/Productions20261118/Phase7_Next_Steps/answerer_v2_model/soup_v2_07_old_03",
    )
    parser.add_argument(
        "--out_dir",
        default="/content/drive/MyDrive/llm2026-final/Productions20261118/Phase7_Next_Steps/answerer_v3_data",
    )
    parser.add_argument("--ruri_weight", type=float, default=0.55)
    parser.add_argument("--w_lr", type=float, default=0.45)
    parser.add_argument("--max_real_2hop", type=int, default=5000)
    parser.add_argument("--max_real_nat", type=int, default=1500)
    parser.add_argument("--max_real_unans", type=int, default=150)
    parser.add_argument("--max_base_train", type=int, default=0, help="0 = use all base train rows")
    parser.add_argument("--max_base_val", type=int, default=0, help="0 = use all base val rows")
    parser.add_argument("--rs_group_size", type=int, default=4)
    parser.add_argument("--rs_temperature", type=float, default=0.8)
    parser.add_argument("--max_unans_ratio", type=float, default=0.045)
    parser.add_argument("--grpo_train_max", type=int, default=4500)
    parser.add_argument("--grpo_val_max", type=int, default=400)
    parser.add_argument("--skip_real_q2", action="store_true")
    parser.add_argument("--skip_rs_sampling", action="store_true")
    parser.add_argument("--download_if_missing", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--self_test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        run_self_test()
        return

    t0 = time.time()
    os.makedirs(args.out_dir, exist_ok=True)
    ckpt_dir = os.path.join(args.out_dir, "_ckpt")
    os.makedirs(ckpt_dir, exist_ok=True)

    extra_qa_path = args.extra_qa_jsonl or resolve_existing_path([
        "/content/drive/MyDrive/llm2026-final/Productions20261118/Phase7_Next_Steps/features_natural_core/natural_qa_matched_v1/train_natural_qa_extra.jsonl",
        "/content/drive/MyDrive/llm2026-final/Productions20261118/Phase7_Next_Steps/natural_qa_matched_v1/train_natural_qa_extra.jsonl",
    ])
    nat_eval_path = args.natural_eval_path or resolve_existing_path([
        "/content/drive/MyDrive/llm2026-final/Productions20261118/Phase7_Next_Steps/features_natural_core/natural_qa_matched_v1/eval_natural_core.jsonl",
        "/content/drive/MyDrive/llm2026-final/Productions20261118/Phase7_Next_Steps/natural_qa_matched_v1/eval_natural_core.jsonl",
    ])

    forbidden_titles = extract_eval_titles([args.rag_eval_1200, nat_eval_path])
    print(f"[PrepV3] Forbidden eval titles (Axis A + Axis B): {len(forbidden_titles):,}", flush=True)

    base_train_raw = load_jsonl(args.base_train)
    base_val_raw = load_jsonl(args.base_val)
    if args.max_base_train > 0:
        base_train_raw = base_train_raw[: args.max_base_train]
    if args.max_base_val > 0:
        base_val_raw = base_val_raw[: args.max_base_val]
    base_train_norm = [_record_norm(r) for r in base_train_raw]
    base_val_norm = [_record_norm(r) for r in base_val_raw]

    val_titles = {clean_title(t) for r in base_val_norm for t in r.get("supporting_titles", []) if t}
    used_qs = {parse_answer_prompt(r["prompt"])[1].strip() for r in (base_train_norm + base_val_norm)}

    nat_extra_unused: List[Dict[str, Any]] = []
    if extra_qa_path and os.path.isfile(extra_qa_path):
        for it in load_jsonl(extra_qa_path):
            if it.get("q_type") != "single_hop":
                continue
            q = (it.get("question") or "").strip()
            ts = {clean_title(t) for t in it.get("supporting_titles", []) if t}
            if not q or q in used_qs or (ts & forbidden_titles) or (ts & val_titles):
                continue
            nat_extra_unused.append(it)
    print(f"[PrepV3] Base train={len(base_train_norm):,}, val={len(base_val_norm):,}, unused nat_extra={len(nat_extra_unused):,}", flush=True)

    real_q2_norm: List[Dict[str, Any]] = []
    real_stats: Counter = Counter()
    if not args.skip_real_q2:
        _ensure_local_rag_data(args.local_data, full_dense=True, download_if_missing=args.download_if_missing)
        real_raw, real_stats = build_real_q2_pipeline_records(
            seed_2hop_recs=base_train_raw,
            nat_extra_items=nat_extra_unused,
            local_data=args.local_data,
            p2_ruri_dir=args.p2_ruri_dir,
            q2_repo=args.q2_repo,
            q2_rev=args.q2_rev,
            ruri_weight=args.ruri_weight,
            w_lr=args.w_lr,
            ckpt_dir=ckpt_dir,
            max_real_2hop=args.max_real_2hop,
            max_real_nat=args.max_real_nat,
            max_real_unans=args.max_real_unans,
            seed=args.seed,
        )
        real_q2_norm = [_record_norm(r) for r in real_raw]

    rs_outputs: Dict[str, List[Tuple[str, str]]] = {}
    if not args.skip_rs_sampling:
        rs_cache_path = os.path.join(ckpt_dir, "rs_outputs_cache.pkl")
        if os.path.isfile(rs_cache_path):
            with open(rs_cache_path, "rb") as f:
                rs_outputs = pickle.load(f)
            print(f"[PrepV3] Loaded cached RS outputs for {len(rs_outputs):,} items", flush=True)
        else:
            pos_for_rs = [r for r in (base_train_norm + real_q2_norm) if int(r["is_unanswerable"]) == 0]
            models: List[Tuple[str, str, Optional[str]]] = [
                ("Baseline_3c94", ANS_REPO, ANS_BASELINE_REV),
            ]
            if args.step6_soup_dir and os.path.isfile(os.path.join(args.step6_soup_dir, "model.safetensors")):
                models.append(("Step6_Soup", args.step6_soup_dir, None))
            else:
                models.append(("Step6_Soup", ANS_REPO, ANS_STEP6_REV))

            rs_outputs = run_vllm_rejection_sampling(
                pos_for_rs,
                models=models,
                group_size=args.rs_group_size,
                temperature=args.rs_temperature,
                seed=args.seed,
            )
            with open(rs_cache_path, "wb") as f:
                pickle.dump(rs_outputs, f)

    sft_train, sft_val, grpo_train, grpo_val, summary = assemble_sft_and_grpo_datasets(
        base_train_norm=base_train_norm,
        real_q2_norm=real_q2_norm,
        val_norm=base_val_norm,
        rs_outputs=rs_outputs,
        max_unans_ratio=args.max_unans_ratio,
        grpo_train_max=args.grpo_train_max,
        grpo_val_max=args.grpo_val_max,
        seed=args.seed,
    )

    # Zero-leakage verification across Axis A + Axis B + Train/Val split
    tr_titles = {clean_title(t) for r in (sft_train + grpo_train) for t in r.get("supporting_titles", []) if t}
    va_titles = {clean_title(t) for r in (sft_val + grpo_val) for t in r.get("supporting_titles", []) if t}
    overlap_eval = (tr_titles | va_titles) & forbidden_titles
    overlap_tv = tr_titles & va_titles
    assert not overlap_eval, f"Eval title leak detected: {len(overlap_eval)}"
    assert not overlap_tv, f"Train/Val title leak detected: {len(overlap_tv)}"

    for fname, rows in (
        ("answerer_v3_sft_train.jsonl", sft_train),
        ("answerer_v3_sft_val.jsonl", sft_val),
        ("answerer_v3_grpo_train.jsonl", grpo_train),
        ("answerer_v3_grpo_val.jsonl", grpo_val),
    ):
        with open(os.path.join(args.out_dir, fname), "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    summary["real_q2_stats"] = dict(real_stats)
    summary["leak_check_eval_titles_overlap"] = len(overlap_eval)
    summary["leak_check_train_val_titles_overlap"] = len(overlap_tv)
    summary["elapsed_sec"] = round(time.time() - t0, 2)

    with open(os.path.join(args.out_dir, "answerer_v3_prep_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    print(f"[Done] Saved Answerer v3 datasets to {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
