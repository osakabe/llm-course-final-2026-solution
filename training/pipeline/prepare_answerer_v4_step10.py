#!/usr/bin/env python3
"""
Phase 10 Step 10 Stage 1: Context-Aligned & Boundary-Focused RS-SFT + GRPO Prep for Answerer v4.

Upgrades over Step 8 (`prepare_answerer_v3_step8.py`):
  1. Uses the winning Step 9B Retrieval (`LTR_v3_Lean55_SurgicalSlot33`, `ltr_v3_bundle.pkl` +
     `Qwen3-Embedding-0.6B` mmap + 3-emb residuals + `Ruri Pair-CE`) instead of Phase 5 LTR
     to generate real-pipeline SFT & GRPO training contexts.
  2. Runs vLLM Rejection Sampling using Step 8 Winner `Soup_Ans_v3_07_old_03` + `Baseline_3c94`
     (Greedy + T=0.8 G=4 each) to expose exact span-boundary near-misses (`F1>=0.45 & EM=0`)
     and hard `bridge_strict` failures.
  3. Targets Step 9A's 108 span-boundary errors & 21.5pt `bridge_strict` extraction gap via
     boundary-weighted RS-SFT (`2x`/`3x` on rescued misses) + crisp EM reward for GRPO.

Compliance (Rule 6.2): Never prints or logs raw QA text, titles, or chunk contents.
"""

import os

os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")

import argparse
from collections import Counter, defaultdict
import json
import pickle
import random
import sys
import time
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

from prepare_answerer_v2_step6 import (  # noqa: E402
    ABSTAIN_TARGET,
    _resolve_ruri_reranker_spec,
    extract_eval_titles,
    format_answer_prompt,
    load_jsonl,
    parse_answer_prompt,
)
from prepare_answerer_v3_step8 import (  # noqa: E402
    ABSTAIN_TEXT,
    ANS_BASELINE_REV,
    ANS_REPO,
    Q2_BEST_REV,
    Q2_REPO,
    _apply_chat,
    _record_norm,
    char_f1,
    extract_allowed_cids,
    is_strict_full_unans,
    normalize_ja_answer,
    parse_answer_json,
    resolve_existing_path,
    run_vllm_rejection_sampling,
)
from prepare_natural_qa_corpus_match import clean_title  # noqa: E402
from step9b_extract_pair_features import (  # noqa: E402
    ShardedMmapEmbeddings,
    compute_centered_residual_features,
    ensure_local_rag_data_with_qwen,
    pack_pair_ce_passage,
)
from train_lean_ltr_v2 import build_phase5_30_features, z_norm_arr  # noqa: E402
from train_ltr_v3_step9 import (  # noqa: E402
    BASE_DROP_FEATURES,
    aggregate_pair_to_node_features,
    build_extended_node_matrix,
    build_pair_matrix,
    predict_lr_lgb,
    surgical_slot_select,
)


def compute_answerer_v4_reward(
    raw_output: str,
    gold_answer: str,
    gold_cid: Optional[int],
    is_unanswerable: int,
    allowed_cids: Optional[Set[int]] = None,
    supp_cids: Optional[Set[int]] = None,
) -> Dict[str, Any]:
    """
    Crisp Span-Boundary & Anti-Abstention Reward for Step 10 Answerer v4 in [-0.45, +1.00]:
      - Invalid JSON: -0.35
      - Unanswerable: +0.80 exact abstain, -0.20 out-of-ctx cid, else 0.0
      - False abstention on answerable: -0.45
      - Answerable: sharp EM vs near-miss F1 gradient (0.92*em + 0.08*f1) + 0.20*cid + 0.35*(em & prim_cid)
    """
    pred_ans, pred_cid, valid = parse_answer_json(raw_output)
    if not valid or pred_ans is None:
        return {
            "reward": -0.35, "valid_json": 0, "em": 0.0, "f1": 0.0,
            "prim_hit": 0.0, "supp_hit": 0.0, "in_ctx": 0,
            "abstain": 0, "false_abstain": 0, "true_abstain": 0, "span_boundary_miss": 0,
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
                "abstain": 1, "false_abstain": 0, "true_abstain": 1, "span_boundary_miss": 0,
            }
        pen = -0.20 if (pred_cid is not None and not in_ctx) else 0.0
        return {
            "reward": pen, "valid_json": 1, "em": 0.0, "f1": 0.0,
            "prim_hit": 0.0, "supp_hit": 0.0, "in_ctx": in_ctx,
            "abstain": int(is_abstain), "false_abstain": 0, "true_abstain": 0, "span_boundary_miss": 0,
        }

    if is_abstain:
        return {
            "reward": -0.45, "valid_json": 1, "em": 0.0, "f1": 0.0,
            "prim_hit": 0.0, "supp_hit": 0.0, "in_ctx": 1,
            "abstain": 1, "false_abstain": 1, "true_abstain": 0, "span_boundary_miss": 0,
        }

    em = 1.0 if norm_pred == normalize_ja_answer(gold_answer) else 0.0
    f1 = char_f1(pred_ans, gold_answer)
    prim_hit = 1.0 if (gold_cid is not None and pred_cid == int(gold_cid)) else 0.0
    if supp_cids:
        supp_hit = 1.0 if (pred_cid is not None and int(pred_cid) in supp_cids) else prim_hit
    else:
        supp_hit = prim_hit
    cid_score = 1.0 if prim_hit > 0.5 else (0.40 if supp_hit > 0.5 else 0.0)
    both = 1.0 if (em > 0.5 and prim_hit > 0.5) else 0.0
    em_part = 0.92 * em + 0.08 * f1

    r = 0.45 * em_part + 0.20 * cid_score + 0.35 * both
    if pred_cid is not None and not in_ctx:
        r -= 0.20
    r = max(-0.45, min(1.00, r))
    boundary_miss = 1 if (em < 0.5 and f1 >= 0.45) else 0
    return {
        "reward": float(r), "valid_json": 1, "em": em, "f1": f1,
        "prim_hit": prim_hit, "supp_hit": supp_hit, "in_ctx": in_ctx,
        "abstain": 0, "false_abstain": 0, "true_abstain": 0, "span_boundary_miss": boundary_miss,
    }


def score_and_select_ltr_v3_bundle(
    bundle: Dict[str, Any],
    rows_by_qid: Dict[str, List[Dict[str, Any]]],
    pair_cands_by_qid: Dict[str, List[Dict[str, Any]]],
    qids_subset: Optional[Sequence[str]] = None,
) -> Dict[str, List[int]]:
    """Run exact inference using trained `ltr_v3_bundle.pkl` (`LTR_v3_Lean55_SurgicalSlot33`)."""
    ruri_w = float(bundle.get("ruri_weight", 0.55))
    w_lr_pair = float(bundle.get("w_lr_pair", 0.50))
    w_lr_node = float(bundle.get("w_lr_node", 0.55))
    w_supp = float(bundle.get("w_supp", 0.55))
    tau_bridge = float(bundle.get("tau_bridge", 0.45))
    drop_base = bundle.get("drop_base_names", BASE_DROP_FEATURES)

    sub_rows = rows_by_qid if qids_subset is None else {q: rows_by_qid[q] for q in qids_subset if q in rows_by_qid}
    qids, _, cids_per_q, X30_per_q, _, _, aux_per_q = build_phase5_30_features(sub_rows, ruri_weight=ruri_w)

    ranked_by_qid: Dict[str, List[int]] = {}
    for i, qid in enumerate(qids):
        rs = sub_rows[qid]
        aux_per_q[i]["p1_rrf_map"] = {int(r["chunk_id"]): float(r.get("p1_rrf", 0.0)) for r in rs}
        aux_per_q[i]["p2_rrf_map"] = {int(r["chunk_id"]): float(r.get("p2_rrf", 0.0)) for r in rs}

        pr = pair_cands_by_qid.get(qid, [])
        p_probs = predict_lr_lgb(
            bundle["pair_scaler"], bundle["pair_lr"], bundle["pair_gb"],
            build_pair_matrix(pr)[0], w_lr=w_lr_pair,
        ) if pr else np.zeros(0, dtype=np.float64)
        p_agg = aggregate_pair_to_node_features(cids_per_q[i], pr, p_probs)
        X_ev = build_extended_node_matrix(X30_per_q[i], rs, p_agg, drop_base_names=drop_base)
        s_supp = predict_lr_lgb(bundle["node_supp_scaler"], bundle["node_supp_lr"], bundle["node_supp_gb"], X_ev, w_lr=w_lr_node)
        s_prim = predict_lr_lgb(bundle["node_prim_scaler"], bundle["node_prim_lr"], bundle["node_prim_gb"], X_ev, w_lr=w_lr_node)
        s_node = w_supp * z_norm_arr(s_supp) + (1.0 - w_supp) * z_norm_arr(s_prim)
        ranked_by_qid[qid] = surgical_slot_select(
            cids_per_q[i], s_node, aux_per_q[i], pr, p_probs, tau_bridge=tau_bridge,
        )
    return ranked_by_qid


def build_real_q2_ltr_v3_pipeline_records(
    seed_2hop_recs: Sequence[Dict[str, Any]],
    nat_extra_items: Sequence[Dict[str, Any]],
    local_data: str,
    p2_ruri_dir: str,
    ltr_v3_bundle_path: str,
    q2_repo: str,
    q2_rev: str,
    ckpt_dir: str,
    max_real_2hop: int = 5000,
    max_real_nat: int = 1500,
    max_real_unans: int = 150,
    pair_ce_top_m: int = 16,
    seed: int = 42,
) -> Tuple[List[Dict[str, Any]], Counter]:
    """Generate real Step-9B (`LTR_v3_Lean55_SurgicalSlot33`) pipeline training contexts."""
    out_cache = os.path.join(ckpt_dir, "real_q2_ltr_v3_records.jsonl")
    if os.path.isfile(out_cache):
        recs = load_jsonl(out_cache)
        print(f"[PrepV4:RealLTRv3] Loaded cached {len(recs):,} records from {out_cache}", flush=True)
        return recs, Counter({"loaded_from_cache": len(recs)})

    from benchmark_rag_retrieval import (
        BM25Searcher, ChunkStore, EMBED_CONFIGS, EMB_INDICES, Encoder, RERANKER_CONFIGS, free_gpu, search_dense_index,
    )
    from prepare_p1_answerer_data import _sudachi_tok, run_bm25_gpu_batch, score_reranker_pairs_gpu_fast, zscore_scores
    from prepare_phase2b_q2_sft_data import format_q2_sft_prompt
    from prepare_q2_v2_step7 import W_RRF, clean_q2_candidate, select_p1_top4_prompt_chunks, weighted_rrf_fuse
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    with open(ltr_v3_bundle_path, "rb") as bf:
        ltr_bundle = pickle.load(bf)
    w_r = float(ltr_bundle.get("ruri_weight", 0.55))
    w_b = 1.0 - w_r

    rng = random.Random(seed)
    stats: Counter = Counter()

    # 1. Sample 2-hop seed items (prioritizing bridge_strict / bridge_relational)
    seen_q: Set[str] = set()
    two_hop_pool: List[Dict[str, Any]] = []
    for r in seed_2hop_recs:
        if int(r.get("is_unanswerable", 0)) == 1 or r.get("q_type", "single_hop") == "single_hop":
            continue
        _, q = parse_answer_prompt(r["prompt"])
        q = q.strip()
        if not q or q in seen_q:
            continue
        seen_q.add(q)
        try:
            obj = json.loads(r["target"])
            ans, cid = str(obj["answer"]).strip(), obj["chunk_id"]
        except Exception:
            continue
        if cid is None or not ans:
            continue
        two_hop_pool.append({
            "q_id": f"rl3_{r['q_id']}",
            "q_type": r["q_type"],
            "source": "real_ltr_v3_2hop",
            "question": q,
            "gold_answer": ans,
            "primary_chunk_id": int(cid),
            "supporting_titles": list(r.get("supporting_titles", [])),
            "supp_cids_hint": [int(c) for c in r.get("supporting_chunk_ids", [])],
        })

    by_qt: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for it in two_hop_pool:
        by_qt[it["q_type"]].append(it)
    for lst in by_qt.values():
        rng.shuffle(lst)

    chosen_2h: List[Dict[str, Any]] = []
    if len(two_hop_pool) <= max_real_2hop:
        chosen_2h = two_hop_pool
    else:
        for qt, ratio in (("bridge_strict", 0.38), ("bridge_relational", 0.12)):
            chosen_2h.extend(by_qt[qt][: int(max_real_2hop * ratio)])
        rem_cap = max(0, max_real_2hop - len(chosen_2h))
        other_qts = [qt for qt in sorted(by_qt) if qt not in ("bridge_strict", "bridge_relational")]
        if other_qts and rem_cap > 0:
            per_qt = max(1, rem_cap // len(other_qts))
            leftover: List[Dict[str, Any]] = []
            for qt in other_qts:
                chosen_2h.extend(by_qt[qt][:per_qt])
                leftover.extend(by_qt[qt][per_qt:])
            if len(chosen_2h) < max_real_2hop:
                rng.shuffle(leftover)
                chosen_2h.extend(leftover[: max_real_2hop - len(chosen_2h)])
        chosen_2h = chosen_2h[:max_real_2hop]

    items = list(chosen_2h)
    nat_pool = list(nat_extra_items)
    rng.shuffle(nat_pool)
    for it in nat_pool[:max_real_nat]:
        prim = it.get("primary_chunk_id")
        ans = (it.get("answer") or "").strip()
        q = (it.get("question") or "").strip()
        if prim is None or not ans or not q:
            continue
        items.append({
            "q_id": f"rnat3_{it['q_id']}",
            "q_type": it.get("q_type", "single_hop"),
            "source": f"real_ltr_v3_{it.get('synthesis_source', 'natural')}",
            "question": q,
            "gold_answer": ans,
            "primary_chunk_id": int(prim),
            "supporting_titles": list(it.get("supporting_titles", [])),
            "supp_cids_hint": [int(c) for c in it.get("supporting_chunk_ids", [prim])],
        })

    if not items:
        return [], stats

    print(f"[PrepV4:RealLTRv3] Running full Step 9B retrieval on {len(items):,} items...", flush=True)
    store = ChunkStore(os.path.join(local_data, "data", "chunks"), os.path.join(local_data, "index"))

    # --- Pass 1 (BM25 + Ruri + BGE + Qwen3-Emb) ---
    q1_list = list(dict.fromkeys(x["question"] for x in items))
    bm25 = BM25Searcher(os.path.join(local_data, "index", "bm25-sudachi-c"))
    p1_bm25 = run_bm25_gpu_batch(bm25, q1_list, k=150, batch_size=512)
    del bm25
    free_gpu()

    p1_dense: Dict[str, Dict[str, List[Tuple[int, float]]]] = {}
    for dname in ("ruri", "bge", "qwen"):
        p1_dense[dname] = search_dense_index(
            os.path.join(local_data, "index", EMB_INDICES[dname]), EMBED_CONFIGS[dname],
            q1_list, top_k=150, embed_bs=256, name=f"v4_p1_{dname}",
        )

    p1_rrf, p1_rm, p1_cands = {}, {}, {}
    needed_cids: Set[int] = set()
    for it in items:
        qid, q1 = it["q_id"], it["question"]
        per_r = {"bm25": p1_bm25.get(q1, []), "ruri": p1_dense["ruri"].get(q1, []), "bge": p1_dense["bge"].get(q1, [])}
        p1_rm[qid] = {r: {int(c): rk for rk, (c, _) in enumerate(lst, 1)} for r, lst in per_r.items()}
        fused = weighted_rrf_fuse(per_r, W_RRF, k=60)
        p1_rrf[qid] = fused
        cands = [c for c, _ in fused[:60]]
        p1_cands[qid] = cands
        needed_cids.update(cands)
        needed_cids.add(int(it["primary_chunk_id"]))
        needed_cids.update(it["supp_cids_hint"])

    chunk_map: Dict[int, Dict[str, Any]] = {int(c["chunk_id"]): c for c in store.get_chunks(sorted(needed_cids))}
    flat_meta_p1, flat_qs_p1, flat_ps_p1 = [], [], []
    for it in items:
        qid, q1 = it["q_id"], it["question"]
        for c in p1_cands[qid]:
            co = chunk_map.get(c)
            if co:
                flat_meta_p1.append((qid, c))
                flat_qs_p1.append(q1)
                flat_ps_p1.append(f"{co['title']}\n{co['text']}")

    ruri_spec = _resolve_ruri_reranker_spec(RERANKER_CONFIGS["ruri"], p2_ruri_dir)
    bge_spec = dict(RERANKER_CONFIGS["bge"])
    raw_p1_r = score_reranker_pairs_gpu_fast(ruri_spec, flat_qs_p1, flat_ps_p1, batch_size=1024, num_workers=4, label="V4-P1:Ruri")
    raw_p1_b = score_reranker_pairs_gpu_fast(bge_spec, flat_qs_p1, flat_ps_p1, batch_size=1024, num_workers=4, label="V4-P1:BGE")
    del flat_qs_p1, flat_ps_p1
    free_gpu()

    p1_rr_raw, p1_bg_raw = defaultdict(dict), defaultdict(dict)
    for (qid, cid), sr, sb in zip(flat_meta_p1, raw_p1_r, raw_p1_b):
        p1_rr_raw[qid][cid], p1_bg_raw[qid][cid] = float(sr), float(sb)

    p1_rz, p1_bz, p1_rb, p1_top4_chunks, q2_prompts = {}, {}, {}, {}, []
    for it in items:
        qid, q1 = it["q_id"], it["question"]
        rz, bz = zscore_scores(p1_rr_raw.get(qid, {})), zscore_scores(p1_bg_raw.get(qid, {}))
        rb = {c: w_r * rz.get(c, 0.0) + w_b * bz.get(c, 0.0) for c in p1_rr_raw.get(qid, {})}
        p1_rz[qid], p1_bz[qid], p1_rb[qid] = rz, bz, rb
        ranked = [c for c, _ in sorted(rb.items(), key=lambda kv: (-kv[1], kv[0]))]
        top4 = select_p1_top4_prompt_chunks(ranked, chunk_map, title_cap=2, top_n=4)
        p1_top4_chunks[qid] = top4
        q2_prompts.append(format_q2_sft_prompt(q1, top4))

    # --- Q2 Generation ---
    tok_q2 = AutoTokenizer.from_pretrained(q2_repo, revision=q2_rev)
    fmt_q2 = [_apply_chat(tok_q2, p) for p in q2_prompts]
    llm_q2 = LLM(
        model=q2_repo, revision=q2_rev, dtype="bfloat16", max_model_len=2048,
        gpu_memory_utilization=0.45, enforce_eager=True, limit_mm_per_prompt={"image": 0, "video": 0}, seed=seed,
    )
    q2_outs = llm_q2.generate(fmt_q2, SamplingParams(temperature=0.0, max_tokens=48), use_tqdm=False)
    try:
        from vllm.distributed.parallel_state import destroy_distributed_environment, destroy_model_parallel
        destroy_model_parallel()
        destroy_distributed_environment()
    except Exception:
        pass
    del llm_q2
    free_gpu()

    q2_by_qid, unique_q2, seen_q2 = {}, [], set()
    for it, out in zip(items, q2_outs):
        cq = clean_q2_candidate(out.outputs[0].text, it["question"])
        qv = cq if cq else "NONE"
        q2_by_qid[it["q_id"]] = qv
        if qv != "NONE" and qv not in seen_q2:
            seen_q2.add(qv)
            unique_q2.append(qv)

    # --- Pass 2 Retrieval & Reranking ---
    p2_bm25 = {}
    p2_dense: Dict[str, Dict[str, List[Tuple[int, float]]]] = {"ruri": {}, "bge": {}, "qwen": {}}
    if unique_q2:
        bm25 = BM25Searcher(os.path.join(local_data, "index", "bm25-sudachi-c"))
        p2_bm25 = run_bm25_gpu_batch(bm25, unique_q2, k=60, batch_size=512)
        del bm25
        free_gpu()
        for dname in ("ruri", "bge", "qwen"):
            p2_dense[dname] = search_dense_index(
                os.path.join(local_data, "index", EMB_INDICES[dname]), EMBED_CONFIGS[dname],
                unique_q2, top_k=60, embed_bs=256, name=f"v4_p2_{dname}",
            )

    p2_rrf_by_q2, p2_rm_by_q2, p2_cids_by_q2 = {}, {}, {}
    extra_cids: Set[int] = set()
    for q2 in unique_q2:
        per_r = {"bm25": p2_bm25.get(q2, []), "ruri": p2_dense["ruri"].get(q2, []), "bge": p2_dense["bge"].get(q2, [])}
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
            co = chunk_map.get(c)
            if co:
                flat_meta_p2.append((q2, c))
                flat_qs_p2.append(q2)
                flat_ps_p2.append(f"{co['title']}\n{co['text']}")

    p2_rr_raw_by_q2, p2_bg_raw_by_q2 = defaultdict(dict), defaultdict(dict)
    p2_rz_by_q2, p2_bz_by_q2 = {}, {}
    if flat_meta_p2:
        raw_p2_rr = score_reranker_pairs_gpu_fast(ruri_spec, flat_qs_p2, flat_ps_p2, batch_size=1024, num_workers=4, label="V4-P2:Ruri")
        raw_p2_bg = score_reranker_pairs_gpu_fast(bge_spec, flat_qs_p2, flat_ps_p2, batch_size=1024, num_workers=4, label="V4-P2:BGE")
        del flat_qs_p2, flat_ps_p2
        free_gpu()
        for (q2, cid), sr, sb in zip(flat_meta_p2, raw_p2_rr, raw_p2_bg):
            p2_rr_raw_by_q2[q2][cid], p2_bg_raw_by_q2[q2][cid] = float(sr), float(sb)
        for q2 in unique_q2:
            p2_rz_by_q2[q2] = zscore_scores(p2_rr_raw_by_q2.get(q2, {}))
            p2_bz_by_q2[q2] = zscore_scores(p2_bg_raw_by_q2.get(q2, {}))

    # --- Query Encodings + Zero-Copy Mmap Chunk Embeddings ---
    all_q_texts = list(dict.fromkeys(q1_list + unique_q2))
    q_idx_map = {q: i for i, q in enumerate(all_q_texts)}
    q_embs: Dict[str, np.ndarray] = {}
    doc_mmaps: Dict[str, ShardedMmapEmbeddings] = {}
    for dname in ("ruri", "bge", "qwen"):
        enc = Encoder(EMBED_CONFIGS[dname])
        q_embs[dname] = enc.encode(all_q_texts, batch_size=128)
        del enc
        free_gpu()
        doc_mmaps[dname] = ShardedMmapEmbeddings(os.path.join(local_data, "index", EMB_INDICES[dname]))

    chunk_tok_cache: Dict[int, Set[str]] = {}
    chunk_title_cache: Dict[int, str] = {}

    def _get_toks(cid: int) -> Set[str]:
        if cid not in chunk_tok_cache:
            co = chunk_map.get(cid, {})
            chunk_tok_cache[cid] = {t for t in _sudachi_tok(f"{co.get('title', '')} {co.get('text', '')}") if len(t) >= 2}
        return chunk_tok_cache[cid]

    def _get_ctitle(cid: int) -> str:
        if cid not in chunk_title_cache:
            chunk_title_cache[cid] = clean_title(chunk_map.get(cid, {}).get("title", ""))
        return chunk_title_cache[cid]

    rows_by_qid: Dict[str, List[Dict[str, Any]]] = {}
    pair_cands_by_qid: Dict[str, List[Dict[str, Any]]] = {}
    pair_ce_requests: List[Tuple[str, int, int, str]] = []
    item_by_qid: Dict[str, Dict[str, Any]] = {}

    for it in items:
        qid, q1 = it["q_id"], it["question"]
        item_by_qid[qid] = it
        q2 = q2_by_qid[qid]
        p2_act = int(q2 != "NONE")

        p1_d = dict(p1_rrf[qid])
        p2_d = dict(p2_rrf_by_q2.get(q2, [])) if p2_act else {}
        p1_rz_d, p1_bz_d = p1_rz[qid], p1_bz[qid]
        p1_rr_raw_d, p1_bg_raw_d = p1_rr_raw.get(qid, {}), p1_bg_raw.get(qid, {})
        p2_rz_d = p2_rz_by_q2.get(q2, {}) if p2_act else {}
        p2_bz_d = p2_bz_by_q2.get(q2, {}) if p2_act else {}
        p2_rr_raw_d = p2_rr_raw_by_q2.get(q2, {}) if p2_act else {}
        p2_bg_raw_d = p2_bg_raw_by_q2.get(q2, {}) if p2_act else {}
        p2_rm = p2_rm_by_q2.get(q2, {}) if p2_act else {}

        merged_cids = list(dict.fromkeys(p1_cands[qid] + (p2_cids_by_q2.get(q2, []) if p2_act else [])))
        if not merged_cids:
            continue

        qi1 = q_idx_map[q1]
        qi2 = q_idx_map[q2] if p2_act else qi1
        cid_to_idx = {cid: idx for idx, cid in enumerate(merged_cids)}
        pool_vecs_by_m, q1_sim_by_m, q2_sim_by_m = {}, {}, {}
        for dname in ("ruri", "bge", "qwen"):
            dv = doc_mmaps[dname].fetch(merged_cids)
            pool_vecs_by_m[dname] = dv
            q1_sim_by_m[dname] = dv @ q_embs[dname][qi1]
            q2_sim_by_m[dname] = (dv @ q_embs[dname][qi2]) if p2_act else np.zeros(len(merged_cids), dtype=np.float32)

        q1_sim_z = {m: z_norm_arr(arr) for m, arr in q1_sim_by_m.items()}
        q2_sim_z = {m: (z_norm_arr(arr) if p2_act else np.zeros_like(arr)) for m, arr in q2_sim_by_m.items()}

        p1_rb_d = p1_rb[qid]
        p2_rb_d = {c: w_r * p2_rz_d.get(c, -3.0) + w_b * p2_bz_d.get(c, -3.0) for c in p2_rz_d} if p2_act else {}
        best_rb_d = {c: max(p1_rb_d.get(c, -3.0), p2_rb_d.get(c, -3.0)) for c in merged_cids}

        title_groups: Dict[str, List[int]] = defaultdict(list)
        for c in merged_cids:
            title_groups[_get_ctitle(c)].append(c)
        within_rk, same_cnt = {}, {}
        for _, grp in title_groups.items():
            grp.sort(key=lambda c: -best_rb_d[c])
            for rk, c in enumerate(grp):
                within_rk[c] = rk
                same_cnt[c] = len(grp)

        p1_top3_text = " ".join(cobj.get("text", "") for cobj in p1_top4_chunks[qid][:3])
        q1_toks = {t for t in _sudachi_tok(q1) if len(t) >= 2}
        q2_toks = {t for t in _sudachi_tok(q2) if len(t) >= 2} if p2_act else set()
        q2_bridge_toks = q2_toks - q1_toks

        t_to_id: Dict[str, int] = {}
        rows: List[Dict[str, Any]] = []
        for idx_c, cid in enumerate(merged_cids):
            co = chunk_map.get(cid)
            if not co:
                continue
            title, text = co.get("title", ""), co.get("text", "")
            ct = _get_ctitle(cid)
            ctoks = _get_toks(cid)
            max_sim_q1 = max(float(q1_sim_z[m][idx_c]) for m in ("ruri", "bge", "qwen"))
            mean_sim_q1 = sum(float(q1_sim_z[m][idx_c]) for m in ("ruri", "bge", "qwen")) / 3.0
            max_sim_q2 = max(float(q2_sim_z[m][idx_c]) for m in ("ruri", "bge", "qwen")) if p2_act else 0.0
            mean_sim_q2 = (sum(float(q2_sim_z[m][idx_c]) for m in ("ruri", "bge", "qwen")) / 3.0) if p2_act else 0.0

            rows.append({
                "q_id": qid, "chunk_id": cid, "q_type": it["q_type"],
                "label_supporting": 0, "label_primary": 0,
                "title_group_id": t_to_id.setdefault(title, len(t_to_id)),
                "clean_title": ct, "pass2_active": p2_act,
                "p1_rrf": float(p1_d.get(cid, 0.0)), "p2_rrf": float(p2_d.get(cid, 0.0)),
                "p1_hit_count": sum(1 for r in ("bm25", "ruri", "bge") if cid in p1_rm[qid][r]),
                "p2_hit_count": sum(1 for r in ("bm25", "ruri", "bge") if cid in p2_rm.get(r, {})),
                "p1_rerank_ruri_z": float(p1_rz_d.get(cid, -3.0)), "p1_rerank_bge_z": float(p1_bz_d.get(cid, -3.0)),
                "p2_rerank_ruri_z": float(p2_rz_d.get(cid, -3.0)), "p2_rerank_bge_z": float(p2_bz_d.get(cid, -3.0)),
                "p1_rerank_ruri_raw": float(p1_rr_raw_d.get(cid, -8.0)), "p1_rerank_bge_raw": float(p1_bg_raw_d.get(cid, -8.0)),
                "p2_rerank_ruri_raw": float(p2_rr_raw_d.get(cid, -8.0)), "p2_rerank_bge_raw": float(p2_bg_raw_d.get(cid, -8.0)),
                "within_title_rank": int(within_rk[cid]), "same_title_count": int(same_cnt[cid]),
                "title_in_q2": int(bool(p2_act and len(ct) >= 2 and ct in q2)),
                "title_in_p1_top3": int(bool(len(ct) >= 2 and ct in p1_top3_text and ct not in q1)),
                "q1_ruri_sim": float(q1_sim_by_m["ruri"][idx_c]), "q1_bge_sim": float(q1_sim_by_m["bge"][idx_c]),
                "q1_qwen_sim": float(q1_sim_by_m["qwen"][idx_c]), "q1_qwen_sim_z": float(q1_sim_z["qwen"][idx_c]),
                "q1_dense_spread": max_sim_q1 - mean_sim_q1,
                "q2_ruri_sim": float(q2_sim_by_m["ruri"][idx_c]), "q2_bge_sim": float(q2_sim_by_m["bge"][idx_c]),
                "q2_qwen_sim": float(q2_sim_by_m["qwen"][idx_c]), "q2_qwen_sim_z": float(q2_sim_z["qwen"][idx_c]),
                "q2_dense_spread": max_sim_q2 - mean_sim_q2,
                "q1_tok_overlap": len(q1_toks & ctoks) / max(1, len(q1_toks)),
                "q2_tok_overlap": len(q2_toks & ctoks) / max(1, len(q2_toks)) if q2_toks else 0.0,
                "title_in_q1": int(bool(title and title in q1)), "text_len": len(text),
            })
        if rows:
            rows_by_qid[qid] = rows

        if p2_act:
            p1_rc = sorted(p1_rb_d.keys(), key=lambda c: -p1_rb_d[c])[:10]
            p2_rc = sorted(p2_rb_d.keys(), key=lambda c: -p2_rb_d.get(c, -3.0))[:14]
            pair_set: List[Tuple[int, int]] = []
            seen_p: Set[Tuple[int, int]] = set()
            for c1 in p1_rc:
                for c2 in p2_rc:
                    if c1 == c2:
                        continue
                    key = (min(c1, c2), max(c1, c2))
                    if key not in seen_p:
                        seen_p.add(key)
                        pair_set.append((c1, c2))
            if pair_set:
                idx1 = np.array([cid_to_idx[c1] for c1, _ in pair_set], dtype=np.int64)
                idx2 = np.array([cid_to_idx[c2] for _, c2 in pair_set], dtype=np.int64)
                rc_m, ds_m = {}, {}
                for dname in ("ruri", "bge", "qwen"):
                    rc, ds, _, _ = compute_centered_residual_features(
                        q_embs[dname][qi1], pool_vecs_by_m[dname][idx1], pool_vecs_by_m[dname][idx2], pool_vecs_by_m[dname],
                    )
                    rc_m[dname], ds_m[dname] = rc, ds
                pair_recs: List[Dict[str, Any]] = []
                for pi, (c1, c2) in enumerate(pair_set):
                    co1, co2 = chunk_map[c1], chunk_map[c2]
                    ct1, ct2 = _get_ctitle(c1), _get_ctitle(c2)
                    toks1, toks2 = _get_toks(c1), _get_toks(c2)
                    pure_bridge = (toks1 & toks2) - q1_toks
                    q2_bov = len(pure_bridge & q2_bridge_toks) / max(1, len(q2_bridge_toks)) if q2_bridge_toks else 0.0
                    c1m2 = int(len(ct2) >= 2 and ct2 in co1.get("text", "") and ct2 not in q1)
                    c2m1 = int(len(ct1) >= 2 and ct1 in co2.get("text", "") and ct1 not in q1)
                    rc_mean = float(rc_m["ruri"][pi] + rc_m["bge"][pi] + rc_m["qwen"][pi]) / 3.0
                    ds_mean = float(ds_m["ruri"][pi] + ds_m["bge"][pi] + ds_m["qwen"][pi]) / 3.0
                    s1s = float(p1_rb_d.get(c1, -3.0))
                    s2s = float(p2_rb_d.get(c2, -3.0))
                    prio = 0.30 * s1s + 0.30 * s2s + 1.50 * rc_mean + 1.50 * ds_mean + 0.40 * (c1m2 or c2m1) + 0.05 * min(len(pure_bridge), 10)
                    pair_recs.append({
                        "c1": int(c1), "c2": int(c2), "y_pair": 0,
                        "same_title": int(ct1 == ct2 and bool(ct1)),
                        "p1_rb_c1": s1s, "p2_rb_c2": s2s,
                        "p1_ruri_raw_c1": float(p1_rr_raw_d.get(c1, -8.0)), "p2_ruri_raw_c2": float(p2_rr_raw_d.get(c2, -8.0)),
                        "p1_bge_raw_c1": float(p1_bg_raw_d.get(c1, -8.0)), "p2_bge_raw_c2": float(p2_bg_raw_d.get(c2, -8.0)),
                        "rescov_ruri": float(rc_m["ruri"][pi]), "rescov_bge": float(rc_m["bge"][pi]),
                        "rescov_qwen": float(rc_m["qwen"][pi]), "rescov_mean": rc_mean,
                        "dspan_ruri": float(ds_m["ruri"][pi]), "dspan_bge": float(ds_m["bge"][pi]),
                        "dspan_qwen": float(ds_m["qwen"][pi]), "dspan_mean": ds_mean,
                        "pure_bridge_cnt": len(pure_bridge), "q2_bridge_ov": float(q2_bov),
                        "c1_ment_c2": c1m2, "c2_ment_c1": c2m1,
                        "pair_ce_score": -8.0, "pair_ce_delta": 0.0,
                        "_prio": prio, "_bset": pure_bridge,
                    })
                pair_recs.sort(key=lambda r: -r["_prio"])
                for prec in pair_recs[:pair_ce_top_m]:
                    c1, c2 = prec["c1"], prec["c2"]
                    pair_ce_requests.append((qid, c1, c2, pack_pair_ce_passage(chunk_map[c1], chunk_map[c2], prec["_bset"])))
                for prec in pair_recs:
                    prec.pop("_bset", None)
                pair_cands_by_qid[qid] = pair_recs

    if pair_ce_requests:
        q_str_map = {it["q_id"]: it["question"] for it in items}
        ce_qs = [q_str_map[qid] for qid, _, _, _ in pair_ce_requests]
        ce_ps = [psg for _, _, _, psg in pair_ce_requests]
        raw_pce = score_reranker_pairs_gpu_fast({**ruri_spec, "max_length": 768}, ce_qs, ce_ps, batch_size=512, num_workers=4, label="V4-PairCE:Ruri")
        ce_lk = {(qid, c1, c2): float(sc) for (qid, c1, c2, _), sc in zip(pair_ce_requests, raw_pce)}
        for qid, plist in pair_cands_by_qid.items():
            r_raw = p1_rr_raw.get(qid, {})
            r2_raw = p2_rr_raw_by_q2.get(q2_by_qid[qid], {})
            for prec in plist:
                c1, c2 = prec["c1"], prec["c2"]
                sc = ce_lk.get((qid, c1, c2))
                if sc is not None:
                    prec["pair_ce_score"] = sc
                    prec["pair_ce_delta"] = sc - max(float(r_raw.get(c1, -8.0)), float(r_raw.get(c2, -8.0)), float(r2_raw.get(c2, -8.0)))
                else:
                    prec["pair_ce_score"] = max(float(r_raw.get(c1, -8.0)), float(r2_raw.get(c2, -8.0)))
                    prec["pair_ce_delta"] = 0.0

    # Score & Select using LTR_v3_Lean55_SurgicalSlot33
    ranked_by_qid = score_and_select_ltr_v3_bundle(ltr_bundle, rows_by_qid, pair_cands_by_qid)

    real_records: List[Dict[str, Any]] = []
    unans_added = 0
    for qid, top_cids in ranked_by_qid.items():
        it = item_by_qid[qid]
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
                "q_id": qid, "q_type": it["q_type"], "source": it["source"],
                "supporting_titles": it["supporting_titles"], "supporting_chunk_ids": supp_cids,
                "n_contexts": len(ctxs), "is_unanswerable": 0, "primary_chunk_id": prim_cid,
                "gold_answer": it["gold_answer"],
                "prompt": format_answer_prompt(it["question"], ctxs),
                "target": json.dumps({"answer": it["gold_answer"], "chunk_id": prim_cid}, ensure_ascii=False, separators=(",", ":")),
            })
            stats[f"pos_{it['source']}"] += 1
        elif zero_titles_present and unans_added < max_real_unans:
            real_records.append({
                "q_id": f"{qid}_unans", "q_type": it["q_type"], "source": "real_ltr_v3_full_unans",
                "supporting_titles": it["supporting_titles"], "supporting_chunk_ids": [],
                "n_contexts": len(ctxs), "is_unanswerable": 1, "primary_chunk_id": None,
                "gold_answer": ABSTAIN_TEXT,
                "prompt": format_answer_prompt(it["question"], ctxs), "target": ABSTAIN_TARGET,
            })
            unans_added += 1
            stats["unans_full_miss"] += 1
        else:
            stats["skip_partial_coverage"] += 1

    os.makedirs(ckpt_dir, exist_ok=True)
    with open(out_cache, "w", encoding="utf-8") as f:
        for r in real_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[PrepV4:RealLTRv3] Built {len(real_records):,} Step-9B records | {dict(stats)}", flush=True)
    return real_records, stats


def assemble_sft_and_grpo_datasets_v4(
    base_train_norm: Sequence[Dict[str, Any]],
    real_ltr_v3_norm: Sequence[Dict[str, Any]],
    val_norm: Sequence[Dict[str, Any]],
    rs_outputs: Dict[str, List[Tuple[str, str]]],
    max_unans_ratio: float = 0.045,
    grpo_train_max: int = 4500,
    grpo_val_max: int = 400,
    seed: int = 42,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    """Build boundary-focused RS-SFT train/val and GRPO train/val with strict <=4.5% unans cap."""
    rng = random.Random(seed)
    stats: Counter = Counter()

    pool_pos, pool_unans = [], []
    for rec in list(base_train_norm) + list(real_ltr_v3_norm):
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
        gold_ans, gold_cid = rec["gold_answer"], rec["primary_chunk_id"]

        if not cands:
            sft_pos.append(rec)
            stats["sft_pos_no_rs"] += 1
            continue

        greedy_infos, all_infos = [], []
        win_em_cid = False
        any_false_abst = False
        greedy_boundary_miss = False
        any_boundary_miss = False
        for mode, txt in cands:
            inf = compute_answerer_v4_reward(txt, gold_ans, gold_cid, 0, allowed, supp)
            all_infos.append(inf)
            if mode.endswith(":greedy"):
                greedy_infos.append(inf)
                if inf["span_boundary_miss"] == 1:
                    greedy_boundary_miss = True
            if inf["span_boundary_miss"] == 1:
                any_boundary_miss = True
            if inf["false_abstain"] == 1:
                any_false_abst = True
            if inf["em"] > 0.5 and inf["prim_hit"] > 0.5:
                win_em_cid = True

        greedy_all_ok = len(greedy_infos) > 0 and all(x["em"] > 0.5 and x["prim_hit"] > 0.5 for x in greedy_infos)
        greedy_any_fail = any(x["em"] < 0.5 or x["prim_hit"] < 0.5 or x["false_abstain"] == 1 for x in greedy_infos)

        # Boundary-targeted Rejection-Sampled SFT weighting:
        # 1x base + 1x if greedy failed & RS solved + 1x extra (total 3x) if greedy was a span-boundary miss or bridge_strict solve!
        sft_pos.append(rec)
        if greedy_any_fail and win_em_cid:
            sft_pos.append(dict(rec, q_id=f"{qid}__rs2"))
            stats["sft_rs_boosted_2x"] += 1
            if greedy_boundary_miss or rec["q_type"] in ("bridge_strict", "bridge_relational"):
                sft_pos.append(dict(rec, q_id=f"{qid}__rs3"))
                stats["sft_boundary_or_bridge_3x"] += 1
        elif greedy_all_ok:
            stats["sft_easy_1x"] += 1
        else:
            stats["sft_hard_allmiss_1x"] += 1

        rewards = [x["reward"] for x in all_infos]
        spread = (max(rewards) - min(rewards)) if rewards else 0.0
        pass_rate = sum(1 for x in all_infos if x["em"] > 0.5 and x["prim_hit"] > 0.5) / max(1, len(all_infos))
        is_2hop = rec["q_type"] != "single_hop"
        is_real = rec["source"].startswith("real_ltr_v3")
        prio = (
            spread
            + (0.35 if 0.05 <= pass_rate <= 0.85 else 0.0)
            + (0.30 if any_boundary_miss else 0.0)
            + (0.25 if any_false_abst else 0.0)
            + (0.25 if is_real else 0.0)
            + (0.20 if rec["q_type"] in ("bridge_strict", "bridge_normal", "bridge_relational") else 0.0)
            + (0.05 if is_2hop else 0.0)
        )
        grpo_scored.append((prio, {
            "q_id": qid, "q_type": rec["q_type"], "source": rec["source"],
            "supporting_titles": rec["supporting_titles"],
            "supporting_chunk_ids": rec["supporting_chunk_ids"],
            "is_unanswerable": 0, "gold_cid": gold_cid, "gold_answer": gold_ans,
            "allowed_cids": sorted(allowed), "prompt": rec["prompt"],
            "rs_spread": round(spread, 4), "rs_pass_rate": round(pass_rate, 4),
        }))

    max_unans_sft = int(len(sft_pos) * max_unans_ratio / max(1e-6, 1.0 - max_unans_ratio))
    rng.shuffle(pool_unans)
    sft_unans = pool_unans[:max_unans_sft]
    sft_train = sft_pos + sft_unans
    rng.shuffle(sft_train)

    val_pos = [r for r in val_norm if int(r["is_unanswerable"]) == 0]
    val_unans = [r for r in val_norm if int(r["is_unanswerable"]) == 1 and is_strict_full_unans(r)]
    max_unans_val = int(len(val_pos) * max_unans_ratio / max(1e-6, 1.0 - max_unans_ratio))
    rng.shuffle(val_unans)
    sft_val = val_pos + val_unans[:max_unans_val]
    rng.shuffle(sft_val)

    grpo_scored.sort(key=lambda x: (-x[0], x[1]["q_id"]))
    unans_cap = max(50, int(round(grpo_train_max * max_unans_ratio)))
    pos_cap = grpo_train_max - unans_cap

    real_2h = [row for _, row in grpo_scored if row["source"].startswith("real_ltr_v3") and row["q_type"] != "single_hop"]
    syn_2h = [row for _, row in grpo_scored if not row["source"].startswith("real_ltr_v3") and row["q_type"] != "single_hop"]
    nat_1h = [row for _, row in grpo_scored if row["q_type"] == "single_hop" and "natural" in row["source"]]
    other_1h = [row for _, row in grpo_scored if row["q_type"] == "single_hop" and "natural" not in row["source"]]

    q_real = int(pos_cap * 0.48)
    q_syn2 = int(pos_cap * 0.24)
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

    grpo_unans_sel = [{
        "q_id": rec["q_id"], "q_type": rec["q_type"], "source": rec["source"],
        "supporting_titles": rec["supporting_titles"], "supporting_chunk_ids": [],
        "is_unanswerable": 1, "gold_cid": None, "gold_answer": ABSTAIN_TEXT,
        "allowed_cids": sorted(extract_allowed_cids(rec["prompt"])), "prompt": rec["prompt"],
    } for rec in pool_unans[:unans_cap]]
    grpo_train = grpo_pos_sel + grpo_unans_sel
    rng.shuffle(grpo_train)

    v_nat = [r for r in val_pos if "natural" in r["source"] and r["q_type"] == "single_hop"]
    v_2h = [r for r in val_pos if r["q_type"] != "single_hop"]
    v_1h_syn = [r for r in val_pos if "natural" not in r["source"] and r["q_type"] == "single_hop"]
    rng.shuffle(v_nat); rng.shuffle(v_2h); rng.shuffle(v_1h_syn)
    gval_unans_cap = min(len(val_unans), max(20, int(round(grpo_val_max * 0.08))))
    gval_pos_cap = grpo_val_max - gval_unans_cap
    gval_nat_cap = min(len(v_nat), int(gval_pos_cap * 0.42))
    gval_2h_cap = min(len(v_2h), gval_pos_cap - gval_nat_cap)
    gval_sel_raw = v_nat[:gval_nat_cap] + v_2h[:gval_2h_cap]
    if len(gval_sel_raw) < gval_pos_cap:
        gval_sel_raw.extend((v_2h[gval_2h_cap:] + v_nat[gval_nat_cap:] + v_1h_syn)[: gval_pos_cap - len(gval_sel_raw)])
    gval_sel_raw.extend(val_unans[:gval_unans_cap])

    grpo_val = [{
        "q_id": rec["q_id"], "q_type": rec["q_type"], "source": rec["source"],
        "supporting_titles": rec["supporting_titles"], "supporting_chunk_ids": rec.get("supporting_chunk_ids", []),
        "is_unanswerable": int(rec["is_unanswerable"]),
        "gold_cid": None if int(rec["is_unanswerable"]) else rec["primary_chunk_id"],
        "gold_answer": ABSTAIN_TEXT if int(rec["is_unanswerable"]) else rec["gold_answer"],
        "allowed_cids": sorted(extract_allowed_cids(rec["prompt"])), "prompt": rec["prompt"],
    } for rec in gval_sel_raw]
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
    r_ok = compute_answerer_v4_reward('{"answer":"東京駅","chunk_id":20}', "東京駅", 20, 0, allowed, supp)
    r_near = compute_answerer_v4_reward('{"answer":"東京","chunk_id":20}', "東京駅", 20, 0, allowed, supp)
    assert abs(r_ok["reward"] - 1.0) < 1e-6 and r_near["span_boundary_miss"] == 1 and r_near["reward"] < 0.30
    ctxs = [{"chunk_id": 10 + i, "title": f"記事{i}", "text": f"本文{i}"} for i in range(5)]
    base_pos = [_record_norm({
        "q_id": f"q_{i}", "q_type": "bridge_strict", "source": "synthetic",
        "supporting_titles": ["記事0", "記事1"], "is_unanswerable": 0, "primary_chunk_id": 11,
        "prompt": format_answer_prompt(f"Q{i}", ctxs), "target": '{"answer":"東京駅","chunk_id":11}',
    }) for i in range(25)]
    rs = {"q_0": [("v3:greedy", '{"answer":"東京","chunk_id":11}'), ("v3:samp", '{"answer":"東京駅","chunk_id":11}')]}
    sft_tr, _, gr_tr, _, sm = assemble_sft_and_grpo_datasets_v4(base_pos, [], base_pos[:5], rs, grpo_train_max=15, grpo_val_max=5, seed=42)
    assert sm["rs_stats"]["sft_rs_boosted_2x"] == 1 and sm["rs_stats"]["sft_boundary_or_bridge_3x"] == 1
    assert len(sft_tr) == 27 and len(gr_tr) <= 15
    print("PREPARE_ANSWERER_V4_STEP10_SELF_TEST_PASSED", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 10 Step 10 Stage 1: Answerer v4 RS-SFT & GRPO Prep")
    parser.add_argument("--base_train", default="/content/drive/MyDrive/llm2026-final/Productions20261118/Phase7_Next_Steps/answerer_v2_data/p1_answerer_train.jsonl")
    parser.add_argument("--base_val", default="/content/drive/MyDrive/llm2026-final/Productions20261118/Phase7_Next_Steps/answerer_v2_data/p1_answerer_val.jsonl")
    parser.add_argument("--extra_qa_jsonl", default="")
    parser.add_argument("--rag_eval_1200", default="/content/drive/MyDrive/llm2026-final/Productions20261118/Phase4_train_p3_q2_grpo/Phase4_train_p3_q2_grpo/rag_eval_1200.jsonl")
    parser.add_argument("--natural_eval_path", default="")
    parser.add_argument("--local_data", default="/content/rag_data")
    parser.add_argument("--p2_ruri_dir", default="/content/drive/MyDrive/llm2026-final/Productions20261118/Phase3_train_answerer_model/Phase3_train_p1_answerer/p2_reranker_model/best_ruri_reranker")
    parser.add_argument("--ltr_v3_bundle", default="/content/drive/MyDrive/llm2026-final/Productions20261118/Phase7_Next_Steps/step9_ltr_v3_full_out/ltr_v3_bundle.pkl")
    parser.add_argument("--q2_repo", default=Q2_REPO)
    parser.add_argument("--q2_rev", default=Q2_BEST_REV)
    parser.add_argument("--step8_soup_dir", default="/content/drive/MyDrive/llm2026-final/Productions20261118/Phase7_Next_Steps/answerer_v3_grpo_model/soup_ans_v3_07_old_03")
    parser.add_argument("--out_dir", default="/content/drive/MyDrive/llm2026-final/Productions20261118/Phase7_Next_Steps/answerer_v4_data")
    parser.add_argument("--max_base_train", type=int, default=0, help="0 = use all base train rows")
    parser.add_argument("--max_base_val", type=int, default=0, help="0 = use all base val rows")
    parser.add_argument("--max_real_2hop", type=int, default=5000)
    parser.add_argument("--max_real_nat", type=int, default=1500)
    parser.add_argument("--max_real_unans", type=int, default=150)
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
    base_train_raw = load_jsonl(args.base_train)
    base_val_raw = load_jsonl(args.base_val)
    if args.max_base_train > 0 and len(base_train_raw) > args.max_base_train:
        rng_sub = random.Random(args.seed)
        rng_sub.shuffle(base_train_raw)
        base_train_raw = base_train_raw[: args.max_base_train]
    if args.max_base_val > 0 and len(base_val_raw) > args.max_base_val:
        rng_sub = random.Random(args.seed + 1)
        rng_sub.shuffle(base_val_raw)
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

    real_ltr_v3_norm: List[Dict[str, Any]] = []
    real_stats: Counter = Counter()
    if not args.skip_real_q2:
        ensure_local_rag_data_with_qwen(args.local_data, download_if_missing=args.download_if_missing)
        real_raw, real_stats = build_real_q2_ltr_v3_pipeline_records(
            seed_2hop_recs=base_train_raw, nat_extra_items=nat_extra_unused,
            local_data=args.local_data, p2_ruri_dir=args.p2_ruri_dir,
            ltr_v3_bundle_path=args.ltr_v3_bundle, q2_repo=args.q2_repo, q2_rev=args.q2_rev,
            ckpt_dir=ckpt_dir, max_real_2hop=args.max_real_2hop, max_real_nat=args.max_real_nat,
            max_real_unans=args.max_real_unans, seed=args.seed,
        )
        real_ltr_v3_norm = [_record_norm(r) for r in real_raw]

    rs_outputs: Dict[str, List[Tuple[str, str]]] = {}
    if not args.skip_rs_sampling:
        rs_cache = os.path.join(ckpt_dir, "rs_outputs_v4_cache.pkl")
        if os.path.isfile(rs_cache):
            with open(rs_cache, "rb") as f:
                rs_outputs = pickle.load(f)
            print(f"[PrepV4] Loaded cached RS outputs for {len(rs_outputs):,} items", flush=True)
        else:
            pos_for_rs = [r for r in (base_train_norm + real_ltr_v3_norm) if int(r["is_unanswerable"]) == 0]
            models: List[Tuple[str, str, Optional[str]]] = [
                ("Step8_SoupV3", args.step8_soup_dir, None),
                ("Baseline_3c94", ANS_REPO, ANS_BASELINE_REV),
            ]
            rs_outputs = run_vllm_rejection_sampling(
                pos_for_rs, models=models, group_size=args.rs_group_size,
                temperature=args.rs_temperature, seed=args.seed,
            )
            with open(rs_cache, "wb") as f:
                pickle.dump(rs_outputs, f)

    sft_train, sft_val, grpo_train, grpo_val, summary = assemble_sft_and_grpo_datasets_v4(
        base_train_norm=base_train_norm, real_ltr_v3_norm=real_ltr_v3_norm, val_norm=base_val_norm,
        rs_outputs=rs_outputs, max_unans_ratio=args.max_unans_ratio,
        grpo_train_max=args.grpo_train_max, grpo_val_max=args.grpo_val_max, seed=args.seed,
    )

    tr_titles = {clean_title(t) for r in (sft_train + grpo_train) for t in r.get("supporting_titles", []) if t}
    va_titles = {clean_title(t) for r in (sft_val + grpo_val) for t in r.get("supporting_titles", []) if t}
    assert not ((tr_titles | va_titles) & forbidden_titles), "Eval title leak detected!"
    assert not (tr_titles & va_titles), "Train/Val title leak detected!"

    for fname, rows in (
        ("answerer_v4_sft_train.jsonl", sft_train),
        ("answerer_v4_sft_val.jsonl", sft_val),
        ("answerer_v4_grpo_train.jsonl", grpo_train),
        ("answerer_v4_grpo_val.jsonl", grpo_val),
    ):
        with open(os.path.join(args.out_dir, fname), "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    summary["real_ltr_v3_stats"] = dict(real_stats)
    summary["elapsed_sec"] = round(time.time() - t0, 2)
    with open(os.path.join(args.out_dir, "answerer_v4_prep_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
