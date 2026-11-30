#!/usr/bin/env python3
"""
Phase 16 Step 2: Native Full-Context Direct GRPO from `FooterFull_Seed42` + Real C3 `train_holdout`.

Runs the first On-Policy Staircase GRPO strictly matched to the `0.80897` production `fullctx`
distribution (`p3_footer_sandwich`, zero window pruning):
  1. Renders clean leak-free `train_holdout` items (`strip_holdout_qid_prefix` + `_norm_q` resolved,
     `single_hop 912` [with `jaquad`] + `bridge_strict 154` + `bridge_normal <= 1,200`) using exact
     `score_and_select_ltr_v4_bundle` (`LTR_v4_KNIT_Slot33`, full chunks, `p3_footer_sandwich`).
  2. Combines with `answerer_v4_grpo_train.jsonl` re-rendered to `p3_footer_sandwich` (zero pruning),
     balanced via `balance_15b_grpo_pool`.
  3. Long-context safe `Pass@6` filtering (`max_model_len=4800`, `max_in_toks=4550`, `T=0.90`) and
     VRAM-safe GRPO (`--grpo_max_prompt_len 4608`, `--grpo_micro_batch 2`, `--grpo_grad_accum 8`,
     `--logprob_chunk_size 3`, `--kl_beta 0.04`, `--grpo_lr 1.0e-5`).
  4. Evaluates `Step16_FullCtx_GRPO` + self-Soups (`70/30`, `50/50`, `30/70`) + optional
     cross-soup with `Step15B_GRPO` on 1,650 `fullctx` (`LTR_v4_KNIT_Slot33`) items.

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
from typing import Any, Dict, List, Optional, Sequence, Tuple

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

from benchmark_rag_retrieval import ChunkStore, free_gpu  # noqa: E402
from pilot_step12a_zero_train_prompt_and_slot import format_prompt_variant  # noqa: E402
from pilot_step14a_fresh_08b_8k_ablation import ensure_local_bm25_and_chunks  # noqa: E402
from prepare_answerer_v2_step6 import load_jsonl  # noqa: E402
from prepare_answerer_v3_step8 import extract_allowed_cids, resolve_existing_path  # noqa: E402
from step13_4_train_ltr_v4 import score_and_select_ltr_v4_bundle  # noqa: E402
from step14b_grpo_footer_answerer import reformat_grpo_rows_to_footer_sandwich  # noqa: E402
from step14d_2_train_lplus_sft_grpo import (  # noqa: E402
    _train_staircase_grpo,
    compute_step14d_staircase_reward,
    evaluate_models_lplus_m25,
)
from step14f_direct_grpo_c3 import DEFAULT_TRAIN_POOL, sample_clean_c3_holdout_items  # noqa: E402
from step15b_grpo_fresh50k import (  # noqa: E402
    PHASE1I_TRAIN_POOL,
    balance_15b_grpo_pool,
    load_answer_and_eval_leak_maps_v2,
    resolve_holdout_gold_answers,
)
from train_answerer_v3_grpo_step8 import build_wise_ft_soup_ans, format_chat_prompt  # noqa: E402
from upload_phase6_hf import fetch_base_qwen_config  # noqa: E402


def build_c3_holdout_fullctx_grpo_rows(
    c3_feat_pkl: str,
    ltr_v4_bundle_path: str,
    local_data: str,
    answer_sources: Sequence[str],
    eval_paths: Sequence[str],
    cache_jsonl: str,
    max_bn: int = 1200,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Render leak-free `train_holdout` LTR_v4_C3 items into full-context `p3_footer_sandwich` GRPO rows."""
    if os.path.isfile(cache_jsonl):
        rows = load_jsonl(cache_jsonl)
        if rows:
            print(f"[Step16-C3Holdout] Loaded cached {len(rows):,} fullctx holdout rows from {cache_jsonl}", flush=True)
            return rows

    with open(c3_feat_pkl, "rb") as f:
        c3 = pickle.load(f)
    with open(ltr_v4_bundle_path, "rb") as f:
        b4 = pickle.load(f)

    holdout_raw = [it for it in c3["items"] if it.get("_split") == "train_holdout"]
    ans_by_qid, ans_by_norm_q, forbidden_titles, forbidden_qs = load_answer_and_eval_leak_maps_v2(
        answer_sources, eval_paths,
    )
    resolved_ans = resolve_holdout_gold_answers(holdout_raw, ans_by_qid, ans_by_norm_q)
    sel_items = sample_clean_c3_holdout_items(
        holdout_raw, resolved_ans, forbidden_titles, forbidden_qs, max_bn=max_bn, seed=seed,
    )
    print(
        f"[Step16-C3Holdout] Resolved={len(resolved_ans):,}/{len(holdout_raw):,} | Clean selected={len(sel_items):,}",
        flush=True,
    )
    if not sel_items:
        return []

    sel_qids = [it["q_id"] for it in sel_items]
    rk = score_and_select_ltr_v4_bundle(
        b4, c3["rows_by_qid"], c3["pair_candidates_by_qid"],
        qids_subset=sel_qids, doc_ruri_pool=c3.get("doc_ruri_pool"),
    )
    all_cids = sorted({c for qid in sel_qids for c in rk.get(qid, [])})
    store = ChunkStore(os.path.join(local_data, "data", "chunks"), os.path.join(local_data, "index"))
    cmap = {int(c["chunk_id"]): c for c in store.get_chunks(all_cids)}
    store.close()

    out_rows: List[Dict[str, Any]] = []
    for it in sel_items:
        qid, q1 = it["q_id"], it["question"]
        cids_q = [int(c) for c in rk.get(qid, []) if int(c) in cmap]
        prim_cid = int(it["primary_chunk_id"])
        if prim_cid not in cids_q:
            continue
        ctxs_v = [{"chunk_id": int(c), "title": cmap[c]["title"], "text": cmap[c]["text"]} for c in cids_q]
        out_rows.append({
            "q_id": qid,
            "q_type": str(it["q_type"]),
            "source": "c3_train_holdout_fullctx",
            "is_unanswerable": 0,
            "gold_answer": str(it["gold_answer"]),
            "gold_cid": prim_cid,
            "supporting_chunk_ids": [int(c) for c in it.get("supporting_chunk_ids", [])],
            "allowed_cids": cids_q,
            "prompt": format_prompt_variant(q1, ctxs_v, "p3_footer_sandwich"),
        })

    os.makedirs(os.path.dirname(cache_jsonl), exist_ok=True)
    with open(cache_jsonl, "w", encoding="utf-8") as f:
        for r in out_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(
        f"[Step16-C3Holdout] Built {len(out_rows):,} fullctx holdout GRPO rows | types={dict(Counter(r['q_type'] for r in out_rows))}",
        flush=True,
    )
    return out_rows


def filter_active_grpo_rows_pass6_fullctx(
    model_dir: str,
    rows: Sequence[Dict[str, Any]],
    cache_path: str,
    temperature: float = 0.90,
    pass_n: int = 6,
    max_model_len: int = 4800,
    max_in_toks: int = 4550,
) -> List[Dict[str, Any]]:
    """Long-context Pass@6 boundary filter keeping prompts with non-zero reward spread."""
    if os.path.isfile(cache_path):
        with open(cache_path, encoding="utf-8") as f:
            cached = json.load(f)
        keep_idxs = cached.get("keep_indices", [])
        if keep_idxs and max(keep_idxs) < len(rows):
            print(f"[Step16-Pass6] Loaded {len(keep_idxs):,}/{len(rows):,} active prompts from {cache_path}", flush=True)
            return [rows[i] for i in keep_idxs]

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tok = AutoTokenizer.from_pretrained(model_dir)
    chat_prompts = [format_chat_prompt(tok, r["prompt"]) for r in rows]
    tok_lens = [len(ids) for ids in tok(chat_prompts, add_special_tokens=False)["input_ids"]]
    valid_pos = [i for i, l in enumerate(tok_lens) if l <= max_in_toks]
    prompts_v = [chat_prompts[i] for i in valid_pos]

    print(
        f"[Step16-Pass6] Scanning {len(prompts_v):,}/{len(rows):,} fullctx prompts "
        f"(max_toks={max_in_toks}, n={pass_n}, T={temperature})...",
        flush=True,
    )
    llm = LLM(
        model=model_dir, dtype="bfloat16", max_model_len=max_model_len,
        gpu_memory_utilization=0.65, enforce_eager=True, enable_prefix_caching=True,
        limit_mm_per_prompt={"image": 0, "video": 0}, trust_remote_code=False,
    )
    sp = SamplingParams(n=pass_n, temperature=temperature, top_p=0.95, max_tokens=72)
    outs = llm.generate(prompts_v, sp)
    del llm
    free_gpu()

    keep_idxs: List[int] = []
    for orig_i, o in zip(valid_pos, outs):
        row = rows[orig_i]
        allowed = set(row.get("allowed_cids") or extract_allowed_cids(row["prompt"]))
        supp = set(row.get("supporting_chunk_ids") or [])
        is_u = int(row.get("is_unanswerable", 0))
        rewards = [
            compute_step14d_staircase_reward(comp.text, row["gold_answer"], row.get("gold_cid"), is_u, allowed, supp)["reward"]
            for comp in o.outputs
        ]
        if rewards and (max(rewards) - min(rewards) >= 1e-4):
            keep_idxs.append(orig_i)

    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump({"n_scanned": len(rows), "n_valid_len": len(valid_pos), "n_kept": len(keep_idxs), "keep_indices": keep_idxs}, f)
    print(f"[Step16-Pass6] Kept {len(keep_idxs):,}/{len(rows):,} high-spread boundary prompts.", flush=True)
    return [rows[i] for i in keep_idxs]


def build_fullctx_knit_eval_bundle(
    c3_feat_pkl: str,
    ltr_v4_bundle_path: str,
    local_data: str,
) -> Tuple[List[Dict[str, Any]], List[str], List[List[Dict[str, Any]]]]:
    """Build exact 1,650-item `fullctx` (`LTR_v4_KNIT_Slot33`, zero pruning) evaluation bundle."""
    with open(c3_feat_pkl, "rb") as f:
        cc3 = pickle.load(f)
    with open(ltr_v4_bundle_path, "rb") as f:
        b4 = pickle.load(f)

    eb = [it for it in cc3["items"] if it.get("_split") == "eval_b"]
    ea = [it for it in cc3["items"] if it.get("_split") == "eval_a"]
    all_eval = eb + ea
    rk = score_and_select_ltr_v4_bundle(
        b4, cc3["rows_by_qid"], cc3["pair_candidates_by_qid"],
        qids_subset=[it["q_id"] for it in all_eval], doc_ruri_pool=cc3.get("doc_ruri_pool"),
    )
    all_cids = sorted({c for it in all_eval for c in rk.get(it["q_id"], [])})
    store = ChunkStore(os.path.join(local_data, "data", "chunks"), os.path.join(local_data, "index"))
    cmap = {int(c["chunk_id"]): c for c in store.get_chunks(all_cids)}
    store.close()

    prompts, ctxs_list = [], []
    for it in all_eval:
        ctxs = [cmap[c] for c in rk.get(it["q_id"], []) if c in cmap]
        prompts.append(format_prompt_variant(it["question"], ctxs, "p3_footer_sandwich"))
        ctxs_list.append(ctxs)
    return all_eval, prompts, ctxs_list


def run_self_test() -> None:
    from prepare_answerer_v2_step6 import format_answer_prompt

    p0 = format_answer_prompt("質問?", [{"chunk_id": 10, "title": "A", "text": "本文"}])
    reformatted = reformat_grpo_rows_to_footer_sandwich([{"q_id": "1", "prompt": p0}])
    assert len(reformatted) == 1
    assert "[/chunk_id=10]" in reformatted[0]["prompt"] and reformatted[0]["allowed_cids"] == [10]
    print("STEP16_2_TRAIN_FULLCTX_GRPO_SELF_TEST_PASSED", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 16 Step 2: Native Full-Context Direct GRPO + Self Soup")
    parser.add_argument(
        "--init_model_dir",
        default="/content/drive/MyDrive/llm2026-final/Productions20261118/Phase7_Next_Steps/step14_full_footer_answerer_out/FooterFull_Seed42/merged",
    )
    parser.add_argument(
        "--step15b_dir",
        default="/content/drive/MyDrive/llm2026-final/Productions20261118/Phase7_Next_Steps/step15b_out/Step15B_GRPO/merged",
    )
    parser.add_argument(
        "--v4_data_dir",
        default="/content/drive/MyDrive/llm2026-final/Productions20261118/Phase7_Next_Steps/answerer_v4_data",
    )
    parser.add_argument(
        "--out_dir",
        default="/content/drive/MyDrive/llm2026-final/Productions20261118/Phase7_Next_Steps/step16_out",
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
    parser.add_argument("--holdout_max_bn", type=int, default=1200)
    # Long-context VRAM-safe GRPO hyperparameters (effective batch=16)
    parser.add_argument("--grpo_epochs", type=int, default=1)
    parser.add_argument("--grpo_micro_batch", type=int, default=2)
    parser.add_argument("--grpo_grad_accum", type=int, default=8)
    parser.add_argument("--group_size", type=int, default=6)
    parser.add_argument("--logprob_chunk_size", type=int, default=3)
    parser.add_argument("--grpo_lr", type=float, default=1.0e-5)
    parser.add_argument("--kl_beta", type=float, default=0.04)
    parser.add_argument("--temperature", type=float, default=0.90)
    parser.add_argument("--grpo_max_prompt_len", type=int, default=4608)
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

    grpo_ckpt_dir = os.path.join(args.out_dir, "_best_fullctx_grpo_adapter")
    grpo_merged_dir = os.path.join(args.out_dir, "Step16_FullCtx_GRPO", "merged")
    base_cond_cfg = fetch_base_qwen_config()

    if args.eval_only and os.path.isfile(os.path.join(grpo_merged_dir, "model.safetensors")):
        print(f"[Step16] Reusing {grpo_merged_dir}", flush=True)
        grpo_best_step, grpo_best_score, grpo_hist = -1, -1.0, []
    else:
        v4_grpo_val_raw = load_jsonl(os.path.join(args.v4_data_dir, "answerer_v4_grpo_val.jsonl"))
        grpo_va_rows = reformat_grpo_rows_to_footer_sandwich(v4_grpo_val_raw)
        v4_grpo_tr_raw = load_jsonl(os.path.join(args.v4_data_dir, "answerer_v4_grpo_train.jsonl"))
        v4_grpo_tr_full = reformat_grpo_rows_to_footer_sandwich(v4_grpo_tr_raw)

        ans_srcs = [p for p in (args.train_pool, PHASE1I_TRAIN_POOL, nat_extra_path) if p and os.path.isfile(p)]
        leak_paths = [
            p for p in (args.eval_b, eval_nat_path, os.path.join(args.v4_data_dir, "answerer_v4_grpo_val.jsonl"))
            if p and os.path.isfile(p)
        ]
        holdout_rows = build_c3_holdout_fullctx_grpo_rows(
            args.c3_feat_pkl, args.ltr_v4_bundle, args.local_data,
            answer_sources=ans_srcs, eval_paths=leak_paths,
            cache_jsonl=os.path.join(args.out_dir, "c3_holdout_fullctx_grpo.jsonl"),
            max_bn=args.holdout_max_bn, seed=args.seed,
        )
        grpo_bal = balance_15b_grpo_pool(v4_grpo_tr_full, holdout_rows, seed=args.seed)
        grpo_active = filter_active_grpo_rows_pass6_fullctx(
            args.init_model_dir, grpo_bal, os.path.join(args.out_dir, "active_grpo_16_pass6_cache.json"),
            temperature=args.temperature, pass_n=args.group_size,
            max_model_len=max(4800, args.grpo_max_prompt_len + 192),
            max_in_toks=max(4200, args.grpo_max_prompt_len - 58),
        )
        print(
            f"[Step16-GRPO] Pool={len(grpo_bal):,} -> Active={len(grpo_active):,} "
            f"| types={dict(Counter(r['q_type'] for r in grpo_active))}",
            flush=True,
        )
        grpo_best_step, grpo_best_score, grpo_hist = _train_staircase_grpo(
            args, args.init_model_dir, grpo_active, grpo_va_rows, grpo_ckpt_dir, grpo_merged_dir, base_cond_cfg,
        )

    soup_specs: List[Tuple[float, str, str, str]] = [
        (0.70, grpo_merged_dir, args.init_model_dir, "Soup_16_70_Full_30"),
        (0.50, grpo_merged_dir, args.init_model_dir, "Soup_16_50_Full_50"),
        (0.30, grpo_merged_dir, args.init_model_dir, "Soup_16_30_Full_70"),
    ]
    if os.path.isfile(os.path.join(args.step15b_dir, "model.safetensors")):
        soup_specs.append((0.70, grpo_merged_dir, args.step15b_dir, "Soup_16_70_15B_30"))

    soup_dirs: Dict[str, str] = {}
    for alpha_new, new_d, old_d, sname in soup_specs:
        out_s = os.path.join(args.out_dir, sname)
        soup_dirs[sname] = out_s
        if not (args.eval_only and os.path.isfile(os.path.join(out_s, "model.safetensors"))):
            build_wise_ft_soup_ans(new_d, old_d, None, out_s, alpha_new, base_cond_cfg)

    eval_items, full_prompts, full_ctxs = build_fullctx_knit_eval_bundle(
        args.c3_feat_pkl, args.ltr_v4_bundle, args.local_data,
    )
    models_to_eval: List[Tuple[str, str]] = [
        ("Baseline_FooterFull", args.init_model_dir),
        ("Step16_FullCtx_GRPO", grpo_merged_dir),
    ] + [(sname, soup_dirs[sname]) for _, _, _, sname in soup_specs]

    eval_rep = evaluate_models_lplus_m25(
        models_to_eval, eval_items, full_prompts, full_ctxs, baseline_name="Baseline_FooterFull",
    )
    ranked = sorted(eval_rep.items(), key=lambda kv: kv[1].get("dual_joint", 0.0), reverse=True)
    best_name = ranked[0][0] if ranked else ""
    dir_lookup = dict(models_to_eval)

    summary = {
        "init_model_dir": args.init_model_dir,
        "grpo_best_step": grpo_best_step,
        "grpo_best_val_reward": round(float(grpo_best_score), 4),
        "grpo_history": grpo_hist,
        "best_model_name": best_name,
        "best_model_dir": dir_lookup.get(best_name, ""),
        "best_dual_joint": ranked[0][1].get("dual_joint", 0.0) if ranked else 0.0,
        "eval_results": eval_rep,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    out_summary = os.path.join(args.out_dir, "step16_summary.json")
    with open(out_summary, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"[Step16] Best={best_name} (dual_joint={summary['best_dual_joint']:.4f}) -> {out_summary}", flush=True)


if __name__ == "__main__":
    main()
