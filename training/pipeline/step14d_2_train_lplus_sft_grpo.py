#!/usr/bin/env python3
"""
Phase 14D Step 2: Adaptation SFT + Deepened-CID Staircase GRPO + WiSE-FT Soup + L_plus_m25 Dual-Axis Eval.

Builds on `FooterFull_Seed42/merged` (`LB 0.80897`, `L_plus_m25` Zero-Train `dual_joint=0.8020`)
using the cached `L_plus_m25` + Anti-Shortcut dataset from `step14d_1_prep_lplus_train_data.py`:
  1. Stage 1 (Lightweight Adaptation SFT -> `AdaptSFT/merged`):
       - 1 epoch LoRA (`r=16, alpha=32`, `lr=5e-5`, `max_len=2560`) with divergent-suffix
         chunk_id weighting (`1.5 / 4.5`) over 85% `L_plus_m25` (Anti-Shortcut bridge mix) +
         15% Full-Context Replay.
  2. Stage 2 (Deepened-CID Staircase GRPO -> `AdaptGRPO/merged`):
       - Targeted upsampling of hard slices (`bridge_strict` x2.0, `comparison_cross_date` x1.5).
       - Staircase reward strictly separating exact primary CID from wrong/supp CID:
           * EM=1 & prim_cid=1 : 1.00
           * EM=1 & supp_cid=1 : 0.55
           * EM=1 & supp_cid=0 : 0.25
           * EM=0 & prim_cid=1 : 0.25 * f1 + 0.12
           * EM=0 & prim_cid=0 : 0.18 * f1 + (0.04 if supp_hit else 0.0)
           * True abstain: +0.85 | False abstain: -0.45 | Invalid JSON: -0.35 | Out-of-ctx: -0.20
  3. Stage 3 (WiSE-FT Soups + Exact `L_plus_m25` 1,650-Item Dual-Axis Eval):
       - Evaluates `Baseline_FooterFull_Lplus`, `AdaptSFT`, `AdaptGRPO`, `Soup_14D_GRPO70_SFT30`,
         `Soup_14D_GRPO50_SFT50`, `Soup_14D_GRPO30_SFT70`, and `Soup_14D_GRPO50_Full50` on all 1,650
         Dual-Axis items (`eval_b` + `eval_a`) under `LTR_v4_C3` + `L_plus_m25` verbatim pruning.

Compliance (Rule 6.2): Never prints or logs raw QA text, titles, or chunk contents.
"""

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")

import argparse
from collections import Counter, defaultdict
import gc
import json
import math
import pickle
import random
import shutil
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
from eval_answerer_v2_dual_axis import generate_answerer_outputs_v2, score_axis_predictions  # noqa: E402
from pilot_step12a_zero_train_prompt_and_slot import format_prompt_variant, summarize_dual_metrics  # noqa: E402
from pilot_step14a_fresh_08b_8k_ablation import (  # noqa: E402
    build_divergent_weighted_example,
    ensure_local_bm25_and_chunks,
)
from pilot_step14c_gated_variants import (  # noqa: E402
    decide_struct_bridge_gate,
    extract_ltr_v4_routing_signals,
)
from pilot_step14c_window_pruning import (  # noqa: E402
    DEFAULT_GENERIC_TITLES,
    build_chunk_windows,
    compute_flip_counts,
    order_with_tail_chunks,
    select_pruned_chunk_text_v2,
)
from prepare_answerer_v2_step6 import DEFAULT_P2_RURI_RERANKER, _resolve_ruri_reranker_spec, load_jsonl  # noqa: E402
from prepare_answerer_v3_step8 import (  # noqa: E402
    ABSTAIN_TEXT,
    char_f1,
    extract_allowed_cids,
    normalize_ja_answer,
    parse_answer_json,
    resolve_existing_path,
)
from prepare_natural_qa_corpus_match import clean_title  # noqa: E402
from prepare_p1_answerer_data import _sudachi_tok, score_reranker_pairs_gpu_fast  # noqa: E402
from step14b_grpo_footer_answerer import forward_response_logprobs  # noqa: E402
from train_answerer_v2_step6 import (  # noqa: E402
    compute_weighted_loss,
    disable_peft_torchao,
    finalize_qwen_model_dir,
)
from train_answerer_v3_grpo_step8 import (  # noqa: E402
    build_wise_ft_soup_ans,
    format_chat_prompt,
    make_windowed_batches,
)
from train_p1_answerer_sft import make_length_bucket_batches  # noqa: E402
from upload_phase6_hf import fetch_base_qwen_config  # noqa: E402


def compute_step14d_staircase_reward(
    raw_output: str,
    gold_answer: str,
    gold_cid: Optional[int],
    is_unanswerable: int,
    allowed_cids: Optional[Set[int]] = None,
    supp_cids: Optional[Set[int]] = None,
) -> Dict[str, Any]:
    """
    Deepened-CID Staircase Reward for Step 14D GRPO in [-0.45, +1.00]:
      - Invalid JSON: -0.35
      - Unanswerable: +0.85 exact abstain (chunk_id=None), -0.20 out-of-ctx cid, else 0.0
      - False abstain on answerable: -0.45
      - Answerable:
          * EM=1 & prim_cid=1 : 1.00
          * EM=1 & supp_cid=1 : 0.55
          * EM=1 & supp_cid=0 : 0.25
          * EM=0 & prim_cid=1 : 0.12 * f1 + 0.08 (max 0.20 < 0.25)
          * EM=0 & prim_cid=0 : 0.10 * f1 + (0.03 if supp_hit else 0.0)
          * Out-of-context cid: -0.20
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
                "reward": 0.85, "valid_json": 1, "em": 1.0, "f1": 1.0,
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

    if em > 0.5:
        if prim_hit > 0.5:
            r = 1.00
        elif supp_hit > 0.5:
            r = 0.55
        else:
            r = 0.25
    else:
        if prim_hit > 0.5:
            r = 0.12 * f1 + 0.08
        else:
            r = 0.10 * f1 + (0.03 if supp_hit > 0.5 else 0.0)

    if pred_cid is not None and not in_ctx:
        r -= 0.20
    r = max(-0.45, min(1.00, r))
    boundary_miss = 1 if (em < 0.5 and f1 >= 0.45) else 0
    return {
        "reward": float(r), "valid_json": 1, "em": em, "f1": f1,
        "prim_hit": prim_hit, "supp_hit": supp_hit, "in_ctx": in_ctx,
        "abstain": 0, "false_abstain": 0, "true_abstain": 0, "span_boundary_miss": boundary_miss,
    }


def upsample_hard_grpo_rows(rows: Sequence[Dict[str, Any]], seed: int = 42) -> List[Dict[str, Any]]:
    """Upsample `bridge_strict` (2.0x) and `comparison_cross_date` (1.5x) for GRPO sharpening."""
    rng = random.Random(seed)
    out = list(rows)
    bs = [r for r in rows if r.get("q_type") == "bridge_strict"]
    cd = [r for r in rows if r.get("q_type") == "comparison_cross_date"]
    out.extend(bs)
    if cd:
        rng.shuffle(cd)
        out.extend(cd[: max(1, len(cd) // 2)])
    rng.shuffle(out)
    return out


def build_critical_weighted_example(
    tokenizer: Any,
    prompt: str,
    target: str,
    max_len: int = 2560,
    syntax_w: float = 0.35,
    answer_w: float = 2.0,
    cid_prefix_w: float = 1.5,
    cid_suffix_w: float = 4.5,
) -> Optional[Dict[str, Any]]:
    """Wrap `build_divergent_weighted_example` with Critical-Token weights (syntax<ans<cid)."""
    ex = build_divergent_weighted_example(
        tokenizer, prompt, target, enable_thinking=False,
        max_len=max_len, cid_prefix_w=cid_prefix_w, cid_suffix_w=cid_suffix_w,
    )
    if ex is None:
        return None
    try:
        prompt_text = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=False,
            add_generation_prompt=True, enable_thinking=False,
        )
    except TypeError:
        prompt_text = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True,
        )
    p_len = len(tokenizer(prompt_text, add_special_tokens=False)["input_ids"])
    weights = list(ex["loss_weights"])
    n_tot = len(weights)

    # First downweight non-CID tokens (`weights <= 1.05`) to syntax_w, then upweight `"answer":"<val>"`
    for ti in range(p_len, n_tot):
        if weights[ti] <= 1.05:
            weights[ti] = float(syntax_w)

    import re as _re

    m_ans = _re.search(r'"answer"\s*:\s*"', target)
    m_cid = _re.search(r'"\s*,\s*"chunk_id"\s*:', target)
    if m_ans and m_cid and m_cid.start() > m_ans.end():
        a_start = m_ans.end()
        c_pos = m_cid.start()
        t_a_s = len(tokenizer(prompt_text + target[:a_start], add_special_tokens=False)["input_ids"])
        t_a_e = len(tokenizer(prompt_text + target[:c_pos], add_special_tokens=False)["input_ids"])
        for ti in range(max(p_len, t_a_s), min(n_tot, t_a_e)):
            weights[ti] = float(answer_w)
    ex["loss_weights"] = weights
    return ex


def mine_error_driven_sft_rows(
    init_model_dir: str,
    sft_train_rows: Sequence[Dict[str, Any]],
    cache_path: str,
    upsample_factor: int = 2,
    max_extra: int = 5000,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Run fast cached vLLM pass over pruned SFT rows and upsample items where `prim_cid` is in-ctx yet missed."""
    if upsample_factor <= 1:
        return list(sft_train_rows), {"enabled": False, "n_failed": 0, "n_added": 0}

    failed_indices: List[int]
    if os.path.isfile(cache_path):
        with open(cache_path, encoding="utf-8") as f:
            cached = json.load(f)
        failed_indices = list(cached.get("failed_indices", []))
        print(f"[Step14D-ErrorMine] Loaded cached failed indices ({len(failed_indices):,}) from {cache_path}", flush=True)
    else:
        from vllm import LLM, SamplingParams
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(init_model_dir)
        all_chat = [format_chat_prompt(tok, r["prompt"]) for r in sft_train_rows]
        max_in_toks = 8000
        tok_lens = [len(ids) for ids in tok(all_chat, add_special_tokens=False)["input_ids"]]
        valid_pos = [i for i, l in enumerate(tok_lens) if l <= max_in_toks]
        chat_prompts = [all_chat[i] for i in valid_pos]
        if len(valid_pos) < len(all_chat):
            print(f"[Step14D-ErrorMine] Skipping {len(all_chat) - len(valid_pos)} overlength prompts (>{max_in_toks} toks).", flush=True)
        print(f"[Step14D-ErrorMine] Scanning {len(chat_prompts):,} SFT rows with {init_model_dir}...", flush=True)
        llm = LLM(
            model=init_model_dir, dtype="bfloat16", max_model_len=8192,
            gpu_memory_utilization=0.60, enforce_eager=True, enable_prefix_caching=True,
            limit_mm_per_prompt={"image": 0, "video": 0}, trust_remote_code=False,
        )
        sp = SamplingParams(temperature=0.0, top_p=1.0, max_tokens=64)
        outs = llm.generate(chat_prompts, sp)
        raw_preds = [""] * len(sft_train_rows)
        for pos_i, o in zip(valid_pos, outs):
            raw_preds[pos_i] = o.outputs[0].text if o.outputs else ""
        del llm
        free_gpu()

        failed_indices = []
        for idx, (row, pred) in enumerate(zip(sft_train_rows, raw_preds)):
            is_u = int(row.get("is_unanswerable", 0))
            allowed = set(row.get("allowed_cids") or extract_allowed_cids(row["prompt"]))
            prim = row.get("primary_chunk_id")
            if is_u == 0 and prim is not None and int(prim) not in allowed:
                continue
            p_ans, p_cid, ok = parse_answer_json(pred)
            if not ok or p_ans is None:
                failed_indices.append(idx)
                continue
            if is_u == 1:
                if not (p_cid is None and "特定できません" in normalize_ja_answer(p_ans)):
                    failed_indices.append(idx)
            else:
                em = normalize_ja_answer(p_ans) == normalize_ja_answer(row.get("gold_answer", ""))
                cid_ok = (prim is None) or (p_cid == int(prim))
                if not (em and cid_ok):
                    failed_indices.append(idx)

        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        with open(cache_path, "w", encoding="utf-8") as f:
            json.dump({"n_scanned": len(sft_train_rows), "failed_indices": failed_indices}, f)

    rng = random.Random(42)
    extra_pool = [sft_train_rows[i] for i in failed_indices for _ in range(upsample_factor - 1)]
    rng.shuffle(extra_pool)
    added = extra_pool[:max_extra]
    out = list(sft_train_rows) + added
    rng.shuffle(out)
    stats = {"enabled": True, "n_scanned": len(sft_train_rows), "n_failed": len(failed_indices), "n_added": len(added), "n_total": len(out)}
    print(f"[Step14D-ErrorMine] Stats: {stats}", flush=True)
    return out, stats


def _train_adapt_sft(
    args: argparse.Namespace,
    sft_train_rows: Sequence[Dict[str, Any]],
    sft_val_rows: Sequence[Dict[str, Any]],
    ckpt_dir: str,
    merged_dir: str,
) -> Tuple[int, float, List[Dict[str, Any]], Any]:
    """Run lightweight 1-epoch L_plus_m25 Adaptation SFT from `FooterFull_Seed42`."""
    import torch
    from peft import LoraConfig, PeftModel, TaskType, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

    tokenizer = AutoTokenizer.from_pretrained(args.init_model_dir)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id

    train_ex = [
        x for r in sft_train_rows
        if (x := build_critical_weighted_example(
            tokenizer, r["prompt"], r["target"], max_len=args.sft_max_len,
            syntax_w=args.syntax_weight, answer_w=args.answer_weight,
            cid_prefix_w=1.5, cid_suffix_w=4.5,
        )) is not None
    ]
    val_ex = [
        x for r in sft_val_rows
        if (x := build_critical_weighted_example(
            tokenizer, r["prompt"], r["target"], max_len=args.sft_max_len,
            syntax_w=args.syntax_weight, answer_w=args.answer_weight,
            cid_prefix_w=1.5, cid_suffix_w=4.5,
        )) is not None
    ]
    print(f"[Step14D-SFT] Tokenized train={len(train_ex):,}, val={len(val_ex):,} (max_len={args.sft_max_len})", flush=True)

    def collate_indices(examples: Sequence[Dict[str, Any]], idxs: Sequence[int]) -> Dict[str, Any]:
        max_l = max(len(examples[i]["input_ids"]) for i in idxs)
        iids, attns, labs, wts = [], [], [], []
        for i in idxs:
            b = examples[i]
            pn = max_l - len(b["input_ids"])
            iids.append(b["input_ids"] + [pad_id] * pn)
            attns.append(b["attention_mask"] + [0] * pn)
            labs.append(b["labels"] + [-100] * pn)
            wts.append(b["loss_weights"] + [0.0] * pn)
        return {
            "input_ids": torch.tensor(iids, dtype=torch.long),
            "attention_mask": torch.tensor(attns, dtype=torch.long),
            "labels": torch.tensor(labs, dtype=torch.long),
            "loss_weights": torch.tensor(wts, dtype=torch.float32),
        }

    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if use_bf16 else torch.float16
    device = "cuda" if torch.cuda.is_available() else "cpu"

    try:
        base_model = AutoModelForCausalLM.from_pretrained(args.init_model_dir, torch_dtype=dtype, attn_implementation="sdpa")
    except Exception:
        base_model = AutoModelForCausalLM.from_pretrained(args.init_model_dir, torch_dtype=dtype)

    base_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    disable_peft_torchao()
    lora_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM, r=args.lora_r, lora_alpha=args.lora_alpha,
        lora_dropout=0.05, target_modules="all-linear",
    )
    model = get_peft_model(base_model, lora_cfg).to(device)
    model.enable_input_require_grads()
    model.print_trainable_parameters()

    batches = make_length_bucket_batches(train_ex, args.sft_batch_size, seed=args.seed)
    val_batches = make_length_bucket_batches(val_ex, args.sft_batch_size, seed=args.seed)
    steps_per_ep = max(1, math.ceil(len(batches) / args.sft_grad_accum))
    total_steps = max(1, steps_per_ep * args.sft_epochs)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.sft_lr, weight_decay=0.01)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=max(5, int(0.06 * total_steps)), num_training_steps=total_steps,
    )

    def eval_sft_val() -> Tuple[float, float]:
        model.eval()
        tot_w_loss = 0.0
        tot_w = 0.0
        cid_ok = cid_n = 0
        with torch.inference_mode():
            for v_idxs in val_batches:
                vb = collate_indices(val_ex, v_idxs)
                inp = vb["input_ids"].to(device)
                att = vb["attention_mask"].to(device)
                lab = vb["labels"].to(device)
                wts = vb["loss_weights"].to(device)
                with torch.amp.autocast("cuda", dtype=dtype, enabled=(device == "cuda")):
                    out = model(input_ids=inp, attention_mask=att, use_cache=False)
                w_loss, _, w_s, c_ok, c_cnt = compute_weighted_loss(out.logits, lab, wts)
                tot_w_loss += float(w_loss.item()) * w_s
                tot_w += w_s
                cid_ok += c_ok
                cid_n += c_cnt
        model.train()
        return tot_w_loss / max(1e-6, tot_w), cid_ok / max(1, cid_n)

    init_vl, init_cid = eval_sft_val()
    best_vl, best_step = init_vl, 0
    shutil.rmtree(ckpt_dir, ignore_errors=True)
    model.save_pretrained(ckpt_dir)
    history = [{"step": 0, "val_loss": round(init_vl, 5), "val_cid_acc": round(init_cid, 4)}]
    print(f"  [Step14D-SFT Eval @ 0] val_loss={init_vl:.5f} val_cid_acc={init_cid:.4f}", flush=True)

    global_step = 0
    optimizer.zero_grad(set_to_none=True)
    t0 = time.time()
    eval_interval = max(50, total_steps // 4)

    for ep in range(args.sft_epochs):
        ep_batches = make_length_bucket_batches(train_ex, args.sft_batch_size, seed=args.seed + ep)
        accum = 0
        for bi_idx, b_idxs in enumerate(ep_batches):
            b = collate_indices(train_ex, b_idxs)
            inp = b["input_ids"].to(device)
            att = b["attention_mask"].to(device)
            lab = b["labels"].to(device)
            wts = b["loss_weights"].to(device)
            with torch.amp.autocast("cuda", dtype=dtype, enabled=(device == "cuda")):
                out = model(input_ids=inp, attention_mask=att, use_cache=False)
            w_loss, _, _, _, _ = compute_weighted_loss(out.logits, lab, wts)
            (w_loss / args.sft_grad_accum).backward()
            accum += 1
            if accum >= args.sft_grad_accum or (bi_idx + 1 == len(ep_batches)):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                accum = 0
                global_step += 1
                if global_step % 50 == 0:
                    print(
                        f"  [Step14D-SFT {global_step}/{total_steps}] loss={float(w_loss.item()):.4f} "
                        f"({time.time() - t0:.1f}s)",
                        flush=True,
                    )
                if global_step % eval_interval == 0:
                    vl, cid_a = eval_sft_val()
                    history.append({"step": global_step, "val_loss": round(vl, 5), "val_cid_acc": round(cid_a, 4)})
                    tag = ""
                    if vl < best_vl:
                        best_vl, best_step = vl, global_step
                        shutil.rmtree(ckpt_dir, ignore_errors=True)
                        model.save_pretrained(ckpt_dir)
                        tag = " *BEST*"
                    print(f"  [Step14D-SFT Eval @ {global_step}] val_loss={vl:.5f} val_cid_acc={cid_a:.4f}{tag}", flush=True)

    vl, cid_a = eval_sft_val()
    history.append({"step": global_step, "val_loss": round(vl, 5), "val_cid_acc": round(cid_a, 4)})
    if vl < best_vl:
        best_vl, best_step = vl, global_step
        shutil.rmtree(ckpt_dir, ignore_errors=True)
        model.save_pretrained(ckpt_dir)
        print(f"  [Step14D-SFT Eval @ final {global_step}] val_loss={vl:.5f} val_cid_acc={cid_a:.4f} *BEST*", flush=True)

    del model, base_model, optimizer, scheduler
    free_gpu()

    print(f"[Step14D-SFT] Merging best checkpoint (step={best_step}, val_loss={best_vl:.5f})...", flush=True)
    merge_base = AutoModelForCausalLM.from_pretrained(args.init_model_dir, torch_dtype=dtype)
    merged = PeftModel.from_pretrained(merge_base, ckpt_dir).merge_and_unload()
    shutil.rmtree(merged_dir, ignore_errors=True)
    os.makedirs(merged_dir, exist_ok=True)
    merged.save_pretrained(merged_dir, safe_serialization=True)
    tokenizer.save_pretrained(merged_dir)

    base_cond_cfg = fetch_base_qwen_config()
    finalize_qwen_model_dir(merged_dir, base_cond_cfg, ref_dir=merged_dir)
    del merge_base, merged
    free_gpu()
    return best_step, best_vl, history, base_cond_cfg


def _score_grpo_val_rows(val_rows: Sequence[Dict[str, Any]], raw_preds: Sequence[str]) -> Dict[str, Any]:
    r_sum = em_sum = cid_sum = json_sum = 0.0
    n_pos = n_fa = n_un = n_ta = n_bm = 0
    for row, pred in zip(val_rows, raw_preds):
        allowed = set(row.get("allowed_cids") or extract_allowed_cids(row["prompt"]))
        supp = set(row.get("supporting_chunk_ids") or [])
        is_u = int(row.get("is_unanswerable", 0))
        info = compute_step14d_staircase_reward(pred, row["gold_answer"], row.get("gold_cid"), is_u, allowed, supp)
        r_sum += info["reward"]
        em_sum += info["em"]
        cid_sum += info["prim_hit"]
        json_sum += info["valid_json"]
        n_bm += info["span_boundary_miss"]
        if is_u == 1:
            n_un += 1
            n_ta += info["true_abstain"]
        else:
            n_pos += 1
            n_fa += info["false_abstain"]
    n = max(1, len(val_rows))
    return {
        "val_reward": round(r_sum / n, 4),
        "val_em": round(em_sum / n, 4),
        "val_cid_acc": round(cid_sum / n, 4),
        "val_boundary_miss": n_bm,
        "val_valid_json": round(json_sum / n, 4),
        "val_false_abst": round(n_fa / max(1, n_pos), 4),
        "val_true_abst": round(n_ta / max(1, n_un), 4),
    }


def _train_staircase_grpo(
    args: argparse.Namespace,
    sft_dir: str,
    train_rows: Sequence[Dict[str, Any]],
    val_rows: Sequence[Dict[str, Any]],
    ckpt_dir: str,
    merged_dir: str,
    base_cond_cfg: Optional[Dict[str, Any]],
) -> Tuple[int, float, List[Dict[str, Any]]]:
    """Run On-Policy Staircase-CID GRPO on `AdaptSFT/merged` and merge best checkpoint."""
    import torch
    from peft import LoraConfig, PeftModel, TaskType, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

    tokenizer = AutoTokenizer.from_pretrained(sft_dir)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    pad_id, eos_id = tokenizer.pad_token_id, tokenizer.eos_token_id

    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if use_bf16 else torch.float16
    device = "cuda" if torch.cuda.is_available() else "cpu"

    try:
        base_model = AutoModelForCausalLM.from_pretrained(sft_dir, torch_dtype=dtype, attn_implementation="sdpa")
    except Exception:
        base_model = AutoModelForCausalLM.from_pretrained(sft_dir, torch_dtype=dtype)

    base_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    disable_peft_torchao()
    lora_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM, r=args.lora_r, lora_alpha=args.lora_alpha,
        lora_dropout=0.05, target_modules="all-linear",
    )
    model = get_peft_model(base_model, lora_cfg).to(device)
    model.enable_input_require_grads()
    model.print_trainable_parameters()

    total_micro = math.ceil(len(train_rows) / args.grpo_micro_batch) * args.grpo_epochs
    total_opt_steps = max(1, math.ceil(total_micro / args.grpo_grad_accum))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.grpo_lr, weight_decay=0.01)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=max(5, int(0.08 * total_opt_steps)), num_training_steps=total_opt_steps,
    )

    def evaluate_val(eval_bs: int = 16) -> Dict[str, Any]:
        model.eval()
        tokenizer.padding_side = "left"
        order = sorted(range(len(val_rows)), key=lambda i: len(val_rows[i]["prompt"]))
        raw_preds = [""] * len(val_rows)
        with torch.inference_mode():
            for i in range(0, len(order), eval_bs):
                idxs = order[i:i + eval_bs]
                texts = [format_chat_prompt(tokenizer, val_rows[k]["prompt"]) for k in idxs]
                enc = tokenizer(texts, padding=True, truncation=True, max_length=args.grpo_max_prompt_len, return_tensors="pt").to(device)
                in_len = enc["input_ids"].shape[1]
                gen = model.generate(**enc, max_new_tokens=args.max_new_tokens, do_sample=False, pad_token_id=pad_id, use_cache=True)
                for bi, orig_i in enumerate(idxs):
                    raw_preds[orig_i] = tokenizer.decode(gen[bi, in_len:], skip_special_tokens=True)
        model.train()
        return _score_grpo_val_rows(val_rows, raw_preds)

    init_m = evaluate_val()
    best_score, best_step = init_m["val_reward"], 0
    shutil.rmtree(ckpt_dir, ignore_errors=True)
    model.save_pretrained(ckpt_dir)
    history = [{"step": 0, **init_m}]
    print(f"  [Step14D-GRPO Eval @ 0 (init)] {init_m}", flush=True)

    global_step = accum_counter = valid_micro = 0
    running_r, running_kl, running_skip, running_fa = [], [], [], []
    t0 = time.time()
    optimizer.zero_grad(set_to_none=True)

    for ep in range(args.grpo_epochs):
        batches = make_windowed_batches(train_rows, args.grpo_micro_batch, seed=args.seed + ep)
        for bi_idx, b_idxs in enumerate(batches):
            b_rows = [train_rows[i] for i in b_idxs]
            b_texts = [format_chat_prompt(tokenizer, r["prompt"]) for r in b_rows]

            model.eval()
            tokenizer.padding_side = "left"
            enc = tokenizer(b_texts, padding=True, truncation=True, max_length=args.grpo_max_prompt_len, return_tensors="pt").to(device)
            p_len = enc["input_ids"].shape[1]
            with torch.inference_mode():
                gen_ids = model.generate(
                    **enc, num_return_sequences=args.group_size, do_sample=True,
                    temperature=args.temperature, top_p=0.95, max_new_tokens=args.max_new_tokens,
                    pad_token_id=pad_id, use_cache=True,
                )

            r_len = gen_ids.shape[1] - p_len
            if r_len <= 0:
                continue

            resp_ids = gen_ids[:, p_len:]
            B, G = len(b_rows), args.group_size
            resp_mask = torch.zeros_like(resp_ids, dtype=torch.bool)
            rewards_mat = torch.zeros((B, G), dtype=torch.float32, device=device)
            fa_count = pos_count = 0

            for bi, row in enumerate(b_rows):
                allowed = set(row.get("allowed_cids") or extract_allowed_cids(row["prompt"]))
                supp = set(row.get("supporting_chunk_ids") or [])
                is_u = int(row.get("is_unanswerable", 0))
                for gi in range(G):
                    seq_idx = bi * G + gi
                    toks = resp_ids[seq_idx]
                    ep_pos = (toks == eos_id).nonzero(as_tuple=True)[0]
                    end_pos = int(ep_pos[0].item()) + 1 if len(ep_pos) > 0 else r_len
                    resp_mask[seq_idx, :end_pos] = True
                    txt = tokenizer.decode(toks[:end_pos], skip_special_tokens=True)
                    inf = compute_step14d_staircase_reward(txt, row["gold_answer"], row.get("gold_cid"), is_u, allowed, supp)
                    rewards_mat[bi, gi] = inf["reward"]
                    if is_u == 0:
                        pos_count += 1
                        fa_count += inf["false_abstain"]

            spread = rewards_mat.max(dim=1).values - rewards_mat.min(dim=1).values
            active_groups = spread >= 1e-4
            n_active = int(active_groups.sum().item())
            running_r.append(float(rewards_mat.mean().item()))
            running_skip.append(1.0 - n_active / max(1, B))
            if pos_count > 0:
                running_fa.append(fa_count / pos_count)

            if n_active > 0:
                adv_flat = (rewards_mat - rewards_mat.mean(dim=1, keepdim=True)).view(B * G)
                active_seq_mask = active_groups.unsqueeze(1).expand(B, G).reshape(B * G)
                sel_full = gen_ids[active_seq_mask]
                sel_resp_mask = resp_mask[active_seq_mask]
                sel_adv = adv_flat[active_seq_mask]
                sel_attn = torch.cat([enc["attention_mask"].repeat_interleave(G, dim=0)[active_seq_mask], sel_resp_mask.long()], dim=1)
                sel_resp_ids = sel_full[:, p_len:]

                n_seqs = sel_full.shape[0]
                c_bs = max(1, int(args.logprob_chunk_size))
                kl_chunks: List[float] = []
                for cs in range(0, n_seqs, c_bs):
                    ce = min(n_seqs, cs + c_bs)
                    sub_full, sub_attn = sel_full[cs:ce], sel_attn[cs:ce]
                    sub_resp_ids, sub_mask, sub_adv = sel_resp_ids[cs:ce], sel_resp_mask[cs:ce], sel_adv[cs:ce]
                    sub_weight = (ce - cs) / float(n_seqs)

                    with model.disable_adapter(), torch.no_grad():
                        ref_lp = forward_response_logprobs(model, sub_full, sub_attn, p_len, sub_resp_ids, dtype, device)

                    model.train()
                    pol_lp = forward_response_logprobs(model, sub_full, sub_attn, p_len, sub_resp_ids, dtype, device)

                    ratio = torch.exp(pol_lp - pol_lp.detach())
                    per_tok_kl = (torch.exp(ref_lp - pol_lp) - (ref_lp - pol_lp) - 1.0).clamp(min=0.0, max=20.0)
                    per_tok_loss = -sub_adv.unsqueeze(1) * ratio + args.kl_beta * per_tok_kl
                    m_f = sub_mask.float()
                    seq_loss = (per_tok_loss * m_f).sum(dim=1) / m_f.sum(dim=1).clamp(min=1.0)
                    loss = seq_loss.mean() * (sub_weight / args.grpo_grad_accum)
                    loss.backward()
                    kl_chunks.append(float(((per_tok_kl * m_f).sum() / m_f.sum().clamp(min=1.0)).item()))

                running_kl.append(sum(kl_chunks) / max(1, len(kl_chunks)))
                valid_micro += 1

            accum_counter += 1
            if accum_counter >= args.grpo_grad_accum or (bi_idx + 1 == len(batches)):
                if valid_micro > 0:
                    if valid_micro < args.grpo_grad_accum:
                        sc = args.grpo_grad_accum / valid_micro
                        for p in model.parameters():
                            if p.grad is not None:
                                p.grad.mul_(sc)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                    scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                accum_counter = valid_micro = 0
                global_step += 1

                if global_step % 10 == 0:
                    mr = sum(running_r[-10:]) / max(1, len(running_r[-10:]))
                    mk = sum(running_kl[-10:]) / max(1, len(running_kl[-10:]))
                    ms = sum(running_skip[-10:]) / max(1, len(running_skip[-10:]))
                    mf = sum(running_fa[-10:]) / max(1, len(running_fa[-10:]))
                    print(
                        f"  [Step14D-GRPO {global_step}/{total_opt_steps}] "
                        f"reward={mr:.4f} kl={mk:.4f} skip={ms:.2f} fa={mf:.3f} ({time.time() - t0:.1f}s)",
                        flush=True,
                    )

                if args.grpo_eval_steps > 0 and global_step % args.grpo_eval_steps == 0:
                    vm = evaluate_val()
                    history.append({"step": global_step, **vm})
                    tag = ""
                    if vm["val_reward"] > best_score:
                        best_score, best_step = vm["val_reward"], global_step
                        shutil.rmtree(ckpt_dir, ignore_errors=True)
                        model.save_pretrained(ckpt_dir)
                        tag = " *BEST*"
                    print(f"  [Step14D-GRPO Eval @ {global_step}] {vm}{tag}", flush=True)

    vm = evaluate_val()
    history.append({"step": global_step, **vm})
    if vm["val_reward"] > best_score:
        best_score, best_step = vm["val_reward"], global_step
        shutil.rmtree(ckpt_dir, ignore_errors=True)
        model.save_pretrained(ckpt_dir)
        print(f"  [Step14D-GRPO Eval @ final {global_step}] {vm} *BEST*", flush=True)

    del model, base_model, optimizer, scheduler
    free_gpu()

    print(f"[Step14D-GRPO] Merging best checkpoint (step={best_step}, reward={best_score:.4f})...", flush=True)
    merge_base = AutoModelForCausalLM.from_pretrained(sft_dir, torch_dtype=dtype)
    merged = PeftModel.from_pretrained(merge_base, ckpt_dir).merge_and_unload()
    shutil.rmtree(merged_dir, ignore_errors=True)
    os.makedirs(merged_dir, exist_ok=True)
    merged.save_pretrained(merged_dir, safe_serialization=True)
    tokenizer.save_pretrained(merged_dir)

    finalize_qwen_model_dir(merged_dir, base_cond_cfg, ref_dir=merged_dir)
    del merge_base, merged
    free_gpu()
    return best_step, best_score, history


def build_lplus_m25_eval_bundle(
    eval_b_path: str,
    eval_nat_path: str,
    local_data: str,
    c3_feat_pkl: str,
    ltr_v4_bundle_path: str,
    p2_ruri_dir: str,
    ruri_win_cache_path: str,
    eval_p2_k: int = 10,
    eval_cap_k: int = 6,
) -> Tuple[List[Dict[str, Any]], List[str], List[List[Dict[str, Any]]], Dict[str, Any]]:
    """Build the 1,650-item `L_plus_K10_Cap6` (or `K=7`) Dual-Axis evaluation prompts."""
    with open(c3_feat_pkl, "rb") as f:
        c3 = pickle.load(f)
    with open(ltr_v4_bundle_path, "rb") as f:
        ltr_v4_bundle = pickle.load(f)

    eval_b = [it for it in c3["items"] if it.get("_split") == "eval_b"] if "items" in c3 else [{**it, "_split": "eval_b"} for it in load_jsonl(eval_b_path)]
    eval_a = [it for it in c3["items"] if it.get("_split") == "eval_a"] if "items" in c3 else [{**it, "_split": "eval_a"} for it in load_jsonl(eval_nat_path)]
    all_eval = eval_b + eval_a
    eval_qids = [it["q_id"] for it in all_eval]

    use_k10 = eval_p2_k >= 10
    doc_ruri_pool = c3.get("doc_ruri_pool")
    sigs_by_qid = extract_ltr_v4_routing_signals(
        ltr_v4_bundle, c3["rows_by_qid"], c3["pair_candidates_by_qid"], eval_qids,
        doc_ruri_pool=doc_ruri_pool, with_k10=use_k10,
    )
    del doc_ruri_pool
    free_gpu()

    p2_qs_by_qid: Dict[str, List[str]] = c3.get("p2_queries_by_qid", {})

    def _get_eval_cids(sig: Dict[str, Any]) -> List[int]:
        if use_k10 and "k10" in sig:
            return list(sig["k10"]["base_cids"])
        return list(sig.get("base_cids", []))

    all_needed_cids = sorted({cid for qid in eval_qids for cid in _get_eval_cids(sigs_by_qid.get(qid, {}))})
    store = ChunkStore(os.path.join(local_data, "data", "chunks"), os.path.join(local_data, "index"))
    cmap: Dict[int, Dict[str, Any]] = {int(c["chunk_id"]): c for c in store.get_chunks(all_needed_cids)}
    store.close()
    needed_cids = {cid for cid in all_needed_cids if cid in cmap}

    cache_loaded = False
    if ruri_win_cache_path and os.path.isfile(ruri_win_cache_path):
        print(f"[Step14D-Eval] Checking cached FT-Ruri Win2 scores at {ruri_win_cache_path}...", flush=True)
        with open(ruri_win_cache_path, "rb") as f:
            wc = pickle.load(f)
        win_cache = wc["win_cache"]
        c2w_map = wc["c2w_map"]
        q_to_idx = wc["q_to_idx"]
        ce_lookup = wc["ce_lookup"]
        if needed_cids.issubset(set(c2w_map.keys())):
            cache_loaded = True
            print(f"[Step14D-Eval] Cache covers all {len(needed_cids):,} cids!", flush=True)
        else:
            print(f"[Step14D-Eval] Cache missing K={eval_p2_k} rank 8..10 chunks; scoring full needed set...", flush=True)

    if not cache_loaded:
        win_cache = {}
        u_win_texts: List[str] = []
        w_text_to_idx: Dict[str, int] = {}
        c2w_map = {}
        for cid in sorted(needed_cids):
            spans, win_idxs, win_texts = build_chunk_windows(cmap[cid], win_size=2)
            win_cache[cid] = (spans, win_idxs, win_texts)
            ids_w = []
            for wt in win_texts:
                if wt not in w_text_to_idx:
                    w_text_to_idx[wt] = len(u_win_texts)
                    u_win_texts.append(wt)
                ids_w.append(w_text_to_idx[wt])
            c2w_map[cid] = ids_w

        unique_q_texts: List[str] = []
        q_to_idx = {}
        for it in all_eval:
            for q in [it["question"]] + [x for x in p2_qs_by_qid.get(it["q_id"], []) if x and x != "NONE"]:
                if q not in q_to_idx:
                    q_to_idx[q] = len(unique_q_texts)
                    unique_q_texts.append(q)

        ce_pairs_meta: List[Tuple[int, int]] = []
        seen_ce: Set[Tuple[int, int]] = set()
        for it in all_eval:
            qid, q1 = it["q_id"], it["question"]
            q_idxs = [q_to_idx[q1]] + [q_to_idx[q] for q in p2_qs_by_qid.get(qid, []) if q and q != "NONE" and q in q_to_idx]
            for cid in _get_eval_cids(sigs_by_qid.get(qid, {})):
                if len(win_cache[cid][0]) <= 2:
                    continue
                for wi_g in c2w_map[cid]:
                    for qi in q_idxs:
                        pair = (qi, wi_g)
                        if pair not in seen_ce:
                            seen_ce.add(pair)
                            ce_pairs_meta.append(pair)

        ruri_spec = {**_resolve_ruri_reranker_spec(RERANKER_CONFIGS["ruri"], p2_ruri_dir), "max_length": 512, "batch_size": 256}
        ce_scores = score_reranker_pairs_gpu_fast(
            ruri_spec, [unique_q_texts[qi] for qi, _ in ce_pairs_meta],
            [u_win_texts[wi] for _, wi in ce_pairs_meta], batch_size=1024, num_workers=4, label="Step14D-Eval:Win2",
        )
        ce_lookup = {pair: float(sc) for pair, sc in zip(ce_pairs_meta, ce_scores)}
        free_gpu()
        if ruri_win_cache_path:
            os.makedirs(os.path.dirname(ruri_win_cache_path), exist_ok=True)
            with open(ruri_win_cache_path, "wb") as f:
                pickle.dump(
                    {"win_cache": win_cache, "c2w_map": c2w_map, "q_to_idx": q_to_idx, "ce_lookup": ce_lookup},
                    f, protocol=pickle.HIGHEST_PROTOCOL,
                )

    generic_ban = set(GENERIC_TITLES) | DEFAULT_GENERIC_TITLES
    q1_tok_cache: Dict[str, Set[str]] = {}
    q_diff_toks_by_qid: Dict[str, Set[str]] = {}
    for it in all_eval:
        qid, q1 = it["q_id"], it["question"]
        if q1 not in q1_tok_cache:
            q1_tok_cache[q1] = set(_sudachi_tok(q1))
        q2_toks: Set[str] = set()
        for q2 in p2_qs_by_qid.get(qid, []):
            if q2 and q2 != "NONE":
                q2_toks.update(_sudachi_tok(q2))
        q_diff_toks_by_qid[qid] = {t for t in (q2_toks - q1_tok_cache[q1]) if t not in generic_ban and (len(t) >= 3 or not t.isdigit())}

    prompts: List[str] = []
    ctxs_list: List[List[Dict[str, Any]]] = []
    orig_chars = pruned_chars = kept_chunks_tot = 0

    for it in all_eval:
        qid, q1 = it["q_id"], it["question"]
        sig = sigs_by_qid.get(qid, {})
        if use_k10 and "k10" in sig:
            sub = sig["k10"]
            base_cids = list(sub["base_cids"])
            bp, b_part = sub["best_prim"], sub["best_partner"]
            sh_on = decide_struct_bridge_gate({**sig, **sub}, q1, cmap, q_diff_toks_by_qid.get(qid, set()), pair_prob_thresh=0.40)
            cap_max_k = eval_cap_k if (sig.get("pass2_active") and eval_cap_k > 0) else 99
        else:
            base_cids = list(sig.get("base_cids", []))
            bp, b_part = sig.get("best_prim"), sig.get("best_partner")
            sh_on = decide_struct_bridge_gate(sig, q1, cmap, q_diff_toks_by_qid.get(qid, set()), pair_prob_thresh=0.40)
            cap_max_k = 99
        p2_on = bool(sig.get("pass2_active"))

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

        qi1 = q_to_idx[q1]
        qi2s = [q_to_idx[q] for q in p2_qs_by_qid.get(qid, []) if q and q != "NONE" and q in q_to_idx]
        titles_by_cid = {c: clean_title(cmap[c].get("title", "")) for c in ordered_cids if c in cmap}
        q_diff_t = q_diff_toks_by_qid.get(qid, set())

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
                    c_best_ce = float(q1_sc.max()) if len(q1_sc) else 0.0
                    for qs_arr in q2_sc_l:
                        if len(qs_arr):
                            c_best_ce = max(c_best_ce, float(qs_arr.max()))
                    max_ce_by_cid[int(cid)] = c_best_ce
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

        for cid in sig.get("base_cids", []):
            co = cmap.get(cid)
            if co:
                orig_chars += len(str(co["text"]))
        pruned_chars += sum(len(str(cc["text"])) for cc in ctxs_v)
        kept_chunks_tot += len(ctxs_v)
        prompts.append(format_prompt_variant(q1, ctxs_v, "p3_footer_sandwich"))
        ctxs_list.append(ctxs_v)

    bundle_meta = {
        "n_eval": len(all_eval),
        "eval_p2_k": eval_p2_k,
        "eval_cap_k": eval_cap_k,
        "char_ratio": round(pruned_chars / max(1, orig_chars), 4),
        "avg_k": round(kept_chunks_tot / max(1, len(all_eval)), 2),
    }
    return all_eval, prompts, ctxs_list, bundle_meta


def evaluate_models_lplus_m25(
    models: Sequence[Tuple[str, str]],
    eval_items: Sequence[Dict[str, Any]],
    prompts: Sequence[str],
    ctxs_list: Sequence[List[Dict[str, Any]]],
    baseline_name: str = "Baseline_FooterFull_Lplus",
) -> Dict[str, Any]:
    """Evaluate candidate models via vLLM on the exact 1,650-item `L_plus_m25` bundle."""
    n_b = sum(1 for it in eval_items if it.get("_split") == "eval_b")
    items_b = list(eval_items[:n_b])
    items_a = list(eval_items[n_b:])

    results: Dict[str, Any] = {}
    outs_by_model: Dict[str, Tuple[List[str], List[str]]] = {}

    for mname, mdir in models:
        if not os.path.isdir(mdir):
            print(f"[Step14D-Eval] Skip missing model {mname}: {mdir}", flush=True)
            continue
        raw_preds = generate_answerer_outputs_v2(
            mdir, None, list(prompts), list(ctxs_list),
            dtype_str="bfloat16", max_new_tokens=128, gpu_memory_utilization=0.55,
        )
        b_outs, a_outs = raw_preds[:n_b], raw_preds[n_b:]
        sb = score_axis_predictions(items_b, b_outs, group_key="q_type")
        sa = score_axis_predictions(items_a, a_outs, group_key="synthesis_source")
        rep = summarize_dual_metrics(sa, sb)
        rep["axis_a_by_source"] = sa
        rep["axis_b_by_type"] = sb
        results[mname] = rep
        outs_by_model[mname] = (b_outs, a_outs)
        print(
            f"  [Eval {mname:26s}] joint={rep['dual_joint']:.4f} em={rep['dual_em']:.4f} cid={rep['dual_prim_cid']:.4f} | "
            f"AxA={rep['ax_a_em']:.3f}/{rep['ax_a_cid']:.3f} | "
            f"bs={rep['ax_b_bs_em']:.3f}/{rep['ax_b_bs_cid']:.3f} | "
            f"cd={rep['ax_b_cmp_cd_em']:.3f}/{rep['ax_b_cmp_cd_cid']:.3f} | "
            f"br_rel={sb.get('bridge_relational', {}).get('em', 0):.3f}/{sb.get('bridge_relational', {}).get('prim_cid', 0):.3f}",
            flush=True,
        )

    if baseline_name in outs_by_model:
        base_b, base_a = outs_by_model[baseline_name]
        for mname, (b_outs, a_outs) in outs_by_model.items():
            if mname != baseline_name:
                results[mname]["flips_vs_lplus_base_b"] = compute_flip_counts(items_b, base_b, b_outs, group_key="q_type")
                results[mname]["flips_vs_lplus_base_a"] = compute_flip_counts(items_a, base_a, a_outs, group_key="synthesis_source")
    return results


def run_self_test() -> None:
    p = '[chunk_id=10] A\nB\n[/chunk_id=10]'
    r_best = compute_step14d_staircase_reward('{"answer":"東京","chunk_id":10}', "東京", 10, 0, {10, 20}, {10, 20})
    r_supp = compute_step14d_staircase_reward('{"answer":"東京","chunk_id":20}', "東京", 10, 0, {10, 20}, {10, 20})
    r_wcid = compute_step14d_staircase_reward('{"answer":"東京","chunk_id":30}', "東京", 10, 0, {10, 20, 30}, {10, 20})
    r_pcid = compute_step14d_staircase_reward('{"answer":"大阪","chunk_id":10}', "東京", 10, 0, {10, 20}, {10, 20})
    r_fa = compute_step14d_staircase_reward('{"answer":"資料からは特定できません","chunk_id":null}', "東京", 10, 0, {10, 20}, {10, 20})
    r_ta = compute_step14d_staircase_reward('{"answer":"資料からは特定できません","chunk_id":null}', "資料からは特定できません", None, 1, {10, 20}, set())
    assert r_best["reward"] == 1.00
    assert r_supp["reward"] == 0.55
    assert r_wcid["reward"] == 0.25
    assert 0.07 < r_pcid["reward"] < 0.21
    assert r_fa["reward"] == -0.45
    assert r_ta["reward"] == 0.85

    up = upsample_hard_grpo_rows([
        {"q_id": "1", "q_type": "bridge_strict", "prompt": p},
        {"q_id": "2", "q_type": "comparison_cross_date", "prompt": p},
        {"q_id": "3", "q_type": "comparison_cross_date", "prompt": p},
        {"q_id": "4", "q_type": "single_hop", "prompt": p},
    ])
    cnt = Counter(r["q_type"] for r in up)
    assert cnt["bridge_strict"] == 2 and cnt["comparison_cross_date"] == 3 and cnt["single_hop"] == 1

    # Verify Critical-Token SFT weights (syntax < answer < cid_suffix)
    class _MockTok:
        eos_token = "<eos>"
        def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False):
            return msgs[0]["content"] + "=>"
        def __call__(self, txt, add_special_tokens=False, truncation=False, max_length=2560):
            return {"input_ids": [ord(ch) for ch in txt[:max_length]]}

    tgt = '{"answer":"東京駅","chunk_id":10}'
    ex_w = build_critical_weighted_example(_MockTok(), p, tgt, syntax_w=0.35, answer_w=2.0, cid_prefix_w=1.5, cid_suffix_w=4.5)
    assert ex_w is not None
    p_len = len(p + "=>")
    resp_w = ex_w["loss_weights"][p_len:-1]
    assert abs(resp_w[0] - 0.35) < 1e-6  # '{' syntax token
    a_idx = tgt.index("東京駅")
    assert all(abs(resp_w[a_idx + k] - 2.0) < 1e-6 for k in range(3))
    c_idx = tgt.index("10")
    assert all(resp_w[c_idx + k] >= 1.5 for k in range(2)) and resp_w[c_idx + 1] == 4.5
    print("STEP14D_2_TRAIN_LPLUS_SFT_GRPO_SELF_TEST_PASSED", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 14D Step 2: Adaptation SFT + Staircase GRPO + WiSE-FT Soup")
    parser.add_argument(
        "--init_model_dir",
        default="/content/drive/MyDrive/llm2026-final/Productions20261118/Phase7_Next_Steps/step14_full_footer_answerer_out/FooterFull_Seed42/merged",
    )
    parser.add_argument(
        "--data_dir",
        default="/content/drive/MyDrive/llm2026-final/Productions20261118/Phase7_Next_Steps/step14d_lplus_data",
    )
    parser.add_argument(
        "--out_dir",
        default="/content/drive/MyDrive/llm2026-final/Productions20261118/Phase7_Next_Steps/step14d_out",
    )
    parser.add_argument(
        "--eval_b",
        default="/content/drive/MyDrive/llm2026-final/Productions20261118/Phase4_train_p3_q2_grpo/Phase4_train_p3_q2_grpo/rag_eval_1200.jsonl",
    )
    parser.add_argument("--eval_nat", default="")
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
    # SFT params
    parser.add_argument("--sft_epochs", type=int, default=1)
    parser.add_argument("--sft_batch_size", type=int, default=4)
    parser.add_argument("--sft_grad_accum", type=int, default=4)
    parser.add_argument("--sft_lr", type=float, default=5e-5)
    parser.add_argument("--sft_max_len", type=int, default=3584)
    parser.add_argument("--syntax_weight", type=float, default=0.35)
    parser.add_argument("--answer_weight", type=float, default=2.0)
    parser.add_argument("--error_upsample_factor", type=int, default=2)
    # GRPO params
    parser.add_argument("--grpo_epochs", type=int, default=1)
    parser.add_argument("--grpo_micro_batch", type=int, default=4)
    parser.add_argument("--grpo_grad_accum", type=int, default=4)
    parser.add_argument("--group_size", type=int, default=6)
    parser.add_argument("--logprob_chunk_size", type=int, default=4)
    parser.add_argument("--grpo_lr", type=float, default=8e-6)
    parser.add_argument("--kl_beta", type=float, default=0.025)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--grpo_max_prompt_len", type=int, default=3584)
    parser.add_argument("--max_new_tokens", type=int, default=72)
    parser.add_argument("--grpo_eval_steps", type=int, default=45)
    parser.add_argument("--lora_r", type=int, default=16)
    parser.add_argument("--lora_alpha", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip_sft", action="store_true")
    parser.add_argument("--skip_grpo", action="store_true")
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

    sft_ckpt_dir = os.path.join(args.out_dir, "_best_adapt_sft_adapter")
    sft_merged_dir = os.path.join(args.out_dir, "AdaptSFT", "merged")
    grpo_ckpt_dir = os.path.join(args.out_dir, "_best_adapt_grpo_adapter")
    grpo_merged_dir = os.path.join(args.out_dir, "AdaptGRPO", "merged")

    base_cond_cfg = fetch_base_qwen_config()
    if (args.skip_sft or args.eval_only) and os.path.isfile(os.path.join(sft_merged_dir, "model.safetensors")):
        print(f"[Step14D-SFT] Reusing existing {sft_merged_dir}", flush=True)
        sft_best_step, sft_best_vl, sft_hist = -1, -1.0, []
    else:
        sft_train_raw = load_jsonl(os.path.join(args.data_dir, "step14d_sft_train.jsonl"))
        sft_train_rows, _ = mine_error_driven_sft_rows(
            args.init_model_dir, sft_train_raw,
            os.path.join(args.out_dir, "error_driven_sft_cache.json"),
            upsample_factor=args.error_upsample_factor,
        )
        sft_val_rows = load_jsonl(os.path.join(args.data_dir, "step14d_sft_val.jsonl"))
        sft_best_step, sft_best_vl, sft_hist, base_cond_cfg = _train_adapt_sft(
            args, sft_train_rows, sft_val_rows, sft_ckpt_dir, sft_merged_dir,
        )

    if (args.skip_grpo or args.eval_only) and os.path.isfile(os.path.join(grpo_merged_dir, "model.safetensors")):
        print(f"[Step14D-GRPO] Reusing existing {grpo_merged_dir}", flush=True)
        grpo_best_step, grpo_best_score, grpo_hist = -1, -1.0, []
    else:
        grpo_tr_raw = load_jsonl(os.path.join(args.data_dir, "step14d_grpo_train.jsonl"))
        grpo_va_rows = load_jsonl(os.path.join(args.data_dir, "step14d_grpo_val.jsonl"))
        grpo_tr_rows = upsample_hard_grpo_rows(grpo_tr_raw, seed=args.seed)
        print(f"[Step14D-GRPO] Train={len(grpo_tr_rows):,} (upsampled from {len(grpo_tr_raw):,}), Val={len(grpo_va_rows):,}", flush=True)
        grpo_best_step, grpo_best_score, grpo_hist = _train_staircase_grpo(
            args, sft_merged_dir, grpo_tr_rows, grpo_va_rows, grpo_ckpt_dir, grpo_merged_dir, base_cond_cfg,
        )

    soup_specs = [
        (0.70, grpo_merged_dir, sft_merged_dir, "Soup_14D_GRPO70_SFT30"),
        (0.50, grpo_merged_dir, sft_merged_dir, "Soup_14D_GRPO50_SFT50"),
        (0.30, grpo_merged_dir, sft_merged_dir, "Soup_14D_GRPO30_SFT70"),
        (0.50, grpo_merged_dir, args.init_model_dir, "Soup_14D_GRPO50_Full50"),
    ]
    soup_dirs: Dict[str, str] = {}
    for alpha_new, new_d, old_d, sname in soup_specs:
        out_s = os.path.join(args.out_dir, sname)
        soup_dirs[sname] = out_s
        if not (args.eval_only and os.path.isfile(os.path.join(out_s, "model.safetensors"))):
            build_wise_ft_soup_ans(new_d, old_d, None, out_s, alpha_new, base_cond_cfg)

    ensure_local_bm25_and_chunks(args.local_data, download_if_missing=not args.no_download)
    eval_nat_path = args.eval_nat or resolve_existing_path([
        "/content/drive/MyDrive/llm2026-final/Productions20261118/Phase7_Next_Steps/features_natural_core/natural_qa_matched_v1/eval_natural_core.jsonl",
        "/content/drive/MyDrive/llm2026-final/Productions20261118/Phase7_Next_Steps/natural_qa_matched_v1/eval_natural_core.jsonl",
    ])
    win_cache_path = args.ruri_win_cache or os.path.join(args.out_dir, f"ft_ruri_win2_k{args.eval_p2_k}_scores_1650.pkl")
    if args.eval_p2_k == 7 and not args.ruri_win_cache:
        win_cache_path = resolve_existing_path([
            "/content/drive/MyDrive/llm2026-final/Productions20261118/Phase7_Next_Steps/pilot_step14c_window_pruning_out/ft_ruri_win2_scores_1650.pkl",
            win_cache_path,
        ])

    eval_items, lplus_prompts, lplus_ctxs, bundle_meta = build_lplus_m25_eval_bundle(
        args.eval_b, eval_nat_path, args.local_data, args.c3_feat_pkl,
        args.ltr_v4_bundle, args.p2_ruri_dir, win_cache_path,
        eval_p2_k=args.eval_p2_k, eval_cap_k=args.eval_cap_k,
    )
    print(f"[Step14D-Eval] L_plus_m25 bundle ready: {bundle_meta}", flush=True)

    models_to_eval: List[Tuple[str, str]] = [
        ("Baseline_FooterFull_Lplus", args.init_model_dir),
        ("AdaptSFT_Lplus", sft_merged_dir),
        ("AdaptGRPO_Lplus", grpo_merged_dir),
    ] + [(sname, soup_dirs[sname]) for _, _, _, sname in soup_specs]

    eval_rep = evaluate_models_lplus_m25(models_to_eval, eval_items, lplus_prompts, lplus_ctxs)
    ranked = sorted(eval_rep.items(), key=lambda kv: kv[1].get("dual_joint", 0.0), reverse=True)
    best_name = ranked[0][0] if ranked else ""
    dir_lookup = dict(models_to_eval)

    summary = {
        "init_model_dir": args.init_model_dir,
        "sft_best_step": sft_best_step,
        "sft_best_val_loss": round(float(sft_best_vl), 5),
        "sft_history": sft_hist,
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
    out_summary = os.path.join(args.out_dir, "step14d_summary.json")
    with open(out_summary, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"[Step14D] Best={best_name} (dual_joint={summary['best_dual_joint']:.4f}) -> {out_summary}", flush=True)


if __name__ == "__main__":
    main()
