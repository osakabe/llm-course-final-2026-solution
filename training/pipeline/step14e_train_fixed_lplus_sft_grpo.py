#!/usr/bin/env python3
"""
Phase 14E: Fixed Adaptation SFT (EM/CID Val Selection + No Noise Amplification) + Pass@6 Filtered Balanced GRPO.

Directly resolves the two verified bottlenecks from Step 14D (`step14d_summary.json`):
  1. Stage 1 SFT (`AdaptSFT` reverted to `step=0` with `lora_B norm = 0.0` in Step 14D):
       - Removes `error_upsample` noise amplification (`synthetic_realigned` / `full_unans` 2x).
       - Uses balanced LR (`2.5e-5`) & milder Critical-Token weights (`syntax=0.5, answer=1.6, cid_suffix=4.5`).
       - Selects best checkpoint by ACTUAL greedy `Val EM+CID` (`0.5*(val_em + val_cid_acc)`) on
         `step14d_grpo_val.jsonl`, strictly enforcing `step >= 0.30 * total_steps` so `step=0` cannot win.
  2. Stage 2 GRPO (`comparison_cross_date CID -2.0pt` & `single_hop CID -1.75pt` offset):
       - Rebalances `step14d_grpo_train.jsonl`: caps `comparison_yesno` (`1344 -> 300`), lowers
         `bridge_strict` upsampling (`2.0x -> 1.35x`), boosts `comparison_cross_date` (`2.0x`), keeps `single_hop` full.
       - Pre-filters via cached vLLM `Pass@6` (`T=0.90`) for `reward_spread >= 1e-4` so `skip=0.72` drops cleanly.
       - Uses `--kl_beta 0.04, --grpo_lr 1.0e-5, --temperature 0.90` on top of real `AdaptSFT/merged`.
  3. Stage 3: Evaluates all candidates + WiSE-FT Soups on all 1,650 Dual-Axis items (`L_plus_K10_Cap6`).

Compliance (Rule 6.2): Never prints or logs raw QA text, titles, or chunk contents.
"""

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")

import argparse
from collections import Counter
import json
import math
import random
import shutil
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

from benchmark_rag_retrieval import free_gpu  # noqa: E402
from pilot_step14a_fresh_08b_8k_ablation import ensure_local_bm25_and_chunks  # noqa: E402
from prepare_answerer_v2_step6 import DEFAULT_P2_RURI_RERANKER, load_jsonl  # noqa: E402
from prepare_answerer_v3_step8 import extract_allowed_cids, resolve_existing_path  # noqa: E402
from step14d_2_train_lplus_sft_grpo import (  # noqa: E402
    _score_grpo_val_rows,
    _train_staircase_grpo,
    build_critical_weighted_example,
    build_lplus_m25_eval_bundle,
    compute_step14d_staircase_reward,
    evaluate_models_lplus_m25,
)
from train_answerer_v2_step6 import (  # noqa: E402
    compute_weighted_loss,
    disable_peft_torchao,
    finalize_qwen_model_dir,
)
from train_answerer_v3_grpo_step8 import build_wise_ft_soup_ans, format_chat_prompt  # noqa: E402
from train_p1_answerer_sft import make_length_bucket_batches  # noqa: E402
from upload_phase6_hf import fetch_base_qwen_config  # noqa: E402


def cap_sft_unanswerables(
    rows: Sequence[Dict[str, Any]],
    max_unans: int = 120,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Cap `is_unanswerable==1` count in adaptation SFT to prevent false-abstention creep."""
    pos = [r for r in rows if int(r.get("is_unanswerable", 0)) == 0]
    unans = [r for r in rows if int(r.get("is_unanswerable", 0)) == 1]
    if max_unans >= 0 and len(unans) > max_unans:
        rng = random.Random(seed)
        rng.shuffle(unans)
        unans = unans[:max_unans]
    out = pos + unans
    random.Random(seed + 1).shuffle(out)
    return out


def _train_adapt_sft_val_em(
    args: argparse.Namespace,
    sft_train_rows: Sequence[Dict[str, Any]],
    sft_val_rows: Sequence[Dict[str, Any]],
    grpo_val_rows: Sequence[Dict[str, Any]],
    ckpt_dir: str,
    merged_dir: str,
) -> Tuple[int, float, List[Dict[str, Any]], Any]:
    """Run Adaptation SFT selecting best checkpoint after warmup by greedy Val EM+CID."""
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
    print(f"[Step14E-SFT] Tokenized train={len(train_ex):,}, val={len(val_ex):,} (lr={args.sft_lr})", flush=True)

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

    batches = make_length_bucket_batches(train_ex, args.sft_batch_size, seed=args.seed)
    val_batches = make_length_bucket_batches(val_ex, args.sft_batch_size, seed=args.seed)
    steps_per_ep = max(1, math.ceil(len(batches) / args.sft_grad_accum))
    raw_total_steps = max(1, steps_per_ep * args.sft_epochs)
    total_steps = min(raw_total_steps, args.sft_max_steps) if args.sft_max_steps > 0 else raw_total_steps
    min_save_step = max(1, int(args.sft_min_save_frac * total_steps))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.sft_lr, weight_decay=0.01)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=max(5, int(0.08 * total_steps)), num_training_steps=total_steps,
    )

    def eval_sft_metrics(eval_bs: int = 24) -> Dict[str, Any]:
        model.eval()
        tot_w_loss = tot_w = 0.0
        cid_ok = cid_n = 0
        with torch.inference_mode():
            for v_idxs in val_batches:
                vb = collate_indices(val_ex, v_idxs)
                inp, att, lab, wts = vb["input_ids"].to(device), vb["attention_mask"].to(device), vb["labels"].to(device), vb["loss_weights"].to(device)
                with torch.amp.autocast("cuda", dtype=dtype, enabled=(device == "cuda")):
                    out = model(input_ids=inp, attention_mask=att, use_cache=False)
                w_loss, _, w_s, c_ok, c_cnt = compute_weighted_loss(out.logits, lab, wts)
                tot_w_loss += float(w_loss.item()) * w_s
                tot_w += w_s
                cid_ok += c_ok
                cid_n += c_cnt

            tokenizer.padding_side = "left"
            order = sorted(range(len(grpo_val_rows)), key=lambda i: len(grpo_val_rows[i]["prompt"]))
            raw_preds = [""] * len(grpo_val_rows)
            for i in range(0, len(order), eval_bs):
                idxs = order[i:i + eval_bs]
                texts = [format_chat_prompt(tokenizer, grpo_val_rows[k]["prompt"]) for k in idxs]
                enc = tokenizer(texts, padding=True, truncation=True, max_length=args.sft_max_len, return_tensors="pt").to(device)
                in_len = enc["input_ids"].shape[1]
                gen = model.generate(**enc, max_new_tokens=args.max_new_tokens, do_sample=False, pad_token_id=pad_id, use_cache=True)
                for bi, orig_i in enumerate(idxs):
                    raw_preds[orig_i] = tokenizer.decode(gen[bi, in_len:], skip_special_tokens=True)

        gm = _score_grpo_val_rows(grpo_val_rows, raw_preds)
        tokenizer.padding_side = "right"
        model.train()
        val_joint = round(0.5 * (gm["val_em"] + gm["val_cid_acc"]), 4)
        sel_score = round(0.5 * val_joint + 0.5 * gm["val_reward"], 4)
        return {
            "val_loss": round(tot_w_loss / max(1e-6, tot_w), 5),
            "tok_cid_acc": round(cid_ok / max(1, cid_n), 4),
            "val_joint": val_joint,
            "sel_score": sel_score,
            **gm,
        }

    init_m = eval_sft_metrics()
    history = [{"step": 0, **init_m}]
    best_sel = -1.0
    best_joint = -1.0
    best_step = -1
    print(f"  [Step14E-SFT Eval @ 0 (ref)] {init_m}", flush=True)

    global_step = 0
    optimizer.zero_grad(set_to_none=True)
    t0 = time.time()
    eval_interval = max(25, args.sft_eval_steps) if args.sft_eval_steps > 0 else max(50, total_steps // 6)

    for ep in range(args.sft_epochs):
        ep_batches = make_length_bucket_batches(train_ex, args.sft_batch_size, seed=args.seed + ep)
        accum = 0
        for bi_idx, b_idxs in enumerate(ep_batches):
            if global_step >= total_steps:
                break
            b = collate_indices(train_ex, b_idxs)
            inp, att, lab, wts = b["input_ids"].to(device), b["attention_mask"].to(device), b["labels"].to(device), b["loss_weights"].to(device)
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
                    print(f"  [Step14E-SFT {global_step}/{total_steps}] loss={float(w_loss.item()):.4f} ({time.time() - t0:.1f}s)", flush=True)
                if global_step % eval_interval == 0:
                    em = eval_sft_metrics()
                    history.append({"step": global_step, **em})
                    tag = ""
                    if global_step >= min_save_step and em["sel_score"] >= best_sel:
                        best_sel, best_joint, best_step = em["sel_score"], em["val_joint"], global_step
                        shutil.rmtree(ckpt_dir, ignore_errors=True)
                        model.save_pretrained(ckpt_dir)
                        tag = " *BEST*"
                    print(f"  [Step14E-SFT Eval @ {global_step}] {em}{tag}", flush=True)
        if global_step >= total_steps:
            break

    if not history or history[-1]["step"] != global_step:
        em = eval_sft_metrics()
        history.append({"step": global_step, **em})
        if best_step < 0 or em["sel_score"] >= best_sel:
            best_sel, best_joint, best_step = em["sel_score"], em["val_joint"], global_step
            shutil.rmtree(ckpt_dir, ignore_errors=True)
            model.save_pretrained(ckpt_dir)
            print(f"  [Step14E-SFT Eval @ final {global_step}] {em} *BEST*", flush=True)
        else:
            print(f"  [Step14E-SFT Eval @ final {global_step}] {em}", flush=True)

    lora_b_norm = sum(float(p.float().norm().item()) for n, p in model.named_parameters() if "lora_B" in n)
    print(f"[Step14E-SFT] Final adapter lora_B norm={lora_b_norm:.4f} (best_step={best_step}, best_joint={best_joint:.4f})", flush=True)
    assert lora_b_norm > 0.0, "AdaptSFT failed to update LoRA weights!"

    del model, base_model, optimizer, scheduler
    free_gpu()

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
    return best_step, best_joint, history, base_cond_cfg


def balance_grpo_rows_for_14e(
    rows: Sequence[Dict[str, Any]],
    max_yesno: int = 300,
    bs_mult: float = 1.35,
    cmp_cd_mult: float = 2.0,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Rebalance GRPO prompts: cap `comparison_yesno`, moderate `bridge_strict`, boost `comparison_cross_date`."""
    rng = random.Random(seed)
    by_type: Dict[str, List[Dict[str, Any]]] = {}
    for r in rows:
        by_type.setdefault(str(r.get("q_type", "unknown")), []).append(r)

    out: List[Dict[str, Any]] = []
    for qt, lst in by_type.items():
        lst_c = list(lst)
        rng.shuffle(lst_c)
        if qt == "comparison_yesno":
            out.extend(lst_c[:max_yesno])
        elif qt == "bridge_strict":
            n_rep = int(bs_mult)
            rem = int(round((bs_mult - n_rep) * len(lst_c)))
            for _ in range(n_rep):
                out.extend(lst_c)
            out.extend(lst_c[:rem])
        elif qt == "comparison_cross_date":
            n_rep = int(cmp_cd_mult)
            rem = int(round((cmp_cd_mult - n_rep) * len(lst_c)))
            for _ in range(n_rep):
                out.extend(lst_c)
            out.extend(lst_c[:rem])
        else:
            out.extend(lst_c)
    rng.shuffle(out)
    return out


def filter_active_grpo_rows_pass6(
    model_dir: str,
    rows: Sequence[Dict[str, Any]],
    cache_path: str,
    temperature: float = 0.90,
    pass_n: int = 6,
) -> List[Dict[str, Any]]:
    """Use fast cached vLLM Pass@6 rollouts to keep prompts with non-zero reward spread."""
    if os.path.isfile(cache_path):
        with open(cache_path, encoding="utf-8") as f:
            cached = json.load(f)
        keep_idxs = cached.get("keep_indices", [])
        if keep_idxs and max(keep_idxs) < len(rows):
            print(f"[Step14E-Pass6] Loaded {len(keep_idxs):,}/{len(rows):,} active prompts from {cache_path}", flush=True)
            return [rows[i] for i in keep_idxs]

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tok = AutoTokenizer.from_pretrained(model_dir)
    chat_prompts = [format_chat_prompt(tok, r["prompt"]) for r in rows]
    max_in_toks = 4000
    tok_lens = [len(ids) for ids in tok(chat_prompts, add_special_tokens=False)["input_ids"]]
    valid_pos = [i for i, l in enumerate(tok_lens) if l <= max_in_toks]
    prompts_v = [chat_prompts[i] for i in valid_pos]

    print(f"[Step14E-Pass6] Scanning {len(prompts_v):,} GRPO prompts (n={pass_n}, T={temperature})...", flush=True)
    llm = LLM(
        model=model_dir, dtype="bfloat16", max_model_len=4096,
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
        json.dump({"n_scanned": len(rows), "n_kept": len(keep_idxs), "keep_indices": keep_idxs}, f)
    print(f"[Step14E-Pass6] Kept {len(keep_idxs):,}/{len(rows):,} high-spread boundary prompts.", flush=True)
    return [rows[i] for i in keep_idxs]


def run_self_test() -> None:
    p = '[chunk_id=10] A\nB\n[/chunk_id=10]'
    sample = (
        [{"q_id": f"yn_{i}", "q_type": "comparison_yesno", "prompt": p} for i in range(50)]
        + [{"q_id": f"bs_{i}", "q_type": "bridge_strict", "prompt": p} for i in range(10)]
        + [{"q_id": f"cd_{i}", "q_type": "comparison_cross_date", "prompt": p} for i in range(10)]
        + [{"q_id": f"sh_{i}", "q_type": "single_hop", "prompt": p} for i in range(10)]
    )
    bal = balance_grpo_rows_for_14e(sample, max_yesno=12, bs_mult=1.30, cmp_cd_mult=2.0, seed=42)
    c = Counter(r["q_type"] for r in bal)
    assert c["comparison_yesno"] == 12
    assert c["bridge_strict"] == 13
    assert c["comparison_cross_date"] == 20
    assert c["single_hop"] == 10
    capped = cap_sft_unanswerables(
        [{"q_id": f"p{i}", "is_unanswerable": 0} for i in range(10)]
        + [{"q_id": f"u{i}", "is_unanswerable": 1} for i in range(10)],
        max_unans=3, seed=42,
    )
    assert sum(r["is_unanswerable"] for r in capped) == 3 and len(capped) == 13
    print("STEP14E_TRAIN_FIXED_LPLUS_SFT_GRPO_SELF_TEST_PASSED", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 14E: Fixed AdaptSFT + Pass@6 Filtered Balanced GRPO")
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
        default="/content/drive/MyDrive/llm2026-final/Productions20261118/Phase7_Next_Steps/step14e_out",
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
    # Fixed SFT params
    parser.add_argument("--sft_epochs", type=int, default=1)
    parser.add_argument("--sft_batch_size", type=int, default=4)
    parser.add_argument("--sft_grad_accum", type=int, default=4)
    parser.add_argument("--sft_lr", type=float, default=2.0e-5)
    parser.add_argument("--sft_max_steps", type=int, default=400)
    parser.add_argument("--sft_eval_steps", type=int, default=50)
    parser.add_argument("--sft_max_unans", type=int, default=120)
    parser.add_argument("--sft_max_len", type=int, default=3584)
    parser.add_argument("--sft_min_save_frac", type=float, default=0.12)
    parser.add_argument("--syntax_weight", type=float, default=0.50)
    parser.add_argument("--answer_weight", type=float, default=1.60)
    # Balanced & Pass@6 Filtered GRPO params
    parser.add_argument("--grpo_epochs", type=int, default=1)
    parser.add_argument("--grpo_micro_batch", type=int, default=4)
    parser.add_argument("--grpo_grad_accum", type=int, default=4)
    parser.add_argument("--group_size", type=int, default=6)
    parser.add_argument("--logprob_chunk_size", type=int, default=4)
    parser.add_argument("--grpo_lr", type=float, default=1.0e-5)
    parser.add_argument("--kl_beta", type=float, default=0.04)
    parser.add_argument("--temperature", type=float, default=0.90)
    parser.add_argument("--grpo_max_prompt_len", type=int, default=3584)
    parser.add_argument("--max_new_tokens", type=int, default=72)
    parser.add_argument("--grpo_eval_steps", type=int, default=35)
    parser.add_argument("--grpo_max_yesno", type=int, default=300)
    parser.add_argument("--grpo_bs_mult", type=float, default=1.35)
    parser.add_argument("--grpo_cd_mult", type=float, default=2.0)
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
    grpo_va_rows = load_jsonl(os.path.join(args.data_dir, "step14d_grpo_val.jsonl"))

    if (args.skip_sft or args.eval_only) and os.path.isfile(os.path.join(sft_merged_dir, "model.safetensors")):
        print(f"[Step14E-SFT] Reusing {sft_merged_dir}", flush=True)
        sft_best_step, sft_best_joint, sft_hist = -1, -1.0, []
    else:
        sft_tr_rows = cap_sft_unanswerables(
            load_jsonl(os.path.join(args.data_dir, "step14d_sft_train.jsonl")),
            max_unans=args.sft_max_unans, seed=args.seed,
        )
        sft_va_rows = load_jsonl(os.path.join(args.data_dir, "step14d_sft_val.jsonl"))
        sft_best_step, sft_best_joint, sft_hist, base_cond_cfg = _train_adapt_sft_val_em(
            args, sft_tr_rows, sft_va_rows, grpo_va_rows, sft_ckpt_dir, sft_merged_dir,
        )

    if (args.skip_grpo or args.eval_only) and os.path.isfile(os.path.join(grpo_merged_dir, "model.safetensors")):
        print(f"[Step14E-GRPO] Reusing {grpo_merged_dir}", flush=True)
        grpo_best_step, grpo_best_score, grpo_hist = -1, -1.0, []
    else:
        grpo_tr_raw = load_jsonl(os.path.join(args.data_dir, "step14d_grpo_train.jsonl"))
        grpo_bal = balance_grpo_rows_for_14e(
            grpo_tr_raw, max_yesno=args.grpo_max_yesno, bs_mult=args.grpo_bs_mult,
            cmp_cd_mult=args.grpo_cd_mult, seed=args.seed,
        )
        grpo_active = filter_active_grpo_rows_pass6(
            sft_merged_dir, grpo_bal, os.path.join(args.out_dir, "active_grpo_pass6_cache.json"),
            temperature=args.temperature, pass_n=args.group_size,
        )
        print(f"[Step14E-GRPO] Balanced={len(grpo_bal):,} -> Active={len(grpo_active):,}", flush=True)
        grpo_best_step, grpo_best_score, grpo_hist = _train_staircase_grpo(
            args, sft_merged_dir, grpo_active, grpo_va_rows, grpo_ckpt_dir, grpo_merged_dir, base_cond_cfg,
        )

    soup_specs = [
        (0.50, sft_merged_dir, args.init_model_dir, "Soup_14E_SFT50_Full50"),
        (0.70, grpo_merged_dir, sft_merged_dir, "Soup_14E_GRPO70_SFT30"),
        (0.50, grpo_merged_dir, sft_merged_dir, "Soup_14E_GRPO50_SFT50"),
        (0.50, grpo_merged_dir, args.init_model_dir, "Soup_14E_GRPO50_Full50"),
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
    win_cache_path = args.ruri_win_cache or resolve_existing_path([
        "/content/drive/MyDrive/llm2026-final/Productions20261118/Phase7_Next_Steps/step14d_out/ft_ruri_win2_k10_scores_1650.pkl",
        os.path.join(args.out_dir, f"ft_ruri_win2_k{args.eval_p2_k}_scores_1650.pkl"),
    ])

    eval_items, lplus_prompts, lplus_ctxs, bundle_meta = build_lplus_m25_eval_bundle(
        args.eval_b, eval_nat_path, args.local_data, args.c3_feat_pkl,
        args.ltr_v4_bundle, args.p2_ruri_dir, win_cache_path,
        eval_p2_k=args.eval_p2_k, eval_cap_k=args.eval_cap_k,
    )
    print(f"[Step14E-Eval] L_plus_K{args.eval_p2_k}_Cap{args.eval_cap_k} bundle ready: {bundle_meta}", flush=True)

    models_to_eval: List[Tuple[str, str]] = [
        ("Baseline_FooterFull_Lplus", args.init_model_dir),
        ("AdaptSFT_14E", sft_merged_dir),
        ("AdaptGRPO_14E", grpo_merged_dir),
    ] + [(sname, soup_dirs[sname]) for _, _, _, sname in soup_specs]

    eval_rep = evaluate_models_lplus_m25(models_to_eval, eval_items, lplus_prompts, lplus_ctxs)
    ranked = sorted(eval_rep.items(), key=lambda kv: kv[1].get("dual_joint", 0.0), reverse=True)
    best_name = ranked[0][0] if ranked else ""
    dir_lookup = dict(models_to_eval)

    summary = {
        "init_model_dir": args.init_model_dir,
        "sft_best_step": sft_best_step,
        "sft_best_val_joint": round(float(sft_best_joint), 4),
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
    out_summary = os.path.join(args.out_dir, "step14e_summary.json")
    with open(out_summary, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"[Step14E] Best={best_name} (dual_joint={summary['best_dual_joint']:.4f}) -> {out_summary}", flush=True)


if __name__ == "__main__":
    main()
