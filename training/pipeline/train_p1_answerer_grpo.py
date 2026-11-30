#!/usr/bin/env python3
"""
Phase 6-P1 Stage 2 Training:
Memory-Safe Direct-JSON GRPO (Dr. GRPO Mean-Centering, disable_adapter() KL,
response-slice logprob calculation) on G4 Blackwell, plus SFT x GRPO Linear Model Soup.

Compliance (Rule 6.2): Never prints or logs raw QA text.
"""

import argparse
import gc
import json
import math
import os
import random
import shutil
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if os.path.isdir(SCRIPT_DIR) and SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from prepare_p1_grpo_data import compute_grpo_reward, extract_allowed_cids


def format_chat_prompt(tokenizer: Any, prompt: str) -> str:
    msgs = [{"role": "user", "content": prompt}]
    try:
        return tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
    except TypeError:
        return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def gather_response_logprobs(
    logits_slice: Any,
    target_ids: Any,
) -> Any:
    """
    Compute exact per-token log probabilities ONLY on the response slice (B, R)
    without materializing a full-sequence float32 softmax over vocab.
    logits_slice: (B, R, V), target_ids: (B, R)
    """
    import torch
    l_f32 = logits_slice.float()
    lse = torch.logsumexp(l_f32, dim=-1)
    tgt_logits = l_f32.gather(dim=-1, index=target_ids.unsqueeze(-1)).squeeze(-1)
    return tgt_logits - lse


def build_linear_soup(sft_dir: str, grpo_dir: str, out_dir: str, alpha_grpo: float) -> None:
    """Create linear weight interpolation: alpha_grpo * W_grpo + (1 - alpha_grpo) * W_sft."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    m_sft = AutoModelForCausalLM.from_pretrained(sft_dir, torch_dtype=torch.bfloat16)
    m_grpo = AutoModelForCausalLM.from_pretrained(grpo_dir, torch_dtype=torch.bfloat16)
    sd_sft = m_sft.state_dict()
    sd_grpo = m_grpo.state_dict()
    blended = {}
    for k in sd_grpo:
        if k in sd_sft and sd_grpo[k].is_floating_point():
            blended[k] = (alpha_grpo * sd_grpo[k].float() + (1.0 - alpha_grpo) * sd_sft[k].float()).to(sd_grpo[k].dtype)
        else:
            blended[k] = sd_grpo[k]
    m_grpo.load_state_dict(blended)
    if os.path.isdir(out_dir):
        shutil.rmtree(out_dir)
    m_grpo.save_pretrained(out_dir)
    AutoTokenizer.from_pretrained(grpo_dir).save_pretrained(out_dir)
    del m_sft, m_grpo, sd_sft, sd_grpo, blended
    gc.collect()


def run_self_test() -> None:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    torch.manual_seed(0)
    # 1. Verify gather_response_logprobs matches F.log_softmax numerically
    logits = torch.randn(3, 7, 32, dtype=torch.bfloat16)
    tgt = torch.randint(0, 32, (3, 7))
    lp_fast = gather_response_logprobs(logits, tgt)
    lp_ref = F.log_softmax(logits.float(), dim=-1).gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
    assert torch.allclose(lp_fast, lp_ref, atol=1e-5), "gather_response_logprobs mismatch"

    # 2. Verify zero-variance group skipping + Mean-Centering advantage
    rewards = torch.tensor([[1.0, 1.0, 1.0], [1.0, 0.2, 0.0]], dtype=torch.float32)
    spread = rewards.max(dim=1).values - rewards.min(dim=1).values
    valid_groups = spread >= 1e-4
    assert valid_groups.tolist() == [False, True]
    adv = rewards - rewards.mean(dim=1, keepdim=True)
    assert abs(float(adv[1].sum())) < 1e-6

    # 3. Verify gradient flows only through policy adapter, not frozen base
    base = nn.Linear(8, 16)
    for p in base.parameters():
        p.requires_grad = False
    lora = nn.Linear(8, 16, bias=False)
    x = torch.randn(2, 5, 8)
    with torch.no_grad():
        ref_out = base(x)
    pol_out = base(x) + lora(x)
    loss = ((pol_out - ref_out) ** 2).mean()
    loss.backward()
    assert lora.weight.grad is not None and lora.weight.grad.abs().sum() > 0
    assert base.weight.grad is None
    print("P1_GRPO_TRAIN_SELF_TEST_PASSED", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 6-P1 Stage 2: Direct-JSON GRPO Training")
    parser.add_argument("--data_dir", default="p1_grpo_data")
    parser.add_argument("--sft_model_dir", default="p1_answerer_sft_cid15_full/merged_p1_sft_model")
    parser.add_argument("--out_dir", default="p1_answerer_grpo_model")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--micro_batch_prompts", type=int, default=2, help="Prompts rolled out per forward/backward pass")
    parser.add_argument("--grad_accum", type=int, default=4, help="Micro-batches per optimizer step (2*4=8 prompts/step)")
    parser.add_argument("--group_size", type=int, default=6)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--kl_beta", type=float, default=0.02)
    parser.add_argument("--lora_r", type=int, default=16)
    parser.add_argument("--lora_alpha", type=int, default=32)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--max_prompt_len", type=int, default=3800)
    parser.add_argument("--max_new_tokens", type=int, default=80)
    parser.add_argument("--eval_steps", type=int, default=50)
    parser.add_argument("--soup_alphas", default="0.7,0.5,0.3", help="GRPO weights for SFT x GRPO linear soup")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--self_test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        run_self_test()
        return

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup
    from peft import LoraConfig, PeftModel, TaskType, get_peft_model

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)
    ckpt_dir = os.path.join(args.out_dir, "_best_grpo_adapter")
    merged_dir = os.path.join(args.out_dir, "merged_p1_grpo_model")

    with open(os.path.join(args.data_dir, "p1_grpo_train.jsonl"), encoding="utf-8") as f:
        train_rows = [json.loads(line) for line in f if line.strip()]
    with open(os.path.join(args.data_dir, "p1_grpo_val.jsonl"), encoding="utf-8") as f:
        val_rows = [json.loads(line) for line in f if line.strip()]
    print(f"[GRPO] Loaded train={len(train_rows):,}, val={len(val_rows):,}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(args.sft_model_dir)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id
    eos_id = tokenizer.eos_token_id

    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if use_bf16 else torch.float16
    device = "cuda" if torch.cuda.is_available() else "cpu"

    try:
        base_model = AutoModelForCausalLM.from_pretrained(
            args.sft_model_dir, torch_dtype=dtype, attn_implementation="sdpa"
        )
    except Exception:
        base_model = AutoModelForCausalLM.from_pretrained(args.sft_model_dir, torch_dtype=dtype)

    base_model.gradient_checkpointing_enable()
    try:
        import peft.import_utils as _peft_imp
        import peft.tuners.lora.torchao as _peft_tao
        _peft_imp.is_torchao_available = lambda: False
        _peft_tao.is_torchao_available = lambda: False
    except Exception:
        pass

    lora_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.05,
        target_modules="all-linear",
    )
    model = get_peft_model(base_model, lora_cfg).to(device)
    model.print_trainable_parameters()

    total_micro = math.ceil(len(train_rows) / args.micro_batch_prompts) * args.epochs
    total_opt_steps = max(1, math.ceil(total_micro / args.grad_accum))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=max(5, int(0.08 * total_opt_steps)), num_training_steps=total_opt_steps
    )

    def evaluate_val(eval_bs: int = 8) -> Dict[str, float]:
        model.eval()
        tokenizer.padding_side = "left"
        order = sorted(range(len(val_rows)), key=lambda i: len(val_rows[i]["prompt"]))
        raw_preds = [""] * len(val_rows)
        with torch.inference_mode():
            for i in range(0, len(order), eval_bs):
                idxs = order[i:i + eval_bs]
                texts = [format_chat_prompt(tokenizer, val_rows[k]["prompt"]) for k in idxs]
                enc = tokenizer(
                    texts, padding=True, truncation=True, max_length=args.max_prompt_len, return_tensors="pt"
                ).to(device)
                in_len = enc["input_ids"].shape[1]
                gen = model.generate(
                    **enc, max_new_tokens=args.max_new_tokens, do_sample=False, pad_token_id=pad_id, use_cache=True
                )
                for bi, orig_i in enumerate(idxs):
                    raw_preds[orig_i] = tokenizer.decode(gen[bi, in_len:], skip_special_tokens=True)
        model.train()

        r_sum = em_sum = cid_sum = json_sum = 0.0
        for row, pred in zip(val_rows, raw_preds):
            allowed = set(row.get("allowed_cids") or extract_allowed_cids(row["prompt"]))
            info = compute_grpo_reward(
                pred, row["gold_answer"], row["gold_cid"], row.get("is_unanswerable", 0), allowed
            )
            r_sum += info["reward"]
            em_sum += info["em"]
            cid_sum += info["cid_hit"]
            json_sum += info["valid_json"]
        n = max(1, len(val_rows))
        return {
            "val_reward": r_sum / n,
            "val_em": em_sum / n,
            "val_cid_acc": cid_sum / n,
            "val_valid_json": json_sum / n,
        }

    init_metrics = evaluate_val()
    best_val_score = init_metrics["val_reward"]
    best_step = 0
    model.save_pretrained(ckpt_dir)
    print(f"[GRPO-Init] {init_metrics}", flush=True)

    history = [{"step": 0, **{k: round(v, 4) for k, v in init_metrics.items()}}]
    global_step = 0
    accum_counter = 0
    valid_micro_in_accum = 0
    running_r, running_kl, running_skip = [], [], []
    t0 = time.time()

    optimizer.zero_grad(set_to_none=True)
    for ep in range(args.epochs):
        indices = list(range(len(train_rows)))
        random.Random(args.seed + ep).shuffle(indices)

        for start in range(0, len(indices), args.micro_batch_prompts):
            b_idxs = indices[start:start + args.micro_batch_prompts]
            b_rows = [train_rows[i] for i in b_idxs]
            b_texts = [format_chat_prompt(tokenizer, r["prompt"]) for r in b_rows]

            # 1. On-policy rollout in eval mode with KV cache
            model.eval()
            tokenizer.padding_side = "left"
            enc = tokenizer(
                b_texts, padding=True, truncation=True, max_length=args.max_prompt_len, return_tensors="pt"
            ).to(device)
            p_len = enc["input_ids"].shape[1]
            with torch.inference_mode():
                gen_ids = model.generate(
                    **enc,
                    num_return_sequences=args.group_size,
                    do_sample=True,
                    temperature=args.temperature,
                    top_p=0.95,
                    max_new_tokens=args.max_new_tokens,
                    pad_token_id=pad_id,
                    use_cache=True,
                )

            r_len = gen_ids.shape[1] - p_len
            if r_len <= 0:
                continue

            # Build response mask up to and including first EOS token
            resp_ids = gen_ids[:, p_len:]
            B = len(b_rows)
            G = args.group_size
            resp_mask = torch.zeros_like(resp_ids, dtype=torch.bool)
            rewards_mat = torch.zeros((B, G), dtype=torch.float32, device=device)

            for bi, row in enumerate(b_rows):
                allowed = set(row.get("allowed_cids") or extract_allowed_cids(row["prompt"]))
                for gi in range(G):
                    seq_idx = bi * G + gi
                    toks = resp_ids[seq_idx]
                    eos_pos = (toks == eos_id).nonzero(as_tuple=True)[0]
                    end_pos = int(eos_pos[0].item()) + 1 if len(eos_pos) > 0 else r_len
                    resp_mask[seq_idx, :end_pos] = True
                    txt = tokenizer.decode(toks[:end_pos], skip_special_tokens=True)
                    info = compute_grpo_reward(
                        txt, row["gold_answer"], row["gold_cid"], row.get("is_unanswerable", 0), allowed
                    )
                    rewards_mat[bi, gi] = info["reward"]

            spread = rewards_mat.max(dim=1).values - rewards_mat.min(dim=1).values
            active_groups = spread >= 1e-4
            n_active = int(active_groups.sum().item())
            running_r.append(float(rewards_mat.mean().item()))
            running_skip.append(1.0 - n_active / max(1, B))

            if n_active > 0:
                # Mean-Centering advantage (Dr. GRPO: no std division)
                adv_mat = (rewards_mat - rewards_mat.mean(dim=1, keepdim=True))
                adv_flat = adv_mat.view(B * G)
                active_seq_mask = active_groups.unsqueeze(1).expand(B, G).reshape(B * G)

                sel_full = gen_ids[active_seq_mask]
                sel_resp_mask = resp_mask[active_seq_mask]
                sel_adv = adv_flat[active_seq_mask]
                sel_attn = torch.cat([
                    enc["attention_mask"].repeat_interleave(G, dim=0)[active_seq_mask],
                    sel_resp_mask.long(),
                ], dim=1)
                sel_resp_ids = sel_full[:, p_len:]

                # 2. Reference logprobs with adapter disabled + no_grad + eval
                with model.disable_adapter(), torch.no_grad():
                    with torch.amp.autocast("cuda", dtype=dtype, enabled=(device == "cuda")):
                        ref_logits = model(input_ids=sel_full, attention_mask=sel_attn, use_cache=False).logits
                        ref_lp = gather_response_logprobs(ref_logits[:, p_len - 1:-1, :], sel_resp_ids)
                    del ref_logits

                # 3. Policy logprobs in train mode (adapter enabled)
                model.train()
                with torch.amp.autocast("cuda", dtype=dtype, enabled=(device == "cuda")):
                    pol_logits = model(input_ids=sel_full, attention_mask=sel_attn, use_cache=False).logits
                    pol_lp = gather_response_logprobs(pol_logits[:, p_len - 1:-1, :], sel_resp_ids)
                del pol_logits

                ratio = torch.exp(pol_lp - pol_lp.detach())
                per_tok_kl = (torch.exp(ref_lp - pol_lp) - (ref_lp - pol_lp) - 1.0).clamp(min=0.0, max=20.0)
                per_tok_loss = -sel_adv.unsqueeze(1) * ratio + args.kl_beta * per_tok_kl

                m_f = sel_resp_mask.float()
                seq_loss = (per_tok_loss * m_f).sum(dim=1) / m_f.sum(dim=1).clamp(min=1.0)
                loss = seq_loss.mean() / args.grad_accum
                loss.backward()

                kl_mean = float(((per_tok_kl * m_f).sum() / m_f.sum().clamp(min=1.0)).item())
                running_kl.append(kl_mean)
                valid_micro_in_accum += 1

            accum_counter += 1
            is_last = (start + args.micro_batch_prompts >= len(indices))
            if accum_counter >= args.grad_accum or is_last:
                if valid_micro_in_accum > 0:
                    if valid_micro_in_accum < args.grad_accum:
                        scale = args.grad_accum / valid_micro_in_accum
                        for p in model.parameters():
                            if p.grad is not None:
                                p.grad.mul_(scale)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                    scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                accum_counter = 0
                valid_micro_in_accum = 0
                global_step += 1

                if global_step % 10 == 0:
                    mr = sum(running_r[-20:]) / max(1, len(running_r[-20:]))
                    mk = sum(running_kl[-20:]) / max(1, len(running_kl[-20:]))
                    ms = sum(running_skip[-20:]) / max(1, len(running_skip[-20:]))
                    print(
                        f"  [GRPO Step {global_step}/{total_opt_steps}] reward={mr:.4f} kl={mk:.4f} skip={ms:.2f} ({time.time() - t0:.1f}s)",
                        flush=True,
                    )

                if global_step % args.eval_steps == 0 or (ep == args.epochs - 1 and is_last):
                    vm = evaluate_val()
                    history.append({"step": global_step, **{k: round(v, 4) for k, v in vm.items()}})
                    print(
                        f"  [Eval @ step {global_step}] val_reward={vm['val_reward']:.4f} val_em={vm['val_em']:.4f} "
                        f"val_cid={vm['val_cid_acc']:.4f} (best={best_val_score:.4f})",
                        flush=True,
                    )
                    if vm["val_reward"] > best_val_score:
                        best_val_score = vm["val_reward"]
                        best_step = global_step
                        if os.path.isdir(ckpt_dir):
                            shutil.rmtree(ckpt_dir)
                        model.save_pretrained(ckpt_dir)

    del model, optimizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    base = AutoModelForCausalLM.from_pretrained(args.sft_model_dir, torch_dtype=dtype)
    merged = PeftModel.from_pretrained(base, ckpt_dir).merge_and_unload()
    if os.path.isdir(merged_dir):
        shutil.rmtree(merged_dir)
    merged.save_pretrained(merged_dir)
    tokenizer.save_pretrained(merged_dir)
    del base, merged
    gc.collect()

    soup_dirs = {"1.0": merged_dir}
    for a_str in [x.strip() for x in args.soup_alphas.split(",") if x.strip()]:
        a = float(a_str)
        if 0.0 < a < 1.0:
            s_dir = os.path.join(args.out_dir, f"soup_grpo_{int(round(a * 10)):02d}_sft_{int(round((1 - a) * 10)):02d}")
            build_linear_soup(args.sft_model_dir, merged_dir, s_dir, alpha_grpo=a)
            soup_dirs[a_str] = s_dir

    summary = {
        "sft_model_dir": args.sft_model_dir,
        "best_step": best_step,
        "best_val_reward": round(best_val_score, 4),
        "merged_grpo_dir": merged_dir,
        "soup_dirs": soup_dirs,
        "elapsed_sec": round(time.time() - t0, 2),
        "history": history,
    }
    with open(os.path.join(args.out_dir, "p1_grpo_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"[Done] Saved merged GRPO & Soup models to {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
