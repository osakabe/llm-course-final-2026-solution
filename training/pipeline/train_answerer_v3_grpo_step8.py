#!/usr/bin/env python3
"""
Phase 8 Step 8 Stage 3: Memory-Safe Direct-JSON On-Policy GRPO for Answerer v3 (Colab G4).

Key improvements over P1 GRPO & Step 6:
  1. Strong false-abstention penalty (-0.45) + supporting-cid partial reward (0.45) +
     EM & primary_cid joint bonus (0.25) to maximize Answerer accuracy without over-abstaining.
  2. Sub-batched logprob/backward chunking (`logprob_chunk_size=3`) + length-windowed
     batching so 3,800-token Answerer prompts NEVER OOM on G4 Blackwell (no tqdm spam).
  3. Builds 4 WiSE-FT Soups (GRPO x v3_SFT and GRPO x Baseline_3c94c3a7) and repairs
     every saved model directory to native `Qwen3_5ForConditionalGeneration` for vLLM.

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

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
for _cand_dir in (
    _THIS_DIR,
    os.path.abspath(os.path.join(_THIS_DIR, "..", "..", "antigravity20261118", "0_handoff", "scripts")),
    "/content/drive/MyDrive/llm2026-final/antigravity20261118/0_handoff/scripts",
    "/content/drive/MyDrive/llm2026-final/Productions20261118/Phase3_train_answerer_model/Phase3_train_p1_answerer",
):
    if os.path.isdir(_cand_dir) and _cand_dir not in sys.path:
        sys.path.append(_cand_dir)

from prepare_answerer_v3_step8 import (  # noqa: E402
    ANS_BASELINE_REV,
    ANS_REPO,
    compute_answerer_v3_reward,
    extract_allowed_cids,
)
from train_answerer_v2_step6 import (  # noqa: E402
    disable_peft_torchao,
    finalize_qwen_model_dir,
    interpolate_state_dicts,
    resolve_model_ref,
)
from upload_phase6_hf import fetch_base_qwen_config  # noqa: E402


def format_chat_prompt(tokenizer: Any, prompt: str) -> str:
    msgs = [{"role": "user", "content": prompt}]
    try:
        return tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
    except TypeError:
        return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def gather_response_logprobs(logits_slice: Any, target_ids: Any) -> Any:
    """Compute exact per-token log-probs only on the response slice (B, R)."""
    import torch

    l_f32 = logits_slice.float()
    lse = torch.logsumexp(l_f32, dim=-1)
    tgt_logits = l_f32.gather(dim=-1, index=target_ids.unsqueeze(-1)).squeeze(-1)
    return tgt_logits - lse


def make_windowed_batches(rows: Sequence[Dict[str, Any]], batch_size: int, seed: int) -> List[List[int]]:
    """Shuffle globally, then sort inside local windows to minimize padding without hurting diversity."""
    rng = random.Random(seed)
    idxs = list(range(len(rows)))
    rng.shuffle(idxs)
    win = max(batch_size, batch_size * 16)
    ordered: List[int] = []
    for st in range(0, len(idxs), win):
        sub = idxs[st:st + win]
        sub.sort(key=lambda i: len(rows[i]["prompt"]))
        ordered.extend(sub)
    batches = [ordered[i:i + batch_size] for i in range(0, len(ordered), batch_size)]
    rng.shuffle(batches)
    return batches


def build_wise_ft_soup_ans(
    new_dir: str,
    old_model_path: str,
    old_revision: Optional[str],
    out_dir: str,
    alpha_new: float,
    base_cond_cfg: Optional[Dict[str, Any]],
) -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    m_new = AutoModelForCausalLM.from_pretrained(new_dir, torch_dtype=torch.bfloat16)
    kw = {"revision": old_revision} if old_revision else {}
    m_old = AutoModelForCausalLM.from_pretrained(old_model_path, torch_dtype=torch.bfloat16, **kw)
    blended, matched = interpolate_state_dicts(m_new.state_dict(), m_old.state_dict(), alpha_new=alpha_new)
    m_new.load_state_dict(blended, strict=False)

    if os.path.isdir(out_dir):
        shutil.rmtree(out_dir)
    os.makedirs(out_dir, exist_ok=True)
    m_new.save_pretrained(out_dir, safe_serialization=True)
    AutoTokenizer.from_pretrained(new_dir).save_pretrained(out_dir)
    finalize_qwen_model_dir(out_dir, base_cond_cfg, ref_dir=new_dir)
    print(f"[Soup] Built {os.path.basename(out_dir)} (alpha={alpha_new:.2f}, matched={matched})", flush=True)
    del m_new, m_old, blended
    gc.collect()


def run_self_test() -> None:
    import torch
    import torch.nn.functional as F

    torch.manual_seed(0)
    logits = torch.randn(2, 5, 32, dtype=torch.bfloat16)
    tgt = torch.randint(0, 32, (2, 5))
    lp = gather_response_logprobs(logits, tgt)
    lp_ref = F.log_softmax(logits.float(), dim=-1).gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
    assert torch.allclose(lp, lp_ref, atol=1e-5)

    rows = [{"prompt": "a" * (10 + (i * 7) % 100)} for i in range(40)]
    batches = make_windowed_batches(rows, batch_size=2, seed=42)
    flat = sorted(x for b in batches for x in b)
    assert flat == list(range(40))
    print("TRAIN_ANSWERER_V3_GRPO_STEP8_SELF_TEST_PASSED", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 8 Step 8 Stage 3: Answerer v3 Direct-JSON GRPO")
    parser.add_argument(
        "--data_dir",
        default="/content/drive/MyDrive/llm2026-final/Productions20261118/Phase7_Next_Steps/answerer_v3_data",
    )
    parser.add_argument(
        "--sft_model_dir",
        default="/content/drive/MyDrive/llm2026-final/Productions20261118/Phase7_Next_Steps/answerer_v3_sft_model/merged_answerer_v3_sft_model",
    )
    parser.add_argument(
        "--out_dir",
        default="/content/drive/MyDrive/llm2026-final/Productions20261118/Phase7_Next_Steps/answerer_v3_grpo_model",
    )
    parser.add_argument(
        "--baseline_model_dir",
        default="/content/drive/MyDrive/llm2026-final/Productions20261118/Phase3_train_answerer_model/Phase3c_train_p1_answerer_grpo/p1_answerer_grpo_model/merged_p1_grpo_model",
    )
    parser.add_argument("--baseline_hf_repo", default=ANS_REPO)
    parser.add_argument("--baseline_hf_rev", default=ANS_BASELINE_REV)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--micro_batch_prompts", type=int, default=2)
    parser.add_argument("--grad_accum", type=int, default=4)
    parser.add_argument("--group_size", type=int, default=6)
    parser.add_argument("--logprob_chunk_size", type=int, default=3, help="Sub-batch sequences for ref/policy logprobs to avoid OOM")
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--kl_beta", type=float, default=0.02)
    parser.add_argument("--lora_r", type=int, default=16)
    parser.add_argument("--lora_alpha", type=int, default=32)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--max_prompt_len", type=int, default=3900)
    parser.add_argument("--max_new_tokens", type=int, default=80)
    parser.add_argument("--max_train_samples", type=int, default=0)
    parser.add_argument("--eval_steps", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--self_test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        run_self_test()
        return

    import torch
    from peft import LoraConfig, PeftModel, TaskType, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)
    ckpt_dir = os.path.join(args.out_dir, "_best_grpo_adapter")
    merged_dir = os.path.join(args.out_dir, "merged_answerer_v3_grpo_model")

    with open(os.path.join(args.data_dir, "answerer_v3_grpo_train.jsonl"), encoding="utf-8") as f:
        train_rows = [json.loads(line) for line in f if line.strip()]
    with open(os.path.join(args.data_dir, "answerer_v3_grpo_val.jsonl"), encoding="utf-8") as f:
        val_rows = [json.loads(line) for line in f if line.strip()]
    if args.max_train_samples > 0 and len(train_rows) > args.max_train_samples:
        train_rows = train_rows[: args.max_train_samples]
    print(f"[Ans-GRPOv3] Loaded train={len(train_rows):,}, val={len(val_rows):,}", flush=True)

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
    disable_peft_torchao()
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
        n_pos = n_fa = n_un = n_ta = 0
        for row, pred in zip(val_rows, raw_preds):
            allowed = set(row.get("allowed_cids") or extract_allowed_cids(row["prompt"]))
            supp = set(row.get("supporting_chunk_ids") or [])
            is_u = int(row.get("is_unanswerable", 0))
            info = compute_answerer_v3_reward(
                pred, row["gold_answer"], row.get("gold_cid"), is_u, allowed, supp
            )
            r_sum += info["reward"]
            em_sum += info["em"]
            cid_sum += info["prim_hit"]
            json_sum += info["valid_json"]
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
            "val_valid_json": round(json_sum / n, 4),
            "val_false_abst": round(n_fa / max(1, n_pos), 4),
            "val_true_abst": round(n_ta / max(1, n_un), 4),
        }

    init_m = evaluate_val()
    best_score = init_m["val_reward"]
    best_step = 0
    if os.path.isdir(ckpt_dir):
        shutil.rmtree(ckpt_dir)
    model.save_pretrained(ckpt_dir)
    history = [{"step": 0, **init_m}]
    print(
        f"  [Eval @ step 0 (init)] reward={init_m['val_reward']:.4f} em={init_m['val_em']:.4f} "
        f"cid={init_m['val_cid_acc']:.4f} false_abst={init_m['val_false_abst']:.4f} true_abst={init_m['val_true_abst']:.4f}",
        flush=True,
    )

    global_step = accum_counter = valid_micro = 0
    running_r, running_kl, running_skip, running_fa = [], [], [], []
    t0 = time.time()
    optimizer.zero_grad(set_to_none=True)

    for ep in range(args.epochs):
        batches = make_windowed_batches(train_rows, args.micro_batch_prompts, seed=args.seed + ep)
        for bi_idx, b_idxs in enumerate(batches):
            b_rows = [train_rows[i] for i in b_idxs]
            b_texts = [format_chat_prompt(tokenizer, r["prompt"]) for r in b_rows]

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

            resp_ids = gen_ids[:, p_len:]
            B, G = len(b_rows), args.group_size
            resp_mask = torch.zeros_like(resp_ids, dtype=torch.bool)
            rewards_mat = torch.zeros((B, G), dtype=torch.float32, device=device)
            fa_count, pos_count = 0, 0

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
                    inf = compute_answerer_v3_reward(
                        txt, row["gold_answer"], row.get("gold_cid"), is_u, allowed, supp
                    )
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
                sel_attn = torch.cat([
                    enc["attention_mask"].repeat_interleave(G, dim=0)[active_seq_mask],
                    sel_resp_mask.long(),
                ], dim=1)
                sel_resp_ids = sel_full[:, p_len:]

                n_seqs = sel_full.shape[0]
                c_bs = max(1, int(args.logprob_chunk_size))
                kl_chunks: List[float] = []
                for cs in range(0, n_seqs, c_bs):
                    ce = min(n_seqs, cs + c_bs)
                    sub_full = sel_full[cs:ce]
                    sub_attn = sel_attn[cs:ce]
                    sub_resp_ids = sel_resp_ids[cs:ce]
                    sub_mask = sel_resp_mask[cs:ce]
                    sub_adv = sel_adv[cs:ce]
                    sub_weight = (ce - cs) / float(n_seqs)

                    with model.disable_adapter(), torch.no_grad():
                        with torch.amp.autocast("cuda", dtype=dtype, enabled=(device == "cuda")):
                            ref_logits = model(input_ids=sub_full, attention_mask=sub_attn, use_cache=False).logits
                            ref_lp = gather_response_logprobs(ref_logits[:, p_len - 1:-1, :], sub_resp_ids)
                        del ref_logits

                    model.train()
                    with torch.amp.autocast("cuda", dtype=dtype, enabled=(device == "cuda")):
                        pol_logits = model(input_ids=sub_full, attention_mask=sub_attn, use_cache=False).logits
                        pol_lp = gather_response_logprobs(pol_logits[:, p_len - 1:-1, :], sub_resp_ids)
                    del pol_logits

                    ratio = torch.exp(pol_lp - pol_lp.detach())
                    per_tok_kl = (torch.exp(ref_lp - pol_lp) - (ref_lp - pol_lp) - 1.0).clamp(min=0.0, max=20.0)
                    per_tok_loss = -sub_adv.unsqueeze(1) * ratio + args.kl_beta * per_tok_kl
                    m_f = sub_mask.float()
                    seq_loss = (per_tok_loss * m_f).sum(dim=1) / m_f.sum(dim=1).clamp(min=1.0)
                    loss = seq_loss.mean() * (sub_weight / args.grad_accum)
                    loss.backward()
                    kl_chunks.append(float(((per_tok_kl * m_f).sum() / m_f.sum().clamp(min=1.0)).item()))

                running_kl.append(sum(kl_chunks) / max(1, len(kl_chunks)))
                valid_micro += 1

            accum_counter += 1
            is_last = (bi_idx + 1 == len(batches))
            if accum_counter >= args.grad_accum or is_last:
                if valid_micro > 0:
                    if valid_micro < args.grad_accum:
                        sc = args.grad_accum / valid_micro
                        for p in model.parameters():
                            if p.grad is not None:
                                p.grad.mul_(sc)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                    scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                accum_counter = 0
                valid_micro = 0
                global_step += 1

                if global_step % 10 == 0:
                    mr = sum(running_r[-10:]) / max(1, len(running_r[-10:]))
                    mk = sum(running_kl[-10:]) / max(1, len(running_kl[-10:]))
                    ms = sum(running_skip[-10:]) / max(1, len(running_skip[-10:]))
                    mf = sum(running_fa[-10:]) / max(1, len(running_fa[-10:]))
                    print(
                        f"  [Ans-GRPOv3 Step {global_step}/{total_opt_steps}] "
                        f"reward={mr:.4f} kl={mk:.4f} skip={ms:.2f} fa={mf:.3f} ({time.time() - t0:.1f}s)",
                        flush=True,
                    )

                if args.eval_steps > 0 and global_step % args.eval_steps == 0:
                    vm = evaluate_val()
                    history.append({"step": global_step, **vm})
                    tag = ""
                    if vm["val_reward"] > best_score:
                        best_score = vm["val_reward"]
                        best_step = global_step
                        if os.path.isdir(ckpt_dir):
                            shutil.rmtree(ckpt_dir)
                        model.save_pretrained(ckpt_dir)
                        tag = " *BEST*"
                    print(
                        f"  [Eval @ step {global_step}] reward={vm['val_reward']:.4f} em={vm['val_em']:.4f} "
                        f"cid={vm['val_cid_acc']:.4f} fa={vm['val_false_abst']:.4f}{tag}",
                        flush=True,
                    )

    vm = evaluate_val()
    history.append({"step": global_step, **vm})
    if vm["val_reward"] > best_score:
        best_score = vm["val_reward"]
        best_step = global_step
        if os.path.isdir(ckpt_dir):
            shutil.rmtree(ckpt_dir)
        model.save_pretrained(ckpt_dir)
        print(f"  [Eval @ final step {global_step}] reward={vm['val_reward']:.4f} em={vm['val_em']:.4f} *BEST*", flush=True)

    del model, base_model, optimizer, scheduler
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print(f"[Ans-GRPOv3] Merging best checkpoint (step={best_step}, reward={best_score:.4f})...", flush=True)
    merge_base = AutoModelForCausalLM.from_pretrained(args.sft_model_dir, torch_dtype=dtype)
    peft_best = PeftModel.from_pretrained(merge_base, ckpt_dir)
    merged = peft_best.merge_and_unload()
    if os.path.isdir(merged_dir):
        shutil.rmtree(merged_dir)
    os.makedirs(merged_dir, exist_ok=True)
    merged.save_pretrained(merged_dir, safe_serialization=True)
    tokenizer.save_pretrained(merged_dir)

    base_cond_cfg = fetch_base_qwen_config()
    finalize_qwen_model_dir(merged_dir, base_cond_cfg, ref_dir=merged_dir)
    del merge_base, peft_best, merged
    gc.collect()

    soup_paths: Dict[str, str] = {}
    for alpha in (0.7, 0.5):
        tag_sft = f"soup_ans_grpo{int(round(alpha * 10)):02d}_sft{int(round((1.0 - alpha) * 10)):02d}"
        dir_sft = os.path.join(args.out_dir, tag_sft)
        build_wise_ft_soup_ans(merged_dir, args.sft_model_dir, None, dir_sft, alpha, base_cond_cfg)
        soup_paths[tag_sft] = dir_sft

    old_model, old_rev = resolve_model_ref(
        args.baseline_model_dir, "", args.baseline_hf_repo, args.baseline_hf_rev
    )
    for alpha in (0.7, 0.5):
        tag_old = f"soup_ans_v3_{int(round(alpha * 10)):02d}_old_{int(round((1.0 - alpha) * 10)):02d}"
        dir_old = os.path.join(args.out_dir, tag_old)
        build_wise_ft_soup_ans(merged_dir, old_model, old_rev, dir_old, alpha, base_cond_cfg)
        soup_paths[tag_old] = dir_old

    summary = {
        "sft_model_dir": args.sft_model_dir,
        "train_count": len(train_rows),
        "val_count": len(val_rows),
        "best_step": best_step,
        "best_val_reward": round(best_score, 4),
        "history": history,
        "merged_dir": merged_dir,
        "soup_paths": soup_paths,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    with open(os.path.join(args.out_dir, "answerer_v3_grpo_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
