#!/usr/bin/env python3
"""
Phase 6-P1 Stage 1 Training:
Train Qwen/Qwen3.5-0.8B Answerer v2 with:
  1. `chunk_id` value token loss up-weighting (`--cid_loss_weight 3.0`, default)
     to overcome 6-digit shared prefix gradient dilution.
  2. Length-Bucketed GPU batching + SDPA + BF16 for maximum G4 Blackwell throughput.
  3. Supports LoRA (default, r=32) or full BF16 FT (`--full_ft`), and saves a clean
     standalone Hugging Face model (`merged_p1_sft_model`) 100% compatible with
     `rag_baseline.ipynb` [step7.2] and vLLM.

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

BASE_MODEL = "Qwen/Qwen3.5-0.8B"
BASE_REVISION = "2fc06364715b967f1860aea9cf38778875588b17"


def build_weighted_example(
    tokenizer: Any,
    prompt: str,
    target: str,
    max_len: int = 4096,
    cid_loss_weight: float = 3.0,
) -> Optional[Dict[str, Any]]:
    """
    Build (input_ids, attention_mask, labels, loss_weights) where:
      - prompt tokens have label=-100 and weight=0.0
      - normal target tokens have weight=1.0
      - tokens corresponding to the `chunk_id` value (digits or `null`) have weight=`cid_loss_weight`
    """
    messages = [{"role": "user", "content": prompt}]
    try:
        prompt_text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
    except TypeError:
        prompt_text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
    eos = tokenizer.eos_token or "<|endoftext|>"
    full_text = prompt_text + target + eos

    prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
    full_ids = tokenizer(full_text, add_special_tokens=False, truncation=True, max_length=max_len)["input_ids"]

    p_len = min(len(prompt_ids), len(full_ids))
    if len(full_ids) <= p_len:
        return None

    labels = [-100] * p_len + full_ids[p_len:]
    weights = [0.0] * p_len + [1.0] * (len(full_ids) - p_len)

    # Identify token span of `"chunk_id":<VALUE>` before closing `}`
    marker = '"chunk_id":'
    m_pos = target.rfind(marker)
    if m_pos >= 0 and cid_loss_weight != 1.0:
        prefix_before_val = prompt_text + target[: m_pos + len(marker)]
        end_brace = target.find("}", m_pos + len(marker))
        prefix_through_val = prompt_text + (target[:end_brace] if end_brace >= 0 else target)

        start_tok = len(tokenizer(prefix_before_val, add_special_tokens=False)["input_ids"])
        end_tok = len(tokenizer(prefix_through_val, add_special_tokens=False)["input_ids"])
        for ti in range(max(p_len, start_tok), min(len(full_ids), end_tok)):
            weights[ti] = float(cid_loss_weight)

    return {
        "input_ids": full_ids,
        "attention_mask": [1] * len(full_ids),
        "labels": labels,
        "loss_weights": weights,
    }


def make_length_bucket_batches(
    examples: Sequence[Dict[str, Any]],
    batch_size: int,
    shuffle: bool = True,
    seed: int = 42,
) -> List[List[int]]:
    """Group indices by sequence length (with light bucket jitter) to minimize padding waste on GPU."""
    n = len(examples)
    if not shuffle:
        ordered = sorted(range(n), key=lambda i: len(examples[i]["input_ids"]))
        return [ordered[i:i + batch_size] for i in range(0, n, batch_size)]

    rng = random.Random(seed)
    noisy_order = sorted(
        range(n),
        key=lambda i: len(examples[i]["input_ids"]) + rng.randint(-32, 32),
    )
    batches = [noisy_order[i:i + batch_size] for i in range(0, n, batch_size)]
    rng.shuffle(batches)
    return batches


def load_jsonl(path: str) -> List[Dict[str, Any]]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def run_self_test() -> None:
    class MockTok:
        eos_token = "<eos>"
        def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False):
            return f"<u:{msgs[0]['content']}>"
        def __call__(self, text, add_special_tokens=False, truncation=False, max_length=4096):
            return {"input_ids": [ord(c) for c in text][:max_length]}

    target = '{"answer":"東京","chunk_id":500276}'
    ex = build_weighted_example(MockTok(), "資料", target, max_len=2048, cid_loss_weight=3.0)
    assert ex is not None
    w3_count = sum(1 for w in ex["loss_weights"] if abs(w - 3.0) < 1e-6)
    assert w3_count == len("500276"), f"Expected 6 tokens weighted 3.0, got {w3_count}"
    ex_null = build_weighted_example(MockTok(), "資料", '{"answer":"資料からは特定できません","chunk_id":null}', cid_loss_weight=3.0)
    assert sum(1 for w in ex_null["loss_weights"] if abs(w - 3.0) < 1e-6) == len("null")
    batches = make_length_bucket_batches([ex, ex_null], batch_size=1, shuffle=True, seed=0)
    assert len(batches) == 2
    print("P1_TRAIN_SFT_SELF_TEST_PASSED", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 6-P1 Stage 1: Weighted Answerer v2 SFT")
    parser.add_argument("--data_dir", default="p1_answerer_data")
    parser.add_argument("--out_dir", default="p1_answerer_sft_model")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch_size", type=int, default=16, help="Micro-batch size (G4=16 recommended)")
    parser.add_argument("--grad_accum", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1.5e-4, help="Default 1.5e-4 for LoRA, 2e-5 for --full_ft")
    parser.add_argument("--full_ft", action="store_true", help="Full BF16 fine-tuning instead of LoRA")
    parser.add_argument("--lora_r", type=int, default=32)
    parser.add_argument("--lora_alpha", type=int, default=64)
    parser.add_argument("--cid_loss_weight", type=float, default=3.0, help="Loss weight on chunk_id value tokens")
    parser.add_argument("--max_len", type=int, default=4096)
    parser.add_argument("--max_train_samples", type=int, default=0, help="Optional cap on training samples for fast hyperparameter survey (0=all)")
    parser.add_argument("--eval_steps", type=int, default=250)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--self_test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        run_self_test()
        return

    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)
    ckpt_dir = os.path.join(args.out_dir, "_best_ckpt")
    merged_dir = os.path.join(args.out_dir, "merged_p1_sft_model")

    train_raw = load_jsonl(os.path.join(args.data_dir, "p1_answerer_train.jsonl"))
    val_raw = load_jsonl(os.path.join(args.data_dir, "p1_answerer_val.jsonl"))
    if args.max_train_samples > 0 and len(train_raw) > args.max_train_samples:
        random.Random(args.seed).shuffle(train_raw)
        train_raw = train_raw[:args.max_train_samples]
    print(f"[TrainP1] Loaded train={len(train_raw):,}, val={len(val_raw):,}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, revision=BASE_REVISION)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id

    train_ex = [
        x for r in train_raw
        if (x := build_weighted_example(tokenizer, r["prompt"], r["target"], args.max_len, args.cid_loss_weight)) is not None
    ]
    val_ex = [
        x for r in val_raw
        if (x := build_weighted_example(tokenizer, r["prompt"], r["target"], args.max_len, args.cid_loss_weight)) is not None
    ]
    print(f"[TrainP1] Tokenized train={len(train_ex):,}, val={len(val_ex):,} (cid_weight={args.cid_loss_weight})", flush=True)

    def collate_indices(examples: Sequence[Dict[str, Any]], idxs: Sequence[int]) -> Dict[str, torch.Tensor]:
        max_l = max(len(examples[i]["input_ids"]) for i in idxs)
        input_ids, attn, labels, weights = [], [], [], []
        for i in idxs:
            b = examples[i]
            pad_n = max_l - len(b["input_ids"])
            input_ids.append(b["input_ids"] + [pad_id] * pad_n)
            attn.append(b["attention_mask"] + [0] * pad_n)
            labels.append(b["labels"] + [-100] * pad_n)
            weights.append(b["loss_weights"] + [0.0] * pad_n)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attn, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
            "loss_weights": torch.tensor(weights, dtype=torch.float32),
        }

    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if use_bf16 else torch.float16
    device = "cuda" if torch.cuda.is_available() else "cpu"

    try:
        model = AutoModelForCausalLM.from_pretrained(
            BASE_MODEL, revision=BASE_REVISION, torch_dtype=dtype, attn_implementation="sdpa"
        )
    except Exception:
        model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, revision=BASE_REVISION, torch_dtype=dtype)

    if args.full_ft:
        model.gradient_checkpointing_enable()
        model = model.to(device)
        lr = args.lr if args.lr != 1.5e-4 else 2e-5
    else:
        from peft import LoraConfig, TaskType, get_peft_model
        model.gradient_checkpointing_enable()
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
        model = get_peft_model(model, lora_cfg).to(device)
        model.print_trainable_parameters()
        lr = args.lr

    def compute_weighted_loss(logits: torch.Tensor, labels: torch.Tensor, loss_weights: torch.Tensor) -> Tuple[torch.Tensor, int, float, int]:
        shift_logits = logits[:, :-1, :]
        shift_labels = labels[:, 1:]
        shift_weights = loss_weights[:, 1:]
        mask = shift_labels != -100
        n_sup = int(mask.sum().item())
        if n_sup == 0:
            return logits.sum() * 0.0, 0, 0.0, 0
        sel_logits = shift_logits[mask].float()
        sel_labels = shift_labels[mask]
        sel_weights = shift_weights[mask]
        tok_loss = F.cross_entropy(sel_logits, sel_labels, reduction="none")
        weighted_loss = (tok_loss * sel_weights).sum() / sel_weights.sum().clamp(min=1e-6)

        cid_mask = sel_weights > 1.5
        n_cid = int(cid_mask.sum().item())
        cid_correct = int((sel_logits[cid_mask].argmax(dim=-1) == sel_labels[cid_mask]).sum().item()) if n_cid > 0 else 0
        return weighted_loss, n_sup, float(sel_weights.sum().item()), (cid_correct if n_cid > 0 else 0)

    def evaluate_val() -> Tuple[float, float]:
        model.eval()
        tot_wloss, tot_w = 0.0, 0.0
        tot_cid_hit, tot_cid_tok = 0, 0
        val_batches = make_length_bucket_batches(val_ex, args.batch_size, shuffle=False)
        with torch.inference_mode():
            for b_idxs in val_batches:
                batch = collate_indices(val_ex, b_idxs)
                input_ids = batch["input_ids"].to(device, non_blocking=True)
                attention_mask = batch["attention_mask"].to(device, non_blocking=True)
                labels = batch["labels"].to(device, non_blocking=True)
                lw = batch["loss_weights"].to(device, non_blocking=True)
                with torch.amp.autocast("cuda", dtype=dtype, enabled=(device == "cuda")):
                    logits = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).logits
                wloss, _, w_sum, cid_hit = compute_weighted_loss(logits, labels, lw)
                tot_wloss += float(wloss.item()) * w_sum
                tot_w += w_sum
                tot_cid_hit += cid_hit
                tot_cid_tok += int((lw[:, 1:] > 1.5).sum().item())
        model.train()
        return tot_wloss / max(tot_w, 1e-6), tot_cid_hit / max(tot_cid_tok, 1)

    steps_per_ep = math.ceil(math.ceil(len(train_ex) / args.batch_size) / args.grad_accum)
    total_opt_steps = max(1, steps_per_ep * args.epochs)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=max(10, int(0.05 * total_opt_steps)), num_training_steps=total_opt_steps
    )

    best_val_loss = float("inf")
    best_step = 0
    global_step = 0
    history = []
    t0 = time.time()

    model.train()
    optimizer.zero_grad(set_to_none=True)
    for ep in range(args.epochs):
        batches = make_length_bucket_batches(train_ex, args.batch_size, shuffle=True, seed=args.seed + ep)
        for step_idx, b_idxs in enumerate(batches, 1):
            batch = collate_indices(train_ex, b_idxs)
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)
            lw = batch["loss_weights"].to(device, non_blocking=True)

            with torch.amp.autocast("cuda", dtype=dtype, enabled=(device == "cuda")):
                logits = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).logits
                loss, _, _, _ = compute_weighted_loss(logits, labels, lw)
                loss = loss / args.grad_accum
            loss.backward()

            if step_idx % args.grad_accum == 0 or step_idx == len(batches):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

                if global_step % 25 == 0:
                    print(f"  [Step {global_step}/{total_opt_steps}] loss={loss.item() * args.grad_accum:.4f} ({time.time() - t0:.1f}s)", flush=True)

                if global_step % args.eval_steps == 0 or global_step == total_opt_steps:
                    val_loss, val_cid_acc = evaluate_val()
                    history.append({
                        "step": global_step,
                        "val_weighted_loss": round(val_loss, 5),
                        "val_cid_tok_acc": round(val_cid_acc, 4),
                    })
                    print(
                        f"  [Eval @ step {global_step}] val_loss={val_loss:.5f} val_cid_tok_acc={val_cid_acc:.4f} (best={best_val_loss:.5f})",
                        flush=True,
                    )
                    if val_loss < best_val_loss:
                        best_val_loss = val_loss
                        best_step = global_step
                        if os.path.isdir(ckpt_dir):
                            shutil.rmtree(ckpt_dir)
                        model.save_pretrained(ckpt_dir)

    del model, optimizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    if args.full_ft:
        if os.path.isdir(merged_dir):
            shutil.rmtree(merged_dir)
        shutil.copytree(ckpt_dir, merged_dir)
        tokenizer.save_pretrained(merged_dir)
    else:
        from peft import PeftModel
        base = AutoModelForCausalLM.from_pretrained(BASE_MODEL, revision=BASE_REVISION, torch_dtype=dtype)
        merged = PeftModel.from_pretrained(base, ckpt_dir).merge_and_unload()
        if os.path.isdir(merged_dir):
            shutil.rmtree(merged_dir)
        merged.save_pretrained(merged_dir)
        tokenizer.save_pretrained(merged_dir)

    summary = {
        "base_model": BASE_MODEL,
        "base_revision": BASE_REVISION,
        "mode": "full_ft" if args.full_ft else f"lora_r{args.lora_r}",
        "cid_loss_weight": args.cid_loss_weight,
        "best_step": best_step,
        "best_val_weighted_loss": round(best_val_loss, 5),
        "merged_model_dir": merged_dir,
        "elapsed_sec": round(time.time() - t0, 2),
        "history": history,
    }
    with open(os.path.join(args.out_dir, "p1_sft_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"[Done] Saved merged P1 SFT Answerer to: {merged_dir}", flush=True)


if __name__ == "__main__":
    main()
