#!/usr/bin/env python3
"""
Phase 2B Step 2: Train Qwen/Qwen3.5-0.8B 2-Pass Query Generation LoRA & Merge.

Trains on `phase2b_q2_train.jsonl` / `phase2b_q2_val.jsonl` using:
  - Base model: Qwen/Qwen3.5-0.8B (rev 2fc06364715b967f1860aea9cf38778875588b17)
  - Chat template with enable_thinking=False, user-only message (no system prompt)
  - Target-only loss masking (prompt tokens set to -100)
  - LoRA (r=16, alpha=32, All-Linear, lr=2e-4, 1 epoch)
  - Evaluates Val Target Loss periodically and merges the best checkpoint into a standalone model.

Compliance (Rule 6.2): Never prints raw prompts/targets/QA text during training.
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

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

BASE_MODEL = "Qwen/Qwen3.5-0.8B"
BASE_REVISION = "2fc06364715b967f1860aea9cf38778875588b17"


def build_tokenized_example(tokenizer, prompt, target, max_len=1536):
    """Build (input_ids, attention_mask, labels) with prompt masked as -100."""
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
    labels = [-100] * p_len + full_ids[p_len:]
    if len(labels) == p_len:
        # Ensure at least 1 supervised token if truncated
        return None
    return {
        "input_ids": full_ids,
        "attention_mask": [1] * len(full_ids),
        "labels": labels,
        "full_labels": list(full_ids),
    }


def load_jsonl(path):
    items = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                items.append(json.loads(line))
    return items


def run_self_test():
    class MockTok:
        eos_token = "<eos>"
        def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False):
            return f"<user>{msgs[0]['content']}<assistant>"
        def __call__(self, text, add_special_tokens=False, truncation=False, max_length=1536):
            # 1 char = 1 token id for deterministic unit test
            ids = [ord(c) for c in text][:max_length]
            return {"input_ids": ids}

    ex = build_tokenized_example(MockTok(), "質問テスト", "NONE", max_len=512)
    assert ex is not None
    n_masked = sum(1 for x in ex["labels"] if x == -100)
    n_sup = sum(1 for x in ex["labels"] if x != -100)
    assert n_masked == len("<user>質問テスト<assistant>")
    assert n_sup == len("NONE<eos>")
    print("PHASE2B_TRAIN_SELF_TEST_PASSED", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Train Phase 2B Q2-Generation LoRA")
    parser.add_argument(
        "--data_dir",
        default="/content/drive/MyDrive/llm2026-final/4. Q2 LoRA (Phase2b)/sft_data",
    )
    parser.add_argument(
        "--out_dir",
        default="/content/drive/MyDrive/llm2026-final/4. Q2 LoRA (Phase2b)/q2_lora_model",
    )
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--grad_accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--max_len", type=int, default=1536)
    parser.add_argument("--eval_steps", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--self_test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        run_self_test()
        return

    import torch
    from torch.utils.data import Dataset, DataLoader
    from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup
    from peft import LoraConfig, TaskType, get_peft_model

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)
    ckpt_full_dir = os.path.join(args.out_dir, "_best_adapter_full")
    ckpt_target_dir = os.path.join(args.out_dir, "_best_adapter_target")
    merged_full_dir = os.path.join(args.out_dir, "merged_best_full_loss")
    merged_target_dir = os.path.join(args.out_dir, "merged_best_target_loss")

    train_raw = load_jsonl(os.path.join(args.data_dir, "phase2b_q2_train.jsonl"))
    val_raw = load_jsonl(os.path.join(args.data_dir, "phase2b_q2_val.jsonl"))
    print(f"[Train2B] Loaded train={len(train_raw)}, val={len(val_raw)}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, revision=BASE_REVISION)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    train_ex = [x for r in train_raw if (x := build_tokenized_example(tokenizer, r["prompt"], r["target"], args.max_len)) is not None]
    val_ex = [x for r in val_raw if (x := build_tokenized_example(tokenizer, r["prompt"], r["target"], args.max_len)) is not None]
    print(f"[Train2B] Tokenized train={len(train_ex)}, val={len(val_ex)}", flush=True)

    class ListDS(Dataset):
        def __init__(self, data):
            self.data = data
        def __len__(self):
            return len(self.data)
        def __getitem__(self, idx):
            return self.data[idx]

    pad_id = tokenizer.pad_token_id

    def collate_fn(batch):
        max_l = max(len(b["input_ids"]) for b in batch)
        input_ids, attn, labels, full_labels = [], [], [], []
        for b in batch:
            pad_n = max_l - len(b["input_ids"])
            input_ids.append(b["input_ids"] + [pad_id] * pad_n)
            attn.append(b["attention_mask"] + [0] * pad_n)
            labels.append(b["labels"] + [-100] * pad_n)
            full_labels.append(b["full_labels"] + [-100] * pad_n)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attn, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
            "full_labels": torch.tensor(full_labels, dtype=torch.long),
        }

    train_loader = DataLoader(ListDS(train_ex), batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(ListDS(val_ex), batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn)

    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if use_bf16 else torch.float16
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[Train2B] Loading {BASE_MODEL} (dtype={dtype}, device={device})...", flush=True)

    model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, revision=BASE_REVISION, torch_dtype=dtype)
    model.gradient_checkpointing_enable()
    lora_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules="all-linear",
    )
    # Guard against Colab's preinstalled torchao 0.10.0 triggering peft version error
    try:
        import peft.import_utils as _peft_imp
        import peft.tuners.lora.torchao as _peft_tao
        _peft_imp.is_torchao_available = lambda: False
        _peft_tao.is_torchao_available = lambda: False
    except Exception:
        pass

    model = get_peft_model(model, lora_cfg).to(device)
    model.print_trainable_parameters()

    total_opt_steps = max(1, math.ceil(len(train_loader) / args.grad_accum) * args.epochs)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=max(10, int(0.05 * total_opt_steps)), num_training_steps=total_opt_steps)

    def evaluate_val_losses():
        model.eval()
        tot_target_loss, tot_target_toks = 0.0, 0
        tot_full_loss, tot_full_toks = 0.0, 0
        loss_fct = torch.nn.CrossEntropyLoss(ignore_index=-100, reduction="sum")
        with torch.inference_mode():
            for batch in val_loader:
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                t_labels = batch["labels"].to(device)
                f_labels = batch["full_labels"].to(device)
                with torch.amp.autocast("cuda", dtype=dtype, enabled=(device == "cuda")):
                    logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
                shift_logits = logits[:, :-1, :].contiguous().float()
                shift_t = t_labels[:, 1:].contiguous()
                shift_f = f_labels[:, 1:].contiguous()

                n_t = int((shift_t != -100).sum().item())
                if n_t > 0:
                    tot_target_loss += float(loss_fct(shift_logits.view(-1, shift_logits.size(-1)), shift_t.view(-1)).item())
                    tot_target_toks += n_t
                n_f = int((shift_f != -100).sum().item())
                if n_f > 0:
                    tot_full_loss += float(loss_fct(shift_logits.view(-1, shift_logits.size(-1)), shift_f.view(-1)).item())
                    tot_full_toks += n_f
        model.train()
        return (tot_full_loss / max(1, tot_full_toks)), (tot_target_loss / max(1, tot_target_toks))

    best_full_loss = float("inf")
    best_full_step = 0
    best_target_loss = float("inf")
    best_target_step = 0
    global_step = 0
    history = []
    t0 = time.time()

    model.train()
    optimizer.zero_grad()
    for ep in range(args.epochs):
        for step_idx, batch in enumerate(train_loader, 1):
            model_inputs = {
                "input_ids": batch["input_ids"].to(device),
                "attention_mask": batch["attention_mask"].to(device),
                "labels": batch["labels"].to(device),
            }
            with torch.amp.autocast("cuda", dtype=dtype, enabled=(device == "cuda")):
                loss = model(**model_inputs).loss / args.grad_accum
            loss.backward()

            if step_idx % args.grad_accum == 0 or step_idx == len(train_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                global_step += 1

                if global_step % 25 == 0:
                    print(f"  [Step {global_step}/{total_opt_steps}] train_loss={loss.item() * args.grad_accum:.4f} ({time.time() - t0:.1f}s)", flush=True)

                if global_step % args.eval_steps == 0 or global_step == total_opt_steps:
                    val_full, val_target = evaluate_val_losses()
                    history.append({
                        "step": global_step,
                        "val_full_loss": round(val_full, 5),
                        "val_target_loss": round(val_target, 5),
                    })
                    print(
                        f"  [Eval @ step {global_step}] val_full={val_full:.5f} (best={best_full_loss:.5f}) | "
                        f"val_target={val_target:.5f} (best={best_target_loss:.5f})",
                        flush=True,
                    )
                    if val_full < best_full_loss:
                        best_full_loss = val_full
                        best_full_step = global_step
                        if os.path.isdir(ckpt_full_dir):
                            shutil.rmtree(ckpt_full_dir)
                        model.save_pretrained(ckpt_full_dir)
                    if val_target < best_target_loss:
                        best_target_loss = val_target
                        best_target_step = global_step
                        if os.path.isdir(ckpt_target_dir):
                            shutil.rmtree(ckpt_target_dir)
                        model.save_pretrained(ckpt_target_dir)

    print(
        f"[Train2B] Finished in {time.time() - t0:.1f}s. "
        f"Best Full: step={best_full_step} ({best_full_loss:.5f}) | "
        f"Best Target: step={best_target_step} ({best_target_loss:.5f})",
        flush=True,
    )

    # Reload base + merge BOTH best adapters
    del model, optimizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    from peft import PeftModel
    for label, adp_dir, out_m_dir in [
        ("best_full_loss", ckpt_full_dir, merged_full_dir),
        ("best_target_loss", ckpt_target_dir, merged_target_dir),
    ]:
        base = AutoModelForCausalLM.from_pretrained(BASE_MODEL, revision=BASE_REVISION, torch_dtype=dtype)
        peft_model = PeftModel.from_pretrained(base, adp_dir)
        merged = peft_model.merge_and_unload()
        if os.path.isdir(out_m_dir):
            shutil.rmtree(out_m_dir)
        merged.save_pretrained(out_m_dir)
        tokenizer.save_pretrained(out_m_dir)
        print(f"[Merge] Saved {label} -> {out_m_dir}", flush=True)
        del base, peft_model, merged
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    meta = {
        "base_model": BASE_MODEL,
        "base_revision": BASE_REVISION,
        "best_full_step": best_full_step,
        "best_val_full_loss": round(best_full_loss, 5),
        "best_target_step": best_target_step,
        "best_val_target_loss": round(best_target_loss, 5),
        "history": history,
    }
    with open(os.path.join(args.out_dir, "train_summary.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(f"[Done] Train summary saved to: {args.out_dir}/train_summary.json", flush=True)


if __name__ == "__main__":
    main()
