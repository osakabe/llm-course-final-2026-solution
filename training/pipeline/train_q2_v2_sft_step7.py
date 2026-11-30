#!/usr/bin/env python3
"""
Phase 7 Step 7 Stage 2: Train Q2 v2 SFT Model (Rejection-Sampled + Balanced NONE).

Trains from base Qwen/Qwen3.5-0.8B (or optional --init_model_dir) on `q2_v2_sft_train.jsonl`
and `q2_v2_sft_val.jsonl` prepared by `prepare_q2_v2_step7.py`:
  - Prompt tokens masked with -100; target-only cross-entropy loss (max_len=1536).
  - Length-bucketed mini-batches (`batch_size=8, grad_accum=2`, effective bs=16).
  - BF16 + SDPA on G4, LoRA r=16 / alpha=32, lr=1.5e-4, 2 epochs.
  - Saves best val-loss checkpoint merged into `merged_q2_v2_sft_model` with native
    `Qwen3_5ForConditionalGeneration` config repair for vLLM compatibility.

Compliance (Rule 6.2): Never prints raw QA text or targets.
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
HANDOFF_SCRIPTS_DIR = "/content/drive/MyDrive/llm2026-final/antigravity20261118/0_handoff/scripts"
LOCAL_HANDOFF_DIR = r"g:\マイドライブ\llm2026-final\antigravity20261118\0_handoff\scripts"
for _p in (SCRIPT_DIR, HANDOFF_SCRIPTS_DIR, LOCAL_HANDOFF_DIR):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

from train_phase2b_q2_lora import BASE_MODEL, BASE_REVISION, build_tokenized_example, load_jsonl
from train_p1_answerer_sft import make_length_bucket_batches
from train_answerer_v2_step6 import (
    disable_peft_torchao,
    finalize_qwen_model_dir,
    resolve_model_ref,
)
from upload_phase6_hf import fetch_base_qwen_config


def run_self_test() -> None:
    class MockTok:
        eos_token = "<eos>"
        def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False):
            return f"<u:{msgs[0]['content']}>"
        def __call__(self, text, add_special_tokens=False, truncation=False, max_length=1536):
            return {"input_ids": [ord(c) for c in text][:max_length]}

    ex1 = build_tokenized_example(MockTok(), "質問1\n文脈", "東京 観光", max_len=512)
    ex2 = build_tokenized_example(MockTok(), "質問2\n文脈", "NONE", max_len=512)
    assert ex1 is not None and ex2 is not None
    assert sum(1 for x in ex2["labels"] if x != -100) == len("NONE<eos>")
    batches = make_length_bucket_batches([ex1, ex2] * 4, batch_size=2, shuffle=True, seed=42)
    assert len(batches) == 4
    print("TRAIN_Q2_V2_SFT_STEP7_SELF_TEST_PASSED", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 7 Step 7 Stage 2: Q2 v2 SFT")
    parser.add_argument(
        "--data_dir",
        default="/content/drive/MyDrive/llm2026-final/Productions20261118/Phase7_Next_Steps/q2_v2_data",
    )
    parser.add_argument(
        "--out_dir",
        default="/content/drive/MyDrive/llm2026-final/Productions20261118/Phase7_Next_Steps/q2_v2_sft_model",
    )
    parser.add_argument("--init_model_dir", default="")
    parser.add_argument("--init_revision", default="")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--grad_accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1.5e-4)
    parser.add_argument("--lora_r", type=int, default=16)
    parser.add_argument("--lora_alpha", type=int, default=32)
    parser.add_argument("--max_len", type=int, default=1536)
    parser.add_argument("--eval_steps", type=int, default=200)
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
    ckpt_dir = os.path.join(args.out_dir, "_best_q2_sft_ckpt")
    merged_dir = os.path.join(args.out_dir, "merged_q2_v2_sft_model")

    init_model, init_rev = resolve_model_ref(args.init_model_dir, args.init_revision, BASE_MODEL, BASE_REVISION)
    print(f"[TrainQ2SFT] Init model: {init_model} (rev={init_rev})", flush=True)

    train_raw = load_jsonl(os.path.join(args.data_dir, "q2_v2_sft_train.jsonl"))
    val_raw = load_jsonl(os.path.join(args.data_dir, "q2_v2_sft_val.jsonl"))
    print(f"[TrainQ2SFT] Raw rows: train={len(train_raw):,}, val={len(val_raw):,}", flush=True)

    tok_kw = {"revision": init_rev} if init_rev else {}
    tokenizer = AutoTokenizer.from_pretrained(init_model, **tok_kw)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id

    train_ex = [
        x for r in train_raw
        if (x := build_tokenized_example(tokenizer, r["prompt"], r["target"], args.max_len)) is not None
    ]
    val_ex = [
        x for r in val_raw
        if (x := build_tokenized_example(tokenizer, r["prompt"], r["target"], args.max_len)) is not None
    ]
    print(f"[TrainQ2SFT] Tokenized: train={len(train_ex):,}, val={len(val_ex):,}", flush=True)

    def collate_indices(examples: Sequence[Dict[str, Any]], idxs: Sequence[int]) -> Dict[str, Any]:
        max_l = max(len(examples[i]["input_ids"]) for i in idxs)
        in_ids, attn, labels = [], [], []
        for i in idxs:
            b = examples[i]
            pn = max_l - len(b["input_ids"])
            in_ids.append(b["input_ids"] + [pad_id] * pn)
            attn.append(b["attention_mask"] + [0] * pn)
            labels.append(b["labels"] + [-100] * pn)
        return {
            "input_ids": torch.tensor(in_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attn, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }

    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if use_bf16 else torch.float16
    device = "cuda" if torch.cuda.is_available() else "cpu"

    try:
        base_model = AutoModelForCausalLM.from_pretrained(
            init_model, torch_dtype=dtype, attn_implementation="sdpa", **tok_kw
        )
    except Exception:
        base_model = AutoModelForCausalLM.from_pretrained(init_model, torch_dtype=dtype, **tok_kw)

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

    def evaluate_val() -> float:
        model.eval()
        tot_loss, tot_tok = 0.0, 0
        vbatches = make_length_bucket_batches(val_ex, args.batch_size, shuffle=False)
        with torch.inference_mode():
            for idxs in vbatches:
                b = collate_indices(val_ex, idxs)
                in_ids = b["input_ids"].to(device, non_blocking=True)
                attn = b["attention_mask"].to(device, non_blocking=True)
                lbls = b["labels"].to(device, non_blocking=True)
                with torch.amp.autocast("cuda", dtype=dtype, enabled=(device == "cuda")):
                    out = model(input_ids=in_ids, attention_mask=attn, labels=lbls, use_cache=False)
                n_sup = int((lbls[:, 1:] != -100).sum().item())
                tot_loss += float(out.loss.item()) * max(1, n_sup)
                tot_tok += max(1, n_sup)
        model.train()
        return tot_loss / max(1, tot_tok)

    steps_per_ep = math.ceil(math.ceil(len(train_ex) / args.batch_size) / args.grad_accum)
    total_opt_steps = max(1, steps_per_ep * args.epochs)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=max(10, int(0.05 * total_opt_steps)), num_training_steps=total_opt_steps
    )

    t0 = time.time()
    best_val_loss = evaluate_val()
    best_step = 0
    if os.path.isdir(ckpt_dir):
        shutil.rmtree(ckpt_dir)
    model.save_pretrained(ckpt_dir)
    history = [{"step": 0, "val_loss": round(best_val_loss, 5)}]
    print(f"  [Eval @ step 0 (init)] val_loss={best_val_loss:.5f}", flush=True)

    global_step = 0
    model.train()
    optimizer.zero_grad(set_to_none=True)
    for ep in range(args.epochs):
        batches = make_length_bucket_batches(train_ex, args.batch_size, shuffle=True, seed=args.seed + ep)
        for step_idx, b_idxs in enumerate(batches, 1):
            b = collate_indices(train_ex, b_idxs)
            in_ids = b["input_ids"].to(device, non_blocking=True)
            attn = b["attention_mask"].to(device, non_blocking=True)
            lbls = b["labels"].to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=dtype, enabled=(device == "cuda")):
                loss = model(input_ids=in_ids, attention_mask=attn, labels=lbls, use_cache=False).loss
                loss = loss / args.grad_accum
            loss.backward()

            if step_idx % args.grad_accum == 0 or step_idx == len(batches):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

                if global_step % 50 == 0:
                    print(
                        f"  [Ep {ep + 1}/{args.epochs} Step {global_step}/{total_opt_steps}] "
                        f"train_loss={float(loss.item()) * args.grad_accum:.5f} ({time.time() - t0:.1f}s)",
                        flush=True,
                    )
                if args.eval_steps > 0 and global_step % args.eval_steps == 0:
                    vl = evaluate_val()
                    history.append({"step": global_step, "val_loss": round(vl, 5)})
                    tag = ""
                    if vl < best_val_loss:
                        best_val_loss = vl
                        best_step = global_step
                        if os.path.isdir(ckpt_dir):
                            shutil.rmtree(ckpt_dir)
                        model.save_pretrained(ckpt_dir)
                        tag = " *BEST*"
                    print(f"  [Eval @ step {global_step}] val_loss={vl:.5f}{tag}", flush=True)

    vl = evaluate_val()
    history.append({"step": global_step, "val_loss": round(vl, 5)})
    if vl < best_val_loss:
        best_val_loss = vl
        best_step = global_step
        if os.path.isdir(ckpt_dir):
            shutil.rmtree(ckpt_dir)
        model.save_pretrained(ckpt_dir)
        print(f"  [Eval @ final step {global_step}] val_loss={vl:.5f} *BEST*", flush=True)

    # Merge best adapter into clean standalone model
    del model, base_model, optimizer, scheduler
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print(f"[TrainQ2SFT] Merging best checkpoint (step={best_step}, val_loss={best_val_loss:.5f})...", flush=True)
    merge_base = AutoModelForCausalLM.from_pretrained(init_model, torch_dtype=dtype, **tok_kw)
    peft_best = PeftModel.from_pretrained(merge_base, ckpt_dir)
    merged = peft_best.merge_and_unload()
    if os.path.isdir(merged_dir):
        shutil.rmtree(merged_dir)
    os.makedirs(merged_dir, exist_ok=True)
    merged.save_pretrained(merged_dir, safe_serialization=True)
    tokenizer.save_pretrained(merged_dir)
    base_cond_cfg = fetch_base_qwen_config()
    finalize_qwen_model_dir(merged_dir, base_cond_cfg, ref_dir=merged_dir)

    summary = {
        "init_model": init_model,
        "init_revision": init_rev,
        "train_count": len(train_ex),
        "val_count": len(val_ex),
        "best_step": best_step,
        "best_val_loss": round(best_val_loss, 5),
        "history": history,
        "merged_dir": merged_dir,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    with open(os.path.join(args.out_dir, "q2_v2_sft_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"[Done] Saved Q2 v2 SFT model to {merged_dir} ({summary['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
