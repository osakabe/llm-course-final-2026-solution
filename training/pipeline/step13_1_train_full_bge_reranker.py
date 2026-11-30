#!/usr/bin/env python3
"""
Phase 13 Production Step 13.1: Full Fine-Tuning of `BAAI/bge-reranker-v2-m3` (`953dc6f6`).

Scales Pilot 13B (+8.20pt val_top1_acc on 8k groups) to the FULL Phase 2a false-negative-cleaned
training dataset (`p2_reranker_train.jsonl`, 49,876 groups) with held-out validation
(`p2_reranker_val.jsonl`, 1,000 groups) using Listwise InfoNCE + MarginMSE compound loss.

Saves best checkpoint to:
  `step13_1_full_bge_out/best_ft_bge_reranker`

Compliance (Rule 6.2): Never prints or logs raw QA text, titles, or chunk contents.
"""

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
import gc
import json
import math
import random
import shutil
import sys
import time
import warnings
from typing import Any, Dict, List

warnings.filterwarnings("ignore", category=UserWarning)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
for _cand_dir in (
    _THIS_DIR,
    os.path.abspath(os.path.join(_THIS_DIR, "..", "..", "antigravity20261118", "0_handoff", "scripts")),
    "/content/drive/MyDrive/llm2026-final/antigravity20261118/0_handoff/scripts",
    "/content/drive/MyDrive/llm2026-final/Productions20261118/Phase2_Retrieval_LTR/Phase2a_train_p2_reranker",
):
    if os.path.isdir(_cand_dir) and _cand_dir not in sys.path:
        sys.path.append(_cand_dir)

from pilot_step13b_ft_bge_reranker import (  # noqa: E402
    BASE_BGE_ID,
    BASE_BGE_REV,
    sample_stratified_reranker_groups,
)
from train_p2_reranker import (  # noqa: E402
    RerankerGroupDataset,
    collate_reranker_groups,
    compute_compound_loss,
    evaluate_validation,
    load_groups,
)


def run_self_test() -> None:
    import torch

    rows = [
        {"task_id": f"t{i}", "q_type": "bridge_strict", "query": "Q", "pos_text": "P", "negatives": [{"text": "N", "teacher_z": -1.0}]}
        for i in range(12)
    ]
    samp = sample_stratified_reranker_groups(rows, max_groups=0, seed=42)
    assert len(samp) == 12
    logits = torch.tensor([[2.2], [0.3], [-1.1], [1.4], [0.2], [-0.8]], dtype=torch.float32, requires_grad=True)
    vmask = torch.ones((2, 3), dtype=torch.bool)
    tz = torch.tensor([[2.0, 0.0, -1.5], [1.0, 0.2, -1.0]], dtype=torch.float32)
    loss, nce, mse = compute_compound_loss(logits, vmask, tz, 2, 3)
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(nce) and torch.isfinite(mse)
    print("STEP13_1_TRAIN_FULL_BGE_RERANKER_SELF_TEST_PASSED", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 13.1: Full Fine-Tune BGE-reranker-v2-m3")
    parser.add_argument(
        "--train_file",
        default="/content/drive/MyDrive/llm2026-final/Productions20261118/Phase2_Retrieval_LTR/Phase2a_train_p2_reranker/p2_reranker_data/p2_reranker_train.jsonl",
    )
    parser.add_argument(
        "--val_file",
        default="/content/drive/MyDrive/llm2026-final/Productions20261118/Phase2_Retrieval_LTR/Phase2a_train_p2_reranker/p2_reranker_data/p2_reranker_val.jsonl",
    )
    parser.add_argument(
        "--out_dir",
        default="/content/drive/MyDrive/llm2026-final/Productions20261118/Phase7_Next_Steps/step13_1_full_bge_out",
    )
    parser.add_argument("--max_train_groups", type=int, default=0, help="0 = use all train groups (49,876)")
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--grad_accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1.5e-5)
    parser.add_argument("--max_length", type=int, default=512)
    parser.add_argument("--max_negatives", type=int, default=11)
    parser.add_argument("--eval_steps", type=int, default=250)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--self_test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        run_self_test()
        return

    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_cosine_schedule_with_warmup

    t0 = time.time()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)
    best_bge_dir = os.path.join(args.out_dir, "best_ft_bge_reranker")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if use_bf16 else (torch.float16 if torch.cuda.is_available() else torch.float32)

    all_train = load_groups(args.train_file)
    train_rows = sample_stratified_reranker_groups(all_train, args.max_train_groups, seed=args.seed)
    val_rows = load_groups(args.val_file)
    print(f"[Step13.1 Full BGE] Loaded train={len(train_rows):,} (raw={len(all_train):,}), val={len(val_rows):,}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(BASE_BGE_ID, revision=BASE_BGE_REV)
    try:
        model = AutoModelForSequenceClassification.from_pretrained(
            BASE_BGE_ID, revision=BASE_BGE_REV, torch_dtype=dtype, attn_implementation="sdpa",
        ).to(device)
    except Exception:
        model = AutoModelForSequenceClassification.from_pretrained(
            BASE_BGE_ID, revision=BASE_BGE_REV, torch_dtype=dtype,
        ).to(device)

    init_val = evaluate_validation(
        model, val_rows, tokenizer, device,
        batch_size=args.batch_size, max_length=args.max_length, max_negatives=args.max_negatives,
        temperature=1.0, alpha_mse=0.5, teacher_scale=2.0,
    )
    print(f"[Step13.1 Init Val (Base BGE)] {init_val}", flush=True)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    train_ds = RerankerGroupDataset(train_rows, max_negatives=args.max_negatives, is_train=True)
    steps_per_ep = math.ceil(len(train_ds) / args.batch_size)
    total_micro = int(math.ceil(steps_per_ep * args.epochs))
    total_opt = max(1, total_micro // args.grad_accum)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    scheduler = get_cosine_schedule_with_warmup(optimizer, max(10, int(0.08 * total_opt)), total_opt)

    best_score = (init_val["val_top1_acc"], init_val["val_mrr"], -init_val["val_loss"])
    best_metrics: Dict[str, Any] = {"step": 0, **init_val}
    shutil.rmtree(best_bge_dir, ignore_errors=True)
    model.save_pretrained(best_bge_dir)
    tokenizer.save_pretrained(best_bge_dir)
    history: List[Dict[str, Any]] = [{"step": 0, **init_val}]

    model.train()
    optimizer.zero_grad(set_to_none=True)
    g_micro, g_step = 0, 0
    run_l, run_n = 0.0, 0
    indices = list(range(len(train_ds)))
    while g_micro < total_micro:
        random.shuffle(indices)
        for s in range(0, len(indices), args.batch_size):
            if g_micro >= total_micro:
                break
            b_items = [train_ds[i] for i in indices[s : s + args.batch_size]]
            col = collate_reranker_groups(b_items, tokenizer, max_length=args.max_length, max_negatives=args.max_negatives)
            enc = {k: v.to(device) for k, v in col["enc"].items()}
            with torch.amp.autocast("cuda", dtype=dtype, enabled=(device.type == "cuda")):
                logits = model(**enc).logits
                loss, _, _ = compute_compound_loss(
                    logits, col["valid_mask"].to(device), col["teacher_zs"].to(device),
                    col["batch_size"], col["width"], temperature=1.0, alpha_mse=0.5, teacher_scale=2.0,
                )
            (loss / args.grad_accum).backward()
            run_l += float(loss.item())
            run_n += 1
            g_micro += 1

            if g_micro % args.grad_accum == 0 or g_micro >= total_micro:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                g_step += 1
                if g_step % 50 == 0:
                    print(f"  [Full-BGE Step {g_step}/{total_opt}] loss={run_l / max(1, run_n):.4f} ({time.time() - t0:.1f}s)", flush=True)
                    run_l, run_n = 0.0, 0
                if args.eval_steps > 0 and (g_step % args.eval_steps == 0 or g_micro >= total_micro):
                    vm = evaluate_validation(
                        model, val_rows, tokenizer, device,
                        batch_size=args.batch_size, max_length=args.max_length, max_negatives=args.max_negatives,
                        temperature=1.0, alpha_mse=0.5, teacher_scale=2.0,
                    )
                    row = {"step": g_step, **vm}
                    history.append(row)
                    sc = (vm["val_top1_acc"], vm["val_mrr"], -vm["val_loss"])
                    tag = ""
                    if sc > best_score:
                        best_score = sc
                        best_metrics = row
                        shutil.rmtree(best_bge_dir, ignore_errors=True)
                        model.save_pretrained(best_bge_dir)
                        tokenizer.save_pretrained(best_bge_dir)
                        tag = " *BEST*"
                    print(f"  [Eval @ step {g_step}] {vm}{tag}", flush=True)

    del model, tokenizer, optimizer, scheduler
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    summary = {
        "base_model": BASE_BGE_ID,
        "base_revision": BASE_BGE_REV,
        "train_groups": len(train_rows),
        "val_groups": len(val_rows),
        "total_opt_steps": total_opt,
        "init_val": init_val,
        "best_val": best_metrics,
        "history": history,
        "best_bge_dir": best_bge_dir,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    out_json = os.path.join(args.out_dir, "step13_1_summary.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"\n[Done] Step 13.1 Full FT-BGE complete ({time.time() - t0:.1f}s) -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
