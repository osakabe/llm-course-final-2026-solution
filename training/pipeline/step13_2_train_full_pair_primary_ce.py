#!/usr/bin/env python3
"""
Phase 13 Production Step 13.2: Full Training of Ordered `Ruri-Pair-Primary-CE` (`max_length=768`).

Scales Pilot 13C-B (+14.00pt val_top1_acc on 6k groups) to ALL clean eval-title-disjoint 2-hop
items in `rag_ltr_train_pool.jsonl`, training `FT-Ruri-Reranker` (`best_ruri_reranker`) to score
ordered pairs `(Q1, [Bridge] + 関連資料: [Primary])` against order-reversed `(Primary, Bridge)`,
same-article siblings (`cid +- 1`), and BM25 hard negatives.

Saves best checkpoint to:
  `step13_2_full_pair_ce_out/best_pair_primary_ce`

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
    "/content/drive/MyDrive/llm2026-final/Productions20261118/Phase3_train_answerer_model/Phase3_train_p1_answerer",
):
    if os.path.isdir(_cand_dir) and _cand_dir not in sys.path:
        sys.path.append(_cand_dir)

from pilot_step13c_pair_ce_and_08b_listwise import build_ordered_pair_groups  # noqa: E402
from pilot_step14a_fresh_08b_8k_ablation import ensure_local_bm25_and_chunks  # noqa: E402
from prepare_answerer_v2_step6 import _resolve_ruri_reranker_spec, extract_eval_titles  # noqa: E402
from prepare_answerer_v3_step8 import resolve_existing_path  # noqa: E402
from train_p2_reranker import (  # noqa: E402
    RerankerGroupDataset,
    collate_reranker_groups,
    compute_compound_loss,
    evaluate_validation,
)


def run_self_test() -> None:
    import torch

    logits = torch.tensor([[2.0], [-0.5], [-1.0], [1.8], [-0.2], [-1.2]], dtype=torch.float32, requires_grad=True)
    vmask = torch.ones((2, 3), dtype=torch.bool)
    tz = torch.tensor([[3.0, 0.6, -1.5], [3.0, 0.6, -2.2]], dtype=torch.float32)
    loss, nce, mse = compute_compound_loss(logits, vmask, tz, 2, 3)
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(nce) and torch.isfinite(mse)
    print("STEP13_2_TRAIN_FULL_PAIR_PRIMARY_CE_SELF_TEST_PASSED", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 13.2: Full Training Ordered Ruri-Pair-Primary-CE")
    parser.add_argument(
        "--train_pool",
        default="/content/drive/MyDrive/llm2026-final/Productions20261118/Phase1_Data_Synthesis/Phase1i_prepare_v3_train_pool/production_v3_train_splits/rag_ltr_train_pool.jsonl",
    )
    parser.add_argument(
        "--eval_b",
        default="/content/drive/MyDrive/llm2026-final/Productions20261118/Phase4_train_p3_q2_grpo/Phase4_train_p3_q2_grpo/rag_eval_1200.jsonl",
    )
    parser.add_argument("--eval_nat", default="")
    parser.add_argument("--local_data", default="/content/rag_data")
    parser.add_argument(
        "--p2_ruri_dir",
        default="/content/drive/MyDrive/llm2026-final/Productions20261118/Phase3_train_answerer_model/Phase3_train_p1_answerer/p2_reranker_model/best_ruri_reranker",
    )
    parser.add_argument(
        "--out_dir",
        default="/content/drive/MyDrive/llm2026-final/Productions20261118/Phase7_Next_Steps/step13_2_full_pair_ce_out",
    )
    parser.add_argument("--max_train_groups", type=int, default=0, help="0 = use all clean 2-hop groups")
    parser.add_argument("--val_groups", type=int, default=600)
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--grad_accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1.5e-5)
    parser.add_argument("--max_length", type=int, default=768)
    parser.add_argument("--eval_steps", type=int, default=250)
    parser.add_argument("--download_if_missing", action="store_true", help="Auto-download chunks & BM25 index if missing (default ON unless --no_download)")
    parser.add_argument("--no_download", action="store_true", help="Fail instead of downloading missing chunks/BM25 index into --local_data")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--self_test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        run_self_test()
        return

    import torch
    from benchmark_rag_retrieval import RERANKER_CONFIGS
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_cosine_schedule_with_warmup

    t0 = time.time()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)
    ensure_local_bm25_and_chunks(args.local_data, download_if_missing=not args.no_download)

    eval_nat_path = args.eval_nat or resolve_existing_path([
        "/content/drive/MyDrive/llm2026-final/Productions20261118/Phase7_Next_Steps/features_natural_core/natural_qa_matched_v1/eval_natural_core.jsonl",
        "/content/drive/MyDrive/llm2026-final/Productions20261118/Phase7_Next_Steps/natural_qa_matched_v1/eval_natural_core.jsonl",
    ])
    forb_titles = extract_eval_titles([args.eval_b, eval_nat_path])
    cap = args.max_train_groups if args.max_train_groups > 0 else 999999

    print(f"[Step13.2 Full Pair-CE] Building ordered (Bridge -> Primary) groups (cap={cap:,}, val={args.val_groups})...", flush=True)
    tr_groups, va_groups, g_stats = build_ordered_pair_groups(
        args.train_pool, forb_titles, args.local_data, max_train_groups=cap, val_groups=args.val_groups, seed=args.seed,
    )
    print(f"[Step13.2 Full Pair-CE] Group stats: {g_stats}", flush=True)

    ruri_spec = _resolve_ruri_reranker_spec(RERANKER_CONFIGS["ruri"], args.p2_ruri_dir)
    kw = {"revision": ruri_spec["revision"]} if ruri_spec.get("revision") else {}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16
    tok = AutoTokenizer.from_pretrained(ruri_spec["model"], **kw)
    model = AutoModelForSequenceClassification.from_pretrained(ruri_spec["model"], torch_dtype=dtype, **kw).to(device)

    init_v = evaluate_validation(
        model, va_groups, tok, device,
        batch_size=args.batch_size, max_length=args.max_length, max_negatives=8,
        temperature=1.0, alpha_mse=0.5, teacher_scale=2.0,
    )
    print(f"[Step13.2 Init Val (FT-Ruri Zero-shot)] {init_v}", flush=True)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    ds = RerankerGroupDataset(tr_groups, max_negatives=8, is_train=True)
    steps_per_ep = math.ceil(len(ds) / args.batch_size)
    total_micro = int(math.ceil(steps_per_ep * args.epochs))
    total_opt = max(1, total_micro // args.grad_accum)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    sch = get_cosine_schedule_with_warmup(opt, max(10, int(0.08 * total_opt)), total_opt)

    best_dir = os.path.join(args.out_dir, "best_pair_primary_ce")
    best_sc = (init_v["val_top1_acc"], init_v["val_mrr"], -init_v["val_loss"])
    best_vm: Dict[str, Any] = {"step": 0, **init_v}
    history: List[Dict[str, Any]] = [{"step": 0, **init_v}]
    shutil.rmtree(best_dir, ignore_errors=True)
    model.save_pretrained(best_dir)
    tok.save_pretrained(best_dir)

    model.train()
    opt.zero_grad(set_to_none=True)
    idxs = list(range(len(ds)))
    g_micro, g_step = 0, 0
    run_l, run_n = 0.0, 0
    while g_micro < total_micro:
        random.shuffle(idxs)
        for s in range(0, len(idxs), args.batch_size):
            if g_micro >= total_micro:
                break
            b_items = [ds[i] for i in idxs[s : s + args.batch_size]]
            col = collate_reranker_groups(b_items, tok, max_length=args.max_length, max_negatives=8)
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
                opt.step()
                sch.step()
                opt.zero_grad(set_to_none=True)
                g_step += 1
                if g_step % 50 == 0:
                    print(f"  [Full-PairCE Step {g_step}/{total_opt}] loss={run_l / max(1, run_n):.4f} ({time.time() - t0:.1f}s)", flush=True)
                    run_l, run_n = 0.0, 0
                if args.eval_steps > 0 and (g_step % args.eval_steps == 0 or g_micro >= total_micro):
                    vm = evaluate_validation(
                        model, va_groups, tok, device,
                        batch_size=args.batch_size, max_length=args.max_length, max_negatives=8,
                        temperature=1.0, alpha_mse=0.5, teacher_scale=2.0,
                    )
                    row = {"step": g_step, **vm}
                    history.append(row)
                    sc = (vm["val_top1_acc"], vm["val_mrr"], -vm["val_loss"])
                    tag = ""
                    if sc > best_sc:
                        best_sc = sc
                        best_vm = row
                        shutil.rmtree(best_dir, ignore_errors=True)
                        model.save_pretrained(best_dir)
                        tok.save_pretrained(best_dir)
                        tag = " *BEST*"
                    print(f"  [Eval @ step {g_step}] {vm}{tag}", flush=True)

    del model, tok, opt, sch
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    out_json = os.path.join(args.out_dir, "step13_2_summary.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(
            {
                "group_stats": g_stats,
                "total_opt_steps": total_opt,
                "init_val": init_v,
                "best_val": best_vm,
                "history": history,
                "best_dir": best_dir,
                "elapsed_sec": round(time.time() - t0, 2),
            },
            f,
            ensure_ascii=False,
            indent=2,
        )
    print(f"\n[Done] Step 13.2 Full Pair-Primary-CE complete ({time.time() - t0:.1f}s) -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
