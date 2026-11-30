#!/usr/bin/env python3
"""
Phase 15 Step 2: Clean From-Scratch 53k Native `L_plus_K10_Cap6` SFT + Cross-Trajectory WiSE-FT Soup Sweep.

Trains a fresh `Qwen/Qwen3.5-0.8B` (`2fc06364`) for 1 full cosine-decay epoch directly on the
53k native `L_plus_K10_Cap6` pool (`step15_1_prep_full50k_lplus.py`) while enforcing strict
Basin Alignment with `FooterFull_Seed42` (same base rev, `seed=42`, `r=16, alpha=32, all-linear`):
  1. Mild Critical-Token SFT weights (`syntax=0.50, answer=1.50, cid_prefix=1.50, cid_suffix=4.50`),
     1 full epoch cosine decay (`lr=1.5e-4, bs=4, grad_accum=4`).
  2. Fast `val_loss` + `tok_cid_acc` tracking before `0.60 * total_steps`, then full greedy
     `val_joint + val_reward` (`grpo_val`) checkpoint selection over `0.60 - 1.00 epoch`.
  3. Merges best adapter and evaluates a 5-point Cross-Trajectory WiSE-FT Soup sweep against
     `Soup_14F_50_14E_50` (`100:0 / 70:30 / 50:50 / 35:65 / 20:80 / 0:100`) plus optional
     `FooterFull_Seed42` 50/50 Soup on all 1,650 Dual-Axis items (`L_plus_K10_Cap6`).

Compliance (Rule 6.2): Never prints or logs raw QA text, titles, or chunk contents.
"""

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")

import argparse
import json
import math
import random
import shutil
import sys
import time
import warnings
from typing import Any, Dict, List, Sequence, Tuple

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

from benchmark_rag_retrieval import free_gpu  # noqa: E402
from pilot_step14a_fresh_08b_8k_ablation import ensure_local_bm25_and_chunks  # noqa: E402
from prepare_answerer_v2_step6 import DEFAULT_P2_RURI_RERANKER, load_jsonl  # noqa: E402
from prepare_answerer_v3_step8 import resolve_existing_path  # noqa: E402
from step14d_2_train_lplus_sft_grpo import (  # noqa: E402
    _score_grpo_val_rows,
    build_critical_weighted_example,
    build_lplus_m25_eval_bundle,
    evaluate_models_lplus_m25,
)
from train_answerer_v2_step6 import (  # noqa: E402
    compute_weighted_loss,
    disable_peft_torchao,
    finalize_qwen_model_dir,
)
from train_answerer_v3_grpo_step8 import build_wise_ft_soup_ans, format_chat_prompt  # noqa: E402
from train_p1_answerer_sft import make_length_bucket_batches  # noqa: E402
from upload_phase6_hf import BASE_QWEN_ID, BASE_QWEN_REV, fetch_base_qwen_config  # noqa: E402


def compute_sft_selection_score(val_em: float, val_cid_acc: float, val_reward: float) -> Tuple[float, float]:
    """Compute `(val_joint, sel_score)` used for late-epoch checkpoint selection."""
    val_joint = round(0.5 * (float(val_em) + float(val_cid_acc)), 4)
    sel_score = round(0.5 * val_joint + 0.5 * float(val_reward), 4)
    return val_joint, sel_score


def train_fresh_50k_lplus_sft(
    args: argparse.Namespace,
    sft_train_rows: Sequence[Dict[str, Any]],
    sft_val_rows: Sequence[Dict[str, Any]],
    grpo_val_rows: Sequence[Dict[str, Any]],
    ckpt_dir: str,
    merged_dir: str,
) -> Tuple[int, float, List[Dict[str, Any]], Any]:
    """Train fresh LoRA SFT from RAW Qwen3.5-0.8B (`2fc06364`) and merge best late-epoch checkpoint."""
    import torch
    from peft import LoraConfig, PeftModel, TaskType, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

    tokenizer = AutoTokenizer.from_pretrained(BASE_QWEN_ID, revision=BASE_QWEN_REV)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id

    train_ex = [
        x for r in sft_train_rows
        if (x := build_critical_weighted_example(
            tokenizer, r["prompt"], r["target"], max_len=args.sft_max_len,
            syntax_w=args.syntax_weight, answer_w=args.answer_weight,
            cid_prefix_w=args.cid_prefix_w, cid_suffix_w=args.cid_suffix_w,
        )) is not None
    ]
    val_ex = [
        x for r in sft_val_rows
        if (x := build_critical_weighted_example(
            tokenizer, r["prompt"], r["target"], max_len=args.sft_max_len,
            syntax_w=args.syntax_weight, answer_w=args.answer_weight,
            cid_prefix_w=args.cid_prefix_w, cid_suffix_w=args.cid_suffix_w,
        )) is not None
    ]
    print(
        f"[Step15-SFT] Tokenized train={len(train_ex):,}, val={len(val_ex):,} "
        f"(lr={args.sft_lr}, w={args.syntax_weight}/{args.answer_weight}/{args.cid_prefix_w}/{args.cid_suffix_w})",
        flush=True,
    )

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

    # Match FooterFull_Seed42 initialization order & seeds strictly for Basin Alignment
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    try:
        base_model = AutoModelForCausalLM.from_pretrained(
            BASE_QWEN_ID, revision=BASE_QWEN_REV, torch_dtype=dtype, attn_implementation="sdpa",
        )
    except Exception:
        base_model = AutoModelForCausalLM.from_pretrained(
            BASE_QWEN_ID, revision=BASE_QWEN_REV, torch_dtype=dtype,
        )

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
    warmup_steps = max(10, int(args.warmup_ratio * total_steps))

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.sft_lr, weight_decay=0.01)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps,
    )

    def eval_sft_metrics(with_gen: bool, eval_bs: int = 24) -> Dict[str, Any]:
        model.eval()
        tot_w_loss = tot_w = 0.0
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

            metrics: Dict[str, Any] = {
                "val_loss": round(tot_w_loss / max(1e-6, tot_w), 5),
                "tok_cid_acc": round(cid_ok / max(1, cid_n), 4),
            }
            if with_gen and grpo_val_rows:
                tokenizer.padding_side = "left"
                order = sorted(range(len(grpo_val_rows)), key=lambda i: len(grpo_val_rows[i]["prompt"]))
                raw_preds = [""] * len(grpo_val_rows)
                for i in range(0, len(order), eval_bs):
                    idxs = order[i:i + eval_bs]
                    texts = [format_chat_prompt(tokenizer, grpo_val_rows[k]["prompt"]) for k in idxs]
                    enc = tokenizer(
                        texts, padding=True, truncation=True, max_length=args.sft_max_len, return_tensors="pt",
                    ).to(device)
                    in_len = enc["input_ids"].shape[1]
                    gen = model.generate(
                        **enc, max_new_tokens=args.max_new_tokens, do_sample=False,
                        pad_token_id=pad_id, use_cache=True,
                    )
                    for bi, orig_i in enumerate(idxs):
                        raw_preds[orig_i] = tokenizer.decode(gen[bi, in_len:], skip_special_tokens=True)
                tokenizer.padding_side = "right"
                gm = _score_grpo_val_rows(grpo_val_rows, raw_preds)
                val_joint, sel_score = compute_sft_selection_score(gm["val_em"], gm["val_cid_acc"], gm["val_reward"])
                metrics.update({"val_joint": val_joint, "sel_score": sel_score, **gm})

        model.train()
        return metrics

    history: List[Dict[str, Any]] = []
    best_sel = -1.0
    best_joint = -1.0
    best_step = -1
    global_step = 0
    optimizer.zero_grad(set_to_none=True)
    t0 = time.time()
    eval_interval = max(50, args.sft_eval_steps)
    print(
        f"[Step15-SFT] Starting training: total_steps={total_steps}, warmup={warmup_steps}, "
        f"eval_every={eval_interval}, min_save_step={min_save_step}",
        flush=True,
    )

    for ep in range(args.sft_epochs):
        ep_batches = make_length_bucket_batches(train_ex, args.sft_batch_size, seed=args.seed + ep)
        accum = 0
        for bi_idx, b_idxs in enumerate(ep_batches):
            if global_step >= total_steps:
                break
            b = collate_indices(train_ex, b_idxs)
            inp = b["input_ids"].to(device)
            att = b["attention_mask"].to(device)
            lab = b["labels"].to(device)
            wts = b["loss_weights"].to(device)
            with torch.amp.autocast("cuda", dtype=dtype, enabled=(device == "cuda")):
                out = model(input_ids=inp, attention_mask=att, use_cache=False)
            w_loss, _, _, _, _ = compute_weighted_loss(out.logits, lab, wts)
            (w_loss / args.sft_grad_accum).backward()
            del out
            accum += 1
            if accum >= args.sft_grad_accum or (bi_idx + 1 == len(ep_batches)):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                accum = 0
                global_step += 1

                if global_step % 100 == 0:
                    cur_lr = scheduler.get_last_lr()[0]
                    print(
                        f"  [Step15-SFT {global_step}/{total_steps}] loss={float(w_loss.item()):.4f} "
                        f"lr={cur_lr:.2e} ({time.time() - t0:.1f}s)",
                        flush=True,
                    )
                if global_step % eval_interval == 0:
                    in_window = global_step >= min_save_step
                    em = eval_sft_metrics(with_gen=in_window)
                    history.append({"step": global_step, **em})
                    tag = ""
                    if in_window:
                        score_key = em.get("sel_score", em["tok_cid_acc"])
                        if score_key >= best_sel:
                            best_sel = score_key
                            best_joint = em.get("val_joint", em["tok_cid_acc"])
                            best_step = global_step
                            shutil.rmtree(ckpt_dir, ignore_errors=True)
                            model.save_pretrained(ckpt_dir)
                            tag = " *BEST*"
                    print(f"  [Step15-SFT Eval @ {global_step}] {em}{tag}", flush=True)
        if global_step >= total_steps:
            break

    if not history or history[-1]["step"] != global_step or "val_joint" not in history[-1]:
        em = eval_sft_metrics(with_gen=True)
        history.append({"step": global_step, **em})
        score_key = em.get("sel_score", em["tok_cid_acc"])
        tag = ""
        if best_step < 0 or score_key >= best_sel:
            best_sel = score_key
            best_joint = em.get("val_joint", em["tok_cid_acc"])
            best_step = global_step
            shutil.rmtree(ckpt_dir, ignore_errors=True)
            model.save_pretrained(ckpt_dir)
            tag = " *BEST*"
        print(f"  [Step15-SFT Eval @ final {global_step}] {em}{tag}", flush=True)

    lora_b_norm = sum(float(p.float().norm().item()) for n, p in model.named_parameters() if "lora_B" in n)
    print(f"[Step15-SFT] Final lora_B norm={lora_b_norm:.4f} (best_step={best_step}, best_joint={best_joint:.4f})", flush=True)
    assert lora_b_norm > 0.0, "Step 15 SFT failed to update LoRA weights!"

    del model, base_model, optimizer, scheduler
    free_gpu()

    merge_base = AutoModelForCausalLM.from_pretrained(BASE_QWEN_ID, revision=BASE_QWEN_REV, torch_dtype=dtype)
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


def build_soup_sweep_specs(
    fresh_dir: str,
    soup_14fe_dir: str,
    footer_full_dir: str = "",
) -> List[Tuple[str, float, str, str]]:
    """Return `(soup_name, alpha_new, new_dir, old_dir)` list for the 5-point sweep + optional FooterFull Soup."""
    specs: List[Tuple[str, float, str, str]] = [
        ("Soup_15_20_14FE_80", 0.20, fresh_dir, soup_14fe_dir),
        ("Soup_15_35_14FE_65", 0.35, fresh_dir, soup_14fe_dir),
        ("Soup_15_50_14FE_50", 0.50, fresh_dir, soup_14fe_dir),
        ("Soup_15_70_14FE_30", 0.70, fresh_dir, soup_14fe_dir),
    ]
    if footer_full_dir and os.path.isfile(os.path.join(footer_full_dir, "model.safetensors")):
        specs.append(("Soup_15_50_FooterFull_50", 0.50, fresh_dir, footer_full_dir))
    return specs


def run_self_test() -> None:
    vj, sc = compute_sft_selection_score(0.82, 0.86, 0.80)
    assert vj == 0.84 and sc == 0.82
    specs = build_soup_sweep_specs("/tmp/fresh", "/tmp/14fe", "")
    assert [s[1] for s in specs] == [0.20, 0.35, 0.50, 0.70]
    assert len(specs) == 4
    print("STEP15_2_TRAIN_FRESH_LPLUS_50K_SELF_TEST_PASSED", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 15 Step 2: Fresh 53k Native L_plus SFT + Hetero Soup Sweep")
    parser.add_argument(
        "--data_dir",
        default="/content/drive/MyDrive/llm2026-final/Productions20261118/Phase7_Next_Steps/step15_lplus_50k_data",
    )
    parser.add_argument(
        "--out_dir",
        default="/content/drive/MyDrive/llm2026-final/Productions20261118/Phase7_Next_Steps/step15_out",
    )
    parser.add_argument(
        "--soup_14fe_dir",
        default="/content/drive/MyDrive/llm2026-final/Productions20261118/Phase7_Next_Steps/step14f_out/Soup_14F_50_14E_50",
    )
    parser.add_argument(
        "--footer_full_dir",
        default="/content/drive/MyDrive/llm2026-final/Productions20261118/Phase7_Next_Steps/step14_full_footer_answerer_out/FooterFull_Seed42/merged",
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
    # 53k Fresh SFT params (matched with FooterFull_Seed42 for Basin Alignment)
    parser.add_argument("--sft_epochs", type=int, default=1)
    parser.add_argument("--sft_batch_size", type=int, default=4)
    parser.add_argument("--sft_grad_accum", type=int, default=4)
    parser.add_argument("--sft_lr", type=float, default=1.5e-4)
    parser.add_argument("--warmup_ratio", type=float, default=0.06)
    parser.add_argument("--sft_max_steps", type=int, default=0, help="0 runs full epoch")
    parser.add_argument("--sft_eval_steps", type=int, default=300)
    parser.add_argument("--sft_min_save_frac", type=float, default=0.60)
    parser.add_argument("--sft_max_len", type=int, default=3584)
    parser.add_argument("--max_new_tokens", type=int, default=72)
    parser.add_argument("--syntax_weight", type=float, default=0.50)
    parser.add_argument("--answer_weight", type=float, default=1.50)
    parser.add_argument("--cid_prefix_w", type=float, default=1.50)
    parser.add_argument("--cid_suffix_w", type=float, default=4.50)
    parser.add_argument("--lora_r", type=int, default=16)
    parser.add_argument("--lora_alpha", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip_sft", action="store_true")
    parser.add_argument("--eval_only", action="store_true")
    parser.add_argument("--no_download", action="store_true")
    parser.add_argument("--self_test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        run_self_test()
        return

    t0 = time.time()
    os.makedirs(args.out_dir, exist_ok=True)

    ckpt_dir = os.path.join(args.out_dir, "_best_fresh50k_adapter")
    fresh_merged_dir = os.path.join(args.out_dir, "Step15_FreshLplus_100", "merged")
    base_cond_cfg = fetch_base_qwen_config()

    if (args.skip_sft or args.eval_only) and os.path.isfile(os.path.join(fresh_merged_dir, "model.safetensors")):
        print(f"[Step15-SFT] Reusing {fresh_merged_dir}", flush=True)
        best_step, best_joint, sft_hist = -1, -1.0, []
    else:
        sft_tr_rows = load_jsonl(os.path.join(args.data_dir, "step15_sft_train.jsonl"))
        sft_va_rows = load_jsonl(os.path.join(args.data_dir, "step15_sft_val.jsonl"))
        grpo_va_rows = load_jsonl(os.path.join(args.data_dir, "step15_grpo_val.jsonl"))
        best_step, best_joint, sft_hist, base_cond_cfg = train_fresh_50k_lplus_sft(
            args, sft_tr_rows, sft_va_rows, grpo_va_rows, ckpt_dir, fresh_merged_dir,
        )

    soup_specs: List[Tuple[str, float, str, str]] = []
    if os.path.isfile(os.path.join(args.soup_14fe_dir, "model.safetensors")):
        soup_specs = build_soup_sweep_specs(fresh_merged_dir, args.soup_14fe_dir, args.footer_full_dir)
    elif os.path.isfile(os.path.join(args.footer_full_dir, "model.safetensors")):
        soup_specs = [("Soup_15_50_FooterFull_50", 0.50, fresh_merged_dir, args.footer_full_dir)]

    soup_dirs: Dict[str, str] = {}
    for sname, alpha_new, new_d, old_d in soup_specs:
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
    print(f"[Step15-Eval] L_plus_K{args.eval_p2_k}_Cap{args.eval_cap_k} bundle ready: {bundle_meta}", flush=True)

    models_to_eval: List[Tuple[str, str]] = []
    if os.path.isfile(os.path.join(args.soup_14fe_dir, "model.safetensors")):
        models_to_eval.append(("Baseline_Soup_14F_50_14E_50", args.soup_14fe_dir))
    models_to_eval.append(("Step15_FreshLplus_100", fresh_merged_dir))
    models_to_eval.extend((sname, soup_dirs[sname]) for sname, _, _, _ in soup_specs)

    eval_rep = evaluate_models_lplus_m25(models_to_eval, eval_items, lplus_prompts, lplus_ctxs)
    ranked = sorted(eval_rep.items(), key=lambda kv: kv[1].get("dual_joint", 0.0), reverse=True)
    best_name = ranked[0][0] if ranked else ""
    dir_lookup = dict(models_to_eval)

    summary = {
        "base_model": f"{BASE_QWEN_ID}@{BASE_QWEN_REV}",
        "sft_best_step": best_step,
        "sft_best_val_joint": round(float(best_joint), 4),
        "sft_history": sft_hist,
        "lplus_bundle_meta": bundle_meta,
        "best_model_name": best_name,
        "best_model_dir": dir_lookup.get(best_name, ""),
        "best_dual_joint": ranked[0][1].get("dual_joint", 0.0) if ranked else 0.0,
        "eval_results": eval_rep,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    out_summary = os.path.join(args.out_dir, "step15_summary.json")
    with open(out_summary, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"[Step15] Best={best_name} (dual_joint={summary['best_dual_joint']:.4f}) -> {out_summary}", flush=True)


if __name__ == "__main__":
    main()
