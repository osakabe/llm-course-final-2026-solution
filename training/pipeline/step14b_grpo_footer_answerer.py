#!/usr/bin/env python3
"""
Phase 14B: Clean On-Policy GRPO + WiSE-FT Soup on top of Step 14 (`FooterFull_Seed42`).

Builds directly on `FooterFull_Seed42/merged` (`p3_footer_sandwich`, `dual_joint=0.7984`
on `LTR_v4_C3`) to close the remaining Axis B / 2-hop EM & Primary-CID precision gap:
  1. Re-renders `answerer_v4_grpo_train.jsonl` (4,500 curated hard items) and
     `answerer_v4_grpo_val.jsonl` (400 items) from `p0_current` -> `p3_footer_sandwich`
     so prompt formatting matches `FooterFull_Seed42` and `[step7.1]` inference 100%.
  2. Runs memory-safe On-Policy GRPO (`use_reentrant=False`, `enable_input_require_grads()`,
     `logits_to_keep` vocab-projection slice) using `compute_answerer_v4_reward`.
  3. Merges the best LoRA checkpoint into `FooterGRPO/merged`, constructs WiSE-FT Soups
     (`70/30`, `50/50`, `30/70`) with `FooterFull_Seed42/merged`, and runs full 1,650-item
     Dual-Axis vLLM evaluation across both `LTR_v4_C3` and `LTR_v3`.

Compliance (Rule 6.2): Never prints or logs raw QA text, titles, or chunk contents.
"""

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")

import argparse
import gc
import json
import math
import random
import shutil
import sys
import time
import warnings
from typing import Any, Dict, List, Sequence, Tuple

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

from pilot_step12a_zero_train_prompt_and_slot import format_prompt_variant  # noqa: E402
from pilot_step14a_fresh_08b_8k_ablation import ensure_local_bm25_and_chunks  # noqa: E402
from prepare_answerer_v2_step6 import format_answer_prompt, load_jsonl, parse_answer_prompt  # noqa: E402
from prepare_answerer_v3_step8 import resolve_existing_path  # noqa: E402
from prepare_answerer_v4_step10 import compute_answerer_v4_reward, extract_allowed_cids  # noqa: E402
from step14_train_full_footer_answerer import evaluate_answerer_on_retrievers  # noqa: E402
from train_answerer_v2_step6 import disable_peft_torchao, finalize_qwen_model_dir  # noqa: E402
from train_answerer_v3_grpo_step8 import (  # noqa: E402
    build_wise_ft_soup_ans,
    format_chat_prompt,
    gather_response_logprobs,
    make_windowed_batches,
)
from upload_phase6_hf import fetch_base_qwen_config  # noqa: E402


def reformat_grpo_rows_to_footer_sandwich(rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Convert `p0_current` GRPO prompt rows to `p3_footer_sandwich` while keeping labels intact."""
    out: List[Dict[str, Any]] = []
    for row in rows:
        ctxs, question = parse_answer_prompt(row["prompt"])
        if not ctxs or not question:
            continue
        new_row = dict(row)
        new_row["prompt"] = format_prompt_variant(question, ctxs, "p3_footer_sandwich")
        if not new_row.get("allowed_cids"):
            new_row["allowed_cids"] = sorted(int(c["chunk_id"]) for c in ctxs)
        out.append(new_row)
    return out


def forward_response_logprobs(
    model: Any,
    input_ids: Any,
    attention_mask: Any,
    p_len: int,
    resp_ids: Any,
    dtype: Any,
    device: str,
) -> Any:
    """Compute per-token response logprobs while slicing vocab projection to response tokens if supported."""
    import torch

    r_len = int(resp_ids.shape[1])
    with torch.amp.autocast("cuda", dtype=dtype, enabled=(device == "cuda")):
        try:
            logits = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                use_cache=False,
                logits_to_keep=r_len + 1,
            ).logits
        except TypeError:
            logits = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).logits
        resp_logits = logits[:, -(r_len + 1):-1, :]
        lp = gather_response_logprobs(resp_logits, resp_ids)
    del logits, resp_logits
    return lp


def _score_val_rows(val_rows: Sequence[Dict[str, Any]], raw_preds: Sequence[str]) -> Dict[str, Any]:
    """Compute aggregate validation metrics over raw model outputs using `compute_answerer_v4_reward`."""
    r_sum = em_sum = cid_sum = json_sum = 0.0
    n_pos = n_fa = n_un = n_ta = n_bm = 0
    for row, pred in zip(val_rows, raw_preds):
        allowed = set(row.get("allowed_cids") or extract_allowed_cids(row["prompt"]))
        supp = set(row.get("supporting_chunk_ids") or [])
        is_u = int(row.get("is_unanswerable", 0))
        info = compute_answerer_v4_reward(pred, row["gold_answer"], row.get("gold_cid"), is_u, allowed, supp)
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


def _train_grpo_footer(
    args: argparse.Namespace,
    train_rows: Sequence[Dict[str, Any]],
    val_rows: Sequence[Dict[str, Any]],
    ckpt_dir: str,
    merged_dir: str,
) -> Tuple[int, float, List[Dict[str, Any]], Any]:
    """Run memory-safe GRPO on `FooterFull_Seed42` and export merged best checkpoint."""
    import torch
    from peft import LoraConfig, PeftModel, TaskType, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

    tokenizer = AutoTokenizer.from_pretrained(args.sft_model_dir)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    pad_id, eos_id = tokenizer.pad_token_id, tokenizer.eos_token_id

    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if use_bf16 else torch.float16
    device = "cuda" if torch.cuda.is_available() else "cpu"

    try:
        base_model = AutoModelForCausalLM.from_pretrained(args.sft_model_dir, torch_dtype=dtype, attn_implementation="sdpa")
    except Exception:
        base_model = AutoModelForCausalLM.from_pretrained(args.sft_model_dir, torch_dtype=dtype)

    base_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    disable_peft_torchao()
    lora_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM, r=args.lora_r, lora_alpha=args.lora_alpha,
        lora_dropout=0.05, target_modules="all-linear",
    )
    model = get_peft_model(base_model, lora_cfg).to(device)
    model.enable_input_require_grads()
    model.print_trainable_parameters()

    total_micro = math.ceil(len(train_rows) / args.micro_batch_prompts) * args.epochs
    total_opt_steps = max(1, math.ceil(total_micro / args.grad_accum))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=max(5, int(0.08 * total_opt_steps)), num_training_steps=total_opt_steps,
    )

    def evaluate_val(eval_bs: int = 12) -> Dict[str, Any]:
        model.eval()
        tokenizer.padding_side = "left"
        order = sorted(range(len(val_rows)), key=lambda i: len(val_rows[i]["prompt"]))
        raw_preds = [""] * len(val_rows)
        with torch.inference_mode():
            for i in range(0, len(order), eval_bs):
                idxs = order[i:i + eval_bs]
                texts = [format_chat_prompt(tokenizer, val_rows[k]["prompt"]) for k in idxs]
                enc = tokenizer(texts, padding=True, truncation=True, max_length=args.max_prompt_len, return_tensors="pt").to(device)
                in_len = enc["input_ids"].shape[1]
                gen = model.generate(**enc, max_new_tokens=args.max_new_tokens, do_sample=False, pad_token_id=pad_id, use_cache=True)
                for bi, orig_i in enumerate(idxs):
                    raw_preds[orig_i] = tokenizer.decode(gen[bi, in_len:], skip_special_tokens=True)
        model.train()
        return _score_val_rows(val_rows, raw_preds)

    init_m = evaluate_val()
    best_score, best_step = init_m["val_reward"], 0
    shutil.rmtree(ckpt_dir, ignore_errors=True)
    model.save_pretrained(ckpt_dir)
    history = [{"step": 0, **init_m}]
    print(f"  [Eval @ step 0 (init)] {init_m}", flush=True)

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
            enc = tokenizer(b_texts, padding=True, truncation=True, max_length=args.max_prompt_len, return_tensors="pt").to(device)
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
                    inf = compute_answerer_v4_reward(txt, row["gold_answer"], row.get("gold_cid"), is_u, allowed, supp)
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
                    loss = seq_loss.mean() * (sub_weight / args.grad_accum)
                    loss.backward()
                    kl_chunks.append(float(((per_tok_kl * m_f).sum() / m_f.sum().clamp(min=1.0)).item()))

                running_kl.append(sum(kl_chunks) / max(1, len(kl_chunks)))
                valid_micro += 1

            accum_counter += 1
            if accum_counter >= args.grad_accum or (bi_idx + 1 == len(batches)):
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
                accum_counter = valid_micro = 0
                global_step += 1

                if global_step % 10 == 0:
                    mr = sum(running_r[-10:]) / max(1, len(running_r[-10:]))
                    mk = sum(running_kl[-10:]) / max(1, len(running_kl[-10:]))
                    ms = sum(running_skip[-10:]) / max(1, len(running_skip[-10:]))
                    mf = sum(running_fa[-10:]) / max(1, len(running_fa[-10:]))
                    print(
                        f"  [Step14B-GRPO {global_step}/{total_opt_steps}] "
                        f"reward={mr:.4f} kl={mk:.4f} skip={ms:.2f} fa={mf:.3f} ({time.time() - t0:.1f}s)",
                        flush=True,
                    )

                if args.eval_steps > 0 and global_step % args.eval_steps == 0:
                    vm = evaluate_val()
                    history.append({"step": global_step, **vm})
                    tag = ""
                    if vm["val_reward"] > best_score:
                        best_score, best_step = vm["val_reward"], global_step
                        shutil.rmtree(ckpt_dir, ignore_errors=True)
                        model.save_pretrained(ckpt_dir)
                        tag = " *BEST*"
                    print(f"  [Eval @ step {global_step}] {vm}{tag}", flush=True)

    vm = evaluate_val()
    history.append({"step": global_step, **vm})
    if vm["val_reward"] > best_score:
        best_score, best_step = vm["val_reward"], global_step
        shutil.rmtree(ckpt_dir, ignore_errors=True)
        model.save_pretrained(ckpt_dir)
        print(f"  [Eval @ final step {global_step}] {vm} *BEST*", flush=True)

    del model, base_model, optimizer, scheduler
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print(f"[Step14B-GRPO] Merging best checkpoint (step={best_step}, reward={best_score:.4f})...", flush=True)
    merge_base = AutoModelForCausalLM.from_pretrained(args.sft_model_dir, torch_dtype=dtype)
    merged = PeftModel.from_pretrained(merge_base, ckpt_dir).merge_and_unload()
    shutil.rmtree(merged_dir, ignore_errors=True)
    os.makedirs(merged_dir, exist_ok=True)
    merged.save_pretrained(merged_dir, safe_serialization=True)
    tokenizer.save_pretrained(merged_dir)

    base_cond_cfg = fetch_base_qwen_config()
    finalize_qwen_model_dir(merged_dir, base_cond_cfg, ref_dir=merged_dir)
    del merge_base, merged
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return best_step, best_score, history, base_cond_cfg


def run_self_test() -> None:
    p_orig = format_answer_prompt("質問テスト？", [{"chunk_id": 104521, "title": "記事A", "text": "本文A"}])
    rows = reformat_grpo_rows_to_footer_sandwich([
        {"prompt": p_orig, "gold_answer": "答え", "gold_cid": 104521, "is_unanswerable": 0},
    ])
    assert len(rows) == 1
    assert "[/chunk_id=104521]" in rows[0]["prompt"]
    assert rows[0]["prompt"].count("質問: 質問テスト？") == 2
    assert extract_allowed_cids(rows[0]["prompt"]) == {104521}
    assert rows[0]["allowed_cids"] == [104521]

    try:
        import torch
        import torch.nn.functional as F

        torch.manual_seed(0)
        p_len, r_len, V = 6, 4, 32
        full_logits = torch.randn(2, p_len + r_len, V, dtype=torch.bfloat16)
        tgt = torch.randint(0, V, (2, r_len))
        lp_full = gather_response_logprobs(full_logits[:, -(r_len + 1):-1, :], tgt)
        lp_kept = gather_response_logprobs(full_logits[:, -(r_len + 1):][:, :-1, :], tgt)
        lp_ref = F.log_softmax(full_logits[:, p_len - 1:-1, :].float(), dim=-1).gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
        assert torch.allclose(lp_full, lp_ref, atol=1e-5)
        assert torch.allclose(lp_kept, lp_ref, atol=1e-5)
    except ImportError:
        pass
    print("STEP14B_GRPO_FOOTER_ANSWERER_SELF_TEST_PASSED", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 14B: Clean GRPO + WiSE-FT Soup on Step 14 FooterFull_Seed42")
    parser.add_argument(
        "--data_dir",
        default="/content/drive/MyDrive/llm2026-final/Productions20261118/Phase7_Next_Steps/answerer_v4_data",
    )
    parser.add_argument(
        "--sft_model_dir",
        default="/content/drive/MyDrive/llm2026-final/Productions20261118/Phase7_Next_Steps/step14_full_footer_answerer_out/FooterFull_Seed42/merged",
    )
    parser.add_argument(
        "--out_dir",
        default="/content/drive/MyDrive/llm2026-final/Productions20261118/Phase7_Next_Steps/step14b_grpo_footer_out",
    )
    parser.add_argument(
        "--eval_b",
        default="/content/drive/MyDrive/llm2026-final/Productions20261118/Phase4_train_p3_q2_grpo/Phase4_train_p3_q2_grpo/rag_eval_1200.jsonl",
    )
    parser.add_argument("--eval_nat", default="")
    parser.add_argument("--local_data", default="/content/rag_data")
    parser.add_argument(
        "--ltr_v3_feat_pkl",
        default="/content/drive/MyDrive/llm2026-final/Productions20261118/Phase7_Next_Steps/step9_ltr_v3_data/step9b_features_full_train_18309929.pkl",
    )
    parser.add_argument(
        "--ltr_v3_bundle",
        default="/content/drive/MyDrive/llm2026-final/Productions20261118/Phase7_Next_Steps/step9_ltr_v3_full_out/ltr_v3_bundle.pkl",
    )
    parser.add_argument(
        "--c3_feat_pkl",
        default="/content/drive/MyDrive/llm2026-final/Productions20261118/Phase7_Next_Steps/step13_c3_features_out/c3_features_full_train.pkl",
    )
    parser.add_argument(
        "--ltr_v4_bundle",
        default="/content/drive/MyDrive/llm2026-final/Productions20261118/Phase7_Next_Steps/step13_ltr_v4_out/ltr_v4_bundle.pkl",
    )
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--micro_batch_prompts", type=int, default=4)
    parser.add_argument("--grad_accum", type=int, default=4)
    parser.add_argument("--group_size", type=int, default=6)
    parser.add_argument("--logprob_chunk_size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=8e-6)
    parser.add_argument("--kl_beta", type=float, default=0.025)
    parser.add_argument("--lora_r", type=int, default=16)
    parser.add_argument("--lora_alpha", type=int, default=32)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--max_prompt_len", type=int, default=3600)
    parser.add_argument("--max_new_tokens", type=int, default=72)
    parser.add_argument("--max_train_samples", type=int, default=0)
    parser.add_argument("--eval_steps", type=int, default=45)
    parser.add_argument("--seed", type=int, default=42)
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

    train_raw = load_jsonl(os.path.join(args.data_dir, "answerer_v4_grpo_train.jsonl"))
    val_raw = load_jsonl(os.path.join(args.data_dir, "answerer_v4_grpo_val.jsonl"))
    train_rows = reformat_grpo_rows_to_footer_sandwich(train_raw)
    val_rows = reformat_grpo_rows_to_footer_sandwich(val_raw)
    if args.max_train_samples > 0 and len(train_rows) > args.max_train_samples:
        train_rows = train_rows[: args.max_train_samples]
    print(f"[Step14B-GRPO] Re-rendered p3_footer_sandwich: train={len(train_rows):,}, val={len(val_rows):,}", flush=True)

    ckpt_dir = os.path.join(args.out_dir, "_best_grpo_adapter")
    merged_dir = os.path.join(args.out_dir, "FooterGRPO", "merged")
    soup_specs = [(0.70, "Soup_14B_GRPO70_SFT30"), (0.50, "Soup_14B_GRPO50_SFT50"), (0.30, "Soup_14B_GRPO30_SFT70")]
    soup_dirs = {name: os.path.join(args.out_dir, name) for _, name in soup_specs}

    if args.eval_only and os.path.isdir(merged_dir):
        best_step, best_score, history = -1, -1.0, []
        base_cond_cfg = fetch_base_qwen_config()
    else:
        best_step, best_score, history, base_cond_cfg = _train_grpo_footer(args, train_rows, val_rows, ckpt_dir, merged_dir)
        for alpha_new, sname in soup_specs:
            build_wise_ft_soup_ans(merged_dir, args.sft_model_dir, None, soup_dirs[sname], alpha_new, base_cond_cfg)

    ensure_local_bm25_and_chunks(args.local_data, download_if_missing=not args.no_download)
    eval_nat_path = args.eval_nat or resolve_existing_path([
        "/content/drive/MyDrive/llm2026-final/Productions20261118/Phase7_Next_Steps/features_natural_core/natural_qa_matched_v1/eval_natural_core.jsonl",
        "/content/drive/MyDrive/llm2026-final/Productions20261118/Phase7_Next_Steps/natural_qa_matched_v1/eval_natural_core.jsonl",
    ])
    models_to_eval: List[Tuple[str, str]] = [("FooterGRPO_Merged", merged_dir)] + [
        (sname, soup_dirs[sname]) for _, sname in soup_specs if os.path.isdir(soup_dirs[sname])
    ]
    eval_rep = evaluate_answerer_on_retrievers(
        models_to_eval, args.eval_b, eval_nat_path, args.local_data,
        args.ltr_v3_feat_pkl, args.ltr_v3_bundle, args.c3_feat_pkl, args.ltr_v4_bundle,
    )

    c3_scores = {
        k: v["summary"]["dual_joint"]
        for k, v in eval_rep.items()
        if k.endswith("@LTR_v4_C3")
    }
    best_model_key = max(c3_scores, key=c3_scores.get) if c3_scores else ""
    best_model_dir = eval_rep[best_model_key]["model_dir"] if best_model_key in eval_rep else merged_dir

    summary = {
        "sft_model_dir": args.sft_model_dir,
        "train_count": len(train_rows),
        "val_count": len(val_rows),
        "best_grpo_step": best_step,
        "best_val_reward": round(best_score, 4),
        "history": history,
        "merged_dir": merged_dir,
        "soup_dirs": soup_dirs,
        "best_c3_key": best_model_key,
        "best_c3_dual_joint": c3_scores.get(best_model_key),
        "best_model_dir": best_model_dir,
        "eval_results": eval_rep,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    out_json = os.path.join(args.out_dir, "step14b_summary.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"\n[Done] Step 14B complete ({time.time() - t0:.1f}s) | best={best_model_key} ({c3_scores.get(best_model_key)}) -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
