#!/usr/bin/env python3
"""Step 6 Training: Weighted LoRA SFT + WiSE-FT Soup for Answerer v2 (G4 Optimized).

Trains cleanly from base `Qwen/Qwen3.5-0.8B` (`2fc06364`) using the exact
proven Phase 3 SFT recipe (`epochs=2, lr=1.5e-4, lora_r=16, lora_alpha=32,
cid_loss_weight=1.5`) on the full Dual-Axis Answerer v2 dataset (~60% 2-hop :
~40% 1-hop, `cond_slot_3_3 descending` + human JSQuAD/JaQuAD + numeric/YES-NO
comparisons + 10% hard abstentions), then builds:
  - `merged_answerer_v2_model`
  - `soup_v2_07_old_03` (0.7 * v2_sft + 0.3 * baseline 3c94c3a7)
  - `soup_v2_05_old_05` (0.5 * v2_sft + 0.5 * baseline 3c94c3a7)

Fixes the `cid_mask > 1.5` tracking bug from `train_p1_answerer_sft.py` using
`sel_weights > 1.05`, and repairs `config.json` to native
`Qwen3_5ForConditionalGeneration` so all saved models run in stock vLLM.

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

from train_p1_answerer_sft import (  # noqa: E402
    build_weighted_example,
    load_jsonl,
    make_length_bucket_batches,
)
from upload_phase6_hf import (  # noqa: E402
    BASE_QWEN_ID,
    BASE_QWEN_REV,
    QWEN_LM_PREFIX,
    fetch_base_qwen_config,
    normalize_tokenizer_config,
    read_safetensors_keys,
    repair_qwen_conditional_config,
)


def resolve_model_ref(
    path_or_repo: str,
    revision: str,
    hf_fallback_model: str,
    hf_fallback_rev: str,
) -> Tuple[str, Optional[str]]:
    """Resolve local model dir or HF repo ID cleanly with pinned fallback for missing local dirs."""
    ref = (path_or_repo or "").strip()
    rev = (revision or "").strip() or None
    looks_local = ref.startswith(("/", ".")) or "\\" in ref or os.path.exists(ref)
    if looks_local:
        has_cfg = os.path.isfile(os.path.join(ref, "config.json"))
        has_wts = (
            os.path.isfile(os.path.join(ref, "model.safetensors"))
            or os.path.isfile(os.path.join(ref, "model.safetensors.index.json"))
        )
        if os.path.isdir(ref) and has_cfg and has_wts:
            return ref, rev
        print(
            f"[Init] Local model unavailable at '{ref}'; "
            f"using Hugging Face {hf_fallback_model}@{hf_fallback_rev}",
            flush=True,
        )
        return hf_fallback_model, (hf_fallback_rev.strip() or None)
    if ref:
        return ref, rev
    return hf_fallback_model, (hf_fallback_rev.strip() or None)


def disable_peft_torchao() -> None:
    try:
        import peft.import_utils as _peft_imp
        import peft.tuners.lora.torchao as _peft_tao
        _peft_imp.is_torchao_available = lambda: False
        _peft_tao.is_torchao_available = lambda: False
    except Exception:
        pass


def compute_weighted_loss(
    logits: Any,
    labels: Any,
    loss_weights: Any,
) -> Tuple[Any, int, float, int, int]:
    """Compute weighted cross-entropy plus exact accuracy over up-weighted chunk_id tokens."""
    import torch.nn.functional as F

    shift_logits = logits[:, :-1, :]
    shift_labels = labels[:, 1:]
    shift_weights = loss_weights[:, 1:]
    mask = shift_labels != -100
    n_sup = int(mask.sum().item())
    if n_sup == 0:
        return logits.sum() * 0.0, 0, 0.0, 0, 0

    sel_logits = shift_logits[mask].float()
    sel_labels = shift_labels[mask]
    sel_weights = shift_weights[mask]
    tok_loss = F.cross_entropy(sel_logits, sel_labels, reduction="none")
    w_sum = sel_weights.sum().clamp(min=1e-6)
    weighted_loss = (tok_loss * sel_weights).sum() / w_sum

    cid_mask = sel_weights > 1.05
    n_cid = int(cid_mask.sum().item())
    cid_correct = int((sel_logits[cid_mask].argmax(dim=-1) == sel_labels[cid_mask]).sum().item()) if n_cid > 0 else 0
    return weighted_loss, n_sup, float(w_sum.item()), cid_correct, n_cid


def ensure_chat_template(dst_dir: str, ref_dir: Optional[str] = None) -> None:
    dst_tmpl = os.path.join(dst_dir, "chat_template.jinja")
    if os.path.isfile(dst_tmpl):
        return
    if ref_dir and os.path.isdir(ref_dir):
        ref_tmpl = os.path.join(ref_dir, "chat_template.jinja")
        if os.path.isfile(ref_tmpl):
            shutil.copy2(ref_tmpl, dst_tmpl)
            return
    try:
        from huggingface_hub import hf_hub_download
        src = hf_hub_download(repo_id=BASE_QWEN_ID, filename="chat_template.jinja", revision=BASE_QWEN_REV)
        shutil.copy2(src, dst_tmpl)
    except Exception as exc:
        print(f"[Warn] Could not ensure chat_template.jinja in {dst_dir}: {exc}", flush=True)


def finalize_qwen_model_dir(
    model_dir: str,
    base_cond_cfg: Optional[Dict[str, Any]],
    ref_dir: Optional[str] = None,
) -> None:
    """Repair Qwen3_5ForConditionalGeneration config (when language_model.* keys exist) for stock vLLM."""
    sf_path = os.path.join(model_dir, "model.safetensors")
    cfg_path = os.path.join(model_dir, "config.json")
    if base_cond_cfg is not None and os.path.isfile(sf_path) and os.path.isfile(cfg_path):
        keys = read_safetensors_keys(sf_path)
        has_lm_prefix = any(k.startswith(QWEN_LM_PREFIX) for k in keys)
        if has_lm_prefix:
            with open(cfg_path, encoding="utf-8") as f:
                src_cfg = json.load(f)
            repaired = repair_qwen_conditional_config(src_cfg, base_cond_cfg)
            with open(cfg_path, "w", encoding="utf-8") as f:
                json.dump(repaired, f, ensure_ascii=False, indent=2)
    normalize_tokenizer_config(model_dir)
    ensure_chat_template(model_dir, ref_dir=ref_dir)


def _norm_param_key(k: str) -> str:
    if k.startswith(QWEN_LM_PREFIX):
        return "model." + k[len(QWEN_LM_PREFIX):]
    return k


def interpolate_state_dicts(
    sd_new: Dict[str, Any],
    sd_old: Dict[str, Any],
    alpha_new: float,
) -> Tuple[Dict[str, Any], int]:
    """Interpolate weights (alpha_new * new + (1 - alpha_new) * old) with prefix-safe key matching."""
    old_by_norm = {_norm_param_key(k): k for k in sd_old}
    blended: Dict[str, Any] = {}
    matched = 0
    for k, v_new in sd_new.items():
        k_old = k if k in sd_old else old_by_norm.get(_norm_param_key(k))
        if k_old is not None and v_new.is_floating_point() and sd_old[k_old].shape == v_new.shape:
            v_old = sd_old[k_old]
            blended[k] = (alpha_new * v_new.float() + (1.0 - alpha_new) * v_old.float()).to(v_new.dtype)
            matched += 1
        else:
            blended[k] = v_new
    return blended, matched


def build_wise_ft_soup(
    v2_dir: str,
    old_model: str,
    old_rev: Optional[str],
    out_dir: str,
    alpha_v2: float,
    base_cond_cfg: Optional[Dict[str, Any]],
) -> int:
    """Create WiSE-FT linear interpolation between Answerer v2 and baseline model."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    kw_old = {"revision": old_rev} if old_rev else {}
    m_v2 = AutoModelForCausalLM.from_pretrained(v2_dir, torch_dtype=torch.bfloat16)
    m_old = AutoModelForCausalLM.from_pretrained(old_model, torch_dtype=torch.bfloat16, **kw_old)
    blended, matched = interpolate_state_dicts(m_v2.state_dict(), m_old.state_dict(), alpha_v2)
    m_v2.load_state_dict(blended)

    if os.path.isdir(out_dir):
        shutil.rmtree(out_dir)
    m_v2.save_pretrained(out_dir)
    AutoTokenizer.from_pretrained(v2_dir).save_pretrained(out_dir)
    finalize_qwen_model_dir(out_dir, base_cond_cfg, ref_dir=v2_dir)

    del m_v2, m_old, blended
    gc.collect()
    return matched


def run_self_test() -> None:
    import torch

    class MockTok:
        eos_token = "<eos>"
        def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False):
            return f"<u:{msgs[0]['content']}>"
        def __call__(self, text, add_special_tokens=False, truncation=False, max_length=4096):
            return {"input_ids": [ord(c) % 64 for c in text][:max_length]}

    target = '{"answer":"東京","chunk_id":500276}'
    ex = build_weighted_example(MockTok(), "資料", target, max_len=2048, cid_loss_weight=1.5)
    assert ex is not None
    w15_cnt = sum(1 for w in ex["loss_weights"] if abs(w - 1.5) < 1e-6)
    assert w15_cnt == len("500276"), f"Expected 6 tokens weighted 1.5, got {w15_cnt}"

    # Verify fixed cid_mask > 1.05 tracks accuracy accurately for weight=1.5 and 2.0
    seq_len = len(ex["input_ids"])
    logits = torch.zeros((1, seq_len, 64), dtype=torch.float32)
    labels = torch.tensor([ex["labels"]], dtype=torch.long)
    lw = torch.tensor([ex["loss_weights"]], dtype=torch.float32)
    for ti in range(seq_len - 1):
        tgt_id = int(labels[0, ti + 1].item())
        if tgt_id >= 0:
            logits[0, ti, tgt_id] = 10.0
    _, _, _, cid_correct, n_cid = compute_weighted_loss(logits, labels, lw)
    assert n_cid == len("500276") and cid_correct == len("500276")

    # Verify prefix-safe state dict interpolation
    sd_new = {"model.language_model.layers.0.weight": torch.ones((2, 2))}
    sd_old = {"model.layers.0.weight": torch.zeros((2, 2))}
    blended, matched = interpolate_state_dicts(sd_new, sd_old, alpha_new=0.7)
    assert matched == 1 and torch.allclose(blended["model.language_model.layers.0.weight"], torch.full((2, 2), 0.7))

    # Verify conditional config repair
    repaired = repair_qwen_conditional_config(
        {"architectures": ["Qwen3_5ForCausalLM"], "model_type": "qwen3_5_text", "vocab_size": 248320},
        {"architectures": ["Qwen3_5ForConditionalGeneration"], "model_type": "qwen3_5", "text_config": {"vocab_size": 248320, "tie_word_embeddings": True}},
    )
    assert repaired["architectures"] == ["Qwen3_5ForConditionalGeneration"]
    assert resolve_model_ref("Qwen/Qwen3.5-0.8B", BASE_QWEN_REV, "fb", "r1") == ("Qwen/Qwen3.5-0.8B", BASE_QWEN_REV)
    assert resolve_model_ref("/nonexistent/local/model_dir", "", "fb", "r1") == ("fb", "r1")
    print("TRAIN_ANSWERER_V2_STEP6_SELF_TEST_PASSED", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 6 Training: Answerer v2 Weighted LoRA SFT + WiSE-FT")
    parser.add_argument(
        "--data_dir",
        default="/content/drive/MyDrive/llm2026-final/Productions20261118/Phase7_Next_Steps/answerer_v2_data",
    )
    parser.add_argument(
        "--out_dir",
        default="/content/drive/MyDrive/llm2026-final/Productions20261118/Phase7_Next_Steps/answerer_v2_model",
    )
    parser.add_argument("--init_model_dir", default=BASE_QWEN_ID)
    parser.add_argument("--init_revision", default=BASE_QWEN_REV)
    parser.add_argument(
        "--baseline_model_dir",
        default="/content/drive/MyDrive/llm2026-final/Productions20261118/Phase3_train_answerer_model/Phase3c_train_p1_answerer_grpo/p1_answerer_grpo_model/merged_p1_grpo_model",
        help="Baseline model for WiSE-FT soup (falls back to HF 3c94c3a7 if missing locally)",
    )
    parser.add_argument("--baseline_revision", default="")
    parser.add_argument("--baseline_hf_fallback", default="haruaki-lab/qwen3.5-0.8b-rag-answerer")
    parser.add_argument("--baseline_hf_revision", default="3c94c3a7ee1c6c68e7df53a4d9274ec227d8a757")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--grad_accum", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1.5e-4)
    parser.add_argument("--lora_r", type=int, default=16)
    parser.add_argument("--lora_alpha", type=int, default=32)
    parser.add_argument("--cid_loss_weight", type=float, default=1.5)
    parser.add_argument("--max_len", type=int, default=4096)
    parser.add_argument("--max_train_samples", type=int, default=0)
    parser.add_argument("--eval_steps", type=int, default=250)
    parser.add_argument("--soup_alphas", default="0.7,0.5", help="Comma-separated v2 weights for WiSE-FT soups")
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
    ckpt_dir = os.path.join(args.out_dir, "_best_ckpt")
    merged_dir = os.path.join(args.out_dir, "merged_answerer_v2_model")

    init_model, init_rev = resolve_model_ref(
        args.init_model_dir, args.init_revision, BASE_QWEN_ID, BASE_QWEN_REV
    )
    base_old_model, base_old_rev = resolve_model_ref(
        args.baseline_model_dir, args.baseline_revision, args.baseline_hf_fallback, args.baseline_hf_revision
    )

    print(f"[TrainV2] Init model: {init_model} (rev={init_rev})", flush=True)
    train_raw = load_jsonl(os.path.join(args.data_dir, "p1_answerer_train.jsonl"))
    val_raw = load_jsonl(os.path.join(args.data_dir, "p1_answerer_val.jsonl"))
    if args.max_train_samples > 0 and len(train_raw) > args.max_train_samples:
        random.Random(args.seed).shuffle(train_raw)
        train_raw = train_raw[: args.max_train_samples]
    print(f"[TrainV2] Loaded train={len(train_raw):,}, val={len(val_raw):,}", flush=True)

    tok_kw = {"revision": init_rev} if init_rev else {}
    tokenizer = AutoTokenizer.from_pretrained(init_model, **tok_kw)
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
    print(f"[TrainV2] Tokenized train={len(train_ex):,}, val={len(val_ex):,} (cid_weight={args.cid_loss_weight})", flush=True)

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
                wloss, _, w_sum, cid_hit, cid_cnt = compute_weighted_loss(logits, labels, lw)
                tot_wloss += float(wloss.item()) * w_sum
                tot_w += w_sum
                tot_cid_hit += cid_hit
                tot_cid_tok += cid_cnt
        model.train()
        return tot_wloss / max(tot_w, 1e-6), tot_cid_hit / max(tot_cid_tok, 1)

    steps_per_ep = math.ceil(math.ceil(len(train_ex) / args.batch_size) / args.grad_accum)
    total_opt_steps = max(1, steps_per_ep * args.epochs)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=max(10, int(0.05 * total_opt_steps)), num_training_steps=total_opt_steps
    )

    t0 = time.time()
    val0_loss, val0_cid = evaluate_val()
    best_val_loss = val0_loss
    best_step = 0
    if os.path.isdir(ckpt_dir):
        shutil.rmtree(ckpt_dir)
    model.save_pretrained(ckpt_dir)
    history = [{"step": 0, "val_weighted_loss": round(val0_loss, 5), "val_cid_tok_acc": round(val0_cid, 4)}]
    print(f"  [Eval @ step 0 (init)] val_loss={val0_loss:.5f} val_cid_tok_acc={val0_cid:.4f}", flush=True)

    global_step = 0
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
                loss, _, _, _, _ = compute_weighted_loss(logits, labels, lw)
                loss = loss / args.grad_accum
            loss.backward()

            if step_idx % args.grad_accum == 0 or step_idx == len(batches):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

                if global_step % 25 == 0:
                    print(
                        f"  [Step {global_step}/{total_opt_steps}] loss={loss.item() * args.grad_accum:.4f} ({time.time() - t0:.1f}s)",
                        flush=True,
                    )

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

    del model, optimizer, scheduler
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    base_cond_cfg: Optional[Dict[str, Any]] = None
    try:
        base_cond_cfg = fetch_base_qwen_config()
    except Exception as exc:
        print(f"[Warn] Could not fetch base Qwen3_5ForConditionalGeneration config: {exc}", flush=True)

    ref_dir = init_model if os.path.isdir(init_model) else None
    base_for_merge = AutoModelForCausalLM.from_pretrained(init_model, torch_dtype=dtype, **tok_kw)
    merged = PeftModel.from_pretrained(base_for_merge, ckpt_dir).merge_and_unload()
    if os.path.isdir(merged_dir):
        shutil.rmtree(merged_dir)
    merged.save_pretrained(merged_dir)
    tokenizer.save_pretrained(merged_dir)
    finalize_qwen_model_dir(merged_dir, base_cond_cfg, ref_dir=ref_dir)
    del base_for_merge, merged
    gc.collect()

    soup_dirs: Dict[str, str] = {"1.0": merged_dir}
    for a_str in [x.strip() for x in args.soup_alphas.split(",") if x.strip()]:
        a = float(a_str)
        if 0.0 < a < 1.0:
            v2_tag = int(round(a * 10))
            old_tag = int(round((1.0 - a) * 10))
            s_dir = os.path.join(args.out_dir, f"soup_v2_{v2_tag:02d}_old_{old_tag:02d}")
            matched_cnt = build_wise_ft_soup(
                merged_dir, base_old_model, base_old_rev, s_dir, alpha_v2=a, base_cond_cfg=base_cond_cfg
            )
            soup_dirs[a_str] = s_dir
            print(f"[Soup] Built {s_dir} (alpha_v2={a:.2f}, matched_tensors={matched_cnt})", flush=True)

    summary = {
        "init_model": init_model,
        "init_revision": init_rev,
        "baseline_model_for_soup": base_old_model,
        "baseline_revision_for_soup": base_old_rev,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "lr": args.lr,
        "cid_loss_weight": args.cid_loss_weight,
        "best_step": best_step,
        "best_val_weighted_loss": round(best_val_loss, 5),
        "merged_model_dir": merged_dir,
        "soup_dirs": soup_dirs,
        "elapsed_sec": round(time.time() - t0, 2),
        "history": history,
    }
    summary_path = os.path.join(args.out_dir, "answerer_v2_train_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"[Done] Saved Answerer v2 & WiSE-FT soups to {args.out_dir} ({summary['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
