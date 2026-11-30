#!/usr/bin/env python3
"""
Phase 12 Pilot P1-A: Offline Anchored Margin-CPO with Divergent-Suffix `chunk_id` Weights (~10 min on G4).

Zero new synthetic generation: mines up to `max_pairs=3,500` exact failure pairs from the existing
Round-2 Rejection Sampling cache (`answerer_v5_data/_ckpt/rs_outputs_v5_cache.pkl`, 26,180 items x 14 cands):
  - Cat A (40%): `wrong_cid_em` (answer EM=1.0, `chunk_id != gold_primary_cid` -> directly fixes 11% bucket!)
  - Cat B (30%): `boundary_miss` (answer EM=0.0, Char-F1 >= 0.45 -> directly fixes 6.5% boundary bucket!)
  - Cat C (15%): `false_abstain` (refuses answerable prompt)
  - Cat D (15%): `wrong_answer` (valid JSON, EM=0.0, F1 < 0.45 / Hop-1 distractor trap)

Trains cleanly from non-Soup `v4_SFT` (`merged_answerer_v4_sft_model`, avoiding Step-11 Soup-init drift)
with `L = alpha_nll * L_div_cid_NLL(y_w) + L_MarginCPO(y_w, y_l)` (reference-free, BF16, ~350 steps),
merges LoRA -> builds WiSE-FT Soups against `Step8_Soup` & `Soup50` -> runs full 1,650-item Dual-Axis eval!

Compliance (Rule 6.2): Never prints or logs raw QA text, titles, or chunk contents.
"""

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")

import argparse
from collections import Counter
import gc
import json
import math
import pickle
import random
import shutil
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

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

from eval_answerer_v2_dual_axis import generate_answerer_outputs_v2, score_axis_predictions  # noqa: E402
from pilot_step12a_zero_train_prompt_and_slot import summarize_dual_metrics  # noqa: E402
from prepare_answerer_v2_step6 import extract_eval_titles, format_answer_prompt, load_jsonl, parse_answer_prompt  # noqa: E402
from prepare_answerer_v3_step8 import _record_norm, extract_allowed_cids, resolve_existing_path  # noqa: E402
from prepare_answerer_v4_step10 import compute_answerer_v4_reward, score_and_select_ltr_v3_bundle  # noqa: E402
from prepare_natural_qa_corpus_match import clean_title  # noqa: E402
from train_answerer_v2_step6 import disable_peft_torchao, finalize_qwen_model_dir, interpolate_state_dicts, resolve_model_ref  # noqa: E402
from train_p1_answerer_sft import make_length_bucket_batches  # noqa: E402
from upload_phase6_hf import BASE_QWEN_ID, BASE_QWEN_REV, fetch_base_qwen_config  # noqa: E402


def compute_cid_lcp_len(gold_cid: Optional[int], allowed_cids: Sequence[int]) -> int:
    """Longest common character prefix length between gold_cid and competing candidate CIDs in prompt."""
    if gold_cid is None:
        return 0
    g_str = str(int(gold_cid))
    best_lcp = 0
    for c in allowed_cids:
        cs = str(int(c))
        if cs == g_str:
            continue
        k = 0
        lim = min(len(g_str), len(cs))
        while k < lim and g_str[k] == cs[k]:
            k += 1
        if k > best_lcp:
            best_lcp = k
    return best_lcp


def build_cpo_pair_example(
    tokenizer: Any,
    prompt: str,
    chosen: str,
    rejected: str,
    gold_cid: Optional[int],
    allowed_cids: Sequence[int],
    max_len: int = 3584,
    cid_prefix_w: float = 1.5,
    cid_suffix_w: float = 4.5,
) -> Optional[Dict[str, Any]]:
    """Tokenize (prompt+chosen, prompt+rejected) with divergent-suffix chunk_id weights on chosen NLL."""
    msgs = [{"role": "user", "content": prompt}]
    try:
        prompt_text = tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
    except TypeError:
        prompt_text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    eos = tokenizer.eos_token or "<|endoftext|>"
    p_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
    w_ids = tokenizer(prompt_text + chosen + eos, add_special_tokens=False, truncation=True, max_length=max_len)["input_ids"]
    l_ids = tokenizer(prompt_text + rejected + eos, add_special_tokens=False, truncation=True, max_length=max_len)["input_ids"]

    pw_len = min(len(p_ids), len(w_ids))
    pl_len = min(len(p_ids), len(l_ids))
    if len(w_ids) <= pw_len + 1 or len(l_ids) <= pl_len + 1:
        return None

    w_labels = [-100] * pw_len + w_ids[pw_len:]
    l_labels = [-100] * pl_len + l_ids[pl_len:]
    w_weights = [0.0] * pw_len + [1.0] * (len(w_ids) - pw_len)

    marker = '"chunk_id":'
    m_pos = chosen.rfind(marker)
    if m_pos >= 0:
        val_start = m_pos + len(marker)
        end_brace = chosen.find("}", val_start)
        val_end = end_brace if end_brace >= 0 else len(chosen)
        lcp = compute_cid_lcp_len(gold_cid, allowed_cids)
        div_char = min(val_end, val_start + lcp)

        t_val_s = len(tokenizer(prompt_text + chosen[:val_start], add_special_tokens=False)["input_ids"])
        t_div_s = len(tokenizer(prompt_text + chosen[:div_char], add_special_tokens=False)["input_ids"])
        t_val_e = len(tokenizer(prompt_text + chosen[:val_end], add_special_tokens=False)["input_ids"])

        # Emphasize token index starting at val_start..t_div_s as prefix, then t_div_s..t_val_e as suffix
        for ti in range(max(pw_len, t_val_s), min(len(w_ids), t_div_s)):
            w_weights[ti] = float(cid_prefix_w)
        # Include token covering div_char if tokenizer grouped prefix+divergent digits into one token
        suf_start = max(pw_len, min(t_div_s, max(t_val_s, t_val_e - 1))) if t_div_s == t_val_e and t_val_e > t_val_s else max(pw_len, t_div_s)
        for ti in range(suf_start, min(len(w_ids), t_val_e)):
            w_weights[ti] = float(cid_suffix_w)

    return {
        "input_ids": w_ids,  # for length bucketing
        "w_ids": w_ids,
        "w_labels": w_labels,
        "w_weights": w_weights,
        "l_ids": l_ids,
        "l_labels": l_labels,
    }


def compute_anchored_cpo_loss(
    logits_w: Any,
    labels_w: Any,
    weights_w: Any,
    logits_l: Any,
    labels_l: Any,
    beta: float = 4.0,
    margin: float = 0.35,
    alpha_nll: float = 1.0,
) -> Tuple[Any, float, float, float]:
    """
    Anchored Margin-CPO loss (no reference model required):
      L = alpha_nll * L_weighted_NLL(y_w) + E[-log sigmoid(beta * (mean_lp_w - mean_lp_l - margin))]
    """
    import torch
    import torch.nn.functional as F

    def _seq_logps(logits: Any, labels: Any, weights: Optional[Any] = None) -> Tuple[Any, Any]:
        s_log = logits[:, :-1, :]
        s_lab = labels[:, 1:]
        mask = s_lab != -100
        if int(mask.sum().item()) == 0:
            z = logits.sum() * 0.0
            return torch.zeros(logits.shape[0], device=logits.device, dtype=torch.float32), z
        b_idx, t_idx = mask.nonzero(as_tuple=True)
        sel_logits = s_log[b_idx, t_idx].float()
        sel_lab = s_lab[b_idx, t_idx]
        tok_lp = -F.cross_entropy(sel_logits, sel_lab, reduction="none")
        seq_sum = torch.zeros(logits.shape[0], device=logits.device, dtype=torch.float32)
        seq_cnt = torch.zeros(logits.shape[0], device=logits.device, dtype=torch.float32)
        seq_sum.index_add_(0, b_idx, tok_lp)
        seq_cnt.index_add_(0, b_idx, torch.ones_like(tok_lp))
        mean_lp = seq_sum / seq_cnt.clamp(min=1.0)
        if weights is None:
            return mean_lp, logits.sum() * 0.0
        sel_w = weights[:, 1:][b_idx, t_idx].float()
        nll = -(tok_lp * sel_w).sum() / sel_w.sum().clamp(min=1e-6)
        return mean_lp, nll

    mean_lp_w, nll_w = _seq_logps(logits_w, labels_w, weights_w)
    mean_lp_l, _ = _seq_logps(logits_l, labels_l, None)

    scaled_diff = beta * (mean_lp_w - mean_lp_l - margin)
    cpo_loss = -F.logsigmoid(scaled_diff).mean()
    total_loss = alpha_nll * nll_w + cpo_loss
    acc = float(((mean_lp_w - mean_lp_l) > 0).float().mean().item())
    return total_loss, float(nll_w.item()), float(cpo_loss.item()), acc


def mine_cpo_pairs_from_rs_cache(
    records: Sequence[Dict[str, Any]],
    rs_outputs: Dict[str, List[Tuple[str, str]]],
    max_pairs: int = 3500,
    val_holdout_pairs: int = 200,
    seed: int = 42,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    """Mine clean, non-redundant CPO pairs targeting wrong_cid_em, boundary_miss, false_abstain, and wrong_ans."""
    rng = random.Random(seed)
    by_cat: Dict[str, List[Tuple[float, Dict[str, Any]]]] = {
        "wrong_cid_em": [],
        "boundary_miss": [],
        "false_abstain": [],
        "wrong_ans": [],
    }
    stats: Counter = Counter()

    for rec in records:
        if int(rec.get("is_unanswerable", 0)) == 1:
            continue
        qid = rec["q_id"]
        cands = rs_outputs.get(qid, [])
        if not cands:
            continue
        gold_ans = rec["gold_answer"]
        gold_cid = rec["primary_chunk_id"]
        if gold_cid is None or not gold_ans:
            continue
        allowed = extract_allowed_cids(rec["prompt"])
        if int(gold_cid) not in allowed:
            continue
        supp = set(rec.get("supporting_chunk_ids", []))
        qt = rec.get("q_type", "single_hop")
        src = rec.get("source", "")

        # Aggregate mistakes (prefer deterministic greedy mistakes, then higher frequency)
        cand_scores: Dict[str, Dict[str, Any]] = {}
        for mode, txt in cands:
            t_clean = (txt or "").strip()
            if not t_clean:
                continue
            inf = compute_answerer_v4_reward(t_clean, gold_ans, gold_cid, 0, allowed, supp)
            if inf["valid_json"] == 0:
                continue
            if inf["em"] > 0.5 and inf["prim_hit"] > 0.5:
                continue
            # Ensure rejected string actually differs from chosen target
            if t_clean == rec["target"].strip():
                continue

            if inf["em"] > 0.5 and inf["prim_hit"] < 0.5:
                cat = "wrong_cid_em"
            elif inf["span_boundary_miss"] == 1:
                cat = "boundary_miss"
            elif inf["false_abstain"] == 1:
                cat = "false_abstain"
            else:
                cat = "wrong_ans"

            entry = cand_scores.setdefault(t_clean, {"cat": cat, "count": 0, "greedy": 0, "f1": inf["f1"]})
            entry["count"] += 1
            if mode.endswith(":greedy"):
                entry["greedy"] = 1

        if not cand_scores:
            stats["skipped_all_correct"] += 1
            continue

        # Pick strongest negative for the highest-priority mistake category present on this item
        cat_priority = ("wrong_cid_em", "boundary_miss", "false_abstain", "wrong_ans")
        chosen_neg, chosen_cat, chosen_meta = None, "", None
        for cp in cat_priority:
            c_cands = [(txt, meta) for txt, meta in cand_scores.items() if meta["cat"] == cp]
            if c_cands:
                c_cands.sort(key=lambda x: (-x[1]["greedy"], -x[1]["count"], -x[1]["f1"], x[0]))
                chosen_neg, chosen_meta = c_cands[0]
                chosen_cat = cp
                break

        if not chosen_neg or chosen_meta is None:
            continue

        stats[f"avail_{chosen_cat}"] += 1
        prio = (
            (1.5 if chosen_meta["greedy"] else 0.0)
            + 0.25 * min(chosen_meta["count"], 6)
            + (0.8 if src.startswith("real_ltr_v3") else 0.0)
            + (0.6 if qt.startswith("bridge_") else (0.4 if qt.startswith("comparison_") else 0.0))
            + (0.4 if "jaquad" in src else 0.0)
            + rng.uniform(0.0, 0.05)
        )
        by_cat[chosen_cat].append((
            prio,
            {
                "q_id": qid,
                "q_type": qt,
                "source": src,
                "category": chosen_cat,
                "supporting_titles": list(rec.get("supporting_titles", [])),
                "primary_chunk_id": int(gold_cid),
                "allowed_cids": sorted(allowed),
                "prompt": rec["prompt"],
                "chosen": rec["target"],
                "rejected": chosen_neg,
            },
        ))

    # Split title-disjoint val_holdout first, then fill balanced train pairs up to max_pairs
    all_ranked: List[Tuple[float, Dict[str, Any]]] = []
    for cat_lst in by_cat.values():
        cat_lst.sort(key=lambda x: (-x[0], x[1]["q_id"]))
        all_ranked.extend(cat_lst)

    # Shuffle deterministically by title group for clean title-disjoint val holdout
    title_groups: Dict[str, List[Dict[str, Any]]] = {}
    for _, row in all_ranked:
        ts = [clean_title(t) for t in row.get("supporting_titles", []) if t]
        key = ts[0] if ts else f"__q_{row['q_id']}"
        title_groups.setdefault(key, []).append(row)

    t_keys = list(title_groups.keys())
    rng.shuffle(t_keys)
    val_pairs: List[Dict[str, Any]] = []
    val_titles: Set[str] = set()
    for tk in t_keys:
        if len(val_pairs) >= val_holdout_pairs:
            break
        grp = title_groups[tk]
        val_pairs.append(grp[0])
        for t in grp[0].get("supporting_titles", []):
            if t:
                val_titles.add(clean_title(t))

    quotas = {
        "wrong_cid_em": int(round(max_pairs * 0.40)),
        "boundary_miss": int(round(max_pairs * 0.30)),
        "false_abstain": int(round(max_pairs * 0.15)),
        "wrong_ans": max_pairs - int(round(max_pairs * 0.40)) - int(round(max_pairs * 0.30)) - int(round(max_pairs * 0.15)),
    }
    train_pairs: List[Dict[str, Any]] = []
    used_qids: Set[str] = {r["q_id"] for r in val_pairs}

    def _title_clean(row: Dict[str, Any]) -> bool:
        return not ({clean_title(t) for t in row.get("supporting_titles", []) if t} & val_titles)

    leftovers: List[Tuple[float, Dict[str, Any]]] = []
    for cat, cap in quotas.items():
        taken = 0
        for pr, row in by_cat[cat]:
            if row["q_id"] in used_qids or not _title_clean(row):
                continue
            if taken < cap:
                train_pairs.append(row)
                used_qids.add(row["q_id"])
                taken += 1
            else:
                leftovers.append((pr, row))

    if len(train_pairs) < max_pairs and leftovers:
        leftovers.sort(key=lambda x: (-x[0], x[1]["q_id"]))
        for _, row in leftovers:
            if row["q_id"] in used_qids:
                continue
            train_pairs.append(row)
            used_qids.add(row["q_id"])
            if len(train_pairs) >= max_pairs:
                break

    rng.shuffle(train_pairs)
    summary = {
        "train_pairs": len(train_pairs),
        "val_pairs": len(val_pairs),
        "train_by_category": dict(Counter(r["category"] for r in train_pairs)),
        "train_by_type": dict(Counter(r["q_type"] for r in train_pairs)),
        "train_by_source": dict(Counter(r["source"] for r in train_pairs)),
        "avail_stats": dict(stats),
    }
    return train_pairs, val_pairs, summary


def run_self_test() -> None:
    import torch

    class MockTok:
        eos_token = "<eos>"
        def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False):
            return f"<u:{msgs[0]['content']}>"
        def __call__(self, text, add_special_tokens=False, truncation=False, max_length=4096):
            return {"input_ids": [ord(c) % 64 for c in text][:max_length]}

    assert compute_cid_lcp_len(104521, [104521, 104529, 200001]) == 5
    ex = build_cpo_pair_example(
        MockTok(), "資料", '{"answer":"東京","chunk_id":104521}', '{"answer":"東京","chunk_id":104529}',
        gold_cid=104521, allowed_cids=[104521, 104529], cid_prefix_w=1.5, cid_suffix_w=4.5,
    )
    assert ex is not None
    assert sum(1 for w in ex["w_weights"] if abs(w - 1.5) < 1e-5) == 5
    assert sum(1 for w in ex["w_weights"] if abs(w - 4.5) < 1e-5) == 1

    # Loss sanity check
    lw = torch.randn(2, 8, 16, requires_grad=True)
    ll = torch.randn(2, 8, 16, requires_grad=True)
    lab_w = torch.tensor([[-100, -100, 1, 2, 3, 4, 5, -100], [-100, 1, 2, 3, 4, 5, 6, -100]])
    wt_w = torch.tensor([[0.0, 0.0, 1.0, 1.0, 1.5, 4.5, 1.0, 0.0], [0.0, 1.0, 1.0, 1.5, 4.5, 1.0, 1.0, 0.0]])
    lab_l = torch.tensor([[-100, -100, 1, 2, 3, 9, 5, -100], [-100, 1, 2, 3, 8, 5, 6, -100]])
    tot, nll, cpo, acc = compute_anchored_cpo_loss(lw, lab_w, wt_w, ll, lab_l)
    tot.backward()
    assert tot.item() > 0 and nll > 0 and cpo >= 0 and 0.0 <= acc <= 1.0

    # Pair miner sanity check
    ctxs = [{"chunk_id": 104521, "title": "記事A", "text": "本文A"}, {"chunk_id": 104522, "title": "記事B", "text": "本文B"}]
    recs = [{
        "q_id": f"q_{i}", "q_type": "bridge_strict", "source": "real_ltr_v3_2hop",
        "supporting_titles": [f"記事{i}"], "supporting_chunk_ids": [104521],
        "is_unanswerable": 0, "primary_chunk_id": 104521, "gold_answer": "東京駅",
        "prompt": format_answer_prompt(f"Q{i}", ctxs),
        "target": '{"answer":"東京駅","chunk_id":104521}',
    } for i in range(10)]
    rs = {f"q_{i}": [("s50:greedy", '{"answer":"東京駅","chunk_id":104522}')] for i in range(10)}
    tr_p, va_p, sm = mine_cpo_pairs_from_rs_cache(recs, rs, max_pairs=8, val_holdout_pairs=2, seed=42)
    assert len(va_p) == 2 and len(tr_p) == 8 and sm["train_by_category"].get("wrong_cid_em", 0) == 8
    print("PILOT_STEP12B_OFFLINE_CPO_SELF_TEST_PASSED", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 12 Pilot P1-A: Offline Anchored Margin-CPO + Soup Eval")
    parser.add_argument("--base_train", default="/content/drive/MyDrive/llm2026-final/Productions20261118/Phase7_Next_Steps/answerer_v2_data/p1_answerer_train.jsonl")
    parser.add_argument("--real_ltr_v3_cache", default="/content/drive/MyDrive/llm2026-final/Productions20261118/Phase7_Next_Steps/answerer_v4_data/_ckpt/real_q2_ltr_v3_records.jsonl")
    parser.add_argument("--rs_cache_pkl", default="/content/drive/MyDrive/llm2026-final/Productions20261118/Phase7_Next_Steps/answerer_v5_data/_ckpt/rs_outputs_v5_cache.pkl")
    parser.add_argument("--rag_eval_1200", default="/content/drive/MyDrive/llm2026-final/Productions20261118/Phase4_train_p3_q2_grpo/Phase4_train_p3_q2_grpo/rag_eval_1200.jsonl")
    parser.add_argument("--natural_eval_path", default="")
    parser.add_argument("--feat_pkl", default="/content/drive/MyDrive/llm2026-final/Productions20261118/Phase7_Next_Steps/step9_ltr_v3_data/step9b_features_full_train_18309929.pkl")
    parser.add_argument("--ltr_v3_bundle", default="/content/drive/MyDrive/llm2026-final/Productions20261118/Phase7_Next_Steps/step9_ltr_v3_full_out/ltr_v3_bundle.pkl")
    parser.add_argument("--local_data", default="/content/rag_data")
    parser.add_argument("--init_model_dir", default="/content/drive/MyDrive/llm2026-final/Productions20261118/Phase7_Next_Steps/answerer_v4_sft_model/merged_answerer_v4_sft_model")
    parser.add_argument("--step8_soup_dir", default="/content/drive/MyDrive/llm2026-final/Productions20261118/Phase7_Next_Steps/answerer_v3_grpo_model/soup_ans_v3_07_old_03")
    parser.add_argument("--champ_soup_dir", default="/content/drive/MyDrive/llm2026-final/Productions20261118/Phase7_Next_Steps/answerer_v4_sft_soup_out/soup_v4sft_50_v3_50")
    parser.add_argument("--out_dir", default="/content/drive/MyDrive/llm2026-final/Productions20261118/Phase7_Next_Steps/pilot_step12b_cpo_out")
    parser.add_argument("--max_pairs", type=int, default=3500)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--grad_accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2.0e-5)
    parser.add_argument("--beta", type=float, default=4.0)
    parser.add_argument("--margin", type=float, default=0.35)
    parser.add_argument("--alpha_nll", type=float, default=1.0)
    parser.add_argument("--cid_prefix_w", type=float, default=1.5)
    parser.add_argument("--cid_suffix_w", type=float, default=4.5)
    parser.add_argument("--lora_r", type=int, default=16)
    parser.add_argument("--lora_alpha", type=int, default=32)
    parser.add_argument("--eval_steps", type=int, default=55)
    parser.add_argument("--max_eval_per_axis", type=int, default=0)
    parser.add_argument("--no_grad_ckpt", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--self_test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        run_self_test()
        return

    import torch
    from peft import LoraConfig, PeftModel, TaskType, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

    t0 = time.time()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)
    ckpt_dir = os.path.join(args.out_dir, "_best_ckpt")
    merged_dir = os.path.join(args.out_dir, "merged_v4_cpo_model")

    nat_eval_path = args.natural_eval_path or resolve_existing_path([
        "/content/drive/MyDrive/llm2026-final/Productions20261118/Phase7_Next_Steps/features_natural_core/natural_qa_matched_v1/eval_natural_core.jsonl",
        "/content/drive/MyDrive/llm2026-final/Productions20261118/Phase7_Next_Steps/natural_qa_matched_v1/eval_natural_core.jsonl",
    ])
    forbidden_titles = extract_eval_titles([args.rag_eval_1200, nat_eval_path])

    print("[Pilot12B] Loading normalized records + rs_outputs_v5_cache.pkl...", flush=True)
    base_raw = load_jsonl(args.base_train)
    real_raw = load_jsonl(args.real_ltr_v3_cache) if os.path.isfile(args.real_ltr_v3_cache) else []
    all_records = [_record_norm(r) for r in (base_raw + real_raw)]
    with open(args.rs_cache_pkl, "rb") as f:
        rs_outputs = pickle.load(f)

    train_pairs, val_pairs, prep_summary = mine_cpo_pairs_from_rs_cache(
        all_records, rs_outputs, max_pairs=args.max_pairs, val_holdout_pairs=200, seed=args.seed,
    )
    print(f"[Pilot12B] Mined pairs summary: {json.dumps(prep_summary, ensure_ascii=False)}", flush=True)
    tr_titles = {clean_title(t) for r in train_pairs for t in r.get("supporting_titles", []) if t}
    va_titles = {clean_title(t) for r in val_pairs for t in r.get("supporting_titles", []) if t}
    assert not ((tr_titles | va_titles) & forbidden_titles), "Eval title leak detected in CPO pairs!"
    assert not (tr_titles & va_titles), "Train/Val title leak detected in CPO pairs!"

    init_model, init_rev = resolve_model_ref(args.init_model_dir, "", BASE_QWEN_ID, BASE_QWEN_REV)
    tok_kw = {"revision": init_rev} if init_rev else {}
    tokenizer = AutoTokenizer.from_pretrained(init_model, **tok_kw)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id

    train_ex = [
        x for r in train_pairs
        if (x := build_cpo_pair_example(
            tokenizer, r["prompt"], r["chosen"], r["rejected"], r["primary_chunk_id"], r["allowed_cids"],
            max_len=3584, cid_prefix_w=args.cid_prefix_w, cid_suffix_w=args.cid_suffix_w,
        )) is not None
    ]
    val_ex = [
        x for r in val_pairs
        if (x := build_cpo_pair_example(
            tokenizer, r["prompt"], r["chosen"], r["rejected"], r["primary_chunk_id"], r["allowed_cids"],
            max_len=3584, cid_prefix_w=args.cid_prefix_w, cid_suffix_w=args.cid_suffix_w,
        )) is not None
    ]
    print(f"[Pilot12B] Tokenized CPO pairs: train={len(train_ex)}, val={len(val_ex)}", flush=True)

    def collate_cpo(examples: Sequence[Dict[str, Any]], idxs: Sequence[int]) -> Dict[str, torch.Tensor]:
        def _pad_side(ids_key: str, lab_key: str, wt_key: Optional[str]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
            max_l = max(len(examples[i][ids_key]) for i in idxs)
            ii, aa, ll, ww = [], [], [], []
            for i in idxs:
                b = examples[i]
                pad_n = max_l - len(b[ids_key])
                ii.append(b[ids_key] + [pad_id] * pad_n)
                aa.append([1] * len(b[ids_key]) + [0] * pad_n)
                ll.append(b[lab_key] + [-100] * pad_n)
                if wt_key is not None:
                    ww.append(b[wt_key] + [0.0] * pad_n)
            return (
                torch.tensor(ii, dtype=torch.long),
                torch.tensor(aa, dtype=torch.long),
                torch.tensor(ll, dtype=torch.long),
                torch.tensor(ww, dtype=torch.float32) if wt_key is not None else None,
            )

        wi, wa, wl, ww = _pad_side("w_ids", "w_labels", "w_weights")
        li, la, ll, _ = _pad_side("l_ids", "l_labels", None)
        return {"w_ids": wi, "w_attn": wa, "w_labels": wl, "w_weights": ww, "l_ids": li, "l_attn": la, "l_labels": ll}

    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if use_bf16 else torch.float16
    device = "cuda" if torch.cuda.is_available() else "cpu"

    try:
        base_model = AutoModelForCausalLM.from_pretrained(init_model, torch_dtype=dtype, attn_implementation="sdpa", **tok_kw)
    except Exception:
        base_model = AutoModelForCausalLM.from_pretrained(init_model, torch_dtype=dtype, **tok_kw)
    if not args.no_grad_ckpt:
        base_model.gradient_checkpointing_enable()
    disable_peft_torchao()
    lora_cfg = LoraConfig(task_type=TaskType.CAUSAL_LM, r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=0.05, target_modules="all-linear")
    model = get_peft_model(base_model, lora_cfg).to(device)
    model.print_trainable_parameters()

    def eval_cpo_val() -> Dict[str, float]:
        model.eval()
        tot_l, tot_nll, tot_cpo, tot_acc, nb = 0.0, 0.0, 0.0, 0.0, 0
        with torch.inference_mode():
            for b_idxs in make_length_bucket_batches(val_ex, args.batch_size, shuffle=False):
                bt = collate_cpo(val_ex, b_idxs)
                with torch.amp.autocast("cuda", dtype=dtype, enabled=(device == "cuda")):
                    lw = model(input_ids=bt["w_ids"].to(device), attention_mask=bt["w_attn"].to(device), use_cache=False).logits
                    ll = model(input_ids=bt["l_ids"].to(device), attention_mask=bt["l_attn"].to(device), use_cache=False).logits
                loss, nll, cpo, acc = compute_anchored_cpo_loss(
                    lw, bt["w_labels"].to(device), bt["w_weights"].to(device), ll, bt["l_labels"].to(device),
                    beta=args.beta, margin=args.margin, alpha_nll=args.alpha_nll,
                )
                tot_l += float(loss.item())
                tot_nll += nll
                tot_cpo += cpo
                tot_acc += acc
                nb += 1
        model.train()
        d = max(1, nb)
        return {"val_loss": tot_l / d, "val_nll": tot_nll / d, "val_cpo": tot_cpo / d, "val_pref_acc": tot_acc / d}

    batches = make_length_bucket_batches(train_ex, args.batch_size, shuffle=True, seed=args.seed)
    total_opt_steps = max(1, math.ceil(len(batches) / args.grad_accum))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    scheduler = get_cosine_schedule_with_warmup(optimizer, max(10, int(0.08 * total_opt_steps)), total_opt_steps)

    init_v = eval_cpo_val()
    best_score = init_v["val_loss"]
    best_step = 0
    if os.path.isdir(ckpt_dir):
        shutil.rmtree(ckpt_dir)
    model.save_pretrained(ckpt_dir)
    history = [{"step": 0, **{k: round(v, 5) for k, v in init_v.items()}}]
    print(f"[Pilot12B] Init Val: {json.dumps(history[0])}, total_opt_steps={total_opt_steps}", flush=True)

    model.train()
    optimizer.zero_grad(set_to_none=True)
    global_step = 0
    running: List[float] = []
    for bi, b_idxs in enumerate(batches, 1):
        bt = collate_cpo(train_ex, b_idxs)
        with torch.amp.autocast("cuda", dtype=dtype, enabled=(device == "cuda")):
            lw = model(input_ids=bt["w_ids"].to(device), attention_mask=bt["w_attn"].to(device), use_cache=False).logits
            ll = model(input_ids=bt["l_ids"].to(device), attention_mask=bt["l_attn"].to(device), use_cache=False).logits
        loss, _, _, _ = compute_anchored_cpo_loss(
            lw, bt["w_labels"].to(device), bt["w_weights"].to(device), ll, bt["l_labels"].to(device),
            beta=args.beta, margin=args.margin, alpha_nll=args.alpha_nll,
        )
        (loss / args.grad_accum).backward()
        running.append(float(loss.item()))

        if bi % args.grad_accum == 0 or bi == len(batches):
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            global_step += 1

            if global_step % 25 == 0:
                ml = sum(running[-25:]) / max(1, len(running[-25:]))
                print(f"  [CPO Step {global_step}/{total_opt_steps}] loss={ml:.5f} ({time.time() - t0:.1f}s)", flush=True)

            if args.eval_steps > 0 and (global_step % args.eval_steps == 0 or bi == len(batches)):
                vm = eval_cpo_val()
                row = {"step": global_step, **{k: round(v, 5) for k, v in vm.items()}}
                history.append(row)
                tag = ""
                if vm["val_loss"] < best_score:
                    best_score, best_step = vm["val_loss"], global_step
                    if os.path.isdir(ckpt_dir):
                        shutil.rmtree(ckpt_dir)
                    model.save_pretrained(ckpt_dir)
                    tag = " *BEST*"
                print(f"  [Eval @ step {global_step}] {json.dumps(row)}{tag}", flush=True)

    del model, base_model, optimizer, scheduler
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print(f"[Pilot12B] Merging best CPO ckpt (step={best_step}, val_loss={best_score:.5f})...", flush=True)
    merge_base = AutoModelForCausalLM.from_pretrained(init_model, torch_dtype=dtype, **tok_kw)
    merged = PeftModel.from_pretrained(merge_base, ckpt_dir).merge_and_unload()
    if os.path.isdir(merged_dir):
        shutil.rmtree(merged_dir)
    os.makedirs(merged_dir, exist_ok=True)
    merged.save_pretrained(merged_dir, safe_serialization=True)
    tokenizer.save_pretrained(merged_dir)
    base_cond_cfg = fetch_base_qwen_config()
    finalize_qwen_model_dir(merged_dir, base_cond_cfg, ref_dir=merged_dir)
    del merge_base
    gc.collect()

    # Build 3 controlled Soups in CPU RAM: vs Step8_Soup (0.3, 0.5) and vs Champ_50_50 (0.5)
    sd_cpo = {k: v.detach().cpu().clone() for k, v in merged.state_dict().items()}
    eval_models: List[Tuple[str, str]] = [("v4_CPO", merged_dir)]

    m_s8 = AutoModelForCausalLM.from_pretrained(args.step8_soup_dir, torch_dtype=torch.bfloat16)
    sd_s8 = {k: v.detach().cpu().clone() for k, v in m_s8.state_dict().items()}
    del m_s8
    for a_cpo in (0.30, 0.50):
        tag = f"Soup_cpo_{int(round(a_cpo*100)):02d}_s8_{int(round((1-a_cpo)*100)):02d}"
        sdir = os.path.join(args.out_dir, tag.lower())
        if os.path.isdir(sdir):
            shutil.rmtree(sdir)
        os.makedirs(sdir, exist_ok=True)
        blended, _ = interpolate_state_dicts(sd_cpo, sd_s8, alpha_new=a_cpo)
        merged.load_state_dict(blended, strict=False)
        merged.save_pretrained(sdir, safe_serialization=True)
        tokenizer.save_pretrained(sdir)
        finalize_qwen_model_dir(sdir, base_cond_cfg, ref_dir=merged_dir)
        eval_models.append((tag, sdir))

    if os.path.isdir(args.champ_soup_dir):
        m_ch = AutoModelForCausalLM.from_pretrained(args.champ_soup_dir, torch_dtype=torch.bfloat16)
        sd_ch = {k: v.detach().cpu().clone() for k, v in m_ch.state_dict().items()}
        del m_ch
        sdir = os.path.join(args.out_dir, "soup_cpo_50_champ_50")
        if os.path.isdir(sdir):
            shutil.rmtree(sdir)
        os.makedirs(sdir, exist_ok=True)
        blended, _ = interpolate_state_dicts(sd_cpo, sd_ch, alpha_new=0.50)
        merged.load_state_dict(blended, strict=False)
        merged.save_pretrained(sdir, safe_serialization=True)
        tokenizer.save_pretrained(sdir)
        finalize_qwen_model_dir(sdir, base_cond_cfg, ref_dir=merged_dir)
        eval_models.append(("Soup_cpo_50_champ_50", sdir))

    del merged, sd_cpo, sd_s8
    gc.collect()

    # Full 1,650-item Dual-Axis vLLM Eval on exact Step 9B LTR_v3
    with open(args.feat_pkl, "rb") as f:
        cache = pickle.load(f)
    with open(args.ltr_v3_bundle, "rb") as f:
        ltr_bundle = pickle.load(f)
    eval_b = [it for it in cache["items"] if it.get("_split") == "eval_b"]
    eval_a = [it for it in cache["items"] if it.get("_split") == "eval_a"]
    if args.max_eval_per_axis > 0:
        eval_b = eval_b[: args.max_eval_per_axis]
        eval_a = eval_a[: args.max_eval_per_axis]
    eval_qids = [it["q_id"] for it in (eval_b + eval_a)]
    ranked_by_qid = score_and_select_ltr_v3_bundle(ltr_bundle, cache["rows_by_qid"], cache["pair_candidates_by_qid"], qids_subset=eval_qids)

    from benchmark_rag_retrieval import ChunkStore, HF_REPO, HF_REVISION

    chunks_dir = os.path.join(args.local_data, "data", "chunks")
    offsets_file = os.path.join(args.local_data, "index", "chunk_offsets.npy")
    if not os.path.isdir(chunks_dir) or not os.path.isfile(offsets_file):
        from huggingface_hub import get_token, snapshot_download

        token = os.environ.get("HF_READ_TOKEN") or os.environ.get("HF_TOKEN") or get_token()
        snapshot_download(
            repo_id=HF_REPO, repo_type="dataset", revision=HF_REVISION,
            local_dir=args.local_data, allow_patterns=["data/chunks/chunks-*.jsonl", "index/chunk_offsets.npy"], token=token,
        )
    store = ChunkStore(chunks_dir, os.path.join(args.local_data, "index"))
    all_cids = sorted({c for qid in eval_qids for c in ranked_by_qid.get(qid, [])})
    cmap = {int(c["chunk_id"]): c for c in store.get_chunks(all_cids)}
    store.close()

    all_prompts, all_ctxs = [], []
    for it in (eval_b + eval_a):
        ctxs = [cmap[c] for c in ranked_by_qid.get(it["q_id"], []) if c in cmap]
        all_prompts.append(format_answer_prompt(it["question"], ctxs))
        all_ctxs.append(ctxs)
    n_b = len(eval_b)

    eval_results: Dict[str, Any] = {}
    for label, mdir in eval_models:
        outs = generate_answerer_outputs_v2(
            mdir, None, all_prompts, all_ctxs, dtype_str="bfloat16", max_new_tokens=128, gpu_memory_utilization=0.55,
        )
        ax_b = score_axis_predictions(eval_b, outs[:n_b], group_key="q_type")
        ax_a = score_axis_predictions(eval_a, outs[n_b:], group_key="synthesis_source")
        flat = summarize_dual_metrics(ax_a, ax_b)
        eval_results[label] = {"model_dir": mdir, "summary": flat, "axis_a": ax_a, "axis_b": ax_b}
        print(
            f"  [{label:26s}] joint={flat['dual_joint']:.4f} | EM={flat['dual_em']:.4f} "
            f"CID={flat['dual_prim_cid']:.4f} | AxA=({flat['ax_a_em']:.4f}/{flat['ax_a_cid']:.4f}, ab={flat['ax_a_abst']:.4f}) | "
            f"AxB=({flat['ax_b_em']:.4f}/{flat['ax_b_cid']:.4f}, bs={flat['ax_b_bs_em']:.4f}, "
            f"cd={flat['ax_b_cmp_cd_em']:.4f}/{flat['ax_b_cmp_cd_cid']:.4f})",
            flush=True,
        )

    ranked = sorted(eval_results.items(), key=lambda kv: (-kv[1]["summary"]["dual_joint"], -kv[1]["summary"]["dual_em"]))
    best_name, best_info = ranked[0]
    out_json = os.path.join(args.out_dir, "pilot_step12b_cpo_summary.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(
            {
                "prep_summary": prep_summary,
                "best_step": best_step,
                "history": history,
                "best_model": best_name,
                "best_summary": best_info["summary"],
                "eval_results": eval_results,
                "elapsed_sec": round(time.time() - t0, 2),
            },
            f,
            ensure_ascii=False,
            indent=2,
        )
    print(f"\n[Done] Best={best_name} (joint={best_info['summary']['dual_joint']:.4f}, EM={best_info['summary']['dual_em']:.4f}) -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
