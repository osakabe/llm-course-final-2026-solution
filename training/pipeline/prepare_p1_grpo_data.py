#!/usr/bin/env python3
"""
Phase 6-P1 Stage 2 Data Prep:
Pre-filter Answerer prompts using vLLM (G=6, T=0.7) to select high-signal
questions with reward variance for Direct-JSON GRPO, plus shared reward utilities.

Compliance (Rule 6.2): Never prints or logs raw QA text.
"""

import argparse
from collections import Counter, defaultdict
import gc
import json
import os
import random
import re
import sys
import time
import unicodedata
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)


def normalize_ja_answer(s: Any) -> str:
    if s is None:
        return ""
    t = unicodedata.normalize("NFKC", str(s)).strip().lower()
    t = re.sub(r"[\s\u3000]+", "", t)
    t = re.sub(r"[。、．，,\.！？!?\(\)（）「」『』\[\]【】\"'`]+", "", t)
    return t


def char_f1(pred: str, gold: str) -> float:
    p = normalize_ja_answer(pred)
    g = normalize_ja_answer(gold)
    if not p or not g:
        return float(p == g)
    common = Counter(p) & Counter(g)
    n_same = sum(common.values())
    if n_same == 0:
        return 0.0
    prec = n_same / len(p)
    rec = n_same / len(g)
    return 2.0 * prec * rec / (prec + rec)


def parse_answer_json(raw_text: str) -> Tuple[Optional[str], Optional[int], bool]:
    """Parse JSON {"answer": ..., "chunk_id": ...} with fallback to trailing {...} block."""
    s = (raw_text or "").strip()
    candidates = [s]
    m_all = list(re.finditer(r"\{[^{}]*\}", s, flags=re.DOTALL))
    if m_all:
        candidates.append(m_all[-1].group(0))
    for cand in candidates:
        try:
            obj = json.loads(cand)
        except Exception:
            continue
        if not isinstance(obj, dict) or "answer" not in obj or "chunk_id" not in obj:
            continue
        ans = obj.get("answer")
        cid = obj.get("chunk_id")
        if ans is None:
            continue
        ans_s = str(ans).strip()
        if cid is None:
            return ans_s, None, True
        if isinstance(cid, bool):
            return ans_s, None, False
        try:
            return ans_s, int(cid), True
        except Exception:
            return ans_s, None, False
    return None, None, False


def extract_allowed_cids(prompt: str) -> Set[int]:
    return {int(m) for m in re.findall(r"\[chunk_id=(\d+)\]", prompt or "")}


def compute_grpo_reward(
    raw_output: str,
    gold_answer: str,
    gold_cid: Optional[int],
    is_unanswerable: int,
    allowed_cids: Optional[Set[int]] = None,
) -> Dict[str, Any]:
    """
    Compute verified GRPO reward in [-0.3, +1.0] range (Dr. GRPO friendly):
      - Invalid JSON: -0.30
      - Unanswerable item: +0.85 if exact abstention (chunk_id=None), else 0.0 (or -0.15 if out-of-ctx cid)
      - Answerable item:
          base = 0.55 * (0.75 * EM + 0.25 * F1) + 0.25 * cid_hit + 0.20 * (EM and cid_hit)  -> max 1.00
          penalties: -0.15 if cid not in allowed_cids; -0.15 if false abstention ("資料からは特定できません")
    """
    pred_ans, pred_cid, valid = parse_answer_json(raw_output)
    if not valid or pred_ans is None:
        return {"reward": -0.30, "valid_json": 0, "em": 0.0, "f1": 0.0, "cid_hit": 0.0, "in_ctx": 0}

    is_abstain = (normalize_ja_answer(pred_ans) == normalize_ja_answer("資料からは特定できません")) and (pred_cid is None)
    in_ctx = 1 if (pred_cid is None or allowed_cids is None or pred_cid in allowed_cids) else 0

    if int(is_unanswerable) == 1:
        if is_abstain:
            return {"reward": 0.85, "valid_json": 1, "em": 1.0, "f1": 1.0, "cid_hit": 1.0, "in_ctx": 1}
        pen = -0.15 if (pred_cid is not None and not in_ctx) else 0.0
        return {"reward": pen, "valid_json": 1, "em": 0.0, "f1": 0.0, "cid_hit": 0.0, "in_ctx": in_ctx}

    if is_abstain:
        return {"reward": -0.15, "valid_json": 1, "em": 0.0, "f1": 0.0, "cid_hit": 0.0, "in_ctx": 1}

    em = 1.0 if normalize_ja_answer(pred_ans) == normalize_ja_answer(gold_answer) else 0.0
    f1 = char_f1(pred_ans, gold_answer)
    cid_hit = 1.0 if (gold_cid is not None and pred_cid == int(gold_cid)) else 0.0
    both = 1.0 if (em > 0.5 and cid_hit > 0.5) else 0.0

    r = 0.55 * (0.75 * em + 0.25 * f1) + 0.25 * cid_hit + 0.20 * both
    if pred_cid is not None and not in_ctx:
        r -= 0.15
    r = max(-0.30, min(1.00, r))
    return {"reward": float(r), "valid_json": 1, "em": em, "f1": f1, "cid_hit": cid_hit, "in_ctx": in_ctx}


def select_grpo_candidates(rows: Sequence[Dict[str, Any]], max_candidates: int = 5000, seed: int = 42) -> List[Dict[str, Any]]:
    rng = random.Random(seed)
    by_type: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    unans: List[Dict[str, Any]] = []
    for r in rows:
        if int(r.get("is_unanswerable", 0)) == 1:
            unans.append(r)
        else:
            by_type[r.get("q_type", "single_hop")].append(r)
    for lst in by_type.values():
        rng.shuffle(lst)
    rng.shuffle(unans)

    # Focus on multi-hop bottlenecks + comparison cid accuracy + small anchor of single_hop / unanswerable
    quotas = {
        "bridge_strict": 1400,
        "bridge_normal": 1400,
        "bridge_relational": 400,
        "comparison_cross_date": 750,
        "comparison_same_pred": 550,
        "single_hop": 400,
    }
    selected: List[Dict[str, Any]] = []
    for qt, cap in quotas.items():
        selected.extend(by_type.get(qt, [])[:cap])
    selected.extend(unans[:100])
    rng.shuffle(selected)
    return selected[:max_candidates]


def select_grpo_val(val_rows: Sequence[Dict[str, Any]], max_val: int = 200, seed: int = 42) -> List[Dict[str, Any]]:
    rng = random.Random(seed)
    by_type: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in val_rows:
        by_type[r.get("q_type", "single_hop")].append(r)
    for lst in by_type.values():
        rng.shuffle(lst)
    quotas = {
        "bridge_strict": 50,
        "bridge_normal": 50,
        "bridge_relational": 20,
        "comparison_cross_date": 30,
        "comparison_same_pred": 20,
        "single_hop": 30,
    }
    selected: List[Dict[str, Any]] = []
    for qt, cap in quotas.items():
        selected.extend(by_type.get(qt, [])[:cap])
    if len(selected) < max_val:
        used = {id(x) for x in selected}
        rem = [r for r in val_rows if id(r) not in used]
        rng.shuffle(rem)
        selected.extend(rem[: max_val - len(selected)])
    return selected[:max_val]


def filter_records_by_rollout_rewards(
    items: Sequence[Dict[str, Any]],
    rollout_texts_per_item: Sequence[Sequence[str]],
    max_keep: int = 2400,
    seed: int = 42,
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """Keep variance items first, then salvageable zero-reward items (valid JSON + in-context cid)."""
    rng = random.Random(seed)
    variance_items: List[Dict[str, Any]] = []
    salvage_zero_items: List[Dict[str, Any]] = []
    stats: Counter = Counter()

    for it, gens in zip(items, rollout_texts_per_item):
        t_obj = json.loads(it["target"])
        gold_ans = t_obj.get("answer", "")
        gold_cid = t_obj.get("chunk_id")
        is_unans = int(it.get("is_unanswerable", 0))
        allowed = extract_allowed_cids(it["prompt"])

        infos = [compute_grpo_reward(g, gold_ans, gold_cid, is_unans, allowed) for g in gens]
        rewards = [x["reward"] for x in infos]
        spread = max(rewards) - min(rewards) if rewards else 0.0
        mean_r = sum(rewards) / max(1, len(rewards))

        enriched = {
            **it,
            "gold_answer": gold_ans,
            "gold_cid": gold_cid,
            "allowed_cids": sorted(allowed),
            "pre_mean_reward": round(mean_r, 4),
            "pre_spread": round(spread, 4),
        }

        if spread >= 1e-4:
            stats["kept_variance"] += 1
            variance_items.append(enriched)
        elif mean_r >= 0.80:
            stats["dropped_all_perfect"] += 1
        else:
            has_valid_in_ctx = any(x["valid_json"] == 1 and x["in_ctx"] == 1 for x in infos)
            if has_valid_in_ctx:
                stats["salvage_valid_zero"] += 1
                salvage_zero_items.append(enriched)
            else:
                stats["dropped_hopeless_zero"] += 1

    # Prioritize variance items with genuine spread, then top up with salvageable hard items
    rng.shuffle(variance_items)
    rng.shuffle(salvage_zero_items)
    kept = variance_items[:max_keep]
    if len(kept) < max_keep:
        kept.extend(salvage_zero_items[: max_keep - len(kept)])
    rng.shuffle(kept)
    stats["final_kept"] = len(kept)
    return kept, dict(stats)


def run_self_test() -> None:
    allowed = {10, 11, 12}
    r_perf = compute_grpo_reward('{"answer":"東京","chunk_id":11}', "東京", 11, 0, allowed)
    assert abs(r_perf["reward"] - 1.0) < 1e-6

    r_f1_cid = compute_grpo_reward('{"answer":"東京都","chunk_id":11}', "東京", 11, 0, allowed)
    assert 0.30 < r_f1_cid["reward"] < 0.90

    r_bad_cid = compute_grpo_reward('{"answer":"東京","chunk_id":999}', "東京", 11, 0, allowed)
    assert r_bad_cid["reward"] < r_perf["reward"] - 0.50

    r_abstain = compute_grpo_reward('{"answer":"資料からは特定できません","chunk_id":null}', "東京", 11, 0, allowed)
    assert r_abstain["reward"] == -0.15

    r_unans = compute_grpo_reward('{"answer":"資料からは特定できません","chunk_id":null}', "資料からは特定できません", None, 1, allowed)
    assert r_unans["reward"] == 0.85

    r_bad_json = compute_grpo_reward('壊れたJSON', "東京", 11, 0, allowed)
    assert r_bad_json["reward"] == -0.30

    mock_items = [
        {"q_id": "1", "q_type": "bridge_strict", "is_unanswerable": 0, "prompt": "[chunk_id=10] a", "target": '{"answer":"東京","chunk_id":10}'},
        {"q_id": "2", "q_type": "single_hop", "is_unanswerable": 0, "prompt": "[chunk_id=20] b", "target": '{"answer":"大阪","chunk_id":20}'},
    ]
    mock_gens = [
        ['{"answer":"東京","chunk_id":10}', '{"answer":"京都","chunk_id":10}'],
        ['{"answer":"大阪","chunk_id":20}', '{"answer":"大阪","chunk_id":20}'],
    ]
    kept, st = filter_records_by_rollout_rewards(mock_items, mock_gens, max_keep=10)
    assert len(kept) == 1 and kept[0]["q_id"] == "1" and st["dropped_all_perfect"] == 1
    print(f"P1_GRPO_PREP_SELF_TEST_PASSED (stats={st})", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 6-P1 Stage 2: vLLM Difficulty Filter for GRPO")
    parser.add_argument("--data_dir", default="p1_answerer_data_v2")
    parser.add_argument("--sft_model_dir", default="p1_answerer_sft_cid15_full/merged_p1_sft_model")
    parser.add_argument("--out_dir", default="p1_grpo_data")
    parser.add_argument("--max_candidates", type=int, default=5000)
    parser.add_argument("--max_keep", type=int, default=2400)
    parser.add_argument("--max_val", type=int, default=200)
    parser.add_argument("--group_size", type=int, default=6)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--max_new_tokens", type=int, default=80)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--self_test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        run_self_test()
        return

    os.makedirs(args.out_dir, exist_ok=True)
    t0 = time.time()

    with open(os.path.join(args.data_dir, "p1_answerer_train.jsonl"), encoding="utf-8") as f:
        train_all = [json.loads(line) for line in f if line.strip()]
    with open(os.path.join(args.data_dir, "p1_answerer_val.jsonl"), encoding="utf-8") as f:
        val_all = [json.loads(line) for line in f if line.strip()]

    candidates = select_grpo_candidates(train_all, max_candidates=args.max_candidates, seed=args.seed)
    val_sub = select_grpo_val(val_all, max_val=args.max_val, seed=args.seed)
    print(f"[GRPO-Prep] Candidates={len(candidates):,} ({dict(Counter(x['q_type'] for x in candidates))}), Val={len(val_sub)}", flush=True)

    from vllm import LLM, SamplingParams
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.sft_model_dir)
    prompts_fmt = []
    for it in candidates:
        msgs = [{"role": "user", "content": it["prompt"]}]
        try:
            txt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            txt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        prompts_fmt.append(txt)

    llm = LLM(
        model=args.sft_model_dir,
        dtype="bfloat16",
        max_model_len=4096,
        gpu_memory_utilization=0.75,
        trust_remote_code=False,
    )
    sp = SamplingParams(
        n=args.group_size,
        temperature=args.temperature,
        top_p=0.95,
        max_tokens=args.max_new_tokens,
    )
    print(f"[GRPO-Prep] Running vLLM pre-rollout ({len(prompts_fmt):,} x G={args.group_size})...", flush=True)
    outs = llm.generate(prompts_fmt, sp, use_tqdm=True)
    rollouts = [[o.text for o in req_out.outputs] for req_out in outs]

    del llm
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass

    kept_train, stats = filter_records_by_rollout_rewards(
        candidates, rollouts, max_keep=args.max_keep, seed=args.seed
    )

    val_out_rows = []
    for it in val_sub:
        t_obj = json.loads(it["target"])
        val_out_rows.append({
            **it,
            "gold_answer": t_obj.get("answer", ""),
            "gold_cid": t_obj.get("chunk_id"),
            "allowed_cids": sorted(extract_allowed_cids(it["prompt"])),
        })

    train_path = os.path.join(args.out_dir, "p1_grpo_train.jsonl")
    val_path = os.path.join(args.out_dir, "p1_grpo_val.jsonl")
    for p, rows in ((train_path, kept_train), (val_path, val_out_rows)):
        with open(p, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    summary = {
        "candidates": len(candidates),
        "filter_stats": stats,
        "kept_by_type": dict(Counter(r["q_type"] for r in kept_train)),
        "val_count": len(val_out_rows),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    with open(os.path.join(args.out_dir, "p1_grpo_prep_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"[Done] Saved GRPO dataset to {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
