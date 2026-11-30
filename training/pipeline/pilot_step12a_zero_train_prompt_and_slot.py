#!/usr/bin/env python3
"""
Phase 12 Pilot P0-A + P0-B (Zero Training, ~8 min on G4):
Evaluates zero-training improvements over the `0.7912` Local / `0.799` LB champion
(`Soup_v4sft_50_v3_50` + Step 9B `LTR_v3_Lean55_SurgicalSlot33`) across ALL 1,650 items
(Axis A=450 + Axis B=1,200), tracking `Dual_EM`, `Dual_Prim_CID`, and `Dual_Joint`:

  1. P0-A Prompt Structure Ablation (editable `[step7.1]` static `answer_prompt`):
       - `p0_current`: exact baseline prompt
       - `p1_prim_rule`: adds crisp Primary `chunk_id` disambiguation instruction
       - `p2_query_sandwich`: repeats Question BEFORE Documents + at end (for causal GDN)
       - `p3_footer_sandwich`: Query-Sandwich + Primary rule + `[/chunk_id=N]` closing tag
  2. P0-B1 Slot Ordering Ablation (exact same selected K=5/7 chunks from `LTR_v3`):
       - `slot_prim_first`: moves highest `s_prim` chunk to index 0
       - `slot_prim_last`: moves highest `s_prim` chunk to last index (GDN recency slot)
  3. P0-B2 Zero-Training Weight Merging (Rule 6.4 legal within-family merges):
       - `Soup_v4_40_s8_60` (`0.40 * v4_SFT + 0.60 * Step8_Soup`)
       - `Soup_v4_45_s8_35_v3sft_20` (3-way blend adding `v3_SFT`)
       - `TIES_v4_50_s8_50_d06` (Base-anchored TIES-Merging trimming bottom 40% deltas)

Compliance (Rule 6.2): Never prints or logs raw QA text, titles, or chunk contents.
"""

import os

os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")

import argparse
import gc
import json
import pickle
import shutil
import sys
import time
import warnings
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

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

from eval_answerer_v2_dual_axis import generate_answerer_outputs_v2, score_axis_predictions  # noqa: E402
from prepare_answerer_v2_step6 import PROMPT_HEADER, PROMPT_Q_SEP, format_answer_prompt  # noqa: E402
from train_answerer_v2_step6 import _norm_param_key, finalize_qwen_model_dir  # noqa: E402
from train_lean_ltr_v2 import build_phase5_30_features, z_norm_arr  # noqa: E402
from train_ltr_v3_step9 import (  # noqa: E402
    BASE_DROP_FEATURES,
    aggregate_pair_to_node_features,
    build_extended_node_matrix,
    build_pair_matrix,
    predict_lr_lgb,
    surgical_slot_select,
)
from upload_phase6_hf import BASE_QWEN_ID, BASE_QWEN_REV, fetch_base_qwen_config  # noqa: E402


PRIM_RULE_HEADER = (
    "次の資料だけを根拠に質問に答えてください。資料から答えを確定できない場合は"
    "answer を「資料からは特定できません」、chunk_id を null としてください。\n"
    "回答の説明は含めず、JSONだけを返してください。キーは answer と chunk_id の2つです。"
    "answer は短い回答文字列、chunk_id は回答の根拠として最も直接的な資料の chunk_id(整数)を1つだけにしてください。\n"
    "複数の資料から答えを導く場合、最終的な答えそのものが書かれた資料の chunk_id を選び、比較問題では答えとなる側の資料の chunk_id を選んでください。\n"
    '形式: {"answer":"回答文字列","chunk_id":整数}\n\n'
)


def format_prompt_variant(question: str, contexts: Sequence[Dict[str, Any]], variant: str) -> str:
    """Format `[step7.1]` static `answer_prompt` variants for zero-train GDN ablation."""
    if variant == "p0_current":
        return format_answer_prompt(question, contexts)

    if variant == "p1_prim_rule":
        ctx_txt = "\n\n".join(
            f"[chunk_id={int(c['chunk_id'])}] {c['title']}\n{c['text']}" for c in contexts
        )
        return PRIM_RULE_HEADER + "資料:\n" + ctx_txt + PROMPT_Q_SEP + question

    if variant == "p2_query_sandwich":
        ctx_txt = "\n\n".join(
            f"[chunk_id={int(c['chunk_id'])}] {c['title']}\n{c['text']}" for c in contexts
        )
        base_head = PROMPT_HEADER.rsplit("資料:", 1)[0].rstrip()
        return f"{base_head}\n\n質問: {question}\n\n資料:\n{ctx_txt}{PROMPT_Q_SEP}{question}"

    if variant == "p3_footer_sandwich":
        ctx_txt = "\n\n".join(
            f"[chunk_id={int(c['chunk_id'])}] {c['title']}\n{c['text']}\n[/chunk_id={int(c['chunk_id'])}]"
            for c in contexts
        )
        return PRIM_RULE_HEADER + f"質問: {question}\n\n資料:\n{ctx_txt}{PROMPT_Q_SEP}{question}"

    raise ValueError(f"Unknown prompt variant: {variant}")


def score_ltr_v3_with_prim(
    bundle: Dict[str, Any],
    rows_by_qid: Dict[str, List[Dict[str, Any]]],
    pair_cands_by_qid: Dict[str, List[Dict[str, Any]]],
    qids_subset: Optional[Sequence[str]] = None,
) -> Tuple[Dict[str, List[int]], Dict[str, Dict[int, float]]]:
    """Run exact `LTR_v3_Lean55_SurgicalSlot33` selection and also return per-chunk `s_prim` maps."""
    ruri_w = float(bundle.get("ruri_weight", 0.55))
    w_lr_pair = float(bundle.get("w_lr_pair", 0.50))
    w_lr_node = float(bundle.get("w_lr_node", 0.55))
    w_supp = float(bundle.get("w_supp", 0.55))
    tau_bridge = float(bundle.get("tau_bridge", 0.45))
    drop_base = bundle.get("drop_base_names", BASE_DROP_FEATURES)

    sub_rows = rows_by_qid if qids_subset is None else {q: rows_by_qid[q] for q in qids_subset if q in rows_by_qid}
    qids, _, cids_per_q, X30_per_q, _, _, aux_per_q = build_phase5_30_features(sub_rows, ruri_weight=ruri_w)

    ranked_by_qid: Dict[str, List[int]] = {}
    s_prim_by_qid: Dict[str, Dict[int, float]] = {}
    for i, qid in enumerate(qids):
        rs = sub_rows[qid]
        aux_per_q[i]["p1_rrf_map"] = {int(r["chunk_id"]): float(r.get("p1_rrf", 0.0)) for r in rs}
        aux_per_q[i]["p2_rrf_map"] = {int(r["chunk_id"]): float(r.get("p2_rrf", 0.0)) for r in rs}

        pr = pair_cands_by_qid.get(qid, [])
        p_probs = (
            predict_lr_lgb(
                bundle["pair_scaler"], bundle["pair_lr"], bundle["pair_gb"],
                build_pair_matrix(pr)[0], w_lr=w_lr_pair,
            )
            if pr else np.zeros(0, dtype=np.float64)
        )
        p_agg = aggregate_pair_to_node_features(cids_per_q[i], pr, p_probs)
        X_ev = build_extended_node_matrix(X30_per_q[i], rs, p_agg, drop_base_names=drop_base)
        s_supp = predict_lr_lgb(bundle["node_supp_scaler"], bundle["node_supp_lr"], bundle["node_supp_gb"], X_ev, w_lr=w_lr_node)
        s_prim = predict_lr_lgb(bundle["node_prim_scaler"], bundle["node_prim_lr"], bundle["node_prim_gb"], X_ev, w_lr=w_lr_node)
        s_node = w_supp * z_norm_arr(s_supp) + (1.0 - w_supp) * z_norm_arr(s_prim)

        ranked_by_qid[qid] = surgical_slot_select(
            cids_per_q[i], s_node, aux_per_q[i], pr, p_probs, tau_bridge=tau_bridge,
        )
        s_prim_by_qid[qid] = {int(cids_per_q[i][j]): float(s_prim[j]) for j in range(len(cids_per_q[i]))}
    return ranked_by_qid, s_prim_by_qid


def reorder_cids_by_prim(
    ordered_cids: Sequence[int],
    s_prim_map: Dict[int, float],
    mode: str,
) -> List[int]:
    """Reorder the already-selected K=5/7 chunks without changing set membership."""
    cids = list(ordered_cids)
    if mode == "desc" or len(cids) <= 1 or not s_prim_map:
        return cids
    best_cid = max(cids, key=lambda c: (float(s_prim_map.get(int(c), -1e9)), -cids.index(c)))
    rest = [c for c in cids if c != best_cid]
    if mode == "prim_first":
        return [best_cid] + rest
    if mode == "prim_last":
        return rest + [best_cid]
    raise ValueError(f"Unknown slot order mode: {mode}")


def weighted_nway_state_dicts(
    weighted_sds: Sequence[Tuple[float, Dict[str, Any]]],
) -> Tuple[Dict[str, Any], int]:
    """Linear weighted average across N state_dicts with prefix-safe key matching."""
    import torch

    total_w = sum(w for w, _ in weighted_sds)
    assert total_w > 0, "Total weight must be positive"
    norm_sds = [(w / total_w, sd, {_norm_param_key(k): k for k in sd}) for w, sd in weighted_sds]
    ref_sd = norm_sds[0][1]
    out: Dict[str, Any] = {}
    matched = 0
    for k, v_ref in ref_sd.items():
        if not v_ref.is_floating_point():
            out[k] = v_ref.clone()
            continue
        nk = _norm_param_key(k)
        acc = torch.zeros_like(v_ref, dtype=torch.float32)
        used_w = 0.0
        for w, sd, map_n in norm_sds:
            ko = k if k in sd else map_n.get(nk)
            if ko is not None and sd[ko].shape == v_ref.shape:
                acc += w * sd[ko].float()
                used_w += w
        if used_w > 0.99:
            out[k] = acc.to(v_ref.dtype)
            matched += 1
        else:
            out[k] = v_ref.clone()
    return out, matched


def ties_merge_state_dicts(
    base_sd: Dict[str, Any],
    weighted_sds: Sequence[Tuple[float, Dict[str, Any]]],
    density: float = 0.60,
    scaling: float = 1.0,
) -> Tuple[Dict[str, Any], int]:
    """Base-anchored TIES-Merging (Trim -> Elect Sign -> Disjoint Mean) across floating-point tensors."""
    import torch

    base_norm = {_norm_param_key(k): k for k in base_sd}
    models_norm = [(float(w), sd, {_norm_param_key(k): k for k in sd}) for w, sd in weighted_sds]
    ref_sd = models_norm[0][1]
    out: Dict[str, Any] = {}
    matched = 0

    for k, v_ref in ref_sd.items():
        if not v_ref.is_floating_point():
            out[k] = v_ref.clone()
            continue
        nk = _norm_param_key(k)
        kb = k if k in base_sd else base_norm.get(nk)
        if kb is None or base_sd[kb].shape != v_ref.shape:
            out[k] = v_ref.clone()
            continue
        vb = base_sd[kb].float()

        deltas, ws = [], []
        ok = True
        for w, sd, mnorm in models_norm:
            km = k if k in sd else mnorm.get(nk)
            if km is None or sd[km].shape != v_ref.shape:
                ok = False
                break
            d = sd[km].float() - vb
            if 0.0 < density < 1.0 and d.numel() > 16:
                flat = d.abs().reshape(-1)
                kth = max(1, int(flat.numel() * (1.0 - density)))
                thresh = torch.kthvalue(flat, kth).values
                d = torch.where(d.abs() >= thresh, d, torch.zeros_like(d))
            deltas.append(d)
            ws.append(w)

        if not ok:
            out[k] = v_ref.clone()
            continue

        weighted_sum = torch.zeros_like(vb)
        for w, d in zip(ws, deltas):
            weighted_sum += w * d
        elected = torch.sign(weighted_sum)

        num = torch.zeros_like(vb)
        den = torch.zeros_like(vb)
        for w, d in zip(ws, deltas):
            agree = ((d * elected) > 0) | (elected == 0)
            num += torch.where(agree, w * d, torch.zeros_like(vb))
            den += torch.where(agree, torch.full_like(vb, w), torch.zeros_like(vb))
        merged_delta = torch.where(den > 0, num / den.clamp(min=1e-6), torch.zeros_like(vb))
        out[k] = (vb + scaling * merged_delta).to(v_ref.dtype)
        matched += 1
    return out, matched


def summarize_dual_metrics(ax_a: Dict[str, Any], ax_b: Dict[str, Any]) -> Dict[str, Any]:
    a_ov = ax_a["overall"]
    b_ov = ax_b["overall"]
    dual_em = round(0.5 * (a_ov["em"] + b_ov["em"]), 4)
    dual_f1 = round(0.5 * (a_ov["f1"] + b_ov["f1"]), 4)
    dual_prim_cid = round(0.5 * (a_ov["prim_cid_acc"] + b_ov["prim_cid_acc"]), 4)
    dual_joint = round(0.5 * (dual_em + dual_prim_cid), 4)
    return {
        "dual_joint": dual_joint,
        "dual_em": dual_em,
        "dual_prim_cid": dual_prim_cid,
        "dual_f1": dual_f1,
        "ax_a_em": a_ov["em"],
        "ax_a_cid": a_ov["prim_cid_acc"],
        "ax_a_abst": a_ov["abstain_rate"],
        "ax_b_em": b_ov["em"],
        "ax_b_cid": b_ov["prim_cid_acc"],
        "ax_b_abst": b_ov["abstain_rate"],
        "ax_b_bs_em": ax_b.get("bridge_strict", {}).get("em", 0.0),
        "ax_b_bs_cid": ax_b.get("bridge_strict", {}).get("prim_cid_acc", 0.0),
        "ax_b_cmp_cd_em": ax_b.get("comparison_cross_date", {}).get("em", 0.0),
        "ax_b_cmp_cd_cid": ax_b.get("comparison_cross_date", {}).get("prim_cid_acc", 0.0),
        "ax_b_1h_em": ax_b.get("single_hop", {}).get("em", 0.0),
        "ax_b_2h_em": ax_b.get("all_2hop", {}).get("em", 0.0),
    }


def build_zero_train_merges(
    v4_sft_dir: str,
    step8_soup_dir: str,
    v3_sft_dir: str,
    out_dir: str,
    base_id: str = BASE_QWEN_ID,
    base_rev: str = BASE_QWEN_REV,
) -> List[Tuple[str, str]]:
    """Create non-redundant weight-averaged & TIES-merged candidate models in CPU RAM."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    merge_root = os.path.join(out_dir, "merges")
    os.makedirs(merge_root, exist_ok=True)
    base_cond_cfg = fetch_base_qwen_config()
    tok = AutoTokenizer.from_pretrained(v4_sft_dir)

    print(f"[Merge] Loading v4_SFT + Step8_Soup into CPU RAM...", flush=True)
    m_work = AutoModelForCausalLM.from_pretrained(v4_sft_dir, torch_dtype=torch.bfloat16)
    sd_v4 = {k: v.detach().cpu().clone() for k, v in m_work.state_dict().items()}
    m_s8 = AutoModelForCausalLM.from_pretrained(step8_soup_dir, torch_dtype=torch.bfloat16)
    sd_s8 = {k: v.detach().cpu().clone() for k, v in m_s8.state_dict().items()}
    del m_s8
    gc.collect()

    sd_v3sft = None
    if v3_sft_dir and os.path.isfile(os.path.join(v3_sft_dir, "model.safetensors")):
        m_v3sft = AutoModelForCausalLM.from_pretrained(v3_sft_dir, torch_dtype=torch.bfloat16)
        sd_v3sft = {k: v.detach().cpu().clone() for k, v in m_v3sft.state_dict().items()}
        del m_v3sft
        gc.collect()

    m_base = AutoModelForCausalLM.from_pretrained(base_id, revision=base_rev, torch_dtype=torch.bfloat16)
    sd_base = {k: v.detach().cpu().clone() for k, v in m_base.state_dict().items()}
    del m_base
    gc.collect()

    built: List[Tuple[str, str]] = []

    def _save_sd(label: str, sd: Dict[str, Any], matched: int) -> None:
        sdir = os.path.join(merge_root, label.lower())
        if os.path.isdir(sdir):
            shutil.rmtree(sdir)
        os.makedirs(sdir, exist_ok=True)
        m_work.load_state_dict(sd, strict=False)
        m_work.save_pretrained(sdir, safe_serialization=True)
        tok.save_pretrained(sdir)
        finalize_qwen_model_dir(sdir, base_cond_cfg, ref_dir=v4_sft_dir)
        print(f"  [Merge] Saved {label} (matched={matched}) -> {sdir}", flush=True)
        built.append((label, sdir))

    sd_40_60, m1 = weighted_nway_state_dicts([(0.40, sd_v4), (0.60, sd_s8)])
    _save_sd("Soup_v4_40_s8_60", sd_40_60, m1)

    if sd_v3sft is not None:
        sd_3w, m2 = weighted_nway_state_dicts([(0.45, sd_v4), (0.35, sd_s8), (0.20, sd_v3sft)])
        _save_sd("Soup_v4_45_s8_35_v3sft_20", sd_3w, m2)

    sd_ties, m3 = ties_merge_state_dicts(sd_base, [(0.50, sd_v4), (0.50, sd_s8)], density=0.60, scaling=1.0)
    _save_sd("TIES_v4_50_s8_50_d06", sd_ties, m3)

    del m_work, sd_v4, sd_s8, sd_v3sft, sd_base
    gc.collect()
    return built


def run_self_test() -> None:
    import torch

    ctxs = [
        {"chunk_id": 101, "title": "A", "text": "bodyA"},
        {"chunk_id": 102, "title": "B", "text": "bodyB"},
    ]
    for v in ("p0_current", "p1_prim_rule", "p2_query_sandwich", "p3_footer_sandwich"):
        txt = format_prompt_variant("Q?", ctxs, v)
        assert "Q?" in txt and "[chunk_id=101]" in txt and txt.endswith("\n\n質問: Q?")
        assert txt.count("資料:\n") == 1, f"Unexpected 資料: count in {v}"
        if v == "p2_query_sandwich":
            assert txt.count("質問: Q?") == 2 and txt.index("質問: Q?") < txt.index("資料:")
        if v == "p3_footer_sandwich":
            assert txt.count("質問: Q?") == 2 and txt.index("質問: Q?") < txt.index("資料:")
            assert "[/chunk_id=101]" in txt and "比較問題" in txt

    re_f = reorder_cids_by_prim([101, 102, 103], {101: 0.2, 102: 0.9, 103: 0.5}, "prim_first")
    re_l = reorder_cids_by_prim([101, 102, 103], {101: 0.2, 102: 0.9, 103: 0.5}, "prim_last")
    assert re_f == [102, 101, 103] and re_l == [101, 103, 102]

    sd_b = {"model.language_model.w": torch.zeros(3, dtype=torch.bfloat16)}
    sd_1 = {"model.language_model.w": torch.tensor([1.0, 0.05, -1.0], dtype=torch.bfloat16)}
    sd_2 = {"model.language_model.w": torch.tensor([1.0, -0.05, 0.2], dtype=torch.bfloat16)}
    ties_sd, m = ties_merge_state_dicts(sd_b, [(0.5, sd_1), (0.5, sd_2)], density=0.7, scaling=1.0)
    assert m == 1 and float(ties_sd["model.language_model.w"][0]) > 0.9
    print("PILOT_STEP12A_ZERO_TRAIN_SELF_TEST_PASSED", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 12 Pilot P0-A+B: Zero-Train Prompt/Slot/TIES Eval")
    parser.add_argument(
        "--feat_pkl",
        default="/content/drive/MyDrive/llm2026-final/Productions20261118/Phase7_Next_Steps/step9_ltr_v3_data/step9b_features_full_train_18309929.pkl",
    )
    parser.add_argument(
        "--ltr_v3_bundle",
        default="/content/drive/MyDrive/llm2026-final/Productions20261118/Phase7_Next_Steps/step9_ltr_v3_full_out/ltr_v3_bundle.pkl",
    )
    parser.add_argument("--local_data", default="/content/rag_data")
    parser.add_argument(
        "--champ_dir",
        default="/content/drive/MyDrive/llm2026-final/Productions20261118/Phase7_Next_Steps/answerer_v4_sft_soup_out/soup_v4sft_50_v3_50",
    )
    parser.add_argument(
        "--v4_sft_dir",
        default="/content/drive/MyDrive/llm2026-final/Productions20261118/Phase7_Next_Steps/answerer_v4_sft_model/merged_answerer_v4_sft_model",
    )
    parser.add_argument(
        "--step8_soup_dir",
        default="/content/drive/MyDrive/llm2026-final/Productions20261118/Phase7_Next_Steps/answerer_v3_grpo_model/soup_ans_v3_07_old_03",
    )
    parser.add_argument(
        "--v3_sft_dir",
        default="/content/drive/MyDrive/llm2026-final/Productions20261118/Phase7_Next_Steps/answerer_v3_sft_model/merged_answerer_v3_sft_model",
    )
    parser.add_argument(
        "--out_dir",
        default="/content/drive/MyDrive/llm2026-final/Productions20261118/Phase7_Next_Steps/pilot_step12a_out",
    )
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--gpu_memory_utilization", type=float, default=0.55)
    parser.add_argument("--max_eval_per_axis", type=int, default=0)
    parser.add_argument("--skip_merges", action="store_true")
    parser.add_argument("--self_test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        run_self_test()
        return

    t0 = time.time()
    os.makedirs(args.out_dir, exist_ok=True)
    print(f"[Pilot12A] Loading cached features & LTR bundle...", flush=True)
    with open(args.feat_pkl, "rb") as f:
        cache = pickle.load(f)
    with open(args.ltr_v3_bundle, "rb") as f:
        ltr_bundle = pickle.load(f)
    print(f"[Pilot12A] Loaded cache ({time.time() - t0:.1f}s); scoring LTR_v3_Lean55_SurgicalSlot33...", flush=True)

    items = cache["items"]
    eval_b = [it for it in items if it.get("_split") == "eval_b"]
    eval_a = [it for it in items if it.get("_split") == "eval_a"]
    if args.max_eval_per_axis > 0:
        eval_b = eval_b[: args.max_eval_per_axis]
        eval_a = eval_a[: args.max_eval_per_axis]
    eval_all = eval_b + eval_a
    eval_qids = [it["q_id"] for it in eval_all]
    n_b = len(eval_b)

    ranked_by_qid, s_prim_by_qid = score_ltr_v3_with_prim(
        ltr_bundle, cache["rows_by_qid"], cache["pair_candidates_by_qid"], qids_subset=eval_qids,
    )
    print(f"[Pilot12A] LTR scoring done ({time.time() - t0:.1f}s); loading chunks...", flush=True)

    from benchmark_rag_retrieval import ChunkStore, HF_REPO, HF_REVISION

    chunks_dir = os.path.join(args.local_data, "data", "chunks")
    offsets_file = os.path.join(args.local_data, "index", "chunk_offsets.npy")
    if not os.path.isdir(chunks_dir) or not os.path.isfile(offsets_file):
        from huggingface_hub import get_token, snapshot_download

        print(f"[Pilot12A] Downloading chunks to {args.local_data}...", flush=True)
        token = os.environ.get("HF_READ_TOKEN") or os.environ.get("HF_TOKEN") or get_token()
        snapshot_download(
            repo_id=HF_REPO, repo_type="dataset", revision=HF_REVISION,
            local_dir=args.local_data, allow_patterns=["data/chunks/chunks-*.jsonl", "index/chunk_offsets.npy"], token=token,
        )
    store = ChunkStore(chunks_dir, os.path.join(args.local_data, "index"))
    all_cids = sorted({c for qid in eval_qids for c in ranked_by_qid.get(qid, [])})
    cmap = {int(c["chunk_id"]): c for c in store.get_chunks(all_cids)}
    store.close()
    print(f"[Pilot12A] Loaded {len(cmap):,} chunks ({time.time() - t0:.1f}s)", flush=True)

    def build_inputs(prompt_var: str, slot_mode: str) -> Tuple[List[str], List[List[Dict[str, Any]]]]:
        prompts, ctxs_list = [], []
        for it in eval_all:
            qid = it["q_id"]
            cids = reorder_cids_by_prim(ranked_by_qid.get(qid, []), s_prim_by_qid.get(qid, {}), slot_mode)
            ctxs = [cmap[c] for c in cids if c in cmap]
            prompts.append(format_prompt_variant(it["question"], ctxs, prompt_var))
            ctxs_list.append(ctxs)
        return prompts, ctxs_list

    results: Dict[str, Any] = {}

    def _run_eval(run_name: str, model_dir: str, prompt_var: str, slot_mode: str) -> Dict[str, Any]:
        prompts, ctxs_list = build_inputs(prompt_var, slot_mode)
        outs = generate_answerer_outputs_v2(
            model_dir, None, prompts, ctxs_list, dtype_str=args.dtype, max_new_tokens=128,
            gpu_memory_utilization=args.gpu_memory_utilization,
        )
        ax_b = score_axis_predictions(eval_b, outs[:n_b], group_key="q_type")
        ax_a = score_axis_predictions(eval_a, outs[n_b:], group_key="synthesis_source")
        flat = summarize_dual_metrics(ax_a, ax_b)
        results[run_name] = {
            "model_dir": model_dir,
            "prompt_variant": prompt_var,
            "slot_mode": slot_mode,
            "summary": flat,
            "axis_a": ax_a,
            "axis_b": ax_b,
        }
        print(
            f"  [{run_name:28s}] joint={flat['dual_joint']:.4f} | EM={flat['dual_em']:.4f} "
            f"CID={flat['dual_prim_cid']:.4f} | AxA=({flat['ax_a_em']:.4f}/{flat['ax_a_cid']:.4f}, ab={flat['ax_a_abst']:.4f}) | "
            f"AxB=({flat['ax_b_em']:.4f}/{flat['ax_b_cid']:.4f}, bs={flat['ax_b_bs_em']:.4f}, "
            f"cd={flat['ax_b_cmp_cd_em']:.4f}/{flat['ax_b_cmp_cd_cid']:.4f})",
            flush=True,
        )
        return flat

    print(f"\n[Pilot12A] 1/3 Prompt Variants (P0-A) on Champ (AxB={len(eval_b)}, AxA={len(eval_a)})...", flush=True)
    prompt_winners: List[Tuple[str, Dict[str, Any]]] = []
    for pv in ("p0_current", "p1_prim_rule", "p2_query_sandwich", "p3_footer_sandwich"):
        sm = _run_eval(f"champ_{pv}", args.champ_dir, pv, "desc")
        prompt_winners.append((pv, sm))

    print("\n[Pilot12A] 2/3 Slot Ordering Variants (P0-B1) on Champ...", flush=True)
    slot_winners: List[Tuple[str, Dict[str, Any]]] = []
    for smode in ("prim_first", "prim_last"):
        sm = _run_eval(f"champ_p0_{smode}", args.champ_dir, "p0_current", smode)
        slot_winners.append((smode, sm))

    best_pv = max(prompt_winners, key=lambda kv: (kv[1]["dual_joint"], kv[1]["dual_em"]))[0]
    best_smode = max(slot_winners + [("desc", prompt_winners[0][1])], key=lambda kv: (kv[1]["dual_joint"], kv[1]["dual_em"]))[0]

    if not args.skip_merges:
        print(f"\n[Pilot12A] 3/3 Zero-Train Multi-Model Merges (P0-B2) using best prompt={best_pv}, slot={best_smode}...", flush=True)
        merges = build_zero_train_merges(args.v4_sft_dir, args.step8_soup_dir, args.v3_sft_dir, args.out_dir)
        for label, mdir in merges:
            _run_eval(f"{label}_{best_pv}", mdir, best_pv, best_smode)
            if best_pv != "p0_current" or best_smode != "desc":
                _run_eval(f"{label}_p0_desc", mdir, "p0_current", "desc")

    ranked = sorted(results.items(), key=lambda kv: (-kv[1]["summary"]["dual_joint"], -kv[1]["summary"]["dual_em"]))
    best_name, best_info = ranked[0]
    summary = {
        "best_config": best_name,
        "best_summary": best_info["summary"],
        "ranking": [(k, v["summary"]) for k, v in ranked],
        "results": results,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    out_json = os.path.join(args.out_dir, "pilot_step12a_summary.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"\n[Done] Best={best_name} (joint={best_info['summary']['dual_joint']:.4f}, EM={best_info['summary']['dual_em']:.4f}, CID={best_info['summary']['dual_prim_cid']:.4f}) -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
