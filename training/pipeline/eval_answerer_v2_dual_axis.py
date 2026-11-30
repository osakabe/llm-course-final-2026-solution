#!/usr/bin/env python3
"""Step 6 E2E Evaluation: Dual-Axis Benchmark of Answerer v2 & WiSE-FT Soups (G4 vLLM).

Reconstructs the EXACT `0.73256` retrieval contexts (Phase 5 30-feature LTR
e3351560, ruri_weight=0.55, w_lr=0.45, cond_slot_3_3 nocap, K=5/7 descending)
across BOTH:
  - Axis A: Human Natural QA (`eval_natural_core.jsonl`, 450 items)
  - Axis B: Synthetic Multi-Hop (`rag_eval_1200.jsonl`, 1,200 items)

Evaluates Baseline `3c94c3a7` (`0.73256`), `merged_answerer_v2_model`,
`soup_v2_07_old_03`, and `soup_v2_05_old_05` side-by-side via vLLM structured
outputs matching `[step7.2]` / `[step8.1]`.

Compliance (Rule 6.2): Never prints or logs raw questions, answers, or texts.
"""

import os

os.environ["VLLM_USE_FLASHINFER_SAMPLER"] = "0"

import argparse
from collections import defaultdict
import contextlib
import importlib
import json
import sys
import time
import warnings
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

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

from phase5_e2e_eval_k import char_f1, normalize_ja_answer, parse_answer_json  # noqa: E402
from prepare_answerer_v2_step6 import format_answer_prompt  # noqa: E402
from train_lean_ltr_v2 import (  # noqa: E402
    build_phase5_30_features,
    load_features_by_qid,
    load_old_30feat_bundle,
    predict_bundle_scores,
    slot_rank,
)

BASE_QWEN_ID = "Qwen/Qwen3.5-0.8B"
BASE_QWEN_REV = "2fc06364715b967f1860aea9cf38778875588b17"
BASELINE_REPO = "haruaki-lab/qwen3.5-0.8b-rag-answerer"
BASELINE_REV = "3c94c3a7ee1c6c68e7df53a4d9274ec227d8a757"


def load_eval_full(path: str) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s:
                items.append(json.loads(s))
    return items


def build_ranked_cids_for_axis(
    eval_items: Sequence[Dict[str, Any]],
    rows_by_qid: Dict[str, List[Dict[str, Any]]],
    ltr_bundle: Dict[str, Any],
    ruri_weight: float = 0.55,
    w_lr: float = 0.45,
) -> Dict[str, List[int]]:
    """Reproduce exact `0.73256` cond_slot_3_3 (nocap, K=5/7 descending) chunk lists."""
    ordered_rows: Dict[str, List[Dict[str, Any]]] = {}
    for it in eval_items:
        qid = it["q_id"]
        if qid in rows_by_qid and rows_by_qid[qid]:
            ordered_rows[qid] = rows_by_qid[qid]

    qids, _, cids_per_q, X_per_q, _, _, aux_per_q = build_phase5_30_features(
        ordered_rows, ruri_weight=ruri_weight
    )
    ranked_map: Dict[str, List[int]] = {}
    for i, qid in enumerate(qids):
        s_ens = predict_bundle_scores(ltr_bundle, X_per_q[i], w_lr=w_lr)
        ranked = slot_rank(
            cids_per_q[i], s_ens, aux_per_q[i], h1_slots=3, h2_slots=3, max_per_title=0
        )
        k_lim = 7 if aux_per_q[i]["pass2_active"] else 5
        ranked_map[qid] = ranked[:k_lim]
    return ranked_map


def build_prompts_and_ctxs(
    eval_items: Sequence[Dict[str, Any]],
    ranked_map: Dict[str, List[int]],
    chunk_map: Dict[int, Dict[str, Any]],
) -> Tuple[List[str], List[List[Dict[str, Any]]]]:
    prompts: List[str] = []
    ctxs_list: List[List[Dict[str, Any]]] = []
    for it in eval_items:
        cids = ranked_map.get(it["q_id"], [])
        ctxs = [chunk_map[c] for c in cids if c in chunk_map]
        prompts.append(format_answer_prompt(it["question"], ctxs))
        ctxs_list.append(ctxs)
    return prompts, ctxs_list


def _is_conditional_qwen(model_path: str, revision: Optional[str]) -> bool:
    cfg_path = os.path.join(model_path, "config.json") if os.path.isdir(model_path) else ""
    if cfg_path and os.path.isfile(cfg_path):
        with open(cfg_path, encoding="utf-8") as f:
            cfg = json.load(f)
        return cfg.get("architectures") == ["Qwen3_5ForConditionalGeneration"]
    try:
        from transformers import AutoConfig
        kw = {"revision": revision} if revision else {}
        cfg = AutoConfig.from_pretrained(model_path, **kw)
        return getattr(cfg, "architectures", None) == ["Qwen3_5ForConditionalGeneration"]
    except Exception:
        return True


def _apply_chat(tokenizer: Any, prompt: str) -> str:
    msgs = [{"role": "user", "content": prompt}]
    try:
        return tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
    except TypeError:
        return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def generate_answerer_outputs_v2(
    model_path: str,
    revision: Optional[str],
    prompts: Sequence[str],
    contexts_list: Sequence[Sequence[Dict[str, Any]]],
    dtype_str: str = "float16",
    max_new_tokens: int = 128,
    gpu_memory_utilization: float = 0.35,
) -> List[str]:
    """Run vLLM structured-output inference matching winning `[step7.2]` settings."""
    from benchmark_rag_retrieval import free_gpu

    try:
        m = importlib.import_module("vllm.utils.system_utils")
        if hasattr(m, "suppress_stdout"):
            m.suppress_stdout = contextlib.nullcontext
    except ImportError:
        pass

    llm = None
    try:
        from transformers import AutoTokenizer
        from vllm import LLM, SamplingParams
        from vllm.sampling_params import StructuredOutputsParams

        is_cond = _is_conditional_qwen(model_path, revision)
        llm_kwargs: Dict[str, Any] = {
            "model": model_path,
            "dtype": dtype_str,
            "max_model_len": 8192,
            "gpu_memory_utilization": gpu_memory_utilization,
            "enforce_eager": True,
            "enable_prefix_caching": True,
            "seed": 42,
        }
        if revision:
            llm_kwargs["revision"] = revision
        if is_cond:
            llm_kwargs["limit_mm_per_prompt"] = {"image": 0, "video": 0}

        print(f"[Eval:vLLM] Loading {model_path} (rev={revision}, cond={is_cond})...", flush=True)
        llm = LLM(**llm_kwargs)
        tok = llm.get_tokenizer()
        if not getattr(tok, "chat_template", None):
            tok.chat_template = AutoTokenizer.from_pretrained(BASE_QWEN_ID, revision=BASE_QWEN_REV).chat_template

        formatted = [_apply_chat(tok, p) for p in prompts]
        raw_outputs: List[str] = []
        t0 = time.time()
        total_n = len(formatted)
        for start in range(0, total_n, 200):
            b_prompts = formatted[start:start + 200]
            b_ctxs = contexts_list[start:start + 200]
            params_list = [
                SamplingParams(
                    temperature=0.0,
                    top_p=1.0,
                    top_k=20,
                    min_p=0.0,
                    presence_penalty=0.0,
                    repetition_penalty=1.0,
                    max_tokens=max_new_tokens,
                    seed=42,
                    structured_outputs=StructuredOutputsParams(json={
                        "type": "object",
                        "properties": {
                            "answer": {"type": "string"},
                            "chunk_id": {"enum": [int(c["chunk_id"]) for c in ctxs] + [None]},
                        },
                        "required": ["answer", "chunk_id"],
                        "additionalProperties": False,
                    }),
                )
                for ctxs in b_ctxs
            ]
            outs = llm.generate(b_prompts, params_list, use_tqdm=False)
            raw_outputs.extend(o.outputs[0].text for o in outs)
            if len(raw_outputs) == total_n or (start // 200) % 2 == 0:
                print(f"  [Eval:vLLM] {len(raw_outputs)}/{total_n} ({time.time() - t0:.1f}s)", flush=True)

        try:
            from vllm.distributed.parallel_state import destroy_distributed_environment, destroy_model_parallel
            destroy_model_parallel()
            destroy_distributed_environment()
        except Exception:
            pass
        del llm
        free_gpu()
        time.sleep(2.0)
        return raw_outputs
    except Exception as exc:
        if llm is not None:
            del llm
            free_gpu()
        print(f"[Eval] vLLM failed ({type(exc).__name__}: {exc}); falling back to HF generate...", flush=True)

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    kw = {"revision": revision} if revision else {}
    tokenizer = AutoTokenizer.from_pretrained(model_path, **kw)
    if not getattr(tokenizer, "chat_template", None):
        tokenizer.chat_template = AutoTokenizer.from_pretrained(BASE_QWEN_ID, revision=BASE_QWEN_REV).chat_template
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if use_bf16 else torch.float16
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=dtype, **kw).to(device).eval()

    formatted = [_apply_chat(tokenizer, p) for p in prompts]
    order = sorted(range(len(formatted)), key=lambda i: len(formatted[i]))
    raw_outputs = [""] * len(formatted)
    with torch.inference_mode():
        for i in range(0, len(order), 24):
            idxs = order[i:i + 24]
            enc = tokenizer([formatted[k] for k in idxs], padding=True, truncation=True, max_length=4096, return_tensors="pt").to(device)
            in_len = enc["input_ids"].shape[1]
            gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tokenizer.pad_token_id)
            for bi, orig_idx in enumerate(idxs):
                raw_outputs[orig_idx] = tokenizer.decode(gen[bi, in_len:], skip_special_tokens=True)
    del model, tokenizer
    free_gpu()
    return raw_outputs


def score_axis_predictions(
    eval_items: Sequence[Dict[str, Any]],
    raw_outputs: Sequence[str],
    group_key: str = "q_type",
) -> Dict[str, Any]:
    """Score predictions cleanly including EM, F1, CID accuracy, valid JSON, and abstain rate."""
    groups = sorted({it.get(group_key, "unknown") for it in eval_items})
    group_map: Dict[str, List[int]] = {"overall": list(range(len(eval_items)))}
    for g in groups:
        group_map[g] = [i for i, it in enumerate(eval_items) if it.get(group_key) == g]
    idx_2hop = [i for i, it in enumerate(eval_items) if len(it.get("supporting_chunk_ids", [])) >= 2]
    if idx_2hop:
        group_map["all_2hop"] = idx_2hop

    abstain_norm = normalize_ja_answer("資料からは特定できません")
    parsed = [parse_answer_json(r) for r in raw_outputs]
    out: Dict[str, Any] = {}
    for gname, idxs in group_map.items():
        if not idxs:
            continue
        n = len(idxs)
        em_s = f1_s = prim_s = supp_s = vjson_s = abst_s = 0.0
        for i in idxs:
            it = eval_items[i]
            pred_ans, pred_cid = parsed[i]
            gold_ans = it.get("answer", "")
            if pred_ans is not None:
                vjson_s += 1
                if normalize_ja_answer(pred_ans) == abstain_norm or pred_cid is None:
                    abst_s += 1
                if normalize_ja_answer(pred_ans) == normalize_ja_answer(gold_ans):
                    em_s += 1
                f1_s += char_f1(pred_ans, gold_ans)
            elif pred_cid is None:
                abst_s += 1
            if pred_cid is not None:
                if pred_cid == int(it["primary_chunk_id"]):
                    prim_s += 1
                if pred_cid in {int(c) for c in it.get("supporting_chunk_ids", [])}:
                    supp_s += 1
        out[gname] = {
            "n": n,
            "em": round(em_s / n, 4),
            "f1": round(f1_s / n, 4),
            "prim_cid_acc": round(prim_s / n, 4),
            "supp_cid_hit": round(supp_s / n, 4),
            "valid_json": round(vjson_s / n, 4),
            "abstain_rate": round(abst_s / n, 4),
        }
    return out


def discover_candidate_models(
    args: argparse.Namespace,
) -> List[Tuple[str, str, Optional[str]]]:
    models: List[Tuple[str, str, Optional[str]]] = []
    if not args.skip_baseline:
        if args.baseline_model_dir and os.path.isdir(args.baseline_model_dir):
            models.append(("Baseline_073256", args.baseline_model_dir, None))
        else:
            models.append(("Baseline_3c94c3a7", BASELINE_REPO, BASELINE_REV))

    for label, sub in [
        ("Answerer_v2_full", "merged_answerer_v2_model"),
        ("Soup_v2_07_old_03", "soup_v2_07_old_03"),
        ("Soup_v2_05_old_05", "soup_v2_05_old_05"),
    ]:
        p = os.path.join(args.answerer_v2_dir, sub)
        if os.path.isdir(p) and os.path.isfile(os.path.join(p, "config.json")):
            models.append((label, p, None))

    for spec in args.extra_models:
        if "=" in spec:
            name, target = spec.split("=", 1)
            if "@" in target and not os.path.isdir(target):
                repo, rev = target.split("@", 1)
                models.append((name, repo, rev))
            else:
                models.append((name, target, None))
    return models


def run_self_test() -> None:
    eval_a = [
        {"q_id": "a1", "q_type": "single_hop", "synthesis_source": "natural_jsquad_val", "question": "Q1?", "answer": "東京", "supporting_chunk_ids": [10], "primary_chunk_id": 10},
        {"q_id": "a2", "q_type": "single_hop", "synthesis_source": "natural_jaquad_val", "question": "Q2?", "answer": "大阪", "supporting_chunk_ids": [20], "primary_chunk_id": 20},
    ]
    raw_a = ['{"answer":"東京","chunk_id":10}', '{"answer":"資料からは特定できません","chunk_id":null}']
    res_a = score_axis_predictions(eval_a, raw_a, group_key="synthesis_source")
    assert res_a["overall"]["em"] == 0.5
    assert res_a["overall"]["abstain_rate"] == 0.5
    assert res_a["natural_jsquad_val"]["em"] == 1.0

    # Verify prompt formatting & context alignment helper
    cmap = {10: {"chunk_id": 10, "title": "T1", "text": "X1"}, 20: {"chunk_id": 20, "title": "T2", "text": "X2"}}
    prompts, ctxs = build_prompts_and_ctxs(eval_a, {"a1": [10], "a2": [20, 10]}, cmap)
    assert len(prompts) == 2 and len(ctxs[1]) == 2 and "[chunk_id=20]" in prompts[1]
    print("EVAL_ANSWERER_V2_DUAL_AXIS_SELF_TEST_PASSED", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 6 Dual-Axis E2E Eval of Answerer v2 Models")
    parser.add_argument(
        "--answerer_v2_dir",
        default="/content/drive/MyDrive/llm2026-final/Productions20261118/Phase7_Next_Steps/answerer_v2_model",
    )
    parser.add_argument("--baseline_model_dir", default="", help="Optional local baseline folder (default HF 3c94c3a7)")
    parser.add_argument("--skip_baseline", action="store_true")
    parser.add_argument("--extra_models", nargs="*", default=[], help="Extra name=path[@rev] entries")
    parser.add_argument(
        "--ltr_bundle_path",
        default="/content/drive/MyDrive/llm2026-final/20261117/5. Dual LTR (Phase3)/dual_ltr/phase3_ltr_bundle.pkl",
    )
    parser.add_argument(
        "--natural_eval_path",
        default="/content/drive/MyDrive/llm2026-final/Productions20261118/Phase7_Next_Steps/natural_qa_matched_v1/eval_natural_core.jsonl",
    )
    parser.add_argument(
        "--natural_features_path",
        default="/content/drive/MyDrive/llm2026-final/Productions20261118/Phase7_Next_Steps/features_natural_core/ltr_features_phase2b_grpo_10.jsonl.gz",
    )
    parser.add_argument(
        "--synth_eval_path",
        default="/content/drive/MyDrive/llm2026-final/Productions20261118/Phase4_train_p3_q2_grpo/Phase4_train_p3_q2_grpo/rag_eval_1200.jsonl",
    )
    parser.add_argument(
        "--synth_features_path",
        default="/content/drive/MyDrive/llm2026-final/Productions20261118/Phase4_train_p3_q2_grpo/Phase4_train_p3_q2_grpo/p3_e2e_results/features_p3/ltr_features_phase2b_grpo_10.jsonl.gz",
    )
    parser.add_argument("--local_data", default="/content/rag_data")
    parser.add_argument(
        "--out_dir",
        default="/content/drive/MyDrive/llm2026-final/Productions20261118/Phase7_Next_Steps/answerer_v2_eval_out",
    )
    parser.add_argument("--dtype", default="float16", help="vLLM dtype (float16 matches T4 submission)")
    parser.add_argument("--download_if_missing", action="store_true")
    parser.add_argument("--self_test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        run_self_test()
        return

    models = discover_candidate_models(args)
    if not models:
        raise RuntimeError("No candidate models found to evaluate.")

    t0 = time.time()
    os.makedirs(args.out_dir, exist_ok=True)
    ltr_bundle = load_old_30feat_bundle(args.ltr_bundle_path)
    if ltr_bundle is None:
        raise RuntimeError("Could not load Phase 5 30-feature LTR bundle.")

    eval_a = load_eval_full(args.natural_eval_path)
    rows_a = load_features_by_qid(args.natural_features_path)
    ranked_a = build_ranked_cids_for_axis(eval_a, rows_a, ltr_bundle, ruri_weight=0.55, w_lr=0.45)

    eval_b = load_eval_full(args.synth_eval_path)
    rows_b = load_features_by_qid(args.synth_features_path)
    ranked_b = build_ranked_cids_for_axis(eval_b, rows_b, ltr_bundle, ruri_weight=0.55, w_lr=0.45)

    needed_cids: Set[int] = set()
    for rmap in (ranked_a, ranked_b):
        for cids in rmap.values():
            needed_cids.update(cids)

    from benchmark_rag_retrieval import ChunkStore, HF_REPO, HF_REVISION

    chunks_dir = os.path.join(args.local_data, "data", "chunks")
    index_root = os.path.join(args.local_data, "index")
    if (
        not os.path.isdir(chunks_dir)
        or not os.path.isfile(os.path.join(index_root, "chunk_offsets.npy"))
    ):
        if not args.download_if_missing:
            raise FileNotFoundError(f"Missing chunks under {args.local_data}. Pass --download_if_missing.")
        from huggingface_hub import get_token, snapshot_download
        token = os.environ.get("HF_READ_TOKEN") or os.environ.get("HF_TOKEN") or get_token()
        snapshot_download(
            repo_id=HF_REPO, repo_type="dataset", revision=HF_REVISION,
            local_dir=args.local_data, allow_patterns=["data/chunks/chunks-*.jsonl", "index/chunk_offsets.npy"], token=token,
        )

    cs = ChunkStore(chunks_dir, index_root)
    chunk_map = {int(c["chunk_id"]): c for c in cs.get_chunks(sorted(needed_cids))}
    cs.close()

    prompts_a, ctxs_a = build_prompts_and_ctxs(eval_a, ranked_a, chunk_map)
    prompts_b, ctxs_b = build_prompts_and_ctxs(eval_b, ranked_b, chunk_map)
    all_prompts = prompts_a + prompts_b
    all_ctxs = ctxs_a + ctxs_b
    n_a = len(prompts_a)
    print(f"[Eval] Prepared Axis A={n_a} + Axis B={len(prompts_b)} prompts (Phase 5 LTR K=5/7 desc).", flush=True)

    results: Dict[str, Any] = {}
    for label, mpath, mrev in models:
        raw = generate_answerer_outputs_v2(mpath, mrev, all_prompts, all_ctxs, dtype_str=args.dtype, max_new_tokens=128)
        res_a = score_axis_predictions(eval_a, raw[:n_a], group_key="synthesis_source")
        res_b = score_axis_predictions(eval_b, raw[n_a:], group_key="q_type")
        a_em = res_a["overall"]["em"]
        b_em = res_b["overall"]["em"]
        dual = 0.50 * a_em + 0.50 * b_em
        results[label] = {
            "model_path": mpath,
            "revision": mrev,
            "dual_em": round(dual, 4),
            "axis_a_natural": res_a,
            "axis_b_synthetic": res_b,
        }

    print("\n================ Dual-Axis Answerer v2 Evaluation (Exact 0.73256 Retrieval) ================", flush=True)
    print("\n[Axis A: Human Natural QA (450 items)]", flush=True)
    hdr_a = f"{'Model':22s} | {'ov_EM':>6s} {'ov_F1':>6s} {'primCID':>7s} {'abst':>6s} {'vJSON':>6s} | {'JSQuAD':>6s} {'JaQuAD':>6s}"
    print(hdr_a, flush=True)
    print("-" * len(hdr_a), flush=True)
    for label, r in results.items():
        ov = r["axis_a_natural"]["overall"]
        js = r["axis_a_natural"].get("natural_jsquad_val", {})
        ja = r["axis_a_natural"].get("natural_jaquad_val", {})
        print(
            f"{label:22s} | {ov['em']:6.4f} {ov['f1']:6.4f} {ov['prim_cid_acc']:7.4f} "
            f"{ov['abstain_rate']:6.4f} {ov['valid_json']:6.4f} | {js.get('em', 0):6.4f} {ja.get('em', 0):6.4f}",
            flush=True,
        )

    print("\n[Axis B: Synthetic Multi-Hop Benchmark (1,200 items)]", flush=True)
    hdr_b = (
        f"{'Model':22s} | {'ov_EM':>6s} {'ov_F1':>6s} {'primCID':>7s} {'abst':>6s} "
        f"| {'1h_EM':>6s} {'2h_EM':>6s} {'br_st':>6s} {'cmp_sp':>6s} {'cmp_cd':>6s} | {'DualEM':>6s}"
    )
    print(hdr_b, flush=True)
    print("-" * len(hdr_b), flush=True)
    for label, r in results.items():
        b = r["axis_b_synthetic"]
        ov = b["overall"]
        print(
            f"{label:22s} | {ov['em']:6.4f} {ov['f1']:6.4f} {ov['prim_cid_acc']:7.4f} {ov['abstain_rate']:6.4f} "
            f"| {b.get('single_hop', {}).get('em', 0):6.4f} {b.get('all_2hop', {}).get('em', 0):6.4f} "
            f"{b.get('bridge_strict', {}).get('em', 0):6.4f} {b.get('comparison_same_pred', {}).get('em', 0):6.4f} "
            f"{b.get('comparison_cross_date', {}).get('em', 0):6.4f} | {r['dual_em']:6.4f}",
            flush=True,
        )

    ranked_models = sorted(
        results.items(),
        key=lambda kv: (-kv[1]["dual_em"], -kv[1]["axis_b_synthetic"]["overall"]["prim_cid_acc"]),
    )
    winner_label, winner_info = ranked_models[0]
    summary = {
        "winner": winner_label,
        "winner_path": winner_info["model_path"],
        "winner_dual_em": winner_info["dual_em"],
        "elapsed_sec": round(time.time() - t0, 2),
        "results": results,
    }
    out_json = os.path.join(args.out_dir, "eval_answerer_v2_dual_axis_summary.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"\n[Verdict] Best model: {winner_label} (DualEM={winner_info['dual_em']:.4f}) -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
