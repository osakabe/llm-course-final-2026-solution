#!/usr/bin/env python3
"""
Phase 5 Step 5A: End-to-End Evaluation of Phase 2B + Phase 3 + Phase 4 Answerer
across CONTEXT_TOP_K = 5, 6, 7, 8 on rag_eval_1200.jsonl.

Uses the saved `ltr_features_phase2b_target.jsonl.gz` + `phase3_ltr_bundle.pkl` to
reconstruct exact Phase 3 rankings (`4_ltr_ensemble` and `5_ltr_ens+cond_slot_3_3`) in ~3s,
fetches top-8 chunks from ChunkStore, and runs Answerer generation (vLLM with structured JSON
schema matching `rag_baseline.ipynb` [step7.2], or HF batched generate fallback).

Compares:
  - Base Qwen/Qwen3.5-0.8B (baseline) at K=7
  - Phase 4 Answerer (merged_reader_model / haruaki-lab/qwen3.5-0.8b-rag-answerer) at K = 5, 6, 7, 8 & P0 GDN orders

Compliance (Rule 6.2): Never prints or logs raw questions, answers, titles, or chunk texts.
"""

import argparse
from collections import Counter, defaultdict
import gc
import gzip
import json
import os
import pickle
import re
import sys
import time
import unicodedata
import warnings

import numpy as np

warnings.filterwarnings("ignore", category=UserWarning)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
FALLBACK_DRIVE_DIR = "/content/drive/MyDrive/5_大規模言語モデル2026/2"
if os.path.isdir(SCRIPT_DIR) and SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)
if os.path.isdir(FALLBACK_DRIVE_DIR) and FALLBACK_DRIVE_DIR not in sys.path:
    sys.path.append(FALLBACK_DRIVE_DIR)

from benchmark_rag_retrieval import ChunkStore, HF_REPO, HF_REVISION, free_gpu
from phase3_dual_ltr import (
    build_dual_pass_features,
    conditional_slot_rank,
    conditional_slot_rank_v2,
    score_ltr_bundle,
    z_norm_array,
)
from prepare_phase4_reader_sft_data import answer_prompt


BASE_MODEL = "Qwen/Qwen3.5-0.8B"
BASE_REVISION = "2fc06364715b967f1860aea9cf38778875588b17"


def normalize_ja_answer(s):
    if not isinstance(s, str):
        return ""
    s = unicodedata.normalize("NFKC", s).strip().lower()
    s = re.sub(r"[\s\u3000、。,.・!！?？「」『』（）()\"'’”]+", "", s)
    return s


def char_f1(pred, gold):
    p = normalize_ja_answer(pred)
    g = normalize_ja_answer(gold)
    if not p and not g:
        return 1.0
    if not p or not g:
        return 0.0
    pc = Counter(p)
    gc = Counter(g)
    common = sum((pc & gc).values())
    if common == 0:
        return 0.0
    prec = common / len(p)
    rec = common / len(g)
    return 2 * prec * rec / (prec + rec)


def parse_answer_json(raw):
    try:
        payload = json.loads(raw)
    except Exception:
        payload = None
    if isinstance(payload, dict):
        ans, cid = payload.get("answer"), payload.get("chunk_id")
    else:
        m = re.match(r'\s*\{\s*"answer"\s*:\s*"((?:[^"\\]|\\.)*)', raw or "")
        ans, cid = None, None
        if m:
            try:
                ans = json.loads('"' + m.group(1) + '"')
            except Exception:
                ans = m.group(1)
        m_cid = re.search(r'"chunk_id"\s*:\s*(\d+|null)', raw or "")
        if m_cid and m_cid.group(1) != "null":
            cid = int(m_cid.group(1))
    if not isinstance(ans, str):
        ans = None
    if isinstance(cid, str) and cid.strip().isdigit():
        cid = int(cid.strip())
    if not isinstance(cid, int) or isinstance(cid, bool) or cid < 0:
        cid = None
    return ans, cid


def generate_answerer_outputs(model_path, revision, prompts, contexts_list, batch_size=24, max_new_tokens=128):
    """Run batched Answerer inference using vLLM (preferred, matches rag_baseline.ipynb) or HF fallback."""
    try:
        import vllm
        from vllm import LLM, SamplingParams
        from vllm.sampling_params import StructuredOutputsParams
        import torch

        llm_kwargs = {
            "model": model_path,
            "dtype": "float16",
            "max_model_len": 8192,
            "gpu_memory_utilization": 0.65,
            "enforce_eager": True,
            "enable_prefix_caching": True,
        }
        if revision:
            llm_kwargs["revision"] = revision
        try:
            llm_kwargs["language_model_only"] = True
        except Exception:
            pass

        print(f"[Answerer:vLLM] Loading {model_path} ...", flush=True)
        llm = LLM(**llm_kwargs)
        tok = llm.get_tokenizer()

        formatted = []
        for p in prompts:
            msgs = [{"role": "user", "content": p}]
            try:
                txt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
            except TypeError:
                txt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            formatted.append(txt)

        raw_outputs = []
        total_n = len(formatted)
        t_gen = time.time()
        print(f"[Answerer:vLLM] Generating {total_n} prompts (chunk=200)...", flush=True)
        for step_idx, start in enumerate(range(0, total_n, 200), 1):
            b_prompts = formatted[start:start + 200]
            b_ctxs = contexts_list[start:start + 200]
            params_list = []
            for ctxs in b_ctxs:
                schema = {
                    "type": "object",
                    "properties": {
                        "answer": {"type": "string"},
                        "chunk_id": {"enum": [c["chunk_id"] for c in ctxs] + [None]},
                    },
                    "required": ["answer", "chunk_id"],
                    "additionalProperties": False,
                }
                params_list.append(SamplingParams(
                    temperature=0.0,
                    max_tokens=max_new_tokens,
                    presence_penalty=0.0,
                    structured_outputs=StructuredOutputsParams(json=schema),
                ))
            outs = llm.generate(b_prompts, params_list, use_tqdm=False)
            raw_outputs.extend([o.outputs[0].text for o in outs])
            done_n = len(raw_outputs)
            if step_idx == 1 or step_idx % 5 == 0 or done_n == total_n:
                el = time.time() - t_gen
                eta = (el / done_n) * (total_n - done_n) if done_n > 0 else 0.0
                print(f"  [Answerer:vLLM] {done_n}/{total_n} ({done_n * 100.0 / total_n:.1f}%) elapsed={el:.1f}s eta={eta:.1f}s", flush=True)

        del llm
        free_gpu()
        return raw_outputs
    except Exception as e:
        print(f"[Answerer] vLLM unavailable or fallback triggered ({type(e).__name__}: {e}). Using HF batched generate...", flush=True)

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    kwargs = {"revision": revision} if revision else {}
    tokenizer = AutoTokenizer.from_pretrained(model_path, **kwargs)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if use_bf16 else torch.float16
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=dtype, **kwargs).to(device).eval()

    formatted = []
    for p in prompts:
        msgs = [{"role": "user", "content": p}]
        try:
            txt = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            txt = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        formatted.append(txt)

    order = sorted(range(len(formatted)), key=lambda i: len(formatted[i]))
    raw_outputs = [""] * len(formatted)
    total_n = len(order)
    t_gen = time.time()
    with torch.inference_mode():
        for step_idx, i in enumerate(range(0, total_n, batch_size), 1):
            idxs = order[i:i + batch_size]
            enc = tokenizer([formatted[k] for k in idxs], padding=True, truncation=True, max_length=4096, return_tensors="pt").to(device)
            in_len = enc["input_ids"].shape[1]
            gen_ids = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tokenizer.pad_token_id)
            for b_i, orig_idx in enumerate(idxs):
                raw_outputs[orig_idx] = tokenizer.decode(gen_ids[b_i, in_len:], skip_special_tokens=True)
            done_n = min(i + batch_size, total_n)
            if step_idx == 1 or step_idx % 10 == 0 or done_n == total_n:
                el = time.time() - t_gen
                eta = (el / done_n) * (total_n - done_n) if done_n > 0 else 0.0
                print(f"  [Answerer:HF] {done_n}/{total_n} ({done_n * 100.0 / total_n:.1f}%) elapsed={el:.1f}s eta={eta:.1f}s", flush=True)

    del model, tokenizer
    free_gpu()
    return raw_outputs


def score_e2e_predictions(eval_items, raw_outputs):
    groups = sorted({it["q_type"] for it in eval_items})
    group_map = {"overall": list(range(len(eval_items)))}
    for g in groups:
        group_map[g] = [i for i, it in enumerate(eval_items) if it["q_type"] == g]
    group_map["all_2hop"] = [i for i, it in enumerate(eval_items) if len(it["supporting_chunk_ids"]) >= 2]

    parsed = [parse_answer_json(r) for r in raw_outputs]
    out = {}
    for gname, idxs in group_map.items():
        if not idxs:
            continue
        n = len(idxs)
        em_sum = f1_sum = prim_hit = supp_hit = valid_json = 0.0
        for i in idxs:
            it = eval_items[i]
            pred_ans, pred_cid = parsed[i]
            gold_ans = it.get("answer", "")
            if pred_ans is not None:
                valid_json += 1
                if normalize_ja_answer(pred_ans) == normalize_ja_answer(gold_ans):
                    em_sum += 1
                f1_sum += char_f1(pred_ans, gold_ans)
            if pred_cid is not None:
                if pred_cid == int(it["primary_chunk_id"]):
                    prim_hit += 1
                if pred_cid in set(int(c) for c in it["supporting_chunk_ids"]):
                    supp_hit += 1
        out[gname] = {
            "n": n,
            "em": round(em_sum / n, 4),
            "f1": round(f1_sum / n, 4),
            "prim_cid_acc": round(prim_hit / n, 4),
            "supp_cid_hit": round(supp_hit / n, 4),
            "valid_json": round(valid_json / n, 4),
        }
    return out


def order_cids_for_gdn(ranked_cids, cids_arr, aux, mode="descending", k=7):
    """Reorder top-k chunk IDs to mitigate Gated DeltaNet state decay."""
    top = list(ranked_cids[:k])
    if len(top) <= 1 or mode == "descending":
        return top
    if mode == "ascending":
        return list(reversed(top))
    if mode == "u_shape":
        if len(top) == 2:
            return top
        return [top[0]] + top[2:] + [top[1]]
    if mode == "hop_tail_adjacent":
        if not aux.get("pass2_active", False):
            return list(reversed(top))
        cid_to_idx = {int(c): idx for idx, c in enumerate(cids_arr)}
        p1_rb = aux["p1_rb"]
        p2_rb = aux["p2_rb"]
        c_h1 = max(top, key=lambda c: float(p1_rb[cid_to_idx[c]]) if c in cid_to_idx else -99.0)
        rem_for_h2 = [c for c in top if c != c_h1]
        c_h2 = max(rem_for_h2, key=lambda c: float(p2_rb[cid_to_idx[c]]) if c in cid_to_idx else -99.0)
        others = [c for c in top if c != c_h1 and c != c_h2]
        return list(reversed(others)) + [c_h1, c_h2]
    raise ValueError(f"Unknown order mode: {mode}")


def select_dynamic_k(aux, base_k=7, min_k=4, gap_thresh=0.8):
    """Shrink K when Pass-2 is inactive (NONE) and Pass-1 top-1 confidence gap is high."""
    if not aux.get("pass2_active", False) and aux.get("p1_top1_gap", 0.0) >= gap_thresh:
        return min_k
    return base_k


def run_self_test():
    assert normalize_ja_answer("１９９５年（平成7年）") == "1995年平成7年"
    assert char_f1("東京", "東京都") > 0.7
    ans, cid = parse_answer_json('{"answer":"東京","chunk_id":42}')
    assert ans == "東京" and cid == 42

    # Verify GDN context ordering modes
    mock_top = [10, 20, 30, 40, 50]
    mock_cids = np.array([10, 20, 30, 40, 50])
    mock_aux = {
        "pass2_active": True,
        "p1_rb": np.array([2.0, 0.5, 0.1, 0.0, -0.2]),
        "p2_rb": np.array([0.1, 0.3, 2.5, 0.2, 0.0]),
        "p1_top1_gap": 1.5,
    }
    assert order_cids_for_gdn(mock_top, mock_cids, mock_aux, "descending", k=5) == [10, 20, 30, 40, 50]
    assert order_cids_for_gdn(mock_top, mock_cids, mock_aux, "ascending", k=5) == [50, 40, 30, 20, 10]
    assert order_cids_for_gdn(mock_top, mock_cids, mock_aux, "u_shape", k=5) == [10, 30, 40, 50, 20]
    assert order_cids_for_gdn(mock_top, mock_cids, mock_aux, "hop_tail_adjacent", k=5) == [50, 40, 20, 10, 30]
    assert select_dynamic_k({"pass2_active": False, "p1_top1_gap": 1.2}, base_k=7, min_k=4, gap_thresh=0.8) == 4
    assert select_dynamic_k({"pass2_active": True, "p1_top1_gap": 1.2}, base_k=7, min_k=4, gap_thresh=0.8) == 7
    items = [
        {"q_id": "1", "q_type": "single_hop", "answer": "東京", "primary_chunk_id": 42, "supporting_chunk_ids": [42]},
        {"q_id": "2", "q_type": "bridge_strict", "answer": "大阪", "primary_chunk_id": 99, "supporting_chunk_ids": [10, 99]},
    ]
    res = score_e2e_predictions(items, ['{"answer":"東京","chunk_id":42}', '{"answer":"京都","chunk_id":10}'])
    assert res["overall"]["em"] == 0.5
    assert res["overall"]["prim_cid_acc"] == 0.5
    assert res["overall"]["supp_cid_hit"] == 1.0
    print("PHASE5_E2E_SELF_TEST_PASSED", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Phase 5A: End-to-End Evaluation across CONTEXT_TOP_K = 5, 6, 7, 8")
    parser.add_argument(
        "--eval_path",
        default="/content/drive/MyDrive/llm2026-final/2. Data Spilit and Benchmark/rag_eval_splits/rag_eval_1200.jsonl",
    )
    parser.add_argument(
        "--features_path",
        default="/content/drive/MyDrive/llm2026-final/4. Multi Query(Phase2b)/phase2b_twopass_eval/eval_1200/ltr_features_phase2b_target.jsonl.gz",
    )
    parser.add_argument(
        "--ltr_bundle_path",
        default="/content/drive/MyDrive/llm2026-final/5. Dual LTR (Phase3)/dual_ltr/phase3_ltr_bundle.pkl",
    )
    parser.add_argument(
        "--answerer_model_dir",
        "--reader_model_dir",
        dest="answerer_model_dir",
        default="/content/drive/MyDrive/llm2026-final/6. Reader LoRA(Phase4)/reader_lora_model/merged_reader_model",
        help="Local path or Hugging Face repo ID for Answerer model",
    )
    parser.add_argument(
        "--answerer_revision",
        default="",
        help="Optional Hugging Face revision for Answerer model",
    )
    parser.add_argument(
        "--out_dir",
        default="/content/drive/MyDrive/llm2026-final/7. E2E Eval (Phase5)",
    )
    parser.add_argument("--local_data", default="/content/rag_data")
    parser.add_argument("--download_if_missing", action="store_true")
    parser.add_argument("--hf_token", default="")
    parser.add_argument("--skip_base", action="store_true", help="Skip base model comparison to save time")
    parser.add_argument("--eval_mode", default="p0_order_ablation", choices=["p0_order_ablation", "k_sweep"])
    parser.add_argument("--self_test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        run_self_test()
        return

    os.makedirs(args.out_dir, exist_ok=True)
    t0 = time.time()

    eval_items = []
    with open(args.eval_path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                eval_items.append(json.loads(line))
    item_by_qid = {it["q_id"]: it for it in eval_items}
    print(f"[Phase5A] Loaded {len(eval_items)} eval items.", flush=True)

    rows_by_qid = defaultdict(list)
    open_fn = gzip.open if args.features_path.endswith(".gz") else open
    with open_fn(args.features_path, "rt", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                rows_by_qid[r["q_id"]].append(r)

    with open(args.ltr_bundle_path, "rb") as pf:
        bundle = pickle.load(pf)

    slot_cfg = bundle.get("slot_config", {"h1_slots": 3, "h2_slots": 3, "max_per_title": 2, "adaptive_p2_thresh": None})
    ruri_w = float(slot_cfg.get("ruri_weight", 0.55))
    qids, _, cids_per_q, X_per_q, _, _, aux_per_q, _ = build_dual_pass_features(rows_by_qid, ruri_weight=ruri_w)
    ranked_ens = {}
    ranked_slot33 = {}
    cids_by_qid = {}
    aux_by_qid = {}
    needed_cids = set()

    for i, qid in enumerate(qids):
        X_q = X_per_q[i]
        s_ens = score_ltr_bundle(bundle, X_q)

        cids = cids_per_q[i]
        aux = aux_per_q[i]
        r_ens = [int(cids[j]) for j in np.argsort(-s_ens)]
        r_slot = conditional_slot_rank_v2(
            cids,
            s_ens,
            aux,
            h1_slots=slot_cfg.get("h1_slots", 3),
            h2_slots=slot_cfg.get("h2_slots", 3),
            max_per_title=slot_cfg.get("max_per_title", 2),
            adaptive_p2_thresh=slot_cfg.get("adaptive_p2_thresh", None),
        )
        ranked_ens[qid] = r_ens
        ranked_slot33[qid] = r_slot
        cids_by_qid[qid] = cids
        aux_by_qid[qid] = aux
        needed_cids.update(r_ens[:8])
        needed_cids.update(r_slot[:8])

    chunks_dir = os.path.join(args.local_data, "data", "chunks")
    index_root = os.path.join(args.local_data, "index")
    missing_pieces = (
        not os.path.isdir(chunks_dir)
        or not any(f.startswith("chunks-") and f.endswith(".jsonl") for f in os.listdir(chunks_dir))
        or not os.path.isfile(os.path.join(index_root, "chunk_offsets.npy"))
    )
    if missing_pieces:
        if not args.download_if_missing:
            raise FileNotFoundError(f"Missing chunks under {args.local_data}. Pass --download_if_missing.")
        from huggingface_hub import get_token, snapshot_download
        token = args.hf_token.strip() or os.environ.get("HF_READ_TOKEN") or os.environ.get("HF_TOKEN") or get_token()
        if not token:
            try:
                from google.colab import userdata
                token = userdata.get("HF_READ_TOKEN")
            except Exception:
                token = None
        if not token:
            raise RuntimeError("HF token not found.")
        os.environ["HF_TOKEN"] = token
        print(f"[Download] Fetching chunks + chunk_offsets.npy to {args.local_data} ...", flush=True)
        snapshot_download(
            repo_id=HF_REPO, repo_type="dataset", revision=HF_REVISION, local_dir=args.local_data,
            allow_patterns=["data/chunks/chunks-*.jsonl", "index/chunk_offsets.npy"],
            token=token,
        )

    cs = ChunkStore(chunks_dir, index_root)
    chunk_map = {int(c["chunk_id"]): c for c in cs.get_chunks(sorted(needed_cids))}
    cs.close()
    print(f"[Phase5A] Reconstructed Phase 3 rankings & fetched {len(chunk_map)} top-8 chunks in {time.time() - t0:.1f}s", flush=True)

    ans_rev = args.answerer_revision.strip() or None
    # Configurations to test: (name, model_path, revision, rmap, k, order_mode, dyn_min_k)
    if args.eval_mode == "p0_order_ablation":
        configs = [
            ("slot_k5_desc", args.answerer_model_dir, ans_rev, ranked_slot33, 5, "descending", None),
            ("slot_k5_asc", args.answerer_model_dir, ans_rev, ranked_slot33, 5, "ascending", None),
            ("slot_k5_asc_dyn4", args.answerer_model_dir, ans_rev, ranked_slot33, 5, "ascending", 4),
            ("slot_k5_ushape", args.answerer_model_dir, ans_rev, ranked_slot33, 5, "u_shape", None),
            ("slot_k5_hop_tail", args.answerer_model_dir, ans_rev, ranked_slot33, 5, "hop_tail_adjacent", None),
            ("slot_k5_hop_dyn4", args.answerer_model_dir, ans_rev, ranked_slot33, 5, "hop_tail_adjacent", 4),
            ("slot_k7_desc", args.answerer_model_dir, ans_rev, ranked_slot33, 7, "descending", None),
            ("slot_k7_asc", args.answerer_model_dir, ans_rev, ranked_slot33, 7, "ascending", None),
            ("slot_k7_ushape", args.answerer_model_dir, ans_rev, ranked_slot33, 7, "u_shape", None),
            ("slot_k7_hop_tail", args.answerer_model_dir, ans_rev, ranked_slot33, 7, "hop_tail_adjacent", None),
            ("slot_k7_hop_dyn4", args.answerer_model_dir, ans_rev, ranked_slot33, 7, "hop_tail_adjacent", 4),
        ]
    else:
        configs = [
            ("phase4_slot33_k5", args.answerer_model_dir, ans_rev, ranked_slot33, 5, "descending", None),
            ("phase4_slot33_k6", args.answerer_model_dir, ans_rev, ranked_slot33, 6, "descending", None),
            ("phase4_slot33_k7", args.answerer_model_dir, ans_rev, ranked_slot33, 7, "descending", None),
            ("phase4_slot33_k8", args.answerer_model_dir, ans_rev, ranked_slot33, 8, "descending", None),
            ("phase4_ltrens_k6", args.answerer_model_dir, ans_rev, ranked_ens, 6, "descending", None),
            ("phase4_ltrens_k7", args.answerer_model_dir, ans_rev, ranked_ens, 7, "descending", None),
        ]
    if not args.skip_base:
        configs.insert(0, ("base_qwen_slot33_k7", BASE_MODEL, BASE_REVISION, ranked_slot33, 7, "descending", None))

    # Group by model path so we load each model at most ONCE!
    results = {}
    by_model = defaultdict(list)
    for cname, mpath, rev, rmap, k, omode, dmin in configs:
        by_model[(mpath, rev)].append((cname, rmap, k, omode, dmin))

    for (mpath, rev), sub_cfgs in by_model.items():
        all_prompts = []
        all_ctxs = []
        slices = []
        for cname, rmap, k, omode, dmin in sub_cfgs:
            start_idx = len(all_prompts)
            for it in eval_items:
                qid = it["q_id"]
                aux = aux_by_qid.get(qid, {})
                eff_k = select_dynamic_k(aux, base_k=k, min_k=dmin, gap_thresh=0.8) if dmin else k
                ordered_cids = order_cids_for_gdn(rmap[qid], cids_by_qid.get(qid, []), aux, mode=omode, k=eff_k)
                ctxs = [chunk_map[c] for c in ordered_cids if c in chunk_map]
                all_prompts.append(answer_prompt(it["question"], ctxs))
                all_ctxs.append(ctxs)
            slices.append((cname, start_idx, len(all_prompts)))

        t_m = time.time()
        raw_all = generate_answerer_outputs(mpath, rev, all_prompts, all_ctxs)
        print(f"[Phase5A] Generated {len(all_prompts)} prompts for {mpath} in {time.time() - t_m:.1f}s", flush=True)
        for cname, s_i, e_i in slices:
            results[cname] = score_e2e_predictions(eval_items, raw_all[s_i:e_i])

    out_path = os.path.join(args.out_dir, "phase5_e2e_summary.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"elapsed_sec": round(time.time() - t0, 2), "results": results}, f, ensure_ascii=False, indent=2)

    print(f"\n[Done] Saved Phase 5A E2E results -> {out_path}", flush=True)
    print("\n=== Phase 5A E2E Comparison: Overall EM / F1 / PrimCID | 1-Hop EM | 2-Hop EM | Bridge-Strict EM ===")
    header = f"{'Config':20s} | {'ov_EM':>6s} {'ov_F1':>6s} {'primCID':>7s} | {'1h_EM':>6s} | {'2h_EM':>6s} | {'br_st_EM':>8s}"
    print(header)
    print("-" * len(header))
    for cname, res in results.items():
        ov = res["overall"]
        s1 = res.get("single_hop", {})
        h2 = res.get("all_2hop", {})
        bs = res.get("bridge_strict", {})
        print(
            f"{cname:20s} | {ov['em']:6.4f} {ov['f1']:6.4f} {ov['prim_cid_acc']:7.4f} | "
            f"{s1.get('em', 0):6.4f} | {h2.get('em', 0):6.4f} | {bs.get('em', 0):8.4f}"
        )


if __name__ == "__main__":
    main()
