#!/usr/bin/env python3
"""
Phase 7 Step 7 Stage 3: G4 Hybrid-Verified Online GRPO for Q2 v2.

Runs online GRPO starting from `merged_q2_v2_sft_model` (or `9d173705`) using a
G4 GPU-resident hybrid verifier (`DenseRerankQ2Verifier`):
  1. GPU BM25 CSR + GPU-resident Ruri Dense full-corpus matrix (~1.54 GB fp16)
     -> Weighted RRF (bm25:2.2, ruri:1.0) Top-60 in milliseconds per step.
  2. GPU-resident P2 Fine-tuned Ruri Reranker over `(q2, candidate chunk)` pairs
     covering `missing_cids` + top-8 RRF rivals.
  3. Stricter `False NONE` penalty (-0.45 vs old -0.05) when `covered=False` to
     eliminate conservative false-NONE drops while rewarding true `NONE` (+1.00)
     when `covered=True`.
  4. Builds WiSE-FT soups against both SFT v2 and previous production GRPO `9d173705`,
     with native `Qwen3_5ForConditionalGeneration` config repair.

Compliance (Rule 6.2): Never prints raw QA text, titles, or completions.
"""

import argparse
from collections import defaultdict
import gc
import json
import math
import os
import random
import re
import shutil
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
HANDOFF_SCRIPTS_DIR = "/content/drive/MyDrive/llm2026-final/antigravity20261118/0_handoff/scripts"
LOCAL_HANDOFF_DIR = r"g:\マイドライブ\llm2026-final\antigravity20261118\0_handoff\scripts"
for _p in (SCRIPT_DIR, HANDOFF_SCRIPTS_DIR, LOCAL_HANDOFF_DIR):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

from benchmark_rag_retrieval import (
    BM25Searcher,
    ChunkStore,
    EMBED_CONFIGS,
    EMB_INDICES,
    Encoder,
    RERANKER_CONFIGS,
    free_gpu,
)
from prepare_p3_q2_grpo_data import PersistentBM25GpuVerifier
from prepare_answerer_v2_step6 import _ensure_local_rag_data, _resolve_ruri_reranker_spec
from prepare_q2_v2_step7 import BASE_Q2_REPO, GRPO_Q2_REV, clean_q2_candidate
from train_p1_answerer_grpo import format_chat_prompt, gather_response_logprobs
from train_phase2b_q2_lora import BASE_MODEL, BASE_REVISION
from train_answerer_v2_step6 import build_wise_ft_soup, disable_peft_torchao, finalize_qwen_model_dir
from upload_phase6_hf import fetch_base_qwen_config


def compute_hybrid_q2_reward(
    q2_clean: str,
    covered: bool,
    missing_cids: Sequence[int],
    rrf_top60: Sequence[int],
    rerank_scores_by_cid: Dict[int, float],
) -> Tuple[float, Dict[str, Any]]:
    """Compute hybrid BM25+RuriDense+P2Reranker reward with strict False-NONE penalty."""
    if covered:
        if q2_clean == "NONE":
            return 1.00, {"reward": 1.00, "case": "true_none"}
        if not q2_clean:
            return -0.50, {"reward": -0.50, "case": "bad_fmt"}
        return -0.35, {"reward": -0.35, "case": "false_trigger"}

    # covered == False
    if not q2_clean:
        return -0.50, {"reward": -0.50, "case": "bad_fmt"}
    if q2_clean == "NONE":
        return -0.45, {"reward": -0.45, "case": "false_none"}

    miss_set = {int(c) for c in missing_cids}
    if not miss_set:
        return 0.0, {"reward": 0.0, "case": "no_missing"}

    # 1. Retrieval RRF reward (BM25 + Ruri Dense)
    pos_rrf = {int(c): i + 1 for i, c in enumerate(rrf_top60)}
    hit_cids = [c for c in miss_set if c in pos_rrf]
    if hit_cids:
        best_rrf_rk = min(pos_rrf[c] for c in hit_cids)
        frac_hit = len(hit_cids) / len(miss_set)
        ret_reward = 0.35 * frac_hit + 0.65 * (1.0 / (1.0 + 0.15 * (best_rrf_rk - 1)))
    else:
        best_rrf_rk = 999
        ret_reward = 0.0

    # 2. P2 Ruri Reranker relative rank & logit strength among [missing_cids + RRF top-8]
    if rerank_scores_by_cid:
        ranked_rr = [c for c, _ in sorted(rerank_scores_by_cid.items(), key=lambda kv: (-kv[1], kv[0]))]
        pos_rr = {int(c): i + 1 for i, c in enumerate(ranked_rr)}
        best_rr_rk = min((pos_rr[c] for c in miss_set if c in pos_rr), default=99)
        best_logit = max((rerank_scores_by_cid[c] for c in miss_set if c in rerank_scores_by_cid), default=-10.0)
        sig_prob = 1.0 / (1.0 + math.exp(-max(-15.0, min(15.0, float(best_logit)))))
        rr_rank_score = 1.0 / (1.0 + 0.35 * (best_rr_rk - 1)) if best_rr_rk <= 20 else 0.0
        rerank_reward = 0.75 * rr_rank_score + 0.25 * sig_prob
    else:
        best_rr_rk = 99
        rerank_reward = 0.0

    reward = max(0.05, min(1.00, 0.45 * ret_reward + 0.55 * rerank_reward))
    return float(reward), {
        "reward": round(float(reward), 4),
        "case": "pos_q2",
        "ret_r": round(float(ret_reward), 4),
        "rr_r": round(float(rerank_reward), 4),
        "best_rrf_rk": best_rrf_rk,
        "best_rr_rk": best_rr_rk,
    }


class DenseRerankQ2Verifier:
    """GPU-resident BM25 + Ruri Dense + P2 Ruri Reranker verifier for G4 GRPO."""

    def __init__(self, local_data: str, p2_ruri_dir: str, top_k: int = 60, top_rr_rivals: int = 8):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.top_k = int(top_k)
        self.top_rr_rivals = int(top_rr_rivals)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.dtype = torch.bfloat16 if (self.device == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16

        t0 = time.time()
        bm25_dir = os.path.join(local_data, "index", "bm25-sudachi-c")
        self.bm25_verifier = PersistentBM25GpuVerifier(bm25_dir, max_batch=512)
        self.store = ChunkStore(os.path.join(local_data, "data", "chunks"), os.path.join(local_data, "index"))
        self.chunk_text_cache: Dict[int, str] = {}

        # Load Ruri Dense index shards onto GPU in float16 (~1.54 GB for 1M x 768)
        ruri_folder = os.path.join(local_data, "index", EMB_INDICES["ruri"])
        shard_files = sorted(
            (int(m.group(1)), name)
            for name in os.listdir(ruri_folder)
            for m in [re.fullmatch(r"emb_(\d+)\.npy", name)]
            if m
        )
        mats = []
        for _, fname in shard_files:
            arr = np.load(os.path.join(ruri_folder, fname), allow_pickle=False)
            mats.append(torch.from_numpy(arr).to(dtype=torch.float16))
        self.ruri_matrix = torch.cat(mats, dim=0).to(self.device)
        del mats
        self.ruri_encoder = Encoder(EMBED_CONFIGS["ruri"])
        # Match matrix dtype for ultra-fast matmul
        self.ruri_spec = _resolve_ruri_reranker_spec(RERANKER_CONFIGS["ruri"], p2_ruri_dir)
        self.rr_tok = AutoTokenizer.from_pretrained(self.ruri_spec["model"], revision=self.ruri_spec.get("revision"))
        try:
            self.rr_model = AutoModelForSequenceClassification.from_pretrained(
                self.ruri_spec["model"],
                revision=self.ruri_spec.get("revision"),
                torch_dtype=self.dtype,
                attn_implementation="sdpa",
            ).to(self.device).eval()
        except Exception:
            self.rr_model = AutoModelForSequenceClassification.from_pretrained(
                self.ruri_spec["model"],
                revision=self.ruri_spec.get("revision"),
                torch_dtype=self.dtype,
            ).to(self.device).eval()
        print(
            f"[Verifier] Hybrid GPU verifier ready in {time.time() - t0:.1f}s "
            f"(ruri_mat={tuple(self.ruri_matrix.shape)}, VRAM={torch.cuda.memory_allocated() / 1e9:.2f}GB)",
            flush=True,
        )

    def _ensure_chunks(self, cids: Sequence[int]) -> None:
        missing = [int(c) for c in cids if int(c) not in self.chunk_text_cache]
        if not missing:
            return
        for c in self.store.get_chunks(sorted(set(missing))):
            cid = int(c["chunk_id"])
            title = (c.get("title") or "").strip()
            text = (c.get("text") or "").strip()[:500]
            self.chunk_text_cache[cid] = f"{title}\n{text}"
        for cid in missing:
            if cid not in self.chunk_text_cache:
                self.chunk_text_cache[cid] = ""

    def _search_ruri_dense(self, queries: Sequence[str], top_k: int) -> Dict[str, List[Tuple[int, float]]]:
        import torch
        if not queries:
            return {}
        q_arr = self.ruri_encoder.encode(list(queries), batch_size=128)
        q_t = torch.from_numpy(q_arr).to(device=self.device, dtype=self.ruri_matrix.dtype)
        out: Dict[str, List[Tuple[int, float]]] = {}
        with torch.inference_mode():
            for st in range(0, len(queries), 128):
                ed = min(len(queries), st + 128)
                sims = q_t[st:ed] @ self.ruri_matrix.T
                vals, ids = torch.topk(sims, min(top_k, self.ruri_matrix.shape[0]), dim=1)
                v_l = vals.float().cpu().tolist()
                i_l = ids.cpu().tolist()
                for j, q in enumerate(queries[st:ed]):
                    out[q] = [(int(c), float(s)) for c, s in zip(i_l[j], v_l[j])]
                del sims, vals, ids
        return out

    def _score_reranker_batch(self, pairs_q: Sequence[str], pairs_p: Sequence[str], batch_size: int = 256) -> List[float]:
        import torch
        if not pairs_q:
            return []
        order = sorted(range(len(pairs_q)), key=lambda idx: len(pairs_q[idx]) + len(pairs_p[idx]))
        scores = [0.0] * len(pairs_q)
        with torch.inference_mode():
            for st in range(0, len(order), batch_size):
                idxs = order[st: st + batch_size]
                bq = [pairs_q[i] for i in idxs]
                bp = [pairs_p[i] for i in idxs]
                tok = self.rr_tok(
                    bq, bp, padding=True, truncation=True, max_length=512, return_tensors="pt"
                ).to(self.device)
                with torch.amp.autocast("cuda", dtype=self.dtype, enabled=(self.device == "cuda")):
                    logits = self.rr_model(**tok).logits
                if logits.ndim == 2 and logits.shape[1] == 1:
                    vals = logits[:, 0].float().cpu().tolist()
                elif logits.ndim == 2 and logits.shape[1] >= 2:
                    vals = logits[:, -1].float().cpu().tolist()
                else:
                    vals = logits.view(-1).float().cpu().tolist()
                for i, v in zip(idxs, vals):
                    scores[i] = float(v)
        return scores

    def score_batch(
        self,
        prompts_meta: Sequence[Dict[str, Any]],
        completions_per_prompt: Sequence[Sequence[str]],
    ) -> List[List[Dict[str, Any]]]:
        B = len(prompts_meta)
        cleaned: List[List[str]] = []
        unique_q2: List[str] = []
        seen_q2: Set[str] = set()

        for row, comps in zip(prompts_meta, completions_per_prompt):
            q1 = row.get("question", "")
            c_row: List[str] = []
            for raw in comps:
                cq = clean_q2_candidate(raw, q1)
                c_row.append(cq)
                if not row["covered"] and cq and cq != "NONE" and cq not in seen_q2:
                    seen_q2.add(cq)
                    unique_q2.append(cq)
            cleaned.append(c_row)

        bm25_lists = self.bm25_verifier.search_batch_cids(unique_q2, top_k=self.top_k) if unique_q2 else []
        bm25_res = dict(zip(unique_q2, bm25_lists))
        ruri_res = self._search_ruri_dense(unique_q2, top_k=self.top_k) if unique_q2 else {}

        # Weighted RRF top-60 + gather pairs for P2 Reranker
        rrf_by_q2: Dict[str, List[int]] = {}
        for q2 in unique_q2:
            sc: Dict[int, float] = {}
            for rk, cid in enumerate(bm25_res.get(q2, []), 1):
                sc[int(cid)] = sc.get(int(cid), 0.0) + 2.2 / (60 + rk)
            for rk, (cid, _) in enumerate(ruri_res.get(q2, []), 1):
                sc[int(cid)] = sc.get(int(cid), 0.0) + 1.0 / (60 + rk)
            rrf_by_q2[q2] = [c for c, _ in sorted(sc.items(), key=lambda kv: (-kv[1], kv[0]))[: self.top_k]]

        pair_keys: List[Tuple[int, int, str, int]] = []
        all_needed_cids: Set[int] = set()
        for bi, row in enumerate(prompts_meta):
            if row["covered"]:
                continue
            miss = [int(c) for c in row.get("missing_cids", [])]
            for gi, cq in enumerate(cleaned[bi]):
                if not cq or cq == "NONE":
                    continue
                top_rivals = rrf_by_q2.get(cq, [])[: self.top_rr_rivals]
                cand_eval = list(dict.fromkeys(miss + top_rivals))
                for cid in cand_eval:
                    pair_keys.append((bi, gi, cq, cid))
                    all_needed_cids.add(cid)

        self._ensure_chunks(list(all_needed_cids))
        pairs_q = [pk[2] for pk in pair_keys]
        pairs_p = [self.chunk_text_cache.get(pk[3], "") for pk in pair_keys]
        raw_rr = self._score_reranker_batch(pairs_q, pairs_p, batch_size=256)

        rr_map: Dict[Tuple[int, int], Dict[int, float]] = defaultdict(dict)
        for (bi, gi, _, cid), val in zip(pair_keys, raw_rr):
            rr_map[(bi, gi)][cid] = val

        infos_mat: List[List[Dict[str, Any]]] = []
        for bi, row in enumerate(prompts_meta):
            row_infos: List[Dict[str, Any]] = []
            for gi, cq in enumerate(cleaned[bi]):
                top60 = rrf_by_q2.get(cq, []) if (cq and cq != "NONE") else []
                _, inf = compute_hybrid_q2_reward(
                    cq,
                    bool(row["covered"]),
                    row.get("missing_cids", []),
                    top60,
                    rr_map.get((bi, gi), {}),
                )
                inf["clean_q2"] = cq
                row_infos.append(inf)
            infos_mat.append(row_infos)
        return infos_mat


def run_self_test() -> None:
    r_tn, _ = compute_hybrid_q2_reward("NONE", True, [], [], {})
    r_ft, _ = compute_hybrid_q2_reward("余計なクエリ", True, [], [], {})
    r_fn, _ = compute_hybrid_q2_reward("NONE", False, [10], [], {})
    r_good, ig = compute_hybrid_q2_reward(
        "京都 建築", False, [10], [10, 20, 30], {10: 3.5, 20: -1.0, 30: -2.0}
    )
    r_bad, ib = compute_hybrid_q2_reward(
        "無関係 単語", False, [10], [20, 30, 40], {10: -4.0, 20: 1.5, 30: 0.5}
    )
    assert r_tn == 1.00 and r_ft == -0.35
    assert r_fn == -0.45
    assert r_good > 0.90 and ig["best_rr_rk"] == 1
    assert r_good > r_bad and ib["best_rrf_rk"] == 999
    print("TRAIN_Q2_V2_GRPO_STEP7_SELF_TEST_PASSED", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 7 Step 7 Stage 3: Hybrid Dense+Rerank Q2 GRPO")
    parser.add_argument(
        "--data_dir",
        default="/content/drive/MyDrive/llm2026-final/Productions20261118/Phase7_Next_Steps/q2_v2_data",
    )
    parser.add_argument(
        "--q2_sft_model_dir",
        default="/content/drive/MyDrive/llm2026-final/Productions20261118/Phase7_Next_Steps/q2_v2_sft_model/merged_q2_v2_sft_model",
    )
    parser.add_argument("--local_data", default="/content/rag_data")
    parser.add_argument(
        "--p2_ruri_dir",
        default="/content/drive/MyDrive/llm2026-final/Productions20261118/Phase3_train_answerer_model/Phase3_train_p1_answerer/p2_reranker_model/best_ruri_reranker",
    )
    parser.add_argument(
        "--out_dir",
        default="/content/drive/MyDrive/llm2026-final/Productions20261118/Phase7_Next_Steps/q2_v2_grpo_model",
    )
    parser.add_argument("--max_train_rows", type=int, default=3200, help="0 = use all grpo train rows")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--micro_batch_prompts", type=int, default=4)
    parser.add_argument("--grad_accum", type=int, default=2)
    parser.add_argument("--group_size", type=int, default=6)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--kl_beta", type=float, default=0.025)
    parser.add_argument("--lora_r", type=int, default=16)
    parser.add_argument("--lora_alpha", type=int, default=32)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--max_prompt_len", type=int, default=1536)
    parser.add_argument("--max_new_tokens", type=int, default=48)
    parser.add_argument("--eval_steps", type=int, default=50)
    parser.add_argument("--download_if_missing", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--self_test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        run_self_test()
        return

    if not os.path.isdir(args.q2_sft_model_dir):
        raise FileNotFoundError(f"Missing --q2_sft_model_dir: {args.q2_sft_model_dir}")

    import torch
    from peft import LoraConfig, PeftModel, TaskType, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup
    from transformers.utils import logging as hf_logging
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    hf_logging.set_verbosity_error()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)
    ckpt_dir = os.path.join(args.out_dir, "_best_q2_grpo_adapter")
    merged_dir = os.path.join(args.out_dir, "merged_q2_v2_grpo_model")

    with open(os.path.join(args.data_dir, "q2_v2_grpo_train.jsonl"), encoding="utf-8") as f:
        train_rows = [json.loads(line) for line in f if line.strip()]
    with open(os.path.join(args.data_dir, "q2_v2_grpo_val.jsonl"), encoding="utf-8") as f:
        val_rows = [json.loads(line) for line in f if line.strip()]
    if args.max_train_rows > 0 and len(train_rows) > args.max_train_rows:
        train_rows = train_rows[: args.max_train_rows]
    print(f"[Q2-GRPOv2] Loaded train={len(train_rows):,}, val={len(val_rows):,}", flush=True)

    _ensure_local_rag_data(args.local_data, full_dense=True, download_if_missing=args.download_if_missing)
    verifier = DenseRerankQ2Verifier(args.local_data, args.p2_ruri_dir, top_k=60, top_rr_rivals=8)

    tokenizer = AutoTokenizer.from_pretrained(args.q2_sft_model_dir)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id
    eos_id = tokenizer.eos_token_id

    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if use_bf16 else torch.float16
    device = "cuda" if torch.cuda.is_available() else "cpu"

    try:
        base_model = AutoModelForCausalLM.from_pretrained(
            args.q2_sft_model_dir, torch_dtype=dtype, attn_implementation="sdpa"
        )
    except Exception:
        base_model = AutoModelForCausalLM.from_pretrained(args.q2_sft_model_dir, torch_dtype=dtype)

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

    def evaluate_val(eval_bs: int = 32) -> Dict[str, float]:
        model.eval()
        tokenizer.padding_side = "left"
        preds_all: List[List[str]] = []
        with torch.inference_mode():
            for st in range(0, len(val_rows), eval_bs):
                chunk = val_rows[st: st + eval_bs]
                texts = [format_chat_prompt(tokenizer, r["prompt"]) for r in chunk]
                enc = tokenizer(
                    texts, padding=True, truncation=True, max_length=args.max_prompt_len, return_tensors="pt"
                ).to(device)
                p_len = enc["input_ids"].shape[1]
                g_ids = model.generate(
                    **enc, do_sample=False, max_new_tokens=args.max_new_tokens,
                    pad_token_id=pad_id, use_cache=True,
                )
                for j in range(len(chunk)):
                    toks = g_ids[j, p_len:]
                    ep = (toks == eos_id).nonzero(as_tuple=True)[0]
                    end_p = int(ep[0].item()) if len(ep) > 0 else len(toks)
                    preds_all.append([tokenizer.decode(toks[:end_p], skip_special_tokens=True)])

        infos = verifier.score_batch(val_rows, preds_all)
        r_sum = none_hits = none_tot = fn_cnt = pos_tot = 0
        for r, row_i in zip(val_rows, infos):
            inf = row_i[0]
            r_sum += inf["reward"]
            if r["covered"]:
                none_tot += 1
                if inf["clean_q2"] == "NONE":
                    none_hits += 1
            else:
                pos_tot += 1
                if inf["clean_q2"] == "NONE":
                    fn_cnt += 1
        model.train()
        n = max(1, len(val_rows))
        return {
            "val_reward": r_sum / n,
            "val_true_none_acc": none_hits / max(1, none_tot),
            "val_false_none_rate": fn_cnt / max(1, pos_tot),
        }

    total_micro = math.ceil(len(train_rows) / args.micro_batch_prompts) * args.epochs
    total_opt_steps = max(1, math.ceil(total_micro / args.grad_accum))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=max(5, int(0.08 * total_opt_steps)), num_training_steps=total_opt_steps
    )

    init_m = evaluate_val()
    best_score = init_m["val_reward"]
    best_step = 0
    if os.path.isdir(ckpt_dir):
        shutil.rmtree(ckpt_dir)
    model.save_pretrained(ckpt_dir)
    history = [{"step": 0, **init_m}]
    print(
        f"  [Eval @ step 0 (init)] reward={init_m['val_reward']:.4f} "
        f"true_none={init_m['val_true_none_acc']:.4f} false_none={init_m['val_false_none_rate']:.4f}",
        flush=True,
    )

    global_step = accum_counter = valid_micro = 0
    running_r, running_kl, running_skip = [], [], []
    t0 = time.time()
    optimizer.zero_grad(set_to_none=True)

    for ep in range(args.epochs):
        idxs = list(range(len(train_rows)))
        random.Random(args.seed + ep).shuffle(idxs)
        for st in range(0, len(idxs), args.micro_batch_prompts):
            b_idxs = idxs[st: st + args.micro_batch_prompts]
            b_rows = [train_rows[i] for i in b_idxs]
            b_texts = [format_chat_prompt(tokenizer, r["prompt"]) for r in b_rows]

            model.eval()
            tokenizer.padding_side = "left"
            enc = tokenizer(
                b_texts, padding=True, truncation=True, max_length=args.max_prompt_len, return_tensors="pt"
            ).to(device)
            p_len = enc["input_ids"].shape[1]
            with torch.inference_mode():
                gen_ids = model.generate(
                    **enc,
                    num_return_sequences=args.group_size,
                    do_sample=True,
                    temperature=args.temperature,
                    top_p=0.95,
                    max_new_tokens=args.max_new_tokens,
                    pad_token_id=pad_id,
                    use_cache=True,
                )

            r_len = gen_ids.shape[1] - p_len
            if r_len <= 0:
                continue
            resp_ids = gen_ids[:, p_len:]
            B, G = len(b_rows), args.group_size
            resp_mask = torch.zeros_like(resp_ids, dtype=torch.bool)
            rollouts_txt: List[List[str]] = [[] for _ in range(B)]
            for bi in range(B):
                for gi in range(G):
                    seq_idx = bi * G + gi
                    toks = resp_ids[seq_idx]
                    ep_pos = (toks == eos_id).nonzero(as_tuple=True)[0]
                    end_pos = int(ep_pos[0].item()) + 1 if len(ep_pos) > 0 else r_len
                    resp_mask[seq_idx, :end_pos] = True
                    rollouts_txt[bi].append(tokenizer.decode(toks[:end_pos], skip_special_tokens=True))

            infos_mat = verifier.score_batch(b_rows, rollouts_txt)
            rewards_mat = torch.tensor(
                [[x["reward"] for x in row_inf] for row_inf in infos_mat],
                dtype=torch.float32,
                device=device,
            )
            spread = rewards_mat.max(dim=1).values - rewards_mat.min(dim=1).values
            active_groups = spread >= 1e-4
            n_active = int(active_groups.sum().item())
            running_r.append(float(rewards_mat.mean().item()))
            running_skip.append(1.0 - n_active / max(1, B))

            if n_active > 0:
                adv_flat = (rewards_mat - rewards_mat.mean(dim=1, keepdim=True)).view(B * G)
                active_seq_mask = active_groups.unsqueeze(1).expand(B, G).reshape(B * G)
                sel_full = gen_ids[active_seq_mask]
                sel_resp_mask = resp_mask[active_seq_mask]
                sel_adv = adv_flat[active_seq_mask]
                sel_attn = torch.cat([
                    enc["attention_mask"].repeat_interleave(G, dim=0)[active_seq_mask],
                    sel_resp_mask.long(),
                ], dim=1)
                sel_resp_ids = sel_full[:, p_len:]

                with model.disable_adapter(), torch.no_grad():
                    with torch.amp.autocast("cuda", dtype=dtype, enabled=(device == "cuda")):
                        ref_logits = model(input_ids=sel_full, attention_mask=sel_attn, use_cache=False).logits
                        ref_lp = gather_response_logprobs(ref_logits[:, p_len - 1: -1, :], sel_resp_ids)
                    del ref_logits

                model.train()
                with torch.amp.autocast("cuda", dtype=dtype, enabled=(device == "cuda")):
                    pol_logits = model(input_ids=sel_full, attention_mask=sel_attn, use_cache=False).logits
                    pol_lp = gather_response_logprobs(pol_logits[:, p_len - 1: -1, :], sel_resp_ids)
                del pol_logits

                ratio = torch.exp(pol_lp - pol_lp.detach())
                per_tok_kl = (torch.exp(ref_lp - pol_lp) - (ref_lp - pol_lp) - 1.0).clamp(min=0.0, max=20.0)
                per_tok_loss = -sel_adv.unsqueeze(1) * ratio + args.kl_beta * per_tok_kl
                m_f = sel_resp_mask.float()
                seq_loss = (per_tok_loss * m_f).sum(dim=1) / m_f.sum(dim=1).clamp(min=1.0)
                loss = seq_loss.mean() / args.grad_accum
                loss.backward()
                running_kl.append(float(((per_tok_kl * m_f).sum() / m_f.sum().clamp(min=1.0)).item()))
                valid_micro += 1

            accum_counter += 1
            is_last = st + args.micro_batch_prompts >= len(idxs)
            if accum_counter >= args.grad_accum or is_last:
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
                    global_step += 1

                    if global_step % 10 == 0:
                        mr = sum(running_r[-10:]) / max(1, len(running_r[-10:]))
                        mk = sum(running_kl[-10:]) / max(1, len(running_kl[-10:]))
                        ms = sum(running_skip[-10:]) / max(1, len(running_skip[-10:]))
                        print(
                            f"  [Q2-GRPOv2 Step {global_step}/{total_opt_steps}] "
                            f"reward={mr:.4f} kl={mk:.4f} skip={ms:.2f} ({time.time() - t0:.1f}s)",
                            flush=True,
                        )
                    if args.eval_steps > 0 and global_step % args.eval_steps == 0:
                        vm = evaluate_val()
                        history.append({"step": global_step, **vm})
                        tag = ""
                        if vm["val_reward"] > best_score:
                            best_score = vm["val_reward"]
                            best_step = global_step
                            if os.path.isdir(ckpt_dir):
                                shutil.rmtree(ckpt_dir)
                            model.save_pretrained(ckpt_dir)
                            tag = " *BEST*"
                        print(
                            f"  [Eval @ step {global_step}] reward={vm['val_reward']:.4f} "
                            f"true_none={vm['val_true_none_acc']:.4f} false_none={vm['val_false_none_rate']:.4f}{tag}",
                            flush=True,
                        )
                accum_counter = valid_micro = 0

    vm = evaluate_val()
    history.append({"step": global_step, **vm})
    if vm["val_reward"] > best_score:
        best_score = vm["val_reward"]
        best_step = global_step
        if os.path.isdir(ckpt_dir):
            shutil.rmtree(ckpt_dir)
        model.save_pretrained(ckpt_dir)
        print(f"  [Eval @ final step {global_step}] reward={vm['val_reward']:.4f} *BEST*", flush=True)

    # Free verifier & training model before merging + soups
    del model, base_model, optimizer, scheduler, verifier
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print(f"[Q2-GRPOv2] Merging best checkpoint (step={best_step}, reward={best_score:.4f})...", flush=True)
    merge_base = AutoModelForCausalLM.from_pretrained(args.q2_sft_model_dir, torch_dtype=dtype)
    peft_best = PeftModel.from_pretrained(merge_base, ckpt_dir)
    merged = peft_best.merge_and_unload()
    if os.path.isdir(merged_dir):
        shutil.rmtree(merged_dir)
    os.makedirs(merged_dir, exist_ok=True)
    merged.save_pretrained(merged_dir, safe_serialization=True)
    tokenizer.save_pretrained(merged_dir)
    base_cond_cfg = fetch_base_qwen_config()
    finalize_qwen_model_dir(merged_dir, base_cond_cfg, ref_dir=merged_dir)

    del merge_base, peft_best, merged
    gc.collect()

    # Build WiSE-FT soups against SFT v2 and against old production GRPO 9d173705
    soup_paths: Dict[str, str] = {}
    sft_soup_dir = os.path.join(args.out_dir, "soup_q2_grpo07_sft03")
    build_wise_ft_soup(merged_dir, args.q2_sft_model_dir, None, sft_soup_dir, 0.70, base_cond_cfg)
    soup_paths["soup_q2_grpo07_sft03"] = sft_soup_dir

    for alpha in (0.7, 0.5):
        tag = f"soup_q2_v2_{int(round(alpha * 10)):02d}_old_{int(round((1.0 - alpha) * 10)):02d}"
        sdir = os.path.join(args.out_dir, tag)
        build_wise_ft_soup(merged_dir, BASE_Q2_REPO, GRPO_Q2_REV, sdir, alpha, base_cond_cfg)
        soup_paths[tag] = sdir

    summary = {
        "q2_sft_model_dir": args.q2_sft_model_dir,
        "train_count": len(train_rows),
        "val_count": len(val_rows),
        "best_step": best_step,
        "best_val_reward": round(best_score, 4),
        "history": history,
        "merged_dir": merged_dir,
        "soup_paths": soup_paths,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    with open(os.path.join(args.out_dir, "q2_v2_grpo_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"[Done] Saved Q2 v2 GRPO & Soups to {args.out_dir} ({summary['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
