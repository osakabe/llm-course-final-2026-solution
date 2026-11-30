#!/usr/bin/env python3
"""
Phase 13 Pilot 13B (P2-B, ~12-15 min on G4):
Medium-scale pilot fine-tuning of `BAAI/bge-reranker-v2-m3` (`953dc6f6` — currently
un-fine-tuned in production!) using the Phase 2a false-negative-cleaned dataset
(`p2_reranker_train.jsonl`, stratified 8,000 groups) + Listwise InfoNCE + MarginMSE.

Evaluates BOTH:
  1. Held-out Reranker Val (`p2_reranker_val.jsonl`, 1,000 groups): Base BGE vs FT-BGE (`val_top1_acc`, `val_mrr`)
  2. Stratified 450-Item Retrieval Benchmark (Base BGE vs FT-BGE paired with `FT-Ruri` + `LTR_v3`):
     Measures Pass-1/Pass-2 Reranker Recall & `LTR_v3` Top-5/7 (`AxA`, `AxB`, `bridge_strict`)!

Zero T4 latency overhead (`+0s`) if FT-BGE wins!

Compliance (Rule 6.2): Never prints or logs raw QA text, titles, or chunk contents.
"""

import argparse
from collections import defaultdict
import gc
import json
import math
import os
import pickle
import random
import shutil
import sys
import time
import warnings
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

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

from pilot_step13a_retrieval_450 import (  # noqa: E402
    W_RRF_3,
    build_config_node_and_pair_inputs,
    compute_recall_metrics,
    sample_stratified_450,
)
from prepare_answerer_v2_step6 import _resolve_ruri_reranker_spec  # noqa: E402
from prepare_answerer_v3_step8 import Q2_BEST_REV, Q2_REPO, _apply_chat, resolve_existing_path  # noqa: E402
from prepare_answerer_v4_step10 import score_and_select_ltr_v3_bundle  # noqa: E402
from step9b_extract_pair_features import (  # noqa: E402
    ShardedMmapEmbeddings,
    ensure_local_rag_data_with_qwen,
    load_jsonl_items,
)
from train_p2_reranker import (  # noqa: E402
    RerankerGroupDataset,
    collate_reranker_groups,
    compute_compound_loss,
    evaluate_validation,
    load_groups,
)

BASE_BGE_ID = "BAAI/bge-reranker-v2-m3"
BASE_BGE_REV = "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e"


def sample_stratified_reranker_groups(
    rows: Sequence[Dict[str, Any]],
    max_groups: int = 8000,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Sample balanced multi-hop + comparison + 1-hop groups prioritizing bridge_strict/normal."""
    if max_groups <= 0 or len(rows) <= max_groups:
        return list(rows)
    rng = random.Random(seed)
    by_qt: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_qt[str(r.get("q_type", "unknown"))].append(r)
    for lst in by_qt.values():
        rng.shuffle(lst)

    quotas = {
        "bridge_strict": int(max_groups * 0.25),
        "bridge_normal": int(max_groups * 0.35),
        "comparison_cross_date": int(max_groups * 0.16),
        "comparison_same_pred": int(max_groups * 0.12),
        "single_hop": int(max_groups * 0.12),
    }
    chosen: List[Dict[str, Any]] = []
    used: Set[int] = set()
    leftover: List[Dict[str, Any]] = []
    for qt, lst in by_qt.items():
        cap = quotas.get(qt, max_groups // max(1, len(by_qt)))
        chosen.extend(lst[:cap])
        leftover.extend(lst[cap:])
    if len(chosen) < max_groups and leftover:
        rng.shuffle(leftover)
        chosen.extend(leftover[: max_groups - len(chosen)])
    rng.shuffle(chosen)
    return chosen[:max_groups]


def run_self_test() -> None:
    import torch

    rows = [{"task_id": f"t{i}", "q_type": qt, "query": "Q", "pos_text": "P", "negatives": [{"text": "N", "teacher_z": -1.0}]}
            for qt in ("bridge_strict", "bridge_normal", "single_hop") for i in range(40)]
    samp = sample_stratified_reranker_groups(rows, max_groups=60, seed=42)
    assert len(samp) == 60
    logits = torch.tensor([[2.0], [0.1], [-1.0], [1.5], [0.5], [-0.5]], dtype=torch.float32, requires_grad=True)
    vmask = torch.ones((2, 3), dtype=torch.bool)
    tz = torch.tensor([[2.0, 0.0, -1.5], [1.0, 0.2, -1.0]], dtype=torch.float32)
    loss, nce, mse = compute_compound_loss(logits, vmask, tz, 2, 3)
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(nce) and torch.isfinite(mse)
    print("PILOT_STEP13B_FT_BGE_RERANKER_SELF_TEST_PASSED", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 13 Pilot 13B: Fine-Tune BGE-reranker-v2-m3 (8k Pilot)")
    parser.add_argument(
        "--train_file",
        default="/content/drive/MyDrive/llm2026-final/Productions20261118/Phase2_Retrieval_LTR/Phase2a_train_p2_reranker/p2_reranker_data/p2_reranker_train.jsonl",
    )
    parser.add_argument(
        "--val_file",
        default="/content/drive/MyDrive/llm2026-final/Productions20261118/Phase2_Retrieval_LTR/Phase2a_train_p2_reranker/p2_reranker_data/p2_reranker_val.jsonl",
    )
    parser.add_argument("--out_dir", default="/content/drive/MyDrive/llm2026-final/Productions20261118/Phase7_Next_Steps/pilot_step13b_bge_out")
    parser.add_argument("--max_train_groups", type=int, default=8000)
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--grad_accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1.5e-5)
    parser.add_argument("--max_length", type=int, default=512)
    parser.add_argument("--max_negatives", type=int, default=11)
    parser.add_argument("--eval_steps", type=int, default=125)
    parser.add_argument("--local_data", default="/content/rag_data")
    parser.add_argument("--eval_b", default="/content/drive/MyDrive/llm2026-final/Productions20261118/Phase4_train_p3_q2_grpo/Phase4_train_p3_q2_grpo/rag_eval_1200.jsonl")
    parser.add_argument("--eval_nat", default="")
    parser.add_argument("--ltr_v3_bundle", default="/content/drive/MyDrive/llm2026-final/Productions20261118/Phase7_Next_Steps/step9_ltr_v3_full_out/ltr_v3_bundle.pkl")
    parser.add_argument("--p2_ruri_dir", default="/content/drive/MyDrive/llm2026-final/Productions20261118/Phase3_train_answerer_model/Phase3_train_p1_answerer/p2_reranker_model/best_ruri_reranker")
    parser.add_argument("--skip_450_eval", action="store_true")
    parser.add_argument("--download_if_missing", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--self_test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        run_self_test()
        return

    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_cosine_schedule_with_warmup

    t0 = time.time()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)
    best_bge_dir = os.path.join(args.out_dir, "best_ft_bge_reranker")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if use_bf16 else (torch.float16 if torch.cuda.is_available() else torch.float32)

    print(f"[Pilot13B] Loading train/val reranker groups (cap={args.max_train_groups:,})...", flush=True)
    train_rows = sample_stratified_reranker_groups(load_groups(args.train_file), args.max_train_groups, seed=args.seed)
    val_rows = load_groups(args.val_file)
    print(f"[Pilot13B] Groups: train={len(train_rows):,}, val={len(val_rows):,}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(BASE_BGE_ID, revision=BASE_BGE_REV)
    try:
        model = AutoModelForSequenceClassification.from_pretrained(
            BASE_BGE_ID, revision=BASE_BGE_REV, torch_dtype=dtype, attn_implementation="sdpa",
        ).to(device)
    except Exception:
        model = AutoModelForSequenceClassification.from_pretrained(
            BASE_BGE_ID, revision=BASE_BGE_REV, torch_dtype=dtype,
        ).to(device)

    init_val = evaluate_validation(
        model, val_rows, tokenizer, device,
        batch_size=args.batch_size, max_length=args.max_length, max_negatives=args.max_negatives,
        temperature=1.0, alpha_mse=0.5, teacher_scale=2.0,
    )
    print(f"[Pilot13B Init Val (Base BGE)] {init_val}", flush=True)

    train_ds = RerankerGroupDataset(train_rows, max_negatives=args.max_negatives, is_train=True)
    steps_per_ep = math.ceil(len(train_ds) / args.batch_size)
    total_micro = int(math.ceil(steps_per_ep * args.epochs))
    total_opt = max(1, total_micro // args.grad_accum)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    scheduler = get_cosine_schedule_with_warmup(optimizer, max(5, int(0.1 * total_opt)), total_opt)

    best_score = (init_val["val_top1_acc"], init_val["val_mrr"], -init_val["val_loss"])
    best_metrics = {"step": 0, **init_val}
    if os.path.isdir(best_bge_dir):
        shutil.rmtree(best_bge_dir)
    model.save_pretrained(best_bge_dir)
    tokenizer.save_pretrained(best_bge_dir)
    history = [{"step": 0, **init_val}]

    model.train()
    optimizer.zero_grad(set_to_none=True)
    g_micro, g_step = 0, 0
    run_l = 0.0
    run_n = 0
    indices = list(range(len(train_ds)))
    while g_micro < total_micro:
        random.shuffle(indices)
        for s in range(0, len(indices), args.batch_size):
            if g_micro >= total_micro:
                break
            b_items = [train_ds[i] for i in indices[s : s + args.batch_size]]
            col = collate_reranker_groups(b_items, tokenizer, max_length=args.max_length, max_negatives=args.max_negatives)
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
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                g_step += 1
                if g_step % 25 == 0:
                    print(f"  [FT-BGE Step {g_step}/{total_opt}] loss={run_l / max(1, run_n):.4f} ({time.time() - t0:.1f}s)", flush=True)
                    run_l, run_n = 0.0, 0
                if args.eval_steps > 0 and (g_step % args.eval_steps == 0 or g_micro >= total_micro):
                    vm = evaluate_validation(
                        model, val_rows, tokenizer, device,
                        batch_size=args.batch_size, max_length=args.max_length, max_negatives=args.max_negatives,
                        temperature=1.0, alpha_mse=0.5, teacher_scale=2.0,
                    )
                    row = {"step": g_step, **vm}
                    history.append(row)
                    sc = (vm["val_top1_acc"], vm["val_mrr"], -vm["val_loss"])
                    tag = ""
                    if sc > best_score:
                        best_score = sc
                        best_metrics = row
                        shutil.rmtree(best_bge_dir, ignore_errors=True)
                        model.save_pretrained(best_bge_dir)
                        tokenizer.save_pretrained(best_bge_dir)
                        tag = " *BEST*"
                    print(f"  [Eval @ step {g_step}] {vm}{tag}", flush=True)

    del model, tokenizer, optimizer, scheduler
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    eval_450: Dict[str, Any] = {}
    if not args.skip_450_eval:
        print("\n[Pilot13B] Running Base BGE vs FT-BGE Retrieval Evaluation on Stratified 450 Items...", flush=True)
        ensure_local_rag_data_with_qwen(args.local_data, download_if_missing=args.download_if_missing)
        eval_nat_path = args.eval_nat or resolve_existing_path([
            "/content/drive/MyDrive/llm2026-final/Productions20261118/Phase7_Next_Steps/features_natural_core/natural_qa_matched_v1/eval_natural_core.jsonl",
            "/content/drive/MyDrive/llm2026-final/Productions20261118/Phase7_Next_Steps/natural_qa_matched_v1/eval_natural_core.jsonl",
        ])
        eval_a, eval_b = sample_stratified_450(load_jsonl_items(eval_nat_path), load_jsonl_items(args.eval_b), seed=args.seed)
        all_items = eval_b + eval_a

        from benchmark_rag_retrieval import BM25Searcher, ChunkStore, EMBED_CONFIGS, EMB_INDICES, RERANKER_CONFIGS, Encoder, free_gpu, search_dense_index
        from prepare_p1_answerer_data import _sudachi_tok, run_bm25_gpu_batch, score_reranker_pairs_gpu_fast, zscore_scores
        from prepare_phase2b_q2_sft_data import format_q2_sft_prompt
        from prepare_q2_v2_step7 import clean_q2_candidate, select_p1_top4_prompt_chunks, weighted_rrf_fuse
        from transformers import AutoTokenizer
        from vllm import LLM, SamplingParams

        with open(args.ltr_v3_bundle, "rb") as f:
            ltr_bundle = pickle.load(f)

        q1_list = list(dict.fromkeys(x["question"] for x in all_items))
        bm25 = BM25Searcher(os.path.join(args.local_data, "index", "bm25-sudachi-c"))
        p1_bm25 = run_bm25_gpu_batch(bm25, q1_list, k=150, batch_size=512)
        del bm25
        free_gpu()
        p1_dense = {
            dname: search_dense_index(
                os.path.join(args.local_data, "index", EMB_INDICES[dname]), EMBED_CONFIGS[dname],
                q1_list, top_k=150, embed_bs=256, name=f"p13b_p1_{dname}",
            )
            for dname in ("ruri", "bge", "qwen")
        }

        p1_rrf, p1_rm, p1_100 = {}, {}, {}
        need_cids: Set[int] = set()
        for it in all_items:
            qid, q1 = it["q_id"], it["question"]
            per3 = {"bm25": p1_bm25.get(q1, []), "ruri": p1_dense["ruri"].get(q1, []), "bge": p1_dense["bge"].get(q1, [])}
            p1_rm[qid] = {r: {int(c): rk for rk, (c, _) in enumerate(lst, 1)} for r, lst in per3.items()}
            fused = weighted_rrf_fuse(per3, W_RRF_3, k=60)
            p1_rrf[qid] = fused
            p1_100[qid] = [c for c, _ in fused[:100]]
            need_cids.update(p1_100[qid])

        store = ChunkStore(os.path.join(args.local_data, "data", "chunks"), os.path.join(args.local_data, "index"))
        chunk_map = {int(c["chunk_id"]): c for c in store.get_chunks(sorted(need_cids))}

        p1_meta, p1_qs, p1_ps = [], [], []
        for it in all_items:
            qid, q1 = it["q_id"], it["question"]
            for c in p1_100[qid]:
                co = chunk_map.get(c)
                if co:
                    p1_meta.append((qid, c))
                    p1_qs.append(q1)
                    p1_ps.append(f"{co['title']}\n{co['text']}")

        ruri_spec = _resolve_ruri_reranker_spec(RERANKER_CONFIGS["ruri"], args.p2_ruri_dir)
        base_bge_spec = dict(RERANKER_CONFIGS["bge"])
        ft_bge_spec = {"model": best_bge_dir, "revision": None, "max_length": 512, "batch_size": 128}

        p1_ruri_l = score_reranker_pairs_gpu_fast(ruri_spec, p1_qs, p1_ps, batch_size=1024, num_workers=4, label="13B-P1:Ruri")
        p1_base_bge_l = score_reranker_pairs_gpu_fast(base_bge_spec, p1_qs, p1_ps, batch_size=1024, num_workers=4, label="13B-P1:BaseBGE")
        p1_ft_bge_l = score_reranker_pairs_gpu_fast(ft_bge_spec, p1_qs, p1_ps, batch_size=1024, num_workers=4, label="13B-P1:FTBGE")
        free_gpu()

        p1_rr_raw, p1_bg_base, p1_bg_ft = defaultdict(dict), defaultdict(dict), defaultdict(dict)
        for (qid, cid), sr, sb0, sb1 in zip(p1_meta, p1_ruri_l, p1_base_bge_l, p1_ft_bge_l):
            p1_rr_raw[qid][cid], p1_bg_base[qid][cid], p1_bg_ft[qid][cid] = float(sr), float(sb0), float(sb1)

        # Generate Q2 under Base BGE vs FT-BGE Pass-1 ordering
        tok_q2 = AutoTokenizer.from_pretrained(Q2_REPO, revision=Q2_BEST_REV)
        llm_q2 = LLM(
            model=Q2_REPO, revision=Q2_BEST_REV, dtype="bfloat16", max_model_len=2048,
            gpu_memory_utilization=0.45, enforce_eager=True, limit_mm_per_prompt={"image": 0, "video": 0}, seed=args.seed,
        )

        def _get_q2_for_bge(bg_dict: Dict[str, Dict[int, float]]) -> Dict[str, str]:
            prompts = []
            for it in all_items:
                qid = it["q_id"]
                rz = zscore_scores(p1_rr_raw[qid])
                bz = zscore_scores(bg_dict[qid])
                rb = {c: 0.55 * rz.get(c, 0.0) + 0.45 * bz.get(c, 0.0) for c in rz}
                rk = [c for c, _ in sorted(rb.items(), key=lambda kv: (-kv[1], kv[0]))]
                prompts.append(format_q2_sft_prompt(it["question"], select_p1_top4_prompt_chunks(rk, chunk_map, 2, 4)))
            up = list(dict.fromkeys(prompts))
            outs = llm_q2.generate([_apply_chat(tok_q2, p) for p in up], SamplingParams(temperature=0.0, max_tokens=48), use_tqdm=False)
            mp = {p: o.outputs[0].text for p, o in zip(up, outs)}
            return {it["q_id"]: (clean_q2_candidate(mp[p], it["question"]) or "NONE") for it, p in zip(all_items, prompts)}

        q2_base = _get_q2_for_bge(p1_bg_base)
        q2_ft = _get_q2_for_bge(p1_bg_ft)
        try:
            from vllm.distributed.parallel_state import destroy_distributed_environment, destroy_model_parallel
            destroy_model_parallel()
            destroy_distributed_environment()
        except Exception:
            pass
        del llm_q2
        free_gpu()

        u_q2 = list(dict.fromkeys(q for q in (list(q2_base.values()) + list(q2_ft.values())) if q != "NONE"))
        bm25 = BM25Searcher(os.path.join(args.local_data, "index", "bm25-sudachi-c"))
        p2_bm25 = run_bm25_gpu_batch(bm25, u_q2, k=80, batch_size=512)
        del bm25
        free_gpu()
        p2_dense = {
            dname: search_dense_index(
                os.path.join(args.local_data, "index", EMB_INDICES[dname]), EMBED_CONFIGS[dname],
                u_q2, top_k=80, embed_bs=256, name=f"p13b_p2_{dname}",
            )
            for dname in ("ruri", "bge", "qwen")
        }
        p2_rrf, p2_rm, p2_cids = {}, {}, {}
        extra_c: Set[int] = set()
        for q in u_q2:
            per3 = {"bm25": p2_bm25.get(q, []), "ruri": p2_dense["ruri"].get(q, []), "bge": p2_dense["bge"].get(q, [])}
            p2_rm[q] = {r: {int(c): rk for rk, (c, _) in enumerate(lst, 1)} for r, lst in per3.items()}
            fused = weighted_rrf_fuse(per3, W_RRF_3, k=60)[:80]
            p2_rrf[q] = fused
            p2_cids[q] = [c for c, _ in fused]
            extra_c.update(c for c in p2_cids[q] if c not in chunk_map)
        if extra_c:
            for co in store.get_chunks(sorted(extra_c)):
                chunk_map[int(co["chunk_id"])] = co
        store.close()

        p2_meta, p2_qs, p2_ps = [], [], []
        for q in u_q2:
            for c in p2_cids[q]:
                co = chunk_map.get(c)
                if co:
                    p2_meta.append((q, c))
                    p2_qs.append(q)
                    p2_ps.append(f"{co['title']}\n{co['text']}")
        p2_ruri_l = score_reranker_pairs_gpu_fast(ruri_spec, p2_qs, p2_ps, batch_size=1024, num_workers=4, label="13B-P2:Ruri")
        p2_base_bge_l = score_reranker_pairs_gpu_fast(base_bge_spec, p2_qs, p2_ps, batch_size=1024, num_workers=4, label="13B-P2:BaseBGE")
        p2_ft_bge_l = score_reranker_pairs_gpu_fast(ft_bge_spec, p2_qs, p2_ps, batch_size=1024, num_workers=4, label="13B-P2:FTBGE")
        free_gpu()

        p2_rr_raw, p2_bg_base, p2_bg_ft = defaultdict(dict), defaultdict(dict), defaultdict(dict)
        for (q, cid), sr, sb0, sb1 in zip(p2_meta, p2_ruri_l, p2_base_bge_l, p2_ft_bge_l):
            p2_rr_raw[q][cid], p2_bg_base[q][cid], p2_bg_ft[q][cid] = float(sr), float(sb0), float(sb1)

        all_qs_enc = list(dict.fromkeys(q1_list + u_q2))
        q_idx_map = {q: i for i, q in enumerate(all_qs_enc)}
        q_embs = {}
        doc_mmaps = {}
        for dname in ("ruri", "bge", "qwen"):
            enc = Encoder(EMBED_CONFIGS[dname])
            q_embs[dname] = enc.encode(all_qs_enc, batch_size=128)
            del enc
            free_gpu()
            doc_mmaps[dname] = ShardedMmapEmbeddings(os.path.join(args.local_data, "index", EMB_INDICES[dname]))

        tok_cache, ct_cache = {}, {}
        q1_by_qid = {it["q_id"]: it["question"] for it in all_items}
        ruri_pair_spec = {**ruri_spec, "max_length": 768}

        for tag, q2_map, p1_bg_src, p2_bg_src in (
            ("Base_BGE_P1_100", q2_base, p1_bg_base, p2_bg_base),
            ("FT_BGE_8k_P1_100", q2_ft, p1_bg_ft, p2_bg_ft),
        ):
            q2_list_map = {qid: ([q] if q != "NONE" else []) for qid, q in q2_map.items()}
            p2_cand_map = {qid: (p2_cids.get(q, []) if q != "NONE" else []) for qid, q in q2_map.items()}
            p2_rrf_map = {qid: (dict(p2_rrf.get(q, [])) if q != "NONE" else {}) for qid, q in q2_map.items()}
            p2_rm_map = {qid: (p2_rm.get(q, {}) if q != "NONE" else {}) for qid, q in q2_map.items()}
            rbq, pbq, ce_reqs = build_config_node_and_pair_inputs(
                all_items, p1_100, p1_rrf, p1_rm, q2_list_map, p2_cand_map, p2_rrf_map, p2_rm_map,
                p1_rr_raw, p1_bg_src, p2_rr_raw, p2_bg_src, chunk_map, tok_cache, ct_cache,
                q_embs, q_idx_map, doc_mmaps, _sudachi_tok, ruri_weight=0.55, pair_ce_top_m=24,
            )
            ce_sc = score_reranker_pairs_gpu_fast(
                ruri_pair_spec, [q1_by_qid[x[0]] for x in ce_reqs], [x[3] for x in ce_reqs],
                batch_size=512, num_workers=4, label=f"13B-PairCE:{tag}",
            ) if ce_reqs else []
            free_gpu()
            ce_lk = {(x[0], x[1], x[2]): float(s) for x, s in zip(ce_reqs, ce_sc)}
            for qid, plist in pbq.items():
                r_raw = p1_rr_raw.get(qid, {})
                q2v = q2_map[qid]
                r2_raw = p2_rr_raw.get(q2v, {}) if q2v != "NONE" else {}
                for prec in plist:
                    c1, c2 = prec["c1"], prec["c2"]
                    sc = ce_lk.get((qid, c1, c2))
                    best_s = max(float(r_raw.get(c1, -8.0)), float(r_raw.get(c2, -8.0)), float(r2_raw.get(c2, -8.0)))
                    prec["pair_ce_score"] = sc if sc is not None else max(float(r_raw.get(c1, -8.0)), float(r2_raw.get(c2, -8.0)))
                    prec["pair_ce_delta"] = (sc - best_s) if sc is not None else 0.0

            sel_map = score_and_select_ltr_v3_bundle(ltr_bundle, rbq, pbq)
            pool_map = {it["q_id"]: set(p1_100[it["q_id"]]) | set(p2_cand_map[it["q_id"]]) for it in all_items}
            eval_450[tag] = compute_recall_metrics(all_items, pool_map, sel_map)
            rec = eval_450[tag]
            print(
                f"  [{tag:18s}] AxA sel={rec['axis_a']['sel_both']:.4f} | "
                f"AxB sel={rec['axis_b']['sel_both']:.4f} (prim={rec['axis_b']['sel_prim']:.4f}) | "
                f"bs sel={rec['bridge_strict']['sel_both']:.4f} | bn sel={rec['bridge_normal']['sel_both']:.4f}",
                flush=True,
            )

    summary = {
        "init_val": init_val,
        "best_val": best_metrics,
        "history": history,
        "best_bge_dir": best_bge_dir,
        "eval_450": eval_450,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    out_json = os.path.join(args.out_dir, "pilot_step13b_bge_summary.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"\n[Done] Pilot 13B complete ({time.time() - t0:.1f}s) -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
