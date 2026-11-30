#!/usr/bin/env python3
"""
Phase 13 Pilot 13C (P2-C, ~12-15 min on G4):
Tests two high-leverage Pair & Selection hypotheses:
  1. Part A (Zero-Train, ~2 min on 450 items):
     `Qwen3.5-0.8B` Listwise Top-10 -> Top-5/7 Selector in retrieval `[step5.1]`
     (explicitly permitted in Rule Q&A #29-2; freed before `[step7.2]`):
     Predicts `{"primary_cid": int, "supporting_cids": [int, ...]}` from `LTR_v3` Top-10,
     reorders K=5/7 without changing `[step7.2]`, and checks E2E `Dual_Joint` delta!
  2. Part B (6,000-Group Pilot, ~10 min):
     Dedicated Ordered `Ruri-Pair-Primary-CE` (`max_length=768`), initialized from
     `FT-Ruri-Reranker` (`best_ruri_reranker`), trained on `(Q1, [Bridge] + 関連資料: [Primary])`
     vs order-flipped `(Primary, Bridge)` + BM25/same-article sibling distractors!
     Measures Pair+Primary Top-1 accuracy on 400 title-disjoint val groups AND Pair-CE impact.

Compliance (Rule 6.2): Never prints or logs raw QA text, titles, or chunk contents.
"""

import os

os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")

import argparse
from collections import defaultdict
import gc
import json
import math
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

from eval_answerer_v2_dual_axis import generate_answerer_outputs_v2, score_axis_predictions  # noqa: E402
from pilot_step12a_zero_train_prompt_and_slot import summarize_dual_metrics  # noqa: E402
from pilot_step13a_retrieval_450 import sample_stratified_450  # noqa: E402
from prepare_answerer_v2_step6 import _resolve_ruri_reranker_spec, extract_eval_titles, format_answer_prompt  # noqa: E402
from prepare_answerer_v3_step8 import _apply_chat, resolve_existing_path  # noqa: E402
from prepare_natural_qa_corpus_match import clean_title  # noqa: E402
from step9b_extract_pair_features import ensure_local_rag_data_with_qwen, load_jsonl_items, pack_pair_ce_passage  # noqa: E402
from train_lean_ltr_v2 import build_phase5_30_features, z_norm_arr  # noqa: E402
from train_ltr_v3_step9 import (  # noqa: E402
    BASE_DROP_FEATURES,
    aggregate_pair_to_node_features,
    build_extended_node_matrix,
    build_pair_matrix,
    predict_lr_lgb,
    surgical_slot_select,
)
from train_p2_reranker import RerankerGroupDataset, collate_reranker_groups, compute_compound_loss, evaluate_validation  # noqa: E402


LISTWISE_PROMPT_HDR = (
    "以下の質問に答えるため、最も重要な直接根拠チャンク(primary_cid)を1つ、さらに補助根拠や有力候補(supporting_cids)を最大4つ選び、"
    "JSONで返してください。\n形式: {\"primary_cid\":整数,\"supporting_cids\":[整数,...]}\n\n"
)


def format_listwise_selector_prompt(question: str, cand_chunks: Sequence[Dict[str, Any]], max_chars: int = 230) -> str:
    lines = [
        f"[cid={int(c['chunk_id'])}] {(c.get('title') or '').strip()}\n{(c.get('text') or '').strip()[:max_chars]}"
        for c in cand_chunks
    ]
    return LISTWISE_PROMPT_HDR + "候補:\n" + "\n\n".join(lines) + f"\n\n質問: {question}"


def apply_listwise_selection(
    top10_cids: Sequence[int],
    raw_json: str,
    target_k: int,
) -> List[int]:
    """Reorder Top-10 candidates promoting LLM-selected primary + supporting chunks, truncated to target_k."""
    cands = [int(c) for c in top10_cids]
    cand_set = set(cands)
    picked: List[int] = []
    try:
        obj = json.loads((raw_json or "").strip())
        pc = obj.get("primary_cid")
        if pc is not None and int(pc) in cand_set:
            picked.append(int(pc))
        for sc in obj.get("supporting_cids") or []:
            isc = int(sc)
            if isc in cand_set and isc not in picked:
                picked.append(isc)
    except Exception:
        pass
    for c in cands:
        if c not in picked:
            picked.append(c)
    return picked[:target_k]


def build_ordered_pair_groups(
    train_pool_path: str,
    forbidden_titles: Set[str],
    local_data: str,
    max_train_groups: int = 6000,
    val_groups: int = 400,
    seed: int = 42,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    """Build ordered (Bridge -> Primary) vs flipped/distractor groups with zero eval title overlap."""
    from benchmark_rag_retrieval import BM25Searcher, ChunkStore, free_gpu
    from prepare_p1_answerer_data import _sudachi_tok, run_bm25_gpu_batch

    rng = random.Random(seed)
    pool_raw = load_jsonl_items(train_pool_path)
    rng.shuffle(pool_raw)

    cands_2h: List[Dict[str, Any]] = []
    need_cids: Set[int] = set()
    for it in pool_raw:
        supp = [int(c) for c in it.get("supporting_chunk_ids", [])]
        prim = it.get("primary_chunk_id")
        ts = {clean_title(t) for t in it.get("supporting_titles", []) if t}
        if len(supp) != 2 or prim is None or int(prim) not in supp:
            continue
        if ts & forbidden_titles:
            continue
        cands_2h.append(it)
        need_cids.update(supp)
        need_cids.update(c for c in (int(prim) - 1, int(prim) + 1) if c >= 0)
        if len(cands_2h) >= max_train_groups + val_groups + 800:
            break

    # Retrieve BM25 hard negatives per question
    qs = list(dict.fromkeys(it["question"] for it in cands_2h))
    bm = BM25Searcher(os.path.join(local_data, "index", "bm25-sudachi-c"))
    bm_res = run_bm25_gpu_batch(bm, qs, k=20, batch_size=512)
    del bm
    free_gpu()
    for it in cands_2h:
        for cid, _ in bm_res.get(it["question"], []):
            need_cids.add(int(cid))

    store = ChunkStore(os.path.join(local_data, "data", "chunks"), os.path.join(local_data, "index"))
    cmap = {int(c["chunk_id"]): c for c in store.get_chunks(sorted(need_cids))}
    store.close()

    groups: List[Dict[str, Any]] = []
    for it in cands_2h:
        supp = [int(c) for c in it["supporting_chunk_ids"]]
        c_prim = int(it["primary_chunk_id"])
        c_bridge = supp[0] if supp[1] == c_prim else supp[1]
        if c_bridge not in cmap or c_prim not in cmap:
            continue
        t_prim = clean_title(cmap[c_prim].get("title", ""))
        t_br = clean_title(cmap[c_bridge].get("title", ""))
        if not t_prim or not t_br or t_prim in forbidden_titles or t_br in forbidden_titles:
            continue

        q1 = it["question"]
        q1_toks = {t for t in _sudachi_tok(q1) if len(t) >= 2}
        t_br_toks = {t for t in _sudachi_tok(cmap[c_bridge].get("text", "")) if len(t) >= 2}
        t_pr_toks = {t for t in _sudachi_tok(cmap[c_prim].get("text", "")) if len(t) >= 2}
        bridge_toks = (t_br_toks & t_pr_toks) - q1_toks

        pos_psg = pack_pair_ce_passage(cmap[c_bridge], cmap[c_prim], bridge_toks)
        negs: List[Dict[str, Any]] = []
        # Hard negative 1: Order-reversed (Primary -> Bridge) so model learns exact Primary slot!
        negs.append({"text": pack_pair_ce_passage(cmap[c_prim], cmap[c_bridge], bridge_toks), "teacher_z": 0.6})

        # Same-article sibling distractors around c_prim
        for sib in (c_prim - 1, c_prim + 1):
            if sib in cmap and sib != c_prim and sib != c_bridge and clean_title(cmap[sib].get("title", "")) == t_prim:
                negs.append({"text": pack_pair_ce_passage(cmap[c_bridge], cmap[sib], bridge_toks), "teacher_z": -1.5})

        # BM25 non-supporting negatives
        bm_negs = [int(c) for c, _ in bm_res.get(q1, []) if int(c) not in (c_prim, c_bridge) and int(c) in cmap]
        for dn in bm_negs[:5]:
            if len(negs) >= 8:
                break
            negs.append({"text": pack_pair_ce_passage(cmap[c_bridge], cmap[dn], bridge_toks), "teacher_z": -2.2})
            if len(negs) < 8:
                negs.append({"text": pack_pair_ce_passage(cmap[dn], cmap[c_prim], bridge_toks), "teacher_z": -1.8})

        if len(negs) < 3:
            continue
        groups.append({
            "q_id": it["q_id"],
            "q_type": it.get("q_type", "bridge_normal"),
            "supporting_titles": [t_br, t_prim],
            "query": q1,
            "pos_text": pos_psg,
            "pos_teacher_z": 3.0,
            "negatives": negs[:8],
        })

    # Title-disjoint train / val split
    rng.shuffle(groups)
    val_out, tr_out = [], []
    val_titles: Set[str] = set()
    for g in groups:
        ts = set(g["supporting_titles"])
        if len(val_out) < val_groups and not (ts & val_titles):
            val_out.append(g)
            val_titles.update(ts)
    for g in groups:
        if len(tr_out) >= max_train_groups:
            break
        if not (set(g["supporting_titles"]) & val_titles):
            tr_out.append(g)

    return tr_out, val_out, {"train_groups": len(tr_out), "val_groups": len(val_out)}


def run_self_test() -> None:
    ctxs = [{"chunk_id": 10 + i, "title": f"T{i}", "text": f"body{i}"} for i in range(4)]
    p = format_listwise_selector_prompt("Q?", ctxs)
    assert "[cid=10]" in p and p.endswith("\n\n質問: Q?")
    sel = apply_listwise_selection([10, 11, 12, 13], '{"primary_cid":12,"supporting_cids":[13,10]}', target_k=3)
    assert sel == [12, 13, 10]
    sel_bad = apply_listwise_selection([10, 11, 12], "invalid json", target_k=2)
    assert sel_bad == [10, 11]
    print("PILOT_STEP13C_PAIR_AND_LISTWISE_SELF_TEST_PASSED", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 13 Pilot 13C: 0.8B Listwise Selector + Ordered Pair-Primary-CE")
    parser.add_argument("--feat_pkl", default="/content/drive/MyDrive/llm2026-final/Productions20261118/Phase7_Next_Steps/step9_ltr_v3_data/step9b_features_full_train_18309929.pkl")
    parser.add_argument("--ltr_v3_bundle", default="/content/drive/MyDrive/llm2026-final/Productions20261118/Phase7_Next_Steps/step9_ltr_v3_full_out/ltr_v3_bundle.pkl")
    parser.add_argument("--train_pool", default="/content/drive/MyDrive/llm2026-final/Productions20261118/Phase1_Data_Synthesis/Phase1i_prepare_v3_train_pool/production_v3_train_splits/rag_ltr_train_pool.jsonl")
    parser.add_argument("--eval_b", default="/content/drive/MyDrive/llm2026-final/Productions20261118/Phase4_train_p3_q2_grpo/Phase4_train_p3_q2_grpo/rag_eval_1200.jsonl")
    parser.add_argument("--eval_nat", default="")
    parser.add_argument("--local_data", default="/content/rag_data")
    parser.add_argument("--p2_ruri_dir", default="/content/drive/MyDrive/llm2026-final/Productions20261118/Phase3_train_answerer_model/Phase3_train_p1_answerer/p2_reranker_model/best_ruri_reranker")
    parser.add_argument("--champ_dir", default="/content/drive/MyDrive/llm2026-final/Productions20261118/Phase7_Next_Steps/answerer_v4_sft_soup_out/soup_v4sft_50_v3_50")
    parser.add_argument("--out_dir", default="/content/drive/MyDrive/llm2026-final/Productions20261118/Phase7_Next_Steps/pilot_step13c_out")
    parser.add_argument("--max_train_groups", type=int, default=6000)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--grad_accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1.5e-5)
    parser.add_argument("--eval_steps", type=int, default=125)
    parser.add_argument("--skip_listwise", action="store_true")
    parser.add_argument("--skip_pair_ce", action="store_true")
    parser.add_argument("--download_if_missing", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--self_test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        run_self_test()
        return

    t0 = time.time()
    random.seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)
    ensure_local_rag_data_with_qwen(args.local_data, download_if_missing=args.download_if_missing)

    eval_nat_path = args.eval_nat or resolve_existing_path([
        "/content/drive/MyDrive/llm2026-final/Productions20261118/Phase7_Next_Steps/features_natural_core/natural_qa_matched_v1/eval_natural_core.jsonl",
        "/content/drive/MyDrive/llm2026-final/Productions20261118/Phase7_Next_Steps/natural_qa_matched_v1/eval_natural_core.jsonl",
    ])
    eval_a, eval_b = sample_stratified_450(load_jsonl_items(eval_nat_path), load_jsonl_items(args.eval_b), seed=args.seed)
    all_items = eval_b + eval_a
    qids_450 = [it["q_id"] for it in all_items]
    n_b = len(eval_b)

    listwise_summary: Dict[str, Any] = {}
    if not args.skip_listwise:
        print("[Pilot13C-A] Running 0.8B Listwise Top-10 Selector Pilot on Stratified 450 items...", flush=True)
        with open(args.feat_pkl, "rb") as f:
            cache = pickle.load(f)
        with open(args.ltr_v3_bundle, "rb") as f:
            ltr_bundle = pickle.load(f)

        sub_rows = {q: cache["rows_by_qid"][q] for q in qids_450 if q in cache["rows_by_qid"]}
        qids, _, cids_per_q, X30_per_q, _, _, aux_per_q = build_phase5_30_features(sub_rows, ruri_weight=float(ltr_bundle.get("ruri_weight", 0.55)))
        ltr_top10, ltr_sel, k_by_q = {}, {}, {}
        for i, qid in enumerate(qids):
            rs = sub_rows[qid]
            aux_per_q[i]["p1_rrf_map"] = {int(r["chunk_id"]): float(r.get("p1_rrf", 0.0)) for r in rs}
            aux_per_q[i]["p2_rrf_map"] = {int(r["chunk_id"]): float(r.get("p2_rrf", 0.0)) for r in rs}
            pr = cache["pair_candidates_by_qid"].get(qid, [])
            p_probs = predict_lr_lgb(ltr_bundle["pair_scaler"], ltr_bundle["pair_lr"], ltr_bundle["pair_gb"], build_pair_matrix(pr)[0], w_lr=0.50) if pr else []
            p_agg = aggregate_pair_to_node_features(cids_per_q[i], pr, p_probs)
            X_ev = build_extended_node_matrix(X30_per_q[i], rs, p_agg, drop_base_names=ltr_bundle.get("drop_base_names", BASE_DROP_FEATURES))
            s_supp = predict_lr_lgb(ltr_bundle["node_supp_scaler"], ltr_bundle["node_supp_lr"], ltr_bundle["node_supp_gb"], X_ev, w_lr=0.55)
            s_prim = predict_lr_lgb(ltr_bundle["node_prim_scaler"], ltr_bundle["node_prim_lr"], ltr_bundle["node_prim_gb"], X_ev, w_lr=0.55)
            s_node = 0.55 * z_norm_arr(s_supp) + 0.45 * z_norm_arr(s_prim)
            sel_c = surgical_slot_select(cids_per_q[i], s_node, aux_per_q[i], pr, p_probs, tau_bridge=0.45)
            ltr_sel[qid] = sel_c
            k_by_q[qid] = len(sel_c)
            ranked_all = [int(cids_per_q[i][j]) for j in sorted(range(len(cids_per_q[i])), key=lambda j: -s_node[j])]
            top10 = list(dict.fromkeys(list(sel_c) + ranked_all))[:10]
            ltr_top10[qid] = top10

        from benchmark_rag_retrieval import ChunkStore, free_gpu
        from transformers import AutoTokenizer
        from vllm import LLM, SamplingParams
        from vllm.sampling_params import StructuredOutputsParams

        store = ChunkStore(os.path.join(args.local_data, "data", "chunks"), os.path.join(args.local_data, "index"))
        need_c = sorted({c for q in qids_450 for c in ltr_top10.get(q, [])})
        cmap = {int(c["chunk_id"]): c for c in store.get_chunks(need_c)}
        store.close()

        tok = AutoTokenizer.from_pretrained(args.champ_dir)
        llm = LLM(model=args.champ_dir, dtype="bfloat16", max_model_len=4096, gpu_memory_utilization=0.55, enforce_eager=True, limit_mm_per_prompt={"image": 0, "video": 0}, seed=args.seed)
        sel_prompts = [_apply_chat(tok, format_listwise_selector_prompt(it["question"], [cmap[c] for c in ltr_top10[it["q_id"]] if c in cmap])) for it in all_items]
        sel_params = [
            SamplingParams(
                temperature=0.0, max_tokens=64, seed=args.seed,
                structured_outputs=StructuredOutputsParams(json={
                    "type": "object",
                    "properties": {
                        "primary_cid": {"enum": ltr_top10[it["q_id"]]},
                        "supporting_cids": {"type": "array", "items": {"enum": ltr_top10[it["q_id"]]}, "maxItems": 4},
                    },
                    "required": ["primary_cid", "supporting_cids"],
                    "additionalProperties": False,
                }),
            )
            for it in all_items
        ]
        sel_outs = llm.generate(sel_prompts, sel_params, use_tqdm=False)
        try:
            from vllm.distributed.parallel_state import destroy_distributed_environment, destroy_model_parallel
            destroy_model_parallel()
            destroy_distributed_environment()
        except Exception:
            pass
        del llm
        free_gpu()

        listwise_sel = {
            it["q_id"]: apply_listwise_selection(ltr_top10[it["q_id"]], o.outputs[0].text, k_by_q[it["q_id"]])
            for it, o in zip(all_items, sel_outs)
        }

        # Single-load E2E eval of LTR_v3 vs Listwise_08B on 450 items
        mega_p, mega_c = [], []
        for sel_map in (ltr_sel, listwise_sel):
            for it in all_items:
                ctxs = [cmap[c] for c in sel_map.get(it["q_id"], []) if c in cmap]
                mega_p.append(format_answer_prompt(it["question"], ctxs))
                mega_c.append(ctxs)
        outs_e2e = generate_answerer_outputs_v2(args.champ_dir, None, mega_p, mega_c, dtype_str="bfloat16", max_new_tokens=128, gpu_memory_utilization=0.55)
        n_tot = len(all_items)
        for tag, off in (("LTR_v3_base", 0), ("Listwise_08B_Top10", n_tot)):
            sub_o = outs_e2e[off : off + n_tot]
            ax_b = score_axis_predictions(eval_b, sub_o[:n_b], group_key="q_type")
            ax_a = score_axis_predictions(eval_a, sub_o[n_b:], group_key="synthesis_source")
            sm = summarize_dual_metrics(ax_a, ax_b)
            listwise_summary[tag] = sm
            print(f"  [13C-Listwise:{tag:18s}] joint={sm['dual_joint']:.4f} | EM={sm['dual_em']:.4f} CID={sm['dual_prim_cid']:.4f} | bs_EM={sm['ax_b_bs_em']:.4f} bs_CID={sm['ax_b_bs_cid']:.4f}", flush=True)

    pair_ce_summary: Dict[str, Any] = {}
    if not args.skip_pair_ce:
        import torch
        from benchmark_rag_retrieval import RERANKER_CONFIGS
        from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_cosine_schedule_with_warmup

        print("\n[Pilot13C-B] Building 6,000 ordered (Bridge -> Primary) groups for Ruri-Pair-Primary-CE...", flush=True)
        forb_titles = extract_eval_titles([args.eval_b, eval_nat_path])
        tr_groups, va_groups, g_stats = build_ordered_pair_groups(
            args.train_pool, forb_titles, args.local_data, max_train_groups=args.max_train_groups, val_groups=400, seed=args.seed,
        )
        print(f"[Pilot13C-B] Built ordered groups: {g_stats}", flush=True)

        ruri_spec = _resolve_ruri_reranker_spec(RERANKER_CONFIGS["ruri"], args.p2_ruri_dir)
        kw = {"revision": ruri_spec["revision"]} if ruri_spec.get("revision") else {}
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16
        tok = AutoTokenizer.from_pretrained(ruri_spec["model"], **kw)
        model = AutoModelForSequenceClassification.from_pretrained(ruri_spec["model"], torch_dtype=dtype, **kw).to(device)

        init_v = evaluate_validation(model, va_groups, tok, device, batch_size=args.batch_size, max_length=768, max_negatives=8, temperature=1.0, alpha_mse=0.5, teacher_scale=2.0)
        print(f"[Pilot13C-B Init Val (Zero-shot FT-Ruri)] {init_v}", flush=True)

        ds = RerankerGroupDataset(tr_groups, max_negatives=8, is_train=True)
        total_opt = max(1, math.ceil(len(ds) / args.batch_size) // args.grad_accum)
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
        sch = get_cosine_schedule_with_warmup(opt, max(5, int(0.1 * total_opt)), total_opt)
        best_dir = os.path.join(args.out_dir, "best_pair_primary_ce")
        best_sc = (init_v["val_top1_acc"], init_v["val_mrr"], -init_v["val_loss"])
        best_vm = {"step": 0, **init_v}
        shutil.rmtree(best_dir, ignore_errors=True)
        model.save_pretrained(best_dir)
        tok.save_pretrained(best_dir)

        model.train()
        opt.zero_grad(set_to_none=True)
        idxs = list(range(len(ds)))
        random.shuffle(idxs)
        g_micro, g_step = 0, 0
        for s in range(0, len(idxs), args.batch_size):
            b_items = [ds[i] for i in idxs[s : s + args.batch_size]]
            col = collate_reranker_groups(b_items, tok, max_length=768, max_negatives=8)
            enc = {k: v.to(device) for k, v in col["enc"].items()}
            with torch.amp.autocast("cuda", dtype=dtype, enabled=(device.type == "cuda")):
                logits = model(**enc).logits
                loss, _, _ = compute_compound_loss(logits, col["valid_mask"].to(device), col["teacher_zs"].to(device), col["batch_size"], col["width"], temperature=1.0, alpha_mse=0.5, teacher_scale=2.0)
            (loss / args.grad_accum).backward()
            g_micro += 1
            if g_micro % args.grad_accum == 0 or s + args.batch_size >= len(idxs):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sch.step()
                opt.zero_grad(set_to_none=True)
                g_step += 1
                if args.eval_steps > 0 and (g_step % args.eval_steps == 0 or s + args.batch_size >= len(idxs)):
                    vm = evaluate_validation(model, va_groups, tok, device, batch_size=args.batch_size, max_length=768, max_negatives=8, temperature=1.0, alpha_mse=0.5, teacher_scale=2.0)
                    sc = (vm["val_top1_acc"], vm["val_mrr"], -vm["val_loss"])
                    tag = ""
                    if sc > best_sc:
                        best_sc = sc
                        best_vm = {"step": g_step, **vm}
                        shutil.rmtree(best_dir, ignore_errors=True)
                        model.save_pretrained(best_dir)
                        tok.save_pretrained(best_dir)
                        tag = " *BEST*"
                    print(f"  [PairCE Eval @ {g_step}/{total_opt}] {vm}{tag}", flush=True)
        pair_ce_summary = {"group_stats": g_stats, "init_val": init_v, "best_val": best_vm, "best_dir": best_dir}

    out_json = os.path.join(args.out_dir, "pilot_step13c_summary.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump({"listwise_08b": listwise_summary, "pair_primary_ce": pair_ce_summary, "elapsed_sec": round(time.time() - t0, 2)}, f, ensure_ascii=False, indent=2)
    print(f"\n[Done] Pilot 13C complete ({time.time() - t0:.1f}s) -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
