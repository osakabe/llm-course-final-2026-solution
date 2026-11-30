#!/usr/bin/env python3
"""
Phase 14 Production Step 14: Clean Full Answerer Training (`p3_footer_sandwich` from RAW `0.8B`).

Builds directly on Pilot 14A's decisive winner (`Fresh8k_Footer_Sandwich`: +2.15pt dual_joint,
+2.74pt dual_em, +5.00pt 2-hop EM, +11.50pt cmp_cd EM over `Direct_P0`):
  1. Initializes CLEANLY from RAW `Qwen/Qwen3.5-0.8B` (`2fc06364`) — no stale SFT/GRPO baggage.
  2. Trains natively on `p3_footer_sandwich` (Primary rule + Query-Sandwich + `[/chunk_id=N]`)
     with divergent-suffix `chunk_id` weighting (`1.5x` prefix / `4.5x` divergent suffix).
  3. Combines ALL 35,098 clean RS-weighted records from `answerer_v4_sft_train.jsonl` with
     ~15,000 unused `Phase1i` clean 2-hop items (prioritizing `bridge_strict`/`bridge_normal` +
     `cid+-1` trailing-digit sibling distractors, strict zero eval/val title overlap) -> ~50,000 items.
  4. Evaluates on the FULL 1,650-item Dual-Axis benchmark (`LTR_v3` AND `LTR_v4` if Step 13.4 exists!).

Compliance (Rule 6.2): Never prints or logs raw QA text, titles, or chunk contents.
"""

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")

import argparse
from collections import Counter
import gc
import json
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
    "/content/drive/MyDrive/llm2026-final/Productions20261118/Phase3_train_answerer_model/Phase3_train_p1_answerer",
):
    if os.path.isdir(_cand_dir) and _cand_dir not in sys.path:
        sys.path.append(_cand_dir)

from eval_answerer_v2_dual_axis import generate_answerer_outputs_v2, score_axis_predictions  # noqa: E402
from pilot_step12a_zero_train_prompt_and_slot import format_prompt_variant, summarize_dual_metrics  # noqa: E402
from pilot_step14a_fresh_08b_8k_ablation import ensure_local_bm25_and_chunks, train_fresh_08b_variant  # noqa: E402
from prepare_answerer_v2_step6 import extract_eval_titles, format_answer_prompt, load_jsonl, parse_answer_prompt  # noqa: E402
from prepare_answerer_v3_step8 import _record_norm, is_strict_full_unans, resolve_existing_path  # noqa: E402
from prepare_answerer_v4_step10 import score_and_select_ltr_v3_bundle  # noqa: E402
from prepare_natural_qa_corpus_match import clean_title  # noqa: E402
from step13_4_train_ltr_v4 import score_and_select_ltr_v4_bundle  # noqa: E402
from train_answerer_v2_step6 import finalize_qwen_model_dir, interpolate_state_dicts  # noqa: E402
from upload_phase6_hf import fetch_base_qwen_config  # noqa: E402


def assemble_full_clean_answerer_pool(
    v4_train_path: str,
    v4_val_path: str,
    phase1i_pool_path: str,
    local_data: str,
    forbidden_titles: Set[str],
    real_ltr_v4_path: str = "",
    max_phase1i_2hop: int = 15000,
    max_val: int = 450,
    seed: int = 42,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    """Build ~50,000 clean Answerer training records (prioritizing real LTR_v4_C3 contexts if built)."""
    from benchmark_rag_retrieval import BM25Searcher, ChunkStore, free_gpu
    from prepare_p1_answerer_data import run_bm25_gpu_batch

    rng = random.Random(seed)
    real_v4 = [_record_norm(r) for r in load_jsonl(real_ltr_v4_path)] if (real_ltr_v4_path and os.path.isfile(real_ltr_v4_path)) else []
    real_v4 = [r for r in real_v4 if int(r["is_unanswerable"]) == 0 or is_strict_full_unans(r)]

    v4_train = [_record_norm(r) for r in load_jsonl(v4_train_path)]
    # Replace stale `real_ltr_v3_*` records when fresh `real_ltr_v4_*` contexts are available
    clean_v4 = [
        r for r in v4_train
        if (int(r["is_unanswerable"]) == 0 or is_strict_full_unans(r))
        and not (real_v4 and str(r.get("source", "")).startswith("real_ltr_v3"))
    ]

    v4_val_raw = [_record_norm(r) for r in load_jsonl(v4_val_path)]
    v4_val_pos = [r for r in v4_val_raw if int(r["is_unanswerable"]) == 0]
    rng.shuffle(v4_val_pos)
    val_out = v4_val_pos[:max_val]

    # Collect all val titles + val/train questions so Phase1i adds zero overlap
    val_titles: Set[str] = set(forbidden_titles)
    for r in v4_val_raw:
        for t in r.get("supporting_titles", []):
            ct = clean_title(t)
            if ct:
                val_titles.add(ct)

    seen_q: Set[str] = set()
    for r in real_v4 + clean_v4 + v4_val_raw:
        _, q = parse_answer_prompt(r["prompt"])
        seen_q.add(" ".join(q.split()).lower())

    sel_p1i: List[Dict[str, Any]] = []
    if max_phase1i_2hop > 0 and os.path.isfile(phase1i_pool_path):
        p1i_raw = [it for it in load_jsonl(phase1i_pool_path) if it.get("q_type", "single_hop") != "single_hop"]
        # Prioritize bridge_strict -> bridge_normal -> comparison
        prio = [it for it in p1i_raw if it.get("q_type") == "bridge_strict"]
        mid = [it for it in p1i_raw if it.get("q_type") == "bridge_normal"]
        rest = [it for it in p1i_raw if it.get("q_type") not in ("bridge_strict", "bridge_normal")]
        rng.shuffle(prio)
        rng.shuffle(mid)
        rng.shuffle(rest)

        p1i_cands: List[Dict[str, Any]] = []
        for it in prio + mid + rest:
            q = (it.get("question") or "").strip()
            nq = " ".join(q.split()).lower()
            ts = {clean_title(t) for t in it.get("supporting_titles", []) if t}
            if not q or nq in seen_q or (ts & val_titles) or not it.get("supporting_chunk_ids") or it.get("primary_chunk_id") is None:
                continue
            seen_q.add(nq)
            p1i_cands.append(it)
            if len(p1i_cands) >= int(max_phase1i_2hop * 1.15):
                break

        if p1i_cands:
            bm = BM25Searcher(os.path.join(local_data, "index", "bm25-sudachi-c"))
            bm_res = run_bm25_gpu_batch(bm, [it["question"] for it in p1i_cands], k=15, batch_size=512)
            del bm
            free_gpu()

            need_c: Set[int] = set()
            for it in p1i_cands:
                prim = int(it["primary_chunk_id"])
                for c in it["supporting_chunk_ids"]:
                    need_c.add(int(c))
                for sib in (prim - 1, prim + 1):
                    if sib >= 0:
                        need_c.add(sib)
                for c, _ in bm_res.get(it["question"], [])[:10]:
                    need_c.add(int(c))

            store = ChunkStore(os.path.join(local_data, "data", "chunks"), os.path.join(local_data, "index"))
            cmap = {int(c["chunk_id"]): c for c in store.get_chunks(sorted(need_c))}
            store.close()

            for it in p1i_cands:
                if len(sel_p1i) >= max_phase1i_2hop:
                    break
                supp = [int(c) for c in it["supporting_chunk_ids"] if int(c) in cmap]
                prim = int(it["primary_chunk_id"])
                if prim not in supp or len(supp) < 2:
                    continue
                ts = {clean_title(cmap[c].get("title", "")) for c in supp}
                if ts & val_titles:
                    continue
                k_lim = 7 if rng.random() < 0.85 else 6
                cids = list(supp)
                for sib in (prim - 1, prim + 1):
                    if sib in cmap and sib not in cids and len(cids) < k_lim:
                        cids.append(sib)
                for bc, _ in bm_res.get(it["question"], []):
                    ibc = int(bc)
                    if ibc in cmap and ibc not in cids and clean_title(cmap[ibc].get("title", "")) not in val_titles:
                        cids.append(ibc)
                        if len(cids) >= k_lim:
                            break
                if len(cids) < 5:
                    continue
                ctxs = [cmap[c] for c in cids]
                sel_p1i.append({
                    "q_id": f"p1i_{it['q_id']}",
                    "q_type": it["q_type"],
                    "source": "phase1i_clean_2hop",
                    "supporting_titles": sorted(ts),
                    "supporting_chunk_ids": supp,
                    "is_unanswerable": 0,
                    "primary_chunk_id": prim,
                    "gold_answer": it["answer"],
                    "prompt": format_answer_prompt(it["question"], ctxs),
                    "target": json.dumps({"answer": it["answer"], "chunk_id": prim}, ensure_ascii=False, separators=(",", ":")),
                })

    tr_out = real_v4 + clean_v4 + sel_p1i
    rng.shuffle(tr_out)
    return tr_out, val_out, {
        "train_count": len(tr_out),
        "val_count": len(val_out),
        "real_ltr_v4_added": len(real_v4),
        "v4_sft_count": len(clean_v4),
        "phase1i_added": len(sel_p1i),
        "unans_ratio": round(sum(int(r["is_unanswerable"]) for r in tr_out) / max(1, len(tr_out)), 4),
        "train_by_type": dict(Counter(r["q_type"] for r in tr_out)),
    }


def evaluate_answerer_on_retrievers(
    models_to_eval: Sequence[Tuple[str, str]],
    eval_b_path: str,
    eval_nat_path: str,
    local_data: str,
    ltr_v3_feat_pkl: str,
    ltr_v3_bundle_path: str,
    c3_feat_pkl: str,
    ltr_v4_bundle_path: str,
) -> Dict[str, Any]:
    """Evaluate trained Footer_Sandwich models via vLLM on LTR_v3 AND (if built) LTR_v4 (C3)."""
    from benchmark_rag_retrieval import ChunkStore

    eval_suites: List[Tuple[str, List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, List[int]]]] = []
    if os.path.isfile(ltr_v3_feat_pkl) and os.path.isfile(ltr_v3_bundle_path):
        with open(ltr_v3_feat_pkl, "rb") as f:
            c30 = pickle.load(f)
        with open(ltr_v3_bundle_path, "rb") as f:
            b3 = pickle.load(f)
        eb = [it for it in c30["items"] if it.get("_split") == "eval_b"]
        ea = [it for it in c30["items"] if it.get("_split") == "eval_a"]
        rk3 = score_and_select_ltr_v3_bundle(b3, c30["rows_by_qid"], c30["pair_candidates_by_qid"], qids_subset=[it["q_id"] for it in eb + ea])
        eval_suites.append(("LTR_v3", eb, ea, rk3))

    if os.path.isfile(c3_feat_pkl) and os.path.isfile(ltr_v4_bundle_path):
        with open(c3_feat_pkl, "rb") as f:
            cc3 = pickle.load(f)
        with open(ltr_v4_bundle_path, "rb") as f:
            b4 = pickle.load(f)
        eb = [it for it in cc3["items"] if it.get("_split") == "eval_b"]
        ea = [it for it in cc3["items"] if it.get("_split") == "eval_a"]
        rk4 = score_and_select_ltr_v4_bundle(
            b4, cc3["rows_by_qid"], cc3["pair_candidates_by_qid"],
            qids_subset=[it["q_id"] for it in eb + ea],
            doc_ruri_pool=cc3.get("doc_ruri_pool"),
        )
        eval_suites.append(("LTR_v4_C3", eb, ea, rk4))

    if not eval_suites:
        return {}

    all_cids = sorted({c for _, eb, ea, rk in eval_suites for it in (eb + ea) for c in rk.get(it["q_id"], [])})
    store = ChunkStore(os.path.join(local_data, "data", "chunks"), os.path.join(local_data, "index"))
    cmap = {int(c["chunk_id"]): c for c in store.get_chunks(all_cids)}
    store.close()

    suite_prompts: Dict[str, Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[str], List[List[Dict[str, Any]]]]] = {}
    for sname, eb, ea, rk in eval_suites:
        ps, cs = [], []
        for it in eb + ea:
            ctxs = [cmap[c] for c in rk.get(it["q_id"], []) if c in cmap]
            ps.append(format_prompt_variant(it["question"], ctxs, "p3_footer_sandwich"))
            cs.append(ctxs)
        suite_prompts[sname] = (eb, ea, ps, cs)

    out_rep: Dict[str, Any] = {}
    for mlabel, mdir in models_to_eval:
        mega_p, mega_c, slices = [], [], {}
        for sname, (_, _, ps, cs) in suite_prompts.items():
            st = len(mega_p)
            mega_p.extend(ps)
            mega_c.extend(cs)
            slices[sname] = (st, len(mega_p))
        outs = generate_answerer_outputs_v2(mdir, None, mega_p, mega_c, dtype_str="bfloat16", max_new_tokens=128, gpu_memory_utilization=0.55)
        for sname, (st, ed) in slices.items():
            eb, ea, _, _ = suite_prompts[sname]
            n_b = len(eb)
            sub_o = outs[st:ed]
            ax_b = score_axis_predictions(eb, sub_o[:n_b], group_key="q_type")
            ax_a = score_axis_predictions(ea, sub_o[n_b:], group_key="synthesis_source")
            sm = summarize_dual_metrics(ax_a, ax_b)
            key = f"{mlabel}@{sname}"
            out_rep[key] = {"model_dir": mdir, "retriever": sname, "summary": sm, "axis_a": ax_a, "axis_b": ax_b}
            print(
                f"  [{key:34s}] joint={sm['dual_joint']:.4f} | EM={sm['dual_em']:.4f} CID={sm['dual_prim_cid']:.4f} | "
                f"AxA=({sm['ax_a_em']:.4f}/{sm['ax_a_cid']:.4f}) | AxB=({sm['ax_b_em']:.4f}/{sm['ax_b_cid']:.4f}, "
                f"bs={sm['ax_b_bs_em']:.4f}, cd={sm['ax_b_cmp_cd_em']:.4f}/{sm['ax_b_cmp_cd_cid']:.4f})",
                flush=True,
            )
    return out_rep


def run_self_test() -> None:
    p = format_prompt_variant("Q?", [{"chunk_id": 104521, "title": "記事A", "text": "本文"}], "p3_footer_sandwich")
    assert "[/chunk_id=104521]" in p and p.count("質問: Q?") == 2
    print("STEP14_TRAIN_FULL_FOOTER_ANSWERER_SELF_TEST_PASSED", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 14 Production: Clean Full Footer_Sandwich Answerer from Raw 0.8B")
    parser.add_argument(
        "--v4_train",
        default="/content/drive/MyDrive/llm2026-final/Productions20261118/Phase7_Next_Steps/answerer_v4_data/answerer_v4_sft_train.jsonl",
    )
    parser.add_argument(
        "--v4_val",
        default="/content/drive/MyDrive/llm2026-final/Productions20261118/Phase7_Next_Steps/answerer_v4_data/answerer_v4_sft_val.jsonl",
    )
    parser.add_argument(
        "--phase1i_pool",
        default="/content/drive/MyDrive/llm2026-final/Productions20261118/Phase1_Data_Synthesis/Phase1i_prepare_v3_train_pool/production_v3_train_splits/rag_ltr_train_pool.jsonl",
    )
    parser.add_argument(
        "--eval_b",
        default="/content/drive/MyDrive/llm2026-final/Productions20261118/Phase4_train_p3_q2_grpo/Phase4_train_p3_q2_grpo/rag_eval_1200.jsonl",
    )
    parser.add_argument("--eval_nat", default="")
    parser.add_argument("--local_data", default="/content/rag_data")
    parser.add_argument(
        "--out_dir",
        default="/content/drive/MyDrive/llm2026-final/Productions20261118/Phase7_Next_Steps/step14_full_footer_answerer_out",
    )
    parser.add_argument(
        "--real_ltr_v4_records",
        default="/content/drive/MyDrive/llm2026-final/Productions20261118/Phase7_Next_Steps/step14_0_real_ltr_v4_out/real_ltr_v4_train_records.jsonl",
    )
    parser.add_argument("--ltr_v3_feat_pkl", default="/content/drive/MyDrive/llm2026-final/Productions20261118/Phase7_Next_Steps/step9_ltr_v3_data/step9b_features_full_train_18309929.pkl")
    parser.add_argument("--ltr_v3_bundle", default="/content/drive/MyDrive/llm2026-final/Productions20261118/Phase7_Next_Steps/step9_ltr_v3_full_out/ltr_v3_bundle.pkl")
    parser.add_argument("--c3_feat_pkl", default="/content/drive/MyDrive/llm2026-final/Productions20261118/Phase7_Next_Steps/step13_c3_features_out/c3_features_full_train.pkl")
    parser.add_argument("--ltr_v4_bundle", default="/content/drive/MyDrive/llm2026-final/Productions20261118/Phase7_Next_Steps/step13_ltr_v4_out/ltr_v4_bundle.pkl")
    parser.add_argument("--max_phase1i_2hop", type=int, default=15000)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--grad_accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1.5e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--second_seed", type=int, default=0, help="Optional second seed (e.g. 101) for same-prompt 50/50 Soup")
    parser.add_argument("--no_download", action="store_true")
    parser.add_argument("--self_test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        run_self_test()
        return

    t0 = time.time()
    random.seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)
    ensure_local_bm25_and_chunks(args.local_data, download_if_missing=not args.no_download)

    eval_nat_path = args.eval_nat or resolve_existing_path([
        "/content/drive/MyDrive/llm2026-final/Productions20261118/Phase7_Next_Steps/features_natural_core/natural_qa_matched_v1/eval_natural_core.jsonl",
        "/content/drive/MyDrive/llm2026-final/Productions20261118/Phase7_Next_Steps/natural_qa_matched_v1/eval_natural_core.jsonl",
    ])
    forb_titles = extract_eval_titles([args.eval_b, eval_nat_path])

    tr_recs, va_recs, prep_sm = assemble_full_clean_answerer_pool(
        args.v4_train, args.v4_val, args.phase1i_pool, args.local_data, forb_titles,
        real_ltr_v4_path=args.real_ltr_v4_records, max_phase1i_2hop=args.max_phase1i_2hop, seed=args.seed,
    )
    print(f"[Step14 Full] Clean pool summary: {json.dumps(prep_sm, ensure_ascii=False)}", flush=True)

    train_infos: Dict[str, Any] = {}
    models_to_eval: List[Tuple[str, str]] = []
    m1_dir, info1 = train_fresh_08b_variant(
        f"FooterFull_Seed{args.seed}", tr_recs, va_recs, "p3_footer_sandwich", None, args.out_dir,
        epochs=args.epochs, batch_size=args.batch_size, grad_accum=args.grad_accum, lr=args.lr, seed=args.seed,
    )
    train_infos[f"FooterFull_Seed{args.seed}"] = info1
    models_to_eval.append((f"FooterFull_Seed{args.seed}", m1_dir))

    if args.second_seed and args.second_seed != args.seed:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        m2_dir, info2 = train_fresh_08b_variant(
            f"FooterFull_Seed{args.second_seed}", tr_recs, va_recs, "p3_footer_sandwich", None, args.out_dir,
            epochs=args.epochs, batch_size=args.batch_size, grad_accum=args.grad_accum, lr=args.lr, seed=args.second_seed,
        )
        train_infos[f"FooterFull_Seed{args.second_seed}"] = info2
        models_to_eval.append((f"FooterFull_Seed{args.second_seed}", m2_dir))

        m1 = AutoModelForCausalLM.from_pretrained(m1_dir, torch_dtype=torch.bfloat16)
        m2 = AutoModelForCausalLM.from_pretrained(m2_dir, torch_dtype=torch.bfloat16)
        blended, _ = interpolate_state_dicts(
            {k: v.detach().cpu() for k, v in m1.state_dict().items()},
            {k: v.detach().cpu() for k, v in m2.state_dict().items()},
            alpha_new=0.50,
        )
        soup_dir = os.path.join(args.out_dir, "footer_full_soup_50_50")
        shutil.rmtree(soup_dir, ignore_errors=True)
        os.makedirs(soup_dir, exist_ok=True)
        m1.load_state_dict(blended, strict=False)
        m1.save_pretrained(soup_dir, safe_serialization=True)
        AutoTokenizer.from_pretrained(m1_dir).save_pretrained(soup_dir)
        finalize_qwen_model_dir(soup_dir, fetch_base_qwen_config(), ref_dir=m1_dir)
        del m1, m2, blended
        gc.collect()
        models_to_eval.append(("FooterFull_Soup50", soup_dir))

    eval_rep = evaluate_answerer_on_retrievers(
        models_to_eval, args.eval_b, eval_nat_path, args.local_data,
        args.ltr_v3_feat_pkl, args.ltr_v3_bundle, args.c3_feat_pkl, args.ltr_v4_bundle,
    )

    out_json = os.path.join(args.out_dir, "step14_full_footer_summary.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(
            {"prep_summary": prep_sm, "train_infos": train_infos, "eval_results": eval_rep, "elapsed_sec": round(time.time() - t0, 2)},
            f, ensure_ascii=False, indent=2,
        )
    print(f"\n[Done] Step 14 Full Footer Answerer complete ({time.time() - t0:.1f}s) -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
