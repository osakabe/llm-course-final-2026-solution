#!/usr/bin/env python3
"""
Phase 14 Pilot 14A (P1-B, ~14-18 min on G4):
Controlled 8,000-Item Ablation Trained CLEANLY from RAW `Qwen/Qwen3.5-0.8B` (`2fc06364`).
(No continual patching on Soup/SFT!)

Builds a clean, title-leak-free 8,000-item training pool (`unans <= 0.75%`, zero partial unans)
combining:
  - `real_q2_ltr_v3_records.jsonl` (3,000 exact Step-9B pipeline contexts)
  - `Phase1i/rag_ltr_train_pool.jsonl` (3,000 clean JJ 2-hop items with BM25 + same-article sibling `cid+-1` hard negatives)
  - `p1_answerer_train.jsonl` natural QA (1,940 items) + strict full-unans (60 items)

Tests 3 controlled 1-epoch hypotheses from RAW `0.8B` (with divergent-suffix `chunk_id` weight 4.5x)
and evaluates ALL on the full 1,650-item Dual-Axis benchmark (`LTR_v3_Lean55_SurgicalSlot33`):
  1. `Fresh8k_Direct_P0`: Standard `p0_current` prompt (`enable_thinking=False`) + 50/50 Soup vs `Step8_Soup`
  2. `Fresh8k_Footer_Sandwich`: Native-trained `p3_footer_sandwich` (Query-Sandwich + `[/chunk_id]`)
  3. `Fresh8k_ThinkSwitch`: Co-trains on self-generated verified `0.8B` `<think>` traces (`enable_thinking=True`)
     alongside `p0_current` (`enable_thinking=False`), evaluated at `enable_thinking=False`!

Compliance (Rule 6.2): Never prints or logs raw QA text, titles, or chunk contents.
"""

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")

import argparse
from collections import Counter, defaultdict
import gc
import json
import math
import pickle
import random
import re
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
from pilot_step12b_offline_cpo import compute_cid_lcp_len  # noqa: E402
from prepare_answerer_v2_step6 import extract_eval_titles, format_answer_prompt, load_jsonl, parse_answer_prompt  # noqa: E402
from prepare_answerer_v3_step8 import _record_norm, extract_allowed_cids, is_strict_full_unans, normalize_ja_answer, parse_answer_json, resolve_existing_path  # noqa: E402
from prepare_answerer_v4_step10 import score_and_select_ltr_v3_bundle  # noqa: E402
from prepare_natural_qa_corpus_match import clean_title  # noqa: E402
from train_answerer_v2_step6 import compute_weighted_loss, disable_peft_torchao, finalize_qwen_model_dir, interpolate_state_dicts  # noqa: E402
from train_p1_answerer_sft import make_length_bucket_batches  # noqa: E402
from upload_phase6_hf import BASE_QWEN_ID, BASE_QWEN_REV, fetch_base_qwen_config  # noqa: E402


def build_divergent_weighted_example(
    tokenizer: Any,
    prompt: str,
    target: str,
    enable_thinking: bool = False,
    think_trace: str = "",
    max_len: int = 3584,
    cid_prefix_w: float = 1.5,
    cid_suffix_w: float = 4.5,
) -> Optional[Dict[str, Any]]:
    """Tokenize (prompt -> optional <think> -> JSON target) with divergent-suffix chunk_id weights."""
    msgs = [{"role": "user", "content": prompt}]
    try:
        prompt_text = tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True, enable_thinking=enable_thinking,
        )
    except TypeError:
        prompt_text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    eos = tokenizer.eos_token or "<|endoftext|>"
    prefix_resp = ""
    if enable_thinking and think_trace:
        prefix_resp = f"<think>\n{think_trace.strip()}\n</think>\n"
    full_text = prompt_text + prefix_resp + target + eos

    p_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
    full_ids = tokenizer(full_text, add_special_tokens=False, truncation=True, max_length=max_len)["input_ids"]
    p_len = min(len(p_ids), len(full_ids))
    if len(full_ids) <= p_len + 1:
        return None

    labels = [-100] * p_len + full_ids[p_len:]
    weights = [0.0] * p_len + [1.0] * (len(full_ids) - p_len)

    # Lightly weight thinking tokens (0.5x) so JSON precision stays crisp, weight divergent CID digits 4.5x
    if prefix_resp:
        json_start_tok = len(tokenizer(prompt_text + prefix_resp, add_special_tokens=False)["input_ids"])
        for ti in range(p_len, min(len(full_ids), json_start_tok)):
            weights[ti] = 0.50

    marker = '"chunk_id":'
    m_pos = target.rfind(marker)
    if m_pos >= 0:
        val_start = m_pos + len(marker)
        end_brace = target.find("}", val_start)
        val_end = end_brace if end_brace >= 0 else len(target)
        gold_cid = None
        try:
            gold_cid = json.loads(target).get("chunk_id")
        except Exception:
            gold_cid = None
        allowed = sorted(extract_allowed_cids(prompt))
        lcp = compute_cid_lcp_len(int(gold_cid) if gold_cid is not None else None, allowed)
        div_char = min(val_end, val_start + lcp)

        t_val_s = len(tokenizer(prompt_text + prefix_resp + target[:val_start], add_special_tokens=False)["input_ids"])
        t_div_s = len(tokenizer(prompt_text + prefix_resp + target[:div_char], add_special_tokens=False)["input_ids"])
        t_val_e = len(tokenizer(prompt_text + prefix_resp + target[:val_end], add_special_tokens=False)["input_ids"])
        for ti in range(max(p_len, t_val_s), min(len(full_ids), t_div_s)):
            weights[ti] = float(cid_prefix_w)
        suf_start = max(p_len, min(t_div_s, max(t_val_s, t_val_e - 1))) if t_div_s == t_val_e and t_val_e > t_val_s else max(p_len, t_div_s)
        for ti in range(suf_start, min(len(full_ids), t_val_e)):
            weights[ti] = float(cid_suffix_w)

    return {"input_ids": full_ids, "attention_mask": [1] * len(full_ids), "labels": labels, "loss_weights": weights}


def ensure_local_bm25_and_chunks(local_data: str, download_if_missing: bool = True) -> None:
    """Ensure chunks, chunk_offsets.npy, and bm25-sudachi-c index exist locally, fetching from HF if missing."""
    from benchmark_rag_retrieval import HF_REPO, HF_REVISION

    chunks_dir = os.path.join(local_data, "data", "chunks")
    index_root = os.path.join(local_data, "index")
    bm25_dir = os.path.join(index_root, "bm25-sudachi-c")
    req_bm25_files = ("bm25_tf.npz", "bm25_doclen.npy", "bm25_vocab.txt")
    missing = (
        not os.path.isdir(chunks_dir)
        or not any(f.startswith("chunks-") and f.endswith(".jsonl") for f in os.listdir(chunks_dir))
        or not os.path.isfile(os.path.join(index_root, "chunk_offsets.npy"))
        or any(not os.path.isfile(os.path.join(bm25_dir, fn)) for fn in req_bm25_files)
    )
    if not missing:
        return
    if not download_if_missing:
        raise FileNotFoundError(
            f"Missing chunks or bm25-sudachi-c index under {local_data}. Re-run without --no_download."
        )

    from huggingface_hub import get_token, snapshot_download

    token = os.environ.get("HF_READ_TOKEN") or os.environ.get("HF_TOKEN") or get_token()
    if not token:
        try:
            from google.colab import userdata  # type: ignore
            token = userdata.get("HF_READ_TOKEN")
        except Exception:
            token = None
    patterns = ["data/chunks/chunks-*.jsonl", "index/chunk_offsets.npy", "index/bm25-sudachi-c/*"]
    print(f"[Download] Fetching {patterns} to {local_data} ...", flush=True)
    snapshot_download(
        repo_id=HF_REPO,
        repo_type="dataset",
        revision=HF_REVISION,
        local_dir=local_data,
        allow_patterns=patterns,
        token=token,
    )
    for fn in req_bm25_files:
        p = os.path.join(bm25_dir, fn)
        if not os.path.isfile(p):
            raise FileNotFoundError(f"Expected BM25 file still missing after download: {p}")


def assemble_clean_8k_pool(
    real_ltr_v3_path: str,
    base_train_path: str,
    phase1i_pool_path: str,
    local_data: str,
    forbidden_titles: Set[str],
    seed: int = 42,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    """Build clean 8,000 train + 400 title-disjoint val records combining Step9B real, Phase1i JJ 2-hop, and Natural QA."""
    from benchmark_rag_retrieval import BM25Searcher, ChunkStore, free_gpu
    from prepare_p1_answerer_data import run_bm25_gpu_batch

    rng = random.Random(seed)
    real_recs = [_record_norm(r) for r in load_jsonl(real_ltr_v3_path)] if os.path.isfile(real_ltr_v3_path) else []
    real_pos = [r for r in real_recs if int(r["is_unanswerable"]) == 0]
    rng.shuffle(real_pos)
    sel_real = real_pos[:3000]

    base_recs = [_record_norm(r) for r in load_jsonl(base_train_path)]
    nat_pos = [r for r in base_recs if int(r["is_unanswerable"]) == 0 and "natural" in r["source"]]
    strict_unans = [r for r in base_recs if is_strict_full_unans(r)]
    rng.shuffle(nat_pos)
    rng.shuffle(strict_unans)
    sel_nat = nat_pos[:1940]
    sel_unans = strict_unans[:60]

    # Sample 3,400 Phase1i 2-hop items (3,000 train + ~400 val buffer), enrich with same-article sibling + BM25 distractors
    p1i_raw = [it for it in load_jsonl(phase1i_pool_path) if it.get("q_type", "single_hop") != "single_hop"]
    rng.shuffle(p1i_raw)
    p1i_cands: List[Dict[str, Any]] = []
    seen_q: Set[str] = set()
    for r in sel_real + sel_nat:
        _, q = parse_answer_prompt(r["prompt"])
        seen_q.add(" ".join(q.split()).lower())

    for it in p1i_raw:
        q = (it.get("question") or "").strip()
        nq = " ".join(q.split()).lower()
        ts = {clean_title(t) for t in it.get("supporting_titles", []) if t}
        if not q or nq in seen_q or (ts & forbidden_titles) or not it.get("supporting_chunk_ids") or it.get("primary_chunk_id") is None:
            continue
        seen_q.add(nq)
        p1i_cands.append(it)
        if len(p1i_cands) >= 4200:
            break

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

    sel_p1i: List[Dict[str, Any]] = []
    for it in p1i_cands:
        supp = [int(c) for c in it["supporting_chunk_ids"] if int(c) in cmap]
        prim = int(it["primary_chunk_id"])
        if prim not in supp or len(supp) < 2:
            continue
        ts = {clean_title(cmap[c].get("title", "")) for c in supp}
        if ts & forbidden_titles:
            continue
        k_lim = 7 if rng.random() < 0.85 else 6
        cids = list(supp)
        # Inject sequential sibling cid+-1 deliberately so model learns trailing-digit discrimination!
        for sib in (prim - 1, prim + 1):
            if sib in cmap and sib not in cids and len(cids) < k_lim:
                cids.append(sib)
        for bc, _ in bm_res.get(it["question"], []):
            ibc = int(bc)
            if ibc in cmap and ibc not in cids and clean_title(cmap[ibc].get("title", "")) not in forbidden_titles:
                cids.append(ibc)
                if len(cids) >= k_lim:
                    break
        if len(cids) < 5:
            continue
        # Shuffle distractors while keeping gold chunks near top-5 (matching descending LTR distribution)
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

    # Title-disjoint train (8,000) & val (400)
    all_raw = sel_real + sel_nat + sel_p1i[:3800] + sel_unans
    rng.shuffle(all_raw)
    val_out, tr_out = [], []
    val_titles: Set[str] = set()
    for r in all_raw:
        ts = {clean_title(t) for t in r.get("supporting_titles", []) if t}
        if len(val_out) < 400 and int(r["is_unanswerable"]) == 0 and ts and not (ts & val_titles):
            val_out.append(r)
            val_titles.update(ts)
    for r in all_raw:
        if len(tr_out) >= 8000:
            break
        ts = {clean_title(t) for t in r.get("supporting_titles", []) if t}
        if not (ts & val_titles):
            tr_out.append(r)

    return tr_out, val_out, {
        "train_count": len(tr_out),
        "val_count": len(val_out),
        "train_by_source": dict(Counter(r["source"] for r in tr_out)),
        "train_by_type": dict(Counter(r["q_type"] for r in tr_out)),
        "unans_ratio": round(sum(int(r["is_unanswerable"]) for r in tr_out) / max(1, len(tr_out)), 4),
    }


def self_generate_verified_think_traces(
    records: Sequence[Dict[str, Any]],
    max_items: int = 2000,
    seed: int = 42,
) -> Dict[str, str]:
    """Use RAW Qwen3.5-0.8B (`enable_thinking=True`) to self-generate verified 2-hop reasoning traces (Rule 6.1/6.2 legal)."""
    from benchmark_rag_retrieval import free_gpu
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    rng = random.Random(seed)
    cands = [r for r in records if int(r["is_unanswerable"]) == 0 and r.get("q_type", "single_hop") != "single_hop"]
    rng.shuffle(cands)
    cands = cands[:max_items]
    if not cands:
        return {}

    tok = AutoTokenizer.from_pretrained(BASE_QWEN_ID, revision=BASE_QWEN_REV)
    prompts = []
    for r in cands:
        msgs = [{"role": "user", "content": r["prompt"]}]
        prompts.append(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True))

    print(f"[Pilot14A:ThinkGen] Generating self-verified <think> traces for {len(cands):,} 2-hop items using raw 0.8B...", flush=True)
    llm = LLM(model=BASE_QWEN_ID, revision=BASE_QWEN_REV, dtype="bfloat16", max_model_len=4096, gpu_memory_utilization=0.45, enforce_eager=True, limit_mm_per_prompt={"image": 0, "video": 0}, seed=seed)
    outs = llm.generate(prompts, SamplingParams(n=4, temperature=0.7, top_p=0.95, max_tokens=512, seed=seed), use_tqdm=False)
    try:
        from vllm.distributed.parallel_state import destroy_distributed_environment, destroy_model_parallel
        destroy_model_parallel()
        destroy_distributed_environment()
    except Exception:
        pass
    del llm
    free_gpu()

    traces: Dict[str, str] = {}
    for r, o in zip(cands, outs):
        gold_norm = normalize_ja_answer(r["gold_answer"])
        gold_cid = int(r["primary_chunk_id"])
        best_tr = None
        for cand in o.outputs:
            txt = cand.text or ""
            if "</think>" not in txt:
                continue
            think_part = txt.split("</think>", 1)[0].replace("<think>", "").strip()
            ans, cid, ok = parse_answer_json(txt)
            if ok and ans and cid == gold_cid and normalize_ja_answer(ans) == gold_norm and 15 <= len(think_part) <= 900:
                if best_tr is None or len(think_part) < len(best_tr):
                    best_tr = think_part
        if best_tr is not None:
            traces[r["q_id"]] = best_tr
    print(f"[Pilot14A:ThinkGen] Verified exact-(EM+CID) <think> traces kept: {len(traces):,}/{len(cands):,}", flush=True)
    return traces


def train_fresh_08b_variant(
    run_name: str,
    train_records: Sequence[Dict[str, Any]],
    val_records: Sequence[Dict[str, Any]],
    prompt_variant: str,
    think_traces: Optional[Dict[str, str]],
    out_dir: str,
    epochs: int = 1,
    batch_size: int = 4,
    grad_accum: int = 4,
    lr: float = 1.5e-4,
    seed: int = 42,
) -> Tuple[str, Dict[str, Any]]:
    """Train LoRA cleanly from RAW Qwen3.5-0.8B (`2fc06364`) and merge to native vLLM dir."""
    import torch
    from peft import LoraConfig, PeftModel, TaskType, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

    t_s = time.time()
    v_dir = os.path.join(out_dir, run_name)
    ckpt_dir = os.path.join(v_dir, "_best_ckpt")
    merged_dir = os.path.join(v_dir, "merged")
    os.makedirs(v_dir, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(BASE_QWEN_ID, revision=BASE_QWEN_REV)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    pad_id = tok.pad_token_id

    def _to_ex(recs: Sequence[Dict[str, Any]], allow_think: bool) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        for r in recs:
            ctxs, q = parse_answer_prompt(r["prompt"])
            p_txt = format_prompt_variant(q, ctxs, prompt_variant)
            ex_d = build_divergent_weighted_example(tok, p_txt, r["target"], enable_thinking=False)
            if ex_d is not None:
                out.append(ex_d)
            if allow_think and think_traces and r["q_id"] in think_traces:
                ex_t = build_divergent_weighted_example(tok, p_txt, r["target"], enable_thinking=True, think_trace=think_traces[r["q_id"]])
                if ex_t is not None:
                    out.append(ex_t)
        return out

    train_ex = _to_ex(train_records, allow_think=True)
    val_ex = _to_ex(val_records, allow_think=False)
    print(f"[{run_name}] Tokenized train={len(train_ex):,}, val={len(val_ex):,} (prompt={prompt_variant})", flush=True)

    def _collate(exs: Sequence[Dict[str, Any]], idxs: Sequence[int]) -> Dict[str, torch.Tensor]:
        ml = max(len(exs[i]["input_ids"]) for i in idxs)
        ii, aa, ll, ww = [], [], [], []
        for i in idxs:
            b = exs[i]
            pn = ml - len(b["input_ids"])
            ii.append(b["input_ids"] + [pad_id] * pn)
            aa.append(b["attention_mask"] + [0] * pn)
            ll.append(b["labels"] + [-100] * pn)
            ww.append(b["loss_weights"] + [0.0] * pn)
        return {
            "input_ids": torch.tensor(ii, dtype=torch.long),
            "attention_mask": torch.tensor(aa, dtype=torch.long),
            "labels": torch.tensor(ll, dtype=torch.long),
            "loss_weights": torch.tensor(ww, dtype=torch.float32),
        }

    dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16
    device = "cuda" if torch.cuda.is_available() else "cpu"
    base_m = AutoModelForCausalLM.from_pretrained(BASE_QWEN_ID, revision=BASE_QWEN_REV, torch_dtype=dtype, attn_implementation="sdpa")
    base_m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    disable_peft_torchao()
    model = get_peft_model(base_m, LoraConfig(task_type=TaskType.CAUSAL_LM, r=16, lora_alpha=32, lora_dropout=0.05, target_modules="all-linear")).to(device)
    model.enable_input_require_grads()

    def _eval_v() -> Tuple[float, float]:
        model.eval()
        tw, tws, tch, tcc = 0.0, 0.0, 0, 0
        with torch.inference_mode():
            for bi in make_length_bucket_batches(val_ex, batch_size, shuffle=False):
                bt = _collate(val_ex, bi)
                with torch.amp.autocast("cuda", dtype=dtype, enabled=(device == "cuda")):
                    lg = model(input_ids=bt["input_ids"].to(device), attention_mask=bt["attention_mask"].to(device), use_cache=False).logits
                wl, _, ws, ch, cc = compute_weighted_loss(lg, bt["labels"].to(device), bt["loss_weights"].to(device))
                tw += float(wl.item()) * ws
                tws += ws
                tch += ch
                tcc += cc
        model.train()
        return tw / max(1e-6, tws), tch / max(1, tcc)

    steps_per_ep = math.ceil(len(train_ex) / batch_size)
    total_opt = max(1, math.ceil(steps_per_ep / grad_accum) * epochs)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sch = get_cosine_schedule_with_warmup(opt, max(10, int(0.06 * total_opt)), total_opt)

    best_vl, best_step = 1e9, 0
    g_step = 0
    opt.zero_grad(set_to_none=True)
    for ep in range(epochs):
        batches = make_length_bucket_batches(train_ex, batch_size, shuffle=True, seed=seed + ep)
        for bi, b_idxs in enumerate(batches, 1):
            bt = _collate(train_ex, b_idxs)
            with torch.amp.autocast("cuda", dtype=dtype, enabled=(device == "cuda")):
                lg = model(input_ids=bt["input_ids"].to(device), attention_mask=bt["attention_mask"].to(device), use_cache=False).logits
            wl, _, _, _, _ = compute_weighted_loss(lg, bt["labels"].to(device), bt["loss_weights"].to(device))
            (wl / grad_accum).backward()
            del lg, wl
            if bi % grad_accum == 0 or bi == len(batches):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sch.step()
                opt.zero_grad(set_to_none=True)
                g_step += 1
                if g_step % 125 == 0 or (ep == epochs - 1 and bi == len(batches)):
                    vl, vc = _eval_v()
                    tag = ""
                    if vl < best_vl:
                        best_vl, best_step = vl, g_step
                        shutil.rmtree(ckpt_dir, ignore_errors=True)
                        model.save_pretrained(ckpt_dir)
                        tag = " *BEST*"
                    print(f"  [{run_name} Step {g_step}/{total_opt}] val_loss={vl:.5f} val_cid_acc={vc:.4f}{tag} ({time.time() - t_s:.1f}s)", flush=True)

    del model, base_m, opt, sch
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    mb = AutoModelForCausalLM.from_pretrained(BASE_QWEN_ID, revision=BASE_QWEN_REV, torch_dtype=dtype)
    merged = PeftModel.from_pretrained(mb, ckpt_dir).merge_and_unload()
    shutil.rmtree(merged_dir, ignore_errors=True)
    os.makedirs(merged_dir, exist_ok=True)
    merged.save_pretrained(merged_dir, safe_serialization=True)
    tok.save_pretrained(merged_dir)
    finalize_qwen_model_dir(merged_dir, fetch_base_qwen_config(), ref_dir=merged_dir)
    del mb, merged
    gc.collect()
    return merged_dir, {"best_step": best_step, "best_val_loss": round(best_vl, 5), "elapsed_sec": round(time.time() - t_s, 1)}


def run_self_test() -> None:
    import tempfile

    class MockTok:
        eos_token = "<eos>"
        def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False):
            return f"<{'T' if enable_thinking else 'D'}:{msgs[0]['content']}>"
        def __call__(self, text, add_special_tokens=False, truncation=False, max_length=4096):
            return {"input_ids": [ord(c) % 64 for c in text][:max_length]}

    p = format_answer_prompt("Q?", [{"chunk_id": 104521, "title": "A", "text": "X"}, {"chunk_id": 104529, "title": "B", "text": "Y"}])
    ex = build_divergent_weighted_example(MockTok(), p, '{"answer":"東京","chunk_id":104521}', enable_thinking=True, think_trace="思考中")
    assert ex is not None and 0.5 in ex["loss_weights"] and 4.5 in ex["loss_weights"] and 1.5 in ex["loss_weights"]

    with tempfile.TemporaryDirectory() as tmpd:
        try:
            ensure_local_bm25_and_chunks(tmpd, download_if_missing=False)
            raise AssertionError("Expected FileNotFoundError for empty local_data")
        except FileNotFoundError:
            pass
        os.makedirs(os.path.join(tmpd, "data", "chunks"), exist_ok=True)
        os.makedirs(os.path.join(tmpd, "index", "bm25-sudachi-c"), exist_ok=True)
        open(os.path.join(tmpd, "data", "chunks", "chunks-000.jsonl"), "w").close()
        open(os.path.join(tmpd, "index", "chunk_offsets.npy"), "w").close()
        for fn in ("bm25_tf.npz", "bm25_doclen.npy", "bm25_vocab.txt"):
            open(os.path.join(tmpd, "index", "bm25-sudachi-c", fn), "w").close()
        ensure_local_bm25_and_chunks(tmpd, download_if_missing=False)

    print("PILOT_STEP14A_FRESH_08B_8K_SELF_TEST_PASSED", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 14 Pilot 14A: Clean Fresh 0.8B 8k Ablation")
    parser.add_argument("--real_ltr_v3_cache", default="/content/drive/MyDrive/llm2026-final/Productions20261118/Phase7_Next_Steps/answerer_v4_data/_ckpt/real_q2_ltr_v3_records.jsonl")
    parser.add_argument("--base_train", default="/content/drive/MyDrive/llm2026-final/Productions20261118/Phase7_Next_Steps/answerer_v2_data/p1_answerer_train.jsonl")
    parser.add_argument("--phase1i_pool", default="/content/drive/MyDrive/llm2026-final/Productions20261118/Phase1_Data_Synthesis/Phase1i_prepare_v3_train_pool/production_v3_train_splits/rag_ltr_train_pool.jsonl")
    parser.add_argument("--eval_b", default="/content/drive/MyDrive/llm2026-final/Productions20261118/Phase4_train_p3_q2_grpo/Phase4_train_p3_q2_grpo/rag_eval_1200.jsonl")
    parser.add_argument("--eval_nat", default="")
    parser.add_argument("--feat_pkl", default="/content/drive/MyDrive/llm2026-final/Productions20261118/Phase7_Next_Steps/step9_ltr_v3_data/step9b_features_full_train_18309929.pkl")
    parser.add_argument("--ltr_v3_bundle", default="/content/drive/MyDrive/llm2026-final/Productions20261118/Phase7_Next_Steps/step9_ltr_v3_full_out/ltr_v3_bundle.pkl")
    parser.add_argument("--step8_soup_dir", default="/content/drive/MyDrive/llm2026-final/Productions20261118/Phase7_Next_Steps/answerer_v3_grpo_model/soup_ans_v3_07_old_03")
    parser.add_argument("--local_data", default="/content/rag_data")
    parser.add_argument("--out_dir", default="/content/drive/MyDrive/llm2026-final/Productions20261118/Phase7_Next_Steps/pilot_step14a_fresh8k_out")
    parser.add_argument("--max_think_items", type=int, default=2000)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--grad_accum", type=int, default=4)
    parser.add_argument("--skip_think", action="store_true")
    parser.add_argument("--download_if_missing", action="store_true", help="Auto-download chunks & BM25 index if missing (default ON unless --no_download)")
    parser.add_argument("--no_download", action="store_true", help="Fail instead of downloading missing chunks/BM25 index into --local_data")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--self_test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        run_self_test()
        return

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    random.seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)
    ensure_local_bm25_and_chunks(args.local_data, download_if_missing=not args.no_download)
    eval_nat_path = args.eval_nat or resolve_existing_path([
        "/content/drive/MyDrive/llm2026-final/Productions20261118/Phase7_Next_Steps/features_natural_core/natural_qa_matched_v1/eval_natural_core.jsonl",
        "/content/drive/MyDrive/llm2026-final/Productions20261118/Phase7_Next_Steps/natural_qa_matched_v1/eval_natural_core.jsonl",
    ])
    forb_titles = extract_eval_titles([args.eval_b, eval_nat_path])

    tr_recs, va_recs, prep_sm = assemble_clean_8k_pool(
        args.real_ltr_v3_cache, args.base_train, args.phase1i_pool, args.local_data, forb_titles, seed=args.seed,
    )
    print(f"[Pilot14A] Clean 8k pool summary: {json.dumps(prep_sm, ensure_ascii=False)}", flush=True)

    think_traces: Dict[str, str] = {}
    think_cache_path = os.path.join(args.out_dir, "think_traces_cache.json")
    if not args.skip_think:
        if os.path.isfile(think_cache_path):
            with open(think_cache_path, encoding="utf-8") as f:
                think_traces = json.load(f)
            print(f"[Pilot14A:ThinkGen] Loaded cached <think> traces: {len(think_traces):,} from {think_cache_path}", flush=True)
        else:
            think_traces = self_generate_verified_think_traces(tr_recs, max_items=args.max_think_items, seed=args.seed)
            with open(think_cache_path, "w", encoding="utf-8") as f:
                json.dump(think_traces, f, ensure_ascii=False)

    variants_cfg = [
        ("Fresh8k_Direct_P0", "p0_current", None, True),
        ("Fresh8k_Footer_Sandwich", "p3_footer_sandwich", None, False),
    ]
    if think_traces:
        variants_cfg.append(("Fresh8k_ThinkSwitch", "p0_current", think_traces, True))

    trained_dirs: List[Tuple[str, str, str, bool]] = []
    train_infos: Dict[str, Any] = {}
    for vname, pvar, ttr, can_soup in variants_cfg:
        mdir, info = train_fresh_08b_variant(
            vname, tr_recs, va_recs, pvar, ttr, args.out_dir,
            batch_size=args.batch_size, grad_accum=args.grad_accum, seed=args.seed,
        )
        trained_dirs.append((vname, mdir, pvar, can_soup))
        train_infos[vname] = info

    # Build 50/50 Soups with Step8_Soup for p0_current compatible models
    eval_candidates: List[Tuple[str, str, str]] = [(v, d, pv) for v, d, pv, _ in trained_dirs]
    if os.path.isdir(args.step8_soup_dir):
        base_cond_cfg = fetch_base_qwen_config()
        m_s8 = AutoModelForCausalLM.from_pretrained(args.step8_soup_dir, torch_dtype=torch.bfloat16)
        sd_s8 = {k: v.detach().cpu().clone() for k, v in m_s8.state_dict().items()}
        del m_s8
        for vname, mdir, pvar, can_soup in trained_dirs:
            if not can_soup:
                continue
            m_n = AutoModelForCausalLM.from_pretrained(mdir, torch_dtype=torch.bfloat16)
            tok_n = AutoTokenizer.from_pretrained(mdir)
            sd_n = {k: v.detach().cpu().clone() for k, v in m_n.state_dict().items()}
            blended, _ = interpolate_state_dicts(sd_n, sd_s8, alpha_new=0.50)
            sdir = os.path.join(args.out_dir, f"{vname.lower()}_soup50")
            shutil.rmtree(sdir, ignore_errors=True)
            os.makedirs(sdir, exist_ok=True)
            m_n.load_state_dict(blended, strict=False)
            m_n.save_pretrained(sdir, safe_serialization=True)
            tok_n.save_pretrained(sdir)
            finalize_qwen_model_dir(sdir, base_cond_cfg, ref_dir=mdir)
            del m_n, sd_n
            eval_candidates.append((f"{vname}_Soup50", sdir, pvar))
        del sd_s8
        gc.collect()

    # Full 1,650-item Dual-Axis vLLM evaluation
    with open(args.feat_pkl, "rb") as f:
        cache = pickle.load(f)
    with open(args.ltr_v3_bundle, "rb") as f:
        ltr_bundle = pickle.load(f)
    eval_b = [it for it in cache["items"] if it.get("_split") == "eval_b"]
    eval_a = [it for it in cache["items"] if it.get("_split") == "eval_a"]
    eval_all = eval_b + eval_a
    eval_qids = [it["q_id"] for it in eval_all]
    n_b = len(eval_b)
    ranked_by_qid = score_and_select_ltr_v3_bundle(ltr_bundle, cache["rows_by_qid"], cache["pair_candidates_by_qid"], qids_subset=eval_qids)

    from benchmark_rag_retrieval import ChunkStore

    store = ChunkStore(os.path.join(args.local_data, "data", "chunks"), os.path.join(args.local_data, "index"))
    all_cids = sorted({c for q in eval_qids for c in ranked_by_qid.get(q, [])})
    cmap = {int(c["chunk_id"]): c for c in store.get_chunks(all_cids)}
    store.close()

    prompt_cache: Dict[str, Tuple[List[str], List[List[Dict[str, Any]]]]] = {}
    for pvar in {pv for _, _, pv in eval_candidates}:
        ps, cs = [], []
        for it in eval_all:
            ctxs = [cmap[c] for c in ranked_by_qid.get(it["q_id"], []) if c in cmap]
            ps.append(format_prompt_variant(it["question"], ctxs, pvar))
            cs.append(ctxs)
        prompt_cache[pvar] = (ps, cs)

    eval_results: Dict[str, Any] = {}
    for label, mdir, pvar in eval_candidates:
        ps, cs = prompt_cache[pvar]
        outs = generate_answerer_outputs_v2(mdir, None, ps, cs, dtype_str="bfloat16", max_new_tokens=128, gpu_memory_utilization=0.55)
        ax_b = score_axis_predictions(eval_b, outs[:n_b], group_key="q_type")
        ax_a = score_axis_predictions(eval_a, outs[n_b:], group_key="synthesis_source")
        sm = summarize_dual_metrics(ax_a, ax_b)
        eval_results[label] = {"model_dir": mdir, "prompt_variant": pvar, "summary": sm, "axis_a": ax_a, "axis_b": ax_b}
        print(
            f"  [{label:26s}] joint={sm['dual_joint']:.4f} | EM={sm['dual_em']:.4f} CID={sm['dual_prim_cid']:.4f} | "
            f"AxA=({sm['ax_a_em']:.4f}/{sm['ax_a_cid']:.4f}) | AxB=({sm['ax_b_em']:.4f}/{sm['ax_b_cid']:.4f}, "
            f"bs={sm['ax_b_bs_em']:.4f}, cd={sm['ax_b_cmp_cd_em']:.4f}/{sm['ax_b_cmp_cd_cid']:.4f})",
            flush=True,
        )

    out_json = os.path.join(args.out_dir, "pilot_step14a_fresh8k_summary.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(
            {"prep_summary": prep_sm, "train_infos": train_infos, "think_traces_kept": len(think_traces), "eval_results": eval_results, "elapsed_sec": round(time.time() - t0, 2)},
            f, ensure_ascii=False, indent=2,
        )
    print(f"\n[Done] Pilot 14A complete ({time.time() - t0:.1f}s) -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
