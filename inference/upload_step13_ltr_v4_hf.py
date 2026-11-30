#!/usr/bin/env python3
"""
Upload Step 13.1/13.2/13.4 Retrieval v4 Assets (`FT-BGE`, `Pair-Primary-CE`, `LTR v4 bundle`)
to Hugging Face safely (under `v4_assets/` without disturbing prior pinned commits) and
build a T4-ready submission notebook from `rag_baseline_phase10_step10_best_hf.ipynb`.

Preserves competition-locked cells (`[step7.2 generator]`, `[step8.1 generation]`) byte-for-byte!
Supports BOTH:
  - Right now: Old Champion Answerer (`f78c58c1...`, `p0_current`) + New `LTR_v4_KNIT_Slot33` (`C3`)
  - Later (Step 14): `--model_dir <step14_dir> --prompt_variant p3_footer_sandwich`

Compliance (Rule 6.2): Never prints or logs raw QA text, titles, or chunk contents.
"""

import argparse
import ast
import json
import os
import re
import shutil
import sys
import tempfile
from typing import Optional

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
HANDOFF_SCRIPTS_DIR = "/content/drive/MyDrive/llm2026-final/antigravity20261118/0_handoff/scripts"
for _p in (SCRIPT_DIR, HANDOFF_SCRIPTS_DIR, os.path.abspath(os.path.join(SCRIPT_DIR, "..", "..", "antigravity20261118", "0_handoff", "scripts"))):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

from train_answerer_v2_step6 import finalize_qwen_model_dir  # noqa: E402
from upload_phase6_hf import fetch_base_qwen_config  # noqa: E402


DEFAULT_CHAMP_ANS_REV = "f78c58c1faf1257ef55bfd6726131880ea8264fc"
DEFAULT_FT_BGE_DIR = "/content/drive/MyDrive/llm2026-final/Productions20261118/Phase7_Next_Steps/step13_1_full_bge_out/best_ft_bge_reranker"
DEFAULT_PAIR_CE_DIR = "/content/drive/MyDrive/llm2026-final/Productions20261118/Phase7_Next_Steps/step13_2_full_pair_ce_out/best_pair_primary_ce"
DEFAULT_LTR_V4_BUNDLE = "/content/drive/MyDrive/llm2026-final/Productions20261118/Phase7_Next_Steps/step13_ltr_v4_out/ltr_v4_bundle.pkl"
DEFAULT_ANS_REPO = "haruaki-lab/qwen3.5-0.8b-rag-answerer"
DEFAULT_Q2_REPO = "haruaki-lab/qwen3.5-0.8b-rag-q2-generator"
DEFAULT_BGE_REPO = "haruaki-lab/bge-reranker-v2-m3-for-multihop"
DEFAULT_BASE_NB = "/content/drive/MyDrive/Colab Notebooks/rag_baseline_phase10_step10_best_hf.ipynb"
DEFAULT_OUT_NB = "/content/drive/MyDrive/Colab Notebooks/rag_baseline_phase13_ltr_v4_old_ans_hf.ipynb"
STEP7_Q2_REV = "183099297f3c5067c931ca77b379268d9c9645b3"

P3_FOOTER_SANDWICH_ANSWER_PROMPT = r'''def answer_prompt(question, contexts):
    context_text = "\n\n".join(
        f"[chunk_id={int(c['chunk_id'])}] {c['title']}\n{c['text']}\n[/chunk_id={int(c['chunk_id'])}]"
        for c in contexts
    )
    return (
        "次の資料だけを根拠に質問に答えてください。資料から答えを確定できない場合は"
        "answer を「資料からは特定できません」、chunk_id を null としてください。\n"
        "回答の説明は含めず、JSONだけを返してください。キーは answer と chunk_id の2つです。"
        "answer は短い回答文字列、chunk_id は回答の根拠として最も直接的な資料の chunk_id(整数)を1つだけにしてください。\n"
        "複数の資料から答えを導く場合、最終的な答えそのものが書かれた資料の chunk_id を選び、比較問題では答えとなる側の資料の chunk_id を選んでください。\n"
        '形式: {"answer":"回答文字列","chunk_id":整数}\n\n'
        f"質問: {question}\n\n資料:\n{context_text}\n\n質問: {question}"
    )'''


STEP13_C3_LTR_V4_CELL21_CODE = r'''# [step5.1 pipeline]
# Step 13 C3 + Full FT-BGE + Asymmetric Pair-Primary-CE + LTR_v4_KNIT_Slot33
from collections import Counter, defaultdict
import gc
import os
import pickle
import re
import time
import unicodedata
import numpy as np
import torch

W_RRF = {"bm25": 2.2, "bge": 1.3, "ruri": 1.0}
PASS1_CANDIDATES = 100
PASS2_TOP_K = 80
PASS2_RERANK_CANDIDATES = 80
PASS2_MERGE_CAP = 140
P1_PROMPT_TITLE_CAP = 2
PAIR_CE_TOP_M = 24
PAIR_CE_REV_TOP_M = 16
CONTEXT_TOP_K = 7
PASS1_ONLY_TOP_K = 5
USE_L_PLUS_K10_CAP6 = False
L_PLUS_P2_K = 10
L_PLUS_CAP_K = 6
L_PLUS_CE_DROP_THRESH = -2.5
L_PLUS_PAIR_PROB_THRESH = 0.40
L_PLUS_RURI_BS = 96

_OPEN_BRACKETS = set("「『（(")
_CLOSE_BRACKETS = set("」』）)")
_LPLUS_GENERIC_TITLES = {
    "日本", "世界", "アメリカ", "アメリカ合衆国", "中国", "東京", "東京都", "大阪",
    "大阪府", "京都", "歴史", "地理", "音楽", "映画", "テレビ", "アニメ", "漫画",
    "スポーツ", "野球", "サッカー", "大学", "高校", "経済", "政治", "文化",
    "英語", "日本語", "一覧", "概要", "その他", "監督", "俳優", "作品", "人物",
}

Q2_INSTRUCTION = (
    "質問に答えるために、1回目の検索結果（上位チャンク）を踏まえて、"
    "不足している情報を補うための2回目の検索クエリを1つだけ生成してください。"
    "上位チャンクにすでに必要な情報がすべて揃っている場合は「NONE」とだけ出力してください。"
)

_DISAMBIG_RE = re.compile(r"\s*[（\(][^（\(\)）]{1,24}[）\)]$")
_SENT_SPLIT_RE = re.compile(r"(?<=[。！？\n])")

PHASE5_30_FEATURE_NAMES = [
    "pass2_active", "p1_rrf", "p1_rrf_z", "p2_rrf", "p2_rrf_z",
    "p1_hit_count", "p2_hit_count",
    "p1_rerank_ruri_z", "p1_rerank_bge_z", "p1_rb_mean_z", "p1_rb_max_z", "p1_rb_min_z", "p1_gap_top1", "p1_gap_top2", "p1_rr",
    "p2_rerank_ruri_z", "p2_rerank_bge_z", "p2_rb_mean_z", "p2_rb_max_z", "p2_gap_top1", "p2_rr",
    "max_p1_p2_rb", "mean_p1_p2_rb", "p2_minus_p1_rb", "is_pass2_specialist",
    "q1_tok_overlap", "q2_tok_overlap", "max_q_tok_overlap", "title_in_q1", "text_len_log",
]

V4_PAIR_FEATURE_NAMES = [
    "same_title", "p1_rb_c1", "p2_rb_c2", "p1_ruri_raw_c1", "p2_ruri_raw_c2", "p1_bge_raw_c1", "p2_bge_raw_c2",
    "rescov_ruri", "rescov_bge", "rescov_qwen", "rescov_mean",
    "dspan_ruri", "dspan_bge", "dspan_qwen", "dspan_mean",
    "pure_bridge_cnt", "q2_bridge_ov", "c1_ment_c2", "c2_ment_c1",
    "pair_ce_score", "pair_ce_delta", "pair_ce_rev", "pair_ce_max", "pair_ce_asym",
]

V4_EXTRA_NODE_BASE_18 = [
    "p1_rerank_ruri_raw", "p1_rerank_bge_raw", "p2_rerank_ruri_raw", "p2_rerank_bge_raw",
    "within_title_rank", "same_title_count", "title_in_q2", "title_in_p1_top3",
    "q1_ruri_sim", "q1_bge_sim", "q1_qwen_sim", "q1_qwen_sim_z", "q1_dense_spread",
    "q2_ruri_sim", "q2_bge_sim", "q2_qwen_sim", "q2_qwen_sim_z", "q2_dense_spread",
]


def _clean_title(raw):
    t = unicodedata.normalize("NFKC", str(raw or "")).strip().replace("\r\n", "\n").replace("\r", "\n")
    c = _DISAMBIG_RE.sub("", t).strip()
    return c or t


def _format_q2_prompt(question, top_chunks):
    lines = []
    for i, c in enumerate(top_chunks, 1):
        title = (c.get("title") or "").strip()
        text = (c.get("text") or "").strip()[:360]
        lines.append(f"[{i}] {title}\n{text}")
    return f"{Q2_INSTRUCTION}\n\n# 質問\n{question}\n\n# 1回目の検索結果（上位チャンク）\n" + "\n\n".join(lines)


def _normalize_q2(raw_text):
    lines = [ln.strip() for ln in (raw_text or "").splitlines() if ln.strip()]
    s = lines[0] if lines else "NONE"
    up = s.upper()
    if not s or up == "NONE" or up.startswith("NONE ") or ("不要" in s and len(s) <= 8):
        return "NONE"
    return s


def _weighted_rrf(results_by_retriever, weights, k=RRF_K):
    scores = defaultdict(float)
    for rname, lst in results_by_retriever.items():
        w = float(weights.get(rname, 1.0))
        for rank, (cid, _) in enumerate(lst, 1):
            scores[int(cid)] += w / (k + rank)
    return sorted(scores.items(), key=lambda x: (-x[1], x[0]))


def _merge_ranked_cids(lists, cap):
    out, seen = [], set()
    max_len = max((len(lst) for lst in lists), default=0)
    for rk in range(max_len):
        for lst in lists:
            if rk < len(lst):
                c = int(lst[rk])
                if c not in seen:
                    seen.add(c)
                    out.append(c)
                    if len(out) >= cap:
                        return out
    return out


def _z_map(score_map):
    if not score_map:
        return {}
    vals = np.array(list(score_map.values()), dtype=np.float64)
    mean = float(vals.mean())
    std = float(vals.std()) or 1.0
    return {k: (v - mean) / std for k, v in score_map.items()}


def _z_arr(arr):
    arr = np.asarray(arr, dtype=np.float64)
    if arr.size == 0:
        return arr
    std = float(arr.std())
    return np.zeros_like(arr) if std < 1e-9 else (arr - float(arr.mean())) / std


def _pick_p1_top4_for_q2(ranked_p1, chunk_map, title_cap=P1_PROMPT_TITLE_CAP):
    if title_cap <= 0:
        return list(ranked_p1[:4])
    top4, t_cnt = [], Counter()
    for c in ranked_p1:
        t = (chunk_map.get(c, {}).get("title") or "")
        if t and t_cnt[t] >= title_cap:
            continue
        top4.append(c)
        if t:
            t_cnt[t] += 1
        if len(top4) >= 4:
            break
    if len(top4) < 4:
        for c in ranked_p1:
            if c not in top4:
                top4.append(c)
                if len(top4) >= 4:
                    break
    return top4


def _pick_disjoint_p1_top4(ranked_p1, chunk_map, exclude_titles, title_cap=1, top_n=4):
    sel, tcnt = [], {}
    for cid in ranked_p1:
        c = chunk_map.get(int(cid))
        if not c:
            continue
        ct = _clean_title(c.get("title", ""))
        if ct and ct in exclude_titles:
            continue
        if title_cap > 0 and ct:
            if tcnt.get(ct, 0) >= title_cap:
                continue
            tcnt[ct] = tcnt.get(ct, 0) + 1
        sel.append(c)
        if len(sel) >= top_n:
            return sel
    seen = {int(c["chunk_id"]) for c in sel}
    for cid in ranked_p1:
        ic = int(cid)
        if ic not in seen and ic in chunk_map:
            ct = _clean_title(chunk_map[ic].get("title", ""))
            if ct and ct in exclude_titles:
                continue
            sel.append(chunk_map[ic])
            seen.add(ic)
            if len(sel) >= top_n:
                break
    return sel


def _generate_q2_queries(model_path, prompts, batch_size=16, max_new_tokens=48):
    if not prompts:
        return []
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_path, revision=globals().get("Q2_MODEL_REVISION"))
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    device = pick_device()
    dtype = torch.float32 if device == "cpu" else torch.float16
    mdl = AutoModelForCausalLM.from_pretrained(
        model_path, revision=globals().get("Q2_MODEL_REVISION"), dtype=dtype
    ).to(device).eval()

    unique_p = list(dict.fromkeys(prompts))
    formatted = []
    for p in unique_p:
        msgs = [{"role": "user", "content": p}]
        try:
            formatted.append(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False))
        except TypeError:
            formatted.append(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))

    order = sorted(range(len(formatted)), key=lambda i: len(formatted[i]))
    u_outputs = [""] * len(formatted)
    with torch.inference_mode():
        for i in range(0, len(order), batch_size):
            idxs = order[i:i + batch_size]
            enc = tok([formatted[k] for k in idxs], padding=True, truncation=True, max_length=1536, return_tensors="pt").to(device)
            in_len = enc["input_ids"].shape[1]
            gen_ids = mdl.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tok.pad_token_id)
            for b_i, orig_idx in enumerate(idxs):
                u_outputs[orig_idx] = _normalize_q2(tok.decode(gen_ids[b_i, in_len:], skip_special_tokens=True))
    mp = {p: o for p, o in zip(unique_p, u_outputs)}
    del mdl, tok
    free_gpu()
    return [mp[p] for p in prompts]


class _ShardedMmapEmbeddings:
    def __init__(self, index_dir):
        files = sorted(
            (int(m.group(1)), name)
            for name in os.listdir(index_dir)
            for m in [re.fullmatch(r"emb_(\d+)\.npy", name)]
            if m
        )
        if not files:
            raise FileNotFoundError("No emb_*.npy shards in " + index_dir)
        self.shards = []
        offset, dim = 0, 0
        for _, fname in files:
            arr = np.load(os.path.join(index_dir, fname), mmap_mode="r")
            dim = int(arr.shape[1])
            end = offset + int(arr.shape[0])
            self.shards.append((offset, end, arr))
            offset = end
        self.total_rows = offset
        self.dim = dim
        self.starts = np.array([s for s, _, _ in self.shards], dtype=np.int64)

    def fetch(self, cids):
        out = np.zeros((len(cids), self.dim), dtype=np.float32)
        if not cids:
            return out
        c_arr = np.asarray(cids, dtype=np.int64)
        valid = (c_arr >= 0) & (c_arr < self.total_rows)
        if not valid.any():
            return out
        s_idxs = np.searchsorted(self.starts, c_arr[valid], side="right") - 1
        orig_positions = np.where(valid)[0]
        for shard_i in np.unique(s_idxs):
            mask = s_idxs == shard_i
            start, _, arr = self.shards[int(shard_i)]
            local_ids = c_arr[orig_positions[mask]] - start
            out[orig_positions[mask]] = np.asarray(arr[local_ids], dtype=np.float32)
        return out


def _compute_centered_residual_features(q1_vec, c1_vecs, c2_vecs, pool_vecs):
    n_p = c1_vecs.shape[0]
    if n_p == 0:
        z = np.zeros(0, dtype=np.float32)
        return z, z, z, z
    mu = pool_vecs.mean(axis=0, keepdims=True) if pool_vecs.shape[0] > 0 else np.zeros((1, q1_vec.shape[0]), dtype=np.float32)
    q1_c = q1_vec.reshape(1, -1) - mu
    q1_c /= np.linalg.norm(q1_c, axis=1, keepdims=True) + 1e-8
    v1 = c1_vecs - mu
    v1 /= np.linalg.norm(v1, axis=1, keepdims=True) + 1e-8
    v2 = c2_vecs - mu
    v2 /= np.linalg.norm(v2, axis=1, keepdims=True) + 1e-8
    sim1 = (v1 * q1_c).sum(axis=1)
    sim2 = (v2 * q1_c).sum(axis=1)
    proj1 = np.maximum(0.0, sim1)[:, None] * v1
    r = q1_c - proj1
    r /= np.linalg.norm(r, axis=1, keepdims=True) + 1e-8
    res_cov = (r * v2).sum(axis=1)
    dot12 = (v1 * v2).sum(axis=1, keepdims=True)
    v2_orth = v2 - dot12 * v1
    v2_norm = np.linalg.norm(v2_orth, axis=1, keepdims=True)
    u2 = np.where(v2_norm > 1e-6, v2_orth / (v2_norm + 1e-8), 0.0)
    proj_u2 = (u2 * q1_c).sum(axis=1)
    span_norm = np.sqrt(np.clip(sim1 ** 2 + proj_u2 ** 2, 0.0, 1.0 + 1e-6))
    delta_span = span_norm - np.maximum(sim1, sim2)
    return res_cov.astype(np.float32), delta_span.astype(np.float32), sim1.astype(np.float32), sim2.astype(np.float32)


def _pack_pair_ce_passage(c1_obj, c2_obj, bridge_toks, max_c1_chars=280):
    t1, txt1 = c1_obj.get("title", ""), c1_obj.get("text", "")
    sents = [s.strip() for s in _SENT_SPLIT_RE.split(txt1) if s.strip()]
    picked = [sents[0]] if sents else []
    c2_base = _clean_title(c2_obj.get("title", ""))
    for s in sents[1:]:
        if (c2_base and len(c2_base) >= 2 and c2_base in s) or any(bt in s for bt in bridge_toks):
            picked.append(s)
            if len(" ".join(picked)) >= max_c1_chars:
                break
    c1_packed = f"{t1}\n" + (" ".join(picked)[:max_c1_chars] if picked else txt1[:max_c1_chars])
    return f"{c1_packed}\n関連資料: {c2_obj.get('title', '')}\n{c2_obj.get('text', '')}"


def _build_X30_and_aux(rows, ruri_weight=0.55):
    n = len(rows)
    w_r = float(ruri_weight)
    w_b = 1.0 - w_r
    cids = np.array([int(r["chunk_id"]) for r in rows], dtype=np.int64)
    p2_act_bool = float(rows[0]["pass2_active"]) > 0.5
    p2_act_arr = np.full(n, 1.0 if p2_act_bool else 0.0, dtype=np.float64)
    p1_rrf_arr = np.array([float(r["p1_rrf"]) for r in rows], dtype=np.float64)
    p2_rrf_arr = np.array([float(r["p2_rrf"]) for r in rows], dtype=np.float64) if p2_act_bool else np.zeros(n, dtype=np.float64)
    p1_rrf_z = _z_arr(p1_rrf_arr)
    p2_rrf_z = _z_arr(p2_rrf_arr) if p2_act_bool else np.zeros(n, dtype=np.float64)
    p1_hits = np.array([float(r["p1_hit_count"]) for r in rows], dtype=np.float64)
    p2_hits = np.array([float(r["p2_hit_count"]) for r in rows], dtype=np.float64) if p2_act_bool else np.zeros(n, dtype=np.float64)
    p1_rz = np.array([float(r["p1_rerank_ruri_z"]) for r in rows], dtype=np.float64)
    p1_bz = np.array([float(r["p1_rerank_bge_z"]) for r in rows], dtype=np.float64)
    p1_rb = w_r * p1_rz + w_b * p1_bz
    p1_max, p1_min = np.maximum(p1_rz, p1_bz), np.minimum(p1_rz, p1_bz)
    sp1 = np.sort(p1_rb)[::-1]
    p1_gap1 = p1_rb - (sp1[0] if n >= 1 else 0.0)
    p1_gap2 = p1_rb - (sp1[1] if n >= 2 else (sp1[0] if n >= 1 else 0.0))
    p1_rr = 1.0 / (np.argsort(np.argsort(-p1_rb)) + 1.0)
    if p2_act_bool:
        p2_rz = np.array([float(r["p2_rerank_ruri_z"]) for r in rows], dtype=np.float64)
        p2_bz = np.array([float(r["p2_rerank_bge_z"]) for r in rows], dtype=np.float64)
        p2_rb = w_r * p2_rz + w_b * p2_bz
        p2_max = np.maximum(p2_rz, p2_bz)
        sp2 = np.sort(p2_rb)[::-1]
        p2_gap1 = p2_rb - (sp2[0] if n >= 1 else 0.0)
        p2_rr = 1.0 / (np.argsort(np.argsort(-p2_rb)) + 1.0)
        max_rb, mean_rb = np.maximum(p1_rb, p2_rb), 0.5 * (p1_rb + p2_rb)
        p2_minus_p1 = p2_rb - p1_rb
        is_p2_spec = ((p2_rb > 0.5) & (p1_rb < 0.0)).astype(np.float64)
    else:
        p2_rz, p2_bz, p2_rb, p2_max = p1_rz.copy(), p1_bz.copy(), p1_rb.copy(), p1_max.copy()
        p2_gap1, p2_rr = p1_gap1.copy(), p1_rr.copy()
        max_rb, mean_rb = p1_rb.copy(), p1_rb.copy()
        p2_minus_p1, is_p2_spec = np.zeros(n, dtype=np.float64), np.zeros(n, dtype=np.float64)
    q1_ov = np.array([float(r["q1_tok_overlap"]) for r in rows], dtype=np.float64)
    q2_ov = np.array([float(r["q2_tok_overlap"]) for r in rows], dtype=np.float64) if p2_act_bool else np.zeros(n, dtype=np.float64)
    max_ov = np.maximum(q1_ov, q2_ov)
    t_in_q1 = np.array([float(r["title_in_q1"]) for r in rows], dtype=np.float64)
    tlen_log = np.log1p(np.maximum(0.0, np.array([float(r.get("text_len", 0.0)) for r in rows], dtype=np.float64)))
    title_ids = np.array([int(r.get("title_group_id", -1 - idx)) for idx, r in enumerate(rows)], dtype=np.int64)
    X30 = np.column_stack([
        p2_act_arr, p1_rrf_arr, p1_rrf_z, p2_rrf_arr, p2_rrf_z, p1_hits, p2_hits,
        p1_rz, p1_bz, p1_rb, p1_max, p1_min, p1_gap1, p1_gap2, p1_rr,
        p2_rz, p2_bz, p2_rb, p2_max, p2_gap1, p2_rr,
        max_rb, mean_rb, p2_minus_p1, is_p2_spec, q1_ov, q2_ov, max_ov, t_in_q1, tlen_log,
    ])
    aux = {
        "pass2_active": p2_act_bool,
        "p1_rb": p1_rb,
        "p2_rb": p2_rb,
        "title_ids": title_ids,
        "p1_rrf_map": {int(r["chunk_id"]): float(r.get("p1_rrf", 0.0)) for r in rows},
        "p2_rrf_map": {int(r["chunk_id"]): float(r.get("p2_rrf", 0.0)) for r in rows},
    }
    return cids, X30, aux


def _slot_rank_33(cids, s_ens, aux):
    p2_active = aux["pass2_active"]
    sel, seen = [], set()
    if not p2_active:
        for j in np.argsort(-s_ens):
            j = int(j)
            if j not in seen:
                sel.append(j); seen.add(j)
        return [int(cids[j]) for j in sel]
    s1_b = 0.65 * _z_arr(s_ens) + 0.35 * _z_arr(aux["p1_rb"])
    s2_b = 0.65 * _z_arr(s_ens) + 0.35 * _z_arr(aux["p2_rb"])
    for j in np.argsort(-s1_b):
        if len(sel) >= 3: break
        j = int(j)
        if j not in seen: sel.append(j); seen.add(j)
    p2_p = 0
    for j in np.argsort(-s2_b):
        if p2_p >= 3: break
        j = int(j)
        if j not in seen: sel.append(j); seen.add(j); p2_p += 1
    for j in np.argsort(-s_ens):
        j = int(j)
        if j not in seen: sel.append(j); seen.add(j)
    return [int(cids[j]) for j in sel]


def _order_as_slot33(selected_cids, cids, s_node, aux):
    sel_set = set(int(c) for c in selected_cids)
    full_slot = _slot_rank_33(cids, s_node, aux)
    ordered = [c for c in full_slot if c in sel_set]
    for c in selected_cids:
        if int(c) not in ordered:
            ordered.append(int(c))
    return ordered[: len(selected_cids)]


def _surgical_slot_select(cids, s_node, aux, pair_recs, pair_probs, tau_bridge=0.45, p2_k=7):
    p2_act = bool(aux.get("pass2_active", False))
    base_slot = _slot_rank_33(cids, s_node, aux)
    if not p2_act or len(base_slot) <= 5:
        return base_slot[: (p2_k if p2_act else 5)]
    score_map = {int(cids[i]): float(s_node[i]) for i in range(len(cids))}
    s_vals = np.array(list(score_map.values()), dtype=np.float64)
    span = max(1e-6, float(s_vals.max() - s_vals.min()))
    s_norm = {c: (v - float(s_vals.min())) / span for c, v in score_map.items()}
    core = list(base_slot[:5])
    core_set = set(core)
    best_partners = defaultdict(float)
    for pi, pr in enumerate(pair_recs):
        w = float(pair_probs[pi])
        if w < tau_bridge:
            continue
        c1, c2 = int(pr["c1"]), int(pr["c2"])
        if c1 in core[:4] and c2 not in core_set:
            best_partners[c2] = max(best_partners[c2], 0.65 * w + 0.35 * s_norm.get(c2, 0.0))
        if c2 in core[:4] and c1 not in core_set:
            best_partners[c1] = max(best_partners[c1], 0.65 * w + 0.35 * s_norm.get(c1, 0.0))
    rescue = [c for c, _ in sorted(best_partners.items(), key=lambda kv: (-kv[1], kv[0])) if c not in core_set]
    merged7 = list(core)
    for c in rescue + base_slot[5:]:
        if c not in merged7:
            merged7.append(c)
        if len(merged7) >= 7:
            break
    if p2_k <= 7:
        return _order_as_slot33(merged7[:7], cids, s_node, aux)
    merged_ext = list(merged7)
    for c in rescue + base_slot[5:]:
        if c not in merged_ext:
            merged_ext.append(c)
        if len(merged_ext) >= p2_k:
            break
    return _order_as_slot33(merged_ext[:p2_k], cids, s_node, aux)


def _split_sentences_with_spans(text, max_bracket_chars=160):
    if not text:
        return []
    spans = []
    n = len(text)
    depth = 0
    bracket_open_pos = -1
    start = 0
    i = 0
    while i < n:
        ch = text[i]
        if ch in _OPEN_BRACKETS:
            if depth == 0:
                bracket_open_pos = i
            depth += 1
        elif ch in _CLOSE_BRACKETS and depth > 0:
            depth -= 1
        if depth > 0 and (i - bracket_open_pos > max_bracket_chars or text[i:i + 2] == "\n\n"):
            depth = 0
        is_end = False
        if ch == "\n" and depth == 0:
            is_end = True
        elif ch in "。！？" and depth == 0:
            while i + 1 < n and text[i + 1] in "。！？」』）)":
                i += 1
            is_end = True
        if is_end:
            end = i + 1
            if text[start:end].strip():
                spans.append((start, end))
            start = end
            depth = 0
        i += 1
    if start < n and text[start:n].strip():
        spans.append((start, n))
    return spans


def _build_chunk_windows(chunk, win_size=2):
    title = str(chunk.get("title") or "")
    text = str(chunk.get("text") or "")
    spans = _split_sentences_with_spans(text)
    if len(spans) <= win_size:
        idxs = tuple(range(len(spans)))
        return spans, ([idxs] if idxs else []), ([f"{title}\n{text}"] if idxs else [])
    win_idxs, win_texts = [], []
    for st in range(len(spans) - win_size + 1):
        idxs = tuple(range(st, st + win_size))
        s_a, s_b = spans[st][0], spans[st + win_size - 1][1]
        win_idxs.append(idxs)
        win_texts.append(f"{title}\n{text[s_a:s_b].strip()}")
    return spans, win_idxs, win_texts


def _reconstruct_verbatim(text, spans, kept_indices):
    if not kept_indices or not spans:
        return text
    uniq = sorted({int(i) for i in kept_indices if 0 <= int(i) < len(spans)})
    if not uniq or len(uniq) == len(spans):
        return text
    parts = []
    grp_start = grp_prev = uniq[0]
    for idx in uniq[1:]:
        if idx == grp_prev + 1:
            grp_prev = idx
        else:
            seg = text[spans[grp_start][0]:spans[grp_prev][1]].strip()
            if seg:
                parts.append(seg)
            grp_start = grp_prev = idx
    seg = text[spans[grp_start][0]:spans[grp_prev][1]].strip()
    if seg:
        parts.append(seg)
    return "\n".join(parts) if parts else text


def _select_pruned_chunk_text_v2(
    chunk, spans, win_idxs, q1_scores, q2_scores_list, win_size=2,
    bridge_terms=None, keep_lead=False, score_threshold=None, margin_delta=0.0, allow_drop_chunk=False,
):
    text = str(chunk.get("text") or "")
    if not spans or not win_idxs:
        return text
    all_score_arrs = [q1_scores] + [s for s in q2_scores_list if len(s) == len(win_idxs)]
    max_per_win = np.max(np.stack(all_score_arrs, axis=0), axis=0)
    if allow_drop_chunk and score_threshold is not None and float(np.max(max_per_win)) < score_threshold:
        return None
    if len(spans) <= win_size:
        return text
    kept = set()
    if keep_lead:
        kept.add(0)
    for q_idx, sc_arr in enumerate(all_score_arrs):
        best_i = int(np.argmax(sc_arr))
        best_v = float(sc_arr[best_i])
        if q_idx == 0 or score_threshold is None or best_v >= score_threshold:
            kept.update(win_idxs[best_i])
            if margin_delta > 0.0:
                for wi, v in enumerate(sc_arr):
                    if float(v) >= best_v - margin_delta:
                        kept.update(win_idxs[wi])
    if bridge_terms:
        for si, (a, b) in enumerate(spans):
            seg = text[a:b]
            if any(t in seg for t in bridge_terms):
                cand_wins = [wi for wi, tup in enumerate(win_idxs) if si in tup]
                if cand_wins:
                    best_w = max(cand_wins, key=lambda wi: float(max_per_win[wi]))
                    kept.update(win_idxs[best_w])
                else:
                    kept.add(si)
    if not kept:
        kept.update(win_idxs[int(np.argmax(max_per_win))])
    return _reconstruct_verbatim(text, spans, sorted(kept))


def _order_with_tail_chunks(cids, tail_order):
    tail = [int(c) for c in tail_order if int(c) in cids]
    tail_set = set(tail)
    return [int(c) for c in cids if int(c) not in tail_set] + tail


def _extract_struct_signal(ordered_cids, pass2_active, prim_map, pr, p_probs, row_by_cid):
    bp = max(ordered_cids, key=lambda c: prim_map.get(int(c), -1e9)) if ordered_cids else None
    partner, best_pair_prob, best_pair_rec = None, 0.0, None
    if ordered_cids and bp is not None:
        sel_set = set(ordered_cids)
        best_p = -1.0
        for pi, rec in enumerate(pr):
            c1, c2 = int(rec["c1"]), int(rec["c2"])
            prob = float(p_probs[pi])
            if c1 == bp and c2 in sel_set and c2 != bp and prob > best_p:
                best_p, partner, best_pair_rec = prob, c2, rec
            elif c2 == bp and c1 in sel_set and c1 != bp and prob > best_p:
                best_p, partner, best_pair_rec = prob, c1, rec
        best_pair_prob = max(0.0, best_p)
    bp_row = row_by_cid.get(int(bp), {}) if bp is not None else {}
    bp_is_p2_spec = bool(float(bp_row.get("p2_rrf", 0.0)) > float(bp_row.get("p1_rrf", 0.0)))
    has_directed_rec = bool(
        best_pair_rec is not None and (
            int(best_pair_rec.get("c1_ment_c2", 0)) == 1
            or int(best_pair_rec.get("c2_ment_c1", 0)) == 1
            or float(best_pair_rec.get("q2_bridge_ov", 0.0)) > 0.0
        )
    )
    return {
        "base_cids": list(ordered_cids),
        "pass2_active": bool(pass2_active),
        "best_prim": int(bp) if bp is not None else None,
        "best_partner": int(partner) if partner is not None else None,
        "best_pair_prob": float(best_pair_prob),
        "bp_is_p2_spec": bp_is_p2_spec,
        "has_directed_rec": has_directed_rec,
    }


def _decide_struct_bridge_gate(sig, q1, chunk_map, q_diff_toks, pair_prob_thresh=0.40):
    if not sig.get("pass2_active"):
        return False
    bp, partner = sig.get("best_prim"), sig.get("best_partner")
    if bp is None or partner is None:
        return False
    t_bp = _clean_title(chunk_map.get(bp, {}).get("title", ""))
    t_pt = _clean_title(chunk_map.get(partner, {}).get("title", ""))
    if len(t_bp) >= 2 and len(t_pt) >= 2 and t_bp != t_pt and (t_bp in q1) and (t_pt in q1):
        return False
    if float(sig.get("best_pair_prob", 0.0)) >= pair_prob_thresh:
        return True
    part_txt = str(chunk_map.get(partner, {}).get("text", ""))
    bp_txt = str(chunk_map.get(bp, {}).get("text", ""))
    title_link = (len(t_bp) >= 3 and t_bp in part_txt) or (len(t_pt) >= 3 and t_pt in bp_txt)
    qdiff_in_partner = any(tok in part_txt for tok in q_diff_toks)
    return bool(sig.get("bp_is_p2_spec") and (sig.get("has_directed_rec") or title_link or qdiff_in_partner))


def _score_ruri_win_pairs_t4(pair_qs, pair_ps, ruri_spec, batch_size=96):
    if not pair_ps:
        return []
    spec = {**ruri_spec, "max_length": 512, "batch_size": int(batch_size)}
    rr = Reranker(spec)
    total = len(pair_ps)
    order = sorted(range(total), key=lambda i: len(pair_qs[i]) + len(pair_ps[i]))
    sorted_scores = [0.0] * total
    cur_bs = int(batch_size)
    pos = 0
    try:
        with torch.inference_mode():
            while pos < total:
                idxs = order[pos:pos + cur_bs]
                bq = [pair_qs[i] for i in idxs]
                bp = [pair_ps[i] for i in idxs]
                try:
                    tok = rr.tokenizer(bq, bp, padding=True, truncation=True, max_length=512, return_tensors="pt").to(rr.device)
                    logits, col = rr._forward(tok)
                    if not torch.isfinite(logits).all() and not rr.fp32:
                        rr.model.float()
                        rr.fp32 = True
                        logits, col = rr._forward(tok)
                    vals = col.cpu().tolist()
                    for k_i, orig_i in enumerate(idxs):
                        sorted_scores[orig_i] = float(vals[k_i])
                    pos += len(idxs)
                except RuntimeError as exc:
                    if "out of memory" in str(exc).lower() and cur_bs > 16:
                        cur_bs = max(16, cur_bs // 2)
                        free_gpu()
                        print(f"[step13-lplus] CUDA OOM, reducing Win2 batch_size -> {cur_bs}")
                    else:
                        raise
    finally:
        del rr
        gc.collect()
        free_gpu()
    return sorted_scores


def _apply_lplus_k10_cap6_batch(questions, sig_by_qid, p2_qs_by_qid, chunk_map, score_fn=None):
    generic_ban = _LPLUS_GENERIC_TITLES | set(globals().get("GENERIC_TITLES", set()))
    tok_fn = globals().get("sudachi_tokenize") or (lambda s: [t for t in re.findall(r"[\w]+", str(s or ""))])
    q1_tok_cache = {}
    q_diff_toks_by_qid = {}
    for it in questions:
        qid, q1 = it["q_id"], it["question"]
        if q1 not in q1_tok_cache:
            q1_tok_cache[q1] = set(tok_fn(q1))
        q2_toks = set()
        for q2 in p2_qs_by_qid.get(qid, []):
            if q2 and q2 != "NONE":
                q2_toks.update(tok_fn(q2))
        q_diff_toks_by_qid[qid] = {t for t in (q2_toks - q1_tok_cache[q1]) if t not in generic_ban and (len(t) >= 3 or not t.isdigit())}

    needed_cids = sorted({cid for it in questions for cid in sig_by_qid.get(it["q_id"], {}).get("base_cids", []) if cid in chunk_map})
    win_cache, c2w_map, u_win_texts, w_text_to_idx = {}, {}, [], {}
    for cid in needed_cids:
        spans, win_idxs, win_texts = _build_chunk_windows(chunk_map[cid], win_size=2)
        win_cache[cid] = (spans, win_idxs, win_texts)
        ids_w = []
        for wt in win_texts:
            if wt not in w_text_to_idx:
                w_text_to_idx[wt] = len(u_win_texts)
                u_win_texts.append(wt)
            ids_w.append(w_text_to_idx[wt])
        c2w_map[cid] = ids_w

    u_q_texts, q_to_idx = [], {}
    for it in questions:
        qid = it["q_id"]
        for q in [it["question"]] + [x for x in p2_qs_by_qid.get(qid, []) if x and x != "NONE"]:
            if q not in q_to_idx:
                q_to_idx[q] = len(u_q_texts)
                u_q_texts.append(q)

    ce_pairs_meta, seen_ce = [], set()
    for it in questions:
        qid, q1 = it["q_id"], it["question"]
        q_idxs = [q_to_idx[q1]] + [q_to_idx[q] for q in p2_qs_by_qid.get(qid, []) if q and q != "NONE" and q in q_to_idx]
        for cid in sig_by_qid.get(qid, {}).get("base_cids", []):
            if cid not in win_cache or len(win_cache[cid][0]) <= 2:
                continue
            for wi_g in c2w_map[cid]:
                for qi in q_idxs:
                    pair = (qi, wi_g)
                    if pair not in seen_ce:
                        seen_ce.add(pair)
                        ce_pairs_meta.append(pair)

    ce_lookup = {}
    if ce_pairs_meta:
        pair_qs = [u_q_texts[qi] for qi, _ in ce_pairs_meta]
        pair_ps = [u_win_texts[wi] for _, wi in ce_pairs_meta]
        if score_fn is not None:
            ce_scores = score_fn(pair_qs, pair_ps)
        else:
            ce_scores = _score_ruri_win_pairs_t4(pair_qs, pair_ps, RERANKER_CONFIGS["ruri"], batch_size=L_PLUS_RURI_BS)
        ce_lookup = {pair: float(sc) for pair, sc in zip(ce_pairs_meta, ce_scores)}

    gen_inputs = []
    orig_chars = pruned_chars = kept_chunks_tot = h_count = 0
    for it in questions:
        qid, q1 = it["q_id"], it["question"]
        sig = sig_by_qid.get(qid, {})
        base_cids = list(sig.get("base_cids", []))
        if not base_cids:
            gen_inputs.append({"q_id": qid, "question": q1, "contexts": []})
            continue
        bp, b_part = sig.get("best_prim"), sig.get("best_partner")
        p2_on = bool(sig.get("pass2_active"))
        q_diff_t = q_diff_toks_by_qid.get(qid, set())
        sh_on = _decide_struct_bridge_gate(sig, q1, chunk_map, q_diff_t, pair_prob_thresh=L_PLUS_PAIR_PROB_THRESH)
        if sh_on:
            h_count += 1
            pair_set = {c for c in (bp, b_part) if c is not None}
            full_protect = pair_set if len(pair_set) >= 2 else set(base_cids[:2])
            ordered_cids = _order_with_tail_chunks(base_cids, [b_part, bp] if b_part is not None else [bp])
            keep_lead, margin_d, min_chunks, protect_for_drop = False, 0.0, 3, full_protect
        elif p2_on:
            full_protect, ordered_cids = set(), base_cids
            keep_lead, margin_d, min_chunks, protect_for_drop = True, 0.6, 2, set(base_cids[:2])
        else:
            full_protect, ordered_cids = set(), base_cids
            keep_lead, margin_d, min_chunks, protect_for_drop = True, 0.6, 3, set(base_cids[:3])

        cap_max_k = L_PLUS_CAP_K if p2_on else 99
        qi1 = q_to_idx[q1]
        qi2s = [q_to_idx[q] for q in p2_qs_by_qid.get(qid, []) if q and q != "NONE" and q in q_to_idx]
        titles_by_cid = {c: _clean_title(chunk_map[c].get("title", "")) for c in ordered_cids if c in chunk_map}

        ctxs_v, max_ce_by_cid = [], {}
        for pos_i, cid in enumerate(ordered_cids):
            co = chunk_map.get(cid)
            if not co:
                continue
            orig_txt = str(co["text"])
            if cid in full_protect:
                new_txt = orig_txt
                max_ce_by_cid[int(cid)] = 99.0
            else:
                spans, w_idxs, _ = win_cache[cid]
                w_row_ids = c2w_map[cid]
                if not w_row_ids or len(spans) <= 2:
                    new_txt = orig_txt
                    max_ce_by_cid[int(cid)] = 0.0
                else:
                    q1_sc = np.array([ce_lookup.get((qi1, wi_g), -8.0) for wi_g in w_row_ids], dtype=np.float32)
                    q2_sc_l = [np.array([ce_lookup.get((qi, wi_g), -8.0) for wi_g in w_row_ids], dtype=np.float32) for qi in qi2s]
                    c_best = float(q1_sc.max()) if len(q1_sc) else 0.0
                    for qsa in q2_sc_l:
                        if len(qsa):
                            c_best = max(c_best, float(qsa.max()))
                    max_ce_by_cid[int(cid)] = c_best
                    other_t = {t for oc, t in titles_by_cid.items() if oc != cid and len(t) >= 3 and t not in generic_ban}
                    rem = len(ordered_cids) - pos_i - 1
                    allow_drop = (cid not in protect_for_drop) and (len(ctxs_v) + rem >= min_chunks)
                    new_txt = _select_pruned_chunk_text_v2(
                        co, spans, w_idxs, q1_sc, q2_sc_l, win_size=2,
                        bridge_terms=(other_t | q_diff_t), keep_lead=keep_lead,
                        score_threshold=L_PLUS_CE_DROP_THRESH, margin_delta=margin_d, allow_drop_chunk=allow_drop,
                    )
            if new_txt is not None:
                ctxs_v.append({"chunk_id": int(cid), "title": co["title"], "text": new_txt})

        if len(ctxs_v) > cap_max_k:
            unprot = [i for i, cc in enumerate(ctxs_v) if cc["chunk_id"] not in protect_for_drop]
            unprot_sorted = sorted(unprot, key=lambda i: max_ce_by_cid.get(ctxs_v[i]["chunk_id"], 0.0))
            drop_idxs = set(unprot_sorted[: len(ctxs_v) - cap_max_k])
            ctxs_v = [cc for i, cc in enumerate(ctxs_v) if i not in drop_idxs]

        for cid in base_cids[: (7 if p2_on else 5)]:
            if cid in chunk_map:
                orig_chars += len(str(chunk_map[cid]["text"]))
        pruned_chars += sum(len(str(cc["text"])) for cc in ctxs_v)
        kept_chunks_tot += len(ctxs_v)
        gen_inputs.append({"q_id": qid, "question": q1, "contexts": ctxs_v})
        _PHASE6_CACHE[q1] = ctxs_v

    n_q = max(1, len(questions))
    print(
        f"[step13-lplus-k10-cap6] pairs={len(ce_pairs_meta):,} | avg_k={kept_chunks_tot / n_q:.2f} | "
        f"char_ratio={pruned_chars / max(1, orig_chars):.4f} | struct_h_rate={h_count / n_q:.4f}"
    )
    return gen_inputs


def _adaptive_knit_ses_select(
    cids, s_node, aux, rows, pair_recs, pair_probs, doc_vecs=None,
    tau_bridge=0.45, lam_div=0.12, gamma_mst=0.65, same_title_3rd_pen=0.14,
):
    p2_act = bool(aux.get("pass2_active", False))
    score_map = {int(cids[i]): float(s_node[i]) for i in range(len(cids))}
    title_map = {int(r["chunk_id"]): str(r.get("clean_title", "")) for r in rows}
    ranked_all = [int(c) for c, _ in sorted(score_map.items(), key=lambda kv: (-kv[1], kv[0]))]
    if not p2_act or len(ranked_all) <= 5:
        return ranked_all[:5]

    p1_src = aux.get("p1_rrf_map", {})
    p2_src = aux.get("p2_rrf_map", {})
    p1_cands = [c for c in ranked_all if p1_src.get(c, 0.0) >= p2_src.get(c, 0.0)] or ranked_all
    p2_cands = [c for c in ranked_all if p2_src.get(c, 0.0) > p1_src.get(c, 0.0)] or ranked_all

    s_vals = np.array([score_map[c] for c in ranked_all], dtype=np.float64)
    s_min = float(s_vals.min())
    span = max(1e-6, float(s_vals.max()) - s_min)
    s_norm = {c: (score_map[c] - s_min) / span for c in ranked_all}

    sel, seen = [], set()

    def _add(cid):
        if cid not in seen and cid in score_map:
            sel.append(cid)
            seen.add(cid)

    for c in p1_cands[:2]:
        _add(c)
    if p2_cands:
        _add(p2_cands[0])

    pair_lookup = {}
    best_pair, best_joint = None, -1.0
    p1_top8, p2_top12 = set(p1_cands[:8]), set(p2_cands[:12])
    for pi, pr in enumerate(pair_recs):
        c1, c2 = int(pr["c1"]), int(pr["c2"])
        w = float(pair_probs[pi])
        pair_lookup[(c1, c2)] = w
        pair_lookup[(c2, c1)] = w
        if (c1 in p1_top8 and c2 in p2_top12) or (c2 in p1_top8 and c1 in p2_top12):
            joint = 0.35 * s_norm.get(c1, 0.0) + 0.30 * s_norm.get(c2, 0.0) + 0.85 * w
            if w >= tau_bridge and joint > best_joint:
                best_joint, best_pair = joint, (c1, c2)
    if best_pair is not None:
        _add(best_pair[0])
        _add(best_pair[1])

    pool = [c for c in ranked_all[:24] if c not in seen]
    while len(sel) < 7 and pool:
        title_counts = defaultdict(int)
        for s_cid in sel:
            t = title_map.get(s_cid, "")
            if t:
                title_counts[t] += 1
        best_c, best_gain = pool[0], -1e9
        for c in pool:
            link = max((pair_lookup.get((c, s_cid), 0.0) for s_cid in sel), default=0.0)
            sn = s_norm.get(c, 0.0)
            gated_link = link * min(1.0, sn / 0.15)
            max_sim = 0.0
            if doc_vecs and c in doc_vecs:
                vc = doc_vecs[c]
                for s_cid in sel:
                    vs = doc_vecs.get(s_cid)
                    if vs is not None:
                        sim = float(np.dot(vc, vs))
                        if sim > max_sim:
                            max_sim = sim
            t_c = title_map.get(c, "")
            t_pen = same_title_3rd_pen if (t_c and title_counts.get(t_c, 0) >= 2) else 0.0
            gain = sn + gamma_mst * gated_link - lam_div * max_sim - t_pen
            if gain > best_gain:
                best_gain, best_c = gain, c
        _add(best_c)
        pool.remove(best_c)
    sel = sel[:7]
    sel.sort(key=lambda c: (-score_map[c], c))
    return sel


SEARCHERS = {}
if "bm25" in RETRIEVERS:
    SEARCHERS["bm25"] = lambda query: bm25.search(query)
for name in DENSE_NAMES:
    SEARCHERS[name] = DENSE_RESULTS[name].__getitem__


def rrf(results, k=RRF_K):
    scores = {}
    for ranked in results.values():
        for rank, (cid, _) in enumerate(ranked, 1):
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank)
    return sorted(scores, key=lambda cid: (-scores[cid], cid))


def weighted_rrf(results, weights=W_RRF, k=RRF_K):
    return [cid for cid, _ in _weighted_rrf(results, weights, k=k)]


FUSIONS = {"rrf": rrf, "weighted_rrf": weighted_rrf}


def fuse(results):
    ranked = [cid for cid, _ in next(iter(results.values()))] if len(results) == 1 else FUSIONS[FUSION](results)
    return ranked[:FUSED_TOP_K]


_PHASE6_CACHE = {}


def run_phase5_retrieval_pipeline(questions):
    t_pipe = time.time()
    n_q = len(questions)
    from huggingface_hub import snapshot_download
    import lightgbm  # noqa: F401

    assets_root = snapshot_download(
        repo_id=Q2_MODEL_PATH,
        revision=V4_ASSETS_REVISION,
        allow_patterns=["v4_assets/*"],
        token=globals().get("HF_READ_TOKEN"),
    )
    v4_dir = os.path.join(assets_root, "v4_assets")
    with open(os.path.join(v4_dir, "ltr_v4_bundle.pkl"), "rb") as pf:
        ltr_bundle = pickle.load(pf)

    ft_bge_spec = RERANKER_CONFIGS["bge"]
    pair_ce_spec = {"model": os.path.join(v4_dir, "pair_primary_ce"), "revision": None, "kind": "cross_encoder", "max_length": 768, "batch_size": 16}

    w_r = float(ltr_bundle.get("ruri_weight", 0.55))
    w_b = 1.0 - w_r
    w_lr_pair = float(ltr_bundle.get("w_lr_pair", 0.50))
    w_lr_node = float(ltr_bundle.get("w_lr_node", 0.55))
    w_supp = float(ltr_bundle.get("w_supp", 0.55))
    tau_bridge = float(ltr_bundle.get("tau_bridge", 0.45))
    best_selector = str(ltr_bundle.get("best_selector", "LTR_v4_KNIT_Slot33"))
    drop_base = set(ltr_bundle.get("drop_base_names", ["text_len_log"]))
    keep_idx30 = [i for i, fn in enumerate(PHASE5_30_FEATURE_NAMES) if fn not in drop_base]

    # 1. Pass 1: 3-way RRF top-100 + FT-Ruri & Full FT-BGE Rerank
    pass1_rrf, pass1_rank_maps, p1_cands = {}, {}, {}
    p1_cids_all = set()
    for it in questions:
        qid, q1 = it["q_id"], it["question"]
        per_r = {}
        for rname in ("bm25", "ruri", "bge"):
            if rname == "bm25" and ("bm25" not in RETRIEVERS or bm25 is None):
                continue
            if rname != "bm25" and rname not in DENSE_RESULTS:
                continue
            per_r[rname] = SEARCHERS[rname](q1)[:RETRIEVER_TOP_K.get(rname, 150)]
        pass1_rank_maps[qid] = {r: {int(cid): rk for rk, (cid, _) in enumerate(lst, 1)} for r, lst in per_r.items()}
        fused = _weighted_rrf(per_r, {r: W_RRF.get(r, 1.0) for r in per_r}, k=RRF_K)
        pass1_rrf[qid] = fused
        cands = [c for c, _ in fused[:PASS1_CANDIDATES]]
        p1_cands[qid] = cands
        p1_cids_all.update(cands)

    chunk_map = {int(c["chunk_id"]): c for c in get_chunks(sorted(p1_cids_all))}

    pass1_rerank = {"ruri": {}, "bge": {}}
    global reranker
    if reranker is not None:
        del reranker
        reranker = None
        free_gpu()
    for rname, rspec in (("ruri", RERANKER_CONFIGS["ruri"]), ("bge", ft_bge_spec)):
        t_rr = time.time()
        rr = Reranker(rspec)
        for it in questions:
            qid, q1 = it["q_id"], it["question"]
            cids = p1_cands[qid]
            passages = [chunk_map[c]["title"] + "\n" + chunk_map[c]["text"] for c in cids]
            pass1_rerank[rname][qid] = dict(zip(cids, rr.score(q1, passages)))
        del rr
        free_gpu()
        print(f"[step13-c3-p1:{rname}] {n_q}問完了 ({time.time() - t_rr:.1f}s)")

    p1_rz_all, p1_bz_all, p1_rb_all, p1_ranked_all, p1_top4_map, q2_prompts = {}, {}, {}, {}, {}, []
    for it in questions:
        qid = it["q_id"]
        rz, bz = _z_map(pass1_rerank["ruri"][qid]), _z_map(pass1_rerank["bge"][qid])
        rb = {c: w_r * rz.get(c, 0.0) + w_b * bz.get(c, 0.0) for c in rz}
        p1_rz_all[qid], p1_bz_all[qid], p1_rb_all[qid] = rz, bz, rb
        ranked_p1 = [c for c, _ in sorted(rb.items(), key=lambda kv: (-kv[1], kv[0]))]
        p1_ranked_all[qid] = ranked_p1
        top4 = _pick_p1_top4_for_q2(ranked_p1, chunk_map, title_cap=P1_PROMPT_TITLE_CAP)
        p1_top4_map[qid] = [chunk_map[c] for c in top4]
        q2_prompts.append(_format_q2_prompt(it["question"], p1_top4_map[qid]))

    # 2. Q2 Branch A + Disjoint Branch B
    t_q2 = time.time()
    q2_a_list = _generate_q2_queries(Q2_MODEL_PATH, q2_prompts, batch_size=16, max_new_tokens=48)
    q2_a_by_qid = {it["q_id"]: q2s for it, q2s in zip(questions, q2_a_list)}
    b_qids, b_prompts = [], []
    for it in questions:
        qid, q1 = it["q_id"], it["question"]
        if q2_a_by_qid[qid] != "NONE":
            ex_t = {_clean_title(p1_top4_map[qid][0].get("title", ""))} if p1_top4_map[qid] else set()
            dis4 = _pick_disjoint_p1_top4(p1_ranked_all[qid], chunk_map, ex_t, title_cap=1, top_n=4)
            if dis4:
                b_qids.append(qid)
                b_prompts.append(_format_q2_prompt(q1, dis4))
    q2_b_outs = _generate_q2_queries(Q2_MODEL_PATH, b_prompts, batch_size=16, max_new_tokens=48)
    q2_b_by_qid = {qid: q2s for qid, q2s in zip(b_qids, q2_b_outs)}
    print(f"[step13-c3-q2] Branch-A={sum(1 for v in q2_a_by_qid.values() if v != 'NONE')}/{n_q}, Branch-B={sum(1 for v in q2_b_by_qid.values() if v != 'NONE')} ({time.time() - t_q2:.1f}s)")

    def _search_and_rerank_queries(q_list, top_k, rerank_cap, tag):
        if not q_list:
            return {}, {}, {}, {}
        ret = {"bm25": {}, "ruri": {}, "bge": {}}
        if "bm25" in RETRIEVERS and bm25 is not None:
            for q in q_list:
                ret["bm25"][q] = bm25.search(q, k=top_k)
        for dname in ("ruri", "bge"):
            if dname in DENSE_INDEXES:
                rmap = search_dense_index(dname, q_list)
                ret[dname] = {q: lst[:top_k] for q, lst in rmap.items()}
        rrf_d, cands_d, rm_d = {}, {}, {}
        extra_c = set()
        for q in q_list:
            per_r = {r: ret[r].get(q, []) for r in ("bm25", "ruri", "bge") if ret[r]}
            rm_d[q] = {r: {int(cid): rk for rk, (cid, _) in enumerate(lst, 1)} for r, lst in per_r.items()}
            fused = _weighted_rrf(per_r, W_RRF, k=RRF_K)[:rerank_cap]
            rrf_d[q] = fused
            cands = [c for c, _ in fused]
            cands_d[q] = cands
            for c in cands:
                if c not in chunk_map:
                    extra_c.add(c)
        if extra_c:
            for cobj in get_chunks(sorted(extra_c)):
                chunk_map[int(cobj["chunk_id"])] = cobj
        rr_raw, bg_raw = {}, {}
        for rname, rspec, out_d in (("ruri", RERANKER_CONFIGS["ruri"], rr_raw), ("bge", ft_bge_spec, bg_raw)):
            t_r = time.time()
            rr = Reranker(rspec)
            for q in q_list:
                cids = cands_d[q]
                psgs = [chunk_map[c]["title"] + "\n" + chunk_map[c]["text"] for c in cids]
                out_d[q] = dict(zip(cids, rr.score(q, psgs))) if cids else {}
            del rr
            free_gpu()
            print(f"[{tag}:{rname}] {len(q_list)}件完了 ({time.time() - t_r:.1f}s)")
        return rrf_d, rm_d, rr_raw, bg_raw

    # 3. Pass 2 + Conditional Hop-3 (Q3)
    unique_p2 = list(dict.fromkeys(q for q in (list(q2_a_by_qid.values()) + list(q2_b_by_qid.values())) if q and q != "NONE"))
    p2_rrf, p2_rm, p2_rr_raw, p2_bg_raw = _search_and_rerank_queries(unique_p2, PASS2_TOP_K, PASS2_RERANK_CANDIDATES, "step13-c3-p2")

    q3_reqs = []
    for it in questions:
        qid, q1 = it["q_id"], it["question"]
        if q2_a_by_qid[qid] == "NONE":
            continue
        seen_t = {_clean_title(c.get("title", "")) for c in p1_top4_map[qid]}
        c_sc = {}
        for q in (q2_a_by_qid[qid], q2_b_by_qid.get(qid, "NONE")):
            if q == "NONE":
                continue
            rz, bz = _z_map(p2_rr_raw.get(q, {})), _z_map(p2_bg_raw.get(q, {}))
            for c in rz:
                v = w_r * rz.get(c, 0.0) + w_b * bz.get(c, 0.0)
                if v > c_sc.get(c, -9.0):
                    c_sc[c] = v
        new_c = [c for c, _ in sorted(c_sc.items(), key=lambda kv: -kv[1]) if _clean_title(chunk_map[c].get("title", "")) not in seen_t]
        if new_c:
            q3_reqs.append((qid, _format_q2_prompt(q1, p1_top4_map[qid][:2] + [chunk_map[c] for c in new_c[:2]])))

    q3_by_qid = {}
    if q3_reqs:
        q3_outs = _generate_q2_queries(Q2_MODEL_PATH, [p for _, p in q3_reqs], batch_size=16, max_new_tokens=48)
        for (qid, _), q3s in zip(q3_reqs, q3_outs):
            if q3s != "NONE":
                q3_by_qid[qid] = q3s
    unique_p3 = list(dict.fromkeys(q for q in q3_by_qid.values() if q not in p2_rrf))
    if unique_p3:
        r3, m3, rr3, bg3 = _search_and_rerank_queries(unique_p3, PASS2_TOP_K, PASS2_RERANK_CANDIDATES, "step13-c3-p3")
        p2_rrf.update(r3)
        p2_rm.update(m3)
        p2_rr_raw.update(rr3)
        p2_bg_raw.update(bg3)

    # Merge C3 Pass-2 candidates & scores per qid
    p2_qs_by_qid, p2_cands_by_qid, p2_rrf_by_qid, p2_rm_by_qid = {}, {}, {}, {}
    p2_rz_by_qid, p2_bz_by_qid, p2_rr_raw_by_qid, p2_bg_raw_by_qid = {}, {}, {}, {}
    for it in questions:
        qid = it["q_id"]
        qs = [q for q in (q2_a_by_qid[qid], q2_b_by_qid.get(qid, "NONE"), q3_by_qid.get(qid, "NONE")) if q and q != "NONE"]
        p2_qs_by_qid[qid] = qs
        if not qs:
            p2_cands_by_qid[qid], p2_rrf_by_qid[qid], p2_rm_by_qid[qid] = [], {}, {}
            p2_rz_by_qid[qid], p2_bz_by_qid[qid], p2_rr_raw_by_qid[qid], p2_bg_raw_by_qid[qid] = {}, {}, {}, {}
            continue
        merged_p2 = _merge_ranked_cids([[c for c, _ in p2_rrf.get(q, [])] for q in qs], cap=PASS2_MERGE_CAP)
        p2_cands_by_qid[qid] = merged_p2
        p2_cset = set(merged_p2)
        rrf_m, rm_m = {}, {r: {} for r in ("bm25", "ruri", "bge")}
        rr_raw_m, bg_raw_m = {}, {}
        for q in qs:
            for c, sc in p2_rrf.get(q, []):
                if c in p2_cset and sc > rrf_m.get(c, -1.0):
                    rrf_m[c] = sc
            for r in ("bm25", "ruri", "bge"):
                for c, rk in p2_rm.get(q, {}).get(r, {}).items():
                    if c in p2_cset and rk < rm_m[r].get(c, 10**9):
                        rm_m[r][c] = rk
            for c, sc in p2_rr_raw.get(q, {}).items():
                if c in p2_cset and sc > rr_raw_m.get(c, -99.0):
                    rr_raw_m[c] = sc
            for c, sc in p2_bg_raw.get(q, {}).items():
                if c in p2_cset and sc > bg_raw_m.get(c, -99.0):
                    bg_raw_m[c] = sc
        p2_rrf_by_qid[qid], p2_rm_by_qid[qid] = rrf_m, rm_m
        p2_rr_raw_by_qid[qid], p2_bg_raw_by_qid[qid] = rr_raw_m, bg_raw_m
        p2_rz_by_qid[qid] = _z_map(rr_raw_m) if rr_raw_m else {}
        p2_bz_by_qid[qid] = _z_map(bg_raw_m) if bg_raw_m else {}

    # 4. 3-Dense Query Encodings + Mmap Doc Vectors
    q1_list = list(dict.fromkeys(it["question"] for it in questions))
    all_q_texts = list(dict.fromkeys(q1_list + [q for qs in p2_qs_by_qid.values() for q in qs]))
    q_idx_map = {q: i for i, q in enumerate(all_q_texts)}
    q_embs, doc_mmaps = {}, {}
    for dname in ("ruri", "bge", "qwen"):
        enc = Encoder(EMBED_CONFIGS[dname])
        q_embs[dname] = enc.encode(all_q_texts, batch_size=8)
        del enc
        free_gpu()
        doc_mmaps[dname] = _ShardedMmapEmbeddings(os.path.join(INDEX_ROOT, EMB_INDICES[dname]))

    tok_cache, ctitle_cache = {}, {}

    def _get_toks(cid):
        if cid not in tok_cache:
            co = chunk_map.get(cid, {})
            tok_cache[cid] = {t for t in sudachi_tokenize(f"{co.get('title', '')} {co.get('text', '')}") if len(t) >= 2}
        return tok_cache[cid]

    def _get_ctitle(cid):
        if cid not in ctitle_cache:
            ctitle_cache[cid] = _clean_title(chunk_map.get(cid, {}).get("title", ""))
        return ctitle_cache[cid]

    # 5. Build Node & Pair Inputs + Asymmetric Pair-Primary-CE Scoring
    node_data_by_qid, pair_cands_by_qid, doc_ruri_pool, pair_ce_batches = {}, {}, {}, []
    for it in questions:
        qid, q1 = it["q_id"], it["question"]
        qs2 = p2_qs_by_qid[qid]
        p2_act = int(len(qs2) > 0)
        merged_cids = list(dict.fromkeys(p1_cands[qid] + (p2_cands_by_qid[qid] if p2_act else [])))
        if not merged_cids:
            continue

        p1_d, p2_d = dict(pass1_rrf[qid]), (p2_rrf_by_qid[qid] if p2_act else {})
        p1_rz_d, p1_bz_d = p1_rz_all[qid], p1_bz_all[qid]
        p1_rr_raw_d, p1_bg_raw_d = pass1_rerank["ruri"].get(qid, {}), pass1_rerank["bge"].get(qid, {})
        p2_rz_d, p2_bz_d = (p2_rz_by_qid[qid], p2_bz_by_qid[qid]) if p2_act else ({}, {})
        p2_rr_raw_d, p2_bg_raw_d = (p2_rr_raw_by_qid[qid], p2_bg_raw_by_qid[qid]) if p2_act else ({}, {})
        p2_rm = p2_rm_by_qid[qid] if p2_act else {}

        qi1 = q_idx_map[q1]
        q2_idxs = [q_idx_map[q] for q in qs2 if q in q_idx_map] if p2_act else []
        cid_to_idx = {cid: idx for idx, cid in enumerate(merged_cids)}
        pool_vecs_by_m, q1_sim_by_m, q2_sim_by_m = {}, {}, {}
        for dname in ("ruri", "bge", "qwen"):
            dvecs = doc_mmaps[dname].fetch(merged_cids)
            pool_vecs_by_m[dname] = dvecs
            q1_sim_by_m[dname] = dvecs @ q_embs[dname][qi1]
            if q2_idxs:
                sims = np.stack([dvecs @ q_embs[dname][qi] for qi in q2_idxs], axis=0)
                q2_sim_by_m[dname] = sims.max(axis=0)
            else:
                q2_sim_by_m[dname] = np.zeros(len(merged_cids), dtype=np.float32)
        doc_ruri_pool[qid] = {cid: pool_vecs_by_m["ruri"][idx] for idx, cid in enumerate(merged_cids)}
        q1_sim_z = {m: _z_arr(arr) for m, arr in q1_sim_by_m.items()}
        q2_sim_z = {m: (_z_arr(arr) if p2_act else np.zeros_like(arr)) for m, arr in q2_sim_by_m.items()}

        p1_rb_d = p1_rb_all[qid]
        p2_rb_d = {c: w_r * p2_rz_d.get(c, -3.0) + w_b * p2_bz_d.get(c, -3.0) for c in p2_rz_d} if p2_act else {}
        best_rb_d = {c: max(p1_rb_d.get(c, -3.0), p2_rb_d.get(c, -3.0)) for c in merged_cids}
        t_groups = defaultdict(list)
        for c in merged_cids:
            t_groups[_get_ctitle(c)].append(c)
        within_rk, same_cnt = {}, {}
        for grp in t_groups.values():
            grp.sort(key=lambda c: -best_rb_d[c])
            for rk, c in enumerate(grp):
                within_rk[c] = rk
                same_cnt[c] = len(grp)

        p1_top3_text = " ".join(cobj.get("text", "") for cobj in p1_top4_map[qid][:3])
        q1_toks = {t for t in sudachi_tokenize(q1) if len(t) >= 2}
        q2_joined = " ".join(qs2)
        q2_toks = {t for t in sudachi_tokenize(q2_joined) if len(t) >= 2} if p2_act else set()
        q2_bridge_toks = q2_toks - q1_toks

        t_to_id, rows = {}, []
        for idx_c, cid in enumerate(merged_cids):
            cobj = chunk_map.get(cid)
            if not cobj:
                continue
            title, text = cobj.get("title", ""), cobj.get("text", "")
            ct = _get_ctitle(cid)
            ctoks = _get_toks(cid)
            max_sim_q1 = max(float(q1_sim_z[m][idx_c]) for m in ("ruri", "bge", "qwen"))
            mean_sim_q1 = sum(float(q1_sim_z[m][idx_c]) for m in ("ruri", "bge", "qwen")) / 3.0
            max_sim_q2 = max(float(q2_sim_z[m][idx_c]) for m in ("ruri", "bge", "qwen")) if p2_act else 0.0
            mean_sim_q2 = (sum(float(q2_sim_z[m][idx_c]) for m in ("ruri", "bge", "qwen")) / 3.0) if p2_act else 0.0
            rows.append({
                "chunk_id": cid, "title_group_id": t_to_id.setdefault(title, len(t_to_id)),
                "clean_title": ct, "pass2_active": p2_act,
                "p1_rrf": float(p1_d.get(cid, 0.0)), "p2_rrf": float(p2_d.get(cid, 0.0)),
                "p1_hit_count": sum(1 for r in ("bm25", "ruri", "bge") if cid in pass1_rank_maps[qid].get(r, {})),
                "p2_hit_count": sum(1 for r in ("bm25", "ruri", "bge") if cid in p2_rm.get(r, {})),
                "p1_rerank_ruri_z": float(p1_rz_d.get(cid, -3.0)), "p1_rerank_bge_z": float(p1_bz_d.get(cid, -3.0)),
                "p2_rerank_ruri_z": float(p2_rz_d.get(cid, -3.0)), "p2_rerank_bge_z": float(p2_bz_d.get(cid, -3.0)),
                "p1_rerank_ruri_raw": float(p1_rr_raw_d.get(cid, -8.0)), "p1_rerank_bge_raw": float(p1_bg_raw_d.get(cid, -8.0)),
                "p2_rerank_ruri_raw": float(p2_rr_raw_d.get(cid, -8.0)), "p2_rerank_bge_raw": float(p2_bg_raw_d.get(cid, -8.0)),
                "within_title_rank": int(within_rk[cid]), "same_title_count": int(same_cnt[cid]),
                "title_in_q2": int(bool(p2_act and len(ct) >= 2 and ct in q2_joined)),
                "title_in_p1_top3": int(bool(len(ct) >= 2 and ct in p1_top3_text and ct not in q1)),
                "q1_ruri_sim": float(q1_sim_by_m["ruri"][idx_c]), "q1_bge_sim": float(q1_sim_by_m["bge"][idx_c]),
                "q1_qwen_sim": float(q1_sim_by_m["qwen"][idx_c]), "q1_qwen_sim_z": float(q1_sim_z["qwen"][idx_c]),
                "q1_dense_spread": max_sim_q1 - mean_sim_q1,
                "q2_ruri_sim": float(q2_sim_by_m["ruri"][idx_c]), "q2_bge_sim": float(q2_sim_by_m["bge"][idx_c]),
                "q2_qwen_sim": float(q2_sim_by_m["qwen"][idx_c]), "q2_qwen_sim_z": float(q2_sim_z["qwen"][idx_c]),
                "q2_dense_spread": max_sim_q2 - mean_sim_q2,
                "q1_tok_overlap": len(q1_toks & ctoks) / max(1, len(q1_toks)),
                "q2_tok_overlap": len(q2_toks & ctoks) / max(1, len(q2_toks)) if q2_toks else 0.0,
                "title_in_q1": int(bool(title and title in q1)), "text_len": len(text),
            })
        if rows:
            node_data_by_qid[qid] = rows

        if p2_act:
            p1_rc = sorted((c for c in p1_rb_d if c in cid_to_idx), key=lambda c: -p1_rb_d[c])[:10]
            p2_rc = sorted((c for c in p2_rb_d if c in cid_to_idx), key=lambda c: -p2_rb_d.get(c, -3.0))[:14]
            pair_set, seen_p = [], set()
            for c1 in p1_rc:
                for c2 in p2_rc:
                    if c1 == c2:
                        continue
                    key = (min(c1, c2), max(c1, c2))
                    if key not in seen_p:
                        seen_p.add(key)
                        pair_set.append((c1, c2))
            if pair_set:
                idx1 = np.array([cid_to_idx[c1] for c1, _ in pair_set], dtype=np.int64)
                idx2 = np.array([cid_to_idx[c2] for _, c2 in pair_set], dtype=np.int64)
                rc_m, ds_m = {}, {}
                for dname in ("ruri", "bge", "qwen"):
                    rc, ds, _, _ = _compute_centered_residual_features(
                        q_embs[dname][qi1], pool_vecs_by_m[dname][idx1], pool_vecs_by_m[dname][idx2], pool_vecs_by_m[dname]
                    )
                    rc_m[dname], ds_m[dname] = rc, ds
                pair_recs = []
                for pi, (c1, c2) in enumerate(pair_set):
                    co1, co2 = chunk_map[c1], chunk_map[c2]
                    ct1, ct2 = _get_ctitle(c1), _get_ctitle(c2)
                    pure_bridge = (_get_toks(c1) & _get_toks(c2)) - q1_toks
                    q2_bov = len(pure_bridge & q2_bridge_toks) / max(1, len(q2_bridge_toks)) if q2_bridge_toks else 0.0
                    c1m2 = int(len(ct2) >= 2 and ct2 in co1.get("text", "") and ct2 not in q1)
                    c2m1 = int(len(ct1) >= 2 and ct1 in co2.get("text", "") and ct1 not in q1)
                    rc_mean = float(rc_m["ruri"][pi] + rc_m["bge"][pi] + rc_m["qwen"][pi]) / 3.0
                    ds_mean = float(ds_m["ruri"][pi] + ds_m["bge"][pi] + ds_m["qwen"][pi]) / 3.0
                    s1s, s2s = float(p1_rb_d.get(c1, -3.0)), float(p2_rb_d.get(c2, -3.0))
                    prio = 0.30 * s1s + 0.30 * s2s + 1.50 * rc_mean + 1.50 * ds_mean + 0.40 * (c1m2 or c2m1) + 0.05 * min(len(pure_bridge), 10)
                    pair_recs.append({
                        "c1": int(c1), "c2": int(c2),
                        "same_title": int(ct1 == ct2 and bool(ct1)),
                        "p1_rb_c1": s1s, "p2_rb_c2": s2s,
                        "p1_ruri_raw_c1": float(p1_rr_raw_d.get(c1, -8.0)), "p2_ruri_raw_c2": float(p2_rr_raw_d.get(c2, -8.0)),
                        "p1_bge_raw_c1": float(p1_bg_raw_d.get(c1, -8.0)), "p2_bge_raw_c2": float(p2_bg_raw_d.get(c2, -8.0)),
                        "rescov_ruri": float(rc_m["ruri"][pi]), "rescov_bge": float(rc_m["bge"][pi]),
                        "rescov_qwen": float(rc_m["qwen"][pi]), "rescov_mean": rc_mean,
                        "dspan_ruri": float(ds_m["ruri"][pi]), "dspan_bge": float(ds_m["bge"][pi]),
                        "dspan_qwen": float(ds_m["qwen"][pi]), "dspan_mean": ds_mean,
                        "pure_bridge_cnt": len(pure_bridge), "q2_bridge_ov": float(q2_bov),
                        "c1_ment_c2": c1m2, "c2_ment_c1": c2m1,
                        "pair_ce_score": -8.0, "pair_ce_delta": 0.0,
                        "pair_ce_rev": -8.0, "pair_ce_max": -8.0, "pair_ce_asym": 0.0,
                        "_prio": prio, "_bset": pure_bridge,
                    })
                pair_recs.sort(key=lambda r: -r["_prio"])
                req_pairs, req_psg = [], []
                seen_req = set()
                for pi, prec in enumerate(pair_recs[: max(PAIR_CE_TOP_M, PAIR_CE_REV_TOP_M)]):
                    c1, c2 = prec["c1"], prec["c2"]
                    bt = prec["_bset"]
                    if pi < PAIR_CE_TOP_M and (c1, c2) not in seen_req:
                        seen_req.add((c1, c2))
                        req_pairs.append((c1, c2))
                        req_psg.append(_pack_pair_ce_passage(chunk_map[c1], chunk_map[c2], bt))
                    if pi < PAIR_CE_REV_TOP_M and (c2, c1) not in seen_req:
                        seen_req.add((c2, c1))
                        req_pairs.append((c2, c1))
                        req_psg.append(_pack_pair_ce_passage(chunk_map[c2], chunk_map[c1], bt))
                for prec in pair_recs:
                    prec.pop("_bset", None)
                if req_psg:
                    pair_ce_batches.append((qid, q1, req_pairs, req_psg))
                pair_cands_by_qid[qid] = pair_recs

    if pair_ce_batches:
        t_pce = time.time()
        rr_pce = Reranker(pair_ce_spec)
        for qid, q1, req_pairs, req_psg in pair_ce_batches:
            scs = rr_pce.score(q1, req_psg)
            ce_lk = {ab: float(sc) for ab, sc in zip(req_pairs, scs)}
            r1_raw = pass1_rerank["ruri"].get(qid, {})
            r2_raw = p2_rr_raw_by_qid.get(qid, {})
            for prec in pair_cands_by_qid[qid]:
                c1, c2 = prec["c1"], prec["c2"]
                sc_f, sc_r = ce_lk.get((c1, c2)), ce_lk.get((c2, c1))
                best_s = max(float(r1_raw.get(c1, -8.0)), float(r1_raw.get(c2, -8.0)), float(r2_raw.get(c2, -8.0)), float(r2_raw.get(c1, -8.0)))
                f_val = sc_f if sc_f is not None else max(float(r1_raw.get(c1, -8.0)), float(r2_raw.get(c2, -8.0)))
                r_val = sc_r if sc_r is not None else f_val
                m_val = max(f_val, r_val) if (sc_f is not None or sc_r is not None) else f_val
                prec["pair_ce_score"] = f_val
                prec["pair_ce_delta"] = (m_val - best_s) if (sc_f is not None or sc_r is not None) else 0.0
                prec["pair_ce_rev"] = r_val
                prec["pair_ce_max"] = m_val
                prec["pair_ce_asym"] = (f_val - r_val) if (sc_f is not None and sc_r is not None) else 0.0
        del rr_pce
        free_gpu()
        print(f"[step13-pair-ce] {len(pair_ce_batches)}問完了 ({time.time() - t_pce:.1f}s)")

    # 6. Directed Pair-to-Node Stacking + LTR v4 Selection
    generation_inputs = []
    sig_by_qid = {}
    p2_k_lim = L_PLUS_P2_K if USE_L_PLUS_K10_CAP6 else CONTEXT_TOP_K
    for it in questions:
        qid, q1 = it["q_id"], it["question"]
        rows = node_data_by_qid.get(qid, [])
        if not rows:
            generation_inputs.append({"q_id": qid, "question": q1, "contexts": []})
            continue
        cids, X30, aux = _build_X30_and_aux(rows, ruri_weight=w_r)
        pr = pair_cands_by_qid.get(qid, [])
        if pr:
            Xp = np.array([[float(r.get(fn, 0.0)) for fn in V4_PAIR_FEATURE_NAMES] for r in pr], dtype=np.float64)
            p_lr = ltr_bundle["pair_lr"].predict_proba(ltr_bundle["pair_scaler"].transform(Xp))[:, 1]
            p_gb = ltr_bundle["pair_gb"].predict_proba(Xp)[:, 1]
            p_probs = w_lr_pair * p_lr + (1.0 - w_lr_pair) * p_gb
        else:
            p_probs = np.zeros(0, dtype=np.float64)

        n_c = len(cids)
        pair_agg10 = np.zeros((n_c, 10), dtype=np.float64)
        pair_agg10[:, 4] = -8.0
        pair_agg10[:, 7:9] = -8.0
        if pr and len(p_probs) > 0:
            cid_to_idx = {int(c): i for i, c in enumerate(cids)}
            probs_per_node = [[] for _ in range(n_c)]
            for pi, p_rec in enumerate(pr):
                c1, c2 = int(p_rec["c1"]), int(p_rec["c2"])
                prob = float(p_probs[pi])
                rc, ds = float(p_rec.get("rescov_mean", 0.0)), float(p_rec.get("dspan_mean", 0.0))
                pce, pced = float(p_rec.get("pair_ce_score", -8.0)), float(p_rec.get("pair_ce_delta", 0.0))
                prev = float(p_rec.get("pair_ce_rev", pce))
                tlink = 1.0 if (p_rec.get("c1_ment_c2", 0) or p_rec.get("c2_ment_c1", 0)) else 0.0
                for cid_k in (c1, c2):
                    idx = cid_to_idx.get(cid_k)
                    if idx is None:
                        continue
                    probs_per_node[idx].append(prob)
                    if rc > pair_agg10[idx, 2]: pair_agg10[idx, 2] = rc
                    if ds > pair_agg10[idx, 3]: pair_agg10[idx, 3] = ds
                    if pce > pair_agg10[idx, 4]: pair_agg10[idx, 4] = pce
                    if pced > pair_agg10[idx, 5]: pair_agg10[idx, 5] = pced
                    if tlink > pair_agg10[idx, 6]: pair_agg10[idx, 6] = tlink
                for prim_c, br_c, sc in ((c2, c1, pce), (c1, c2, prev)):
                    ip, ib = cid_to_idx.get(prim_c), cid_to_idx.get(br_c)
                    if ip is not None and sc > pair_agg10[ip, 7]: pair_agg10[ip, 7] = sc
                    if ib is not None and sc > pair_agg10[ib, 8]: pair_agg10[ib, 8] = sc
            for idx in range(n_c):
                ps = sorted(probs_per_node[idx], reverse=True)
                if ps:
                    pair_agg10[idx, 0] = ps[0]
                    pair_agg10[idx, 1] = sum(ps[:2]) / min(2, len(ps))
                if pair_agg10[idx, 7] > -7.9 or pair_agg10[idx, 8] > -7.9:
                    pair_agg10[idx, 9] = pair_agg10[idx, 7] - pair_agg10[idx, 8]

        base_18 = np.zeros((n_c, 18), dtype=np.float64)
        for ri, row in enumerate(rows):
            for ci, fn in enumerate(V4_EXTRA_NODE_BASE_18):
                base_18[ri, ci] = float(row.get(fn, 0.0))
        X_ev = np.hstack([X30[:, keep_idx30], base_18, pair_agg10])

        s_supp = (
            w_lr_node * ltr_bundle["node_supp_lr"].predict_proba(ltr_bundle["node_supp_scaler"].transform(X_ev))[:, 1]
            + (1.0 - w_lr_node) * ltr_bundle["node_supp_gb"].predict_proba(X_ev)[:, 1]
        )
        s_prim = (
            w_lr_node * ltr_bundle["node_prim_lr"].predict_proba(ltr_bundle["node_prim_scaler"].transform(X_ev))[:, 1]
            + (1.0 - w_lr_node) * ltr_bundle["node_prim_gb"].predict_proba(X_ev)[:, 1]
        )
        s_node = w_supp * _z_arr(s_supp) + (1.0 - w_supp) * _z_arr(s_prim)
        if USE_L_PLUS_K10_CAP6:
            # Match local `pilot_step14c_gated_variants.py` (`with_k10=True`): use surgical_slot_select K=10
            ordered_cids = _surgical_slot_select(cids, s_node, aux, pr, p_probs, tau_bridge=tau_bridge, p2_k=p2_k_lim)
        elif best_selector == "LTR_v4_Slot33":
            ordered_cids = _slot_rank_33(cids, s_node, aux)[: (p2_k_lim if aux["pass2_active"] else PASS1_ONLY_TOP_K)]
        elif best_selector == "LTR_v4_KNIT_Slot33":
            knit_sel = _adaptive_knit_ses_select(cids, s_node, aux, rows, pr, p_probs, doc_vecs=doc_ruri_pool.get(qid), tau_bridge=tau_bridge)
            ordered_cids = _order_as_slot33(knit_sel, cids, s_node, aux)
        else:
            ordered_cids = _surgical_slot_select(cids, s_node, aux, pr, p_probs, tau_bridge=tau_bridge, p2_k=p2_k_lim)

        if USE_L_PLUS_K10_CAP6:
            prim_map = {int(c): float(v) for c, v in zip(cids, s_prim)}
            row_by_cid = {int(r["chunk_id"]): r for r in rows}
            sig_by_qid[qid] = _extract_struct_signal(ordered_cids, aux["pass2_active"], prim_map, pr, p_probs, row_by_cid)
        else:
            ctxs = [{"chunk_id": chunk_map[c]["chunk_id"], "title": chunk_map[c]["title"], "text": chunk_map[c]["text"]} for c in ordered_cids if c in chunk_map]
            generation_inputs.append({"q_id": qid, "question": q1, "contexts": ctxs})
            _PHASE6_CACHE[q1] = ctxs

    if USE_L_PLUS_K10_CAP6:
        generation_inputs = _apply_lplus_k10_cap6_batch(questions, sig_by_qid, p2_qs_by_qid, chunk_map)

    gc.collect()
    free_gpu()
    print(f"[step13-pipeline] 全{n_q}問の C3+FT-BGE+PairCE+{best_selector} (L_plus={USE_L_PLUS_K10_CAP6}) 完了 ({time.time() - t_pipe:.1f}s)")
    return generation_inputs


def retrieve(query):
    if query in _PHASE6_CACHE:
        return _PHASE6_CACHE[query]
    res = run_phase5_retrieval_pipeline([{"q_id": "q_single", "question": query}])
    return res[0]["contexts"] if res else []
'''


def build_v4_submission_notebook(
    base_nb_json: str,
    reader_rev: str,
    v4_assets_rev: str,
    run_id: str,
    bge_repo: str = DEFAULT_BGE_REPO,
    bge_rev: str = "",
    prompt_variant: str = "p0_current",
    ruri_win_bs: int = 96,
) -> str:
    nb = json.loads(base_nb_json)
    updated_cfg = False
    updated_pipe = False
    updated_ans_prompt = False
    use_footer = prompt_variant in ("p3_footer_sandwich", "l_plus_k10_cap6")
    use_lplus = prompt_variant == "l_plus_k10_cap6"

    for cell in nb.get("cells", []):
        if cell.get("cell_type") != "code":
            continue
        cell["outputs"] = []
        cell["execution_count"] = None
        src = cell.get("source", [])
        is_list = isinstance(src, list)
        joined = "".join(src) if is_list else str(src)

        if "READER_MODEL_REVISION" in joined and "[step1.1 config]" in joined:
            joined, n1 = re.subn(r'READER_MODEL_REVISION\s*=\s*["\'][^"\']+["\']', f'READER_MODEL_REVISION = "{reader_rev}"', joined)
            joined, n2 = re.subn(r'Q2_MODEL_REVISION\s*=\s*["\'][^"\']+["\']', f'Q2_MODEL_REVISION = "{STEP7_Q2_REV}"', joined)
            joined, _ = re.subn(r'RUN_ID\s*=\s*["\'][^"\']+["\']', f'RUN_ID = "{run_id}"', joined)
            if bge_rev:
                joined, nb1 = re.subn(
                    r'("bge"\s*:\s*\{\s*"model"\s*:\s*")BAAI/bge-reranker-v2-m3("\s*,\s*"revision"\s*:\s*")[^"]+(")',
                    lambda m: f'{m.group(1)}{bge_repo}{m.group(2)}{bge_rev}{m.group(3)}',
                    joined,
                )
                assert nb1 == 1, "Failed to update RERANKER_CONFIGS['bge'] in [step1.1 config]"
            if "V4_ASSETS_REVISION" in joined:
                joined, _ = re.subn(r'V4_ASSETS_REVISION\s*=\s*["\'][^"\']+["\']', f'V4_ASSETS_REVISION = "{v4_assets_rev}"', joined)
            else:
                joined = joined + f'\nV4_ASSETS_REVISION = "{v4_assets_rev}"\n'
            assert n1 > 0 and n2 > 0, "Failed to update model revisions in [step1.1 config]"
            cell["source"] = joined.splitlines(keepends=True) if is_list else joined
            updated_cfg = True

        elif "[step5.1 pipeline]" in joined:
            pipe_code = STEP13_C3_LTR_V4_CELL21_CODE
            if use_lplus:
                pipe_code = pipe_code.replace("USE_L_PLUS_K10_CAP6 = False", "USE_L_PLUS_K10_CAP6 = True", 1)
                pipe_code = pipe_code.replace("L_PLUS_RURI_BS = 96", f"L_PLUS_RURI_BS = {int(ruri_win_bs)}", 1)
            cell["source"] = pipe_code.splitlines(keepends=True) if is_list else pipe_code
            updated_pipe = True

        elif "[step6.1 retrieval]" in joined:
            fusion_name = (
                "step14e_c3_ltr_v4_surgical_lplus_k10_cap6"
                if use_lplus
                else "step13_c3_ftbge_asym_pairce_ltr_v4_knit_slot33"
            )
            joined = re.sub(r'"fusion"\s*:\s*"[^"]+"', f'"fusion": "{fusion_name}"', joined)
            cell["source"] = joined.splitlines(keepends=True) if is_list else joined

        elif "[step7.1 generation-config]" in joined and "def answer_prompt" in joined and "[step7.2 generator]" not in joined and use_footer:
            joined, np_rep = re.subn(
                r"def answer_prompt\(question,\s*contexts\):[\s\S]*?(?=\n\nprint\()",
                lambda _: P3_FOOTER_SANDWICH_ANSWER_PROMPT,
                joined,
            )
            assert np_rep == 1, "Failed to update answer_prompt in [step7.1 generation-config]"
            cell["source"] = joined.splitlines(keepends=True) if is_list else joined
            updated_ans_prompt = True

    assert updated_cfg and updated_pipe, f"Missing target cells (cfg={updated_cfg}, pipe={updated_pipe})"
    if use_footer:
        assert updated_ans_prompt, f"Failed to locate [step7.1 generation-config] for {prompt_variant}"
    return json.dumps(nb, ensure_ascii=False, indent=1)


def run_self_test() -> None:
    ast.parse(STEP13_C3_LTR_V4_CELL21_CODE)
    ast.parse(P3_FOOTER_SANDWICH_ANSWER_PROMPT)
    dummy_nb = json.dumps({
        "cells": [
            {"cell_type": "code", "source": [
                "# [step1.1 config]\n", 'RUN_ID = "old"\n',
                'EMBED_CONFIGS = {"bge": {"model": "BAAI/bge-m3", "revision": "emb_bge_keep"}}\n',
                'RERANKER_CONFIGS = {"bge": {"model": "BAAI/bge-reranker-v2-m3", "revision": "oldbge"}}\n',
                'Q2_MODEL_REVISION = "aaa"\n', 'READER_MODEL_REVISION = "bbb"\n',
            ]},
            {"cell_type": "code", "source": ["# [step5.1 pipeline]\n", "pass\n"]},
            {"cell_type": "code", "source": ["# [step7.1 generation-config]\n", "def answer_prompt(question, contexts):\n    return ''\n\nprint('ok')\n"]},
            {"cell_type": "code", "source": ["# [step7.2 generator] 編集不要\n", "x = 1\n"]},
            {"cell_type": "code", "source": ["# [step8.1 generation] 編集不要\n", "y = 2\n"]},
        ]
    })
    out_p0 = build_v4_submission_notebook(dummy_nb, DEFAULT_CHAMP_ANS_REV, "v4_rev_test", "run_v4_old_ans", bge_repo=DEFAULT_BGE_REPO, bge_rev="bge_rev_test", prompt_variant="p0_current")
    p0 = json.loads(out_p0)
    c0 = "".join(p0["cells"][0]["source"])
    assert f'READER_MODEL_REVISION = "{DEFAULT_CHAMP_ANS_REV}"' in c0
    assert 'V4_ASSETS_REVISION = "v4_rev_test"' in c0
    assert f'"model": "{DEFAULT_BGE_REPO}", "revision": "bge_rev_test"' in c0
    assert '"model": "BAAI/bge-m3", "revision": "emb_bge_keep"' in c0
    assert "".join(p0["cells"][3]["source"]) == "# [step7.2 generator] 編集不要\nx = 1\n"
    assert "".join(p0["cells"][4]["source"]) == "# [step8.1 generation] 編集不要\ny = 2\n"

    out_p3 = build_v4_submission_notebook(dummy_nb, "new_ans_rev", "v4_rev_test", "run_v4_new_ans", bge_repo=DEFAULT_BGE_REPO, bge_rev="bge_rev_test", prompt_variant="p3_footer_sandwich")
    p3 = json.loads(out_p3)
    assert "[/chunk_id=" in "".join(p3["cells"][2]["source"])

    out_lp = build_v4_submission_notebook(dummy_nb, "new_ans_rev", "v4_rev_test", "run_v4_lplus", bge_repo=DEFAULT_BGE_REPO, bge_rev="bge_rev_test", prompt_variant="l_plus_k10_cap6", ruri_win_bs=64)
    lp = json.loads(out_lp)
    c1_lp = "".join(lp["cells"][1]["source"])
    assert "USE_L_PLUS_K10_CAP6 = True" in c1_lp and "L_PLUS_RURI_BS = 64" in c1_lp
    assert "[/chunk_id=" in "".join(lp["cells"][2]["source"])
    assert "".join(lp["cells"][3]["source"]) == "# [step7.2 generator] 編集不要\nx = 1\n"
    assert "".join(lp["cells"][4]["source"]) == "# [step8.1 generation] 編集不要\ny = 2\n"

    # Execute pruning & structural gate functions directly from STEP13_C3_LTR_V4_CELL21_CODE (isolated namespace)
    import numpy as _np
    from collections import defaultdict as _dd
    ns = {"np": _np, "defaultdict": _dd, "re": re, "unicodedata": __import__("unicodedata"), "_PHASE6_CACHE": {}, "RRF_K": 60, "RETRIEVERS": [], "DENSE_NAMES": [], "DENSE_RESULTS": {}, "bm25": None}
    exec(STEP13_C3_LTR_V4_CELL21_CODE, ns)
    qs_t = [
        {"q_id": "q_br", "question": "作品Aの監督の生年は？"},
        {"q_id": "q_cm", "question": "対象Xと対象Yで早いのは？"},
    ]
    cm_t = {
        1: {"chunk_id": 1, "title": "作品A", "text": "作品Aは映画です。監督は人物Bである。公開は2000年です。"},
        2: {"chunk_id": 2, "title": "人物B", "text": "人物Bは俳優。1970年に生まれた。趣味は読書。"},
        3: {"chunk_id": 3, "title": "ノイズ1", "text": "無関係な1文目。無関係な2文目。無関係な3文目。"},
        4: {"chunk_id": 4, "title": "対象X", "text": "対象Xは2001年に設立された。所在地は東京。"},
        5: {"chunk_id": 5, "title": "対象Y", "text": "対象Yは1999年に設立された。所在地は大阪。"},
    }
    sigs_t = {
        "q_br": {"base_cids": [1, 3, 2], "pass2_active": True, "best_prim": 2, "best_partner": 1, "best_pair_prob": 0.65, "bp_is_p2_spec": True, "has_directed_rec": True},
        "q_cm": {"base_cids": [4, 5, 3], "pass2_active": True, "best_prim": 4, "best_partner": 5, "best_pair_prob": 0.72, "bp_is_p2_spec": False, "has_directed_rec": False},
    }
    p2_t = {"q_br": ["人物B 生年"], "q_cm": ["対象X 設立年"]}
    def _mock_sc(pqs, pps):
        return [-5.0 if "無関係" in p else 2.0 for p in pps]
    gi = ns["_apply_lplus_k10_cap6_batch"](qs_t, sigs_t, p2_t, cm_t, score_fn=_mock_sc)
    assert len(gi) == 2
    assert [c["chunk_id"] for c in gi[0]["contexts"][-2:]] == [1, 2]  # Bridge PairTail [..., partner, primary]
    assert [c["chunk_id"] for c in gi[1]["contexts"]] == [4, 5]       # Comparison order preserved, low-CE noise dropped!
    # Verify _surgical_slot_select(..., p2_k=10) extends beyond K=7 when USE_L_PLUS_K10_CAP6=True
    cids_k = _np.array(list(range(10, 22)), dtype=_np.int64)
    s_k = _np.linspace(1.0, 0.0, 12)
    aux_k = {"pass2_active": True, "p1_rb": _np.linspace(1.0, 0.0, 12), "p2_rb": _np.linspace(0.0, 1.0, 12)}
    sel_10 = ns["_surgical_slot_select"](cids_k, s_k, aux_k, [], _np.zeros(0), p2_k=10)
    assert len(sel_10) == 10
    print("UPLOAD_STEP13_LTR_V4_HF_SELF_TEST_PASSED", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Upload Retrieval v4 Assets (+ optional Answerer) to HF & build T4 notebook")
    parser.add_argument("--ft_bge_dir", default=DEFAULT_FT_BGE_DIR)
    parser.add_argument("--pair_ce_dir", default=DEFAULT_PAIR_CE_DIR)
    parser.add_argument("--ltr_bundle", default=DEFAULT_LTR_V4_BUNDLE)
    parser.add_argument("--model_dir", default="", help="Optional new Answerer dir; omit to reuse --reader_rev or Champ f78c58c1")
    parser.add_argument("--reader_rev", default="", help="Optional existing HF Answerer revision to reuse without re-uploading")
    parser.add_argument("--prompt_variant", choices=("p0_current", "p3_footer_sandwich", "l_plus_k10_cap6"), default="p0_current")
    parser.add_argument("--ruri_win_bs", type=int, default=96)
    parser.add_argument("--ans_repo", default=DEFAULT_ANS_REPO)
    parser.add_argument("--q2_repo", default=DEFAULT_Q2_REPO)
    parser.add_argument("--bge_repo", default=DEFAULT_BGE_REPO)
    parser.add_argument("--bge_rev", default="", help="Skip re-uploading FT-BGE if already uploaded")
    parser.add_argument("--v4_assets_rev", default="", help="Skip re-uploading Pair-Primary-CE + LTR v4 bundle if already uploaded")
    parser.add_argument("--private", action="store_true", help="Create BGE repo as private if creating newly")
    parser.add_argument("--base_nb", default=DEFAULT_BASE_NB)
    parser.add_argument("--out_nb", default=DEFAULT_OUT_NB)
    parser.add_argument("--run_id", default="step13_ltr_v4_knit_old_champ_ans_hf")
    parser.add_argument("--self_test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        run_self_test()
        return

    from huggingface_hub import HfApi

    token = os.environ.get("HF_TOKEN") or os.environ.get("HF_WRITE_TOKEN")
    if not token:
        try:
            from google.colab import userdata
            token = userdata.get("HF_TOKEN")
        except Exception:
            token = None
    api = HfApi(token=token)

    reader_rev = args.reader_rev.strip() or DEFAULT_CHAMP_ANS_REV
    if args.model_dir:
        if not (os.path.isfile(os.path.join(args.model_dir, "config.json")) and os.path.isfile(os.path.join(args.model_dir, "model.safetensors"))):
            raise FileNotFoundError(f"Missing model files in {args.model_dir}")
        finalize_qwen_model_dir(args.model_dir, fetch_base_qwen_config(), ref_dir=args.model_dir)
        print(f"[Upload Ans] Uploading {args.model_dir} -> {args.ans_repo} ...", flush=True)
        c_ans = api.upload_folder(
            folder_path=args.model_dir,
            repo_id=args.ans_repo,
            repo_type="model",
            commit_message=f"Upload Answerer ({args.prompt_variant})",
        )
        reader_rev = c_ans.oid
        print(f"[Upload Ans] New Answerer revision: {reader_rev}", flush=True)

    bge_rev = args.bge_rev.strip()
    if not bge_rev:
        if not (os.path.isfile(os.path.join(args.ft_bge_dir, "config.json")) and os.path.isfile(os.path.join(args.ft_bge_dir, "model.safetensors"))):
            raise FileNotFoundError(f"Missing model files in {args.ft_bge_dir}")
        print(f"[Upload FT-BGE] Creating/uploading {args.ft_bge_dir} -> {args.bge_repo} ...", flush=True)
        api.create_repo(repo_id=args.bge_repo, repo_type="model", private=args.private, exist_ok=True)
        c_bge = api.upload_folder(
            folder_path=args.ft_bge_dir,
            repo_id=args.bge_repo,
            repo_type="model",
            commit_message="Step 13.1: Upload full fine-tuned BGE-reranker-v2-m3 (val_top1=0.7350)",
        )
        bge_rev = c_bge.oid
        print(f"[Upload FT-BGE] New FT-BGE revision: {bge_rev}", flush=True)

    v4_rev = args.v4_assets_rev.strip()
    if not v4_rev:
        if not (os.path.isfile(os.path.join(args.pair_ce_dir, "config.json")) and os.path.isfile(os.path.join(args.pair_ce_dir, "model.safetensors"))):
            raise FileNotFoundError(f"Missing model files in {args.pair_ce_dir}")
        if not os.path.isfile(args.ltr_bundle):
            raise FileNotFoundError(f"Missing LTR v4 bundle: {args.ltr_bundle}")

        stage_root = tempfile.mkdtemp(prefix="v4_assets_stage_")
        try:
            shutil.copytree(args.pair_ce_dir, os.path.join(stage_root, "pair_primary_ce"))
            shutil.copy2(args.ltr_bundle, os.path.join(stage_root, "ltr_v4_bundle.pkl"))
            print(f"[Upload v4 Assets] Uploading pair_primary_ce + ltr_v4_bundle.pkl -> {args.q2_repo}/v4_assets ...", flush=True)
            c_v4 = api.upload_folder(
                folder_path=stage_root,
                path_in_repo="v4_assets",
                repo_id=args.q2_repo,
                repo_type="model",
                commit_message="Step 13 Retrieval v4 assets (Full Pair-Primary-CE + LTR_v4_KNIT_Slot33)",
            )
            v4_rev = c_v4.oid
            print(f"[Upload v4 Assets] New V4_ASSETS_REVISION: {v4_rev}", flush=True)
        finally:
            shutil.rmtree(stage_root, ignore_errors=True)

    with open(args.base_nb, encoding="utf-8") as f:
        base_txt = f.read()
    out_txt = build_v4_submission_notebook(
        base_txt, reader_rev, v4_rev, args.run_id,
        bge_repo=args.bge_repo, bge_rev=bge_rev, prompt_variant=args.prompt_variant,
        ruri_win_bs=args.ruri_win_bs,
    )

    base_nb = json.loads(base_txt)
    out_nb = json.loads(out_txt)
    for idx in range(len(base_nb["cells"])):
        src_b = "".join(base_nb["cells"][idx].get("source", []))
        if "[step7.2 generator]" in src_b or "[step8.1 generation]" in src_b:
            src_o = "".join(out_nb["cells"][idx].get("source", []))
            assert src_b == src_o, f"Locked cell {idx} was modified!"

    os.makedirs(os.path.dirname(args.out_nb), exist_ok=True)
    with open(args.out_nb, "w", encoding="utf-8") as f:
        f.write(out_txt)

    print(f"[Notebook] Saved T4 submission notebook -> {args.out_nb}", flush=True)
    print(f"[Notebook] RUN_ID={args.run_id}", flush=True)
    print(f"[Notebook] Q2_MODEL_REVISION={STEP7_Q2_REV}", flush=True)
    print(f"[Notebook] FT_BGE={args.bge_repo}@{bge_rev}", flush=True)
    print(f"[Notebook] V4_ASSETS_REVISION={v4_rev}", flush=True)
    print(f"[Notebook] READER_MODEL_REVISION={reader_rev} (prompt={args.prompt_variant})", flush=True)


if __name__ == "__main__":
    main()
