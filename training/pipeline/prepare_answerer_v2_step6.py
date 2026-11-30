#!/usr/bin/env python3
"""Step 6 Data Prep: Full-Pipeline Dual-Axis Answerer v2 SFT Dataset (G4 Optimized).

Constructs a ~22,300-item training set preserving the winning Phase 3 ~60% 2-hop /
~40% 1-hop ratio while fixing ordering and human natural QA gaps:
  1. Synthetic Multi-Hop (100% kept, ~11,700 items) + Synthetic 1-Hop (4,000 items):
     Re-aligned from `70% ascending + 15% hop_tail` to the `0.73256` production
     `cond_slot_3_3 descending` ordering, with zero title overlap against both
     `rag_eval_1200.jsonl` and `eval_natural_core.jsonl`.
  2. Human Natural 1-Hop (`JSQuAD` 2,500 + `JaQuAD` 2,500 = 5,000 train + 350 val)
     + Rule-Linked 2-Hop Numeric/YES-NO Comparisons (~1,630 train + 150 val):
     Hard negatives mined via FULL production pipeline on G4:
       GPU BM25 + Ruri Dense + BGE Dense -> RRF -> P2 Fine-tuned Ruri Reranker
       + BGE Reranker (`0.55 * z(Ruri) + 0.45 * z(BGE)`) + same-article sibling
       chunks, formatted at K=5/7 (`cond_slot_3_3 descending`) with 10% abstention.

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
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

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

from prepare_natural_qa_corpus_match import clean_title  # noqa: E402

PROMPT_HEADER = (
    "次の資料だけを根拠に質問に答えてください。資料から答えを確定できない場合は"
    "answer を「資料からは特定できません」、chunk_id を null としてください。\n"
    "回答の説明は含めず、JSONだけを返してください。キーは answer と chunk_id の2つです。"
    "answer は短い回答文字列、chunk_id は回答の根拠として最も直接的な資料の chunk_id(整数)を1つだけにしてください。\n"
    '形式: {"answer":"回答文字列","chunk_id":整数}\n\n'
    "資料:\n"
)
PROMPT_Q_SEP = "\n\n質問: "
ABSTAIN_TARGET = json.dumps({"answer": "資料からは特定できません", "chunk_id": None}, ensure_ascii=False, separators=(",", ":"))
_CHUNK_HDR_RE = re.compile(r"(?:^|\n\n)\[chunk_id=(\d+)\][^\S\n]*")
DEFAULT_P2_RURI_RERANKER = (
    "/content/drive/MyDrive/llm2026-final/Productions20261118/"
    "Phase3_train_answerer_model/Phase3_train_p1_answerer/p2_reranker_model/best_ruri_reranker"
)
HF_P2_RURI_REPO = "haruaki-lab/ruri-v3-reranker-310m-for-multihop"
HF_P2_RURI_REV = "d2952349d95abc5d880009d0a3a01bd54905e768"


def format_answer_prompt(question: str, contexts: Sequence[Dict[str, Any]]) -> str:
    """Format Answerer prompt byte-for-byte identical to rag_baseline [step7.1]."""
    ctx_txt = "\n\n".join(
        "[chunk_id=%d] %s\n%s" % (int(c["chunk_id"]), c["title"], c["text"])
        for c in contexts
    )
    return PROMPT_HEADER + ctx_txt + PROMPT_Q_SEP + question


def parse_answer_prompt(prompt: str) -> Tuple[List[Dict[str, Any]], str]:
    """Parse (contexts_list, question) from a prompt built by answer_prompt()."""
    if not prompt or PROMPT_Q_SEP not in prompt or "資料:\n" not in prompt:
        return [], ""
    head_and_docs, question = prompt.rsplit(PROMPT_Q_SEP, 1)
    _, docs_str = head_and_docs.split("資料:\n", 1)
    matches = list(_CHUNK_HDR_RE.finditer(docs_str))
    if not matches:
        return [], question

    contexts: List[Dict[str, Any]] = []
    for i, m in enumerate(matches):
        cid = int(m.group(1))
        end = matches[i + 1].start() if i + 1 < len(matches) else len(docs_str)
        body = docs_str[m.end():end]
        if "\n" in body:
            title, text = body.split("\n", 1)
        else:
            title, text = body, ""
        contexts.append({"chunk_id": cid, "title": title, "text": text})
    return contexts, question


def load_jsonl(path: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s:
                rows.append(json.loads(s))
    return rows


def extract_eval_titles(paths: Sequence[str]) -> Set[str]:
    titles: Set[str] = set()
    for p in paths:
        if not p or not os.path.isfile(p):
            continue
        with open(p, encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if not s:
                    continue
                obj = json.loads(s)
                for t in obj.get("supporting_titles", []):
                    if t:
                        titles.add(clean_title(t))
    return titles


def _record_clean_titles(rec: Dict[str, Any]) -> Set[str]:
    return {clean_title(t) for t in rec.get("supporting_titles", []) if t}


def _place_contexts_cond_slot_desc(
    q_type: str,
    prim_chunk: Optional[Dict[str, Any]],
    supp_other: Sequence[Dict[str, Any]],
    distractors_desc: Sequence[Dict[str, Any]],
    is_unans: bool,
    target_k: int,
    rng: random.Random,
) -> List[Dict[str, Any]]:
    """Arrange chunks matching production `0.73256` cond_slot_3_3 (descending) distribution."""
    others = list(supp_other)
    dists = list(distractors_desc)

    if is_unans or prim_chunk is None:
        combined = others[:2] + dists
        seen: Set[int] = set()
        out: List[Dict[str, Any]] = []
        for c in combined:
            cid = int(c["chunk_id"])
            if cid not in seen:
                seen.add(cid)
                out.append(c)
            if len(out) >= target_k:
                break
        return out

    prim_cid = int(prim_chunk["chunk_id"])
    rest_supp = [c for c in others if int(c["chunk_id"]) != prim_cid]
    pool_rest = [c for c in (rest_supp + dists) if int(c["chunk_id"]) != prim_cid]
    n = min(target_k, 1 + len(pool_rest))
    if n <= 1:
        return [prim_chunk]

    slots: List[Optional[Dict[str, Any]]] = [None] * n
    if q_type == "single_hop":
        raw_slot = rng.choices([0, 1, 2, 3, 4], weights=[55, 22, 12, 7, 4])[0]
        p_slot = min(raw_slot, n - 1)
        slots[p_slot] = prim_chunk
        fill = pool_rest[: n - 1]
    else:
        hop1 = rest_supp[0] if rest_supp else None
        extra_supp = rest_supp[1:]
        dists_only = [
            c for c in dists
            if int(c["chunk_id"]) != prim_cid and (hop1 is None or int(c["chunk_id"]) != int(hop1["chunk_id"]))
        ]

        if rng.random() < 0.80 and n >= 4:
            h1_slot = min(rng.choices([0, 1, 2], weights=[60, 28, 12])[0], n - 1)
            if hop1 is not None:
                slots[h1_slot] = hop1
            if rng.random() < 0.15:
                p2_candidates = [s for s in (0, 1, 2) if s < n and slots[s] is None]
            else:
                p2_candidates = [s for s in (3, 4, 5) if s < n and slots[s] is None]
            if not p2_candidates:
                p2_candidates = [s for s in range(n) if slots[s] is None]
            p2_weights = [60, 28, 12][: len(p2_candidates)]
            p_slot = rng.choices(p2_candidates, weights=p2_weights)[0]
            slots[p_slot] = prim_chunk
        else:
            p_slot = min(rng.choices([0, 1, 2, 3], weights=[45, 30, 15, 10])[0], n - 1)
            slots[p_slot] = prim_chunk
            if hop1 is not None:
                h1_cands = [s for s in range(n) if slots[s] is None]
                slots[h1_cands[0]] = hop1

        need = sum(1 for x in slots if x is None)
        fill = (extra_supp + dists_only)[:need]

    fi = 0
    for idx in range(n):
        if slots[idx] is None and fi < len(fill):
            slots[idx] = fill[fi]
            fi += 1
    return [c for c in slots if c is not None]


def realign_synthetic_record(
    rec: Dict[str, Any],
    forbidden_titles: Set[str],
    rng: random.Random,
) -> Optional[Dict[str, Any]]:
    """Filter leaks and reorder a synthetic SFT record to cond_slot_3_3 descending."""
    supp_titles = _record_clean_titles(rec)
    if supp_titles & forbidden_titles:
        return None

    chunks, question = parse_answer_prompt(rec.get("prompt", ""))
    if not chunks or not question:
        return None

    is_unans = int(rec.get("is_unanswerable", 0)) == 1 or rec.get("primary_chunk_id") is None
    prim_cid = None if is_unans else int(rec["primary_chunk_id"])

    prim_chunk = next((c for c in chunks if prim_cid is not None and int(c["chunk_id"]) == prim_cid), None)
    if not is_unans and prim_chunk is None:
        return None

    supp_other = [
        c for c in chunks
        if (prim_cid is None or int(c["chunk_id"]) != prim_cid) and clean_title(c["title"]) in supp_titles
    ]
    supp_ids_seen = {int(c["chunk_id"]) for c in supp_other}
    if prim_cid is not None:
        supp_ids_seen.add(prim_cid)

    distractors = [c for c in reversed(chunks) if int(c["chunk_id"]) not in supp_ids_seen]
    qt = rec.get("q_type", "single_hop")

    reordered = _place_contexts_cond_slot_desc(
        qt, prim_chunk, supp_other, distractors, is_unans, target_k=len(chunks), rng=rng
    )
    return {
        "q_id": rec["q_id"],
        "q_type": qt,
        "source": "synthetic_realigned",
        "supporting_titles": rec.get("supporting_titles", []),
        "n_contexts": len(reordered),
        "is_unanswerable": int(is_unans),
        "primary_chunk_id": None if is_unans else prim_cid,
        "prompt": format_answer_prompt(question, reordered),
        "target": rec["target"],
    }


def select_extra_split_items(
    extra_items: Sequence[Dict[str, Any]],
    part_a_val_titles: Set[str],
    max_nat_val: int,
    max_rule_val: int,
    max_nat_train: int,
    max_rule_train: int,
    seed: int = 42,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Set[str]]:
    """Pre-select title-disjoint train & val items BEFORE GPU retrieval so no compute is wasted."""
    rng = random.Random(seed)
    nat_pool = [it for it in extra_items if it.get("q_type") == "single_hop" and not (_record_clean_titles(it) & part_a_val_titles)]
    rule_pool = [it for it in extra_items if it.get("q_type") != "single_hop" and not (_record_clean_titles(it) & part_a_val_titles)]

    val_items: List[Dict[str, Any]] = []
    val_titles: Set[str] = set()

    def _pick_grouped_val(pool: Sequence[Dict[str, Any]], quota: int) -> None:
        if quota <= 0:
            return
        by_t: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for it in pool:
            ts = sorted(_record_clean_titles(it))
            by_t[ts[0] if ts else it["q_id"]].append(it)
        keys = list(by_t.keys())
        rng.shuffle(keys)
        ordered = [k for k in keys if k in val_titles] + [k for k in keys if k not in val_titles]
        picked = 0
        for k in ordered:
            if picked >= quota:
                break
            for it in by_t[k]:
                if picked >= quota:
                    break
                val_items.append(it)
                val_titles.update(_record_clean_titles(it))
                picked += 1

    _pick_grouped_val(rule_pool, max_rule_val)
    _pick_grouped_val(nat_pool, max_nat_val)
    used_val_titles = {t for it in val_items for t in _record_clean_titles(it)}

    nat_tr_clean = [it for it in nat_pool if not (_record_clean_titles(it) & used_val_titles)]
    rule_tr_clean = [it for it in rule_pool if not (_record_clean_titles(it) & used_val_titles)]

    # Balance JSQuAD vs JaQuAD in the human natural 1-hop train sample
    by_src: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for it in nat_tr_clean:
        by_src[it.get("synthesis_source", "natural")].append(it)
    for lst in by_src.values():
        rng.shuffle(lst)
    nat_tr_sel: List[Dict[str, Any]] = []
    srcs = sorted(by_src.keys())
    per_src = max(1, max_nat_train // max(1, len(srcs)))
    chosen_qids: Set[str] = set()
    for s in srcs:
        for it in by_src[s][:per_src]:
            nat_tr_sel.append(it)
            chosen_qids.add(it["q_id"])
    if len(nat_tr_sel) < max_nat_train:
        rem = [it for it in nat_tr_clean if it["q_id"] not in chosen_qids]
        rng.shuffle(rem)
        nat_tr_sel.extend(rem[: max_nat_train - len(nat_tr_sel)])

    rng.shuffle(rule_tr_clean)
    train_items = nat_tr_sel[:max_nat_train] + rule_tr_clean[:max_rule_train]
    rng.shuffle(train_items)
    rng.shuffle(val_items)
    return train_items, val_items, used_val_titles


def _ensure_local_rag_data(local_data: str, full_dense: bool, download_if_missing: bool) -> None:
    from benchmark_rag_retrieval import EMB_INDICES, HF_REPO, HF_REVISION

    chunks_dir = os.path.join(local_data, "data", "chunks")
    index_root = os.path.join(local_data, "index")
    req_indices = ["bm25-sudachi-c"] + ([EMB_INDICES["ruri"], EMB_INDICES["bge"]] if full_dense else [])
    missing = (
        not os.path.isdir(chunks_dir)
        or not any(f.startswith("chunks-") and f.endswith(".jsonl") for f in os.listdir(chunks_dir))
        or not os.path.isfile(os.path.join(index_root, "chunk_offsets.npy"))
        or any(not os.path.isfile(os.path.join(index_root, idx_name, "index_config.json")) for idx_name in req_indices)
    )
    if not missing:
        return
    if not download_if_missing:
        raise FileNotFoundError(
            f"Missing chunks or indices ({req_indices}) under {local_data}. Re-run with --download_if_missing."
        )
    from huggingface_hub import get_token, snapshot_download

    token = os.environ.get("HF_READ_TOKEN") or os.environ.get("HF_TOKEN") or get_token()
    patterns = ["data/chunks/chunks-*.jsonl", "index/chunk_offsets.npy"] + [f"index/{s}/*" for s in req_indices]
    print(f"[Download] Fetching {patterns} to {local_data} ...", flush=True)
    snapshot_download(
        repo_id=HF_REPO, repo_type="dataset", revision=HF_REVISION,
        local_dir=local_data, allow_patterns=patterns, token=token,
    )


def _resolve_ruri_reranker_spec(base_spec: Dict[str, Any], override_path: str) -> Dict[str, Any]:
    if override_path and os.path.isdir(override_path) and os.path.isfile(os.path.join(override_path, "config.json")):
        return {**base_spec, "model": override_path, "revision": None}
    return {**base_spec, "model": HF_P2_RURI_REPO, "revision": HF_P2_RURI_REV}


def retrieve_extra_negatives_full_pipeline(
    items: Sequence[Dict[str, Any]],
    local_data: str,
    title_to_cids: Dict[str, List[int]],
    cid_to_title: Sequence[Optional[str]],
    forbidden_titles: Set[str],
    ruri_reranker_path: str,
    ruri_weight: float,
    top_k_rerank: int,
    embed_batch_size: int,
    rerank_batch_size: int,
    fast_bm25_only: bool,
    seed: int,
) -> Tuple[Dict[str, List[Tuple[int, float]]], Dict[int, Dict[str, Any]]]:
    """Run GPU BM25 + Ruri/BGE Dense RRF -> P2 Ruri + BGE Reranker to rank hard negatives."""
    from benchmark_rag_retrieval import BM25Searcher, ChunkStore, EMBED_CONFIGS, EMB_INDICES, RERANKER_CONFIGS, rrf_fuse, search_dense_index
    from prepare_p1_answerer_data import run_bm25_gpu_batch, score_reranker_pairs_gpu_fast, zscore_scores

    rng = random.Random(seed)
    index_root = os.path.join(local_data, "index")
    chunks_dir = os.path.join(local_data, "data", "chunks")
    unique_qs = list(dict.fromkeys(it["question"] for it in items))

    bm25 = BM25Searcher(os.path.join(index_root, "bm25-sudachi-c"))
    bm25_res = run_bm25_gpu_batch(bm25, unique_qs, k=30, batch_size=512)
    del bm25
    gc.collect()

    dense_res: Dict[str, Dict[str, List[Tuple[int, float]]]] = {}
    if not fast_bm25_only:
        for dname in ("ruri", "bge"):
            dense_res[dname] = search_dense_index(
                os.path.join(index_root, EMB_INDICES[dname]),
                EMBED_CONFIGS[dname],
                unique_qs,
                top_k=30,
                embed_bs=embed_batch_size,
                query_bs=2048,
                name=f"step6_{dname}",
            )

    cands_by_qid: Dict[str, List[int]] = {}
    needed_cids: Set[int] = set()
    for it in items:
        qid, q = it["q_id"], it["question"]
        supp = [int(c) for c in it.get("supporting_chunk_ids", [])]
        supp_set = set(supp)
        needed_cids.update(supp)

        if fast_bm25_only:
            base_ranked = [int(c) for c, _ in bm25_res.get(q, [])[:top_k_rerank]]
        else:
            fused = rrf_fuse({
                "bm25": bm25_res.get(q, []),
                "ruri": dense_res["ruri"].get(q, []),
                "bge": dense_res["bge"].get(q, []),
            }, k=60)
            base_ranked = [int(c) for c, _ in fused[:top_k_rerank]]

        # Add up to 4 same-article sibling chunks so intra-article hard distractors enter reranking
        sibs: List[int] = []
        for t in it.get("supporting_titles", []):
            sibs.extend(c for c in title_to_cids.get(t, []) if int(c) not in supp_set)
        rng.shuffle(sibs)

        merged_cands = list(dict.fromkeys(sibs[:4] + base_ranked + supp))
        cands_by_qid[qid] = merged_cands
        needed_cids.update(merged_cands)

    valid_all_cids = [cid for cid, t in enumerate(cid_to_title) if t and clean_title(t) not in forbidden_titles]
    rng.shuffle(valid_all_cids)
    fallback_cids = valid_all_cids[:6000]
    needed_cids.update(fallback_cids)

    print(f"[PrepV2:PartB] Fetching {len(needed_cids):,} candidate chunks from ChunkStore...", flush=True)
    cs = ChunkStore(chunks_dir, index_root)
    chunk_map = {int(c["chunk_id"]): c for c in cs.get_chunks(sorted(needed_cids))}
    cs.close()

    scores_by_qid: Dict[str, Dict[int, float]] = {}
    if not fast_bm25_only:
        flat_meta: List[Tuple[str, int]] = []
        flat_qs: List[str] = []
        flat_ps: List[str] = []
        for it in items:
            qid, q = it["q_id"], it["question"]
            for c in cands_by_qid[qid]:
                if c in chunk_map:
                    flat_meta.append((qid, c))
                    flat_qs.append(q)
                    flat_ps.append(chunk_map[c]["title"] + "\n" + chunk_map[c]["text"])

        ruri_spec = _resolve_ruri_reranker_spec(RERANKER_CONFIGS["ruri"], ruri_reranker_path)
        bge_spec = RERANKER_CONFIGS["bge"]
        print(
            f"[PrepV2:PartB] Reranking {len(flat_qs):,} pairs with P2 Ruri ({ruri_spec['model']}) + BGE...",
            flush=True,
        )
        raw_ruri = score_reranker_pairs_gpu_fast(
            ruri_spec, flat_qs, flat_ps, batch_size=rerank_batch_size, num_workers=4,
            log_interval=50000, label="Rerank:P2Ruri",
        )
        raw_bge = score_reranker_pairs_gpu_fast(
            bge_spec, flat_qs, flat_ps, batch_size=rerank_batch_size, num_workers=4,
            log_interval=50000, label="Rerank:BGE",
        )

        ruri_map: Dict[str, Dict[int, float]] = defaultdict(dict)
        bge_map: Dict[str, Dict[int, float]] = defaultdict(dict)
        for (qid, cid), sr, sb in zip(flat_meta, raw_ruri, raw_bge):
            ruri_map[qid][cid] = sr
            bge_map[qid][cid] = sb

        w_r = float(ruri_weight)
        w_b = 1.0 - w_r
        for it in items:
            qid = it["q_id"]
            rz = zscore_scores(ruri_map.get(qid, {}))
            bz = zscore_scores(bge_map.get(qid, {}))
            scores_by_qid[qid] = {c: w_r * rz.get(c, 0.0) + w_b * bz.get(c, 0.0) for c in rz}
    else:
        for it in items:
            qid, q = it["q_id"], it["question"]
            bm_scores = dict(bm25_res.get(q, []))
            scores_by_qid[qid] = {
                c: float(bm_scores.get(c, 0.5))
                for c in cands_by_qid[qid] if c in chunk_map
            }

    ranked_with_scores: Dict[str, List[Tuple[int, float]]] = {}
    for it in items:
        qid = it["q_id"]
        sc_map = scores_by_qid.get(qid, {})
        ranked = sorted(sc_map.items(), key=lambda kv: (-kv[1], kv[0]))
        if len(ranked) < 10 and fallback_cids:
            seen = {c for c, _ in ranked}
            for fc in rng.sample(fallback_cids, min(15, len(fallback_cids))):
                if fc not in seen and fc in chunk_map:
                    seen.add(fc)
                    ranked.append((fc, -9.0))
        ranked_with_scores[qid] = ranked

    return ranked_with_scores, chunk_map


def build_extra_qa_records(
    extra_items: Sequence[Dict[str, Any]],
    chunk_map: Dict[int, Dict[str, Any]],
    ranked_scores_by_qid: Dict[str, List[Tuple[int, float]]],
    fallback_cids: Sequence[int] = (),
    neg_ratio: float = 0.10,
    seed: int = 42,
) -> Tuple[List[Dict[str, Any]], Counter]:
    """Construct K=5/7 cond_slot_3_3 desc SFT records using reranker-scored hard negatives."""
    rng = random.Random(seed)
    records: List[Dict[str, Any]] = []
    stats: Counter = Counter()

    for it in extra_items:
        qid = it["q_id"]
        qt = it.get("q_type", "single_hop")
        q = (it.get("question") or "").strip()
        ans = (it.get("answer") or "").strip()
        if not q or not ans or it.get("primary_chunk_id") is None:
            continue

        prim_cid = int(it["primary_chunk_id"])
        supp = [int(c) for c in it.get("supporting_chunk_ids", []) if int(c) in chunk_map]
        if prim_cid not in chunk_map or prim_cid not in supp:
            stats["skip_missing_chunk"] += 1
            continue
        supp_set = set(supp)

        neg_cids = [
            int(c) for c, _ in ranked_scores_by_qid.get(qid, [])
            if int(c) not in supp_set and int(c) in chunk_map
        ]
        tries = 0
        seen_neg = set(neg_cids)
        while len(neg_cids) < 8 and tries < 30 and fallback_cids:
            fc = int(rng.choice(fallback_cids))
            if fc not in supp_set and fc not in seen_neg and fc in chunk_map:
                seen_neg.add(fc)
                neg_cids.append(fc)
            tries += 1

        k_ctx = rng.choice([5, 5, 5, 5, 7]) if qt == "single_hop" else rng.choice([5, 6, 7, 7, 7])
        if len(neg_cids) < k_ctx - (0 if neg_ratio > 0 else len(supp)):
            stats["skip_few_neg"] += 1
            continue

        is_unans = rng.random() < neg_ratio and len(neg_cids) >= k_ctx
        if is_unans:
            if len(supp) >= 2 and rng.random() < 0.60:
                partial_supp = [chunk_map[c] for c in supp if c != prim_cid][:1]
                stats["extra_unans_partial"] += 1
            else:
                partial_supp = []
                stats["extra_unans_full"] += 1
            ordered_ctxs = _place_contexts_cond_slot_desc(
                qt, None, partial_supp, [chunk_map[c] for c in neg_cids], True, k_ctx, rng
            )
            target_str = ABSTAIN_TARGET
        else:
            prim_chunk = chunk_map[prim_cid]
            other_supp = [chunk_map[c] for c in supp if c != prim_cid]
            ordered_ctxs = _place_contexts_cond_slot_desc(
                qt, prim_chunk, other_supp, [chunk_map[c] for c in neg_cids], False, k_ctx, rng
            )
            target_str = json.dumps({"answer": ans, "chunk_id": prim_cid}, ensure_ascii=False, separators=(",", ":"))
            stats[f"extra_pos_{it.get('synthesis_source', qt)}"] += 1

        records.append({
            "q_id": qid,
            "q_type": qt,
            "source": it.get("synthesis_source", "natural_extra"),
            "supporting_titles": it.get("supporting_titles", []),
            "n_contexts": len(ordered_ctxs),
            "is_unanswerable": int(is_unans),
            "primary_chunk_id": None if is_unans else prim_cid,
            "prompt": format_answer_prompt(q, ordered_ctxs),
            "target": target_str,
        })

    return records, stats


def sample_synth_train_preserving_2hop(
    records: Sequence[Dict[str, Any]],
    max_1hop: int,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Keep 100% of synthetic 2-hop records and downsample synthetic 1-hop to avoid skew."""
    rng = random.Random(seed)
    two_hop = [r for r in records if r.get("q_type", "single_hop") != "single_hop"]
    one_hop = [r for r in records if r.get("q_type", "single_hop") == "single_hop"]
    rng.shuffle(one_hop)
    chosen = two_hop + one_hop[:max_1hop]
    rng.shuffle(chosen)
    return chosen


def run_self_test() -> None:
    rng = random.Random(42)
    mock_ctxs = [
        {"chunk_id": 100 + i, "title": f"記事{i}", "text": f"段落1\n\n段落2_{i}"}
        for i in range(1, 9)
    ]
    orig_prompt = format_answer_prompt("テスト質問ですか？", mock_ctxs[:6])
    parsed_ctxs, parsed_q = parse_answer_prompt(orig_prompt)
    assert parsed_q == "テスト質問ですか？"
    assert len(parsed_ctxs) == 6
    assert format_answer_prompt(parsed_q, parsed_ctxs) == orig_prompt

    # Verify Part A: 100% 2-hop retention & 1-hop cap + leakage check
    syn_list = [
        {
            "q_id": f"mh_{i}", "q_type": "bridge_strict", "supporting_titles": ["記事1", "記事6"],
            "is_unanswerable": 0, "primary_chunk_id": 106, "prompt": orig_prompt, "target": '{"answer":"答","chunk_id":106}',
        }
        for i in range(4)
    ] + [
        {
            "q_id": f"sh_{i}", "q_type": "single_hop", "supporting_titles": ["記事1"],
            "is_unanswerable": 0, "primary_chunk_id": 101, "prompt": orig_prompt, "target": '{"answer":"答","chunk_id":101}',
        }
        for i in range(6)
    ]
    realigned = [r for x in syn_list if (r := realign_synthetic_record(x, {"記事8"}, rng)) is not None]
    sampled = sample_synth_train_preserving_2hop(realigned, max_1hop=2, seed=42)
    assert sum(1 for r in sampled if r["q_type"] != "single_hop") == 4
    assert sum(1 for r in sampled if r["q_type"] == "single_hop") == 2

    # Verify Part B pre-selection title disjointness & reranker-ranked construction
    extra_items = [
        {
            "q_id": f"nat_{i}", "q_type": "single_hop", "question": f"Q{i}?", "answer": "42",
            "supporting_chunk_ids": [101], "primary_chunk_id": 101,
            "supporting_titles": [f"記事{1 + (i % 3)}"], "synthesis_source": "natural_jsquad_tr",
        }
        for i in range(6)
    ] + [
        {
            "q_id": f"rule_{i}", "q_type": "comparison_yesno", "question": f"R{i}?", "answer": "はい",
            "supporting_chunk_ids": [104, 105], "primary_chunk_id": 104,
            "supporting_titles": ["記事4", f"記事{5 + i}"], "synthesis_source": "rule_linked_yesno",
        }
        for i in range(3)
    ]
    tr_it, va_it, v_titles = select_extra_split_items(
        extra_items, part_a_val_titles=set(), max_nat_val=1, max_rule_val=1, max_nat_train=4, max_rule_train=2, seed=42
    )
    assert not ({t for r in tr_it for t in _record_clean_titles(r)} & v_titles)
    chunk_map = {c["chunk_id"]: c for c in mock_ctxs}
    ranked_mock = {it["q_id"]: [(100 + j, float(10 - j)) for j in range(1, 9)] for it in tr_it + va_it}
    ext_recs, _ = build_extra_qa_records(tr_it, chunk_map, ranked_mock, list(chunk_map.keys()), neg_ratio=0.0, seed=42)
    assert len(ext_recs) == len(tr_it)
    print("PREPARE_ANSWERER_V2_STEP6_SELF_TEST_PASSED", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 6: Prepare Full-Pipeline Dual-Axis Answerer v2 SFT Dataset")
    parser.add_argument(
        "--synth_train",
        default="/content/drive/MyDrive/llm2026-final/Productions20261118/Phase3_train_answerer_model/Phase3_train_p1_answerer/p1_answerer_data/p1_answerer_train.jsonl",
    )
    parser.add_argument(
        "--synth_val",
        default="/content/drive/MyDrive/llm2026-final/Productions20261118/Phase3_train_answerer_model/Phase3_train_p1_answerer/p1_answerer_data/p1_answerer_val.jsonl",
    )
    parser.add_argument(
        "--extra_qa_jsonl",
        default="/content/drive/MyDrive/llm2026-final/Productions20261118/Phase7_Next_Steps/natural_qa_matched_v1/train_natural_qa_extra.jsonl",
    )
    parser.add_argument(
        "--rag_eval_1200",
        default="/content/drive/MyDrive/llm2026-final/Productions20261118/Phase4_train_p3_q2_grpo/Phase4_train_p3_q2_grpo/rag_eval_1200.jsonl",
    )
    parser.add_argument(
        "--natural_eval_path",
        default="/content/drive/MyDrive/llm2026-final/Productions20261118/Phase7_Next_Steps/natural_qa_matched_v1/eval_natural_core.jsonl",
    )
    parser.add_argument("--local_data", default="/content/rag_data")
    parser.add_argument("--ruri_reranker_path", default=DEFAULT_P2_RURI_RERANKER)
    parser.add_argument("--ruri_weight", type=float, default=0.55)
    parser.add_argument("--top_k_rerank", type=int, default=15)
    parser.add_argument("--embed_batch_size", type=int, default=256)
    parser.add_argument("--rerank_batch_size", type=int, default=1024)
    parser.add_argument(
        "--out_dir",
        default="/content/drive/MyDrive/llm2026-final/Productions20261118/Phase7_Next_Steps/answerer_v2_data",
    )
    parser.add_argument("--max_synth_1hop_train", type=int, default=4000)
    parser.add_argument("--max_nat_1hop_train", type=int, default=5000)
    parser.add_argument("--max_rule_2hop_train", type=int, default=1800)
    parser.add_argument("--max_synth_val", type=int, default=500)
    parser.add_argument("--max_nat_val", type=int, default=350)
    parser.add_argument("--max_rule_val", type=int, default=150)
    parser.add_argument("--neg_ratio", type=float, default=0.10)
    parser.add_argument("--fast_bm25_only", action="store_true", help="Skip Dense + Reranker and use GPU BM25 + siblings only")
    parser.add_argument("--download_if_missing", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--self_test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        run_self_test()
        return

    t0 = time.time()
    rng = random.Random(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)

    forbidden_titles = extract_eval_titles([args.rag_eval_1200, args.natural_eval_path])
    print(f"[PrepV2] Forbidden eval article titles (Axis A + Axis B): {len(forbidden_titles):,}", flush=True)

    # Part A: Re-align synthetic SFT data -> cond_slot_3_3 descending
    synth_val_raw = load_jsonl(args.synth_val)
    part_a_val_all = [
        r for rec in synth_val_raw
        if (r := realign_synthetic_record(rec, forbidden_titles, rng)) is not None
    ]
    rng.shuffle(part_a_val_all)
    part_a_val = part_a_val_all[: args.max_synth_val]
    part_a_val_titles = {t for r in part_a_val for t in _record_clean_titles(r)}

    synth_train_raw = load_jsonl(args.synth_train)
    part_a_train_all = [
        r for rec in synth_train_raw
        if (r := realign_synthetic_record(rec, forbidden_titles, rng)) is not None
    ]
    print(
        f"[PrepV2:PartA] Re-aligned synthetic train={len(part_a_train_all):,}/{len(synth_train_raw):,}, "
        f"val={len(part_a_val):,}/{len(synth_val_raw):,}",
        flush=True,
    )

    # Pre-select Part B items cleanly BEFORE running GPU BM25 + Dense + Reranker retrieval
    extra_all = [
        it for it in load_jsonl(args.extra_qa_jsonl)
        if not (_record_clean_titles(it) & forbidden_titles)
    ]
    b_train_items, b_val_items, part_b_val_titles = select_extra_split_items(
        extra_all,
        part_a_val_titles=part_a_val_titles,
        max_nat_val=args.max_nat_val,
        max_rule_val=args.max_rule_val,
        max_nat_train=args.max_nat_1hop_train,
        max_rule_train=args.max_rule_2hop_train,
        seed=args.seed,
    )
    target_extra_items = b_train_items + b_val_items
    print(
        f"[PrepV2:PartB] Selected for full retrieval: train={len(b_train_items):,}, val={len(b_val_items):,} "
        f"(total={len(target_extra_items):,}, fast_bm25_only={args.fast_bm25_only})",
        flush=True,
    )

    _ensure_local_rag_data(args.local_data, full_dense=not args.fast_bm25_only, download_if_missing=args.download_if_missing)
    from benchmark_rag_retrieval import ChunkStore

    chunks_dir = os.path.join(args.local_data, "data", "chunks")
    index_root = os.path.join(args.local_data, "index")
    cs = ChunkStore(chunks_dir, index_root)
    cid_to_title, title_to_cids = cs.scan_all_titles(log_every=200)
    cs.close()

    ranked_scores_by_qid, chunk_map = retrieve_extra_negatives_full_pipeline(
        target_extra_items,
        local_data=args.local_data,
        title_to_cids=title_to_cids,
        cid_to_title=cid_to_title,
        forbidden_titles=forbidden_titles,
        ruri_reranker_path=args.ruri_reranker_path,
        ruri_weight=args.ruri_weight,
        top_k_rerank=args.top_k_rerank,
        embed_batch_size=args.embed_batch_size,
        rerank_batch_size=args.rerank_batch_size,
        fast_bm25_only=args.fast_bm25_only,
        seed=args.seed,
    )

    b_train_recs, st_b_tr = build_extra_qa_records(
        b_train_items, chunk_map, ranked_scores_by_qid, neg_ratio=args.neg_ratio, seed=args.seed
    )
    b_val_recs, st_b_va = build_extra_qa_records(
        b_val_items, chunk_map, ranked_scores_by_qid, neg_ratio=args.neg_ratio, seed=args.seed + 1
    )

    all_val_titles = part_a_val_titles | part_b_val_titles
    part_a_train_clean = [r for r in part_a_train_all if not (_record_clean_titles(r) & all_val_titles)]
    synth_train_sel = sample_synth_train_preserving_2hop(
        part_a_train_clean, max_1hop=args.max_synth_1hop_train, seed=args.seed
    )
    b_train_clean = [r for r in b_train_recs if not (_record_clean_titles(r) & all_val_titles)]

    train_recs = synth_train_sel + b_train_clean
    val_recs = list(part_a_val) + list(b_val_recs)
    rng.shuffle(train_recs)
    rng.shuffle(val_recs)

    # Final zero-leakage check across both eval axes and train/val split
    train_titles_final = {t for r in train_recs for t in _record_clean_titles(r)}
    val_titles_final = {t for r in val_recs for t in _record_clean_titles(r)}
    overlap_eval = (train_titles_final | val_titles_final) & forbidden_titles
    overlap_tv = train_titles_final & val_titles_final
    assert not overlap_eval, f"Eval title leak detected: {len(overlap_eval)}"
    assert not overlap_tv, f"Train/Val title leak detected: {len(overlap_tv)}"

    for p, rows in (
        (os.path.join(args.out_dir, "p1_answerer_train.jsonl"), train_recs),
        (os.path.join(args.out_dir, "p1_answerer_val.jsonl"), val_recs),
    ):
        with open(p, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    n_tr_1h = sum(1 for r in train_recs if r["q_type"] == "single_hop")
    n_tr_2h = len(train_recs) - n_tr_1h
    summary = {
        "train_count": len(train_recs),
        "val_count": len(val_recs),
        "train_1hop_count": n_tr_1h,
        "train_2hop_count": n_tr_2h,
        "train_2hop_ratio": round(n_tr_2h / max(1, len(train_recs)), 4),
        "retrieval_mode": "bm25_only" if args.fast_bm25_only else "full_bm25_dense_p2ruri_bge_rerank",
        "ruri_weight": args.ruri_weight,
        "train_by_source": dict(Counter(r["source"] for r in train_recs)),
        "train_by_type": dict(Counter(r["q_type"] for r in train_recs)),
        "val_by_source": dict(Counter(r["source"] for r in val_recs)),
        "val_by_type": dict(Counter(r["q_type"] for r in val_recs)),
        "train_unanswerable": int(sum(int(r["is_unanswerable"]) for r in train_recs)),
        "val_unanswerable": int(sum(int(r["is_unanswerable"]) for r in val_recs)),
        "part_b_train_stats": dict(st_b_tr),
        "part_b_val_stats": dict(st_b_va),
        "leak_check_eval_titles_overlap": len(overlap_eval),
        "leak_check_train_val_titles_overlap": len(overlap_tv),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    with open(os.path.join(args.out_dir, "answerer_v2_data_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    print(f"[Done] Saved Answerer v2 dataset to {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
