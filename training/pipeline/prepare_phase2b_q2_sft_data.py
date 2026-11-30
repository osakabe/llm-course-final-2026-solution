#!/usr/bin/env python3
"""
Phase 2B Step 1: Prepare SFT Dataset for Qwen3.5-0.8B 2-Pass Query Generation LoRA.

Reads `rag_ltr_train_pool.jsonl` (29,706 items), samples a balanced training set
(prioritizing all bridge_strict & bridge_relational + bridge_normal + comparison + single_hop),
runs fast Pass-1 retrieval (BM25 + Ruri Dense) against `/content/rag_data` to obtain
realistic Pass-1 top-4 chunks (including hard negatives), and builds SFT pairs:
  - Input: question + Pass-1 top-4 chunks
  - Target:
      * "NONE" if all required supporting chunks are already in Pass-1 top-3
      * hop2_question (or missing-hop sub-question) if a hop is missing from Pass-1 top-3

Compliance (Rule 6.2):
- Never prints or logs raw questions, answers, titles, or chunk texts.
- Only outputs aggregate counts and statistics.
"""

import argparse
from collections import Counter
import json
import os
import random
import sys
import time

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
FALLBACK_DRIVE_DIR = "/content/drive/MyDrive/5_大規模言語モデル2026/2"
for _p in (SCRIPT_DIR, FALLBACK_DRIVE_DIR):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

from benchmark_rag_retrieval import (
    BM25Searcher,
    ChunkStore,
    EMBED_CONFIGS,
    EMB_INDICES,
    HF_REPO,
    HF_REVISION,
    rrf_fuse,
    search_dense_index,
)


QUERY_GEN_INSTRUCTION = (
    "質問に答えるために、1回目の検索結果（上位チャンク）を踏まえて、"
    "不足している情報を補うための2回目の検索クエリを1つだけ生成してください。"
    "上位チャンクにすでに必要な情報がすべて揃っている場合は「NONE」とだけ出力してください。"
)


def format_q2_sft_prompt(question, top_chunks):
    """Format user prompt for 2-pass query generation (no system role, enable_thinking=False)."""
    ctx_lines = []
    for i, c in enumerate(top_chunks, 1):
        title = (c.get("title") or "").strip()
        text = (c.get("text") or "").strip()[:360]
        ctx_lines.append(f"[{i}] {title}\n{text}")
    ctx_block = "\n\n".join(ctx_lines)
    return f"{QUERY_GEN_INSTRUCTION}\n\n# 質問\n{question}\n\n# 1回目の検索結果（上位チャンク）\n{ctx_block}"


def select_balanced_pool(items, seed=42):
    """Select balanced ~13,000 queries emphasizing multi-hop bridge types."""
    rng = random.Random(seed)
    by_type = {}
    for it in items:
        by_type.setdefault(it["q_type"], []).append(it)
    for lst in by_type.values():
        rng.shuffle(lst)

    quotas = {
        "bridge_strict": 3000,
        "bridge_relational": 1500,
        "bridge_normal": 3500,
        "comparison_cross_date": 1200,
        "comparison_same_pred": 800,
        "single_hop": 3000,
    }
    selected = []
    for qt, qn in quotas.items():
        selected.extend(by_type.get(qt, [])[:qn])
    rng.shuffle(selected)
    return selected


def build_sft_records(selected_items, pass1_top_cids_by_qid, chunk_map, seed=42):
    """
    Construct SFT records with realistic Pass-1 contexts and NONE vs Q2 targets.
    Returns (records, stats_counter).
    """
    rng = random.Random(seed)
    records = []
    stats = Counter()

    for it in selected_items:
        qid = it["q_id"]
        qt = it["q_type"]
        q1 = it["question"]
        supp = [int(c) for c in it["supporting_chunk_ids"]]
        prim = int(it["primary_chunk_id"])
        p1_cids = list(pass1_top_cids_by_qid.get(qid, []))

        top3_set = set(p1_cids[:3])
        all_supp_in_top3 = bool(supp) and set(supp).issubset(top3_set)

        if qt == "single_hop":
            if all_supp_in_top3:
                target = "NONE"
                stats["single_hop_NONE"] += 1
            else:
                # If single-hop missed top-3, skip noisy examples or teach concise query
                continue
        elif qt.startswith("comparison_"):
            if all_supp_in_top3:
                target = "NONE"
                stats["comparison_NONE"] += 1
            else:
                # Determine which hop is missing and use its sub-question if available
                h1_c = supp[0] if len(supp) >= 1 else None
                h2_c = supp[1] if len(supp) >= 2 else None
                if h1_c is not None and h1_c not in top3_set and it.get("hop1_question"):
                    target = it["hop1_question"].strip()
                elif h2_c is not None and h2_c not in top3_set and it.get("hop2_question"):
                    target = it["hop2_question"].strip()
                elif it.get("hop2_question"):
                    target = it["hop2_question"].strip()
                else:
                    continue
                stats["comparison_Q2"] += 1
        elif qt.startswith("bridge_"):
            if all_supp_in_top3:
                target = "NONE"
                stats["bridge_NONE"] += 1
            else:
                # Ensure hop-1 chunk is present in the top-4 input context most of the time
                # so the model can actually read the bridge entity from the 1st-hop chunk!
                hop1_cid = supp[0] if supp[0] != prim else (supp[1] if len(supp) > 1 else supp[0])
                ctx_cids = [c for c in p1_cids[:4] if c != prim]
                if hop1_cid not in ctx_cids and hop1_cid in chunk_map:
                    ctx_cids = [hop1_cid] + ctx_cids[:3]
                    rng.shuffle(ctx_cids)
                ctx_cids = ctx_cids[:4]
                if not it.get("hop2_question"):
                    continue
                target = it["hop2_question"].strip()
                p1_cids = ctx_cids
                stats[f"{qt}_Q2"] += 1
        else:
            continue

        top_chunks = [chunk_map[c] for c in p1_cids[:4] if c in chunk_map]
        if not top_chunks:
            continue

        records.append({
            "q_id": qid,
            "q_type": qt,
            "prompt": format_q2_sft_prompt(q1, top_chunks),
            "target": target,
        })

    return records, stats


def run_self_test():
    mock_chunks = {
        10: {"chunk_id": 10, "title": "記事A", "text": "記事Aの本文。人物Bが監督した。"},
        20: {"chunk_id": 20, "title": "人物B", "text": "人物Bは1980年生まれ。"},
        30: {"chunk_id": 30, "title": "ダミー", "text": "関係ない記事。"},
    }
    mock_items = [
        {
            "q_id": "q1",
            "q_type": "single_hop",
            "question": "Aは？",
            "supporting_chunk_ids": [10],
            "primary_chunk_id": 10,
        },
        {
            "q_id": "q2",
            "q_type": "bridge_strict",
            "question": "Aの監督の誕生年は？",
            "supporting_chunk_ids": [10, 20],
            "primary_chunk_id": 20,
            "hop1_question": "Aの監督は？",
            "hop2_question": "人物Bの誕生年は？",
        },
    ]
    p1 = {"q1": [10, 30], "q2": [10, 30]}
    recs, stats = build_sft_records(mock_items, p1, mock_chunks)
    assert len(recs) == 2
    assert recs[0]["target"] == "NONE"
    assert recs[1]["target"] == "人物Bの誕生年は？"
    print("PHASE2B_PREP_SELF_TEST_PASSED", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Prepare Phase 2B Q2-Generation SFT Dataset")
    parser.add_argument(
        "--pool_path",
        default="/content/drive/MyDrive/llm2026-final/2. Data Spilit and Benchmark/rag_eval_splits/rag_ltr_train_pool.jsonl",
    )
    parser.add_argument(
        "--out_dir",
        default="/content/drive/MyDrive/llm2026-final/4. Q2 LoRA (Phase2b)/sft_data",
    )
    parser.add_argument("--local_data", default="/content/rag_data")
    parser.add_argument("--val_ratio", type=float, default=0.08)
    parser.add_argument("--embed_batch_size", type=int, default=128)
    parser.add_argument("--download_if_missing", action="store_true")
    parser.add_argument("--hf_token", default="")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--self_test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        run_self_test()
        return

    os.makedirs(args.out_dir, exist_ok=True)
    t0 = time.time()

    pool_items = []
    with open(args.pool_path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                pool_items.append(json.loads(line))
    selected = select_balanced_pool(pool_items, seed=args.seed)
    print(f"[Prep2B] Selected {len(selected)} queries from {len(pool_items)} pool: {dict(Counter(x['q_type'] for x in selected))}", flush=True)

    chunks_dir = os.path.join(args.local_data, "data", "chunks")
    index_root = os.path.join(args.local_data, "index")
    selected_indices = ["bm25-sudachi-c", EMB_INDICES["ruri"]]
    missing_pieces = (
        not os.path.isdir(chunks_dir)
        or not any(f.startswith("chunks-") and f.endswith(".jsonl") for f in os.listdir(chunks_dir))
        or not os.path.isfile(os.path.join(index_root, "chunk_offsets.npy"))
        or any(not os.path.isfile(os.path.join(index_root, s, "index_config.json")) for s in selected_indices)
    )
    if missing_pieces:
        if not args.download_if_missing:
            raise FileNotFoundError(f"Missing chunks or index files under {args.local_data}. Pass --download_if_missing.")
        from huggingface_hub import get_token, snapshot_download
        token = args.hf_token.strip() or os.environ.get("HF_READ_TOKEN") or os.environ.get("HF_TOKEN") or get_token()
        if not token:
            try:
                from google.colab import userdata
                token = userdata.get("HF_READ_TOKEN")
            except Exception:
                token = None
        if not token:
            raise RuntimeError("HF token not found. Set HF_TOKEN or pass --hf_token.")
        os.environ["HF_TOKEN"] = token
        t_dl = time.time()
        print(f"[Download] Fetching missing chunks/indices to {args.local_data} ...", flush=True)
        snapshot_download(
            repo_id=HF_REPO, repo_type="dataset", revision=HF_REVISION, local_dir=args.local_data,
            allow_patterns=["data/chunks/chunks-*.jsonl", "index/chunk_offsets.npy"] + [f"index/{s}/*" for s in selected_indices],
            token=token,
        )
        print(f"[Download] Finished in {time.time() - t_dl:.1f}s", flush=True)

    chunk_store = ChunkStore(chunks_dir, index_root)

    # Fast Pass-1 retrieval: BM25 + Ruri Dense
    unique_q = list(dict.fromkeys(it["question"] for it in selected))
    print(f"[Prep2B] Running BM25 on {len(unique_q)} queries...", flush=True)
    bm25 = BM25Searcher(os.path.join(index_root, "bm25-sudachi-c"))
    bm25_res = {}
    for idx, q in enumerate(unique_q, 1):
        bm25_res[q] = bm25.search(q, k=20)
        if idx % 2000 == 0 or idx == len(unique_q):
            print(f"  [BM25] {idx}/{len(unique_q)}", flush=True)
    del bm25

    print(f"[Prep2B] Running Ruri Dense on {len(unique_q)} queries...", flush=True)
    ruri_res = search_dense_index(
        os.path.join(index_root, EMB_INDICES["ruri"]),
        EMBED_CONFIGS["ruri"],
        unique_q,
        top_k=20,
        embed_bs=args.embed_batch_size,
        name="prep2b_ruri",
    )

    p1_top_by_qid = {}
    needed_cids = set()
    for it in selected:
        qid, q = it["q_id"], it["question"]
        fused = rrf_fuse({"bm25": bm25_res.get(q, []), "ruri": ruri_res.get(q, [])}, k=60)
        top4 = [int(c) for c, _ in fused[:4]]
        p1_top_by_qid[qid] = top4
        needed_cids.update(top4)
        for c in it["supporting_chunk_ids"]:
            needed_cids.add(int(c))

    print(f"[Prep2B] Fetching {len(needed_cids)} chunks from ChunkStore...", flush=True)
    chunk_map = {int(c["chunk_id"]): c for c in chunk_store.get_chunks(sorted(needed_cids))}
    chunk_store.close()

    records, stats = build_sft_records(selected, p1_top_by_qid, chunk_map, seed=args.seed)
    rng = random.Random(args.seed)
    rng.shuffle(records)

    n_val = max(200, int(len(records) * args.val_ratio))
    val_records = records[:n_val]
    train_records = records[n_val:]

    train_path = os.path.join(args.out_dir, "phase2b_q2_train.jsonl")
    val_path = os.path.join(args.out_dir, "phase2b_q2_val.jsonl")
    with open(train_path, "w", encoding="utf-8") as f:
        for r in train_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(val_path, "w", encoding="utf-8") as f:
        for r in val_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    summary = {
        "n_train": len(train_records),
        "n_val": len(val_records),
        "stats": dict(stats),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    with open(os.path.join(args.out_dir, "prep_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"[Done] Saved train={len(train_records)}, val={len(val_records)} in {summary['elapsed_sec']}s", flush=True)
    print(f"[Stats] {dict(stats)}", flush=True)


if __name__ == "__main__":
    main()
