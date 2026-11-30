#!/usr/bin/env python3
"""
Phase 4 Step 1: Prepare Production-Aligned Reader LoRA SFT Dataset.

Matches `rag_baseline.ipynb` [step7.1] / [step7.2] / [step8.1] 100% character-for-character:
  - Prompt: exact `answer_prompt(question, contexts)` (user-only, no system prompt)
  - Contexts: 5 to 8 chunks (variable K in [5,6,7,8]) containing gold supporting chunks
    plus realistic Hard Negative distractors from BM25 + Ruri retrieval, randomly shuffled.
  - ~6% unanswerable negative examples (primary chunk omitted) -> {"answer": "資料からは特定できません", "chunk_id": null}
  - Target: compact JSON `{"answer":"...","chunk_id":<primary_chunk_id>}`

Compliance (Rule 6.2): Never prints or logs raw QA text. Must run on Colab for real data.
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


def answer_prompt(question, contexts):
    """Exact copy of `answer_prompt` from `rag_baseline.ipynb` [step7.1]."""
    context_text = "\n\n".join("[chunk_id=%d] %s\n%s" % (c["chunk_id"], c["title"], c["text"]) for c in contexts)
    return (
        "次の資料だけを根拠に質問に答えてください。資料から答えを確定できない場合は"
        "answer を「資料からは特定できません」、chunk_id を null としてください。\n"
        "回答の説明は含めず、JSONだけを返してください。キーは answer と chunk_id の2つです。"
        "answer は短い回答文字列、chunk_id は回答の根拠として最も直接的な資料の chunk_id(整数)を1つだけにしてください。\n"
        '形式: {"answer":"回答文字列","chunk_id":整数}\n\n'
        "資料:\n" + context_text + "\n\n質問: " + question
    )


def select_reader_pool(items, seed=42):
    rng = random.Random(seed)
    by_type = {}
    for it in items:
        by_type.setdefault(it["q_type"], []).append(it)
    for lst in by_type.values():
        rng.shuffle(lst)

    quotas = {
        "single_hop": 3500,
        "bridge_normal": 3500,
        "bridge_strict": 3000,
        "bridge_relational": 1500,
        "comparison_cross_date": 1500,
        "comparison_same_pred": 1000,
    }
    selected = []
    for qt, qn in quotas.items():
        selected.extend(by_type.get(qt, [])[:qn])
    rng.shuffle(selected)
    return selected


def build_reader_sft_records(selected_items, hard_neg_cids_by_qid, chunk_map, neg_ratio=0.06, seed=42):
    """Build Reader SFT records with shuffled gold + hard negative distractors."""
    rng = random.Random(seed)
    records = []
    stats = Counter()

    for it in selected_items:
        qid = it["q_id"]
        qt = it["q_type"]
        q = it["question"]
        ans = (it.get("answer") or "").strip()
        if not ans:
            continue
        supp = [int(c) for c in it["supporting_chunk_ids"] if int(c) in chunk_map]
        prim = int(it["primary_chunk_id"])
        if prim not in chunk_map or prim not in supp:
            continue

        k_ctx = rng.choice([5, 6, 7, 8])
        pool_neg = [int(c) for c in hard_neg_cids_by_qid.get(qid, []) if int(c) in chunk_map and int(c) not in set(supp)]

        is_unanswerable = (rng.random() < neg_ratio) and (len(pool_neg) >= k_ctx)
        if is_unanswerable:
            chosen_cids = pool_neg[:k_ctx]
            rng.shuffle(chosen_cids)
            target_obj = {"answer": "資料からは特定できません", "chunk_id": None}
            stats["unanswerable"] += 1
        else:
            need_neg = max(0, k_ctx - len(supp))
            chosen_cids = list(supp) + pool_neg[:need_neg]
            rng.shuffle(chosen_cids)
            target_obj = {"answer": ans, "chunk_id": prim}
            stats[f"pos_{qt}"] += 1

        contexts = [chunk_map[c] for c in chosen_cids]
        records.append({
            "q_id": qid,
            "q_type": qt,
            "n_contexts": len(contexts),
            "is_unanswerable": int(is_unanswerable),
            "prompt": answer_prompt(q, contexts),
            "target": json.dumps(target_obj, ensure_ascii=False, separators=(",", ":")),
        })

    return records, stats


def run_self_test():
    mock_chunks = {
        i: {"chunk_id": i, "title": f"記事{i}", "text": f"本文{i}です。"}
        for i in range(1, 20)
    }
    items = [
        {"q_id": "q1", "q_type": "single_hop", "question": "質問1", "answer": "答え1", "supporting_chunk_ids": [1], "primary_chunk_id": 1},
        {"q_id": "q2", "q_type": "bridge_strict", "question": "質問2", "answer": "答え2", "supporting_chunk_ids": [2, 3], "primary_chunk_id": 3},
    ]
    negs = {"q1": list(range(4, 18)), "q2": list(range(4, 18))}
    recs, _ = build_reader_sft_records(items, negs, mock_chunks, neg_ratio=0.0, seed=0)
    assert len(recs) == 2
    p0 = json.loads(recs[0]["target"])
    p1 = json.loads(recs[1]["target"])
    assert p0 == {"answer": "答え1", "chunk_id": 1}
    assert p1 == {"answer": "答え2", "chunk_id": 3}
    assert "[chunk_id=1]" in recs[0]["prompt"]
    assert 5 <= recs[0]["n_contexts"] <= 8
    print("PHASE4_PREP_SELF_TEST_PASSED", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Prepare Phase 4 Reader SFT Dataset")
    parser.add_argument(
        "--pool_path",
        default="/content/drive/MyDrive/llm2026-final/2. Data Spilit and Benchmark/rag_eval_splits/rag_ltr_train_pool.jsonl",
    )
    parser.add_argument(
        "--out_dir",
        default="/content/drive/MyDrive/llm2026-final/6. Reader LoRA (Phase4)/sft_data",
    )
    parser.add_argument("--local_data", default="/content/rag_data")
    parser.add_argument("--val_ratio", type=float, default=0.08)
    parser.add_argument("--neg_ratio", type=float, default=0.06)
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
    selected = select_reader_pool(pool_items, seed=args.seed)
    print(f"[Prep4] Selected {len(selected)} queries: {dict(Counter(x['q_type'] for x in selected))}", flush=True)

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
            raise FileNotFoundError(f"Missing chunks/indices under {args.local_data}. Pass --download_if_missing.")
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
        snapshot_download(
            repo_id=HF_REPO, repo_type="dataset", revision=HF_REVISION, local_dir=args.local_data,
            allow_patterns=["data/chunks/chunks-*.jsonl", "index/chunk_offsets.npy"] + [f"index/{s}/*" for s in selected_indices],
            token=token,
        )

    chunk_store = ChunkStore(chunks_dir, index_root)
    unique_q = list(dict.fromkeys(it["question"] for it in selected))

    print(f"[Prep4] Running BM25 on {len(unique_q)} queries for Hard Negatives...", flush=True)
    bm25 = BM25Searcher(os.path.join(index_root, "bm25-sudachi-c"))
    bm25_res = {q: bm25.search(q, k=15) for q in unique_q}
    del bm25

    print(f"[Prep4] Running Ruri Dense on {len(unique_q)} queries for Hard Negatives...", flush=True)
    ruri_res = search_dense_index(
        os.path.join(index_root, EMB_INDICES["ruri"]),
        EMBED_CONFIGS["ruri"],
        unique_q,
        top_k=15,
        embed_bs=args.embed_batch_size,
        name="prep4_ruri",
    )

    hard_neg_by_qid = {}
    needed_cids = set()
    for it in selected:
        qid, q = it["q_id"], it["question"]
        fused = rrf_fuse({"bm25": bm25_res.get(q, []), "ruri": ruri_res.get(q, [])}, k=60)
        supp_set = set(int(c) for c in it["supporting_chunk_ids"])
        negs = [int(c) for c, _ in fused if int(c) not in supp_set][:10]
        hard_neg_by_qid[qid] = negs
        needed_cids.update(negs)
        needed_cids.update(supp_set)

    print(f"[Prep4] Fetching {len(needed_cids)} unique chunks...", flush=True)
    chunk_map = {int(c["chunk_id"]): c for c in chunk_store.get_chunks(sorted(needed_cids))}
    chunk_store.close()

    records, stats = build_reader_sft_records(selected, hard_neg_by_qid, chunk_map, neg_ratio=args.neg_ratio, seed=args.seed)
    rng = random.Random(args.seed)
    rng.shuffle(records)

    n_val = max(300, int(len(records) * args.val_ratio))
    val_records = records[:n_val]
    train_records = records[n_val:]

    with open(os.path.join(args.out_dir, "phase4_reader_train.jsonl"), "w", encoding="utf-8") as f:
        for r in train_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(os.path.join(args.out_dir, "phase4_reader_val.jsonl"), "w", encoding="utf-8") as f:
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
