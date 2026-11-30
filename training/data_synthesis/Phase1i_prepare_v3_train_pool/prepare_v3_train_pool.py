"""
prepare_v3_train_pool.py
================================================================================
既存のベンチマーク評価セット (rag_eval_1200.jsonl) を固定したまま、
v3 で生成した高純度 Gold QA (production_v3) から、記事タイトル・チャンクID・
質問文の重複がゼロ (リークゼロ) の学習用データプールを作成する。

出力 (out_dir 配下):
  - rag_ltr_train_pool.jsonl    : カテゴリ比率を調整した学習用プール (デフォルト 30,000問)
  - rag_train_pool_full_v3.jsonl: リーク除外後の全非重複レコード
  - train_pool_v3_summary.json  : 件数・内訳・リークゼロ検査結果サマリー

※ Competition Rule 6.2 遵守のため、個別の質問文・正解・タイトル文字列は標準出力しません。
================================================================================
"""

import argparse
import hashlib
import json
import os
import random
import re
import tempfile
import unicodedata
from collections import Counter, defaultdict
from typing import Any, Callable, Dict, List, Optional, Set, Tuple


def stable_id(prefix: str, text: str, cids: List[int]) -> str:
    h = hashlib.sha1(f"{text}|{'_'.join(map(str, sorted(cids)))}".encode("utf-8")).hexdigest()[:12]
    return f"{prefix}_{h}"


def normalize_q1(row: Dict[str, Any]) -> Dict[str, Any]:
    cid = int(row["chunk_id"])
    title = (row.get("clean_title") or row.get("title") or "").strip()
    return {
        "q_id": stable_id("q1", row["question"], [cid]),
        "question": row["question"],
        "answer": row["answer"],
        "q_type": "single_hop",
        "synthesis_source": "single_hop_v3",
        "supporting_chunk_ids": [cid],
        "primary_chunk_id": cid,
        "supporting_titles": [title] if title else [],
        "hop1_question": row["question"],
        "hop2_question": None,
        "bridge_entity": None,
    }


def normalize_multihop(row: Dict[str, Any]) -> Dict[str, Any]:
    cids = [int(x) for x in (row.get("supporting_chunk_ids") or [])]
    h1 = row.get("hop1") or {}
    h2 = row.get("hop2") or {}
    if not cids and "chunk_id" in h1 and "chunk_id" in h2:
        cids = [int(h1["chunk_id"]), int(h2["chunk_id"])]
    primary = int(row.get("primary_chunk_id") or h2.get("chunk_id") or cids[-1])
    titles = sorted({t.strip() for t in (h1.get("title", ""), h2.get("title", "")) if t and t.strip()})
    strict = bool((row.get("reader_verify") or {}).get("strict_c2_blind_passed"))
    src = row.get("synthesis_source") or "q1_q2"
    if strict:
        q_type = "bridge_strict"
    elif src == "q1_q1_relational":
        q_type = "bridge_relational"
    else:
        q_type = "bridge_normal"
    return {
        "q_id": stable_id("mh", row["multihop_question"], cids),
        "question": row["multihop_question"],
        "answer": row["final_answer"],
        "q_type": q_type,
        "synthesis_source": src,
        "supporting_chunk_ids": cids,
        "primary_chunk_id": primary,
        "supporting_titles": titles,
        "hop1_question": h1.get("question"),
        "hop2_question": h2.get("question"),
        "bridge_entity": row.get("bridge_entity"),
    }


def normalize_comparison(row: Dict[str, Any]) -> Dict[str, Any]:
    cids = [int(x) for x in (row.get("supporting_chunk_ids") or [])]
    h1 = row.get("hop1") or {}
    h2 = row.get("hop2") or {}
    if not cids and "chunk_id" in h1 and "chunk_id" in h2:
        cids = [int(h1["chunk_id"]), int(h2["chunk_id"])]
    primary = int(row.get("primary_chunk_id") or cids[0])
    titles = sorted({t.strip() for t in (h1.get("title", ""), h2.get("title", "")) if t and t.strip()})
    src = row.get("synthesis_source") or "comparison_cross_date"
    return {
        "q_id": stable_id("cmp", row["multihop_question"], cids),
        "question": row["multihop_question"],
        "answer": row["final_answer"],
        "q_type": src if src.startswith("comparison_") else f"comparison_{src}",
        "synthesis_source": src,
        "supporting_chunk_ids": cids,
        "primary_chunk_id": primary,
        "supporting_titles": titles,
        "hop1_question": h1.get("question"),
        "hop2_question": h2.get("question"),
        "bridge_entity": None,
    }


def load_normalized(path: str, normalizer: Callable[[Dict[str, Any]], Dict[str, Any]]) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            items.append(normalizer(json.loads(line)))
    return items


def write_jsonl(path: str, rows: List[Dict[str, Any]]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def norm_title(title: Any) -> str:
    t = unicodedata.normalize("NFKC", str(title or "")).strip()
    t = t.strip("『』「」〈〉《》")
    cleaned = re.sub(r"\s*[（\(].*?[）\)]$", "", t).strip()
    return re.sub(r"\s+", "", cleaned or t)


def norm_question(q: Any) -> str:
    t = unicodedata.normalize("NFKC", str(q or "")).strip()
    return re.sub(r"\s+", "", t).strip("。、.,?？")


def resolve_existing_path(override: Optional[str], candidates: List[str], desc: str) -> str:
    if override:
        if os.path.exists(override):
            return override
        raise FileNotFoundError(f"指定された {desc} が見つかりません: {override}")
    for p in candidates:
        if os.path.exists(p):
            return p
    raise FileNotFoundError(f"{desc} が自動検出できませんでした。引数で明示指定してください。")


def load_eval_exclusions(eval_paths: List[str]) -> Tuple[Set[str], Set[int], Set[str], int]:
    eval_titles: Set[str] = set()
    eval_cids: Set[int] = set()
    eval_qs: Set[str] = set()
    total_eval = 0

    for ep in eval_paths:
        with open(ep, "r", encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if not s:
                    continue
                r = json.loads(s)
                total_eval += 1
                for t in r.get("supporting_titles") or []:
                    nt = norm_title(t)
                    if nt:
                        eval_titles.add(nt)
                for cid in r.get("supporting_chunk_ids") or []:
                    if cid is not None:
                        eval_cids.add(int(cid))
                if r.get("primary_chunk_id") is not None:
                    eval_cids.add(int(r["primary_chunk_id"]))
                nq = norm_question(r.get("question"))
                if nq:
                    eval_qs.add(nq)
    return eval_titles, eval_cids, eval_qs, total_eval


def build_disjoint_v3_train_pool(
    q1_items: List[Dict[str, Any]],
    mh_items: List[Dict[str, Any]],
    cmp_items: List[Dict[str, Any]],
    eval_titles: Set[str],
    eval_cids: Set[int],
    eval_qs: Set[str],
    train_pool_cap: int = 30000,
    seed: int = 42,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    rng = random.Random(seed)
    all_items = q1_items + mh_items + cmp_items

    disjoint_by_bucket: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    seen_q: Set[str] = set()
    skip_stats: Counter = Counter()

    for it in all_items:
        it_titles = {norm_title(t) for t in (it.get("supporting_titles") or []) if norm_title(t)}
        it_cids = {int(c) for c in (it.get("supporting_chunk_ids") or []) if c is not None}
        if it.get("primary_chunk_id") is not None:
            it_cids.add(int(it["primary_chunk_id"]))
        nq = norm_question(it.get("question"))

        if not it_cids or not nq:
            skip_stats["invalid_empty"] += 1
            continue
        if it_titles & eval_titles:
            skip_stats["overlap_eval_title"] += 1
            continue
        if it_cids & eval_cids:
            skip_stats["overlap_eval_cid"] += 1
            continue
        if nq in eval_qs:
            skip_stats["overlap_eval_question"] += 1
            continue
        if nq in seen_q:
            skip_stats["duplicate_question_in_pool"] += 1
            continue

        seen_q.add(nq)
        disjoint_by_bucket[it["q_type"]].append(it)

    for lst in disjoint_by_bucket.values():
        rng.shuffle(lst)

    full_pool: List[Dict[str, Any]] = []
    for lst in disjoint_by_bucket.values():
        full_pool.extend(lst)
    rng.shuffle(full_pool)

    # 難度の高い bridge_strict / comparison_same_pred を重視したバランス配分
    # (余った枠があれば bridge_normal / single_hop 等から補充)
    strict_avail = len(disjoint_by_bucket["bridge_strict"])
    rel_avail = len(disjoint_by_bucket["bridge_relational"])

    target_strict = min(strict_avail, max(int(train_pool_cap * 0.10), strict_avail))
    target_rel = min(rel_avail, int(train_pool_cap * 0.05))
    target_cmp_same = min(len(disjoint_by_bucket["comparison_same_pred"]), int(train_pool_cap * 0.10))
    target_cmp_cross = min(len(disjoint_by_bucket["comparison_cross_date"]), int(train_pool_cap * 0.15))

    used_non_base = target_strict + target_rel + target_cmp_same + target_cmp_cross
    rem = max(train_pool_cap - used_non_base, 0)
    target_single = min(len(disjoint_by_bucket["single_hop"]), int(rem * 0.55))
    target_bridge_norm = min(len(disjoint_by_bucket["bridge_normal"]), rem - target_single)

    # もし片方が不足して余枠が出たら、もう片方から補充
    leftover = rem - (target_single + target_bridge_norm)
    if leftover > 0:
        extra_s = min(len(disjoint_by_bucket["single_hop"]) - target_single, leftover)
        target_single += extra_s
        leftover -= extra_s
    if leftover > 0:
        extra_b = min(len(disjoint_by_bucket["bridge_normal"]) - target_bridge_norm, leftover)
        target_bridge_norm += extra_b

    quota = {
        "single_hop": target_single,
        "bridge_normal": target_bridge_norm,
        "bridge_strict": target_strict,
        "bridge_relational": target_rel,
        "comparison_cross_date": target_cmp_cross,
        "comparison_same_pred": target_cmp_same,
    }

    balanced_pool: List[Dict[str, Any]] = []
    for bkt, cap in quota.items():
        balanced_pool.extend(disjoint_by_bucket[bkt][:cap])
    rng.shuffle(balanced_pool)

    # 厳格リークゼロ検証 (full_pool 全体で確認)
    full_titles = {norm_title(t) for it in full_pool for t in (it.get("supporting_titles") or []) if norm_title(t)}
    full_cids = {int(c) for it in full_pool for c in (it.get("supporting_chunk_ids") or []) if c is not None}
    full_qs = {norm_question(it.get("question")) for it in full_pool}

    title_overlap = len(eval_titles & full_titles)
    cid_overlap = len(eval_cids & full_cids)
    q_overlap = len(eval_qs & full_qs)
    assert title_overlap == 0, f"Title leakage detected: {title_overlap}"
    assert cid_overlap == 0, f"Chunk ID leakage detected: {cid_overlap}"
    assert q_overlap == 0, f"Question leakage detected: {q_overlap}"

    summary = {
        "seed": seed,
        "input_counts": {"q1": len(q1_items), "multihop": len(mh_items), "comparison": len(cmp_items)},
        "eval_excluded_titles": len(eval_titles),
        "eval_excluded_cids": len(eval_cids),
        "eval_excluded_questions": len(eval_qs),
        "skip_stats": dict(skip_stats),
        "full_pool_count": len(full_pool),
        "full_pool_by_type": dict(Counter(x["q_type"] for x in full_pool)),
        "balanced_pool_cap": train_pool_cap,
        "balanced_pool_count": len(balanced_pool),
        "balanced_pool_by_type": dict(Counter(x["q_type"] for x in balanced_pool)),
        "title_overlap_check": title_overlap,
        "chunk_overlap_check": cid_overlap,
        "question_overlap_check": q_overlap,
    }
    return balanced_pool, full_pool, summary


def run_self_test() -> None:
    print("=================================================================")
    print(" 🧪 【セルフテスト開始】 v3 訓練プール作成 (固定Evalリーク除外)")
    print("=================================================================")
    with tempfile.TemporaryDirectory() as tmpd:
        eval_path = os.path.join(tmpd, "rag_eval_1200.jsonl")
        with open(eval_path, "w", encoding="utf-8") as f:
            f.write(json.dumps({
                "q_id": "eval_1",
                "question": "『鉄腕アトム』の作者は誰ですか？",
                "supporting_chunk_ids": [100],
                "primary_chunk_id": 100,
                "supporting_titles": ["鉄腕アトム"],
            }, ensure_ascii=False) + "\n")

        eval_titles, eval_cids, eval_qs, n_eval = load_eval_exclusions([eval_path])
        assert n_eval == 1 and "鉄腕アトム" in eval_titles and 100 in eval_cids

        q1 = [
            normalize_q1({"question": "鉄腕アトム (漫画) に関連するリーク問？", "answer": "A", "chunk_id": 101, "clean_title": "鉄腕アトム (漫画)"}),
            normalize_q1({"question": "富士山の標高は？", "answer": "3776m", "chunk_id": 201, "clean_title": "富士山"}),
        ]
        mh = [
            normalize_multihop({
                "multihop_question": "リークチャンク100を含む問？",
                "final_answer": "X",
                "supporting_chunk_ids": [100, 300],
                "primary_chunk_id": 300,
                "hop1": {"question": "q1", "title": "別記事1"},
                "hop2": {"question": "q2", "title": "別記事2"},
                "synthesis_source": "q1_q2",
                "reader_verify": {"strict_c2_blind_passed": True},
            }),
            normalize_multihop({
                "multihop_question": "クリーンなStrict2ホップ問？",
                "final_answer": "Y",
                "supporting_chunk_ids": [301, 302],
                "primary_chunk_id": 302,
                "hop1": {"question": "q1", "title": "記事A"},
                "hop2": {"question": "q2", "title": "記事B"},
                "synthesis_source": "q1_q2",
                "reader_verify": {"strict_c2_blind_passed": True},
            }),
        ]
        cmp_items = [
            normalize_comparison({
                "multihop_question": "クリーンな比較問？",
                "final_answer": "山A",
                "supporting_chunk_ids": [401, 402],
                "primary_chunk_id": 401,
                "hop1": {"question": "c1", "title": "山A"},
                "hop2": {"question": "c2", "title": "山B"},
                "synthesis_source": "comparison_same_pred",
            })
        ]

        bal, full, summary = build_disjoint_v3_train_pool(
            q1, mh, cmp_items, eval_titles, eval_cids, eval_qs, train_pool_cap=10, seed=42
        )
        assert summary["full_pool_count"] == 3, summary
        assert summary["balanced_pool_count"] == 3, summary
        assert summary["skip_stats"]["overlap_eval_title"] == 1
        assert summary["skip_stats"]["overlap_eval_cid"] == 1
        assert summary["title_overlap_check"] == 0
        assert summary["chunk_overlap_check"] == 0
        assert summary["question_overlap_check"] == 0
        print("[PASS] 曖昧さ回避括弧タイトル・chunk_idリーク完全除外 & 0リーク検証完了")
    print("=================================================================")
    print(" 🎉 v3 訓練プール作成 セルフテスト合格！")
    print("=================================================================")


def main() -> None:
    parser = argparse.ArgumentParser(description="既存固定Evalからリークゼロのv3訓練プールを作成")
    parser.add_argument("--q1_jsonl", type=str, default=None, help="v3 single_hop_gold_qa.jsonl")
    parser.add_argument("--multihop_jsonl", type=str, default=None, help="v3 multihop_gold_qa.jsonl")
    parser.add_argument("--comparison_jsonl", type=str, default=None, help="v3 comparison_gold_qa.jsonl")
    parser.add_argument("--fixed_eval_jsonl", type=str, nargs="+", default=None, help="固定する評価セット (rag_eval_1200.jsonl 等)")
    parser.add_argument("--out_dir", type=str, default="rag_train_splits_v3", help="出力ディレクトリ")
    parser.add_argument("--train_pool_cap", type=int, default=30000, help="バランス済み訓練プールの上限件数 (デフォルト: 30000)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--self_test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        run_self_test()
        return

    q1_path = resolve_existing_path(args.q1_jsonl, [
        "/content/drive/MyDrive/llm2026-final/production_v3/q1/single_hop_gold_qa.jsonl",
        "production_v3/q1/single_hop_gold_qa.jsonl",
        r"g:\マイドライブ\llm2026-final\Google Colab\Phase1h_synthesize_data\production_v3\q1\single_hop_gold_qa.jsonl",
    ], "q1_jsonl")
    mh_path = resolve_existing_path(args.multihop_jsonl, [
        "/content/drive/MyDrive/llm2026-final/production_v3/multihop/multihop_gold_qa.jsonl",
        "production_v3/multihop/multihop_gold_qa.jsonl",
        r"g:\マイドライブ\llm2026-final\Google Colab\Phase1h_synthesize_data\production_v3\multihop\multihop_gold_qa.jsonl",
    ], "multihop_jsonl")
    cmp_path = resolve_existing_path(args.comparison_jsonl, [
        "/content/drive/MyDrive/llm2026-final/production_v3/comparison/comparison_gold_qa.jsonl",
        "production_v3/comparison/comparison_gold_qa.jsonl",
        r"g:\マイドライブ\llm2026-final\Google Colab\Phase1h_synthesize_data\production_v3\comparison\comparison_gold_qa.jsonl",
    ], "comparison_jsonl")

    if args.fixed_eval_jsonl:
        eval_paths = args.fixed_eval_jsonl
        for ep in eval_paths:
            if not os.path.exists(ep):
                raise FileNotFoundError(f"指定された --fixed_eval_jsonl が見つかりません: {ep}")
    else:
        eval_paths = [resolve_existing_path(None, [
            "/content/drive/MyDrive/llm2026-final/20261117/2. Data Spilit and Benchmark/rag_eval_splits/rag_eval_1200.jsonl",
            "/content/drive/MyDrive/llm2026-final/Productions20261118/Phase6_P0/phase6_P0_v2/rag_eval_1200.jsonl",
            r"g:\マイドライブ\llm2026-final\20261117\2. Data Spilit and Benchmark\rag_eval_splits\rag_eval_1200.jsonl",
            r"g:\マイドライブ\llm2026-final\Productions20261118\Phase6_P0\phase6_P0_v2\rag_eval_1200.jsonl",
        ], "fixed_eval_jsonl")]

    os.makedirs(args.out_dir, exist_ok=True)
    eval_titles, eval_cids, eval_qs, n_eval = load_eval_exclusions(eval_paths)
    q1_items = load_normalized(q1_path, normalize_q1)
    mh_items = load_normalized(mh_path, normalize_multihop)
    cmp_items = load_normalized(cmp_path, normalize_comparison)

    bal_pool, full_pool, summary = build_disjoint_v3_train_pool(
        q1_items,
        mh_items,
        cmp_items,
        eval_titles=eval_titles,
        eval_cids=eval_cids,
        eval_qs=eval_qs,
        train_pool_cap=args.train_pool_cap,
        seed=args.seed,
    )
    summary["fixed_eval_paths"] = eval_paths
    summary["fixed_eval_count"] = n_eval

    bal_path = os.path.join(args.out_dir, "rag_ltr_train_pool.jsonl")
    full_path = os.path.join(args.out_dir, "rag_train_pool_full_v3.jsonl")
    sum_path = os.path.join(args.out_dir, "train_pool_v3_summary.json")

    write_jsonl(bal_path, bal_pool)
    write_jsonl(full_path, full_pool)
    with open(sum_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"[*] 保存完了: {bal_path} ({len(bal_pool):,} 件)")
    print(f"[*] フルプール: {full_path} ({len(full_pool):,} 件)")


if __name__ == "__main__":
    main()
