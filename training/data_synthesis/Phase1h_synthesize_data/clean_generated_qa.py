"""
clean_generated_qa.py
================================================================================
verify_generated_qa.py と同一の品質保証基準を用いて、生成済み QA JSONL から
エラーレコード（重複、非疑問文、答え漏洩、グラウンディング不整合など）のみを
安全に除外するクリーニングスクリプト。

※ 単体タイトル回答（answer == title）は Q1 / Q2 ともに許容し、保持します。

使い方:
  # ファイルを指定してクリーニング（.bak を残して安全に上書き）
  python clean_generated_qa.py \\
    --q1_jsonl "$OUT_BASE/q1/single_hop_gold_qa.jsonl" \\
    --q2_jsonl "$OUT_BASE/q2/q2_gold_qa.jsonl"

  # 存在確認・件数プレビューのみ（ファイル変更なし）
  python clean_generated_qa.py --q1_jsonl ... --q2_jsonl ... --dry_run

  # セルフテスト
  python clean_generated_qa.py --self_test
================================================================================
"""

import argparse
import json
import os
import shutil
import sys
import tempfile
from collections import Counter
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from verify_generated_qa import (
    auto_find_existing_path,
    ends_with_qmark,
    get_clean_title,
    has_balanced_brackets,
    is_meaningful_leak_target,
    load_jsonl,
    normalize_for_eval,
    normalize_text,
    verify_comparison_qa,
    verify_multihop_qa,
    verify_q2_qa,
    verify_single_hop_qa,
)


def clean_single_hop_rows(rows: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], Counter]:
    kept: List[Dict[str, Any]] = []
    removed: Counter = Counter()
    seen_pairs: Set[Tuple[str, str]] = set()

    for r in rows:
        chunk_id = normalize_text(r.get("chunk_id"))
        title = normalize_text(r.get("title") or r.get("article_title"))
        text = normalize_text(r.get("text") or r.get("context"))
        evidence = normalize_text(r.get("evidence"))
        question = normalize_text(r.get("question"))
        answer = normalize_text(r.get("answer"))

        if not all([chunk_id, title, text, evidence, question, answer]):
            removed["MISSING_FIELD"] += 1
            continue
        if ("all_filters_ok" in r and r["all_filters_ok"] is not True) or (
            "status" in r and r["status"] != "PASS"
        ):
            removed["STATUS_NOT_PASS"] += 1
            continue
        if evidence not in text:
            removed["EVIDENCE_NOT_IN_TEXT"] += 1
            continue
        if answer not in evidence:
            removed["ANSWER_NOT_IN_EVIDENCE"] += 1
            continue

        norm_q = normalize_for_eval(question)
        norm_a = normalize_for_eval(answer)
        if is_meaningful_leak_target(norm_a) and norm_a in norm_q:
            removed["ANSWER_LEAK_IN_QUESTION"] += 1
            continue
        if not ends_with_qmark(question):
            removed["MISSING_QMARK"] += 1
            continue

        pair_key = (chunk_id, norm_q)
        if pair_key in seen_pairs:
            removed["DUPLICATE_QA"] += 1
            continue
        seen_pairs.add(pair_key)
        kept.append(r)

    return kept, removed


def clean_q2_rows(rows: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], Counter]:
    kept: List[Dict[str, Any]] = []
    removed: Counter = Counter()
    seen_keys: Set[Tuple[str, str, str]] = set()

    for r in rows:
        chunk_id = normalize_text(r.get("chunk_id"))
        title = normalize_text(r.get("title") or r.get("clean_title"))
        text = normalize_text(r.get("text"))
        target_word = normalize_text(r.get("target_word"))
        raw_target = normalize_text(r.get("raw_target_word") or target_word.strip("『』「」〈〉《》"))
        evidence = normalize_text(r.get("evidence"))
        question = normalize_text(r.get("question"))
        answer = normalize_text(r.get("answer"))

        if not all([chunk_id, title, text, target_word, evidence, question, answer]):
            removed["MISSING_FIELD"] += 1
            continue
        if ("all_filters_ok" in r and r["all_filters_ok"] is not True) or (
            "status" in r and r["status"] != "PASS"
        ):
            removed["STATUS_NOT_PASS"] += 1
            continue
        if evidence not in text:
            removed["EVIDENCE_NOT_IN_TEXT"] += 1
            continue
        if answer not in evidence:
            removed["ANSWER_NOT_IN_EVIDENCE"] += 1
            continue
        if (target_word not in text) and (raw_target not in text):
            removed["TARGET_NOT_IN_TEXT"] += 1
            continue
        if (target_word not in question) and (raw_target not in question):
            removed["TARGET_NOT_IN_QUESTION"] += 1
            continue

        norm_q = normalize_for_eval(question)
        norm_a = normalize_for_eval(answer)
        norm_tgt = normalize_for_eval(raw_target or target_word)

        if is_meaningful_leak_target(norm_a) and norm_a in norm_q:
            removed["ANSWER_LEAK_IN_QUESTION"] += 1
            continue
        if norm_a and norm_tgt and norm_a == norm_tgt:
            removed["ANSWER_EQUALS_TARGET"] += 1
            continue
        if not ends_with_qmark(question):
            removed["MISSING_QMARK"] += 1
            continue

        key = (chunk_id, norm_tgt, norm_q)
        if key in seen_keys:
            removed["DUPLICATE_Q2"] += 1
            continue
        seen_keys.add(key)
        kept.append(r)

    return kept, removed


def clean_multihop_rows(
    rows: List[Dict[str, Any]],
    strict_mode: bool = False,
) -> Tuple[List[Dict[str, Any]], Counter]:
    kept: List[Dict[str, Any]] = []
    removed: Counter = Counter()
    seen_questions: Set[str] = set()

    for r in rows:
        mq = normalize_text(r.get("multihop_question"))
        final_ans = normalize_text(r.get("final_answer"))
        bridge = normalize_text(r.get("raw_bridge_entity") or r.get("bridge_entity"))
        sup_ids = r.get("supporting_chunk_ids")
        h1 = r.get("hop1") or {}
        h2 = r.get("hop2") or {}

        h1_cid = normalize_text(h1.get("chunk_id"))
        h1_title = normalize_text(h1.get("title"))
        h1_text = normalize_text(h1.get("text"))
        h1_ev = normalize_text(h1.get("evidence"))
        h1_ans = normalize_text(h1.get("answer"))

        h2_cid = normalize_text(h2.get("chunk_id"))
        h2_title = normalize_text(h2.get("title"))
        h2_text = normalize_text(h2.get("text"))
        h2_ev = normalize_text(h2.get("evidence"))
        h2_ans = normalize_text(h2.get("answer"))

        if not all([mq, final_ans, h1_cid, h1_title, h1_text, h1_ev, h1_ans, h2_cid, h2_title, h2_text, h2_ev, h2_ans]):
            removed["MISSING_FIELD"] += 1
            continue
        if not isinstance(sup_ids, list) or len(sup_ids) != 2 or [normalize_text(x) for x in sup_ids] != [h1_cid, h2_cid]:
            removed["SUPPORTING_IDS_MISMATCH"] += 1
            continue
        if h1_cid == h2_cid:
            removed["SAME_CHUNK_MULTIHOP"] += 1
            continue
        if h1_ev not in h1_text or h1_ans not in h1_ev or h2_ev not in h2_text or h2_ans not in h2_ev:
            removed["GROUNDING_MISMATCH"] += 1
            continue

        norm_mq = normalize_for_eval(mq)
        norm_fa = normalize_for_eval(final_ans)
        norm_h2_ans = normalize_for_eval(h2_ans)
        norm_h1_ans = normalize_for_eval(h1_ans)
        norm_bridge = normalize_for_eval(bridge or h1_ans)

        if norm_fa != norm_h2_ans:
            removed["FINAL_ANSWER_MISMATCH"] += 1
            continue
        if norm_h1_ans == norm_fa:
            removed["TRIVIAL_BRIDGE_LOOP"] += 1
            continue
        if is_meaningful_leak_target(norm_fa) and norm_fa in norm_mq:
            removed["FINAL_ANSWER_LEAK"] += 1
            continue
        if is_meaningful_leak_target(norm_bridge) and norm_bridge in norm_mq:
            removed["BRIDGE_ENTITY_LEAK"] += 1
            continue
        if not ends_with_qmark(mq) or not has_balanced_brackets(mq) or "??" in mq or "？？" in mq:
            removed["QUESTION_FORMAT_ERROR"] += 1
            continue
        if strict_mode:
            rv = r.get("reader_verify")
            if not isinstance(rv, dict) or rv.get("strict_c2_blind_passed") is not True:
                removed["STRICT_C2_NOT_PASSED"] += 1
                continue
        if norm_mq in seen_questions:
            removed["DUPLICATE_QUESTION"] += 1
            continue
        seen_questions.add(norm_mq)
        kept.append(r)

    return kept, removed


def clean_comparison_rows(rows: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], Counter]:
    kept: List[Dict[str, Any]] = []
    removed: Counter = Counter()
    seen_questions: Set[str] = set()
    seen_title_pairs: Set[Tuple[str, str]] = set()

    for r in rows:
        mq = normalize_text(r.get("multihop_question"))
        final_ans = normalize_text(r.get("final_answer"))
        primary_cid = normalize_text(r.get("primary_chunk_id"))
        sup_ids = r.get("supporting_chunk_ids")
        h1 = r.get("hop1") or {}
        h2 = r.get("hop2") or {}
        meta = r.get("comparison_meta") or {}

        h1_cid = normalize_text(h1.get("chunk_id"))
        h1_title = normalize_text(h1.get("title"))
        h1_text = normalize_text(h1.get("text"))
        h1_ev = normalize_text(h1.get("evidence"))
        h1_ans = normalize_text(h1.get("answer"))

        h2_cid = normalize_text(h2.get("chunk_id"))
        h2_title = normalize_text(h2.get("title"))
        h2_text = normalize_text(h2.get("text"))
        h2_ev = normalize_text(h2.get("evidence"))
        h2_ans = normalize_text(h2.get("answer"))

        if not all([mq, final_ans, primary_cid, h1_cid, h1_title, h1_text, h1_ev, h1_ans, h2_cid, h2_title, h2_text, h2_ev, h2_ans]):
            removed["MISSING_FIELD"] += 1
            continue
        if not isinstance(sup_ids, list) or len(sup_ids) != 2 or [normalize_text(x) for x in sup_ids] != [h1_cid, h2_cid]:
            removed["SUPPORTING_IDS_MISMATCH"] += 1
            continue

        clean_t1 = get_clean_title(h1_title)
        clean_t2 = get_clean_title(h2_title)
        if h1_cid == h2_cid or clean_t1 == clean_t2:
            removed["SAME_ENTITY_COMPARISON"] += 1
            continue
        if h1_ev not in h1_text or h1_ans not in h1_ev or h2_ev not in h2_text or h2_ans not in h2_ev:
            removed["GROUNDING_MISMATCH"] += 1
            continue

        norm_fa = normalize_for_eval(final_ans)
        norm_t1 = normalize_for_eval(clean_t1)
        norm_t2 = normalize_for_eval(clean_t2)
        if norm_fa == norm_t1 or norm_fa == normalize_for_eval(h1_title):
            expected_cid = h1_cid
        elif norm_fa == norm_t2 or norm_fa == normalize_for_eval(h2_title):
            expected_cid = h2_cid
        else:
            removed["ANSWER_NOT_ENTITY_TITLE"] += 1
            continue
        if primary_cid != expected_cid:
            removed["PRIMARY_CHUNK_MISMATCH"] += 1
            continue
        if (clean_t1 not in mq and h1_title not in mq) or (clean_t2 not in mq and h2_title not in mq):
            removed["COMPARISON_ENTITY_MISSING_IN_Q"] += 1
            continue

        val1 = normalize_text(meta.get("val1"))
        val2 = normalize_text(meta.get("val2"))
        if (val1 and val1 != h1_ans) or (val2 and val2 != h2_ans) or (normalize_for_eval(h1_ans) == normalize_for_eval(h2_ans)):
            removed["VALUE_MISMATCH_OR_EQUAL"] += 1
            continue
        if not ends_with_qmark(mq) or not has_balanced_brackets(mq):
            removed["QUESTION_FORMAT_ERROR"] += 1
            continue

        norm_mq = normalize_for_eval(mq)
        pair = tuple(sorted([norm_t1, norm_t2]))
        if norm_mq in seen_questions or pair in seen_title_pairs:
            removed["DUPLICATE_COMPARISON"] += 1
            continue
        seen_questions.add(norm_mq)
        seen_title_pairs.add(pair)
        kept.append(r)

    return kept, removed


def clean_jsonl_file(
    kind: str,
    path: str,
    *,
    backup: bool = True,
    dry_run: bool = False,
) -> Dict[str, Any]:
    rows = load_jsonl(path)
    if kind == "q1":
        kept, removed = clean_single_hop_rows(rows)
    elif kind == "q2":
        kept, removed = clean_q2_rows(rows)
    elif kind == "multihop":
        kept, removed = clean_multihop_rows(rows, strict_mode=False)
    elif kind == "multihop_strict":
        kept, removed = clean_multihop_rows(rows, strict_mode=True)
    elif kind == "comparison":
        kept, removed = clean_comparison_rows(rows)
    else:
        raise ValueError(f"Unknown kind: {kind}")

    removed_total = len(rows) - len(kept)
    if not dry_run and removed_total > 0:
        if backup:
            bak_path = path + ".bak"
            if not os.path.exists(bak_path):
                shutil.copy2(path, bak_path)
        tmp_path = path + ".clean_tmp"
        with open(tmp_path, "w", encoding="utf-8") as f:
            for r in kept:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        os.replace(tmp_path, path)

    return {
        "kind": kind,
        "path": path,
        "before": len(rows),
        "after": len(kept),
        "removed": removed_total,
        "removed_breakdown": dict(removed),
        "dry_run": dry_run,
    }


def run_self_test() -> None:
    print("=================================================================")
    print(" 🧪 【セルフテスト開始】 生成済みQA クリーニングスクリプト")
    print("=================================================================")

    with tempfile.TemporaryDirectory() as tmpdir:
        q1_path = os.path.join(tmpdir, "q1.jsonl")
        q1_rows = [
            {
                "chunk_id": "1", "title": "手塚治虫", "text": "手塚治虫は『鉄腕アトム』の作者である。",
                "evidence": "手塚治虫は『鉄腕アトム』の作者である。", "question": "『鉄腕アトム』の作者は誰ですか？",
                "answer": "手塚治虫", "status": "PASS", "all_filters_ok": True,
            },
            {
                "chunk_id": "1", "title": "手塚治虫", "text": "手塚治虫は『鉄腕アトム』の作者である。",
                "evidence": "手塚治虫は『鉄腕アトム』の作者である。", "question": "『鉄腕アトム』の作者は誰ですか？",
                "answer": "手塚治虫", "status": "PASS", "all_filters_ok": True,
            },
            {
                "chunk_id": "2", "title": "ラジオ", "text": "略して何とラジオという番組がある。",
                "evidence": "略して何とラジオという番組がある。", "question": "略して何とラジオ!",
                "answer": "何とラジオ", "status": "PASS", "all_filters_ok": True,
            },
        ]
        with open(q1_path, "w", encoding="utf-8") as f:
            for r in q1_rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

        res_q1 = clean_jsonl_file("q1", q1_path, backup=True, dry_run=False)
        assert res_q1["before"] == 3 and res_q1["after"] == 1 and res_q1["removed"] == 2, res_q1
        assert os.path.exists(q1_path + ".bak")
        assert verify_single_hop_qa(q1_path).passed()
        print(f"[PASS] Q1 クリーニング (answer==title保持 + 重複/非疑問文除外 -> {res_q1['after']}件)")

        q2_path = os.path.join(tmpdir, "q2.jsonl")
        q2_rows = [
            {
                "chunk_id": "10", "title": "YOSHIKI", "text": "YOSHIKIが『プロフェッショナル』に出演した。",
                "target_word": "『プロフェッショナル』", "evidence": "YOSHIKIが『プロフェッショナル』に出演した。",
                "question": "『プロフェッショナル』に出演したのは誰ですか？", "answer": "YOSHIKI",
                "status": "PASS", "all_filters_ok": True,
            },
            {
                "chunk_id": "11", "title": "雑誌X", "text": "『プレミア』という特集が『雑誌X』で組まれた。",
                "target_word": "『雑誌X』", "evidence": "『プレミア』という特集が『雑誌X』で組まれた。",
                "question": "『雑誌X』でプレミアの特集は何ですか？", "answer": "『プレミア』",
                "status": "PASS", "all_filters_ok": True,
            },
            {
                "chunk_id": "12", "title": "作品Y", "text": "作品Yは東京で開かれた。",
                "target_word": "作品Y", "evidence": "作品Yは東京で開かれた。",
                "question": "作品Yはどこで開かれた!", "answer": "東京",
                "status": "PASS", "all_filters_ok": True,
            },
        ]
        with open(q2_path, "w", encoding="utf-8") as f:
            for r in q2_rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

        res_q2 = clean_jsonl_file("q2", q2_path, backup=True, dry_run=False)
        assert res_q2["before"] == 3 and res_q2["after"] == 1 and res_q2["removed"] == 2, res_q2
        assert verify_q2_qa(q2_path).passed()
        print(f"[PASS] Q2 クリーニング (answer==title保持 + 漏洩/非疑問文除外 -> {res_q2['after']}件)")

    print("=================================================================")
    print(" 🎉 クリーニングスクリプト セルフテスト合格！")
    print("=================================================================")


def main() -> None:
    parser = argparse.ArgumentParser(description="生成済みQAデータセットの不良レコード除外スクリプト")
    parser.add_argument("--q1_jsonl", type=str, default=None, help="Single-hop QA (single_hop_gold_qa.jsonl)")
    parser.add_argument("--q2_jsonl", type=str, default=None, help="Q2 QA (q2_gold_qa.jsonl)")
    parser.add_argument("--multihop_jsonl", type=str, default=None, help="Multi-hop QA (multihop_gold_qa.jsonl)")
    parser.add_argument("--multihop_strict_jsonl", type=str, default=None, help="Strict Multi-hop QA (multihop_gold_strict.jsonl)")
    parser.add_argument("--comparison_jsonl", type=str, default=None, help="Comparison QA (comparison_gold_qa.jsonl)")
    parser.add_argument("--no_backup", action="store_true", help=".bak バックアップファイルを作成しない")
    parser.add_argument("--dry_run", action="store_true", help="除外件数の確認のみ行いファイルを書き換えない")
    parser.add_argument("--self_test", action="store_true", help="セルフテストを実行")
    args = parser.parse_args()

    if args.self_test:
        run_self_test()
        return

    explicit_any = any([
        args.q1_jsonl,
        args.q2_jsonl,
        args.multihop_jsonl,
        args.multihop_strict_jsonl,
        args.comparison_jsonl,
    ])

    targets: List[Tuple[str, str]] = []
    if explicit_any:
        for kind, p in (
            ("q1", args.q1_jsonl),
            ("q2", args.q2_jsonl),
            ("multihop", args.multihop_jsonl),
            ("multihop_strict", args.multihop_strict_jsonl),
            ("comparison", args.comparison_jsonl),
        ):
            if p:
                if not os.path.exists(p):
                    raise FileNotFoundError(f"ファイルが見つかりません: {p}")
                targets.append((kind, p))
    else:
        auto_specs = [
            ("q1", [
                "single_hop_gold_qa_out/single_hop_gold_qa.jsonl",
                "/content/single_hop_gold_qa_out/single_hop_gold_qa.jsonl",
            ]),
            ("q2", [
                "q2_gold_qa_out/q2_gold_qa.jsonl",
                "/content/q2_gold_qa_out/q2_gold_qa.jsonl",
            ]),
            ("multihop", [
                "multihop_gold_qa_out/multihop_gold_qa.jsonl",
                "/content/multihop_gold_qa_out/multihop_gold_qa.jsonl",
            ]),
            ("multihop_strict", [
                "multihop_gold_qa_out/multihop_gold_strict.jsonl",
                "/content/multihop_gold_qa_out/multihop_gold_strict.jsonl",
            ]),
            ("comparison", [
                "comparison_gold_qa_out/comparison_gold_qa.jsonl",
                "/content/comparison_gold_qa_out/comparison_gold_qa.jsonl",
            ]),
        ]
        for kind, cands in auto_specs:
            found = auto_find_existing_path(cands)
            if found:
                targets.append((kind, found))

    if not targets:
        print("[!] クリーニング対象の JSONL が見つかりませんでした。--q1_jsonl / --q2_jsonl 等で指定してください。")
        sys.exit(1)

    for kind, path in targets:
        res = clean_jsonl_file(
            kind,
            path,
            backup=(not args.no_backup),
            dry_run=args.dry_run,
        )
        mode_tag = "[DRY-RUN]" if args.dry_run else "[CLEANED]"
        print(
            f"{mode_tag} {kind}: {res['before']:,} -> {res['after']:,} 件 "
            f"(除外 {res['removed']:,} 件 | 内訳={res['removed_breakdown']}) | {path}"
        )

    if not args.dry_run:
        print("\n[*] クリーニング後の品質保証検証を実行します...")
        all_ok = True
        for kind, path in targets:
            if kind == "q1":
                rep = verify_single_hop_qa(path)
            elif kind == "q2":
                rep = verify_q2_qa(path)
            elif kind == "multihop":
                rep = verify_multihop_qa(path, strict_mode=False)
            elif kind == "multihop_strict":
                rep = verify_multihop_qa(path, strict_mode=True)
            else:
                rep = verify_comparison_qa(path)
            ok = rep.passed()
            all_ok = all_ok and ok
            print(f"  {'✅ PASS' if ok else '❌ FAIL'} | {rep.task_name}: {rep.total_rows:,} 件 (errors={len(rep.errors)}, warnings={len(rep.warnings)})")
        if not all_ok:
            sys.exit(1)


if __name__ == "__main__":
    main()
