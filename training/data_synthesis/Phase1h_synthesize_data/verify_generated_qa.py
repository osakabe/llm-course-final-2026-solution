"""
verify_generated_qa.py
================================================================================
本番データ合成パイプラインで生成された 4 種類の QA データセットについて、
生成後の品質保証 (QA: Quality Assurance) テストを実行する統合検証スクリプト。

対象データセット:
  1. Single-hop (Q1) : single_hop_gold_qa.jsonl
  2. Q2              : q2_gold_qa.jsonl
  3. Multi-hop       : multihop_gold_qa.jsonl / multihop_gold_strict.jsonl
  4. Comparison      : comparison_gold_qa.jsonl

使い方:
  # 存在するデフォルト出力を自動検出して一括検証
  python verify_generated_qa.py

  # ファイルを明示指定して検証
  python verify_generated_qa.py \\
    --q1_jsonl single_hop_gold_qa_out/single_hop_gold_qa.jsonl \\
    --q2_jsonl q2_gold_qa_out/q2_gold_qa.jsonl \\
    --multihop_jsonl multihop_gold_qa_out/multihop_gold_qa.jsonl \\
    --multihop_strict_jsonl multihop_gold_qa_out/multihop_gold_strict.jsonl \\
    --comparison_jsonl comparison_gold_qa_out/comparison_gold_qa.jsonl

  # セルフテスト（正常系・意図的不具合の検出確認）
  python verify_generated_qa.py --self_test
================================================================================
"""

import argparse
import json
import os
import re
import statistics
import sys
import tempfile
import unicodedata
from collections import Counter
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple


# ==============================================================================
# 共通ユーティリティ
# ==============================================================================

AMBIGUOUS_PRONOUN_RE = re.compile(
    r"(?:^|[、。,\s])(これ|それ|あれ|どれ|この人|その人|同氏|同社|同国|同作|同校|同駅|同市|同県|同書|同曲|同映画)(?:[はがをにでのともへや、。]|$)"
)

LEFTOVER_WH_FOR_COMPARISON_RE = re.compile(
    r"(いつ|何年|何月|何日|何世紀|何メートル|何m|何キロ|何km|何人|何万|何億|いくら|いくつ|何歳|何位)"
)


def normalize_text(text: Any) -> str:
    if text is None:
        return ""
    return unicodedata.normalize("NFKC", str(text)).strip().replace("\r\n", "\n").replace("\r", "\n")


def normalize_for_eval(text: Any) -> str:
    t = normalize_text(text)
    t = re.sub(r"\s+", "", t)
    return t.strip("。、.,「」『』()（）")


def get_clean_title(raw_title: Any) -> str:
    t = normalize_text(raw_title)
    cleaned = re.sub(r"\s*[（\(].*?[）\)]$", "", t).strip()
    return cleaned or t


def ends_with_qmark(question: str) -> bool:
    q = normalize_text(question)
    return q.endswith("?") or q.endswith("？")


def has_balanced_brackets(text: str) -> bool:
    pairs = [("「", "」"), ("『", "』"), ("（", "）"), ("(", ")")]
    for open_b, close_b in pairs:
        if text.count(open_b) != text.count(close_b):
            return False
    return True


def is_meaningful_leak_target(norm_text: str) -> bool:
    """1文字の助詞や記号でリーク判定が誤爆しないための閾値判定。"""
    if len(norm_text) >= 2:
        return True
    return False


def compute_numeric_stats(values: Sequence[Optional[float]]) -> Dict[str, Any]:
    valid = sorted(float(v) for v in values if v is not None)
    if not valid:
        return {"count": 0}
    n = len(valid)
    p95_idx = min(n - 1, int(0.95 * (n - 1)))
    return {
        "count": n,
        "min": round(valid[0], 4),
        "p50": round(statistics.median(valid), 4),
        "p95": round(valid[p95_idx], 4),
        "max": round(valid[-1], 4),
        "mean": round(statistics.mean(valid), 4),
    }


def load_jsonl(path: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as fp:
        for line_no, line in enumerate(fp, 1):
            s = line.strip()
            if not s:
                continue
            try:
                rows.append(json.loads(s))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no} JSONパース失敗: {exc}") from exc
    return rows


class QAReport:
    """各問題タイプの検証結果（ERROR / WARN / 統計）を保持する。"""

    def __init__(self, task_name: str, path: str, total_rows: int) -> None:
        self.task_name = task_name
        self.path = path
        self.total_rows = total_rows
        self.errors: List[str] = []
        self.warnings: List[str] = []
        self.error_counts: Counter = Counter()
        self.warning_counts: Counter = Counter()
        self.stats: Dict[str, Any] = {}

    def add_error(self, code: str, detail: str) -> None:
        self.error_counts[code] += 1
        self.errors.append(f"[{code}] {detail}")

    def add_warning(self, code: str, detail: str) -> None:
        self.warning_counts[code] += 1
        self.warnings.append(f"[{code}] {detail}")

    def passed(self, strict: bool = False) -> bool:
        if self.total_rows == 0 or len(self.errors) > 0:
            return False
        if strict and len(self.warnings) > 0:
            return False
        return True

    def to_dict(self) -> Dict[str, Any]:
        return {
            "task_name": self.task_name,
            "path": self.path,
            "total_rows": self.total_rows,
            "error_total": len(self.errors),
            "warning_total": len(self.warnings),
            "error_breakdown": dict(self.error_counts),
            "warning_breakdown": dict(self.warning_counts),
            "stats": self.stats,
            "sample_errors": self.errors[:20],
            "sample_warnings": self.warnings[:20],
        }


# ==============================================================================
# 1. Single-hop (Q1) 品質保証テスト
# ==============================================================================

def verify_single_hop_qa(path: str) -> QAReport:
    rows = load_jsonl(path)
    report = QAReport("Single-hop (Q1)", path, len(rows))
    if not rows:
        report.add_error("EMPTY_DATASET", "レコード数が0件です")
        return report

    seen_pairs: Set[Tuple[str, str]] = set()
    unique_chunks: Set[str] = set()
    unique_titles: Set[str] = set()
    q_lens: List[float] = []
    a_lens: List[float] = []
    f1_vals: List[Optional[float]] = []
    qag_lp_vals: List[Optional[float]] = []
    bridge_count = 0
    answer_equals_title_count = 0

    for idx, r in enumerate(rows):
        chunk_id = normalize_text(r.get("chunk_id"))
        title = normalize_text(r.get("title") or r.get("article_title"))
        clean_title = get_clean_title(title)
        text = normalize_text(r.get("text") or r.get("context"))
        evidence = normalize_text(r.get("evidence"))
        question = normalize_text(r.get("question"))
        answer = normalize_text(r.get("answer"))

        if not all([chunk_id, title, text, evidence, question, answer]):
            report.add_error("MISSING_FIELD", f"row={idx}: 必須フィールドが空です")
            continue

        unique_chunks.add(chunk_id)
        unique_titles.add(clean_title)
        q_lens.append(len(question))
        a_lens.append(len(answer))

        if "all_filters_ok" in r and r["all_filters_ok"] is not True:
            report.add_error("STATUS_NOT_PASS", f"row={idx} chunk={chunk_id}: all_filters_ok={r['all_filters_ok']}")
        if "status" in r and r["status"] != "PASS":
            report.add_error("STATUS_NOT_PASS", f"row={idx} chunk={chunk_id}: status={r['status']}")

        if evidence not in text:
            report.add_error("EVIDENCE_NOT_IN_TEXT", f"row={idx} chunk={chunk_id}: evidenceがtext内に一致しません")
        if answer not in evidence:
            report.add_error("ANSWER_NOT_IN_EVIDENCE", f"row={idx} chunk={chunk_id}: answer={answer!r}がevidence内にありません")

        norm_q = normalize_for_eval(question)
        norm_a = normalize_for_eval(answer)
        norm_t = normalize_for_eval(clean_title)

        if is_meaningful_leak_target(norm_a) and norm_a in norm_q:
            report.add_error("ANSWER_LEAK_IN_QUESTION", f"row={idx} chunk={chunk_id}: 答え({answer!r})が質問に漏洩")
        if norm_a and norm_t and norm_a == norm_t:
            # タイトルが答えになるケースもRAG全体のSingle-hop QAとしては許容し統計のみ記録
            answer_equals_title_count += 1

        if not ends_with_qmark(question):
            report.add_error("MISSING_QMARK", f"row={idx} chunk={chunk_id}: 質問末尾が?/?ではありません: {question!r}")

        pair_key = (chunk_id, norm_q)
        if pair_key in seen_pairs:
            report.add_error("DUPLICATE_QA", f"row={idx} chunk={chunk_id}: 同一チャンク・質問が重複: {question!r}")
        seen_pairs.add(pair_key)

        if AMBIGUOUS_PRONOUN_RE.search(question):
            report.add_warning("AMBIGUOUS_PRONOUN", f"row={idx} chunk={chunk_id}: 指示語残存疑い: {question!r}")

        f1 = r.get("reader_char_f1")
        f1_vals.append(f1)
        if f1 is not None and float(f1) < 0.5:
            report.add_warning("LOW_ANSWERER_F1", f"row={idx} chunk={chunk_id}: reader_char_f1={f1}")
        qag_lp_vals.append(r.get("qag_mean_logprob"))
        if r.get("is_bridge_candidate"):
            bridge_count += 1

    report.stats = {
        "unique_chunks": len(unique_chunks),
        "unique_titles": len(unique_titles),
        "bridge_candidates": bridge_count,
        "answer_equals_title_count": answer_equals_title_count,
        "question_len": compute_numeric_stats(q_lens),
        "answer_len": compute_numeric_stats(a_lens),
        "reader_char_f1": compute_numeric_stats(f1_vals),
        "qag_mean_logprob": compute_numeric_stats(qag_lp_vals),
    }
    return report


# ==============================================================================
# 2. Q2 品質保証テスト
# ==============================================================================

def verify_q2_qa(path: str) -> QAReport:
    rows = load_jsonl(path)
    report = QAReport("Q2 (Bridge-anchored)", path, len(rows))
    if not rows:
        report.add_error("EMPTY_DATASET", "レコード数が0件です")
        return report

    seen_keys: Set[Tuple[str, str, str]] = set()
    unique_chunks: Set[str] = set()
    unique_targets: Set[str] = set()
    f1_vals: List[Optional[float]] = []
    q2_lp_vals: List[Optional[float]] = []
    answer_equals_title_count = 0

    for idx, r in enumerate(rows):
        chunk_id = normalize_text(r.get("chunk_id"))
        title = normalize_text(r.get("title") or r.get("clean_title"))
        clean_title = get_clean_title(title)
        text = normalize_text(r.get("text"))
        target_word = normalize_text(r.get("target_word"))
        raw_target = normalize_text(r.get("raw_target_word") or target_word.strip("『』「」〈〉《》"))
        evidence = normalize_text(r.get("evidence"))
        question = normalize_text(r.get("question"))
        answer = normalize_text(r.get("answer"))

        if not all([chunk_id, title, text, target_word, evidence, question, answer]):
            report.add_error("MISSING_FIELD", f"row={idx}: 必須フィールドが空です")
            continue

        unique_chunks.add(chunk_id)
        unique_targets.add(raw_target or target_word)

        if "all_filters_ok" in r and r["all_filters_ok"] is not True:
            report.add_error("STATUS_NOT_PASS", f"row={idx} chunk={chunk_id}: all_filters_ok={r['all_filters_ok']}")
        if "status" in r and r["status"] != "PASS":
            report.add_error("STATUS_NOT_PASS", f"row={idx} chunk={chunk_id}: status={r['status']}")

        if evidence not in text:
            report.add_error("EVIDENCE_NOT_IN_TEXT", f"row={idx} chunk={chunk_id}: evidenceがtext内にありません")
        if answer not in evidence:
            report.add_error("ANSWER_NOT_IN_EVIDENCE", f"row={idx} chunk={chunk_id}: answer={answer!r}がevidence内にありません")

        # 指定語(ブリッジ語)がテキストと質問文の両方に存在すること
        if (target_word not in text) and (raw_target not in text):
            report.add_error("TARGET_NOT_IN_TEXT", f"row={idx} chunk={chunk_id}: target_word={target_word!r}がtext内にありません")
        if (target_word not in question) and (raw_target not in question):
            report.add_error("TARGET_NOT_IN_QUESTION", f"row={idx} chunk={chunk_id}: target_word={target_word!r}が質問({question!r})に含まれていません")

        norm_q = normalize_for_eval(question)
        norm_a = normalize_for_eval(answer)
        norm_tgt = normalize_for_eval(raw_target or target_word)
        norm_title = normalize_for_eval(clean_title)

        if is_meaningful_leak_target(norm_a) and norm_a in norm_q:
            report.add_error("ANSWER_LEAK_IN_QUESTION", f"row={idx} chunk={chunk_id}: 答え({answer!r})が質問に漏洩")
        if norm_a and norm_tgt and norm_a == norm_tgt:
            report.add_error("ANSWER_EQUALS_TARGET", f"row={idx} chunk={chunk_id}: 答えが指定語({raw_target!r})と同一")
        if norm_a and norm_title and norm_a == norm_title:
            # Q2では記事タイトル自体を尋ねる逆引き問が正当かつ有用なケースが多いためエラーにしない
            answer_equals_title_count += 1

        if not ends_with_qmark(question):
            report.add_error("MISSING_QMARK", f"row={idx} chunk={chunk_id}: 質問末尾が?/?ではありません")

        key = (chunk_id, norm_tgt, norm_q)
        if key in seen_keys:
            report.add_error("DUPLICATE_Q2", f"row={idx} chunk={chunk_id}: (chunk, target, question)が重複")
        seen_keys.add(key)

        f1 = r.get("reader_char_f1")
        f1_vals.append(f1)
        if f1 is not None and float(f1) < 0.5:
            report.add_warning("LOW_ANSWERER_F1", f"row={idx} chunk={chunk_id}: reader_char_f1={f1}")
        q2_lp_vals.append(r.get("q2_mean_logprob"))

    report.stats = {
        "unique_chunks": len(unique_chunks),
        "unique_targets": len(unique_targets),
        "answer_equals_title_count": answer_equals_title_count,
        "reader_char_f1": compute_numeric_stats(f1_vals),
        "q2_mean_logprob": compute_numeric_stats(q2_lp_vals),
    }
    return report


# ==============================================================================
# 3. Multi-hop 品質保証テスト
# ==============================================================================

def verify_multihop_qa(path: str, strict_mode: bool = False) -> QAReport:
    rows = load_jsonl(path)
    label = "Multi-hop (Strict)" if strict_mode else "Multi-hop"
    report = QAReport(label, path, len(rows))
    if not rows:
        report.add_error("EMPTY_DATASET", "レコード数が0件です")
        return report

    seen_questions: Set[str] = set()
    source_counts: Counter = Counter()
    f1_c12_vals: List[Optional[float]] = []
    ppl_vals: List[Optional[float]] = []
    strict_pass_cnt = 0

    for idx, r in enumerate(rows):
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
            report.add_error("MISSING_FIELD", f"row={idx}: 必須フィールドまたはhop1/hop2の項目が空です")
            continue

        if not isinstance(sup_ids, list) or len(sup_ids) != 2 or [normalize_text(x) for x in sup_ids] != [h1_cid, h2_cid]:
            report.add_error("SUPPORTING_IDS_MISMATCH", f"row={idx}: supporting_chunk_ids={sup_ids} != [{h1_cid}, {h2_cid}]")

        if h1_cid == h2_cid:
            report.add_error("SAME_CHUNK_MULTIHOP", f"row={idx}: hop1とhop2が同一チャンク({h1_cid})です")
        if get_clean_title(h1_title) == get_clean_title(h2_title):
            report.add_warning("SAME_TITLE_MULTIHOP", f"row={idx}: hop1とhop2が同一記事({h1_title})です")

        if h1_ev not in h1_text:
            report.add_error("H1_EVIDENCE_NOT_IN_TEXT", f"row={idx}: hop1.evidenceがhop1.text内にありません")
        if h1_ans not in h1_ev:
            report.add_error("H1_ANSWER_NOT_IN_EVIDENCE", f"row={idx}: hop1.answer={h1_ans!r}がhop1.evidence内にありません")
        if h2_ev not in h2_text:
            report.add_error("H2_EVIDENCE_NOT_IN_TEXT", f"row={idx}: hop2.evidenceがhop2.text内にありません")
        if h2_ans not in h2_ev:
            report.add_error("H2_ANSWER_NOT_IN_EVIDENCE", f"row={idx}: hop2.answer={h2_ans!r}がhop2.evidence内にありません")

        norm_mq = normalize_for_eval(mq)
        norm_fa = normalize_for_eval(final_ans)
        norm_h2_ans = normalize_for_eval(h2_ans)
        norm_h1_ans = normalize_for_eval(h1_ans)
        norm_bridge = normalize_for_eval(bridge or h1_ans)

        if norm_fa != norm_h2_ans:
            report.add_error("FINAL_ANSWER_MISMATCH", f"row={idx}: final_answer={final_ans!r} != hop2.answer={h2_ans!r}")
        if norm_h1_ans == norm_fa:
            report.add_error("TRIVIAL_BRIDGE_LOOP", f"row={idx}: hop1.answerとfinal_answerが同一({final_ans!r})です")

        if is_meaningful_leak_target(norm_fa) and norm_fa in norm_mq:
            report.add_error("FINAL_ANSWER_LEAK", f"row={idx}: final_answer({final_ans!r})が質問に漏洩")
        if is_meaningful_leak_target(norm_bridge) and norm_bridge in norm_mq:
            report.add_error("BRIDGE_ENTITY_LEAK", f"row={idx}: 中間実体({bridge or h1_ans!r})が質問に直接露出しています: {mq!r}")

        if is_meaningful_leak_target(norm_fa) and final_ans in h1_text:
            report.add_warning("C1_SHORTCUT_RISK", f"row={idx}: final_answer({final_ans!r})がhop1.text内に出現しています")

        if not ends_with_qmark(mq):
            report.add_error("MISSING_QMARK", f"row={idx}: 質問末尾が?/?ではありません: {mq!r}")
        if not has_balanced_brackets(mq):
            report.add_error("UNBALANCED_BRACKETS", f"row={idx}: 括弧の対応が崩れています: {mq!r}")
        if "??" in mq or "？？" in mq:
            report.add_error("DOUBLE_QMARK", f"row={idx}: 疑問符が重複しています: {mq!r}")

        if norm_mq in seen_questions:
            report.add_error("DUPLICATE_QUESTION", f"row={idx}: 質問が重複しています: {mq!r}")
        seen_questions.add(norm_mq)

        rv = r.get("reader_verify")
        if strict_mode:
            if not isinstance(rv, dict) or rv.get("strict_c2_blind_passed") is not True:
                report.add_error("STRICT_C2_NOT_PASSED", f"row={idx}: strict_c2_blind_passed が True ではありません")
        if isinstance(rv, dict):
            f1_c12_vals.append(rv.get("f1_c12") if "f1_c12" in rv else rv.get("c12_f1"))
            if rv.get("strict_c2_blind_passed"):
                strict_pass_cnt += 1
        else:
            report.add_warning("NO_ANSWERER_VERIFY", f"row={idx}: reader_verify メタデータがありません")

        ppl_vals.append(r.get("question_ppl"))
        source_counts[r.get("synthesis_source", "q1_q2")] += 1

    report.stats = {
        "synthesis_source": dict(source_counts),
        "strict_c2_blind_passed": strict_pass_cnt,
        "f1_c12": compute_numeric_stats(f1_c12_vals),
        "question_ppl": compute_numeric_stats(ppl_vals),
    }
    return report


# ==============================================================================
# 4. Comparison 品質保証テスト
# ==============================================================================

def verify_comparison_qa(path: str) -> QAReport:
    rows = load_jsonl(path)
    report = QAReport("Comparison", path, len(rows))
    if not rows:
        report.add_error("EMPTY_DATASET", "レコード数が0件です")
        return report

    seen_questions: Set[str] = set()
    seen_title_pairs: Set[Tuple[str, str]] = set()
    unit_counts: Counter = Counter()
    direction_counts: Counter = Counter()
    winner_pos_counts: Counter = Counter()
    same_pred_cnt = 0
    ppl_vals: List[Optional[float]] = []

    for idx, r in enumerate(rows):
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
            report.add_error("MISSING_FIELD", f"row={idx}: 必須フィールドが空です")
            continue

        if not isinstance(sup_ids, list) or len(sup_ids) != 2 or [normalize_text(x) for x in sup_ids] != [h1_cid, h2_cid]:
            report.add_error("SUPPORTING_IDS_MISMATCH", f"row={idx}: supporting_chunk_ids={sup_ids} != [{h1_cid}, {h2_cid}]")

        clean_t1 = get_clean_title(h1_title)
        clean_t2 = get_clean_title(h2_title)
        if h1_cid == h2_cid:
            report.add_error("SAME_CHUNK_COMPARISON", f"row={idx}: hop1とhop2が同一チャンク({h1_cid})です")
        if clean_t1 == clean_t2:
            report.add_error("SAME_TITLE_COMPARISON", f"row={idx}: 同一記事({clean_t1!r})同士の比較です")

        if h1_ev not in h1_text:
            report.add_error("H1_EVIDENCE_NOT_IN_TEXT", f"row={idx}: hop1.evidenceがhop1.text内にありません")
        if h1_ans not in h1_ev:
            report.add_error("H1_ANSWER_NOT_IN_EVIDENCE", f"row={idx}: hop1.answer={h1_ans!r}がhop1.evidence内にありません")
        if h2_ev not in h2_text:
            report.add_error("H2_EVIDENCE_NOT_IN_TEXT", f"row={idx}: hop2.evidenceがhop2.text内にありません")
        if h2_ans not in h2_ev:
            report.add_error("H2_ANSWER_NOT_IN_EVIDENCE", f"row={idx}: hop2.answer={h2_ans!r}がhop2.evidence内にありません")

        norm_fa = normalize_for_eval(final_ans)
        norm_t1 = normalize_for_eval(clean_t1)
        norm_t2 = normalize_for_eval(clean_t2)
        if norm_fa == norm_t1 or norm_fa == normalize_for_eval(h1_title):
            winner_pos = "hop1"
            expected_cid = h1_cid
        elif norm_fa == norm_t2 or norm_fa == normalize_for_eval(h2_title):
            winner_pos = "hop2"
            expected_cid = h2_cid
        else:
            winner_pos = "none"
            expected_cid = ""
            report.add_error("ANSWER_NOT_ENTITY_TITLE", f"row={idx}: final_answer={final_ans!r}がhop1/hop2のタイトルと一致しません")

        if expected_cid and primary_cid != expected_cid:
            report.add_error("PRIMARY_CHUNK_MISMATCH", f"row={idx}: primary_chunk_id={primary_cid} != expected={expected_cid}")
        if winner_pos in ("hop1", "hop2"):
            winner_pos_counts[winner_pos] += 1

        if (clean_t1 not in mq and h1_title not in mq) or (clean_t2 not in mq and h2_title not in mq):
            report.add_error("COMPARISON_ENTITY_MISSING_IN_Q", f"row={idx}: 比較対象タイトル({clean_t1!r}, {clean_t2!r})が質問に含まれていません: {mq!r}")

        val1 = normalize_text(meta.get("val1"))
        val2 = normalize_text(meta.get("val2"))
        if val1 and val1 != h1_ans:
            report.add_error("META_VAL1_MISMATCH", f"row={idx}: comparison_meta.val1={val1!r} != hop1.answer={h1_ans!r}")
        if val2 and val2 != h2_ans:
            report.add_error("META_VAL2_MISMATCH", f"row={idx}: comparison_meta.val2={val2!r} != hop2.answer={h2_ans!r}")
        if normalize_for_eval(h1_ans) == normalize_for_eval(h2_ans):
            report.add_error("EQUAL_COMPARISON_VALUES", f"row={idx}: 比較値が同値({h1_ans!r})です")

        if not ends_with_qmark(mq):
            report.add_error("MISSING_QMARK", f"row={idx}: 質問末尾が?/?ではありません: {mq!r}")
        if not has_balanced_brackets(mq):
            report.add_error("UNBALANCED_BRACKETS", f"row={idx}: 括弧の対応が崩れています: {mq!r}")
        if LEFTOVER_WH_FOR_COMPARISON_RE.search(mq):
            report.add_warning("LEFTOVER_WH_IN_COMPARISON", f"row={idx}: 比較文に疑問詞が残存している可能性: {mq!r}")

        norm_mq = normalize_for_eval(mq)
        if norm_mq in seen_questions:
            report.add_error("DUPLICATE_QUESTION", f"row={idx}: 質問が重複しています: {mq!r}")
        seen_questions.add(norm_mq)

        pair = tuple(sorted([norm_t1, norm_t2]))
        if pair in seen_title_pairs:
            report.add_error("DUPLICATE_TITLE_PAIR", f"row={idx}: 比較ペア({clean_t1!r}, {clean_t2!r})が重複しています")
        seen_title_pairs.add(pair)

        unit_counts[meta.get("unit_group", "UNKNOWN")] += 1
        direction_counts[meta.get("direction", "UNKNOWN")] += 1
        if meta.get("same_predicate"):
            same_pred_cnt += 1
        ppl_vals.append(r.get("question_ppl"))

    total_winners = winner_pos_counts["hop1"] + winner_pos_counts["hop2"]
    if total_winners >= 20:
        hop1_ratio = winner_pos_counts["hop1"] / total_winners
        if hop1_ratio < 0.35 or hop1_ratio > 0.65:
            report.add_warning("POSITION_BIAS", f"hop1勝利割合が偏っています: {hop1_ratio:.3f} ({dict(winner_pos_counts)})")

    report.stats = {
        "unit_groups": dict(unit_counts),
        "directions": dict(direction_counts),
        "winner_position": dict(winner_pos_counts),
        "same_predicate_count": same_pred_cnt,
        "question_ppl": compute_numeric_stats(ppl_vals),
    }
    return report


# ==============================================================================
# レポート出力 & 自動パス探索
# ==============================================================================

def auto_find_existing_path(candidates: Sequence[str]) -> Optional[str]:
    for p in candidates:
        if p and os.path.exists(p):
            return p
    return None


def print_report(report: QAReport, max_errors_print: int, strict: bool) -> None:
    ok = report.passed(strict=strict)
    badge = "✅ PASS" if ok else "❌ FAIL"
    print("\n" + "=" * 72)
    print(f" {badge} | {report.task_name} ({report.total_rows:,} 件)")
    print(f" 対象ファイル: {report.path}")
    print("=" * 72)
    print(f" エラー数: {len(report.errors):,} 件 | 警告数: {len(report.warnings):,} 件")

    if report.error_counts:
        print(" [エラー内訳]")
        for k, v in report.error_counts.most_common():
            print(f"   - {k}: {v:,}")
    if report.warning_counts:
        print(" [警告内訳]")
        for k, v in report.warning_counts.most_common():
            print(f"   - {k}: {v:,}")
    if report.stats:
        print(" [統計サマリー]")
        print("   " + json.dumps(report.stats, ensure_ascii=False))

    if report.errors:
        print(f" [エラー詳細 (先頭 {min(len(report.errors), max_errors_print)} 件)]")
        for msg in report.errors[:max_errors_print]:
            print(f"   {msg}")
    if report.warnings:
        print(f" [警告詳細 (先頭 {min(len(report.warnings), max_errors_print)} 件)]")
        for msg in report.warnings[:max_errors_print]:
            print(f"   {msg}")


# ==============================================================================
# セルフテスト
# ==============================================================================

def _write_jsonl(path: str, rows: List[Dict[str, Any]]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def run_self_test() -> None:
    print("=================================================================")
    print(" 🧪 【セルフテスト開始】 4種QA品質保証テスト (正常系 + 異常系検出)")
    print("=================================================================")

    with tempfile.TemporaryDirectory() as tmpdir:
        # 1. Single-hop
        q1_ok_path = os.path.join(tmpdir, "q1_ok.jsonl")
        _write_jsonl(q1_ok_path, [
            {
                "chunk_id": "c1", "title": "鉄腕アトム", "text": "鉄腕アトムは手塚治虫による漫画作品である。",
                "evidence": "鉄腕アトムは手塚治虫による漫画作品である。", "question": "『鉄腕アトム』の作者は誰ですか？",
                "answer": "手塚治虫", "status": "PASS", "all_filters_ok": True, "reader_char_f1": 1.0,
            },
            {
                "chunk_id": "c1b", "title": "手塚治虫", "text": "手塚治虫が代表作『鉄腕アトム』を制作した。",
                "evidence": "手塚治虫が代表作『鉄腕アトム』を制作した。", "question": "『鉄腕アトム』を制作した漫画家は誰ですか？",
                "answer": "手塚治虫", "status": "PASS", "all_filters_ok": True, "reader_char_f1": 1.0,
            },
        ])
        assert verify_single_hop_qa(q1_ok_path).passed(), "Q1 正常系(答え==タイトル含む)が失敗しました"

        q1_ng_path = os.path.join(tmpdir, "q1_ng.jsonl")
        _write_jsonl(q1_ng_path, [{
            "chunk_id": "c1", "title": "鉄腕アトム", "text": "鉄腕アトムは手塚治虫による漫画作品である。",
            "evidence": "存在しない根拠文。", "question": "手塚治虫の代表作は何ですか",
            "answer": "手塚治虫", "status": "PASS", "all_filters_ok": True,
        }])
        r_q1_ng = verify_single_hop_qa(q1_ng_path)
        assert not r_q1_ng.passed()
        assert "EVIDENCE_NOT_IN_TEXT" in r_q1_ng.error_counts
        assert "ANSWER_LEAK_IN_QUESTION" in r_q1_ng.error_counts
        assert "MISSING_QMARK" in r_q1_ng.error_counts
        print("[PASS] Single-hop (Q1) 正常系 & 異常系検出")

        # 2. Q2
        q2_ok_path = os.path.join(tmpdir, "q2_ok.jsonl")
        _write_jsonl(q2_ok_path, [{
            "chunk_id": "c2", "title": "手塚プロダクション", "text": "手塚治虫は1968年に手塚プロダクションを設立した。",
            "target_word": "手塚治虫", "evidence": "手塚治虫は1968年に手塚プロダクションを設立した。",
            "question": "手塚治虫が1968年に設立した会社は何ですか？", "answer": "手塚プロダクション",
            "status": "PASS", "all_filters_ok": True, "reader_char_f1": 1.0,
        }])
        assert verify_q2_qa(q2_ok_path).passed(), "Q2 正常系(答え==タイトル2含む)が失敗しました"

        q2_ng_path = os.path.join(tmpdir, "q2_ng.jsonl")
        _write_jsonl(q2_ng_path, [{
            "chunk_id": "c2", "title": "手塚プロダクション", "text": "手塚治虫は1968年に手塚プロダクションを設立した。",
            "target_word": "手塚治虫", "evidence": "手塚治虫は1968年に手塚プロダクションを設立した。",
            "question": "1968年に設立された会社は何ですか？", "answer": "手塚治虫",
            "status": "PASS", "all_filters_ok": True,
        }])
        r_q2_ng = verify_q2_qa(q2_ng_path)
        assert not r_q2_ng.passed()
        assert "TARGET_NOT_IN_QUESTION" in r_q2_ng.error_counts
        assert "ANSWER_EQUALS_TARGET" in r_q2_ng.error_counts
        print("[PASS] Q2 正常系 & 異常系検出")

        # 3. Multi-hop
        mh_ok_path = os.path.join(tmpdir, "mh_ok.jsonl")
        _write_jsonl(mh_ok_path, [{
            "multihop_question": "『鉄腕アトム』の作者が1968年に設立した会社は何ですか？",
            "final_answer": "手塚プロダクション",
            "bridge_entity": "手塚治虫",
            "supporting_chunk_ids": [1, 2],
            "hop1": {
                "title": "鉄腕アトム", "chunk_id": 1, "question": "『鉄腕アトム』の作者は誰ですか？",
                "evidence": "鉄腕アトムは手塚治虫の漫画である。", "text": "鉄腕アトムは手塚治虫の漫画である。", "answer": "手塚治虫",
            },
            "hop2": {
                "title": "手塚プロダクション", "chunk_id": 2, "question": "手塚治虫が設立した会社は？",
                "evidence": "手塚治虫は手塚プロダクションを設立した。", "text": "手塚治虫は手塚プロダクションを設立した。", "answer": "手塚プロダクション",
            },
            "reader_verify": {"strict_c2_blind_passed": True, "f1_c12": 1.0},
        }])
        r_mh_ok = verify_multihop_qa(mh_ok_path, strict_mode=True)
        assert r_mh_ok.passed() and r_mh_ok.stats["f1_c12"].get("mean") == 1.0, f"Multi-hop 正常系失敗: {r_mh_ok.errors}, {r_mh_ok.stats}"

        mh_ng_path = os.path.join(tmpdir, "mh_ng.jsonl")
        _write_jsonl(mh_ng_path, [{
            "multihop_question": "手塚治虫が設立した会社は何ですか？",
            "final_answer": "手塚プロダクション",
            "bridge_entity": "手塚治虫",
            "supporting_chunk_ids": ["c1", "c1"],
            "hop1": {
                "title": "鉄腕アトム", "chunk_id": "c1", "question": "q1",
                "evidence": "鉄腕アトムは手塚治虫の漫画である。", "text": "鉄腕アトムは手塚治虫の漫画である。", "answer": "手塚治虫",
            },
            "hop2": {
                "title": "鉄腕アトム", "chunk_id": "c1", "question": "q2",
                "evidence": "鉄腕アトムは手塚治虫の漫画である。", "text": "鉄腕アトムは手塚治虫の漫画である。", "answer": "手塚プロダクション",
            },
            "reader_verify": {"strict_c2_blind_passed": False},
        }])
        r_mh_ng = verify_multihop_qa(mh_ng_path, strict_mode=True)
        assert not r_mh_ng.passed()
        assert "SAME_CHUNK_MULTIHOP" in r_mh_ng.error_counts
        assert "BRIDGE_ENTITY_LEAK" in r_mh_ng.error_counts
        assert "STRICT_C2_NOT_PASSED" in r_mh_ng.error_counts
        print("[PASS] Multi-hop 正常系 & 異常系検出")

        # 4. Comparison
        cmp_ok_path = os.path.join(tmpdir, "cmp_ok.jsonl")
        _write_jsonl(cmp_ok_path, [{
            "multihop_question": "鉄腕アトムとサザエさんのうち、放送開始が早いのはどちらですか？",
            "final_answer": "鉄腕アトム",
            "primary_chunk_id": "101",
            "supporting_chunk_ids": [101, 102],
            "hop1": {
                "title": "鉄腕アトム", "chunk_id": 101, "question": "いつ放送開始？",
                "evidence": "1963年に放送された。", "text": "1963年に放送された。", "answer": "1963年",
            },
            "hop2": {
                "title": "サザエさん", "chunk_id": 102, "question": "いつ放送開始？",
                "evidence": "1969年に放送された。", "text": "1969年に放送された。", "answer": "1969年",
            },
            "comparison_meta": {"unit_group": "DATE", "direction": "smaller", "same_predicate": True, "val1": "1963年", "val2": "1969年"},
        }])
        assert verify_comparison_qa(cmp_ok_path).passed(), "Comparison 正常系が失敗しました"

        cmp_ng_path = os.path.join(tmpdir, "cmp_ng.jsonl")
        _write_jsonl(cmp_ng_path, [{
            "multihop_question": "放送開始が早いのはどちらですか？",
            "final_answer": "ドラえもん",
            "primary_chunk_id": "c2",
            "supporting_chunk_ids": ["c1", "c2"],
            "hop1": {
                "title": "鉄腕アトム", "chunk_id": "c1", "question": "q1",
                "evidence": "1963年に放送された。", "text": "1963年に放送された。", "answer": "1963年",
            },
            "hop2": {
                "title": "サザエさん", "chunk_id": "c2", "question": "q2",
                "evidence": "1963年に放送された。", "text": "1963年に放送された。", "answer": "1963年",
            },
            "comparison_meta": {"unit_group": "DATE", "direction": "smaller", "val1": "1963年", "val2": "1963年"},
        }])
        r_cmp_ng = verify_comparison_qa(cmp_ng_path)
        assert not r_cmp_ng.passed()
        assert "ANSWER_NOT_ENTITY_TITLE" in r_cmp_ng.error_counts
        assert "COMPARISON_ENTITY_MISSING_IN_Q" in r_cmp_ng.error_counts
        assert "EQUAL_COMPARISON_VALUES" in r_cmp_ng.error_counts
        print("[PASS] Comparison 正常系 & 異常系検出")

    print("=================================================================")
    print(" 🎉 全品質保証テスト セルフテスト合格！")
    print("=================================================================")


def main() -> None:
    parser = argparse.ArgumentParser(description="生成済み4種QAデータセットの品質保証テスト")
    parser.add_argument("--q1_jsonl", type=str, default=None, help="Single-hop QA (single_hop_gold_qa.jsonl)")
    parser.add_argument("--q2_jsonl", type=str, default=None, help="Q2 QA (q2_gold_qa.jsonl)")
    parser.add_argument("--multihop_jsonl", type=str, default=None, help="Multi-hop QA (multihop_gold_qa.jsonl)")
    parser.add_argument("--multihop_strict_jsonl", type=str, default=None, help="Strict Multi-hop QA (multihop_gold_strict.jsonl)")
    parser.add_argument("--comparison_jsonl", type=str, default=None, help="Comparison QA (comparison_gold_qa.jsonl)")
    parser.add_argument("--strict", action="store_true", help="警告(WARN)も不合格扱いにする")
    parser.add_argument("--max_errors_print", type=int, default=15, help="表示するエラー/警告の詳細件数")
    parser.add_argument("--report_json", type=str, default=None, help="検証結果JSONの保存先")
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

    targets: List[Tuple[str, Optional[str], bool]] = []
    if explicit_any:
        if args.q1_jsonl:
            targets.append(("q1", args.q1_jsonl, False))
        if args.q2_jsonl:
            targets.append(("q2", args.q2_jsonl, False))
        if args.multihop_jsonl:
            targets.append(("multihop", args.multihop_jsonl, False))
        if args.multihop_strict_jsonl:
            targets.append(("multihop_strict", args.multihop_strict_jsonl, True))
        if args.comparison_jsonl:
            targets.append(("comparison", args.comparison_jsonl, False))
    else:
        auto_specs = [
            ("q1", [
                "single_hop_gold_qa_out/single_hop_gold_qa.jsonl",
                "/content/single_hop_gold_qa_out/single_hop_gold_qa.jsonl",
                "/content/drive/MyDrive/generate_eval_data/Qwen-LoRA/single_hop_gold_qa_out/single_hop_gold_qa.jsonl",
            ], False),
            ("q2", [
                "q2_gold_qa_out/q2_gold_qa.jsonl",
                "/content/q2_gold_qa_out/q2_gold_qa.jsonl",
                "/content/drive/MyDrive/generate_eval_data/Qwen-LoRA/q2_gold_qa_out/q2_gold_qa.jsonl",
            ], False),
            ("multihop", [
                "multihop_gold_qa_out/multihop_gold_qa.jsonl",
                "/content/multihop_gold_qa_out/multihop_gold_qa.jsonl",
                "/content/drive/MyDrive/generate_eval_data/Qwen-LoRA/multihop_gold_qa_out/multihop_gold_qa.jsonl",
            ], False),
            ("multihop_strict", [
                "multihop_gold_qa_out/multihop_gold_strict.jsonl",
                "/content/multihop_gold_qa_out/multihop_gold_strict.jsonl",
                "/content/drive/MyDrive/generate_eval_data/Qwen-LoRA/multihop_gold_qa_out/multihop_gold_strict.jsonl",
            ], True),
            ("comparison", [
                "comparison_gold_qa_out/comparison_gold_qa.jsonl",
                "/content/comparison_gold_qa_out/comparison_gold_qa.jsonl",
                "/content/drive/MyDrive/generate_eval_data/Qwen-LoRA/comparison_gold_qa_out/comparison_gold_qa.jsonl",
            ], False),
        ]
        for kind, cands, is_strict in auto_specs:
            found = auto_find_existing_path(cands)
            if found:
                targets.append((kind, found, is_strict))

    if not targets:
        print("[!] 検証対象の生成済みJSONLが見つかりませんでした。--q1_jsonl / --q2_jsonl / --multihop_jsonl / --comparison_jsonl で指定してください。")
        sys.exit(1)

    reports: List[QAReport] = []
    for kind, path, is_strict in targets:
        assert path is not None
        if not os.path.exists(path):
            print(f"[!] ファイルが見つかりません: {path}")
            sys.exit(1)
        if kind == "q1":
            rep = verify_single_hop_qa(path)
        elif kind == "q2":
            rep = verify_q2_qa(path)
        elif kind in ("multihop", "multihop_strict"):
            rep = verify_multihop_qa(path, strict_mode=is_strict)
        elif kind == "comparison":
            rep = verify_comparison_qa(path)
        else:
            continue
        reports.append(rep)
        print_report(rep, max_errors_print=args.max_errors_print, strict=args.strict)

    if args.report_json:
        out_dir = os.path.dirname(os.path.abspath(args.report_json))
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        with open(args.report_json, "w", encoding="utf-8") as f:
            json.dump([r.to_dict() for r in reports], f, ensure_ascii=False, indent=2)
        print(f"\n[*] レポートJSONを保存しました: {args.report_json}")

    all_passed = all(r.passed(strict=args.strict) for r in reports)
    print("\n" + ("🎉 全データセット品質保証テスト合格！" if all_passed else "❌ 一部の品質保証テストでエラーが検出されました。"))
    sys.exit(0 if all_passed else 1)


if __name__ == "__main__":
    main()
