"""
synthesize_comparison_qa.py
================================================================================
【Step 3B: 比較型マルチホップ QA (Comparison Multi-Hop) 自動合成パイプライン】
  ・入力: generate_single_hop_gold_qa.py で作成した Gold Q1 (single_hop_gold_qa.jsonl)
    （これまでブリッジ型マルチホップでは不適格として除外されていた年号・日付・
     標高・面積・人数・回数などの数値/属性付き Gold Q1 を最大限に活用する）

処理内容:
  1. Gold Q1 から「記事タイトル主語の比較可能な事実」(DATE / 長さ・面積・人数等の数値単位)
     を抽出し、述語を連体修飾句・属性名詞へ正規化する。
  2. 同一述語ペア（Tier 1: 最優先）および同単位クロスイベントペア（Tier 2）を組み、
     大小・早遅比較の疑問文（「AとBのうち、〜が早い/高いのはどちらですか？」）を合成。
     ・提示順 (A, B) および質問極性 (smaller/larger) をランダム化し位置バイアスを排除。
     ・rag_baseline.ipynb 仕様に合わせ、primary_chunk_id に勝者側エンティティの chunk_id を付与。
  3. 厳格な 2ホップ排他検査 (check_comparison_exclusion):
     ・別記事・別チャンク、相互記事へのタイトル/数値値の非混入、同値/同年曖昧ペア除外。
  4. (GPU時) Ruri v3 スコア付与 (--use_reranker) ＆ Qwen3.5-0.8B Perplexity フィルタ
     （JEMHopQA 基準 P95 または --max_question_ppl による不自然質問文排除）。
================================================================================
"""

import os
import sys
import re
import json
import random
import argparse
from collections import Counter, defaultdict
from typing import List, Dict, Any, Optional, Tuple, Set

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_PARENT_DIR = os.path.dirname(_THIS_DIR)
_GRANDPARENT_DIR = os.path.dirname(_PARENT_DIR)
for _cand_dir in [
    _THIS_DIR,
    _PARENT_DIR,
    os.path.join(_PARENT_DIR, "q1_generation"),
    os.path.join(_PARENT_DIR, "q2_generation"),
    os.path.join(_PARENT_DIR, "synthesize_multihop"),
    os.path.join(_GRANDPARENT_DIR, "generate_eval_data", "Qwen-LoRA"),
    os.path.join(_GRANDPARENT_DIR, "generate_eval_data", "Qwen-LoRA", "q1_generation"),
    os.path.join(_GRANDPARENT_DIR, "generate_eval_data", "Qwen-LoRA", "q2_generation"),
    os.path.join(_GRANDPARENT_DIR, "generate_eval_data", "Qwen-LoRA", "synthesize_multihop"),
    "/content",
    "/content/drive/MyDrive/5_大規模言語モデル2026/2",
    "/content/drive/MyDrive/generate_eval_data/Qwen-LoRA",
    "/content/drive/MyDrive/generate_eval_data/Qwen-LoRA/q2_generation",
    "/content/drive/MyDrive/generate_eval_data/Qwen-LoRA/synthesize_multihop",
    "/content/drive/MyDrive/generate_eval_data",
]:
    if os.path.isdir(_cand_dir) and _cand_dir not in sys.path:
        sys.path.append(_cand_dir)

from generate_single_hop_gold_qa import (
    normalize_text,
    normalize_for_eval,
    get_clean_title,
    get_vllm_runtime_config,
    sync_outputs_to_drive,
)
from synthesize_multihop_qa import (
    DEICTIC_PATTERNS,
    DOUBLE_PARTICLE_RE,
    LEFTOVER_INTERROGATIVE_PATTERNS,
    convert_polite_predicate_to_attributive,
    annotate_multihop_ruri_scores,
    run_question_perplexity_filter,
    auto_find_single_hop_input,
    load_jsonl,
    _extract_qa_fields,
)

# ==============================================================================
# 比較可能値のパース ＆ 述語正規化
# ==============================================================================

_DATE_RE = re.compile(r"(\d{3,4})年(?:(\d{1,2})月(?:(\d{1,2})日)?)?")
_APPROX_PREFIX_RE = re.compile(r"^(?:約|およそ|ほぼ|推定)")
_NUM_UNIT_RE = re.compile(
    r"(?:([0-9,]+(?:\.[0-9]+)?)\s*兆)?"
    r"(?:([0-9,]+(?:\.[0-9]+)?)\s*億)?"
    r"(?:([0-9,]+(?:\.[0-9]+)?)\s*万)?"
    r"([0-9,]+(?:\.[0-9]+)?)?"
    r"\s*(m|メートル|km|キロメートル|cm|mm|km2|km²|平方キロメートル|ha|ヘクタール|"
    r"kg|キログラム|グラム|トン|時間|分間|分|秒|ページ|頁|"
    r"人|名|回|本|作|曲|話|巻|%|％|円|階建て|階|歳|才)$"
)

# 比較単位グループと基準単位への換算倍率・比較形容詞ペア (smaller_adj, larger_adj)
_UNIT_SPEC: Dict[str, Tuple[str, float, Tuple[str, str]]] = {
    "m": ("LENGTH", 1.0, ("低い", "高い")),
    "メートル": ("LENGTH", 1.0, ("低い", "高い")),
    "km": ("LENGTH", 1000.0, ("短い", "長い")),
    "キロメートル": ("LENGTH", 1000.0, ("短い", "長い")),
    "cm": ("LENGTH", 0.01, ("短い", "長い")),
    "mm": ("LENGTH", 0.001, ("短い", "長い")),
    "km2": ("AREA", 1_000_000.0, ("狭い", "広い")),
    "km²": ("AREA", 1_000_000.0, ("狭い", "広い")),
    "平方キロメートル": ("AREA", 1_000_000.0, ("狭い", "広い")),
    "ha": ("AREA", 10_000.0, ("狭い", "広い")),
    "ヘクタール": ("AREA", 10_000.0, ("狭い", "広い")),
    "kg": ("WEIGHT", 1.0, ("軽い", "重い")),
    "キログラム": ("WEIGHT", 1.0, ("軽い", "重い")),
    "グラム": ("WEIGHT", 0.001, ("軽い", "重い")),
    "トン": ("WEIGHT", 1000.0, ("軽い", "重い")),
    "時間": ("DURATION", 3600.0, ("短い", "長い")),
    "分間": ("DURATION", 60.0, ("短い", "長い")),
    "分": ("DURATION", 60.0, ("短い", "長い")),
    "秒": ("DURATION", 1.0, ("短い", "長い")),
    "ページ": ("COUNT_PAGE", 1.0, ("少ない", "多い")),
    "頁": ("COUNT_PAGE", 1.0, ("少ない", "多い")),
    "人": ("PEOPLE", 1.0, ("少ない", "多い")),
    "名": ("PEOPLE", 1.0, ("少ない", "多い")),
    "回": ("COUNT", 1.0, ("少ない", "多い")),
    "本": ("COUNT_HON", 1.0, ("少ない", "多い")),
    "作": ("COUNT_SAKU", 1.0, ("少ない", "多い")),
    "曲": ("COUNT_KYOKU", 1.0, ("少ない", "多い")),
    "話": ("COUNT_WA", 1.0, ("少ない", "多い")),
    "巻": ("COUNT_KAN", 1.0, ("少ない", "多い")),
    "%": ("PERCENT", 1.0, ("低い", "高い")),
    "％": ("PERCENT", 1.0, ("低い", "高い")),
    "円": ("MONEY", 1.0, ("安い", "高い")),
    "階建て": ("FLOOR_COUNT", 1.0, ("低い", "高い")),
    "階": ("FLOOR_POS", 1.0, ("低い", "高い")),
    "歳": ("AGE", 1.0, ("若い", "高い")),
    "才": ("AGE", 1.0, ("若い", "高い")),
}

_WH_TAIL_RE = re.compile(
    r"(?:のは|は|が|とは)?(?:一体)?"
    r"(?:いつ頃|いつ|何年(?:何月(?:何日)?)?|何月何日|何世紀|何歳|何才|"
    r"何メートル|何m|何km|何キロメートル|何キロ|何平方キロメートル|"
    r"何キログラム|何kg|何グラム|何トン|何時間|何分間|何分|何秒|何ページ|何頁|"
    r"何万人|何人|何名|何回|何本|何作|何曲|何話|何巻|"
    r"何％|何%|何億円|何万円|何円|何階建て|何階|いくつ|いくら|どれくらい|どのくらい)"
    r"(?:ですか|でしょうか|でしたか|だったか|なの|なんですか|か|の)?$"
)
_WH_INSITU_DATE_RE = re.compile(
    r"^(?:は|が|の)\s*(?:いつ頃|いつ|何年に|何年頃|何歳で|何歳に)\s*(.+?)"
    r"(?:のでしょうか|でしょうか|のですか|なのか|のか|ですか|か|の)?$"
)


def parse_comparable_value(answer: str) -> Optional[Tuple[str, Any, str]]:
    """
    回答文字列から比較可能な (unit_group, sort_value, raw_clean_ans) を抽出する。
    「万・億・兆」を含む数値表記や「約〜」も標準化して扱う。
    """
    a_norm = normalize_for_eval(answer)
    if not a_norm:
        return None

    m_ymd = _DATE_RE.fullmatch(a_norm)
    if m_ymd:
        y = int(m_ymd.group(1))
        mo = int(m_ymd.group(2) or 0)
        dy = int(m_ymd.group(3) or 0)
        if 500 <= y <= 2030 and (mo == 0 or 1 <= mo <= 12) and (dy == 0 or 1 <= dy <= 31):
            return "DATE", (y, mo, dy), normalize_text(answer)
        return None

    is_approx = bool(_APPROX_PREFIX_RE.match(a_norm))
    num_body = _APPROX_PREFIX_RE.sub("", a_norm).strip()
    m_u = _NUM_UNIT_RE.fullmatch(num_body)
    if m_u:
        cho_s, oku_s, man_s, rem_s, u_str = m_u.groups()
        if not any((cho_s, oku_s, man_s, rem_s)):
            return None
        try:
            total_val = 0.0
            if cho_s:
                total_val += float(cho_s.replace(",", "")) * 1_000_000_000_000.0
            if oku_s:
                total_val += float(oku_s.replace(",", "")) * 100_000_000.0
            if man_s:
                total_val += float(man_s.replace(",", "")) * 10_000.0
            if rem_s:
                total_val += float(rem_s.replace(",", ""))
        except ValueError:
            return None
        if total_val <= 0 and u_str not in ("%", "％"):
            return None
        if u_str in _UNIT_SPEC:
            u_group, scale, _ = _UNIT_SPEC[u_str]
            return f"NUM:{u_group}", (total_val * scale, is_approx), normalize_text(answer)

    return None


def _pick_numeric_adjectives(unit_group: str, stem: str, pred_form: str) -> Tuple[str, str]:
    """単位と述語名詞に応じた自然な日本語比較形容詞 (smaller_adj, larger_adj) を返す。"""
    if unit_group == "NUM:LENGTH":
        if any(k in stem for k in ("水深", "深さ", "深度")):
            return ("浅い", "深い")
        if any(k in stem for k in ("標高", "高さ", "高度", "海抜", "身長", "全高")):
            return ("低い", "高い")
        if any(k in stem for k in ("距離", "全長", "長さ", "延長", "幅", "直径")):
            return ("短い", "長い")
        return ("小さい", "大きい")
    if unit_group == "NUM:AREA":
        return ("狭い", "広い")
    if unit_group == "NUM:AGE":
        if pred_form == "noun" and "年齢" in stem:
            return ("低い", "高い")
        return ("若い", "高い")
    for _, (ug, _, adjs) in _UNIT_SPEC.items():
        if f"NUM:{ug}" == unit_group:
            return adjs
    return ("少ない", "多い")


ALLOWED_SUBJECT_PREFIX_RE = (
    r"(?:テレビアニメ|テレビドラマ|映画|小説|漫画|マンガ|アニメ|ドラマ|楽曲|シングル|アルバム|ゲーム|舞台|ミュージカル)?"
)


def extract_comparable_fact(raw_q1: Dict[str, Any]) -> Tuple[Optional[Dict[str, Any]], str]:
    """
    Gold Q1 レコードから比較問題生成に安全に使える事実フレームを抽出する。
    """
    q1 = _extract_qa_fields(raw_q1)
    q = q1["question"]
    t = q1["title"]
    if not t or len(t) < 2 or len(t) > 30:
        return None, "BAD_TITLE"

    parsed = parse_comparable_value(q1["answer"])
    if not parsed:
        return None, "NOT_COMPARABLE_VALUE"
    u_group, sort_val, raw_ans = parsed

    # 質問が記事タイトル主語で始まっている（または明示的なカテゴリ接頭語+タイトル主語）ことを確認し助詞も保持する
    m_subj = re.match(rf"^{ALLOWED_SUBJECT_PREFIX_RE}[『「]?{re.escape(t)}[』」]?(は|の|が)", q)
    if not m_subj:
        return None, "NOT_TITLE_SUBJECT"
    subj_particle = m_subj.group(1)

    # 前後文脈による指示語・曖昧表現・複数節を除外
    if DEICTIC_PATTERNS.search(q):
        return None, "DEICTIC_IN_Q1"

    rest = q[m_subj.end() - 1 :].rstrip("？?。 ").strip()
    pred_form: Optional[str] = None
    stem = ""

    m_tail = _WH_TAIL_RE.search(rest)
    if m_tail:
        candidate_stem = rest[: m_tail.start()].strip("はがのを、 ")
        if candidate_stem:
            if re.search(r"(?:した|れた|された|った|いた|んだ|ある|いる|する|される|れる)$", candidate_stem):
                pred_form = "verb"
                stem = candidate_stem
            else:
                conv = convert_polite_predicate_to_attributive(candidate_stem)
                if conv:
                    pred_form = "verb"
                    stem = conv
                else:
                    # 「の設立年」「の標高」等の純粋な属性名詞句のみ許容
                    if not re.search(r"[、。]|(?:ます|です|まし|でし)$", candidate_stem):
                        pred_form = "noun"
                        stem = candidate_stem
    else:
        m_ins = _WH_INSITU_DATE_RE.match(rest)
        if m_ins:
            conv = convert_polite_predicate_to_attributive(m_ins.group(1))
            if conv:
                pred_form = "verb"
                stem = conv

    if not pred_form or not stem:
        return None, "PREDICATE_EXTRACT_FAIL"
    if len(stem) < 2 or len(stem) > 35:
        return None, "STEM_LENGTH_NG"
    if any(re.search(pat, stem) for pat in LEFTOVER_INTERROGATIVE_PATTERNS):
        return None, "LEFTOVER_WH_IN_STEM"
    if stem.count("、") >= 2:
        return None, "STEM_TOO_COMPLEX"
    if pred_form == "verb" and u_group != "DATE":
        # 数値単位は「標高が高い」「人口が多い」など属性名詞ベースに限定して文法破綻を防ぐ
        return None, "NUM_REQUIRES_NOUN_ATTR"
    if any(w in stem or w in q for w in ("地下", "マイナス", "紀元前")):
        return None, "POLARITY_INVERTED_STEM"
    if u_group == "NUM:AGE":
        if pred_form != "noun" or not any(k in stem for k in ("年齢", "享年", "樹齢")):
            return None, "AGE_REQUIRES_VALID_NOUN_STEM"

    return {
        "chunk_id": q1["chunk_id"],
        "title": t,
        "text": q1["text"],
        "evidence": q1["evidence"],
        "question": q,
        "answer": raw_ans,
        "unit_group": u_group,
        "sort_value": sort_val,
        "pred_form": pred_form,
        "stem": stem,
        "subj_particle": subj_particle,
        "raw_q1": q1,
    }, "OK"


def _are_values_clearly_distinct(u_group: str, v1: Any, v2: Any) -> Optional[int]:
    """
    2つの比較値が明確に大小判定できる場合:
      -1 (v1 < v2), +1 (v1 > v2) を返す。曖昧・同値なら None。
    """
    if u_group == "DATE":
        y1, m1, d1 = v1
        y2, m2, d2 = v2
        if y1 != y2:
            return -1 if y1 < y2 else 1
        # 同年でも月が両方明記されており異なれば明確比較可
        if m1 > 0 and m2 > 0 and m1 != m2:
            return -1 if m1 < m2 else 1
        if m1 > 0 and m1 == m2 and d1 > 0 and d2 > 0 and d1 != d2:
            return -1 if d1 < d2 else 1
        return None

    num1, is_approx1 = v1
    num2, is_approx2 = v2
    if abs(num1 - num2) <= 1e-9:
        return None
    if is_approx1 or is_approx2:
        denom = max(abs(num1), abs(num2), 1e-9)
        if abs(num1 - num2) / denom < 0.05:
            return None
    return -1 if num1 < num2 else 1


def _join_entity_clause(entity: str, fact: Dict[str, Any], suffix: str = "") -> str:
    """元の助詞と述語内の内包主語『が』を考慮し、二重『が』を避けて自然な修飾節を組み立てる。"""
    stem = fact["stem"]
    if fact["pred_form"] == "noun":
        return f"{entity}の{stem}"
    subj_p = fact.get("subj_particle", "は")
    conn = "の" if (subj_p == "の" or "が" in stem) else "が"
    if suffix and stem.endswith(("年", "時期", "時代", "頃", "日")):
        suffix = ""
    return f"{entity}{conn}{stem}{suffix}"


def build_comparison_question(
    f1: Dict[str, Any],
    f2: Dict[str, Any],
    direction: str,
) -> Optional[str]:
    """
    2つの比較可能な事実 (f1, f2) と極性 (smaller / larger) から自然な比較疑問文を生成する。
    """
    e1, e2 = f1["title"], f2["title"]
    u_group = f1["unit_group"]
    same_pred = (f1["stem"] == f2["stem"] and f1["pred_form"] == f2["pred_form"])

    if u_group == "DATE":
        adj = "早い" if direction == "smaller" else "遅い"
        if same_pred:
            if f1["pred_form"] == "verb":
                q = f"{e1}と{e2}のうち、{f1['stem']}のが{adj}のはどちらですか？"
            else:
                q = f"{e1}と{e2}のうち、{f1['stem']}が{adj}のはどちらですか？"
        else:
            p1 = _join_entity_clause(e1, f1, "時期")
            p2 = _join_entity_clause(e2, f2, "時期")
            q = f"{p1}と{p2}を比べたとき、より{adj}時期に該当するのは{e1}と{e2}のどちらですか？"
    else:
        small_adj, large_adj = _pick_numeric_adjectives(u_group, f1["stem"], f1["pred_form"])
        adj = small_adj if direction == "smaller" else large_adj
        if same_pred:
            q = f"{e1}と{e2}のうち、{f1['stem']}が{adj}のはどちらですか？"
        else:
            return None

    if len(q) > 130:
        return None
    if DOUBLE_PARTICLE_RE.search(q):
        return None
    if any(
        q.count(l_b) != q.count(r_b)
        for l_b, r_b in [("（", "）"), ("(", ")"), ("「", "」"), ("『", "』")]
    ):
        return None
    return q


def check_comparison_exclusion(f1: Dict[str, Any], f2: Dict[str, Any]) -> Tuple[bool, str]:
    """
    2ホップ比較問題として相互チャンク独立性が保たれているか検査する。
    """
    if f1["title"] == f2["title"]:
        return False, "SAME_TITLE"
    if f1["chunk_id"] is not None and f1["chunk_id"] == f2["chunk_id"]:
        return False, "SAME_CHUNK_ID"
    if f1["title"] in f2["title"] or f2["title"] in f1["title"]:
        return False, "OVERLAPPING_TITLES"
    if f1["title"] in f2["text"] or f2["title"] in f1["text"]:
        return False, "CROSS_TITLE_SHORTCUT"

    ans1_clean = normalize_for_eval(f1["answer"])
    ans2_clean = normalize_for_eval(f2["answer"])
    if ans1_clean and ans1_clean in normalize_for_eval(f2["text"]) and f1["unit_group"] != "DATE":
        return False, "CROSS_ANSWER_LEAK"
    if ans2_clean and ans2_clean in normalize_for_eval(f1["text"]) and f2["unit_group"] != "DATE":
        return False, "CROSS_ANSWER_LEAK"
    return True, "OK"


def synthesize_comparison_candidates(
    q1_list: List[Dict[str, Any]],
    max_pairs_per_q1: int = 3,
    max_candidates: int = 10000,
    enable_cross_predicate_date: bool = True,
    seed: int = 42,
) -> Tuple[List[Dict[str, Any]], Counter]:
    """
    Gold Q1 リストから比較型マルチホップ候補を合成する。
    Tier 1: 同述語・同単位ペア（最優先）
    Tier 2: DATE カテゴリの異述語クロスイベントペア（--enable_cross_predicate_date 有効時）
    """
    rng = random.Random(seed)
    stats = Counter()
    stats["input_q1_count"] = len(q1_list)

    facts: List[Dict[str, Any]] = []
    for r in q1_list:
        fact, reason = extract_comparable_fact(r)
        if fact is None:
            stats[f"extract_skip_{reason}"] += 1
            continue
        facts.append(fact)
        stats[f"extracted_{fact['unit_group']}"] += 1
    stats["extracted_total"] = len(facts)

    # 同一 (chunk_id, title, stem) の重複事実を 1 件に整理し多様性確保
    rng.shuffle(facts)
    deduped_facts: List[Dict[str, Any]] = []
    seen_fact_keys: Set[Tuple[Any, str, str]] = set()
    for f in facts:
        fkey = (f["chunk_id"], f["title"], f["stem"])
        if fkey in seen_fact_keys:
            stats["extract_skip_duplicate_fact"] += 1
            continue
        seen_fact_keys.add(fkey)
        deduped_facts.append(f)
    facts = deduped_facts

    candidates: List[Dict[str, Any]] = []
    seen_title_pairs: Set[Tuple[str, str]] = set()
    used_count: Counter = Counter()

    def _try_pair(fa: Dict[str, Any], fb: Dict[str, Any], source_tag: str) -> bool:
        ka = (fa["chunk_id"], fa["question"])
        kb = (fb["chunk_id"], fb["question"])
        if used_count[ka] >= max_pairs_per_q1 or used_count[kb] >= max_pairs_per_q1:
            return False

        tpair = tuple(sorted((fa["title"], fb["title"])))
        if tpair in seen_title_pairs:
            return False

        cmp_res = _are_values_clearly_distinct(fa["unit_group"], fa["sort_value"], fb["sort_value"])
        if cmp_res is None:
            stats["skip_value_tie_or_ambiguous"] += 1
            return False

        ok_ex, ex_reason = check_comparison_exclusion(fa, fb)
        if not ok_ex:
            stats[f"skip_{ex_reason}"] += 1
            return False

        # 表示順 (first, second) と比較極性 (smaller/larger) を均等ランダム化
        if rng.random() < 0.5:
            first, second = fa, fb
        else:
            first, second = fb, fa

        direction = rng.choice(("smaller", "larger"))
        cmp_first_second = _are_values_clearly_distinct(
            first["unit_group"], first["sort_value"], second["sort_value"]
        )
        assert cmp_first_second is not None
        if direction == "smaller":
            winner = first if cmp_first_second < 0 else second
        else:
            winner = first if cmp_first_second > 0 else second

        comp_q = build_comparison_question(first, second, direction)
        if not comp_q:
            stats["skip_question_template_ng"] += 1
            return False

        seen_title_pairs.add(tpair)
        used_count[ka] += 1
        used_count[kb] += 1

        candidates.append({
            "multihop_question": comp_q,
            "final_answer": winner["title"],
            "synthesis_source": source_tag,
            "primary_chunk_id": winner["chunk_id"],
            "supporting_chunk_ids": [first["chunk_id"], second["chunk_id"]],
            "hop1": {
                "title": first["title"],
                "chunk_id": first["chunk_id"],
                "question": first["question"],
                "evidence": first["evidence"],
                "text": first["text"],
                "answer": first["answer"],
            },
            "hop2": {
                "title": second["title"],
                "chunk_id": second["chunk_id"],
                "question": second["question"],
                "evidence": second["evidence"],
                "text": second["text"],
                "answer": second["answer"],
            },
            "comparison_meta": {
                "unit_group": first["unit_group"],
                "direction": direction,
                "same_predicate": (first["stem"] == second["stem"] and first["pred_form"] == second["pred_form"]),
                "val1": first["answer"],
                "val2": second["answer"],
            },
        })
        stats[f"synthesized_{source_tag}"] += 1
        return True

    # Tier 1: 同単位 × 同述語グループ内ペアリング
    same_pred_buckets: Dict[Tuple[str, str, str], List[Dict[str, Any]]] = defaultdict(list)
    for f in facts:
        same_pred_buckets[(f["unit_group"], f["pred_form"], f["stem"])].append(f)

    bucket_keys = list(same_pred_buckets.keys())
    rng.shuffle(bucket_keys)
    for bkey in bucket_keys:
        if len(candidates) >= max_candidates:
            break
        items = same_pred_buckets[bkey]
        if len(items) < 2:
            continue
        for i in range(len(items)):
            if len(candidates) >= max_candidates:
                break
            ka = (items[i]["chunk_id"], items[i]["question"])
            if used_count[ka] >= max_pairs_per_q1:
                continue
            for j in range(i + 1, min(i + 1 + max_pairs_per_q1 * 4, len(items))):
                if len(candidates) >= max_candidates:
                    break
                if _try_pair(items[i], items[j], "comparison_same_pred"):
                    if used_count[ka] >= max_pairs_per_q1:
                        break

    # Tier 2: DATE 異述語クロスイベントペア（上限までの補助）
    if enable_cross_predicate_date and len(candidates) < max_candidates:
        date_facts = [f for f in facts if f["unit_group"] == "DATE"]
        rng.shuffle(date_facts)
        n_d = len(date_facts)
        for i in range(n_d):
            if len(candidates) >= max_candidates:
                break
            fa = date_facts[i]
            ka = (fa["chunk_id"], fa["question"])
            if used_count[ka] >= max_pairs_per_q1:
                continue
            # 前方ウィンドウから別述語候補を探索
            for offset in range(1, min(40, n_d - i)):
                fb = date_facts[i + offset]
                if fa["stem"] == fb["stem"] and fa["pred_form"] == fb["pred_form"]:
                    continue
                y1, y2 = fa["sort_value"][0], fb["sort_value"][0]
                if not (1 <= abs(y1 - y2) <= 50):
                    stats["skip_cross_date_year_gap"] += 1
                    continue
                if _try_pair(fa, fb, "comparison_cross_date"):
                    if used_count[ka] >= max_pairs_per_q1 or len(candidates) >= max_candidates:
                        break

    stats["total_candidates"] = len(candidates)
    return candidates, stats


# ==============================================================================
# セルフテスト
# ==============================================================================

def run_self_test() -> None:
    print("=================================================================")
    print(" 🧪 【セルフテスト開始】 Step 3B: 比較型マルチホップ QA 生成")
    print("=================================================================")

    mock_q1 = [
        {
            "chunk_id": 101,
            "title": "『鉄腕アトム』",
            "text": "『鉄腕アトム』は1963年に放送が開始された日本のテレビアニメ作品である。",
            "evidence": "『鉄腕アトム』は1963年に放送が開始された日本のテレビアニメ作品である。",
            "question": "『鉄腕アトム』はいつ放送が開始されましたか？",
            "answer": "1963年",
        },
        {
            "chunk_id": 102,
            "title": "サザエさん",
            "text": "『サザエさん』は1969年にテレビアニメの放送が開始された国民的作品である。",
            "evidence": "『サザエさん』は1969年にテレビアニメの放送が開始された国民的作品である。",
            "question": "サザエさんはいつ放送が開始されましたか？",
            "answer": "1969年",
        },
        {
            "chunk_id": 103,
            "title": "ドラえもん",
            "text": "『ドラえもん』は1970年に小学館の学年誌で連載が始まった漫画である。",
            "evidence": "『ドラえもん』は1970年に小学館の学年誌で連載が始まった漫画である。",
            "question": "ドラえもんは何年に連載が始まりましたか？",
            "answer": "1970年",
        },
        {
            "chunk_id": 201,
            "title": "富士山",
            "text": "富士山の標高は3776mであり、日本最高峰の山である。",
            "evidence": "富士山の標高は3776mであり、日本最高峰の山である。",
            "question": "富士山の標高は何メートルですか？",
            "answer": "3776m",
        },
        {
            "chunk_id": 202,
            "title": "エベレスト",
            "text": "エベレストの標高は8848mであり、世界で最も高い山である。",
            "evidence": "エベレストの標高は8848mであり、世界で最も高い山である。",
            "question": "エベレストの標高は何mですか？",
            "answer": "8.848km",
        },
    ]

    cands, st = synthesize_comparison_candidates(mock_q1, max_pairs_per_q1=2, seed=42)
    assert len(cands) >= 2, f"Expected >=2 comparison candidates, got {len(cands)}: {st}"

    # 標高比較が単位換算(km -> m)含め正しく勝者判定されているか検証
    mt_pair = [c for c in cands if {"富士山", "エベレスト"} == {c["hop1"]["title"], c["hop2"]["title"]}]
    assert len(mt_pair) == 1, f"Expected mountain comparison pair, got {mt_pair}"
    mt = mt_pair[0]
    expected_mt = "エベレスト" if mt["comparison_meta"]["direction"] == "larger" else "富士山"
    expected_cid = 202 if expected_mt == "エベレスト" else 201
    assert mt["final_answer"] == expected_mt and mt["primary_chunk_id"] == expected_cid, mt

    # 同年だが異なる月の明確比較 & 年のみ曖昧タイの除外検証
    assert _are_values_clearly_distinct("DATE", (1990, 0, 0), (1990, 5, 0)) is None
    assert _are_values_clearly_distinct("DATE", (1990, 3, 0), (1990, 5, 0)) == -1

    # 相互リーク排除検証
    ok_leak, reason_leak = check_comparison_exclusion(
        {"title": "富士", "chunk_id": 1, "text": "富士山の隣はAである。", "answer": "1960年", "unit_group": "DATE"},
        {"title": "富士山", "chunk_id": 2, "text": "富士山は高い。", "answer": "1970年", "unit_group": "DATE"},
    )
    assert ok_leak is False and reason_leak == "OVERLAPPING_TITLES"

    # 万・億スケール・約表記の安全差・時間/重量単位パース検証
    p_man = parse_comparable_value("約100万人")
    p_close = parse_comparable_value("102万人")
    p_far = parse_comparable_value("500万人")
    assert p_man is not None and p_man[0] == "NUM:PEOPLE" and p_man[1][0] == 1_000_000.0
    assert _are_values_clearly_distinct("NUM:PEOPLE", p_man[1], p_close[1]) is None
    assert _are_values_clearly_distinct("NUM:PEOPLE", p_man[1], p_far[1]) == -1

    p_oku = parse_comparable_value("1億2000万円")
    p_man_yen = parse_comparable_value("8000万円")
    assert p_oku is not None and p_man_yen is not None and p_oku[1][0] > p_man_yen[1][0]
    assert parse_comparable_value("2トン")[1][0] > parse_comparable_value("500kg")[1][0]

    # 所有格「の」＋内包「が」で二重「が」を発生させない検証
    f_no, _ = extract_comparable_fact({
        "chunk_id": 301,
        "title": "作品A",
        "text": "作品Aの第1作が公開されたのは2001年である。",
        "evidence": "作品Aの第1作が公開されたのは2001年である。",
        "question": "作品Aの第1作が公開されたのはいつですか？",
        "answer": "2001年",
    })
    f_ga, _ = extract_comparable_fact({
        "chunk_id": 302,
        "title": "施設B",
        "text": "施設Bは2010年に開館した。",
        "evidence": "施設Bは2010年に開館した。",
        "question": "施設Bはいつ開館しましたか？",
        "answer": "2010年",
    })
    assert f_no is not None and f_ga is not None
    q_cross = build_comparison_question(f_no, f_ga, "smaller")
    assert q_cross is not None and "作品Aの第1作が公開された時期" in q_cross and "作品Aが第1作が" not in q_cross, q_cross

    # 主語修飾語誤切り落とし防止 / 階vs階建て分離 / 地下極性除外 / 重複事実整理テスト
    _, r_shodai = extract_comparable_fact({
        "chunk_id": 401, "title": "手塚治虫",
        "text": "初代手塚治虫は1960年に受賞した。", "evidence": "初代手塚治虫は1960年に受賞した。",
        "question": "初代手塚治虫はいつ受賞しましたか？", "answer": "1960年",
    })
    assert r_shodai == "NOT_TITLE_SUBJECT", f"Expected NOT_TITLE_SUBJECT, got {r_shodai}"
    f_anime, r_anime = extract_comparable_fact({
        "chunk_id": 402, "title": "鉄腕アトム",
        "text": "テレビアニメ『鉄腕アトム』は1963年に開始した。", "evidence": "テレビアニメ『鉄腕アトム』は1963年に開始した。",
        "question": "テレビアニメ『鉄腕アトム』はいつ開始しましたか？", "answer": "1963年",
    })
    assert f_anime is not None and r_anime == "OK"

    assert parse_comparable_value("3階")[0] == "NUM:FLOOR_POS"
    assert parse_comparable_value("3階建て")[0] == "NUM:FLOOR_COUNT"
    _, r_chika = extract_comparable_fact({
        "chunk_id": 403, "title": "渋谷駅",
        "text": "渋谷駅の地下ホームは地下3階にある。", "evidence": "渋谷駅の地下ホームは地下3階にある。",
        "question": "渋谷駅の地下ホームは何階ですか？", "answer": "3階",
    })
    assert r_chika == "POLARITY_INVERTED_STEM", f"Expected POLARITY_INVERTED_STEM, got {r_chika}"

    _, st_dup = synthesize_comparison_candidates([
        {
            "chunk_id": 501, "title": "作品X", "text": "作品Xは2001年と2002年に受賞した。",
            "evidence": "作品Xは2001年に受賞した。", "question": "作品Xはいつ受賞しましたか？", "answer": "2001年",
        },
        {
            "chunk_id": 501, "title": "作品X", "text": "作品Xは2001年と2002年に受賞した。",
            "evidence": "作品Xは2002年に受賞した。", "question": "作品Xはいつ受賞しましたか？", "answer": "2002年",
        },
    ])
    assert st_dup["extract_skip_duplicate_fact"] >= 1, st_dup

    print(f"[PASS] 比較型候補合成: {len(cands)} 件 ({dict(st)})")
    print(f"[PASS] 山標高(m vs km換算)勝者・primary_chunk_id 整合: {mt['multihop_question']} -> {mt['final_answer']} (cid={mt['primary_chunk_id']})")
    print(f"[PASS] 二重「が」防止・万/億/重量パース検証: {q_cross}")
    print("=================================================================")
    print(" 🎉 Step 3B セルフテスト全合格！")
    print("=================================================================")


# ==============================================================================
# メイン処理
# ==============================================================================

def main():
    parser = argparse.ArgumentParser(description="Step 3B: Synthesize Comparison Multi-Hop QA from Gold Q1")
    parser.add_argument("--q1_jsonl", "--input_jsonl", dest="q1_jsonl", type=str, default=None, help="Gold Q1 出力 (single_hop_gold_qa.jsonl)")
    parser.add_argument("--output_dir", type=str, default="comparison_gold_qa_out", help="出力ディレクトリ")
    parser.add_argument("--max_pairs_per_q1", type=int, default=3, help="1つのQ1あたりペア化する最大数 (デフォルト: 3)")
    parser.add_argument("--max_candidates", type=int, default=10000, help="比較型候補の上限件数")
    parser.add_argument("--disable_cross_date", action="store_true", help="日付カテゴリの異述語ペアを無効化し同述語のみにする")
    parser.add_argument("--use_reranker", action="store_true", help="Ruri v3 で比較質問に対する各ホップ関連度を記録")
    parser.add_argument("--max_question_ppl", type=float, default=None, help="質問文 Perplexity 上限 (例: 218.06)")
    parser.add_argument("--ppl_reference_jsonl", type=str, default="jemhopqa", help="PPL 基準データ ('jemhopqa' / パス / 'none')")
    parser.add_argument("--ppl_reference_percentile", type=float, default=95.0, help="PPL 基準パーセンタイル (デフォルト: 95.0)")
    parser.add_argument("--skip_ppl_filter", action="store_true", help="Perplexity フィルタをスキップ")
    parser.add_argument("--seed", type=int, default=42, help="乱数シード")
    parser.add_argument("--self_test", action="store_true", help="GPU不要のセルフテストを実行")
    args = parser.parse_args()

    if args.self_test:
        run_self_test()
        return

    q1_path = auto_find_single_hop_input(args.q1_jsonl)
    if not q1_path:
        raise FileNotFoundError("single_hop_gold_qa.jsonl が見つかりません。--q1_jsonl で指定してください。")

    os.makedirs(args.output_dir, exist_ok=True)
    q1_list = load_jsonl(q1_path)
    print(f"[*] Gold Q1 ロード完了: {len(q1_list):,} 件")

    candidates, synth_stats = synthesize_comparison_candidates(
        q1_list=q1_list,
        max_pairs_per_q1=args.max_pairs_per_q1,
        max_candidates=args.max_candidates,
        enable_cross_predicate_date=not args.disable_cross_date,
        seed=args.seed,
    )
    print(f"[*] 比較型マルチホップ候補生成完了: {len(candidates):,} 件")

    runtime_cfg = get_vllm_runtime_config()
    if args.use_reranker and candidates:
        annotate_multihop_ruri_scores(candidates, runtime_cfg=runtime_cfg)

    ppl_stats = Counter()
    ppl_threshold_used = None
    ppl_ref_meta = None
    gold_comparison = list(candidates)
    if not args.skip_ppl_filter and gold_comparison:
        gold_comparison, ppl_stats, ppl_threshold_used, ppl_ref_meta = run_question_perplexity_filter(
            gold_comparison,
            runtime_cfg=runtime_cfg,
            max_ppl=args.max_question_ppl,
            drop_top_pct=0.0,
            reference_jsonl=args.ppl_reference_jsonl,
            reference_percentile=args.ppl_reference_percentile,
            output_dir=args.output_dir,
        )

    out_path = os.path.join(args.output_dir, "comparison_gold_qa.jsonl")
    with open(out_path, "w", encoding="utf-8") as f:
        for r in gold_comparison:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    all_path = os.path.join(args.output_dir, "comparison_candidates_all.jsonl")
    with open(all_path, "w", encoding="utf-8") as f:
        for r in candidates:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    summary = {
        "q1_input": q1_path,
        "input_q1_count": len(q1_list),
        "synthesis_stats": dict(synth_stats),
        "ppl_filter_threshold": ppl_threshold_used,
        "ppl_reference_calibration": ppl_ref_meta,
        "ppl_filter_stats": dict(ppl_stats),
        "final_comparison_gold_count": len(gold_comparison),
    }
    summary_path = os.path.join(args.output_dir, "comparison_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    sync_outputs_to_drive(args.output_dir)

    print("\n=================================================================")
    print(" 🏆 比較型マルチホップ Gold QA サマリー")
    print("=================================================================")
    print(f"入力 Gold Q1              : {len(q1_list):,} 件")
    print(f"比較適格 Q1 抽出          : {synth_stats['extracted_total']:,} 件")
    print(f"合成候補合計              : {len(candidates):,} 件")
    print(f"👑 最終比較 Gold QA       : {len(gold_comparison):,} 件")
    print(f"保存先: {out_path}")
    print("=================================================================")


if __name__ == "__main__":
    main()
