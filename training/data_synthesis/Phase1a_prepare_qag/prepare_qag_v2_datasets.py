"""
prepare_qag_v2_datasets.py
================================================================================
Single-hop QAG (Qwen3.5-0.8B LoRA) 再学習用の完全自己完結・統一前処理スクリプト。
Google Colab 上で実行するだけで、許可済み3データセットの取得〜前処理〜リーク除外〜比較用分割作成までを一括実行する。

取得元 (すべて使用可能データセット一覧.pdf 準拠):
  1. JaQuAD            : GitHub SkelterLabsInc/JaQuAD (main.zip: train 30ファイル + dev 4ファイル)
  2. JSQuAD (JGLUE)    : GitHub yahoojapan/JGLUE (datasets/jsquad-v1.3/train-v1.3.json)
  3. cl-nagoya/auto-wiki-qa : Hugging Face Datasets (streaming=True)

処理内容:
  1. 全データセットを同一フォーマット {id, source, article_title, context, evidence, question, answer} に統一。
     - JSQuAD: "タイトル [SEP] 本文" プレフィックス除去 ＋ answer_start 補正 ＋ 疑問文フィルタ
     - JaQuAD: SQuAD形式 train 全量から根拠文(evidence)を機械抽出 ＋ 共通品質フィルタ
     - auto-wiki-qa: 本文文分割 ＋ answer 完全一致（複数一致時は質問 2-gram 重複）で根拠文を機械生成
  2. 本番配布チャンク分布 (median=461, p95=500, p99=667 文字) に合わせた長さフィルタ
     (デフォルト: 100 <= len(context) <= 800)。
  3. 共通評価セット (val / test: 既存 jaquad_val/test を再利用、無ければ JaQuAD dev 101記事を 50/51 で自動構築)
     との記事タイトル・本文の重複を全訓練スプリットから完全除外。
  4. パターン1比較実験用の各スプリット (1ep比較) を出力。

出力ファイル (output_dir 配下):
  [訓練データ (Pattern 1 比較用)]
  - train_jaquad_only.jsonl   : フィルタ済み JaQuAD (基準件数 N)
  - train_jsquad_only.jsonl   : フィルタ済み JSQuAD (N件サンプリング)
  - train_autowiki_only.jsonl : フィルタ済み auto-wiki-qa (N件サンプリング)
  - train_mix_matched.jsonl   : 3種均等ミックス (計 N件、多様性の純粋検証用)
  - train_mix_full.jsonl      : JaQuAD全量 + JSQuAD全量 + auto-wiki-qa上限指定件数 (増量ミックス)
  - pool_jaquad_filtered.jsonl / pool_jsquad_filtered.jsonl / pool_autowiki_filtered.jsonl
  [検証・テストデータ (リーク完全除外済み・シャッフル済み)]
  - val_jaquad.jsonl / test_jaquad.jsonl     : JaQuAD 用
  - val_jsquad.jsonl / test_jsquad.jsonl     : JSQuAD valid-v1.3 から記事単位50/50分割
  - val_autowiki.jsonl / test_autowiki.jsonl : auto-wiki-qa から記事単位で分離確保
  - val_mix.jsonl (最大1,000件均等) / test_mix.jsonl (300件均等) / test_mix_900.jsonl (900件均等)
  - dataset_prep_summary.json : 各段階の通過・除外内訳と文字長統計
================================================================================
"""

import argparse
import glob
import json
import os
import random
import re
import statistics
import urllib.request
import unicodedata
import zipfile
from collections import Counter
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

# SudachiPy (任意: 導入済み環境では本番第1層と同じ境界チェックを有効化)
try:
    from sudachipy import dictionary as sudachi_dictionary
    from sudachipy import tokenizer as sudachi_tokenizer

    _sudachi_tok = sudachi_dictionary.Dictionary().tokenizer()
    _SUDACHI_MODE = sudachi_tokenizer.Tokenizer.SplitMode.C
except Exception:
    _sudachi_tok = None
    _SUDACHI_MODE = None


JAQUAD_ZIP_URL = "https://github.com/SkelterLabsInc/JaQuAD/archive/refs/heads/main.zip"
JSQUAD_TRAIN_URL = (
    "https://raw.githubusercontent.com/yahoojapan/JGLUE/main/datasets/jsquad-v1.3/train-v1.3.json"
)
JSQUAD_VALID_URL = (
    "https://raw.githubusercontent.com/yahoojapan/JGLUE/main/datasets/jsquad-v1.3/valid-v1.3.json"
)

INTERROGATIVE_KEYWORDS = [
    "何", "誰", "いつ", "どこ", "どう", "なぜ", "どの", "どれ", "どちら", "いくら", "いくつ"
]

# generate_single_hop_gold_qa.py と統一した定数群
SIMPLIFIED_CHINESE_CHARS = set("谁为这么门话们样觉听个过吗呢吧啊让")

AMBIGUOUS_PRONOUN_PATTERNS = [
    r"^(?:この|その|あの)",
    r"(?:この|その|あの)(?:記事|文|人物|作品|出来事|都市|場所|会社|組織|国|地域|曲|映画|小説|時代|施設|美術館|博物館|寺院|神社|駅|学校|大学|大会|試合|事件|戦争|企業|バンド|アニメ|漫画|番組|制度|法律)",
    r"(?:同記事|本文中|上記の|前述の|次のうち|以下のうち)",
    r"(?:^|[、。「『\s])(?:彼は|彼女は|彼らは|それらは|これらは|この人は|その人は)",
]

EXCLUDED_TITLE_KEYWORDS = ["曖昧さ回避", "一覧", "年表"]

_JSQUAD_SEP_RE = re.compile(r"\s*\[SEP\]\s*")
_SINGLE_CHAR_OK_RE = re.compile(r"^[0-9０-９\u4e00-\u9fff]$")
_VALID_Q_END_RE = re.compile(r"(?:ですか|でしょうか|ますか|したか|だったか|のか|か)[。]?$")


def normalize_text(text: Any) -> str:
    if text is None:
        return ""
    norm = unicodedata.normalize("NFKC", str(text)).strip()
    return norm.replace("\r\n", "\n").replace("\r", "\n")


def get_clean_title(raw_title: str) -> str:
    t = normalize_text(raw_title)
    cleaned = re.sub(r"\s*[（\(].*?[）\)]$", "", t).strip()
    return cleaned or t


def normalize_for_eval(text: str) -> str:
    t = normalize_text(text)
    t = re.sub(r"\s+", "", t)
    return t.strip("。、.,「」『』")


def auto_find_file(candidates: List[str], desc: str) -> Optional[str]:
    for p in candidates:
        if p and os.path.exists(p):
            print(f"[*] 自動検出 ({desc}): {os.path.abspath(p)}")
            return os.path.abspath(p)
        if p and ("*" in p):
            matched = glob.glob(p)
            if matched:
                print(f"[*] 自動検出 ({desc}): {os.path.abspath(matched[0])}")
                return os.path.abspath(matched[0])
    return None


def download_if_needed(url: str, dest_path: str, desc: str) -> str:
    if os.path.exists(dest_path):
        print(f"[*] キャッシュ利用 ({desc}): {dest_path}")
        return dest_path
    os.makedirs(os.path.dirname(os.path.abspath(dest_path)), exist_ok=True)
    print(f"[*] ダウンロード中 ({desc}): {url}")
    urllib.request.urlretrieve(url, dest_path)
    return dest_path


def split_sentences_with_spans(text: str) -> List[Tuple[int, int, str]]:
    """
    括弧（「...」『...』（...）(...)）のネストを考慮して本文を文単位に分割し、
    元の文字列中の (start, end, sentence_str) を返す。
    """
    if not text:
        return []
    spans: List[Tuple[int, int, str]] = []
    n = len(text)
    start = 0
    depth_jp = 0
    depth_par = 0

    for i, ch in enumerate(text):
        if ch in ("「", "『"):
            depth_jp += 1
        elif ch in ("」", "』"):
            if depth_jp > 0:
                depth_jp -= 1
        elif ch in ("（", "("):
            depth_par += 1
        elif ch in ("）", ")"):
            if depth_par > 0:
                depth_par -= 1
        elif ch in ("。", "\n") and depth_jp == 0 and depth_par == 0:
            raw_seg = text[start : i + 1]
            l_strip = len(raw_seg) - len(raw_seg.lstrip())
            r_strip = len(raw_seg) - len(raw_seg.rstrip())
            s_idx = start + l_strip
            e_idx = (i + 1) - r_strip
            if e_idx > s_idx:
                spans.append((s_idx, e_idx, text[s_idx:e_idx]))
            start = i + 1

    if start < n:
        raw_seg = text[start:n]
        l_strip = len(raw_seg) - len(raw_seg.lstrip())
        r_strip = len(raw_seg) - len(raw_seg.rstrip())
        s_idx = start + l_strip
        e_idx = n - r_strip
        if e_idx > s_idx:
            spans.append((s_idx, e_idx, text[s_idx:e_idx]))

    return spans


def char_bigram_set(text: str) -> Set[str]:
    cleaned = re.sub(r"[\s、。「」『』（）\(\)\?？!！・]", "", text)
    if len(cleaned) < 2:
        return set(cleaned)
    return {cleaned[i : i + 2] for i in range(len(cleaned) - 1)}


def pick_evidence_by_answer_offset(
    raw_context: str, answer_text: str, answer_start: int
) -> Optional[str]:
    """SQuAD形式 (JaQuAD / JSQuAD) の answer_start を使って根拠文 (1文) を機械的に切り出す。"""
    if answer_start < 0 or answer_start >= len(raw_context):
        return None
    spans = split_sentences_with_spans(raw_context)
    for s_idx, e_idx, sent in spans:
        if s_idx <= answer_start < e_idx and answer_text in sent:
            return sent
    for s_idx, e_idx, sent in spans:
        if s_idx <= answer_start < e_idx:
            return sent if answer_text in sent else None
    return None


def pick_evidence_by_answer_match(
    context: str,
    question: str,
    answer: str,
    multi_match_policy: str = "best_overlap",
) -> Tuple[Optional[str], str]:
    """
    auto-wiki-qa 用: 本文の文分割結果から answer を含む文を探し、根拠文を機械生成する。
    Returns: (evidence_or_None, status_tag)
      status_tag: 'unique_match' | 'disambiguated_match' | 'ambiguous_drop' | 'no_match'
    """
    if not answer or answer not in context:
        return None, "no_match"
    spans = split_sentences_with_spans(context)
    candidates = [sent for _, _, sent in spans if answer in sent]
    if not candidates:
        return None, "no_match"
    if len(candidates) == 1:
        return candidates[0], "unique_match"
    if multi_match_policy == "drop":
        return None, "ambiguous_drop"

    q_bigrams = char_bigram_set(question)
    if not q_bigrams:
        return None, "ambiguous_drop"
    scored: List[Tuple[int, str]] = [
        (len(q_bigrams & char_bigram_set(cand)), cand) for cand in candidates
    ]
    scored.sort(key=lambda x: x[0], reverse=True)
    if scored[0][0] <= 0 or (len(scored) >= 2 and scored[0][0] == scored[1][0]):
        return None, "ambiguous_drop"
    return scored[0][1], "disambiguated_match"


def is_valid_interrogative(q: str) -> bool:
    if not (8 <= len(q) <= 120):
        return False
    if q.endswith(("?", "？")):
        return True
    if _VALID_Q_END_RE.search(q) and any(kw in q for kw in INTERROGATIVE_KEYWORDS):
        return True
    return False


def normalize_interrogative_ending(q: str) -> str:
    """正当な疑問文で末尾が「か。」「ですか」等になっている場合、機械的に「?」へ揃える。"""
    if not q or q.endswith(("?", "？")):
        return q
    return re.sub(r"[。\.]+$", "", q).rstrip() + "?"


def check_answer_span_boundaries(ans: str) -> bool:
    if not ans or len(ans) > 30:
        return False
    if len(ans) == 1 and not _SINGLE_CHAR_OK_RE.match(ans):
        return False
    if ans.startswith(("、", "。", "・", "）", "」", "』")) or ans.endswith(("、", "。", "（", "「", "『")):
        return False
    if _sudachi_tok is not None:
        try:
            morphemes = _sudachi_tok.tokenize(ans, _SUDACHI_MODE)
            if morphemes:
                first_pos = morphemes[0].part_of_speech()
                last_pos = morphemes[-1].part_of_speech()
                if first_pos[0] in {"助詞", "助動詞"}:
                    return False
                if first_pos[0] == "補助記号" and morphemes[0].surface() not in {"「", "『", "（", "("}:
                    return False
                if last_pos[0] in {"助詞", "助動詞"}:
                    return False
                if last_pos[0] == "補助記号" and morphemes[-1].surface() not in {"」", "』", "）", ")", "%", "％"}:
                    return False
        except Exception:
            pass
    return True


def validate_and_build_record(
    *,
    rec_id: str,
    source: str,
    raw_title: str,
    raw_context: str,
    raw_evidence: str,
    raw_question: str,
    raw_answer: str,
    leak_titles: Set[str],
    leak_contexts: Set[str],
    min_ctx_len: int,
    max_ctx_len: int,
    stats: Counter,
    normalize_qmark: bool = True,
) -> Optional[Dict[str, Any]]:
    """全データセット共通の機械的品質フィルタ＆標準レコード化。"""
    title = get_clean_title(raw_title)
    context = normalize_text(raw_context)
    evidence = normalize_text(raw_evidence)
    question = normalize_text(raw_question)
    answer = normalize_text(raw_answer)

    if not title or any(k in title for k in EXCLUDED_TITLE_KEYWORDS):
        stats["drop_bad_title"] += 1
        return None
    if title in leak_titles or context in leak_contexts:
        stats["drop_val_test_leak"] += 1
        return None
    if not (min_ctx_len <= len(context) <= max_ctx_len):
        stats["drop_ctx_len"] += 1
        return None
    if not (evidence and len(evidence) >= 10 and evidence in context):
        stats["drop_evidence_mismatch"] += 1
        return None
    if not check_answer_span_boundaries(answer):
        stats["drop_bad_answer"] += 1
        return None
    if answer not in evidence:
        stats["drop_answer_not_in_evidence"] += 1
        return None
    if answer in question:
        stats["drop_answer_leak_in_question"] += 1
        return None
    if normalize_for_eval(answer) == normalize_for_eval(title):
        stats["drop_answer_is_title"] += 1
        return None
    if not is_valid_interrogative(question):
        stats["drop_non_interrogative_or_qlen"] += 1
        return None
    if normalize_qmark:
        question = normalize_interrogative_ending(question)
    if any(ch in SIMPLIFIED_CHINESE_CHARS for ch in (question + answer + evidence)):
        stats["drop_simplified_chinese"] += 1
        return None
    if any(re.search(pat, question) for pat in AMBIGUOUS_PRONOUN_PATTERNS):
        stats["drop_ambiguous_pronoun"] += 1
        return None

    stats["pass"] += 1
    return {
        "id": rec_id,
        "source": source,
        "article_title": title,
        "context": context,
        "evidence": evidence,
        "question": question,
        "answer": answer,
    }


def extract_squad_style_records(
    *,
    articles: Iterable[Dict[str, Any]],
    source: str,
    leak_titles: Set[str],
    leak_contexts: Set[str],
    min_ctx_len: int,
    max_ctx_len: int,
    max_per_chunk: int = 0,
    normalize_qmark: bool = True,
    apply_strict_filters: bool = True,
) -> Tuple[List[Dict[str, Any]], Counter]:
    """
    JaQuAD / JSQuAD 共通の SQuAD 形式抽出ルーチン。
    apply_strict_filters=False は dev -> val/test 構築時用 (長さ・リーク除外なし、最低限の根拠文一致のみ確認)。
    """
    stats = Counter()
    records: List[Dict[str, Any]] = []
    seen_pairs: Set[Tuple[str, str]] = set()
    chunk_counts: Counter = Counter()

    for art in articles:
        art_title = art.get("title", "")
        for para in art.get("paragraphs", []):
            raw_ctx_full = para.get("context", "")
            ctx_title = art_title
            body_ctx = raw_ctx_full
            sep_offset = 0

            # JSQuAD 特有の "タイトル [SEP] 本文" プレフィックスを分離してオフセット補正
            m = _JSQUAD_SEP_RE.search(raw_ctx_full)
            if m:
                prefix_title = raw_ctx_full[: m.start()].strip()
                if prefix_title and not ctx_title:
                    ctx_title = prefix_title
                body_ctx = raw_ctx_full[m.end() :]
                sep_offset = m.end()

            for qa in para.get("qas", []):
                stats["raw_total"] += 1
                if qa.get("is_impossible", False):
                    stats["drop_impossible"] += 1
                    continue
                answers = qa.get("answers") or []
                if not answers:
                    stats["drop_no_answer"] += 1
                    continue

                ans_obj = answers[0]
                ans_text = str(ans_obj.get("text", ""))
                ans_start = int(ans_obj.get("answer_start", -1)) - sep_offset
                if ans_start < 0:
                    stats["drop_answer_in_sep_prefix"] += 1
                    continue

                ev_raw = pick_evidence_by_answer_offset(body_ctx, ans_text, ans_start)
                if not ev_raw:
                    stats["drop_evidence_offset_fail"] += 1
                    continue

                rec_id = str(qa.get("id") or f"{source}-{stats['raw_total']}")
                if apply_strict_filters:
                    rec = validate_and_build_record(
                        rec_id=rec_id,
                        source=source,
                        raw_title=ctx_title,
                        raw_context=body_ctx,
                        raw_evidence=ev_raw,
                        raw_question=qa.get("question", ""),
                        raw_answer=ans_text,
                        leak_titles=leak_titles,
                        leak_contexts=leak_contexts,
                        min_ctx_len=min_ctx_len,
                        max_ctx_len=max_ctx_len,
                        stats=stats,
                        normalize_qmark=normalize_qmark,
                    )
                else:
                    title = get_clean_title(ctx_title)
                    context = normalize_text(body_ctx)
                    evidence = normalize_text(ev_raw)
                    question = normalize_text(qa.get("question", ""))
                    answer = normalize_text(ans_text)
                    if not (context and evidence in context and answer and answer in evidence and question):
                        stats["drop_eval_malformed"] += 1
                        continue
                    stats["pass"] += 1
                    rec = {
                        "id": rec_id,
                        "source": source,
                        "article_title": title,
                        "context": context,
                        "evidence": evidence,
                        "question": question,
                        "answer": answer,
                    }

                if rec is None:
                    continue
                if max_per_chunk > 0 and chunk_counts[rec["context"]] >= max_per_chunk:
                    stats["drop_per_chunk_cap"] += 1
                    continue
                key = (rec["context"], rec["question"])
                if key in seen_pairs:
                    stats["drop_duplicate"] += 1
                    continue
                seen_pairs.add(key)
                chunk_counts[rec["context"]] += 1
                records.append(rec)

    return records, stats


def load_jaquad_from_zip(zip_path: str) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """SkelterLabsInc/JaQuAD zip から train / dev 記事リストを読み込む。"""
    train_articles: List[Dict[str, Any]] = []
    dev_articles: List[Dict[str, Any]] = []
    with zipfile.ZipFile(zip_path, "r") as zf:
        for name in sorted(zf.namelist()):
            if not name.endswith(".json"):
                continue
            if "/data/train/" in name:
                payload = json.load(zf.open(name))
                train_articles.extend(payload.get("data", []))
            elif "/data/dev/" in name:
                payload = json.load(zf.open(name))
                dev_articles.extend(payload.get("data", []))
    return train_articles, dev_articles


def load_jsonl(path: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as fp:
        for line in fp:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def collect_leak_sets(records_list: List[List[Dict[str, Any]]]) -> Tuple[Set[str], Set[str]]:
    leak_titles: Set[str] = set()
    leak_contexts: Set[str] = set()
    for rows in records_list:
        for r in rows:
            t = get_clean_title(r.get("article_title") or r.get("title") or "")
            c = normalize_text(r.get("context") or r.get("text") or "")
            if t:
                leak_titles.add(t)
            if c:
                leak_contexts.add(c)
    return leak_titles, leak_contexts


def build_or_load_eval_splits(
    *,
    dev_articles: List[Dict[str, Any]],
    existing_val_path: Optional[str],
    existing_test_path: Optional[str],
    fresh_val_test: bool,
    seed: int,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], str]:
    """既存の jaquad_val / jaquad_test があれば再利用し、無ければ JaQuAD dev 記事を 50/51 に記事単位分割する。"""
    if not fresh_val_test and existing_val_path and existing_test_path:
        if os.path.exists(existing_val_path) and os.path.exists(existing_test_path):
            val_rows = load_jsonl(existing_val_path)
            test_rows = load_jsonl(existing_test_path)
            return val_rows, test_rows, "reused_existing"

    dev_records, _ = extract_squad_style_records(
        articles=dev_articles,
        source="jaquad_dev",
        leak_titles=set(),
        leak_contexts=set(),
        min_ctx_len=0,
        max_ctx_len=10**9,
        max_per_chunk=0,
        normalize_qmark=False,
        apply_strict_filters=False,
    )
    titles = sorted({r["article_title"] for r in dev_records})
    rng = random.Random(seed)
    rng.shuffle(titles)
    split_idx = len(titles) // 2
    val_titles = set(titles[:split_idx])
    val_rows = [r for r in dev_records if r["article_title"] in val_titles]
    test_rows = [r for r in dev_records if r["article_title"] not in val_titles]
    return val_rows, test_rows, "built_from_raw_jaquad_dev"


def process_autowiki_qa(
    dataset_name: str,
    leak_titles: Set[str],
    leak_contexts: Set[str],
    min_ctx_len: int,
    max_ctx_len: int,
    scan_limit: int,
    seed: int,
    multi_match_policy: str = "best_overlap",
    max_per_title: int = 3,
    target_pool_cap: int = 120000,
    normalize_qmark: bool = True,
) -> Tuple[List[Dict[str, Any]], Counter]:
    print(f"\n[3/3] {dataset_name} (Hugging Face) をストリーミング処理中 (scan_limit={scan_limit:,})...")
    from datasets import load_dataset

    stats = Counter()
    records: List[Dict[str, Any]] = []
    seen_pairs: Set[Tuple[str, str]] = set()
    title_counts: Counter = Counter()

    ds = load_dataset(dataset_name, split="train", streaming=True)
    ds = ds.shuffle(seed=seed, buffer_size=50000)

    for idx, row in enumerate(ds):
        if scan_limit > 0 and idx >= scan_limit:
            break
        if target_pool_cap > 0 and len(records) >= target_pool_cap:
            break

        stats["raw_scanned"] += 1
        norm_title = get_clean_title(row.get("title") or "")
        if max_per_title > 0 and title_counts[norm_title] >= max_per_title:
            stats["drop_per_title_cap"] += 1
            continue

        norm_ctx = normalize_text(row.get("text") or "")
        norm_q = normalize_text(row.get("query") or "")
        norm_ans = normalize_text(row.get("answer") or "")

        if not (min_ctx_len <= len(norm_ctx) <= max_ctx_len):
            stats["drop_ctx_len"] += 1
            continue

        ev_text, ev_tag = pick_evidence_by_answer_match(
            context=norm_ctx,
            question=norm_q,
            answer=norm_ans,
            multi_match_policy=multi_match_policy,
        )
        stats[f"ev_{ev_tag}"] += 1
        if not ev_text:
            continue

        pid = row.get("passage_id") or idx
        rec = validate_and_build_record(
            rec_id=f"autowiki-{pid}",
            source="auto_wiki_qa",
            raw_title=norm_title,
            raw_context=norm_ctx,
            raw_evidence=ev_text,
            raw_question=norm_q,
            raw_answer=norm_ans,
            leak_titles=leak_titles,
            leak_contexts=leak_contexts,
            min_ctx_len=min_ctx_len,
            max_ctx_len=max_ctx_len,
            stats=stats,
            normalize_qmark=normalize_qmark,
        )
        if rec is None:
            continue
        key = (rec["context"], rec["question"])
        if key in seen_pairs:
            stats["drop_duplicate"] += 1
            continue
        seen_pairs.add(key)
        title_counts[rec["article_title"]] += 1
        records.append(rec)

        if stats["raw_scanned"] % 50000 == 0:
            print(f"    ... scanned {stats['raw_scanned']:,} | accepted {len(records):,}")

    print(f"    -> {dataset_name} 完了: {len(records):,} / {stats['raw_scanned']:,} 件採用")
    return records, stats


def split_records_by_article_buckets(
    records: List[Dict[str, Any]],
    bucket_targets: List[Tuple[str, int]],
    rng: random.Random,
) -> Tuple[Dict[str, List[Dict[str, Any]]], List[Dict[str, Any]]]:
    """記事タイトル単位で重複ゼロになるように records を各バケットへ割り振り、残りを返す。"""
    by_title: Dict[str, List[Dict[str, Any]]] = {}
    for r in records:
        by_title.setdefault(r["article_title"], []).append(r)

    titles = sorted(by_title.keys())
    rng.shuffle(titles)

    buckets: Dict[str, List[Dict[str, Any]]] = {name: [] for name, _ in bucket_targets}
    remaining: List[Dict[str, Any]] = []
    b_idx = 0

    for t in titles:
        group = by_title[t]
        if b_idx < len(bucket_targets):
            b_name, b_cap = bucket_targets[b_idx]
            buckets[b_name].extend(group)
            if len(buckets[b_name]) >= b_cap:
                b_idx += 1
        else:
            remaining.extend(group)

    for b_name, _ in bucket_targets:
        rng.shuffle(buckets[b_name])
    rng.shuffle(remaining)
    return buckets, remaining


def split_records_half_by_article(
    records: List[Dict[str, Any]], rng: random.Random
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """記事タイトル単位で 50% / 50% (val / test) に分割する。"""
    by_title: Dict[str, List[Dict[str, Any]]] = {}
    for r in records:
        by_title.setdefault(r["article_title"], []).append(r)
    titles = sorted(by_title.keys())
    rng.shuffle(titles)
    mid = len(titles) // 2
    val_set = set(titles[:mid])
    val_rows = [r for r in records if r["article_title"] in val_set]
    test_rows = [r for r in records if r["article_title"] not in val_set]
    rng.shuffle(val_rows)
    rng.shuffle(test_rows)
    return val_rows, test_rows


def standardize_eval_row(r: Dict[str, Any], default_source: str = "jaquad") -> Dict[str, Any]:
    """val_mix / test_mix 結合用に既存レガシーレコードも含めキー形式を揃える。"""
    return {
        "id": str(r.get("id", "")),
        "source": r.get("source") or default_source,
        "article_title": r.get("article_title") or r.get("title") or "",
        "context": r.get("context") or r.get("text") or "",
        "evidence": r.get("evidence") or "",
        "question": r.get("question") or "",
        "answer": r.get("answer") or "",
    }


def build_balanced_mix(
    groups: List[Tuple[str, List[Dict[str, Any]]]],
    total_target: int,
    rng: random.Random,
) -> List[Dict[str, Any]]:
    """各データソースから均等件数を抽出し、シャッフル済みミックスを作成する。"""
    non_empty = [(src, rows) for src, rows in groups if rows]
    if not non_empty:
        return []
    k = total_target // len(non_empty)
    rem = total_target - k * len(non_empty)
    mixed: List[Dict[str, Any]] = []
    for idx, (src, rows) in enumerate(non_empty):
        take = k + (1 if idx < rem else 0)
        picked = sample_n(rows, take, rng)
        mixed.extend(standardize_eval_row(r, default_source=src) for r in picked)
    rng.shuffle(mixed)
    return mixed


def compute_length_stats(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not records:
        return {"count": 0}
    ctx_lens = sorted(len(r.get("context") or r.get("text") or "") for r in records)
    ev_lens = sorted(len(r.get("evidence") or "") for r in records)
    q_lens = sorted(len(r.get("question") or "") for r in records)
    ans_lens = sorted(len(r.get("answer") or "") for r in records)

    def summarize(arr: List[int]) -> Dict[str, Any]:
        n = len(arr)
        pct = lambda p: arr[min(n - 1, int(n * p / 100))]
        return {
            "min": arr[0],
            "p5": pct(5),
            "p25": pct(25),
            "median": pct(50),
            "p75": pct(75),
            "p95": pct(95),
            "max": arr[-1],
            "mean": round(statistics.mean(arr), 1),
        }

    return {
        "count": len(records),
        "sources": dict(Counter(r.get("source", "jaquad") for r in records)),
        "context_len": summarize(ctx_lens),
        "evidence_len": summarize(ev_lens),
        "question_len": summarize(q_lens),
        "answer_len": summarize(ans_lens),
    }


def save_jsonl(records: List[Dict[str, Any]], path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fp:
        for r in records:
            fp.write(json.dumps(r, ensure_ascii=False) + "\n")


def sample_n(records: List[Dict[str, Any]], n: int, rng: random.Random) -> List[Dict[str, Any]]:
    copy = list(records)
    rng.shuffle(copy)
    return copy[: min(n, len(copy))]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="HF/GitHub から3データセットを自動取得し Single-hop QAG 再学習用スプリットを一括構築する"
    )
    parser.add_argument("--output_dir", type=str, default="qag_v2_splits")
    parser.add_argument("--jaquad_zip", type=str, default=None, help="既存の JaQuAD-main.zip パス (未指定時は自動DL)")
    parser.add_argument("--jsquad_path", type=str, default=None, help="既存の jsquad train-v1.3.json パス (未指定時は自動DL)")
    parser.add_argument("--jsquad_valid_path", type=str, default=None, help="既存の jsquad valid-v1.3.json パス (未指定時は自動DL)")
    parser.add_argument("--jaquad_val", type=str, default=None, help="既存の jaquad_val.jsonl (任意)")
    parser.add_argument("--jaquad_test", type=str, default=None, help="既存の jaquad_test.jsonl (任意)")
    parser.add_argument("--fresh_val_test", action="store_true", help="既存 val/test を使わず JaQuAD dev から新規生成")
    parser.add_argument("--auto_wiki_qa_dataset", type=str, default="cl-nagoya/auto-wiki-qa")
    parser.add_argument("--min_ctx_len", type=int, default=100)
    parser.add_argument("--max_ctx_len", type=int, default=800)
    parser.add_argument("--target_single_size", type=int, default=None, help="未指定時は最小プール件数に自動統一")
    parser.add_argument("--auto_wiki_scan_limit", type=int, default=350000)
    parser.add_argument("--max_autowiki_in_full_mix", type=int, default=60000)
    parser.add_argument("--autowiki_val_size", type=int, default=1000)
    parser.add_argument("--autowiki_test_size", type=int, default=1000)
    parser.add_argument("--multi_match_policy", choices=["best_overlap", "drop"], default="best_overlap")
    parser.add_argument("--skip_autowiki", action="store_true", help="オフライン検証等で auto-wiki-qa をスキップ")
    parser.add_argument("--no_normalize_qmark", action="store_true", help="疑問文末尾の「？」統一を無効化")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)
    cache_dir = os.path.join(args.output_dir, "_raw_cache")
    normalize_qmark = not args.no_normalize_qmark

    # 0-A. JaQuAD zip 取得 ＆ JaQuAD 評価データ (val / test) 準備
    jaquad_zip_path = args.jaquad_zip or auto_find_file(
        [
            os.path.join(cache_dir, "JaQuAD-main.zip"),
            "JaQuAD-main.zip",
            "data/JaQuAD-main.zip",
            "/content/JaQuAD-main.zip",
            "/content/drive/MyDrive/generate_eval_data/Qwen-LoRA/data/JaQuAD-main.zip",
            r"G:\マイドライブ\llm2026-final\20261117\1. Data Generation(Qwen-LoRA)\data\JaQuAD-main.zip",
        ],
        "JaQuAD-main.zip",
    )
    if not jaquad_zip_path:
        jaquad_zip_path = download_if_needed(
            JAQUAD_ZIP_URL, os.path.join(cache_dir, "JaQuAD-main.zip"), "JaQuAD (GitHub)"
        )

    print(f"\n[*] JaQuAD zip 読み込み中: {jaquad_zip_path}")
    jaquad_train_arts, jaquad_dev_arts = load_jaquad_from_zip(jaquad_zip_path)
    print(f"    -> 記事数: train={len(jaquad_train_arts):,}, dev={len(jaquad_dev_arts):,}")

    jaquad_val_path = args.jaquad_val or auto_find_file(
        [
            "jaquad_val.jsonl",
            "data/jaquad_splits/jaquad_val.jsonl",
            "/content/jaquad_val.jsonl",
            "/content/drive/MyDrive/generate_eval_data/Qwen-LoRA/data/jaquad_splits/jaquad_val.jsonl",
            r"G:\マイドライブ\llm2026-final\20261117\1. Data Generation(Qwen-LoRA)\data\jaquad_splits\jaquad_val.jsonl",
        ],
        "既存 jaquad_val.jsonl",
    )
    jaquad_test_path = args.jaquad_test or auto_find_file(
        [
            "jaquad_test.jsonl",
            "data/jaquad_splits/jaquad_test.jsonl",
            "/content/jaquad_test.jsonl",
            "/content/drive/MyDrive/generate_eval_data/Qwen-LoRA/data/jaquad_splits/jaquad_test.jsonl",
            r"G:\マイドライブ\llm2026-final\20261117\1. Data Generation(Qwen-LoRA)\data\jaquad_splits\jaquad_test.jsonl",
        ],
        "既存 jaquad_test.jsonl",
    )

    val_jaquad, test_jaquad, eval_mode = build_or_load_eval_splits(
        dev_articles=jaquad_dev_arts,
        existing_val_path=jaquad_val_path,
        existing_test_path=jaquad_test_path,
        fresh_val_test=args.fresh_val_test,
        seed=args.seed,
    )
    save_jsonl(val_jaquad, os.path.join(args.output_dir, "val_jaquad.jsonl"))
    save_jsonl(test_jaquad, os.path.join(args.output_dir, "test_jaquad.jsonl"))

    # 0-B. JSQuAD valid-v1.3 取得 ＆ val_jsquad / test_jsquad 構築 (JaQuAD 評価と記事重複除外)
    jsquad_valid_file = args.jsquad_valid_path or download_if_needed(
        JSQUAD_VALID_URL, os.path.join(cache_dir, "jsquad_valid-v1.3.json"), "JSQuAD valid (JGLUE GitHub)"
    )
    print(f"\n[*] JSQuAD valid を処理中: {jsquad_valid_file}")
    with open(jsquad_valid_file, "r", encoding="utf-8") as fp:
        jsquad_valid_payload = json.load(fp)
    jq_eval_titles, jq_eval_contexts = collect_leak_sets([val_jaquad, test_jaquad])
    jsquad_valid_filtered, jsquad_valid_stats = extract_squad_style_records(
        articles=jsquad_valid_payload.get("data", []),
        source="jsquad",
        leak_titles=jq_eval_titles,
        leak_contexts=jq_eval_contexts,
        min_ctx_len=args.min_ctx_len,
        max_ctx_len=args.max_ctx_len,
        max_per_chunk=2,
        normalize_qmark=normalize_qmark,
        apply_strict_filters=True,
    )
    val_jsquad, test_jsquad = split_records_half_by_article(jsquad_valid_filtered, rng)
    save_jsonl(val_jsquad, os.path.join(args.output_dir, "val_jsquad.jsonl"))
    save_jsonl(test_jsquad, os.path.join(args.output_dir, "test_jsquad.jsonl"))
    print(
        f"    -> JSQuAD eval 分割完了: val_jsquad={len(val_jsquad):,}, test_jsquad={len(test_jsquad):,} "
        f"(valid全 {jsquad_valid_stats['raw_total']:,} 件中)"
    )

    # 先に全 eval タイトル・本文を集約して auto-wiki-qa のリークを防止
    base_eval_titles, base_eval_contexts = collect_leak_sets(
        [val_jaquad, test_jaquad, val_jsquad, test_jsquad]
    )

    # 3. cl-nagoya/auto-wiki-qa を先にストリーミング取得し、記事単位で val / test / train に完全分離
    val_autowiki: List[Dict[str, Any]] = []
    test_autowiki: List[Dict[str, Any]] = []
    if args.skip_autowiki:
        autowiki_pool, autowiki_stats = [], Counter({"skipped": 1})
    else:
        raw_autowiki_pool, autowiki_stats = process_autowiki_qa(
            dataset_name=args.auto_wiki_qa_dataset,
            leak_titles=base_eval_titles,
            leak_contexts=base_eval_contexts,
            min_ctx_len=args.min_ctx_len,
            max_ctx_len=args.max_ctx_len,
            scan_limit=args.auto_wiki_scan_limit,
            seed=args.seed,
            multi_match_policy=args.multi_match_policy,
            target_pool_cap=120000 + args.autowiki_val_size + args.autowiki_test_size,
            normalize_qmark=normalize_qmark,
        )
        aw_buckets, autowiki_pool = split_records_by_article_buckets(
            raw_autowiki_pool,
            [("val", args.autowiki_val_size), ("test", args.autowiki_test_size)],
            rng,
        )
        val_autowiki = aw_buckets["val"]
        test_autowiki = aw_buckets["test"]
        save_jsonl(val_autowiki, os.path.join(args.output_dir, "val_autowiki.jsonl"))
        save_jsonl(test_autowiki, os.path.join(args.output_dir, "test_autowiki.jsonl"))
        print(
            f"    -> auto-wiki-qa 記事分離完了: train={len(autowiki_pool):,}, "
            f"val={len(val_autowiki):,}, test={len(test_autowiki):,}"
        )

    # 全6評価セット (JaQuAD / JSQuAD / auto-wiki-qa の val & test) のタイトル・本文を全訓練プールから除外
    all_eval_lists = [val_jaquad, test_jaquad, val_jsquad, test_jsquad, val_autowiki, test_autowiki]
    leak_titles, leak_contexts = collect_leak_sets(all_eval_lists)
    if autowiki_pool:
        aw_eval_titles, aw_eval_contexts = collect_leak_sets([val_autowiki, test_autowiki])
        autowiki_pool = [
            r for r in autowiki_pool
            if r["article_title"] not in aw_eval_titles and r["context"] not in aw_eval_contexts
        ]
    print(
        f"\n[*] 全評価データ統合リークガード: excluded_titles={len(leak_titles):,}, "
        f"excluded_contexts={len(leak_contexts):,}"
    )

    # ミックス Val / Test 構築 (train_final_full_qag_model.py の max_val_samples=1000 / max_test_samples=300 に最適化)
    val_mix = build_balanced_mix(
        [("jaquad", val_jaquad), ("jsquad", val_jsquad), ("auto_wiki_qa", val_autowiki)],
        total_target=min(1000, sum(len(x) for x in [val_jaquad, val_jsquad, val_autowiki])),
        rng=rng,
    )
    test_mix = build_balanced_mix(
        [("jaquad", test_jaquad), ("jsquad", test_jsquad), ("auto_wiki_qa", test_autowiki)],
        total_target=300,
        rng=rng,
    )
    test_mix_900 = build_balanced_mix(
        [("jaquad", test_jaquad), ("jsquad", test_jsquad), ("auto_wiki_qa", test_autowiki)],
        total_target=900,
        rng=rng,
    )
    save_jsonl(val_mix, os.path.join(args.output_dir, "val_mix.jsonl"))
    save_jsonl(test_mix, os.path.join(args.output_dir, "test_mix.jsonl"))
    save_jsonl(test_mix_900, os.path.join(args.output_dir, "test_mix_900.jsonl"))

    # 1. JaQuAD (raw train から構築)
    print("\n[1/3] JaQuAD (raw train) を処理中...")
    jaquad_pool, jaquad_stats = extract_squad_style_records(
        articles=jaquad_train_arts,
        source="jaquad",
        leak_titles=leak_titles,
        leak_contexts=leak_contexts,
        min_ctx_len=args.min_ctx_len,
        max_ctx_len=args.max_ctx_len,
        max_per_chunk=0,
        normalize_qmark=normalize_qmark,
        apply_strict_filters=True,
    )
    print(f"    -> JaQuAD 完了: {len(jaquad_pool):,} / {jaquad_stats['raw_total']:,} 件採用")

    # 2. JSQuAD (raw JSON から構築)
    jsquad_file = args.jsquad_path or download_if_needed(
        JSQUAD_TRAIN_URL, os.path.join(cache_dir, "jsquad_train-v1.3.json"), "JSQuAD train (JGLUE GitHub)"
    )
    print(f"\n[2/3] JSQuAD train を処理中: {jsquad_file}")
    with open(jsquad_file, "r", encoding="utf-8") as fp:
        jsquad_payload = json.load(fp)
    jsquad_pool, jsquad_stats = extract_squad_style_records(
        articles=jsquad_payload.get("data", []),
        source="jsquad",
        leak_titles=leak_titles,
        leak_contexts=leak_contexts,
        min_ctx_len=args.min_ctx_len,
        max_ctx_len=args.max_ctx_len,
        max_per_chunk=2,
        normalize_qmark=normalize_qmark,
        apply_strict_filters=True,
    )
    print(f"    -> JSQuAD 完了: {len(jsquad_pool):,} / {jsquad_stats['raw_total']:,} 件採用")

    # 基準件数 N の決定
    base_n = args.target_single_size or len(jaquad_pool)
    if jsquad_pool:
        base_n = min(base_n, len(jsquad_pool))
    if autowiki_pool:
        base_n = min(base_n, len(autowiki_pool))

    print(f"\n[*] 単体比較用 基準件数 N = {base_n:,} 件")

    train_jaquad = sample_n(jaquad_pool, base_n, rng)
    train_jsquad = sample_n(jsquad_pool, base_n, rng)
    save_jsonl(jaquad_pool, os.path.join(args.output_dir, "pool_jaquad_filtered.jsonl"))
    save_jsonl(jsquad_pool, os.path.join(args.output_dir, "pool_jsquad_filtered.jsonl"))
    save_jsonl(train_jaquad, os.path.join(args.output_dir, "train_jaquad_only.jsonl"))
    save_jsonl(train_jsquad, os.path.join(args.output_dir, "train_jsquad_only.jsonl"))

    outputs_meta: Dict[str, Any] = {
        "train_jaquad_only": compute_length_stats(train_jaquad),
        "train_jsquad_only": compute_length_stats(train_jsquad),
    }

    if autowiki_pool:
        train_autowiki = sample_n(autowiki_pool, base_n, rng)
        save_jsonl(autowiki_pool, os.path.join(args.output_dir, "pool_autowiki_filtered.jsonl"))
        save_jsonl(train_autowiki, os.path.join(args.output_dir, "train_autowiki_only.jsonl"))
        outputs_meta["train_autowiki_only"] = compute_length_stats(train_autowiki)

        k3 = base_n // 3
        rem = base_n - (k3 * 3)
        mix_matched = (
            sample_n(jaquad_pool, k3 + (1 if rem > 0 else 0), rng)
            + sample_n(jsquad_pool, k3 + (1 if rem > 1 else 0), rng)
            + sample_n(autowiki_pool, k3, rng)
        )
        rng.shuffle(mix_matched)
        save_jsonl(mix_matched, os.path.join(args.output_dir, "train_mix_matched.jsonl"))
        outputs_meta["train_mix_matched"] = compute_length_stats(mix_matched)

        mix_full = (
            list(jaquad_pool)
            + list(jsquad_pool)
            + sample_n(autowiki_pool, args.max_autowiki_in_full_mix, rng)
        )
        rng.shuffle(mix_full)
        save_jsonl(mix_full, os.path.join(args.output_dir, "train_mix_full.jsonl"))
        outputs_meta["train_mix_full"] = compute_length_stats(mix_full)
    else:
        k2 = base_n // 2
        mix_matched = sample_n(jaquad_pool, k2, rng) + sample_n(jsquad_pool, base_n - k2, rng)
        rng.shuffle(mix_matched)
        save_jsonl(mix_matched, os.path.join(args.output_dir, "train_mix_matched_jj.jsonl"))
        outputs_meta["train_mix_matched_jj"] = compute_length_stats(mix_matched)

    eval_meta: Dict[str, Any] = {
        "val_jaquad": compute_length_stats(val_jaquad),
        "test_jaquad": compute_length_stats(test_jaquad),
        "val_jsquad": compute_length_stats(val_jsquad),
        "test_jsquad": compute_length_stats(test_jsquad),
        "val_mix": compute_length_stats(val_mix),
        "test_mix": compute_length_stats(test_mix),
        "test_mix_900": compute_length_stats(test_mix_900),
    }
    if val_autowiki:
        eval_meta["val_autowiki"] = compute_length_stats(val_autowiki)
        eval_meta["test_autowiki"] = compute_length_stats(test_autowiki)

    summary = {
        "config": vars(args),
        "eval_mode": eval_mode,
        "filter_stats": {
            "jaquad": dict(jaquad_stats),
            "jsquad": dict(jsquad_stats),
            "jsquad_valid": dict(jsquad_valid_stats),
            "auto_wiki_qa": dict(autowiki_stats),
        },
        "pool_counts": {
            "jaquad_filtered": len(jaquad_pool),
            "jsquad_filtered": len(jsquad_pool),
            "autowiki_filtered": len(autowiki_pool),
        },
        "outputs": outputs_meta,
        "eval_outputs": eval_meta,
    }
    summary_path = os.path.join(args.output_dir, "dataset_prep_summary.json")
    with open(summary_path, "w", encoding="utf-8") as fp:
        json.dump(summary, fp, ensure_ascii=False, indent=2)

    print("\n=================================================================")
    print(" ✅ Single-hop QAG v2 データセット構築完了")
    print(" [Train Splits]")
    for name, meta in outputs_meta.items():
        clen = meta["context_len"]
        print(
            f"  - {name:22s}: {meta['count']:>7,} 件 | ctx文字長 median={clen['median']} (p5={clen['p5']}, p95={clen['p95']})"
        )
    print(f" [Val / Test Splits ({eval_mode})]")
    for name, meta in eval_meta.items():
        print(f"  - {name:22s}: {meta['count']:>7,} 件 | 内訳={meta.get('sources')}")
    print(f"  - サマリー保存先: {summary_path}")
    print("=================================================================")


if __name__ == "__main__":
    main()
