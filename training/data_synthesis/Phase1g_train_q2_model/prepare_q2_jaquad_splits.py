"""
prepare_q2_jaquad_splits.py
既存の jaquad_splits (train_full / val / test) から、
Step 4（マルチホップ結合）で連体修飾句を代入しやすい「指定語（target_word）」を厳格な5条件で選定し、
指定語付きシングルホップQA生成モデル（Q2-qwen）学習用のデータセットを構築するスクリプト。

【指定語（target_word）選定の5大条件】
1. 品詞・具体性: 具体的な固有名詞・実体名・複合名詞のみ（一般名詞・抽象語・単独数値・日付・役職尾辞を除外）。
2. 直後の助詞境界: 質問文中で直後に格助詞・係助詞（によって/において/における/から/より/の/が/は/で/に/を/へ）が接続し、
   鉤括弧（『...』、「...」）や中黒（・）結合名詞の途中で切断しない独立した語。
   （また「XのY」のY側となる一般的な従属名詞を除外し、主題となる実体名Xを厳選）
3. 位置・優先度:
   - Tier 1: 『作品名』等の鉤括弧付き固有名詞、または記事タイトル完全一致
   - Tier 2: 記事タイトルの主要固有部分（・区切り語や人物姓など）
   - Tier 3: 3文字以上の固有・複合名詞（根拠文内でも単語境界が独立しているもの）
   同Tier内では主要助詞接続・文頭（主語スロット）出現を最優先。
4. 根拠文との完全一致: 質問文中に1回だけ出現し、かつ抜き出す根拠文（evidence）にも一字一句そのまま存在する。
5. 答えとの非重複: Q2の答え（answer）と指定語が重複・包含関係にない。
"""

import os
import re
import json
import random
from typing import List, Dict, Any, Optional, Set, Tuple

SEED = 42
INPUT_DIR = "jaquad_splits"
OUTPUT_DIR = "jaquad_q2_splits"

Q2_SYSTEM_PROMPT = """あなたはWikipediaの記事から、指定された語句（指定語）を質問文に含めた高品質な質問応答（QA）を作成するAIです。
記事タイトル・指定語・本文に書かれている事実のみに基づき、以下の3つの絶対ルールを守って根拠文・質問・答えを抽出してください。

【制約ルール】
1. 根拠文の抜き出し（一語一句そのままコピー）:
   - 本文の中から、必ず「指定語」が含まれ、かつ具体的な事実（人物・年代・出来事・数値・名称など）が書かれた文をそのまま丸ごとコピーしてください。
   - 要約したり、言葉を変えたり、途中で切ったりしてはいけません。本文の文字列と完全に一致させてください。
2. 質問の作成（指定語の必須使用）:
   - 抽出した根拠文に基づき、「指定語」をそのまま質問文の中に含めて、指定語とは別の事実を問う自然な日本語の疑問文（末尾は必ず「？」）を作成してください。
3. 答えの抜粋:
   - 根拠文の中から、答えとなる語句のみをそのまま抜き出してください。質問文の中や指定語に答えを含めてはいけません。"""


# ==============================================================================
# 指定語（target_word）抽出ルール定義
# ==============================================================================

STOP_WORDS = {
    # 抽象名詞・形式名詞・指示語・疑問詞
    "こと", "もの", "ため", "これ", "それ", "あれ", "どれ", "どこ", "いつ", "だれ", "誰", "何",
    "ここ", "そこ", "あそこ", "こちら", "そちら", "あちら", "自分", "自身", "自体", "自ら",
    "場合", "とき", "時", "際", "うち", "ほか", "他", "その他", "すべて", "全て", "一部", "一つ",
    "多く", "大多数", "過半数", "大半", "全体", "全部", "両方", "双方", "一方", "他方", "同時",
    "結果", "理由", "原因", "目的", "影響", "効果", "特徴", "性質", "意味", "内容", "状態", "状況",
    "方法", "手段", "方式", "制度", "体制", "構造", "仕組み", "関係", "関連", "違い", "差",
    "問題", "課題", "事件", "事故", "出来事", "現象", "動き", "活動", "運動", "働き", "役割",
    "名前", "名称", "呼称", "通称", "別名", "愛称", "由来", "起源", "始まり", "終わり", "きっかけ",
    "人物", "人間", "人々", "男性", "女性", "男女", "子供", "子ども", "大人", "若者", "老人",
    "家族", "両親", "父親", "母親", "兄弟", "姉妹", "息子", "娘", "妻", "夫", "友人", "知人",
    "国民", "市民", "住民", "県民", "都民", "道民", "府民", "庶民", "民衆", "大衆", "世間",
    "政府", "国家", "国", "地域", "地方", "地区", "場所", "土地", "現地", "現場", "周辺", "付近",
    "世界", "日本", "国内", "海外", "外国", "全国", "全世界", "国際", "社会", "現代", "近代", "古代", "中世",
    "現在", "当時", "当初", "最初", "最後", "最大", "最小", "最高", "最低", "最新", "最古",
    "戦前", "戦中", "戦後", "幕末", "維新", "戦国", "大戦後", "大戦末期", "終戦後",
    # 一般的な役職・職業・立場・メディア・行為・一般語
    "スタッフ", "メンバー", "グループ", "チーム", "クラブ", "ファン", "ユーザー", "ゲスト", "キャスト",
    "リーダー", "トップ", "ボス", "チーフ", "メイン", "サブ", "プロ", "アマ", "レギュラー",
    "シリーズ", "システム", "プログラム", "モデル", "タイプ", "クラス", "レベル", "データ", "サービス",
    "センター", "テレビ", "アニメ", "ラジオ", "ドラマ", "ゲーム", "映画", "音楽", "マンガ", "漫画", "小説",
    "作品", "番組", "雑誌", "新聞", "書籍", "本", "記事", "論文", "文書", "資料", "記録", "統計", "調査",
    "会社", "企業", "団体", "組織", "機関", "施設", "協会", "連盟", "委員会", "会議", "議会",
    "学校", "大学", "高校", "中学校", "小学校", "研究所", "病院", "銀行", "警察", "軍", "軍隊",
    "社長", "会長", "取締役", "部長", "課長", "店長", "支配人", "監督", "コーチ", "選手", "プレイヤー",
    "首相", "大統領", "総理", "大臣", "知事", "市長", "町長", "村長", "議員", "代表", "委員長", "議長",
    "皇帝", "国王", "女王", "王子", "王女", "皇太子", "将軍", "大名", "武将", "貴族", "官僚", "兵士",
    "博士", "教授", "助教授", "准教授", "講師", "教師", "先生", "生徒", "学生", "児童", "研究者", "学者",
    "作者", "著者", "筆者", "原作者", "脚本家", "演出家", "漫画家", "画家", "作家", "詩人", "歌手", "俳優", "女優",
    "主人公", "ヒロイン", "登場人物", "キャラクター", "犯人", "被害者", "容疑者", "証人", "患者", "医師",
    "競技者", "参加者", "受賞者", "優勝者", "開発者", "創設者", "設立者", "指導者", "支配者", "統治者",
    "ベストセラー", "ロングセラー", "ヒット作", "代表作", "処女作", "遺作", "デビュー作", "問題作", "話題作",
    "ライフワーク", "ヴァリエーション", "バリエーション", "エピソード", "インタビュー", "メッセージ",
    "テーマ", "ジャンル", "スタイル", "イメージ", "デザイン", "パターン", "ルール", "ケース", "ポイント",
    "プロセス", "キャリア", "モチーフ", "コンセプト", "ノウハウ", "スキル", "テクニック", "メリット",
    "デメリット", "リスク", "チャンス", "トラブル", "ショック", "ブーム", "キャンペーン", "プロジェクト",
    "イベント", "ニュース", "スポーツ", "ネットワーク", "インターネット", "サイト", "ページ", "メール",
    "宣戦布告", "自治州歌", "就業人口", "使用目的", "存在意義", "歴史的背景", "政治体制", "経済発展", "主要撮影",
    "カラーテレビアニメ", "テレビアニメ", "テレビドラマ", "劇場版アニメ", "長編アニメ", "短編アニメ",
    "ストーリー漫画", "少女漫画", "少年漫画", "青年漫画", "ギャグ漫画", "4コマ漫画",
}

BAD_PREFIX_RE = re.compile(
    r"^([0-9０-９一二三四五六七八九十百千万億兆]+|"
    r"戦前|戦中|戦後|幕末|明治|大正|昭和|平成|令和|紀元前|西暦|約|第|"
    r"全|各|同|本|当|現|旧|新|元|前|次|翌|昨|今|毎|数|何|どの|この|その|あの|わが|我が)"
)

BAD_SUFFIX_RE = re.compile(
    r"(時代|年代|世紀|年間|年度|年|月|日|時|分|秒|期|初期|中期|後期|末期|晩年|当初|当時|現在|"
    r"以降|以前|以後|直後|直前|前後|戦後|戦前|頃|ごろ|半ば|末|初め|初|目|番|位|回|度|人|名|個|本|枚|冊|台|件|"
    r"匹|頭|羽|歳|才|代|割|倍|%|％|円|ドル|メートル|キロ|トン|たち|達|ら|等|など|側|中|上|下|内|外|間|"
    r"的|化|性|率|数|量|額|費|権|法|制|論|説|派|系|流|風|調|型|式|用|向け|出身|在住|所属|担当|関連|関係|"
    r"部|課|室|局|係|班|誌|紙|版|枠|編|巻|話|章|節|条|項|号|線|駅|港|空港|ブーム|ショック|現象|"
    r"問題|対策|方針|計画|政策|制度|体制|構造|仕組み|変化|増加|減少|拡大|縮小|発展|衰退|崩壊|成立|箇所|施設|状態|状況|現象|方法|手段|"
    r"社長|会長|監督|コーチ|部長|課長|知事|市長|首相|大統領|総理|大臣|議長|委員長|代表|博士|教授|先生|編集長|者)$"
)

# 長い複合助詞を先に配置（正規表現は左から優先マッチするため）
PARTICLE_AFTER_RE = r"(によって|において|における|から|より|の|が|は|で|に|を|へ)"

DOUBLE_BRACKET_RE = re.compile(r"(『[^『』]{2,25}』)" + PARTICLE_AFTER_RE)
SINGLE_BRACKET_RE = re.compile(r"(「[一-龠々ァ-ヴーA-Za-z0-9・]{2,20}」)" + PARTICLE_AFTER_RE)

# 中黒（・）は左境界の区切りから除外し、外国人名や複合カタカナ語が途中で切れるのを防ぐ
PLAIN_CAND_RE = re.compile(
    r"(?:^|(?<=[、。のはがでにをへともからよりや「『（(\s]))"
    r"([一-龠々ァ-ヴーA-Za-z0-9・]{2,25})"
    + PARTICLE_AFTER_RE
)

INTERROGATIVE_MODIFIER_PREFIX_RE = re.compile(r"(?:どの|何の|いつの|どこの|誰の|どのような)[^、。]*の$")
BRACKET_SPAN_RE = re.compile(r"『[^『』]+』|「[^「」]+」|（[^（）]+）|\([^\(\)]+\)")


def get_title_parts(clean_title: str) -> Set[str]:
    parts: Set[str] = set()
    if not clean_title:
        return parts
    parts.add(clean_title)
    for sep_part in re.split(r"[・\s　]+", clean_title):
        if len(sep_part) >= 2:
            parts.add(sep_part)
    # 4〜6文字の全漢字人名等の先頭2文字（例: 手塚治虫 -> 手塚）のみ許容
    if re.fullmatch(r"[一-龠々]{4,6}", clean_title):
        parts.add(clean_title[:2])
    return parts


def overlaps_bracket(start: int, end: int, bracket_spans: List[Tuple[int, int]]) -> bool:
    for b_s, b_e in bracket_spans:
        if start < b_e and end > b_s:
            return True
    return False


def is_valid_entity(term: str, q: str, ev: str, ans: str, clean_title: str, title_parts: Set[str]) -> bool:
    """5条件に基づき、指定語として適切かを厳格に判定する"""
    raw = term.strip("『』「」〈〉《》")
    if len(raw) < 2 or len(raw) > 25:
        return False
    if raw in STOP_WORDS or term in STOP_WORDS:
        return False
    # 中黒を含む並列普通名詞を除外（外国人名等のカタカナ中黒・記事タイトル一致は許可）
    if "・" in raw and not re.fullmatch(r"[ァ-ヴー・]+", raw) and term != clean_title:
        return False
    # 短い数字・記号・日付表現の除外
    if re.fullmatch(r"[0-9０-９一二三四五六七八九十百千万億兆年月日世紀年代人個回位度%％・\-ーA-Za-z]{1,3}", raw):
        if raw != clean_title:
            return False
    if re.fullmatch(r"[0-9０-９年月日世紀年代人個回位度%％・\-ー]+", raw):
        return False
    # 条件5: 答えとの非重複
    if term in ans or ans in term or raw in ans or ans in raw:
        return False
    # 条件4: 質問文中に一意出現 ＆ 根拠文中に完全一致で実在
    if q.count(term) != 1:
        return False
    if term not in ev:
        return False

    is_title_part = (term == clean_title) or (raw in title_parts)

    # 鉤括弧付きの固有名詞・作品名または記事タイトル完全一致は合格
    if term.startswith(("『", "「")) or term == clean_title:
        return True

    # 条件1: 不適切接頭辞・接尾辞の除外
    if BAD_PREFIX_RE.search(raw) and not is_title_part:
        return False
    if BAD_SUFFIX_RE.search(raw) and not is_title_part:
        return False

    # 条件2: 根拠文（evidence）内でも複合語の途中切断でないことを確認
    boundary_ok = False
    for m in re.finditer(re.escape(term), ev):
        s_idx, e_idx = m.start(), m.end()
        left_ch = ev[s_idx - 1] if s_idx > 0 else ""
        right_ch = ev[e_idx] if e_idx < len(ev) else ""
        left_bad = bool(left_ch and re.match(r"[一-龠々ァ-ヴーA-Za-z0-9]", left_ch))
        right_bad = bool(right_ch and re.match(r"[一-龠々ァ-ヴーA-Za-z0-9]", right_ch))
        if not left_bad and not right_bad:
            boundary_ok = True
            break
    if not boundary_ok:
        return False

    if len(raw) < 3 and not is_title_part:
        return False

    return True


def select_best_target_word(r: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """質問文と根拠文から最良の指定語（target_word）を1つ選定する"""
    q = r.get("question", "").strip()
    ev = r.get("evidence", "").strip()
    ans = r.get("answer", "").strip()
    title = r.get("article_title", "").strip()
    if not (q and ev and ans):
        return None

    clean_title = re.sub(r"[（(][^）)]*[）)]", "", title).strip().replace("_", "")
    title_parts = get_title_parts(clean_title)
    bracket_spans = [(m.start(), m.end()) for m in BRACKET_SPAN_RE.finditer(q)]
    candidates = []

    # Tier 1: 『作品名』や「固有名」
    for regex in (DOUBLE_BRACKET_RE, SINGLE_BRACKET_RE):
        for m in regex.finditer(q):
            term = m.group(1)
            part = m.group(2)
            start = m.start(1)
            if is_valid_entity(term, q, ev, ans, clean_title, title_parts):
                candidates.append({
                    "term": term,
                    "particle": part,
                    "start": start,
                    "is_head": (start == 0),
                    "tier": 1,
                })

    # Tier 1: 記事タイトル完全一致
    if clean_title and len(clean_title) >= 2:
        ct_re = re.compile(
            r"(?:^|(?<=[、。のはがでにをへともからよりや「『（(\s]))"
            + "(" + re.escape(clean_title) + ")"
            + PARTICLE_AFTER_RE
        )
        for m in ct_re.finditer(q):
            term = m.group(1)
            part = m.group(2)
            start, end = m.start(1), m.end(1)
            if overlaps_bracket(start, end, bracket_spans):
                continue
            if any(c["term"] == term for c in candidates):
                continue
            if is_valid_entity(term, q, ev, ans, clean_title, title_parts):
                candidates.append({
                    "term": term,
                    "particle": part,
                    "start": start,
                    "is_head": (start == 0),
                    "tier": 1,
                })

    # Tier 2 (記事タイトル部分一致) & Tier 3 (3文字以上の固有・複合名詞)
    for m in PLAIN_CAND_RE.finditer(q):
        term = m.group(1)
        part = m.group(2)
        start, end = m.start(1), m.end(1)
        if overlaps_bracket(start, end, bracket_spans):
            continue
        prefix_ctx = q[:start]
        if INTERROGATIVE_MODIFIER_PREFIX_RE.search(prefix_ctx):
            continue
        if any(c["term"] == term for c in candidates):
            continue
        if is_valid_entity(term, q, ev, ans, clean_title, title_parts):
            tier = 2 if (term in title_parts) else 3
            # 「XのY」のYとなる Tier 3 従属普通名詞（主要撮影・調整機能・閣僚名簿等）を除外
            if tier == 3 and prefix_ctx.endswith("の"):
                continue
            candidates.append({
                "term": term,
                "particle": part,
                "start": start,
                "is_head": (start == 0),
                "tier": tier,
            })

    if not candidates:
        return None

    # 優先順位: Tier昇順 -> 主要助詞(の/が/は/で/に/を/から) -> 文頭出現 -> 出現位置が前 -> 文字数が長い
    candidates.sort(
        key=lambda c: (
            -c["tier"],
            c["particle"] in ("の", "が", "は", "で", "に", "を", "から"),
            c["is_head"],
            -c["start"],
            len(c["term"]),
        ),
        reverse=True,
    )
    return candidates[0]


def convert_records_to_q2_format(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    q2_records = []
    for r in records:
        best = select_best_target_word(r)
        if not best:
            continue

        title = r["article_title"]
        target_word = best["term"]
        context = r["context"]
        evidence = r["evidence"]
        question = r["question"]
        answer = r["answer"]

        user_msg = f"記事タイトル：{title}\n指定語：{target_word}\n本文：{context}\n"
        asst_dict = {
            "根拠文": evidence,
            "質問": question,
            "答え": answer,
        }
        asst_msg = json.dumps(asst_dict, ensure_ascii=False)

        messages = [
            {"role": "system", "content": Q2_SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
            {"role": "assistant", "content": asst_msg},
        ]

        q2_records.append({
            "id": r["id"],
            "article_title": title,
            "target_word": target_word,
            "target_particle": best["particle"],
            "target_tier": best["tier"],
            "target_is_head": best["is_head"],
            "context": context,
            "evidence": evidence,
            "question": question,
            "answer": answer,
            "prompt_user": user_msg,
            "target_assistant": asst_msg,
            "messages": messages,
        })
    return q2_records


def load_jsonl(path: str) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as fp:
        return [json.loads(line) for line in fp if line.strip()]


def save_jsonl(path: str, records: List[Dict[str, Any]]) -> None:
    with open(path, "w", encoding="utf-8") as fp:
        for r in records:
            fp.write(json.dumps(r, ensure_ascii=False) + "\n")


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    random.seed(SEED)

    print("=================================================================")
    print(" Q2-qwen（指定語付きQA生成モデル）学習データセット構築 (厳格監査版)")
    print("=================================================================\n")

    train_in = os.path.join(INPUT_DIR, "jaquad_train_full.jsonl")
    val_in = os.path.join(INPUT_DIR, "jaquad_val.jsonl")
    test_in = os.path.join(INPUT_DIR, "jaquad_test.jsonl")

    raw_train = load_jsonl(train_in)
    raw_val = load_jsonl(val_in)
    raw_test = load_jsonl(test_in)

    q2_train = convert_records_to_q2_format(raw_train)
    q2_val = convert_records_to_q2_format(raw_val)
    q2_test = convert_records_to_q2_format(raw_test)

    # 記事タイトルの独立性検証
    train_titles = {r["article_title"] for r in q2_train}
    val_titles = {r["article_title"] for r in q2_val}
    test_titles = {r["article_title"] for r in q2_test}
    assert len(train_titles & val_titles) == 0, "Train と Val の記事が重複しています"
    assert len(train_titles & test_titles) == 0, "Train と Test の記事が重複しています"
    assert len(val_titles & test_titles) == 0, "Val と Test の記事が重複しています"

    head_rate = sum(1 for r in q2_train if r["target_is_head"]) / max(len(q2_train), 1) * 100
    print(f"[*] 5条件フィルタ後の抽出件数:")
    print(f"    - Train Full: {len(q2_train):,} / {len(raw_train):,} 件 ({len(q2_train)/len(raw_train)*100:.1f}%, 文頭率={head_rate:.1f}%)")
    print(f"    - Validation: {len(q2_val):,} / {len(raw_val):,} 件 ({len(q2_val)/len(raw_val)*100:.1f}%)")
    print(f"    - Test:       {len(q2_test):,} / {len(raw_test):,} 件 ({len(q2_test)/len(raw_test)*100:.1f}%)")
    print(f"    - 3分割間の記事タイトル重複: 0 件 (完全独立検証済み)\n")

    shuffled_train = list(q2_train)
    random.shuffle(shuffled_train)
    q2_train_1000 = shuffled_train[:1000]
    q2_train_3000 = shuffled_train[:3000]

    outputs = [
        ("jaquad_q2_train_1000.jsonl", q2_train_1000),
        ("jaquad_q2_train_3000.jsonl", q2_train_3000),
        ("jaquad_q2_train_full.jsonl", q2_train),
        ("jaquad_q2_val.jsonl", q2_val),
        ("jaquad_q2_test.jsonl", q2_test),
    ]

    for fname, recs in outputs:
        out_path = os.path.join(OUTPUT_DIR, fname)
        save_jsonl(out_path, recs)
        size_kb = os.path.getsize(out_path) / 1024
        print(f"  💾 保存完了: {out_path} ({len(recs):,} 件, {size_kb:.1f} KB)")

    print("\n--- [生成 JSONL サンプル (先頭3件)] ---")
    for i, s in enumerate(q2_train[:3]):
        print(f"[{i+1}] ID={s['id']} | 指定語='{s['target_word']}' (+{s['target_particle']}, Tier={s['target_tier']}, 文頭={s['target_is_head']})")
        print(f"    質問: {s['question']}")
        print(f"    答え: {s['answer']}")
    print("--------------------------------------------------")


if __name__ == "__main__":
    main()
