"""
synthesize_multihop_qa.py
================================================================================
【Step 3: Q1 と Q2 の統合 ＆ 2ホップ検算パイプライン】
  ・入力1: generate_single_hop_gold_qa.py で作成した Gold Q1 (single_hop_gold_qa.jsonl)
  ・入力2: generate_q2_gold_qa.py で作成した 5段階フィルタ済み Gold Q2 (q2_gold_qa.jsonl)

処理内容:
  1. Q1 の答え（A1＝指定語）と Q2 の target_word をハッシュ結合し、
     Q1 を連体修飾句化して Q2 内の指定語位置に代入（bridge_substitute）。
  2. 2ホップ排他条件チェック（check_2hop_exclusion: 同一記事/チャンク除外、
     Title1・Q1固有エンティティのChunk2混入排除、A2のChunk1先読み排除、答え漏洩排除）。
  3. QA Reader による 2ホップ成立検算:
     - Chunk 1 単体では解けない (f1_c1 < max_single_f1 かつ 非包含)
     - Chunk 1 + Chunk 2 結合で高精度＆高信頼に解ける
       (f1_c12 >= min_combined_f1 かつ reader_c12_mean_logprob >= min_reader_logprob)
     - 厳格サブセット（Chunk 2 単体でも不正解）を multihop_gold_strict.jsonl に併記保存
       （--require_c2_reader_fail 指定時は最初から厳格モードで Gold を選別）
  4. オプション (--use_reranker):
     - Ruri v3 Reranker で (multihop_question, C1) / (multihop_question, C2) の
       参考スコアをメタデータ付与（真のマルチホップ問題が単体スコア低めで誤除外されないよう足切りはしない）。
================================================================================
"""

import os
import sys
import re
import gc
import json
import time
import glob
import random
import argparse
import urllib.request
from collections import Counter, defaultdict
from typing import List, Dict, Any, Optional, Tuple, Set

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_PARENT_DIR = os.path.dirname(_THIS_DIR)
for _cand_dir in [
    _THIS_DIR,
    _PARENT_DIR,
    os.path.join(_PARENT_DIR, "q1_generation"),
    os.path.join(_PARENT_DIR, "q2_generation"),
    "/content",
    "/content/drive/MyDrive/llm2026-final/20261117/1. Data Generation(Qwen-LoRA)",
    r"G:\マイドライブ\llm2026-final\20261117\1. Data Generation(Qwen-LoRA)",
    "/content/drive/MyDrive/5_大規模言語モデル2026/2",
    "/content/drive/MyDrive/generate_eval_data/Qwen-LoRA",
    "/content/drive/MyDrive/generate_eval_data/Qwen-LoRA/q2_generation",
    "/content/drive/MyDrive/generate_eval_data",
]:
    if os.path.isdir(_cand_dir) and _cand_dir not in sys.path:
        sys.path.append(_cand_dir)
if not any(os.path.exists(os.path.join(_d, "generate_single_hop_gold_qa.py")) for _d in sys.path if _d):
    for _hit in (
        glob.glob("/content/*/generate_single_hop_gold_qa.py")
        + glob.glob("/content/drive/MyDrive/*/generate_single_hop_gold_qa.py")
        + glob.glob("/content/drive/MyDrive/*/*/generate_single_hop_gold_qa.py")
    ):
        _hit_dir = os.path.dirname(_hit)
        if _hit_dir not in sys.path:
            sys.path.append(_hit_dir)

from generate_single_hop_gold_qa import (
    BASE_MODEL_ID,
    BASE_REVISION,
    READER_SYSTEM_PROMPT,
    RURI_RERANKER_ID,
    RURI_RERANKER_REV,
    _sudachi_tok,
    SUDACHI_SPLIT_MODE,
    build_reader_user_prompt,
    normalize_text,
    normalize_for_eval,
    compute_char_f1,
    has_numeric_mismatch,
    get_clean_title,
    auto_find_reader_model,
    get_vllm_runtime_config,
    create_vllm_engine,
    cleanup_vllm_memory,
    format_progress_eta,
    sync_outputs_to_drive,
)
from prepare_q2_jaquad_splits import (
    STOP_WORDS,
    BAD_PREFIX_RE,
    BAD_SUFFIX_RE,
)

# 連体修飾句に変換しきれず疑問詞が残った不自然な句を弾くパターン
LEFTOVER_INTERROGATIVE_PATTERNS = [
    r"いつ",
    r"どこ",
    r"何処",
    r"誰",
    r"だれ",
    r"何",
    r"なぜ",
    r"どう",
    r"どれ",
    r"どちら",
    r"どの",
    r"どんな",
    r"いくら",
    r"いくつ",
]

# チャンク1固有の指示語・文脈依存語（マルチホップ質問に埋め込むと指示対象が不明になる語）
DEICTIC_PATTERNS = re.compile(
    r"(?:^|(?<![一-龠々]))"
    r"(本作|同作|今作|前作|次作|本番組|同番組|本誌|同誌|同社|同グループ|同チーム|"
    r"本市|同市|同町|同村|同県|同州|同国|同校|同大学|本項|本記事|この記事|この作品|"
    r"この人物|この地域|この都市|この場所|この年|この時代|当時|彼ら|彼女ら)"
    r"(?:$|(?![一-龠々]))"
)

# Chunk2側で偶発出現しやすく、単独ではショートカットにならない一般的国名・メディア種別語
GENERIC_Q1_ENTITIES_EXCLUDE: Set[str] = STOP_WORDS | {
    "日本", "アメリカ", "アメリカ合衆国", "イギリス", "フランス", "ドイツ", "イタリア",
    "スペイン", "ロシア", "中国", "中華人民共和国", "韓国", "大韓民国", "ヨーロッパ",
    "アジア", "アフリカ", "世界", "地球",
    "テレビアニメ", "アニメ", "アニメーション", "テレビドラマ", "ドラマ",
    "バラエティ", "バラエティー", "バラエティ番組", "バラエティー番組",
    "映画", "小説", "漫画", "マンガ", "ゲーム", "ビデオゲーム", "コンピュータゲーム",
    "シリーズ", "シングル", "アルバム", "オリジナル", "ミュージカル",
    "ラジオ", "プログラム", "テーマ", "グループ", "ユニット", "チーム", "メンバー",
    "センター", "キャラクター", "モデル", "デザイン", "システム", "プロジェクト",
    "レコード", "スポーツ", "サッカー", "野球", "プロ野球", "オリンピック", "パラリンピック",
    "インターネット", "コンピューター", "コンピュータ",
}

VAGUE_CLAUSE_ENDINGS = ("理由", "名称", "内容", "特徴", "概要", "出身", "存在", "一部")
DOUBLE_PARTICLE_RE = re.compile(r"(がが|のの|をを|にに|でで|はは|とと|へへ|もも|からから|までまで|よりより)")
MULTI_SENTENCE_RE = re.compile(r"[。！？?].+[。！？?]")
DATE_START_RE = re.compile(r"^[0-9０-９一二三四五六七八九十]+(?:年|月|日|世紀|回|第|次)")
_CJK_ALNUM_CHAR_RE = re.compile(r"[一-龥々ァ-ヶーA-Za-z0-9]")

JEMHOPQA_TRAIN_URLS = [
    "https://raw.githubusercontent.com/aiishii/JEMHopQA/main/corpus/train.json",
    "https://raw.githubusercontent.com/aiishii/JEMHopQA/main/corpus_ver1.2/train.json",
    "https://raw.githubusercontent.com/aiishii/JEMHopQA/master/corpus/train.json",
]


def _has_strong_clause_anchor(rel_clause: str, title1: str = "") -> bool:
    """連体修飾節に記事タイトルまたは固有名詞相当のアンカーが含まれるか判定する。"""
    t1_clean = get_clean_title(title1) if title1 else ""
    if t1_clean and t1_clean in rel_clause:
        return True
    if re.search(r"[「『].+?[」』]", rel_clause):
        return True
    if re.search(r"[ァ-ヶー]{3,}|[一-龥々]{3,}|[A-Za-z]{3,}", rel_clause):
        return True
    return False


def _count_topic_wa_particles(text: str) -> int:
    """係助詞「は」の出現回数を数える（ハワイ等の語中文字は誤カウントしない）。"""
    if not text:
        return 0
    if _sudachi_tok is not None and SUDACHI_SPLIT_MODE is not None:
        return sum(
            1
            for m in _sudachi_tok.tokenize(text, SUDACHI_SPLIT_MODE)
            if m.surface() == "は" and m.part_of_speech()[0] == "助詞"
        )
    return len(re.findall(r"(?<=[一-龥々ァ-ヶー0-9」』）\)])は", text))


# ==============================================================================
# 日本語構文の連体修飾句化エンジン (Relativization Engine)
# ==============================================================================

_GODAN_I_TO_U = {
    "き": "く", "ぎ": "ぐ", "し": "す", "ち": "つ", "に": "ぬ",
    "び": "ぶ", "み": "む", "り": "る", "い": "う",
}
_GODAN_TA_ENDING = {
    "五段-サ行": "した",
    "五段-ガ行": "いだ",
    "五段-タ行": "った",
    "五段-ラ行": "った",
    "五段-ワア行": "った",
    "五段-ナ行": "んだ",
    "五段-バ行": "んだ",
    "五段-マ行": "んだ",
}
_INVALID_HEAD_NOUNS = {
    "くらい", "ぐらい", "ほど", "よう", "ような", "ように", "ため",
    "とおり", "まま", "わけ", "はず", "こと", "もの", "ところ", "ほか",
}


def convert_polite_predicate_to_attributive(pred: str) -> Optional[str]:
    """文中の丁寧形・普通形述語（例: 所在しています, 受賞しました, 属する）を自然な連体形に変換する。"""
    pred = pred.strip()
    if not pred:
        return None

    pred_sub = re.sub(
        r"(所在|位置|属|隣接|面|立地|存在|所属|該当)しています$", r"\1する", pred
    )
    if pred_sub != pred:
        return pred_sub
    pred_sub_past = re.sub(
        r"(所在|位置|属|隣接|面|立地|存在|所属|該当)していました$", r"\1していた", pred
    )
    if pred_sub_past != pred:
        return pred_sub_past

    if pred.endswith("ています"):
        return pred[:-4] + "ている"
    if pred.endswith("ていました"):
        return pred[:-5] + "ていた"
    if pred.endswith("ております"):
        return pred[:-5] + "ている"
    if pred.endswith("ておりました"):
        return pred[:-6] + "ていた"
    if pred == "あります":
        return "ある"
    if pred == "ありました":
        return "あった"
    if pred == "います":
        return "いる"
    if pred == "いました":
        return "いた"
    if pred.endswith("されました"):
        return pred[:-5] + "された"
    if pred.endswith("されます"):
        return pred[:-4] + "される"
    if pred.endswith("れました"):
        return pred[:-4] + "れた"
    if pred.endswith("れます"):
        return pred[:-3] + "れる"

    if _sudachi_tok is not None and SUDACHI_SPLIT_MODE is not None:
        ms = list(_sudachi_tok.tokenize(pred, SUDACHI_SPLIT_MODE))
        if not ms:
            return None
        has_mashita = len(ms) >= 3 and ms[-1].dictionary_form() == "た" and ms[-2].dictionary_form() == "ます"
        has_masu = (
            len(ms) >= 2
            and ms[-1].dictionary_form() == "ます"
            and ms[-1].part_of_speech()[5].startswith(("終止形", "連体形"))
        )
        if has_mashita or has_masu:
            v = ms[-3] if has_mashita else ms[-2]
            vpos = v.part_of_speech()
            vs = v.surface()
            ctype = vpos[4]
            prefix = "".join(m.surface() for m in (ms[:-3] if has_mashita else ms[:-2]))
            if has_mashita:
                if ctype == "サ行変格" and vs.endswith("し"):
                    return prefix + vs[:-1] + "した"
                if ctype == "カ行変格":
                    return prefix + vs + "た"
                if ctype.startswith(("上一段", "下一段")) or vpos[0] == "助動詞":
                    return prefix + vs + "た"
                if ctype == "五段-カ行":
                    if v.dictionary_form() in ("行く", "いく"):
                        return prefix + vs[:-1] + "った"
                    return prefix + vs[:-1] + "いた"
                if ctype in _GODAN_TA_ENDING:
                    return prefix + vs[:-1] + _GODAN_TA_ENDING[ctype]
            else:
                if ctype == "サ行変格" and vs.endswith("し"):
                    return prefix + vs[:-1] + "する"
                if ctype == "カ行変格":
                    return prefix + ("くる" if vs == "き" else vs + "る")
                if ctype.startswith(("上一段", "下一段")) or vpos[0] == "助動詞":
                    return prefix + vs + "る"
                if ctype.startswith("五段-") and vs and vs[-1] in _GODAN_I_TO_U:
                    return prefix + vs[:-1] + _GODAN_I_TO_U[vs[-1]]
            return None

        for m in ms:
            if m.part_of_speech()[0] == "助動詞" and m.dictionary_form() in ("ます", "です"):
                return None

        last = ms[-1]
        lpos = last.part_of_speech()
        if lpos[0] == "助動詞" and lpos[4] == "助動詞-タ" and lpos[5].startswith(("終止形", "連体形")):
            return pred
        if lpos[0] in ("動詞", "形容詞") and lpos[5].startswith(("終止形", "連体形")):
            return pred
        if lpos[0] == "助動詞" and lpos[4] in ("助動詞-レル", "助動詞-ラレル", "助動詞-セル", "助動詞-サセル", "助動詞-ナイ") and lpos[5].startswith(("終止形", "連体形")):
            return pred
        # 形状詞 + 「な」（例: 有名な、盛んな）
        if len(ms) >= 2 and ms[-2].part_of_speech()[0] == "形状詞" and (
            last.surface() == "な"
            or (lpos[0] == "助動詞" and lpos[4] == "助動詞-ダ" and lpos[5].startswith("連体形"))
        ):
            return pred
        return None

    # Sudachi 未導入時の簡易普通形パス
    pred_sa = re.sub(r"([一-龠々ァ-ヶー]{2,})しました$", r"\1した", pred)
    if pred_sa != pred:
        return pred_sa
    pred_sa_pres = re.sub(r"([一-龠々ァ-ヶー]{2,})します$", r"\1する", pred)
    if pred_sa_pres != pred:
        return pred_sa_pres
    if pred.endswith(("した", "された", "れた", "った", "いた", "んだ", "ある", "いる", "する", "される", "れる", "な")) and not pred.endswith(("ました", "でした", "ます", "です")):
        return pred
    return None


def infer_entity_head_noun(bridge_entity: str = "") -> str:
    """準体助詞「〜したのは何ですか」等の変換時に、ブリッジ語の固有表現種別から主要部名詞を補う。"""
    raw_b = normalize_text(bridge_entity).strip("『』「」〈〉《》")
    if raw_b and _sudachi_tok is not None and SUDACHI_SPLIT_MODE is not None:
        morphemes = _sudachi_tok.tokenize(raw_b, SUDACHI_SPLIT_MODE)
        if morphemes:
            pos = morphemes[-1].part_of_speech()
            if "人名" in pos:
                return "人物"
            if "地名" in pos:
                return "場所"
    return "もの"


def _convert_topic_wa_to_ga(clause: str, title1: str = "") -> str:
    """連体修飾節内の先頭主題助詞「は」を主格助詞「が」に変換する（二重「が」・複合助詞は保護）。"""
    clean_t1 = get_clean_title(title1) if title1 else ""
    if clean_t1 and clause.startswith(clean_t1 + "は"):
        rest = clause[len(clean_t1) + 1 :]
        if "が" not in rest:
            return clean_t1 + "が" + rest
        return clause

    if _sudachi_tok is not None and SUDACHI_SPLIT_MODE is not None:
        ms = list(_sudachi_tok.tokenize(clause, SUDACHI_SPLIT_MODE))
        rebuilt: List[str] = []
        converted = False
        has_ga_after = False
        for i, m in enumerate(ms):
            surf = m.surface()
            pos = m.part_of_speech()
            if not converted and surf == "は" and pos[0] == "助詞" and pos[1] == "係助詞":
                prev_surf = ms[i - 1].surface() if i > 0 else ""
                prev_pos = ms[i - 1].part_of_speech()[0] if i > 0 else ""
                # 「では」「には」「へは」「とは」「からは」「よりは」「までは」「ては」等の複合助詞は保持
                is_compound = prev_pos == "助詞" and prev_surf in ("で", "に", "へ", "と", "から", "より", "まで", "て")
                has_ga_after = any(
                    mm.surface() == "が" and mm.part_of_speech()[0] == "助詞"
                    for mm in ms[i + 1 :]
                )
                if not is_compound and not has_ga_after:
                    rebuilt.append("が")
                    converted = True
                    continue
            rebuilt.append(surf)
        return "".join(rebuilt)

    if "が" not in clause:
        return re.sub(r"(?<![でにへとからよりてま])は", "が", clause, count=1)
    return clause


def _is_valid_wh_head_noun(head_noun: str) -> bool:
    """連体修飾の主名詞としてそのまま末尾に置ける妥当な名詞句か判定する。"""
    if not head_noun or head_noun in _INVALID_HEAD_NOUNS:
        return False
    if any(head_noun.endswith(sfx) for sfx in ("くらい", "ぐらい", "ほど", "よう", "ため", "とおり")):
        return False
    if _sudachi_tok is not None and SUDACHI_SPLIT_MODE is not None:
        ms = list(_sudachi_tok.tokenize(head_noun, SUDACHI_SPLIT_MODE))
        if not ms or ms[-1].part_of_speech()[0] not in ("名詞", "接尾辞"):
            return False
    return True


def relativize_question(question: str, title1: str = "", bridge_entity: str = "") -> str:
    """
    日本語の疑問文 (Hop 1) から末尾・文中の疑問詞や終助詞・丁寧語を整理し、
    自然な連体修飾名詞句に機械変換する。
    """
    q = normalize_text(question)
    # メタ接頭辞（「{title}について、」）があれば除去
    q = re.sub(r"^[^、]{1,30}について、\s*", "", q)
    q_stem = q.rstrip("？?。.").strip()

    clause: Optional[str] = None

    # 1. 「〜(なの|の)?は何という[名詞]ですか」 -> 「〜[名詞]」
    m_nantoiu = re.search(
        r"(?:なの|の)?は何という([^\sはがをにへでとからよりまで]{1,12}?)(?:ですか|でしょうか|でしょう|なんですか|なの|か)?$",
        q_stem,
    )
    if m_nantoiu and _is_valid_wh_head_noun(m_nantoiu.group(1)):
        clause = f"{q_stem[: m_nantoiu.start()]}{m_nantoiu.group(1)}"

    # 1b. 「〜のは(どこの|どの|何という)[名詞]ですか」 -> 「〜[名詞]」
    if clause is None:
        m_noha_wh = re.search(
            r"(?:なの|の)は(?:どこの|どの|何という)([^\sはがをにへでとからよりまでの、。？]{1,12}?)(?:ですか|でしょうか|でしょう|でしたか|だったのか|だったか|なの|なんですか|か|の)?$",
            q_stem,
        )
        if m_noha_wh and _is_valid_wh_head_noun(m_noha_wh.group(1)):
            prefix = q_stem[: m_noha_wh.start()]
            # 「有名なのはどの〜」等では「な」を補い、動詞/タ形ならそのまま接続
            if m_noha_wh.group(0).startswith("なのは"):
                prefix = prefix + "な"
            clause = f"{prefix}{m_noha_wh.group(1)}"

    # 2. 文中疑問詞（WH-in-situ）: 「(〜は)どの[名詞](格助詞)[述語]か」
    # ※「どこの国ですか」の「で」を格助詞として誤食しないよう否定先読みを付与
    if clause is None:
        m_wh_insitu = re.search(
            r"^(.*?)(?:どの|どこの|何という)([^\sはがをにへでとからの、。？]{1,12}?)"
            r"(に|で(?!(?:す|しょ|した)(?:か|ょう|の)?$)|を|から|より|へ|と|が)\s*(.+?)"
            r"(?:のでしょうか|でしょうか|のですか|なのか|のか|ですか|か|の)?$",
            q_stem,
        )
        if m_wh_insitu:
            before_wh, head_noun, _, raw_pred = (
                m_wh_insitu.group(1),
                m_wh_insitu.group(2),
                m_wh_insitu.group(3),
                m_wh_insitu.group(4),
            )
            if _is_valid_wh_head_noun(head_noun) and not raw_pred.startswith(("す", "しょ")):
                pred_plain = convert_polite_predicate_to_attributive(raw_pred)
                if pred_plain:
                    if before_wh.endswith(("は、", "が、")):
                        before_wh = before_wh[:-1]
                    clause = f"{before_wh}{pred_plain}{head_noun}"

    # 2a2. 場所疑問詞「(〜は)どこ(に|で|へ|から)[述語]か」 -> 「[節][連体形述語]場所」
    if clause is None:
        m_doko = re.search(
            r"^(.*?)どこ(に|で|へ|から)\s*(.+?)(?:のでしょうか|でしょうか|のですか|なのか|のか|ですか|か|の)?$",
            q_stem,
        )
        if m_doko:
            before_wh, _, raw_pred = m_doko.group(1), m_doko.group(2), m_doko.group(3)
            if (before_wh == "" or before_wh.endswith(("は", "は、", "が", "を", "に", "で", "と", "から", "、"))) and not raw_pred.startswith(("す", "しょ")):
                pred_plain = convert_polite_predicate_to_attributive(raw_pred)
                if pred_plain:
                    if before_wh.endswith(("は、", "が、", "で、", "に、")):
                        before_wh = before_wh[:-1]
                    clause = f"{before_wh}{pred_plain}場所"

    # 2b. 主格疑問詞「誰が[述語]か」 -> 「[連体形述語]人物」
    # ※「Xは誰が作ったか」でXを主語(Xが)へ反転させないよう「は」の前置は除外し「を/に/で/文頭」を許容
    if clause is None:
        m_dare_ga = re.search(
            r"^(.*?)誰が\s*(.+?)(?:のでしょうか|でしょうか|のですか|なのか|のか|ですか|か|の)?$",
            q_stem,
        )
        if m_dare_ga:
            before_wh, raw_pred = m_dare_ga.group(1), m_dare_ga.group(2)
            if (before_wh == "" or before_wh.endswith(("を", "を、", "で", "で、", "に", "に、", "から", "、"))) and not raw_pred.startswith(("す", "しょ")):
                pred_plain = convert_polite_predicate_to_attributive(raw_pred)
                if pred_plain:
                    if before_wh.endswith(("を、", "で、", "に、")):
                        before_wh = before_wh[:-1]
                    clause = f"{before_wh}{pred_plain}人物"

    # 2c. 能動目的格/相手「(〜は)誰(を|に|と|から)[能動述語]か」 -> 「[節][連体形述語]人物」
    # ※受身形（された/れる等）は意味反転防止のため除外
    if clause is None:
        m_dare_obl = re.search(
            r"^(.*?)誰(を|に|と|から)\s*(.+?)(?:のでしょうか|でしょうか|のですか|なのか|のか|ですか|か|の)?$",
            q_stem,
        )
        if m_dare_obl:
            before_wh, _, raw_pred = m_dare_obl.group(1), m_dare_obl.group(2), m_dare_obl.group(3)
            if (before_wh == "" or before_wh.endswith(("は", "は、", "が", "で", "に", "、"))) and not raw_pred.startswith(("す", "しょ")):
                pred_plain = convert_polite_predicate_to_attributive(raw_pred)
                if pred_plain and not pred_plain.endswith(("された", "される", "れた", "れる", "られた", "られる")):
                    if before_wh.endswith(("は、", "で、", "に、")):
                        before_wh = before_wh[:-1]
                    clause = f"{before_wh}{pred_plain}人物"

    # 3. 準体助詞「〜のは(誰|どこ|何)...」の主要部名詞復元
    if clause is None:
        wh_to_head_noun = [
            (r"のは誰(?:ですか|でしょうか|でしょう|かな|か分かりますか|か知っていますか|なの|なんですか|だったのか|だったか|か)?$", "人物"),
            (r"のはどなた(?:ですか|でしょうか|か)?$", "人物"),
            (r"のはどこ(?:ですか|でしょうか|でしょう|かな|か分かりますか|か知っていますか|なの|なんですか|だったのか|だったか|か)?$", "場所"),
            (r"のはどこの国(?:ですか|でしょうか|か)?$", "国"),
            (r"のはどこの都市(?:ですか|でしょうか|か)?$", "都市"),
            (r"のはどの都道府県(?:ですか|でしょうか|か)?$", "都道府県"),
            (r"のは何(?:ですか|でしょうか|でしょう|かな|なの|なんですか|だったのか|だったか|か)?$", infer_entity_head_noun(bridge_entity)),
        ]
        for pat, head_noun in wh_to_head_noun:
            if re.search(pat, q_stem):
                clause = re.sub(pat, "", q_stem).strip() + head_noun
                break

    # 4. 標準末尾パターン（「〜(とは|は)(誰|何|どこ|いつ|どの〇〇)ですか」等）
    if clause is None:
        res = q
        res = re.sub(
            r"(?:とは|は)(?:、)?(?:一体)?(?:"
            r"何という(?:[^\sはがをにへでとからよりまで]{1,12})?|"
            r"どの(?:ような)?(?:国|都市|地域|場所|作品|組織|人物|企業|会社|学校|雑誌|番組|政党|党|年|時代|時期)?|"
            r"誰|だれ|何|どこ|いつ|何処|どれ|どちら)"
            r"(?:ですか|でしょうか|でしょう|かな|か分かりますか|か知っていますか|なの|なんですか|なのですか|だったでしょうか|だったか|だったのですか|か)?[？\?。]?$",
            "",
            res,
        )
        res = re.sub(r"(?:を何と呼びますか|を何といいますか|は何と呼ばれていますか|は何と呼ばれますか|は何と呼ばれていましたか|は何といわれていますか|と呼ばれるものは何(?:ですか|でしょうか|か)?)[？\?。]?$", "", res)
        res = re.sub(r"(?:ですか|でしょうか|のか|かな|でしょうか|か)[？\?。]?$", "", res)
        res = re.sub(r"は[？\?。]+$", "", res)
        res = re.sub(r"[？\?。]+$", "", res)
        clause = res.strip()

    # 5. メタ名詞（「〜の名前」「〜のタイトル」「〜作品名」等）を実体名詞に正規化
    clause = re.sub(r"(?:の名前|の名称|のタイトル|の題名|の呼称|の愛称|の別名)$", "", clause)
    clause = re.sub(
        r"(作品|番組|雑誌|新聞|書籍|映画|楽曲|曲|アルバム|アニメ|ドラマ|ゲーム|漫画|小説|"
        r"人物|組織|企業|会社|団体|学校|大学|政党|都市|地域|国|駅|空港|施設|建物|事件|条約)名$",
        r"\1",
        clause,
    )

    # 6. 連体修飾節内の先頭主題「は」→主格「が」変換
    clause = _convert_topic_wa_to_ga(clause, title1=title1)
    return clause.strip()


def is_clean_relative_clause(rel_clause: str, title1: str = "") -> Tuple[bool, str]:
    """連体修飾句として他の質問の指定語位置にそのまま埋め込んでも破綻しないか判定する。"""
    if not rel_clause or len(rel_clause) < 8:
        return False, "TOO_SHORT"
    if len(rel_clause) > 85:
        return False, "TOO_LONG"

    for pat in LEFTOVER_INTERROGATIVE_PATTERNS:
        if re.search(pat, rel_clause):
            return False, f"LEFTOVER_INTERROGATIVE ({pat})"

    if DEICTIC_PATTERNS.search(rel_clause):
        return False, "DEICTIC_WORD_IN_CLAUSE"

    if "は、" in rel_clause or "とは、" in rel_clause:
        return False, "TOPIC_COMMA_IN_CLAUSE"

    if _count_topic_wa_particles(rel_clause) >= 1:
        return False, "TOPIC_WA_IN_CLAUSE"

    if re.search(r"(?:ました|でした|ます|です|だ|である|ない|なかった|れる|られる|せる|させる|たい|らしい|ようだ)$", rel_clause):
        return False, "PREDICATE_ENDING"

    if rel_clause.endswith(("、", "。", "？", "?")):
        return False, "UNNATURAL_ENDING"

    if rel_clause.endswith(VAGUE_CLAUSE_ENDINGS):
        return False, "VAGUE_CLAUSE_ENDING"

    t1_clean = get_clean_title(title1) if title1 else ""
    if t1_clean and DATE_START_RE.match(rel_clause) and t1_clean not in rel_clause:
        return False, "DATE_START_NO_TITLE"

    if not _has_strong_clause_anchor(rel_clause, title1=title1):
        return False, "NO_STRONG_ANCHOR"

    # SudachiPy（未導入環境では末尾助詞文字フォールバック）による丁寧助動詞・助詞止め＆末尾名詞品詞検証
    if _sudachi_tok is not None and SUDACHI_SPLIT_MODE is not None:
        ms = _sudachi_tok.tokenize(rel_clause, SUDACHI_SPLIT_MODE)
        if not ms:
            return False, "EMPTY_MORPHS"
        for m in ms:
            pos = m.part_of_speech()
            if pos[0] == "助動詞" and m.dictionary_form() in ("ます", "です"):
                return False, f"POLITE_AUX_IN_CLAUSE ({m.surface()})"
        last_pos = ms[-1].part_of_speech()[0]
        if last_pos == "助詞":
            return False, f"UNNATURAL_ENDING ({ms[-1].surface()})"
        if last_pos not in ("名詞", "代名詞", "接尾辞"):
            return False, f"NON_NOMINAL_ENDING ({last_pos}:{ms[-1].surface()})"
    else:
        if rel_clause.endswith(("は", "が", "を", "に", "で", "と", "へ", "か", "の", "から", "より")):
            return False, "UNNATURAL_ENDING"
        if re.search(
            r"(?:(?:[いきぎしじちぢにひびぴみりえけげせぜてでねへべぺめれ]|あり|なり|おり|き|し)(?:ます|ました|ません)|ですか|でしょうか)",
            rel_clause,
        ):
            return False, "POLITE_AUX_IN_CLAUSE"

    return True, "OK"


def is_valid_bridge_answer(ans: str, title1: str = "") -> bool:
    """Q1の答え（A1）が Q2 検索・統合用の「指定語（ブリッジ実体）」として適格か判定する。"""
    raw = normalize_text(ans).strip("『』「」〈〉《》")
    if len(raw) < 2 or len(raw) > 25:
        return False
    if raw in STOP_WORDS or ans in STOP_WORDS:
        return False
    if title1 and normalize_for_eval(raw) == normalize_for_eval(get_clean_title(title1)):
        return False
    if re.fullmatch(r"[0-9０-９一二三四五六七八九十百千万億兆年月日世紀年代人個回位度%％・\-ーA-Za-z\s\.]+", raw):
        if not re.search(r"[A-Za-z]{3,}", raw):
            return False
    if re.search(
        r"(年|月|日|世紀|年代|歳|才|人|名|個|本|枚|冊|台|件|位|回|度|倍|割|%|％|円|ドル|"
        r"メートル|キロ|トン|cm|mm|km|kg|g|平方|マイル|時間|分|秒)$",
        raw,
    ):
        return False
    if BAD_PREFIX_RE.search(raw) or BAD_SUFFIX_RE.search(raw):
        return False
    if "。" in raw or "、" in raw or re.search(r"(する|した|して|なる|なった|おり|あり|いる|いた|こと|もの)$", raw):
        return False
    return True


def _find_clean_bridge_span(
    q2_clean: str, replace_targets: List[str]
) -> Tuple[Optional[int], Optional[str], bool]:
    """単語の途中を誤置換しないよう境界検査付きで Q2 内のブリッジ位置を探索する。"""
    embedded_found = False
    for t in replace_targets:
        if not t or t not in q2_clean:
            continue
        is_bracketed = (t.startswith("『") and t.endswith("』")) or (t.startswith("「") and t.endswith("」"))
        start_pos = 0
        while True:
            idx = q2_clean.find(t, start_pos)
            if idx < 0:
                break
            if not is_bracketed:
                before = q2_clean[idx - 1] if idx > 0 else ""
                after = q2_clean[idx + len(t)] if idx + len(t) < len(q2_clean) else ""
                if (before and _CJK_ALNUM_CHAR_RE.match(before)) or (after and _CJK_ALNUM_CHAR_RE.match(after)):
                    embedded_found = True
                    start_pos = idx + 1
                    continue
            return idx, t, False
    return None, None, embedded_found


def bridge_substitute(
    q1: str,
    q2: str,
    bridge_entity: str,
    title1: str = "",
) -> Tuple[Optional[str], str]:
    """
    Hop 2 の質問文 (q2) 中に含まれる bridge_entity（またはその括弧付き表記）を、
    Hop 1 の質問から生成した連体修飾句に置換してマルチホップ質問を合成する。
    """
    rel_clause = relativize_question(q1, title1=title1, bridge_entity=bridge_entity)
    ok, reason = is_clean_relative_clause(rel_clause, title1=title1)
    if not ok:
        return None, f"RELATIVIZE_FAIL:{reason}"

    if not bridge_entity:
        return None, "BRIDGE_NOT_IN_Q2"

    raw_b = bridge_entity.strip("『』「」〈〉《》")
    q2_clean = normalize_text(q2)
    q2_clean = re.sub(
        rf"^『?「?{re.escape(raw_b)}』?」?について、\s*", "", q2_clean
    )

    replace_targets = [
        f"『{raw_b}』",
        f"「{raw_b}」",
        bridge_entity,
        raw_b,
    ]
    found_idx, target_in_q2, embedded_only = _find_clean_bridge_span(q2_clean, replace_targets)
    if found_idx is None or not target_in_q2:
        if embedded_only:
            return None, "BRIDGE_BOUNDARY_EMBEDDED"
        return None, "BRIDGE_NOT_IN_Q2"

    after_str = q2_clean[found_idx + len(target_in_q2) :]
    if rel_clause.endswith("場所") and after_str[:1] in ("の", "が", "は"):
        return None, "VAGUE_BASHO_COLLISION"

    multihop_q = (q2_clean[:found_idx] + rel_clause + after_str).strip()
    multihop_q = re.sub(r"。+$", "", multihop_q)
    if not multihop_q.endswith(("？", "?")):
        multihop_q += "？"

    if len(multihop_q) > 85:
        return None, "MULTIHOP_Q_TOO_LONG"

    if DOUBLE_PARTICLE_RE.search(multihop_q):
        return None, "DOUBLE_PARTICLE"

    if MULTI_SENTENCE_RE.search(multihop_q):
        return None, "MULTI_SENTENCE"

    if (
        multihop_q.count("（") != multihop_q.count("）")
        or multihop_q.count("(") != multihop_q.count(")")
        or multihop_q.count("「") != multihop_q.count("」")
        or multihop_q.count("『") != multihop_q.count("』")
    ):
        return None, "UNBALANCED_BRACKET"

    if multihop_q.count("、") >= 3 or multihop_q.count("の") >= 5:
        return None, "TOO_COMPLEX"

    if _count_topic_wa_particles(multihop_q) >= 2:
        return None, "DOUBLE_TOPIC_WA"

    return multihop_q, "OK"


# ==============================================================================
# 2ホップ排他条件チェック (Short-cut Filtering)
# ==============================================================================

def extract_q1_key_entities(
    q1: str,
    title1: str = "",
    bridge_entity: str = "",
) -> List[str]:
    """
    Q1 質問文中に含まれる固有アンカー（括弧囲み語や SudachiPy 固有名詞スパン）を抽出する。
    Chunk2 本文に Q1 側の固有アンカーが混入していると、Chunk2 単体でのショートカット解や
    文脈混線の恐れがあるため、排他チェックで除外する。
    """
    q1_norm = normalize_text(q1)
    if not q1_norm:
        return []

    raw_bridge = normalize_text(bridge_entity).strip("『』「」〈〉《》")
    clean_t1 = get_clean_title(title1) if title1 else ""

    entities: List[str] = []
    seen: Set[str] = set()

    def _add(cand: str) -> None:
        c = cand.strip("『』「」〈〉《》・ 　\t\n")
        if len(c) < 2:
            return
        if c == raw_bridge or (raw_bridge and (c in raw_bridge or raw_bridge in c)):
            return
        if clean_t1 and (c == clean_t1 or c in clean_t1):
            return
        if c in GENERIC_Q1_ENTITIES_EXCLUDE:
            return
        if re.fullmatch(r"[0-9０-９\-ー\.]+", c):
            return
        if c not in seen:
            seen.add(c)
            entities.append(c)

    for m in re.finditer(r"[『「]([^『「』」]{2,30})[』」]", q1_norm):
        _add(m.group(1))

    used_sudachi = False
    if _sudachi_tok is not None and SUDACHI_SPLIT_MODE is not None:
        try:
            morphemes = _sudachi_tok.tokenize(q1_norm, SUDACHI_SPLIT_MODE)
            buf: List[str] = []
            for m in morphemes:
                pos = m.part_of_speech()
                if pos and len(pos) >= 2 and pos[0] == "名詞" and pos[1] == "固有名詞":
                    buf.append(m.surface())
                else:
                    if buf:
                        _add("".join(buf))
                        buf.clear()
            if buf:
                _add("".join(buf))
            used_sudachi = True
        except Exception:
            used_sudachi = False

    if not used_sudachi:
        for m in re.finditer(r"[一-龠々ァ-ヶーA-Za-z0-9・]{4,30}", q1_norm):
            span = m.group(0)
            if any(p in span for p in ("誰", "何", "どこ", "いつ", "どれ")):
                continue
            _add(span)

    return entities


def check_2hop_exclusion(
    title1: str,
    context1: str,
    title2: str,
    context2: str,
    final_answer: str,
    bridge_entity: str,
    multihop_q: Optional[str] = None,
    q1_question: Optional[str] = None,
) -> Tuple[bool, str]:
    """1チャンクだけで解けてしまうショートカット問題を機械的に排除する。"""
    ans_clean = normalize_text(final_answer)
    if not ans_clean:
        return False, "EMPTY_ANSWER"

    b_clean = normalize_text(bridge_entity)
    if not b_clean:
        return False, "EMPTY_BRIDGE"

    if normalize_for_eval(ans_clean) == normalize_for_eval(b_clean):
        return False, "SELF_LOOP_BRIDGE_EQUALS_ANSWER"

    raw_b = b_clean.strip("『』「」〈〉《》")
    raw_a = ans_clean.strip("『』「」〈〉《》")
    if raw_b in raw_a or raw_a in raw_b:
        return False, "BRIDGE_OVERLAPS_ANSWER"

    t1_clean = get_clean_title(title1)
    if t1_clean and normalize_for_eval(ans_clean) == normalize_for_eval(t1_clean):
        return False, "ANSWER_EQUALS_TITLE1"

    if ans_clean in context1 or (len(raw_a) >= 2 and raw_a in context1):
        return False, "ANSWER_SHORTCUT_IN_CHUNK1"

    if t1_clean and t1_clean in context2:
        return False, "TITLE1_SHORTCUT_IN_CHUNK2"

    if q1_question:
        for ent in extract_q1_key_entities(q1_question, title1, bridge_entity):
            if ent in context2:
                return False, "Q1_ENTITY_SHORTCUT_IN_CHUNK2"

    if b_clean not in context1 and raw_b not in context1:
        return False, "BRIDGE_ENTITY_NOT_IN_CHUNK1"

    if b_clean not in context2 and raw_b not in context2:
        return False, "BRIDGE_ENTITY_NOT_IN_CHUNK2"

    if multihop_q and (ans_clean in multihop_q or (len(raw_a) >= 2 and normalize_for_eval(raw_a) in normalize_for_eval(multihop_q))):
        return False, "ANSWER_LEAK_IN_MULTIHOP_Q"

    if multihop_q and len(raw_b) >= 2 and normalize_for_eval(raw_b) in normalize_for_eval(multihop_q):
        return False, "BRIDGE_ENTITY_LEAK_IN_MULTIHOP_Q"

    return True, "PASS"


# ==============================================================================
# Q1 と Q2 の統合ロジック (Hash-Join + 連体修飾置換 + 2ホップ排他)
# ==============================================================================

def _extract_qa_fields(rec: Dict[str, Any]) -> Dict[str, Any]:
    raw_title = rec.get("clean_title") or rec.get("title") or rec.get("article_title") or ""
    target_word = normalize_text(rec.get("target_word", ""))
    raw_target = normalize_text(rec.get("raw_target_word", "")) or target_word.strip("『』「」〈〉《》")
    return {
        "chunk_id": rec.get("chunk_id"),
        "title": get_clean_title(raw_title),
        "raw_title": raw_title,
        "text": normalize_text(rec.get("text") or rec.get("context") or rec.get("chunk_text") or ""),
        "evidence": normalize_text(rec.get("evidence", "")),
        "question": normalize_text(rec.get("question", "")),
        "answer": normalize_text(rec.get("answer", "")),
        "target_word": target_word,
        "raw_target_word": raw_target,
        "qag_mean_logprob": rec.get("qag_mean_logprob"),
        "q2_mean_logprob": rec.get("q2_mean_logprob"),
        "reader_char_f1": rec.get("reader_char_f1"),
        "reader_mean_logprob": rec.get("reader_mean_logprob"),
        "ruri_reranker_score": rec.get("ruri_reranker_score"),
    }


def integrate_q1_and_q2(
    q1_list: List[Dict[str, Any]],
    q2_list: List[Dict[str, Any]],
    max_pairs_per_q1: int = 3,
    max_pairs_per_q2: int = 3,
    max_pairs_per_bridge: int = 25,
    max_candidates: int = 50000,
    seed: int = 42,
) -> Tuple[List[Dict[str, Any]], Counter]:
    """
    Gold Q1（single_hop_gold_qa.jsonl）と Gold Q2（q2_gold_qa.jsonl）を
    ブリッジ実体（A1 == raw_target_word）で統合し、連体修飾置換・2ホップ排他・
    MuSiQue S4 多様性キャップを適用する。
    """
    rng = random.Random(seed)
    stats = Counter()
    stats["input_q1_count"] = len(q1_list)
    stats["input_q2_count"] = len(q2_list)

    # 1. Q1 側の連体修飾可否・ブリッジ適格性チェック ＆ raw_a1 でハッシュインデックス化
    raw_a1_to_q1s: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in q1_list:
        q1 = _extract_qa_fields(r)
        rel = relativize_question(q1["question"], title1=q1["title"], bridge_entity=q1["answer"])
        ok_rel, rel_reason = is_clean_relative_clause(rel, title1=q1["title"])
        if not ok_rel:
            stats[f"q1_skip_{rel_reason.split()[0]}"] += 1
            continue
        if not is_valid_bridge_answer(q1["answer"], q1["title"]):
            stats["q1_skip_invalid_bridge_answer"] += 1
            continue
        raw_a1 = q1["answer"].strip("『』「」〈〉《》")
        raw_a1_to_q1s[raw_a1].append(q1)
        stats["valid_bridge_q1_count"] += 1

    # バケット内と Q2 側の順序を偏りなくシャッフル
    for bucket in raw_a1_to_q1s.values():
        rng.shuffle(bucket)

    q2_norm_list = [_extract_qa_fields(r) for r in q2_list]
    rng.shuffle(q2_norm_list)

    candidates: List[Dict[str, Any]] = []
    seen_pairs: Set[Tuple[Any, Any, str, str]] = set()
    seen_multihop_qs: Set[str] = set()
    q1_used_counts: Counter = Counter()
    bridge_used_counts: Counter = Counter()

    for q2 in q2_norm_list:
        raw_target = q2["raw_target_word"]
        target_surface = q2["target_word"] or raw_target
        if not raw_target or raw_target not in raw_a1_to_q1s:
            stats["q2_no_matching_q1"] += 1
            continue
        if max_pairs_per_bridge > 0 and bridge_used_counts[raw_target] >= max_pairs_per_bridge:
            stats["skip_bridge_diversity_cap"] += 1
            continue

        title2 = q2["title"]
        c2_id = q2["chunk_id"]
        c2_text = q2["text"]
        q2_q = q2["question"]
        a2 = q2["answer"]

        paired_for_q2 = 0
        for q1 in raw_a1_to_q1s[raw_target]:
            if max_pairs_per_bridge > 0 and bridge_used_counts[raw_target] >= max_pairs_per_bridge:
                break
            q1_key = (q1["chunk_id"], q1["question"])
            if q1_used_counts[q1_key] >= max_pairs_per_q1:
                continue

            title1 = q1["title"]
            c1_id = q1["chunk_id"]
            if title1 == title2 or (c1_id is not None and c1_id == c2_id):
                stats["skip_same_article_or_chunk"] += 1
                continue

            pair_key = (c1_id, c2_id, q1["question"], q2_q)
            if pair_key in seen_pairs:
                continue

            multihop_q, b_reason = bridge_substitute(q1["question"], q2_q, target_surface, title1=title1)
            if not multihop_q:
                stats[f"skip_{b_reason.split(':')[0]}"] += 1
                continue

            is_valid, ex_reason = check_2hop_exclusion(
                title1,
                q1["text"],
                title2,
                c2_text,
                a2,
                target_surface,
                multihop_q=multihop_q,
                q1_question=q1["question"],
            )
            if not is_valid:
                stats[f"skip_{ex_reason}"] += 1
                continue

            if multihop_q in seen_multihop_qs:
                stats["skip_duplicate_multihop_q"] += 1
                continue

            seen_pairs.add(pair_key)
            seen_multihop_qs.add(multihop_q)
            q1_used_counts[q1_key] += 1
            bridge_used_counts[raw_target] += 1
            paired_for_q2 += 1

            candidates.append({
                "multihop_question": multihop_q,
                "final_answer": a2,
                "bridge_entity": target_surface,
                "raw_bridge_entity": raw_target,
                "primary_chunk_id": c2_id,
                "supporting_chunk_ids": [c1_id, c2_id],
                "hop1": {
                    "title": title1,
                    "chunk_id": c1_id,
                    "question": q1["question"],
                    "evidence": q1["evidence"],
                    "text": q1["text"],
                    "answer": q1["answer"],
                    "qag_mean_logprob": q1.get("qag_mean_logprob"),
                    "reader_char_f1": q1.get("reader_char_f1"),
                    "ruri_reranker_score": q1.get("ruri_reranker_score"),
                },
                "hop2": {
                    "title": title2,
                    "chunk_id": c2_id,
                    "target_word": target_surface,
                    "question": q2_q,
                    "evidence": q2["evidence"],
                    "text": c2_text,
                    "answer": a2,
                    "q2_mean_logprob": q2.get("q2_mean_logprob"),
                    "reader_char_f1": q2.get("reader_char_f1"),
                    "reader_mean_logprob": q2.get("reader_mean_logprob"),
                    "ruri_reranker_score": q2.get("ruri_reranker_score"),
                },
            })
            stats["candidates_synthesized"] += 1

            if paired_for_q2 >= max_pairs_per_q2:
                break
            if len(candidates) >= max_candidates:
                break
        if len(candidates) >= max_candidates:
            break

    return candidates, stats


def synthesize_multihop_candidates(
    single_hop_qa_list: List[Dict[str, Any]],
    max_pairs_per_q1: int = 3,
    max_pairs_per_hop2: int = 3,
    max_pairs_per_bridge: int = 25,
    max_candidates: int = 50000,
    seed: int = 42,
) -> Tuple[List[Dict[str, Any]], Counter]:
    """
    フォールバック / 補完用: single_hop_gold_qa.jsonl 同士を
    記事タイトル一致でハッシュ結合してマルチホップ候補を合成する。
    """
    rng = random.Random(seed)
    stats = Counter()
    normalized = [_extract_qa_fields(r) for r in single_hop_qa_list]
    stats["input_single_hop_qa"] = len(normalized)

    answer_index: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for qa in normalized:
        rel = relativize_question(qa["question"], title1=qa["title"], bridge_entity=qa["answer"])
        ok_rel, rel_reason = is_clean_relative_clause(rel, title1=qa["title"])
        if not ok_rel:
            stats[f"q1_skip_{rel_reason.split()[0]}"] += 1
            continue
        if not is_valid_bridge_answer(qa["answer"], qa["title"]):
            stats["q1_skip_invalid_bridge_answer"] += 1
            continue
        ans = qa["answer"].strip("『』「」〈〉《》")
        answer_index[ans].append(qa)

    for bucket in answer_index.values():
        rng.shuffle(bucket)

    hop2_list = list(normalized)
    rng.shuffle(hop2_list)

    candidates: List[Dict[str, Any]] = []
    seen_pairs: Set[Tuple[Any, Any, str, str]] = set()
    seen_multihop_qs: Set[str] = set()
    q1_used_counts: Counter = Counter()
    bridge_used_counts: Counter = Counter()

    for qa2 in hop2_list:
        title2 = qa2["title"]
        q2 = qa2["question"]
        final_answer = qa2["answer"]
        context2 = qa2["text"]
        chunk_id2 = qa2["chunk_id"]

        if not title2 or title2 not in answer_index or title2 not in q2:
            continue
        if max_pairs_per_bridge > 0 and bridge_used_counts[title2] >= max_pairs_per_bridge:
            stats["skip_bridge_diversity_cap"] += 1
            continue

        paired_for_this_hop2 = 0
        for qa1 in answer_index[title2]:
            if max_pairs_per_bridge > 0 and bridge_used_counts[title2] >= max_pairs_per_bridge:
                break
            q1_key = (qa1["chunk_id"], qa1["question"])
            if q1_used_counts[q1_key] >= max_pairs_per_q1:
                continue

            title1 = qa1["title"]
            chunk_id1 = qa1["chunk_id"]

            if title1 == title2 or (chunk_id1 is not None and chunk_id1 == chunk_id2):
                stats["skip_same_article_or_chunk"] += 1
                continue

            pair_key = (chunk_id1, chunk_id2, qa1["question"], q2)
            if pair_key in seen_pairs:
                continue

            q1 = qa1["question"]
            context1 = qa1["text"]
            bridge_entity = title2

            multihop_q, b_reason = bridge_substitute(q1, q2, bridge_entity, title1=title1)
            if not multihop_q:
                stats[f"skip_{b_reason.split(':')[0]}"] += 1
                continue

            is_valid, ex_reason = check_2hop_exclusion(
                title1,
                context1,
                title2,
                context2,
                final_answer,
                bridge_entity,
                multihop_q=multihop_q,
                q1_question=q1,
            )
            if not is_valid:
                stats[f"skip_{ex_reason}"] += 1
                continue

            if multihop_q in seen_multihop_qs:
                stats["skip_duplicate_multihop_q"] += 1
                continue

            seen_pairs.add(pair_key)
            seen_multihop_qs.add(multihop_q)
            q1_used_counts[q1_key] += 1
            bridge_used_counts[title2] += 1
            paired_for_this_hop2 += 1

            candidates.append({
                "multihop_question": multihop_q,
                "final_answer": final_answer,
                "bridge_entity": bridge_entity,
                "raw_bridge_entity": title2,
                "primary_chunk_id": chunk_id2,
                "supporting_chunk_ids": [chunk_id1, chunk_id2],
                "hop1": {
                    "title": title1,
                    "chunk_id": chunk_id1,
                    "question": q1,
                    "evidence": qa1["evidence"],
                    "text": context1,
                    "answer": qa1["answer"],
                },
                "hop2": {
                    "title": title2,
                    "chunk_id": chunk_id2,
                    "target_word": bridge_entity,
                    "question": q2,
                    "evidence": qa2["evidence"],
                    "text": context2,
                    "answer": final_answer,
                },
            })
            stats["candidates_synthesized"] += 1

            if paired_for_this_hop2 >= max_pairs_per_hop2:
                break
            if len(candidates) >= max_candidates:
                break
        if len(candidates) >= max_candidates:
            break

    return candidates, stats


# ==============================================================================
# QA Reader による 2ホップ結合検算 & オプション Ruri メタスコア記録
# ==============================================================================

def evaluate_3step_verification_record(
    pred_c1: str,
    pred_c2: str,
    pred_c12: str,
    final_answer: str,
    max_single_f1: float = 0.50,
    min_combined_f1: float = 0.80,
    c12_logprob: float = 0.0,
    min_combined_logprob: float = -0.40,
    require_c2_reader_fail: bool = False,
) -> Tuple[bool, Dict[str, Any]]:
    """
    QA Reader によるマルチホップ成立検算を行う。
    - C1 単体不可 (f1_c1 < max_single_f1 かつ 非包含)
    - C1 + C2 結合正答 (f1_c12 >= min_combined_f1 または 包含一致&>=0.70)
      かつ reader_c12_mean_logprob >= min_combined_logprob
    - require_c2_reader_fail=True 時は C2 単体での推測抽出も不可にする（デフォルト時も
      strict_c2_blind_passed として厳格合格フラグを記録し、別ファイルに保存する）。
    """
    _, _, f1_c1 = compute_char_f1(pred_c1, final_answer)
    _, _, f1_c2 = compute_char_f1(pred_c2, final_answer)
    _, _, f1_c12 = compute_char_f1(pred_c12, final_answer)

    g_norm = normalize_for_eval(final_answer)
    p1_norm = normalize_for_eval(pred_c1)
    p2_norm = normalize_for_eval(pred_c2)
    p12_norm = normalize_for_eval(pred_c12)

    c1_num_mismatch = has_numeric_mismatch(p1_norm, g_norm)
    c2_num_mismatch = has_numeric_mismatch(p2_norm, g_norm)
    c12_num_mismatch = has_numeric_mismatch(p12_norm, g_norm)

    c1_fails_as_expected = (not ((f1_c1 >= max_single_f1) or bool(g_norm and g_norm in p1_norm))) or c1_num_mismatch
    c2_fails_as_expected = (not ((f1_c2 >= max_single_f1) or bool(g_norm and g_norm in p2_norm))) or c2_num_mismatch
    c12_contained = bool(g_norm and p12_norm and (g_norm in p12_norm or p12_norm in g_norm))
    c12_f1_ok = ((f1_c12 >= min_combined_f1) or (c12_contained and f1_c12 >= 0.70)) and (not c12_num_mismatch)
    c12_logprob_ok = bool(c12_logprob >= min_combined_logprob)
    c12_succeeds = c12_f1_ok and c12_logprob_ok

    strict_3step_passed = c1_fails_as_expected and c2_fails_as_expected and c12_succeeds

    failed_reasons = []
    if not c1_fails_as_expected:
        failed_reasons.append("SOLVABLE_WITH_CHUNK1_ONLY")
    if require_c2_reader_fail and not c2_fails_as_expected:
        failed_reasons.append("SOLVABLE_WITH_CHUNK2_ONLY")
    if not c12_f1_ok:
        failed_reasons.append("UNSOLVABLE_WITH_BOTH_CHUNKS")
    elif not c12_logprob_ok:
        failed_reasons.append("LOW_LOGPROB_WITH_BOTH_CHUNKS")

    passed = len(failed_reasons) == 0
    metrics = {
        "pred_c1": pred_c1,
        "pred_c2": pred_c2,
        "pred_c12": pred_c12,
        "f1_c1": round(float(f1_c1), 4),
        "f1_c2": round(float(f1_c2), 4),
        "f1_c12": round(float(f1_c12), 4),
        "reader_c12_mean_logprob": round(float(c12_logprob), 4),
        "c1_insufficient_ok": c1_fails_as_expected,
        "c2_insufficient_ok": c2_fails_as_expected,
        "c12_f1_ok": c12_f1_ok,
        "c12_logprob_ok": c12_logprob_ok,
        "c12_solvable_ok": c12_succeeds,
        "strict_c2_blind_passed": strict_3step_passed,
        "verify_passed": passed,
        "verify_reject_reasons": failed_reasons,
    }
    return passed, metrics


def _build_reader_chat_prompt(
    tokenizer: Any,
    title: str,
    context: str,
    question: str,
    max_input_tokens: int,
) -> Optional[str]:
    conv = [
        {"role": "system", "content": READER_SYSTEM_PROMPT},
        {"role": "user", "content": build_reader_user_prompt(title, context, question)},
    ]
    p_str = tokenizer.apply_chat_template(conv, tokenize=False, add_generation_prompt=True)
    if len(tokenizer.encode(p_str, add_special_tokens=False)) > max_input_tokens:
        return None
    return p_str


def run_vllm_3step_verification(
    candidates: List[Dict[str, Any]],
    reader_model_path: str,
    runtime_cfg: Dict[str, Any],
    max_single_f1: float = 0.50,
    min_combined_f1: float = 0.80,
    min_combined_logprob: float = -0.40,
    require_c2_reader_fail: bool = False,
    enable_c21_fallback: bool = True,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Counter]:
    from vllm import SamplingParams
    from transformers import AutoTokenizer

    stats = Counter()
    if not candidates:
        return [], [], stats

    max_model_len = max(int(runtime_cfg.get("max_model_len", 2048)), 2048)
    max_input_tokens = max_model_len - 80
    print(f"\n[Verify] QA Reader Champion モデルをロード中: {reader_model_path} (max_model_len={max_model_len})")
    tokenizer = AutoTokenizer.from_pretrained(reader_model_path, trust_remote_code=True)
    llm = create_vllm_engine(reader_model_path, runtime_cfg, max_model_len=max_model_len)

    sampling_params = SamplingParams(
        temperature=0.0,
        max_tokens=64,
        logprobs=1,
    )

    batch_size = max(runtime_cfg["batch_size"] // 3, 64)
    gold_multihop: List[Dict[str, Any]] = []
    all_checked: List[Dict[str, Any]] = []
    t0 = time.time()

    for start in range(0, len(candidates), batch_size):
        batch = candidates[start : start + batch_size]
        safe_cands: List[Dict[str, Any]] = []
        prompts: List[str] = []

        for cand in batch:
            h1, h2 = cand["hop1"], cand["hop2"]
            q_m = cand["multihop_question"]
            c12_title = f"{h1['title']} / {h2['title']}"
            c12_ctx = f"【記事1: {h1['title']}】\n{h1['text']}\n\n【記事2: {h2['title']}】\n{h2['text']}"

            triple_prompts: List[str] = []
            too_long = False
            for t_arg, ctx_arg in (
                (h1["title"], h1["text"]),
                (h2["title"], h2["text"]),
                (c12_title, c12_ctx),
            ):
                p_str = _build_reader_chat_prompt(tokenizer, t_arg, ctx_arg, q_m, max_input_tokens)
                if p_str is None:
                    too_long = True
                    break
                triple_prompts.append(p_str)

            if too_long:
                rec = dict(cand)
                rec["reader_verify"] = {
                    "verify_passed": False,
                    "strict_c2_blind_passed": False,
                    "verify_reject_reasons": ["PROMPT_TOO_LONG"],
                }
                all_checked.append(rec)
                continue

            safe_cands.append(cand)
            prompts.extend(triple_prompts)

        outputs = llm.generate(prompts, sampling_params, use_tqdm=False) if prompts else []

        for idx, cand in enumerate(safe_cands):
            out_c1 = outputs[idx * 3].outputs[0]
            out_c2 = outputs[idx * 3 + 1].outputs[0]
            out_c12 = outputs[idx * 3 + 2].outputs[0]

            pred_c1 = normalize_text(out_c1.text)
            pred_c2 = normalize_text(out_c2.text)
            pred_c12 = normalize_text(out_c12.text)
            c12_logp = (
                out_c12.cumulative_logprob / max(len(out_c12.token_ids), 1)
                if out_c12.cumulative_logprob is not None
                else -999.0
            )

            passed, metrics = evaluate_3step_verification_record(
                pred_c1,
                pred_c2,
                pred_c12,
                cand["final_answer"],
                max_single_f1=max_single_f1,
                min_combined_f1=min_combined_f1,
                c12_logprob=c12_logp,
                min_combined_logprob=min_combined_logprob,
                require_c2_reader_fail=require_c2_reader_fail,
            )

            rec = dict(cand)
            rec["reader_verify"] = metrics
            all_checked.append(rec)

            if passed:
                stats["verify_pass"] += 1
                if metrics["strict_c2_blind_passed"]:
                    stats["strict_c2_blind_pass"] += 1
                gold_multihop.append(rec)

        done = min(start + batch_size, len(candidates))
        eta_str = format_progress_eta(done, len(candidates), time.time() - t0)
        print(
            f"  [Verify] {done:,}/{len(candidates):,} 件検算 ({eta_str}) "
            f"| Gold合格: {stats['verify_pass']:,} | 厳格C2盲検合格: {stats['strict_c2_blind_pass']:,}"
        )

    # Pass 2: C1単体不可を満たすのに [C1, C2] 順の先頭バイアスで落ちた候補に [C2, C1] 順序追試を実行
    if enable_c21_fallback:
        swap_targets = [
            rec for rec in all_checked
            if not rec["reader_verify"].get("verify_passed")
            and "PROMPT_TOO_LONG" not in rec["reader_verify"].get("verify_reject_reasons", [])
            and rec["reader_verify"].get("c1_insufficient_ok", False)
            and not rec["reader_verify"].get("c12_solvable_ok", False)
        ]
        if swap_targets:
            swap_recs: List[Dict[str, Any]] = []
            swap_prompts: List[str] = []
            for rec in swap_targets:
                h1, h2 = rec["hop1"], rec["hop2"]
                c21_title = f"{h2['title']} / {h1['title']}"
                c21_ctx = f"【記事1: {h2['title']}】\n{h2['text']}\n\n【記事2: {h1['title']}】\n{h1['text']}"
                p_swap = _build_reader_chat_prompt(
                    tokenizer, c21_title, c21_ctx, rec["multihop_question"], max_input_tokens
                )
                if p_swap is not None:
                    swap_recs.append(rec)
                    swap_prompts.append(p_swap)

            swap_outputs = llm.generate(swap_prompts, sampling_params, use_tqdm=False) if swap_prompts else []
            rescued = 0
            for rec, out_swap in zip(swap_recs, swap_outputs):
                rv_prev = rec["reader_verify"]
                o_s = out_swap.outputs[0]
                pred_c21 = normalize_text(o_s.text)
                c21_logp = (
                    o_s.cumulative_logprob / max(len(o_s.token_ids), 1)
                    if o_s.cumulative_logprob is not None
                    else -999.0
                )
                passed_s, metrics_s = evaluate_3step_verification_record(
                    rv_prev["pred_c1"],
                    rv_prev["pred_c2"],
                    pred_c21,
                    rec["final_answer"],
                    max_single_f1=max_single_f1,
                    min_combined_f1=min_combined_f1,
                    c12_logprob=c21_logp,
                    min_combined_logprob=min_combined_logprob,
                    require_c2_reader_fail=require_c2_reader_fail,
                )
                if passed_s:
                    metrics_s["order_swapped_c12_pass"] = True
                    metrics_s["pred_c12_forward"] = rv_prev.get("pred_c12", "")
                    metrics_s["f1_c12_forward"] = rv_prev.get("f1_c12", 0.0)
                    rec["reader_verify"] = metrics_s
                    gold_multihop.append(rec)
                    rescued += 1
            print(f"  [Verify Pass2] 順序入れ替え [C2, C1] 追試: {rescued:,}/{len(swap_targets):,} 件救済")

    # Pass 1 + Pass 2 を統合した最終統計を集計
    stats = Counter()
    for rec in all_checked:
        rv = rec["reader_verify"]
        if rv.get("strict_c2_blind_passed"):
            stats["strict_c2_blind_pass"] += 1
        if rv.get("verify_passed"):
            stats["verify_pass"] += 1
            if rv.get("order_swapped_c12_pass"):
                stats["verify_pass_swapped_fallback"] += 1
            else:
                stats["verify_pass_forward"] += 1
        else:
            for reason in rv.get("verify_reject_reasons", []):
                stats[f"fail_{reason}"] += 1

    elapsed = time.time() - t0
    print(
        f"[Verify] 完了 ({elapsed:.1f}s) -> Gold合格: {len(gold_multihop):,}/{len(candidates):,} 件 "
        f"(うち厳格C2盲検合格: {stats['strict_c2_blind_pass']:,} 件, "
        f"順序追試救済: {stats['verify_pass_swapped_fallback']:,} 件)"
    )
    cleanup_vllm_memory(llm)
    return gold_multihop, all_checked, stats


def annotate_multihop_ruri_scores(
    records: List[Dict[str, Any]],
    runtime_cfg: Optional[Dict[str, Any]] = None,
) -> None:
    """
    --use_reranker 指定時、マルチホップ質問に対する C1 / C2 それぞれの Ruri スコアを
    参考メタデータ（RAG検索難易度の分析指標）として記録する（足切りには使用しない）。
    """
    if not records:
        return

    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        use_bf16 = (runtime_cfg or {}).get("dtype") == "bfloat16"
        dtype = torch.bfloat16 if use_bf16 else torch.float16
    else:
        dtype = torch.float32

    batch_size = max(int((runtime_cfg or {}).get("reranker_batch_size", 16)) // 2, 8)
    print(f"\n[Metadata] Ruri Reranker ({RURI_RERANKER_ID}) で各ホップ関連度スコアを記録中...")
    tokenizer = AutoTokenizer.from_pretrained(RURI_RERANKER_ID, revision=RURI_RERANKER_REV)
    model = AutoModelForSequenceClassification.from_pretrained(
        RURI_RERANKER_ID, revision=RURI_RERANKER_REV, torch_dtype=dtype
    ).to(device).eval()

    t0 = time.time()
    with torch.inference_mode():
        for i in range(0, len(records), batch_size):
            batch = records[i : i + batch_size]
            queries: List[str] = []
            passages: List[str] = []
            for rec in batch:
                qm = rec["multihop_question"]
                h1, h2 = rec["hop1"], rec["hop2"]
                queries.extend([qm, qm])
                passages.extend([
                    f"{h1['title']}\n{h1['text']}",
                    f"{h2['title']}\n{h2['text']}",
                ])

            tok = tokenizer(
                queries, passages, padding=True, truncation=True, max_length=512, return_tensors="pt"
            ).to(device)
            logits = model(**tok).logits.float()
            if torch.isnan(logits).any() and dtype != torch.float32:
                model = model.to(torch.float32)
                dtype = torch.float32
                logits = model(**tok).logits.float()

            raw_scores = logits[:, 0] if logits.shape[-1] == 1 else logits[:, -1]
            probs = torch.sigmoid(raw_scores).cpu().tolist()

            for idx, rec in enumerate(batch):
                s1 = round(float(probs[idx * 2]), 4)
                s2 = round(float(probs[idx * 2 + 1]), 4)
                rec["ruri_hop_scores"] = {
                    "c1_score": s1,
                    "c2_score": s2,
                    "min_score": round(min(s1, s2), 4),
                    "max_score": round(max(s1, s2), 4),
                }

    del model, tokenizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print(f"[Metadata] Ruri スコア付与完了 ({time.time() - t0:.1f}s)")


def compute_question_perplexity_batch(
    questions: List[str],
    model: Any,
    tokenizer: Any,
    batch_size: int = 64,
) -> List[float]:
    """
    Qwen3.5-0.8B を用いて、合成マルチホップ質問文の Perplexity（文法的自然度スコア）を計算する。
    値が低いほど日本語として自然で流暢な疑問文であることを意味する (MQA-QG方式)。
    """
    import torch

    model.eval()
    ppls: List[float] = []
    if not questions:
        return ppls

    prefix_len = len(tokenizer.encode("質問: ", add_special_tokens=False))
    bos_id = getattr(tokenizer, "bos_token_id", None)
    loss_fct = torch.nn.CrossEntropyLoss(reduction="none")
    with torch.inference_mode():
        for i in range(0, len(questions), batch_size):
            batch_qs = [f"質問: {q}" for q in questions[i : i + batch_size]]
            enc = tokenizer(
                batch_qs,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=128,
            ).to(model.device)
            input_ids = enc["input_ids"]
            attention_mask = enc["attention_mask"]

            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            logits = outputs.logits[:, :-1, :].float().contiguous()
            labels = input_ids[:, 1:].contiguous()
            mask = attention_mask[:, 1:].contiguous().float()

            # 固定接頭辞 "質問: " の損失を除外し、質問文本体のトークンのみで PPL を算出する
            if prefix_len > 0:
                for r_idx in range(mask.size(0)):
                    non_pad = (attention_mask[r_idx] > 0).nonzero(as_tuple=True)[0]
                    if len(non_pad) > 0:
                        start_idx = int(non_pad[0].item())
                        bos_shift = 1 if (bos_id is not None and int(input_ids[r_idx, start_idx].item()) == int(bos_id)) else 0
                        skip_end = start_idx + bos_shift + max(prefix_len - 1, 0)
                        if len(non_pad) > bos_shift + prefix_len and skip_end > 0:
                            mask[r_idx, :skip_end] = 0.0

            token_losses = (
                loss_fct(logits.view(-1, logits.size(-1)), labels.view(-1))
                .view(labels.size())
                * mask
            )
            seq_lengths = mask.sum(dim=1).clamp(min=1.0)
            seq_nll = token_losses.sum(dim=1) / seq_lengths
            ppls.extend(torch.exp(seq_nll).detach().cpu().tolist())
    return ppls


def load_reference_questions(path: str) -> List[str]:
    """JEMHopQA (.json 配列) および JSONL の両方から参照用の質問文リストを読み込む。"""
    with open(path, "r", encoding="utf-8") as f:
        raw_text = f.read().strip()
    if not raw_text:
        return []

    rows: List[Any] = []
    try:
        parsed = json.loads(raw_text)
        if isinstance(parsed, list):
            rows = parsed
        elif isinstance(parsed, dict):
            for key in ("data", "questions", "items"):
                if isinstance(parsed.get(key), list):
                    rows = parsed[key]
                    break
    except json.JSONDecodeError:
        for line in raw_text.splitlines():
            line = line.strip()
            if line:
                rows.append(json.loads(line))

    qs: List[str] = []
    for r in rows:
        if isinstance(r, str):
            q = normalize_text(r)
        elif isinstance(r, dict):
            q = normalize_text(r.get("question") or r.get("multihop_question") or "")
        else:
            q = ""
        if q:
            qs.append(q)
    return qs


def auto_resolve_jemhopqa_reference(
    reference_arg: Optional[str],
    cache_dir: str = ".",
) -> Optional[str]:
    """JEMHopQA などの PPL 参照データパスを解決し、未配置なら公式 GitHub から自動取得する。"""
    if reference_arg is not None and reference_arg.strip().lower() in ("none", "off", ""):
        return None

    if reference_arg and reference_arg.strip().lower() not in ("jemhopqa", "auto"):
        if os.path.exists(reference_arg):
            return os.path.abspath(reference_arg)
        raise FileNotFoundError(f"指定された PPL 参照ファイルが見つかりません: {reference_arg}")

    candidates = [
        "jemhopqa_train.json",
        "JEMHopQA/corpus/train.json",
        "/content/jemhopqa_train.json",
        "/content/JEMHopQA/corpus/train.json",
        os.path.join(cache_dir or ".", "jemhopqa_train.json"),
        "/content/drive/MyDrive/generate_eval_data/JEMHopQA/corpus/train.json",
        "/content/drive/MyDrive/JEMHopQA/corpus/train.json",
        "/content/drive/MyDrive/5_大規模言語モデル2026/2/JEMHopQA/corpus/train.json",
        "g:/マイドライブ/5_大規模言語モデル2026/2/JEMHopQA/corpus/train.json",
    ]
    for p in candidates:
        if os.path.exists(p):
            print(f"[*] 自動検出 (JEMHopQA PPL参照データ): {os.path.abspath(p)}")
            return os.path.abspath(p)

    # 公式 GitHub (aiishii/JEMHopQA) から corpus/train.json を自動取得してキャッシュ
    save_base = cache_dir if (cache_dir and os.path.isdir(cache_dir)) else ("/content" if os.path.isdir("/content") else ".")
    save_path = os.path.abspath(os.path.join(save_base, "jemhopqa_train.json"))
    for url in JEMHOPQA_TRAIN_URLS:
        try:
            print(f"[PPL Filter] JEMHopQA を公式リポジトリから取得中: {url}")
            req = urllib.request.Request(url, headers={"User-Agent": "python-urllib/3"})
            with urllib.request.urlopen(req, timeout=30) as resp:
                payload = resp.read().decode("utf-8")
            parsed = json.loads(payload)
            if isinstance(parsed, list) and len(parsed) > 0 and isinstance(parsed[0], dict) and "question" in parsed[0]:
                with open(save_path, "w", encoding="utf-8") as wf:
                    wf.write(payload)
                print(f"[*] JEMHopQA 取得完了 ({len(parsed):,} 件) -> {save_path}")
                return save_path
        except Exception as exc:
            print(f"    [!] 取得失敗 ({url}): {exc}")

    return None


def filter_records_by_ppl_values(
    records: List[Dict[str, Any]],
    ppls: List[float],
    max_ppl: Optional[float] = None,
    drop_top_pct: float = 0.0,
) -> Tuple[List[Dict[str, Any]], Counter, Optional[float]]:
    """計算済み Perplexity に基づいて不自然な質問文（高PPL外れ値）を機械的に除外する。"""
    stats = Counter()
    for rec, ppl in zip(records, ppls):
        rec["question_ppl"] = round(float(ppl), 4)

    eff_threshold = max_ppl
    if eff_threshold is None and drop_top_pct > 0.0 and len(ppls) >= 20:
        sorted_ppls = sorted(ppls)
        keep_ratio = max(0.0, min(1.0, 1.0 - drop_top_pct / 100.0))
        cut_idx = min(len(sorted_ppls) - 1, max(0, int(len(sorted_ppls) * keep_ratio)))
        eff_threshold = float(sorted_ppls[cut_idx])

    if eff_threshold is None:
        stats["ppl_kept"] = len(records)
        return list(records), stats, None

    kept: List[Dict[str, Any]] = []
    for rec in records:
        if rec["question_ppl"] <= eff_threshold:
            rec["ppl_filter_ok"] = True
            kept.append(rec)
            stats["ppl_kept"] += 1
        else:
            rec["ppl_filter_ok"] = False
            stats["ppl_filtered_out"] += 1
    return kept, stats, round(float(eff_threshold), 4)


def run_question_perplexity_filter(
    records: List[Dict[str, Any]],
    runtime_cfg: Optional[Dict[str, Any]] = None,
    max_ppl: Optional[float] = None,
    drop_top_pct: float = 0.0,
    reference_jsonl: Optional[str] = "jemhopqa",
    reference_percentile: float = 95.0,
    output_dir: str = ".",
    batch_size: int = 64,
) -> Tuple[List[Dict[str, Any]], Counter, Optional[float], Optional[Dict[str, Any]]]:
    """
    Qwen/Qwen3.5-0.8B ベースモデルで合成マルチホップ質問文の Perplexity を計測し、
    JEMHopQA 等の人手マルチホップ質問のパーセンタイル（デフォルト P95）を絶対上限として
    不自然な質問文（高 PPL 外れ値）を足切りする Stage 4 フィルタ。
    """
    if not records:
        return [], Counter(), max_ppl, None

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_bf16 = (runtime_cfg or {}).get("dtype") == "bfloat16"
    dtype = torch.bfloat16 if (device == "cuda" and use_bf16) else (torch.float16 if device == "cuda" else torch.float32)

    print(f"\n[PPL Filter] {BASE_MODEL_ID} で質問文 Perplexity を計測中 ({len(records):,} 件)...")
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID, revision=BASE_REVISION, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_ID,
        revision=BASE_REVISION,
        torch_dtype=dtype,
        trust_remote_code=True,
    ).to(device).eval()

    t0 = time.time()
    eff_max_ppl = max_ppl
    ref_meta: Optional[Dict[str, Any]] = None
    if eff_max_ppl is None:
        resolved_ref = auto_resolve_jemhopqa_reference(reference_jsonl, cache_dir=output_dir)
        if resolved_ref:
            ref_qs = load_reference_questions(resolved_ref)
            if ref_qs:
                ref_ppls = sorted(compute_question_perplexity_batch(ref_qs, model, tokenizer, batch_size=batch_size))
                rn = len(ref_ppls)
                pct = max(1.0, min(99.9, float(reference_percentile)))
                p_idx = min(rn - 1, int(rn * (pct / 100.0)))
                eff_max_ppl = ref_ppls[p_idx]
                ref_meta = {
                    "source": resolved_ref,
                    "count": rn,
                    "percentile": pct,
                    "p50": round(float(ref_ppls[min(rn - 1, int(rn * 0.50))]), 4),
                    "p75": round(float(ref_ppls[min(rn - 1, int(rn * 0.75))]), 4),
                    "p90": round(float(ref_ppls[min(rn - 1, int(rn * 0.90))]), 4),
                    "p95": round(float(ref_ppls[min(rn - 1, int(rn * 0.95))]), 4),
                    "p99": round(float(ref_ppls[min(rn - 1, int(rn * 0.99))]), 4),
                    "threshold": round(float(eff_max_ppl), 4),
                }
                print(
                    f"  -> 参照データ ({os.path.basename(resolved_ref)}, {rn:,}件) 基準: "
                    f"P50={ref_meta['p50']:.2f} | P75={ref_meta['p75']:.2f} | "
                    f"P90={ref_meta['p90']:.2f} | P95={ref_meta['p95']:.2f} | "
                    f"採用上限(P{pct:g})={eff_max_ppl:.2f}"
                )
        if eff_max_ppl is None and drop_top_pct <= 0.0:
            print("  [!] 参照データおよび --max_question_ppl が未取得のため、PPL 値のみ計測し足切りはスキップします。")

    qs = [r["multihop_question"] for r in records]
    ppls = compute_question_perplexity_batch(qs, model, tokenizer, batch_size=batch_size)
    kept, stats, used_thresh = filter_records_by_ppl_values(
        records, ppls, max_ppl=eff_max_ppl, drop_top_pct=drop_top_pct
    )

    del model, tokenizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print(
        f"[PPL Filter] 完了 ({time.time() - t0:.1f}s) | 閾値={used_thresh} "
        f"| 通過: {len(kept):,}/{len(records):,} 件 (除外: {stats['ppl_filtered_out']:,} 件)"
    )
    return kept, stats, used_thresh, ref_meta


# ==============================================================================
# 自動探索・入出力ユーティリティ
# ==============================================================================

def auto_find_single_hop_input(override: Optional[str] = None) -> Optional[str]:
    if override:
        if os.path.exists(override):
            return override
        raise FileNotFoundError(f"指定された --q1_jsonl が見つかりません: {override}")
    candidates = [
        "single_hop_gold_qa_out/single_hop_gold_qa.jsonl",
        "/content/single_hop_gold_qa_out/single_hop_gold_qa.jsonl",
        "/content/prod_single_hop_50k/single_hop_gold_qa.jsonl",
        "/content/pilot_single_hop_1k/single_hop_gold_qa.jsonl",
        "/content/drive/MyDrive/generate_eval_data/Qwen-LoRA/single_hop_gold_qa_out/single_hop_gold_qa.jsonl",
        "/content/drive/MyDrive/generate_eval_data/Qwen-LoRA/pilot_single_hop_1K/single_hop_gold_qa.jsonl",
        "g:/マイドライブ/generate_eval_data/Qwen-LoRA/pilot_single_hop_1K/single_hop_gold_qa.jsonl",
    ]
    for pattern in [
        "/content/**/single_hop_gold_qa.jsonl",
        "/content/drive/MyDrive/generate_eval_data/Qwen-LoRA/*/single_hop_gold_qa.jsonl",
    ]:
        for p in sorted(glob.glob(pattern)):
            if p not in candidates:
                candidates.append(p)

    for p in candidates:
        if os.path.exists(p):
            print(f"[*] 自動検出 (Q1 Gold QA): {os.path.abspath(p)}")
            return os.path.abspath(p)
    return None


def auto_find_q2_input(override: Optional[str] = None) -> Optional[str]:
    if override:
        if os.path.exists(override):
            return override
        raise FileNotFoundError(f"指定された --q2_jsonl が見つかりません: {override}")
    candidates = [
        "q2_gold_qa_out/q2_gold_qa.jsonl",
        "/content/q2_gold_qa_out/q2_gold_qa.jsonl",
        "/content/drive/MyDrive/generate_eval_data/Qwen-LoRA/q2_gold_qa_out/q2_gold_qa.jsonl",
        "g:/マイドライブ/generate_eval_data/Qwen-LoRA/q2_gold_qa_out/q2_gold_qa.jsonl",
    ]
    for pattern in [
        "/content/**/q2_gold_qa.jsonl",
        "/content/drive/MyDrive/generate_eval_data/Qwen-LoRA/*/q2_gold_qa.jsonl",
    ]:
        for p in sorted(glob.glob(pattern)):
            if p not in candidates:
                candidates.append(p)

    for p in candidates:
        if os.path.exists(p):
            print(f"[*] 自動検出 (Q2 Gold QA): {os.path.abspath(p)}")
            return os.path.abspath(p)
    return None


def load_jsonl(path: str) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items


# ==============================================================================
# セルフテスト (--self_test)
# ==============================================================================

def run_self_test() -> None:
    print("=================================================================")
    print(" 🧪 【セルフテスト開始】 Step 3: Q1 + Q2 統合 ＆ 2ホップ検算")
    print("=================================================================")

    mock_q1 = [
        {
            "chunk_id": 1,
            "clean_title": "ルーヴル美術館",
            "text": "ルーヴル美術館は、フランスのパリにある国立美術館である。1793年に開館した。",
            "evidence": "ルーヴル美術館は、フランスのパリにある国立美術館である。",
            "question": "ルーヴル美術館が所在する都市はどこですか？",
            "answer": "パリ",
        },
        {
            "chunk_id": 5,
            "clean_title": "手塚プロダクション",
            "text": "手塚プロダクションは『鉄腕アトム』を制作したスタジオである。",
            "evidence": "手塚プロダクションは『鉄腕アトム』を制作したスタジオである。",
            "question": "手塚プロダクションが制作したロボットアニメは何ですか？",
            "answer": "鉄腕アトム",
        },
    ]

    mock_q2 = [
        {
            "chunk_id": 10,
            "clean_title": "パリ",
            "target_word": "パリ",
            "raw_target_word": "パリ",
            "text": "パリはフランスの首都であり、政治・経済・文化の中心地である。現在のパリ市長はアンヌ・イダルゴが務めている。",
            "evidence": "現在のパリ市長はアンヌ・イダルゴが務めている。",
            "question": "パリの市長は誰ですか？",
            "answer": "アンヌ・イダルゴ",
        },
        {
            "chunk_id": 12,
            "clean_title": "国産アニメ史",
            "target_word": "『鉄腕アトム』",
            "raw_target_word": "鉄腕アトム",
            "text": "1963年に放送が開始された『鉄腕アトム』の原作者は手塚治虫である。",
            "evidence": "1963年に放送が開始された『鉄腕アトム』の原作者は手塚治虫である。",
            "question": "1963年に放送開始された『鉄腕アトム』の原作者は誰ですか？",
            "answer": "手塚治虫",
        },
        {
            # Chunk2にChunk1のエンティティ(ルーヴル美術館)が混入しているショートカットは除外されること
            "chunk_id": 13,
            "clean_title": "フランス旅行ガイド",
            "target_word": "パリ",
            "raw_target_word": "パリ",
            "text": "ルーヴル美術館の所在地であるパリの市長はアンヌ・イダルゴである。",
            "evidence": "パリの市長はアンヌ・イダルゴである。",
            "question": "パリの市長は誰ですか？",
            "answer": "アンヌ・イダルゴ",
        },
    ]

    cands, stats = integrate_q1_and_q2(mock_q1, mock_q2)
    assert len(cands) == 2, f"Expected 2 integrated candidates, got {len(cands)}: {cands}"
    mqs = {c["multihop_question"]: c["final_answer"] for c in cands}
    assert mqs.get("ルーヴル美術館が所在する都市の市長は誰ですか?") == "アンヌ・イダルゴ", f"Unexpected: {mqs}"
    assert stats["skip_TITLE1_SHORTCUT_IN_CHUNK2"] >= 1, f"Expected shortcut exclusion: {stats}"
    print(f"[PASS] Q1 + Q2 統合 & 排他フィルタ: {len(cands)} 件生成 ({dict(stats)})")

    # Q1固有エンティティ (title1とは別) の Chunk2 リーク排除テスト
    ok_leak, reason_leak = check_2hop_exclusion(
        title1="美術館一覧",
        context1="ルーヴル美術館はパリにある。",
        title2="パリ",
        context2="パリにあるルーヴル美術館は、アンヌ・イダルゴ市長もよく訪れる。",
        final_answer="アンヌ・イダルゴ",
        bridge_entity="パリ",
        multihop_q="ルーヴル美術館が所在する都市の市長は誰ですか?",
        q1_question="ルーヴル美術館が所在する都市はどこですか？",
    )
    assert ok_leak is False and reason_leak == "Q1_ENTITY_SHORTCUT_IN_CHUNK2"

    # 置換後の質問に中間実体が残存するケースの排除テスト
    ok_bridge_leak, reason_bridge_leak = check_2hop_exclusion(
        title1="美術館一覧",
        context1="ルーヴル美術館はパリにある。",
        title2="パリ",
        context2="パリにあるエッフェル塔はアンヌ・イダルゴ市長が管理する。",
        final_answer="アンヌ・イダルゴ",
        bridge_entity="パリ",
        multihop_q="ルーヴル美術館が所在する都市にあるパリの市長は誰ですか?",
        q1_question="ルーヴル美術館が所在する都市はどこですか？",
    )
    assert ok_bridge_leak is False and reason_bridge_leak == "BRIDGE_ENTITY_LEAK_IN_MULTIHOP_Q"

    # Q1xQ1 リレーショナル結合の統一スキーマ検証
    rel_cands, _ = synthesize_multihop_candidates([
        {
            "chunk_id": 1, "clean_title": "手塚プロダクション",
            "text": "手塚プロダクションは『鉄腕アトム』を制作したスタジオである。",
            "evidence": "手塚プロダクションは『鉄腕アトム』を制作したスタジオである。",
            "question": "手塚プロダクションが制作したロボットアニメは何ですか？",
            "answer": "『鉄腕アトム』",
        },
        {
            "chunk_id": 2, "clean_title": "鉄腕アトム",
            "text": "『鉄腕アトム』の原作者は手塚治虫である。",
            "evidence": "『鉄腕アトム』の原作者は手塚治虫である。",
            "question": "『鉄腕アトム』の原作者は誰ですか？",
            "answer": "手塚治虫",
        },
    ])
    assert len(rel_cands) == 1
    assert rel_cands[0]["primary_chunk_id"] == 2
    assert rel_cands[0]["supporting_chunk_ids"] == [1, 2]
    assert rel_cands[0]["raw_bridge_entity"] == "鉄腕アトム"
    print(f"[PASS] Q1固有アンカー Chunk2 リーク排除 & ブリッジ残存検知 & Q1xQ1スキーマ統一: {reason_leak}")

    # QA Reader 検算（C1不可 + C12 F1 + C12 logprob + C2厳格モード切替）
    ok_pass, m_pass = evaluate_3step_verification_record(
        "不明", "パリ", "アンヌ・イダルゴ", "アンヌ・イダルゴ", c12_logprob=-0.10
    )
    assert ok_pass is True and m_pass["strict_c2_blind_passed"] is True

    ok_low_lp, m_low_lp = evaluate_3step_verification_record(
        "不明", "パリ", "アンヌ・イダルゴ", "アンヌ・イダルゴ", c12_logprob=-0.80, min_combined_logprob=-0.40
    )
    assert ok_low_lp is False and "LOW_LOGPROB_WITH_BOTH_CHUNKS" in m_low_lp["verify_reject_reasons"]

    ok_strict, m_strict = evaluate_3step_verification_record(
        "不明", "アンヌ・イダルゴ", "アンヌ・イダルゴ", "アンヌ・イダルゴ",
        c12_logprob=-0.10, require_c2_reader_fail=True
    )
    assert ok_strict is False and "SOLVABLE_WITH_CHUNK2_ONLY" in m_strict["verify_reject_reasons"]
    print("[PASS] QA Reader 2ホップ検算 (F1 / Logprob / C2厳格モード)")

    # 日本語連体修飾エンジン強化テスト (WH-in-situ / は→が / 準体助詞「のは何」 / 丁寧助動詞＆末尾名詞ガード)
    rel_wh = relativize_question("ルーヴル美術館はどの都市に所在していますか？", title1="ルーヴル美術館")
    assert rel_wh == "ルーヴル美術館が所在する都市", f"Unexpected WH-in-situ: {rel_wh}"
    assert is_clean_relative_clause(rel_wh)[0] is True

    rel_xmas = "クリスマスに開催されるイベント"
    assert is_clean_relative_clause(rel_xmas)[0] is True
    assert is_clean_relative_clause("ルーヴル美術館があります都市")[0] is False

    rel_dare = relativize_question("『千と千尋の神隠し』を監督したのは誰ですか？")
    assert rel_dare == "『千と千尋の神隠し』を監督した人物", f"Unexpected のは誰: {rel_dare}"
    rel_nani = relativize_question("『千と千尋の神隠し』を監督したのは何ですか？", bridge_entity="宮崎駿")
    expected_nani = "『千と千尋の神隠し』を監督した人物" if _sudachi_tok is not None else "『千と千尋の神隠し』を監督したもの"
    assert rel_nani == expected_nani, f"Unexpected のは何: {rel_nani}"

    # ブリッジ多様性キャップ (max_pairs_per_bridge=1) テスト
    cands_cap, stats_cap = integrate_q1_and_q2(
        mock_q1,
        mock_q2 + [{
            "chunk_id": 14,
            "clean_title": "パリ観光",
            "target_word": "パリ",
            "raw_target_word": "パリ",
            "text": "パリの面積は105平方キロメートルである。",
            "evidence": "パリの面積は105平方キロメートルである。",
            "question": "パリの面積は何平方キロメートルですか？",
            "answer": "105平方キロメートル",
        }],
        max_pairs_per_bridge=1,
    )
    paris_cnt = sum(1 for c in cands_cap if c["raw_bridge_entity"] == "パリ")
    assert paris_cnt == 1 and stats_cap["skip_bridge_diversity_cap"] >= 1

    # Stage 4 Perplexity 足切りテスト（デフォルト drop_top_pct=0.0 + 明示指定 + JSON配列参照ロード）
    ppl_recs = [{"multihop_question": f"質問{i}？"} for i in range(20)]
    ppl_vals = [10.0 + i for i in range(20)]
    ppl_no_drop, _, ppl_none_th = filter_records_by_ppl_values(ppl_recs, ppl_vals)
    assert len(ppl_no_drop) == 20 and ppl_none_th is None
    ppl_kept, ppl_st, ppl_th = filter_records_by_ppl_values(ppl_recs, ppl_vals, max_ppl=25.0)
    assert len(ppl_kept) == 16 and ppl_st["ppl_filtered_out"] == 4 and ppl_th == 25.0

    import tempfile
    with tempfile.NamedTemporaryFile("w", suffix=".json", encoding="utf-8", delete=False) as tf:
        json.dump([{"qid": "1", "question": "『鉄腕アトム』の原作者は誰ですか？"}], tf, ensure_ascii=False)
        tmp_ref_path = tf.name
    try:
        loaded_ref = load_reference_questions(tmp_ref_path)
        assert loaded_ref == ["『鉄腕アトム』の原作者は誰ですか?"], f"Unexpected loaded_ref: {loaded_ref}"
    finally:
        if os.path.exists(tmp_ref_path):
            os.remove(tmp_ref_path)

    # 構文バグ・単語境界・曖昧アンカー・汎用名詞衝突の追加テスト
    assert bridge_substitute("ルーヴル美術館が所在する都市はどこですか？", "パリジャンとは何ですか？", "パリ", title1="ルーヴル美術館") == (None, "BRIDGE_BOUNDARY_EMBEDDED")
    assert bridge_substitute("ルーヴル美術館が所在する都市はどこですか？", "パリのの名称は何ですか？", "パリ", title1="ルーヴル美術館") == (None, "DOUBLE_PARTICLE")
    assert bridge_substitute("ルーヴル美術館が所在するのはどこですか？", "パリの人口は何人ですか？", "パリ", title1="ルーヴル美術館") == (None, "VAGUE_BASHO_COLLISION")
    assert bridge_substitute("2005年に開館した施設はどこですか？", "パリの面積は？", "パリ", title1="美術館X")[0] is None
    assert bridge_substitute("ルーヴル美術館が所在する都市はどこですか？", "パリはフランスは欧州の首都ですか？", "パリ", title1="ルーヴル美術館") == (None, "DOUBLE_TOPIC_WA")
    assert is_clean_relative_clause("Adoが歌う曲の理由", title1="Ado")[0] is False
    assert is_clean_relative_clause("短文テスト", title1="短文")[0] is False

    # 拡張連体修飾テスト: 「どの[名詞](を/で/に)+動詞ました/た」「誰が〜しましたか」「何という[名詞]ですか」
    rel_dono_award = relativize_question("手塚治虫はどの賞を受賞しましたか？", title1="手塚治虫")
    assert rel_dono_award == "手塚治虫が受賞した賞", f"Unexpected dono_award: {rel_dono_award}"
    assert is_clean_relative_clause(rel_dono_award, title1="手塚治虫")[0] is True

    rel_dono_team = relativize_question("どのチームが2022年に優勝しましたか？", title1="W杯")
    assert rel_dono_team == "2022年に優勝したチーム", f"Unexpected dono_team: {rel_dono_team}"

    rel_dare_ga = relativize_question("誰が『相対性理論』を発表しましたか？", title1="相対性理論")
    assert rel_dare_ga == "『相対性理論』を発表した人物", f"Unexpected dare_ga: {rel_dare_ga}"
    assert is_clean_relative_clause(rel_dare_ga, title1="相対性理論")[0] is True

    rel_nantoiu_ext = relativize_question("スティーブ・ジョブズが設立したのは何という会社ですか？", title1="スティーブ・ジョブズ")
    assert rel_nantoiu_ext == "スティーブ・ジョブズが設立した会社", f"Unexpected nantoiu: {rel_nantoiu_ext}"

    # 新規改善テスト: 別数値C1誤爆防止 / ですか「で」誤食防止 / 名詞末尾誤爆修正 / どこ・誰に・のはどの
    ok_num_fp, m_num_fp = evaluate_3step_verification_record(
        "2020年", "2021年", "2021年", "2021年", c12_logprob=-0.05
    )
    assert ok_num_fp is True and m_num_fp["c1_insufficient_ok"] is True, f"Numeric FP should NOT fail C1: {m_num_fp}"

    ok_num_bad_c12, m_num_bad_c12 = evaluate_3step_verification_record(
        "不明", "不明", "2020年", "2021年", c12_logprob=-0.05
    )
    assert ok_num_bad_c12 is False and "UNSOLVABLE_WITH_BOTH_CHUNKS" in m_num_bad_c12["verify_reject_reasons"]

    rel_noha_doko = relativize_question("アトムが誕生したのはどこの都市ですか？", title1="アトム")
    assert rel_noha_doko == "アトムが誕生した都市", f"Unexpected noha_doko: {rel_noha_doko}"

    rel_doko_iru = relativize_question("ルーヴル美術館はどこにありますか？", title1="ルーヴル美術館")
    assert rel_doko_iru == "ルーヴル美術館がある場所", f"Unexpected doko_aru: {rel_doko_iru}"
    assert is_clean_relative_clause(rel_doko_iru, title1="ルーヴル美術館")[0] is True

    rel_dare_ni = relativize_question("手塚治虫は誰に師事しましたか？", title1="手塚治虫")
    assert rel_dare_ni == "手塚治虫が師事した人物", f"Unexpected dare_ni: {rel_dare_ni}"
    assert is_clean_relative_clause(rel_dare_ni, title1="手塚治虫")[0] is True

    rel_dare_wo = relativize_question("『千と千尋の神隠し』を誰が監督しましたか？", title1="千と千尋の神隠し")
    assert rel_dare_wo == "『千と千尋の神隠し』を監督した人物", f"Unexpected dare_wo: {rel_dare_wo}"

    rel_na_adj = relativize_question("金沢市はどの工芸品が有名なのですか？", title1="金沢市")
    assert rel_na_adj == "金沢市が有名な工芸品", f"Unexpected na_adj: {rel_na_adj}"

    if _sudachi_tok is not None:
        assert is_clean_relative_clause("手塚治虫が描いたひと", title1="手塚治虫")[0] is True
        assert is_clean_relative_clause("手塚治虫が描いたの", title1="手塚治虫")[0] is False

    print(f"[PASS] 連体修飾高度化 / 拡張WH-in-situ / 数値C1誤爆ガード / 構文・境界・曖昧ガード / JEMHopQA形式ロード / PPLフィルタ (threshold={ppl_th})")

    print("=================================================================")
    print(" 🎉 Step 3 セルフテスト全合格！")
    print("=================================================================")


# ==============================================================================
# メイン処理
# ==============================================================================

def main():
    parser = argparse.ArgumentParser(description="Step 3: Integrate Gold Q1 and Gold Q2 into Verified Multi-Hop QA")
    parser.add_argument("--q1_jsonl", "--input_jsonl", dest="q1_jsonl", type=str, default=None, help="Q1作成スクリプト出力 (single_hop_gold_qa.jsonl)")
    parser.add_argument("--q2_jsonl", type=str, default=None, help="Q2作成スクリプト出力 (q2_gold_qa.jsonl)")
    parser.add_argument("--answerer_model_path", "--reader_model_path", dest="answerer_model_path", type=str, default=None, help="学習済み QA Answerer/Reader マージモデルパス")
    parser.add_argument("--output_dir", type=str, default="multihop_gold_qa_out", help="出力ディレクトリ")
    parser.add_argument("--max_pairs_per_q1", type=int, default=5, help="1つのQ1あたり統合する最大ペア数 (デフォルト: 5)")
    parser.add_argument("--max_pairs_per_q2", type=int, default=5, help="1つのQ2あたり統合する最大ペア数 (デフォルト: 5)")
    parser.add_argument("--max_pairs_per_bridge", type=int, default=25, help="同一ブリッジ語あたりの最大採用数 (MuSiQue S4多様性キャップ, 0で無制限)")
    parser.add_argument("--max_candidates", type=int, default=50000, help="統合候補の上限件数")
    parser.add_argument("--max_single_f1", type=float, default=0.50, help="単体チャンクでの許容最大F1")
    parser.add_argument("--min_combined_f1", type=float, default=0.80, help="2チャンク結合時の最低合格F1")
    parser.add_argument("--min_answerer_logprob", "--min_reader_logprob", dest="min_answerer_logprob", type=float, default=-0.40, help="2チャンク結合時のQA Answerer/Reader最低平均対数尤度")
    parser.add_argument(
        "--require_c2_reader_fail",
        action="store_true",
        help="QA Reader に Chunk2 単体を与えた際の推論失敗 (f1_c2 < max_single_f1) も必須条件にする厳格モード",
    )
    parser.add_argument(
        "--no_c21_fallback",
        action="store_true",
        help="Pass2 の順序入れ替え [C2, C1] 追試を無効化する",
    )
    parser.add_argument("--use_reranker", action="store_true", help="Ruri v3 でマルチホップ質問の各チャンク関連度を参考記録")
    parser.add_argument("--max_question_ppl", type=float, default=None, help="Stage 4: 質問文Perplexityの固定上限 (未指定時はJEMHopQA基準を自動使用)")
    parser.add_argument("--ppl_drop_top_pct", type=float, default=0.0, help="Stage 4: 相対上位カット率 (デフォルト: 0.0 で無効)")
    parser.add_argument("--ppl_reference_jsonl", type=str, default="jemhopqa", help="Stage 4: PPL基準データ ('jemhopqa' 自動取得, ファイルパス, または 'none')")
    parser.add_argument("--ppl_reference_percentile", type=float, default=95.0, help="Stage 4: 参照データの何パーセンタイルをPPL上限にするか (デフォルト: 95.0)")
    parser.add_argument("--skip_ppl_filter", action="store_true", help="Stage 4: Qwen3.5-0.8B Perplexityフィルタをスキップ")
    parser.add_argument("--join_only_q1", action="store_true", help="Q2ファイルを使わず Q1 同士のハッシュ結合で合成する")
    parser.add_argument("--skip_q1_relational", action="store_true", help="Q1+Q2統合時に Q1同士のリレーショナル結合の合算をスキップする")
    parser.add_argument("--skip_answerer_verify", "--skip_reader_verify", dest="skip_answerer_verify", action="store_true", help="QA Answerer/Reader 検算をスキップ")
    parser.add_argument("--seed", type=int, default=42, help="乱数シード")
    parser.add_argument("--self_test", action="store_true", help="GPU不要のセルフテストを実行")
    args = parser.parse_args()
    args.reader_model_path = args.answerer_model_path
    args.min_reader_logprob = args.min_answerer_logprob
    args.skip_reader_verify = args.skip_answerer_verify

    if args.self_test:
        run_self_test()
        return

    q1_path = auto_find_single_hop_input(args.q1_jsonl)
    if not q1_path:
        raise FileNotFoundError("single_hop_gold_qa.jsonl が見つかりません。--q1_jsonl で指定してください。")

    os.makedirs(args.output_dir, exist_ok=True)
    q1_list = load_jsonl(q1_path)
    print(f"[*] Gold Q1 ロード完了: {len(q1_list):,} 件")

    q2_path = None if args.join_only_q1 else auto_find_q2_input(args.q2_jsonl)
    runtime_cfg = get_vllm_runtime_config()

    relational_stats = Counter()
    candidates_q1_q2 = 0
    candidates_q1_q1 = 0

    if q2_path:
        q2_list = load_jsonl(q2_path)
        print(f"[*] Gold Q2 ロード完了: {len(q2_list):,} 件")
        print("\n[Integrate] Q1 × Q2 ハッシュ結合・連体修飾置換・2ホップ排他を実行中...")
        candidates, synth_stats = integrate_q1_and_q2(
            q1_list=q1_list,
            q2_list=q2_list,
            max_pairs_per_q1=args.max_pairs_per_q1,
            max_pairs_per_q2=args.max_pairs_per_q2,
            max_pairs_per_bridge=args.max_pairs_per_bridge,
            max_candidates=args.max_candidates,
            seed=args.seed,
        )
        for c in candidates:
            c["synthesis_source"] = "q1_q2"
        candidates_q1_q2 = len(candidates)
        mode_name = "q1_plus_q2_integration"

        if not args.skip_q1_relational and len(candidates) < args.max_candidates:
            rel_cands, relational_stats = synthesize_multihop_candidates(
                q1_list,
                max_pairs_per_q1=args.max_pairs_per_q1,
                max_pairs_per_hop2=args.max_pairs_per_q2,
                max_pairs_per_bridge=args.max_pairs_per_bridge,
                max_candidates=args.max_candidates - len(candidates),
                seed=args.seed,
            )
            seen_qs = {c["multihop_question"] for c in candidates}
            seen_chunk_pairs = {
                (c["hop1"].get("chunk_id"), c["hop2"].get("chunk_id"), c.get("final_answer"))
                for c in candidates
            }
            for rc in rel_cands:
                ckey = (rc["hop1"].get("chunk_id"), rc["hop2"].get("chunk_id"), rc.get("final_answer"))
                if rc["multihop_question"] in seen_qs or ckey in seen_chunk_pairs:
                    relational_stats["skip_dup_with_q1_q2"] += 1
                    continue
                seen_qs.add(rc["multihop_question"])
                seen_chunk_pairs.add(ckey)
                rc["synthesis_source"] = "q1_q1_relational"
                candidates.append(rc)
                candidates_q1_q1 += 1
            mode_name = "q1_plus_q2_and_q1_relational"
    else:
        if not args.join_only_q1:
            print("[!] q2_gold_qa.jsonl が見つからないため、Q1同士のリレーショナル結合へフォールバックします（通常は先に generate_q2_gold_qa.py を実行してください）。")
        candidates, synth_stats = synthesize_multihop_candidates(
            q1_list,
            max_pairs_per_q1=args.max_pairs_per_q1,
            max_pairs_per_hop2=args.max_pairs_per_q2,
            max_pairs_per_bridge=args.max_pairs_per_bridge,
            max_candidates=args.max_candidates,
            seed=args.seed,
        )
        for c in candidates:
            c["synthesis_source"] = "q1_q1_relational"
        candidates_q1_q1 = len(candidates)
        mode_name = "relational_q1_hash_join"

    print(f"[*] 排他チェック通過・統合候補: {len(candidates):,} 件 (Q1×Q2={candidates_q1_q2:,}, Q1×Q1={candidates_q1_q1:,})")

    verify_stats = Counter()
    if args.skip_answerer_verify:
        gold_multihop = candidates
        all_checked = candidates
    else:
        reader_model_path = auto_find_reader_model(args.answerer_model_path)
        gold_multihop, all_checked, verify_stats = run_vllm_3step_verification(
            candidates=candidates,
            reader_model_path=reader_model_path,
            runtime_cfg=runtime_cfg,
            max_single_f1=args.max_single_f1,
            min_combined_f1=args.min_combined_f1,
            min_combined_logprob=args.min_answerer_logprob,
            require_c2_reader_fail=args.require_c2_reader_fail,
            enable_c21_fallback=not args.no_c21_fallback,
        )

    if args.use_reranker and gold_multihop:
        annotate_multihop_ruri_scores(gold_multihop, runtime_cfg=runtime_cfg)

    ppl_stats = Counter()
    ppl_threshold_used = None
    ppl_ref_meta = None
    if not args.skip_ppl_filter and gold_multihop:
        gold_multihop, ppl_stats, ppl_threshold_used, ppl_ref_meta = run_question_perplexity_filter(
            gold_multihop,
            runtime_cfg=runtime_cfg,
            max_ppl=args.max_question_ppl,
            drop_top_pct=args.ppl_drop_top_pct,
            reference_jsonl=args.ppl_reference_jsonl,
            reference_percentile=args.ppl_reference_percentile,
            output_dir=args.output_dir,
        )

    gold_path = os.path.join(args.output_dir, "multihop_gold_qa.jsonl")
    with open(gold_path, "w", encoding="utf-8") as f:
        for r in gold_multihop:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    strict_path = None
    strict_subset = [
        r for r in gold_multihop
        if r.get("reader_verify", {}).get("strict_c2_blind_passed")
    ]
    if not args.skip_answerer_verify and not args.require_c2_reader_fail and strict_subset:
        strict_path = os.path.join(args.output_dir, "multihop_gold_strict.jsonl")
        with open(strict_path, "w", encoding="utf-8") as f:
            for r in strict_subset:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    all_path = os.path.join(args.output_dir, "multihop_candidates_all.jsonl")
    with open(all_path, "w", encoding="utf-8") as f:
        for r in all_checked:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    summary = {
        "mode": mode_name,
        "q1_input": q1_path,
        "q2_input": q2_path,
        "require_c2_reader_fail": bool(args.require_c2_reader_fail),
        "input_q1_count": len(q1_list),
        "candidates_q1_q2": candidates_q1_q2,
        "candidates_q1_q1": candidates_q1_q1,
        "integration_stats": dict(synth_stats),
        "relational_stats": dict(relational_stats),
        "verification_stats": dict(verify_stats),
        "ppl_filter_threshold": ppl_threshold_used,
        "ppl_reference_calibration": ppl_ref_meta,
        "ppl_filter_stats": dict(ppl_stats),
        "final_multihop_gold_count": len(gold_multihop),
        "strict_c2_blind_gold_count": len(strict_subset),
    }
    summary_path = os.path.join(args.output_dir, "multihop_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    sync_outputs_to_drive(args.output_dir)

    print("\n=================================================================")
    print(" 🏆 Q1 + Q2 統合・マルチホップ Gold QA サマリー")
    print("=================================================================")
    print(f"統合モード              : {mode_name}")
    print(f"入力 Gold Q1            : {len(q1_list):,} 件")
    if q2_path:
        print(f"入力 Gold Q2            : {synth_stats['input_q2_count']:,} 件")
    print(f"排他通過・統合候補      : {len(candidates):,} 件")
    print(f"👑 最終マルチホップ Gold: {len(gold_multihop):,} 件")
    if not args.skip_answerer_verify and not args.require_c2_reader_fail:
        print(f"🔒 うち厳格C2盲検合格  : {len(strict_subset):,} 件")
    print(f"保存先: {gold_path}")
    if strict_path:
        print(f"厳格版: {strict_path}")
    print("=================================================================\n")


if __name__ == "__main__":
    main()
