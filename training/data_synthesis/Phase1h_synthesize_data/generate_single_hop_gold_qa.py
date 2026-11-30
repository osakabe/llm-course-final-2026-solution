"""
generate_single_hop_gold_qa.py
================================================================================
2つの学習済み Qwen3.5-0.8B モデル（出題者 QAG Step 800 ＆ 回答者 QA Reader Step 1780）を
連携させ、配布 Wikipedia チャンクから高純度なシングルホップ QA データセット
{根拠文, 質問, 答え} を生成・多層検証・出力する本番用パイプライン。

【多層品質フィルタリング・ファネル（専門家3人会議による最適化構成）】
  0. Pre-Filter (事前チャンク選別 & 多様性サンプリング)
     - 曖昧さ回避・一覧・年表・参考文献セクション除外、短文除外、固有名詞/数詞チェック
  1. Stage 1: QAG モデル生成 + 第1層 (Python決定論的ガードレール & SudachiPy境界検証)
     - 完全閉域4行アサーション:
       (1) evidence in chunk_text  (根拠文一字一句一致)
       (2) answer in evidence      (答え実在保証)
       (3) answer not in question  (答え漏洩排除)
       (4) answer != clean_title   (タイトル自明問題の排除)
     - 簡体字・中国語排除 / 文脈依存指示語(この・その・彼は等)排除 / 疑問文成立チェック
     - SudachiPy 格助詞トリム & 先頭/末尾の付属語・補助記号スパン除外 / 短答長制限
  2. Stage 1 併設: 第2層 (InPars 方式 QAG 生成対数尤度フィルタ)
     - qag_mean_logprob >= -0.35 (推測ドリフト排除)
  3. Stage 2: 第3層 (自作 QA Reader による読解往復一貫性検証 / Round-Trip Consistency)
     - vLLM を一旦完全破棄して VRAM 解放後、QA Reader (Step 1780) で再回答
     - 文字 F1 >= 0.80 (または包含一致 & F1 >= 0.70) かつ reader_mean_logprob >= -0.40
  4. Stage 3 (オプション): 第4層 (公式許可 Cross-Encoder リランカー選別)
     - --use_reranker 指定時、cl-nagoya/ruri-v3-reranker-310m で関連度検証
  5. 次工程（ボトムアップ・マルチホップ合成）直結メタデータ付与
     - has_subject_in_question, relativized_question, is_bridge_candidate を自動付与
================================================================================
"""

import os
import sys
import gc
import re
import glob
import json
import time
import shutil
import random
import argparse
import unicodedata
from contextlib import contextmanager
from collections import Counter, defaultdict
from typing import List, Dict, Any, Optional, Tuple, Set

# ------------------------------------------------------------------------------
# CUDA / vLLM 起動前環境変数設定 (Blackwell / G4 等の最新世代での安定動作保証)
# torch / vllm インポート前に適用する必要がある
# ------------------------------------------------------------------------------
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
if os.name != "nt":
    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "fork")
os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")


def _patch_colab_vllm_stdout() -> None:
    """Google Colab (ipykernel) 環境で vLLM の suppress_stdout が UnsupportedOperation を出す問題を回避"""
    try:
        import vllm.utils.system_utils as _vllm_sys

        @contextmanager
        def _safe_suppress_stdout():
            yield

        _vllm_sys.suppress_stdout = _safe_suppress_stdout
    except Exception:
        pass

# SudachiPy (日本語形態素解析・格助詞トリム・境界チェック)
try:
    from sudachipy import tokenizer as sudachi_tokenizer
    from sudachipy import dictionary as sudachi_dictionary
    _sudachi_dict = sudachi_dictionary.Dictionary()
    _sudachi_tok = _sudachi_dict.tokenizer()
    SUDACHI_SPLIT_MODE = sudachi_tokenizer.Tokenizer.SplitMode.C
except Exception:
    _sudachi_tok = None
    SUDACHI_SPLIT_MODE = None


# ==============================================================================
# 公式モデル・プロンプト・定数設定 (学習時と一言一句完全一致)
# ==============================================================================

BASE_MODEL_ID = "Qwen/Qwen3.5-0.8B"
BASE_REVISION = "2fc06364715b967f1860aea9cf38778875588b17"

RURI_RERANKER_ID = "cl-nagoya/ruri-v3-reranker-310m"
RURI_RERANKER_REV = "2c23c61a90583f0348880a2ffb2d7fd29e2d14f1"

# QAG 学習時 (train_final_full_qag_model.py) と完全一致させた System プロンプト
QAG_SYSTEM_PROMPT = """あなたはWikipediaの記事から高品質な質問応答（QA）を作成するAIです。
記事タイトル及び本文に書かれている記載（事実）のみに基づき、以下の3つの絶対ルールを守って根拠文・質問・答えを抽出してください。

【制約ルール】
1. 根拠文の抜き出す（一語一句そのままコピー）:
   - 本文の中から、具体的な事実（人物・年代・出来事・数値・名称など）が書かれた文をそのまま丸ごとコピーしてください。
   - 要約したり、言葉を変えたり、途中で切ったりしてはいけません。本文の文字列と完全に一致させてください。
2. 質問の作成:
   - 抽出した根拠文に基づき、答えとなる語句を問う自然な日本語の疑問文（末尾は必ず「？」）を作成してください。「〜は何ですか？」「〜は誰ですか？」「〜はどこですか？」などの疑問形にしてください。
3. 答えの抜粋:
   - 根拠文の中から、答えとなる語句のみ（出来事・人物・時期・場所・数値など）をそのまま抜き出してください。質問文の中に答えを含めてはいけません。"""

# QA Reader 学習時 (train_final_full_reader_model.py) と完全一致させた System プロンプト
READER_SYSTEM_PROMPT = """与えられた参考テキストを元に、質問に対する最も適切な答えをテキスト中から正確に抜き出して答えてください。"""


def build_reader_user_prompt(title: str, context: str, question: str) -> str:
    return (
        f"記事タイトル：{title}\n"
        f"参考テキスト：{context}\n"
        f"質問：{question}\n\n"
        f"指示：答えとなる語句のみを参考テキストからそのまま抜き出して簡潔に出力してください。余計な解説や前置きは書かないでください。"
    )


# JSON 構文強制用 正規表現 (vLLM Guided Decoding)
JSON_QA_REGEX = (
    r'\{\s*"根拠文"\s*:\s*"[^"\\\n\r\t]+"\s*,'
    r'\s*"質問"\s*:\s*"[^"\\\n\r\t]+"\s*,'
    r'\s*"答え"\s*:\s*"[^"\\\n\r\t]+"\s*\}'
)

# 除外対象のノイズセクション・タイトル
EXCLUDED_SECTIONS = {
    "脚注", "出典", "参考文献", "外部リンク", "関連項目", "注釈", "書誌情報", "ギャラリー", "関連作品"
}
EXCLUDED_TITLE_KEYWORDS = ["曖昧さ回避", "一覧", "年表"]

# 簡体字・中国語特有の頻出字（日本語常用漢字と重複する 就/没/着/得/那/被/把/什 は誤爆防止のため除外）
SIMPLIFIED_CHINESE_CHARS = set("谁为这么门话们样觉听个过吗呢吧啊让")

# 文脈依存・ゼロ照応指示語（単独の質問として意味が通じなくなる表現）
AMBIGUOUS_PRONOUN_PATTERNS = [
    r"^(?:この|その|あの)",
    r"(?:この|その|あの)(?:記事|文|人物|作品|出来事|都市|場所|会社|組織|国|地域|曲|映画|小説|時代|施設|美術館|博物館|寺院|神社|駅|学校|大学|大会|試合|事件|戦争|企業|バンド|アニメ|漫画|番組|制度|法律)",
    r"(?:同記事|本文中|上記の|前述の|次のうち|以下のうち)",
    r"(?:^|[、。「『\s])(?:彼は|彼女は|彼らは|それらは|これらは|この人は|その人は)",
]

# 疑問詞キーワード
INTERROGATIVE_KEYWORDS = ["何", "誰", "いつ", "どこ", "どう", "なぜ", "どの", "どれ", "どちら", "いくら", "いくつ"]

# 末尾トリム対象の格助詞
TRAILING_PARTICLES = {"は", "が", "を", "に", "で", "と", "の", "へ", "より", "から"}


# ==============================================================================
# 自動探索ユーティリティ (Auto-Discovery)
# ==============================================================================

def auto_find_model_dir(candidates: List[str], desc: str) -> Optional[str]:
    for path in candidates:
        if path and os.path.isdir(path):
            has_weights = any(
                os.path.exists(os.path.join(path, f))
                for f in ["config.json", "model.safetensors", "model-00001-of-00002.safetensors"]
            )
            if has_weights:
                print(f"[*] 自動検出 ({desc}): {os.path.abspath(path)}")
                return os.path.abspath(path)
    return None


def auto_find_qag_model(override: Optional[str] = None) -> str:
    if override:
        return override
    candidates = [
        "/content/drive/MyDrive/generate_eval_data/Qwen-LoRA/production_qag_model/production_merged_model",
        "g:/マイドライブ/generate_eval_data/Qwen-LoRA/production_qag_model/production_merged_model",
        "/content/production_qag_model/production_merged_model",
        "production_qag_model/production_merged_model",
        "/content/drive/MyDrive/generate_eval_data/Qwen-LoRA/production_qag_model_1ep/production_merged_model",
        "g:/マイドライブ/generate_eval_data/Qwen-LoRA/production_qag_model_1ep/production_merged_model",
    ]
    found = auto_find_model_dir(candidates, "Champion QAG Model")
    return found or candidates[0]


def auto_find_reader_model(override: Optional[str] = None) -> str:
    if override:
        return override
    candidates = [
        "/content/drive/MyDrive/generate_eval_data/Qwen-LoRA/production_reader_model/production_reader_merged_model",
        "g:/マイドライブ/generate_eval_data/Qwen-LoRA/production_reader_model/production_reader_merged_model",
        "/content/production_reader_model/production_reader_merged_model",
        "production_reader_model/production_reader_merged_model",
    ]
    found = auto_find_model_dir(candidates, "Champion QA Reader Model")
    return found or candidates[0]


HF_DATASET_REPO = "bumbuboon/llm-course-final-2026"
HF_DATASET_REVISION = "main"
DEFAULT_LOCAL_RAG_DATA = "/content/rag_data"


def _resolve_hf_token() -> Optional[str]:
    token = (
        os.environ.get("HF_READ_TOKEN")
        or os.environ.get("HF_TOKEN")
        or os.environ.get("HUGGINGFACE_HUB_TOKEN")
    )
    if token:
        return token.strip()
    try:
        from huggingface_hub import get_token
        t = get_token()
        if t:
            return t
    except Exception:
        pass
    try:
        from google.colab import userdata
        for key in ("HF_READ_TOKEN", "HF_TOKEN"):
            try:
                t = userdata.get(key)
                if t:
                    return t.strip()
            except Exception:
                continue
    except Exception:
        pass
    return None


def _list_hf_chunk_files(token: Optional[str]) -> Optional[List[str]]:
    try:
        from huggingface_hub import HfApi
        api = HfApi(token=token)
        files = api.list_repo_files(
            repo_id=HF_DATASET_REPO,
            repo_type="dataset",
            revision=HF_DATASET_REVISION,
        )
        return sorted(
            f for f in files
            if f.startswith("data/chunks/chunks-") and f.endswith(".jsonl")
        )
    except Exception:
        return None


def _all_hf_chunks_present_locally(local_data_dir: str, expected_rel_files: Optional[List[str]]) -> bool:
    chunks_dir = os.path.join(local_data_dir, "data", "chunks")
    if not os.path.isdir(chunks_dir):
        return False
    if glob.glob(os.path.join(local_data_dir, "**", "*.incomplete"), recursive=True):
        return False
    if expected_rel_files:
        for rel in expected_rel_files:
            fp = os.path.join(local_data_dir, rel)
            if not os.path.isfile(fp) or os.path.getsize(fp) == 0:
                return False
        return True
    return bool(glob.glob(os.path.join(chunks_dir, "chunks-*.jsonl")))


def download_hf_chunks(local_data_dir: str = DEFAULT_LOCAL_RAG_DATA) -> Optional[str]:
    """Hugging Face (bumbuboon/llm-course-final-2026) から全配布チャンク (data/chunks/chunks-*.jsonl) を自動取得・レジューム補完する。"""
    chunks_dir = os.path.join(local_data_dir, "data", "chunks")
    token = _resolve_hf_token()
    if token:
        os.environ.setdefault("HF_TOKEN", token)

    expected_files = _list_hf_chunk_files(token)
    if _all_hf_chunks_present_locally(local_data_dir, expected_files):
        return os.path.abspath(chunks_dir)

    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        print("[!] huggingface_hub が未導入のため HF からの自動ダウンロードをスキップします。")
        return os.path.abspath(chunks_dir) if os.path.isdir(chunks_dir) else None

    existing_cnt = len(glob.glob(os.path.join(chunks_dir, "chunks-*.jsonl"))) if os.path.isdir(chunks_dir) else 0
    total_cnt = len(expected_files) if expected_files else "?"
    print(
        f"[Download] Hugging Face ({HF_DATASET_REPO}) から配布 Wikipedia チャンクを取得・補完中 "
        f"(既存 {existing_cnt}/{total_cnt} ファイル) -> {local_data_dir} ...",
        flush=True,
    )
    t_dl = time.time()
    try:
        snapshot_download(
            repo_id=HF_DATASET_REPO,
            repo_type="dataset",
            revision=HF_DATASET_REVISION,
            local_dir=local_data_dir,
            allow_patterns=["data/chunks/chunks-*.jsonl"],
            token=token,
        )
    except Exception as exc:
        raise RuntimeError(
            f"Hugging Face ({HF_DATASET_REPO}) からのチャンク取得に失敗しました: {exc}\n"
            f"Colab シークレットに HF_READ_TOKEN を設定して os.environ['HF_TOKEN'] = userdata.get('HF_READ_TOKEN') を実行するか、"
            f"huggingface-cli login を行ってください。"
        ) from exc

    if expected_files and not _all_hf_chunks_present_locally(local_data_dir, expected_files):
        missing = [
            rel for rel in expected_files
            if not os.path.isfile(os.path.join(local_data_dir, rel))
            or os.path.getsize(os.path.join(local_data_dir, rel)) == 0
        ]
        raise RuntimeError(
            f"チャンクダウンロードが不完全です（欠損 {len(missing)}/{len(expected_files)} ファイル: {missing[:5]}）"
        )

    if os.path.isdir(chunks_dir) and glob.glob(os.path.join(chunks_dir, "chunks-*.jsonl")):
        final_cnt = len(glob.glob(os.path.join(chunks_dir, "chunks-*.jsonl")))
        print(f"[Download] チャンク全 {final_cnt} ファイル取得完了 ({time.time() - t_dl:.1f}s): {os.path.abspath(chunks_dir)}", flush=True)
        return os.path.abspath(chunks_dir)
    return None


def auto_find_chunks_source(override: Optional[str] = None) -> Optional[str]:
    if override:
        norm_ov = override.replace("\\", "/").rstrip("/")
        if norm_ov.endswith("/rag_data/data/chunks") or norm_ov == DEFAULT_LOCAL_RAG_DATA:
            base_dir = norm_ov[: -len("/data/chunks")] if norm_ov.endswith("/data/chunks") else norm_ov
            dl_dir = download_hf_chunks(base_dir)
            if dl_dir:
                return dl_dir
        if os.path.exists(override):
            return override
        raise FileNotFoundError(f"指定された --chunks_source が見つかりません: {override}")

    # まず /content/rag_data が存在するか、または HF から全シャード取得・補完する
    for base_dir in (DEFAULT_LOCAL_RAG_DATA, "rag_data"):
        chunks_dir = os.path.join(base_dir, "data", "chunks")
        if os.path.isdir(chunks_dir):
            return download_hf_chunks(base_dir)

    drive_chunks = "/content/drive/MyDrive/LLM講座最終コンペ_work/chunks"
    if os.path.isdir(drive_chunks) and glob.glob(os.path.join(drive_chunks, "chunks-*.jsonl")):
        print(f"[*] 自動検出 (Chunks入力): {os.path.abspath(drive_chunks)}")
        return os.path.abspath(drive_chunks)

    return download_hf_chunks(DEFAULT_LOCAL_RAG_DATA)


# ==============================================================================
# テキスト正規化・言語処理・マルチホップ接続ユーティリティ
# ==============================================================================

def normalize_text(text: str) -> str:
    if not text:
        return ""
    norm = unicodedata.normalize("NFKC", str(text)).strip()
    return norm.replace("\r\n", "\n").replace("\r", "\n")


def get_clean_title(raw_title: str) -> str:
    """曖昧さ回避の括弧を除去した主語用記事タイトルを抽出"""
    t = normalize_text(raw_title)
    cleaned = re.sub(r"\s*[（\(].*?[）\)]$", "", t).strip()
    return cleaned or t


def normalize_for_eval(text: str) -> str:
    """EM / F1 評価用の軽量正規化（空白・全半角・末尾句点などの吸収）"""
    t = normalize_text(text)
    t = re.sub(r"\s+", "", t)
    t = t.strip("。、.,「」『』")
    return t


def compute_char_f1(pred: str, gold: str) -> Tuple[float, float, float]:
    """文字単位 Precision / Recall / F1 を算出"""
    pred_clean = normalize_for_eval(pred)
    gold_clean = normalize_for_eval(gold)
    if not pred_clean or not gold_clean:
        same = float(pred_clean == gold_clean)
        return same, same, same

    pred_chars = list(pred_clean)
    gold_chars = list(gold_clean)
    common = Counter(pred_chars) & Counter(gold_chars)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0, 0.0, 0.0

    precision = num_same / len(pred_chars)
    recall = num_same / len(gold_chars)
    f1 = (2 * precision * recall) / (precision + recall)
    return precision, recall, f1


_NUMERIC_SPAN_RE = re.compile(r"\d+(?:\.\d+)?")


def has_numeric_mismatch(pred: str, gold: str) -> bool:
    """
    予測と正解の双方に数値が含まれる場合、抽出された数値列が不一致なら True を返す。
    （「2020年」と「2021年」が文字単位 F1=0.80 で誤一致するバグを防止する）
    """
    pred_nums = _NUMERIC_SPAN_RE.findall(normalize_for_eval(pred))
    gold_nums = _NUMERIC_SPAN_RE.findall(normalize_for_eval(gold))
    return bool(pred_nums and gold_nums and pred_nums != gold_nums)


def relativize_question(question: str) -> str:
    """
    日本語の疑問文の末尾から疑問詞・終助詞を除去し、連体修飾名詞句に変換する。
    次工程のボトムアップ・マルチホップ合成 (Hop 1 質問化) でそのまま利用可能。
    """
    res = normalize_text(question)
    res = re.sub(
        r"は(?:誰|何|どこ|いつ|何処|どれ|どちら|どの国|どの都市|どの地域|どの作品|どの組織)(?:ですか|でしょうか|か|なの|なんですか)?[？\?]?$",
        "",
        res,
    )
    res = re.sub(r"は(?:誰|何|どこ|いつ|何処)[？\?]?$", "", res)
    res = re.sub(r"(?:ですか|でしょうか|のか|か)[？\?]?$", "", res)
    res = re.sub(r"[？\?]$", "", res)
    return res.strip()


def has_factual_entities(sentence: str) -> bool:
    """SudachiPy で文中に固有名詞または数詞が含まれるかを判定（未導入時は数字・カタカナ等で代替）"""
    if _sudachi_tok is not None:
        try:
            morphemes = _sudachi_tok.tokenize(sentence, SUDACHI_SPLIT_MODE)
            for m in morphemes:
                pos = m.part_of_speech()
                if pos[0] == "名詞" and (pos[1] == "固有名詞" or pos[1] == "数詞"):
                    return True
            return False
        except Exception:
            pass
    # フォールバック（ローカル非Sudachi環境用）
    return bool(re.search(r"[0-9０-９]|[ァ-ヶー]{2,}|『.+?』|「.+?」", sentence))


def strip_trailing_particle(ans: str) -> str:
    """SudachiPy（またはフォールバック規則）で答え末尾の不要な格助詞を安全にトリム"""
    if not ans:
        return ans
    if _sudachi_tok is not None:
        try:
            morphemes = _sudachi_tok.tokenize(ans, SUDACHI_SPLIT_MODE)
            if len(morphemes) >= 2:
                last_m = morphemes[-1]
                if last_m.part_of_speech()[0] == "助詞" and last_m.surface() in TRAILING_PARTICLES:
                    trimmed = ans[:-len(last_m.surface())].strip()
                    if trimmed:
                        return trimmed
        except Exception:
            pass
    return ans


def check_answer_span_boundaries(ans: str) -> Tuple[bool, str]:
    """
    SudachiPy による解答スパン境界チェック & 短答長さチェック。
    - 長さ: 1〜30文字（1文字の場合は漢字または数字のみ許容）
    - 先頭・末尾が不完全な助詞・助動詞・補助記号で終わっていないか検証
      （ただし作品名等の正当な括弧「『...』」「（...）」の対は許容）
    """
    if not ans:
        return False, "EMPTY_ANSWER"
    if len(ans) > 30:
        return False, f"ANSWER_TOO_LONG ({len(ans)} chars)"
    if len(ans) == 1 and not re.match(r"^[0-9０-９\u4e00-\u9fff]$", ans):
        return False, f"SINGLE_NON_ENTITY_CHAR ('{ans}')"

    # 不完全な句読点や片側括弧のチェック
    if ans.startswith(("、", "。", "・", "）", "」", "』")) or ans.endswith(("、", "。", "（", "「", "『")):
        return False, "INCOMPLETE_PUNCTUATION_BOUNDARY"

    if _sudachi_tok is not None:
        try:
            morphemes = _sudachi_tok.tokenize(ans, SUDACHI_SPLIT_MODE)
            if morphemes:
                first_pos = morphemes[0].part_of_speech()
                last_pos = morphemes[-1].part_of_speech()
                # 先頭が助詞・助動詞なら不完全スパン
                if first_pos[0] in {"助詞", "助動詞"}:
                    return False, f"BAD_SPAN_START_POS ({first_pos[0]}: '{morphemes[0].surface()}')"
                # 先頭が補助記号（ただし『「等の開き括弧は対になっていれば許容）
                if first_pos[0] == "補助記号" and morphemes[0].surface() not in {"「", "『", "（", "("}:
                    return False, f"BAD_SPAN_START_SYMBOL ('{morphemes[0].surface()}')"
                # 末尾が助詞・助動詞なら不完全スパン
                if last_pos[0] in {"助詞", "助動詞"}:
                    return False, f"BAD_SPAN_END_POS ({last_pos[0]}: '{morphemes[-1].surface()}')"
                # 末尾が補助記号（ただし」』）等の閉じ括弧は対になっていれば許容）
                if last_pos[0] == "補助記号" and morphemes[-1].surface() not in {"」", "』", "）", ")", "%", "％"}:
                    return False, f"BAD_SPAN_END_SYMBOL ('{morphemes[-1].surface()}')"
        except Exception:
            pass

    return True, "OK"


# ==============================================================================
# 0. Pre-Filter (事前チャンク選別) & 第1層 (Python決定論的ガードレール)
# ==============================================================================

def evaluate_prefilter(chunk: Dict[str, Any]) -> Dict[str, Any]:
    """
    Pre-Filter の全サブ判定を非早期リターンで評価して返す。
    """
    title = normalize_text(chunk.get("title", ""))
    section = normalize_text(chunk.get("section_heading") or chunk.get("section") or "")
    text = normalize_text(chunk.get("text") or chunk.get("chunk_text") or "")

    pf_title_ok = bool(title) and not any(k in title for k in EXCLUDED_TITLE_KEYWORDS)
    pf_section_ok = section not in EXCLUDED_SECTIONS
    pf_length_ok = len(text) >= 80
    # 2文以上、または1文でも十分な長さ (>=80文字) を持つ充実した記述なら通す
    pf_sentence_count_ok = (text.count("。") >= 2) or (text.count("。") >= 1 and len(text) >= 80)

    sentences = [s.strip() + "。" for s in text.split("。") if len(s.strip()) >= 15]
    pf_has_entity_ok = any(has_factual_entities(s) for s in sentences)

    checks = [
        ("pf_title_ok", pf_title_ok),
        ("pf_section_ok", pf_section_ok),
        ("pf_length_ok", pf_length_ok),
        ("pf_sentence_count_ok", pf_sentence_count_ok),
        ("pf_has_entity_ok", pf_has_entity_ok),
    ]
    failed_rules = [name for name, ok in checks if not ok]

    return {
        "pf_title_ok": pf_title_ok,
        "pf_section_ok": pf_section_ok,
        "pf_length_ok": pf_length_ok,
        "pf_sentence_count_ok": pf_sentence_count_ok,
        "pf_has_entity_ok": pf_has_entity_ok,
        "prefilter_ok": len(failed_rules) == 0,
        "prefilter_failed_rules": failed_rules,
    }


def validate_layer1_deterministic(
    chunk: Dict[str, Any],
    generated_text: str,
) -> Tuple[Dict[str, Any], Optional[Dict[str, str]]]:
    """
    第1層: 決定論的 Python ガードレール & SudachiPy 形態素検証。
    JSONパース成功後は途中で早期リターンせず、全10項目のOK/NGをすべて個別判定して返す。
    """
    # 1. JSON パース
    parsed = None
    try:
        parsed = json.loads(generated_text)
    except Exception:
        m = re.search(r"\{.*\}", generated_text, flags=re.DOTALL)
        if m:
            try:
                parsed = json.loads(m.group(0))
            except Exception:
                parsed = None

    if not isinstance(parsed, dict):
        l1_result = {
            "l1_json_parse_ok": False,
            "l1_non_empty_ok": False,
            "l1_is_query_ok": False,
            "l1_question_len_ok": False,
            "l1_no_chinese_ok": False,
            "l1_no_ambiguous_pronoun_ok": False,
            "l1_span_boundary_ok": False,
            "l1_span_boundary_reason": "JSON_PARSE_ERROR",
            "l1_evidence_exact_ok": False,
            "l1_answer_in_evidence_ok": False,
            "l1_no_answer_leak_ok": False,
            "l1_answer_not_title_ok": False,
            "layer1_ok": False,
            "layer1_failed_rules": ["l1_json_parse_ok"],
        }
        return l1_result, None

    ev = normalize_text(parsed.get("根拠文", ""))
    q = normalize_text(parsed.get("質問", ""))
    raw_ans = normalize_text(parsed.get("答え", ""))
    ans = strip_trailing_particle(raw_ans)

    l1_non_empty_ok = bool(ev and q and ans)
    l1_is_query_ok = bool(q) and (q.endswith(("?", "？")) or any(kw in q for kw in INTERROGATIVE_KEYWORDS))
    l1_question_len_ok = 8 <= len(q) <= 120
    l1_no_chinese_ok = not any(ch in SIMPLIFIED_CHINESE_CHARS for ch in (q + raw_ans + ev))
    l1_no_ambiguous_pronoun_ok = bool(q) and not any(re.search(pat, q) for pat in AMBIGUOUS_PRONOUN_PATTERNS)

    l1_span_boundary_ok, l1_span_boundary_reason = check_answer_span_boundaries(ans)

    chunk_text = normalize_text(chunk.get("text") or chunk.get("chunk_text") or "")
    clean_title = get_clean_title(chunk.get("title", ""))

    l1_evidence_exact_ok = bool(ev) and (ev in chunk_text)
    l1_answer_in_evidence_ok = bool(ans and ev) and (ans in ev)
    norm_a = normalize_for_eval(ans)
    norm_q = normalize_for_eval(q)
    l1_no_answer_leak_ok = bool(ans and q) and (
        (norm_a not in norm_q) if len(norm_a) >= 2 else (ans not in q)
    )
    l1_answer_not_title_ok = bool(ans) and (norm_a != normalize_for_eval(clean_title))

    checks = [
        ("l1_non_empty_ok", l1_non_empty_ok),
        ("l1_is_query_ok", l1_is_query_ok),
        ("l1_question_len_ok", l1_question_len_ok),
        ("l1_no_chinese_ok", l1_no_chinese_ok),
        ("l1_no_ambiguous_pronoun_ok", l1_no_ambiguous_pronoun_ok),
        ("l1_span_boundary_ok", l1_span_boundary_ok),
        ("l1_evidence_exact_ok", l1_evidence_exact_ok),
        ("l1_answer_in_evidence_ok", l1_answer_in_evidence_ok),
        ("l1_no_answer_leak_ok", l1_no_answer_leak_ok),
        ("l1_answer_not_title_ok", l1_answer_not_title_ok),
    ]
    failed_rules = [name for name, ok in checks if not ok]

    l1_result = {
        "l1_json_parse_ok": True,
        "l1_non_empty_ok": l1_non_empty_ok,
        "l1_is_query_ok": l1_is_query_ok,
        "l1_question_len_ok": l1_question_len_ok,
        "l1_no_chinese_ok": l1_no_chinese_ok,
        "l1_no_ambiguous_pronoun_ok": l1_no_ambiguous_pronoun_ok,
        "l1_span_boundary_ok": l1_span_boundary_ok,
        "l1_span_boundary_reason": l1_span_boundary_reason,
        "l1_evidence_exact_ok": l1_evidence_exact_ok,
        "l1_answer_in_evidence_ok": l1_answer_in_evidence_ok,
        "l1_no_answer_leak_ok": l1_no_answer_leak_ok,
        "l1_answer_not_title_ok": l1_answer_not_title_ok,
        "layer1_ok": len(failed_rules) == 0,
        "layer1_failed_rules": failed_rules,
    }
    return l1_result, {"根拠文": ev, "質問": q, "答え": ans, "raw_答え": raw_ans}


# ==============================================================================
# データ読み込み & 多様性サンプリング
# ==============================================================================

def load_corpus_chunks(
    source_path: str,
    max_chunks: Optional[int] = None,
    max_per_article: int = 3,
    seed: int = 42,
) -> Tuple[List[Dict[str, Any]], Set[str]]:
    """
    配布チャンクディレクトリ (chunks-*.jsonl) または単一ファイル (.jsonl / .json) から
    チャンクをロードし、全記事タイトル集合と多様性サンプリング済みチャンクを返す。
    """
    raw_items: List[Dict[str, Any]] = []
    corpus_titles: Set[str] = set()

    if os.path.isdir(source_path):
        files = sorted(glob.glob(os.path.join(source_path, "chunks-*.jsonl")))
        if not files:
            files = sorted(glob.glob(os.path.join(source_path, "*.jsonl")))
        print(f"[*] チャンクファイル数: {len(files)} ファイルを読み込み中...")
        for fp in files:
            with open(fp, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    obj = json.loads(line)
                    t = get_clean_title(obj.get("article_title") or obj.get("title", ""))
                    if len(t) >= 2:
                        corpus_titles.add(t)
                    raw_items.append(obj)
    elif source_path.endswith(".jsonl"):
        with open(source_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                t = get_clean_title(obj.get("article_title") or obj.get("title", ""))
                if len(t) >= 2:
                    corpus_titles.add(t)
                raw_items.append(obj)
    else:
        with open(source_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        raw_items = data if isinstance(data, list) else data.get("chunks", [])
        for obj in raw_items:
            t = get_clean_title(obj.get("article_title") or obj.get("title", ""))
            if len(t) >= 2:
                corpus_titles.add(t)

    # 形式統一
    normalized_items: List[Dict[str, Any]] = []
    for idx, item in enumerate(raw_items):
        normalized_items.append({
            "chunk_id": item.get("chunk_id") if item.get("chunk_id") is not None else item.get("id", f"chk_{idx}"),
            "title": item.get("article_title") or item.get("title", ""),
            "section_heading": item.get("section_heading") or item.get("section") or "",
            "text": item.get("text") or item.get("context") or item.get("chunk_text") or "",
        })

    # 記事単位の多様性サンプリング (シャッフル + 1記事あたり上限)
    rng = random.Random(seed)
    rng.shuffle(normalized_items)

    if max_per_article > 0:
        article_counts: Dict[str, int] = defaultdict(int)
        sampled_items: List[Dict[str, Any]] = []
        for it in normalized_items:
            ct = get_clean_title(it["title"])
            if article_counts[ct] < max_per_article:
                article_counts[ct] += 1
                sampled_items.append(it)
            if max_chunks and len(sampled_items) >= max_chunks:
                break
    else:
        sampled_items = normalized_items[:max_chunks] if max_chunks else normalized_items

    print(f"[*] ロード完了: 全チャンク={len(raw_items):,}件 | 全ユニーク記事タイトル={len(corpus_titles):,}件 | 処理対象={len(sampled_items):,}件")
    return sampled_items, corpus_titles


# ==============================================================================
# GPU 自動最適化 & vLLM 安全エンジン構築・完全クリーンアップ
# ==============================================================================

def compute_gpu_profile_from_specs(
    device_name: str,
    mem_gb: float,
    cc_major: int,
    cc_minor: int,
) -> Dict[str, Any]:
    """
    GPU名・VRAM容量・Compute Capability から vLLM / PyTorch の最適実行設定を決定する。
    (G4 Blackwell / H100 Hopper / A100 Ampere / L4 Ada / T4 Turing 全世代自動対応)
    """
    name_l = (device_name or "").lower()
    blackwell_keywords = ("blackwell", "g4", "rtx pro 6000", "b200", "b100", "gb200")
    hopper_keywords = ("h100", "h200", "gh200")
    legacy_keywords = ("t4", "v100")

    base_meta = {
        "device_name": device_name,
        "mem_gb": round(float(mem_gb), 1),
        "compute_capability": f"{cc_major}.{cc_minor}",
    }

    # Tier 1: Blackwell (Colab G4 / RTX PRO 6000 Blackwell / B200 / B100)
    if cc_major >= 10 or any(kw in name_l for kw in blackwell_keywords):
        high_vram = mem_gb >= 40.0
        return {
            **base_meta,
            "arch_family": "Blackwell (G4 / B-Series)",
            "dtype": "bfloat16",
            "tf32": True,
            "gpu_memory_utilization": 0.88 if high_vram else 0.85,
            "enforce_eager": False,
            "max_num_seqs": 256 if high_vram else 128,
            "max_num_batched_tokens": 8192 if high_vram else 4096,
            "max_model_len": 4096,
            "batch_size": 2000 if high_vram else 1000,
            "reranker_batch_size": 64 if high_vram else 32,
        }

    # Tier 2: Hopper (H100 / H200 / GH200)
    if cc_major == 9 or any(kw in name_l for kw in hopper_keywords):
        return {
            **base_meta,
            "arch_family": "Hopper (H100 / H200)",
            "dtype": "bfloat16",
            "tf32": True,
            "gpu_memory_utilization": 0.88,
            "enforce_eager": False,
            "max_num_seqs": 256,
            "max_num_batched_tokens": 8192,
            "max_model_len": 4096,
            "batch_size": 2000,
            "reranker_batch_size": 64,
        }

    # Tier 5 (チェック順注意): Turing / Volta / 16.5GB以下レガシーGPU (T4 / V100)
    if cc_major <= 7 or any(kw in name_l for kw in legacy_keywords) or mem_gb <= 16.5:
        return {
            **base_meta,
            "arch_family": "Turing/Volta (T4 / V100)",
            "dtype": "float16",
            "tf32": False,
            "gpu_memory_utilization": 0.75,
            "enforce_eager": True,
            "max_num_seqs": 64,
            "max_num_batched_tokens": 2048,
            "max_model_len": 3072,
            "batch_size": 250,
            "reranker_batch_size": 16,
        }

    # Tier 3: Ampere / Ada High-VRAM (A100 40GB/80GB 等)
    if mem_gb >= 35.0 or "a100" in name_l:
        return {
            **base_meta,
            "arch_family": "Ampere/Ada High-VRAM (A100)",
            "dtype": "bfloat16",
            "tf32": True,
            "gpu_memory_utilization": 0.86,
            "enforce_eager": False,
            "max_num_seqs": 256,
            "max_num_batched_tokens": 8192,
            "max_model_len": 4096,
            "batch_size": 1500,
            "reranker_batch_size": 64,
        }

    # Tier 4: Ada / Ampere Mid-VRAM (L4 22.5GB / A10G / RTX 3090 / 4090)
    return {
        **base_meta,
        "arch_family": "Ada/Ampere Mid-VRAM (L4 / A10G)",
        "dtype": "bfloat16",
        "tf32": True,
        "gpu_memory_utilization": 0.82,
        "enforce_eager": False,
        "max_num_seqs": 128,
        "max_num_batched_tokens": 4096,
        "max_model_len": 4096,
        "batch_size": 600,
        "reranker_batch_size": 32,
    }


def get_vllm_runtime_config() -> Dict[str, Any]:
    import torch
    if not torch.cuda.is_available():
        return {
            "device_name": "CPU",
            "mem_gb": 0.0,
            "compute_capability": "0.0",
            "arch_family": "CPU Fallback",
            "dtype": "float16",
            "tf32": False,
            "gpu_memory_utilization": 0.75,
            "enforce_eager": True,
            "max_num_seqs": 32,
            "max_num_batched_tokens": 1024,
            "batch_size": 100,
            "reranker_batch_size": 8,
        }

    dev_name = torch.cuda.get_device_name(0)
    mem_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    cc_major, cc_minor = torch.cuda.get_device_capability(0)
    cfg = compute_gpu_profile_from_specs(dev_name, mem_gb, cc_major, cc_minor)

    if cfg["tf32"]:
        try:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            torch.set_float32_matmul_precision("high")
        except Exception:
            pass

    print(
        f"[*] GPU自動最適化プロファイル: {cfg['device_name']} | 世代={cfg['arch_family']} "
        f"| CC=sm_{cc_major}{cc_minor} | VRAM={cfg['mem_gb']}GB | dtype={cfg['dtype']} "
        f"| TF32={cfg['tf32']} | batch_size={cfg['batch_size']} | rerank_bs={cfg['reranker_batch_size']} "
        f"| enforce_eager={cfg['enforce_eager']}"
    )
    return cfg


def create_vllm_engine(
    model_path: str,
    runtime_cfg: Dict[str, Any],
    max_model_len: int = 1536,
) -> Any:
    """
    GPU最適化パラメータで vLLM エンジンを安全に構築する。
    Blackwell 等の最新アーキテクチャで CUDA Graph キャプチャ失敗が出た場合は
    自動的に enforce_eager=True へフォールバックする。
    """
    import torch
    from vllm import LLM

    _patch_colab_vllm_stdout()

    common_kwargs = {
        "model": model_path,
        "dtype": runtime_cfg["dtype"],
        "max_model_len": max_model_len,
        "gpu_memory_utilization": runtime_cfg["gpu_memory_utilization"],
        "max_num_seqs": runtime_cfg.get("max_num_seqs", 128),
        "max_num_batched_tokens": runtime_cfg.get("max_num_batched_tokens", 4096),
        "enable_prefix_caching": True,
        "trust_remote_code": True,
    }

    try:
        return LLM(**common_kwargs, enforce_eager=runtime_cfg["enforce_eager"])
    except Exception as e:
        if runtime_cfg["enforce_eager"]:
            raise
        print(
            f"[!] CUDA Graph / 高速モードでの vLLM 初期化に失敗 ({type(e).__name__}: {e})。"
            f" enforce_eager=True に自動フォールバックして再試行します..."
        )
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return LLM(**common_kwargs, enforce_eager=True)


def _format_duration(seconds: float) -> str:
    sec = max(0, int(round(seconds)))
    if sec < 60:
        return f"{sec}s"
    mins, s = divmod(sec, 60)
    if mins < 60:
        return f"{mins}m{s:02d}s"
    hrs, m = divmod(mins, 60)
    return f"{hrs}h{m:02d}m"


def format_progress_eta(done: int, total: int, elapsed_sec: float) -> str:
    """進捗率・経過時間・残り推定時間 (ETA)・処理速度を見やすく整形する"""
    total_safe = max(total, 1)
    pct = min(100.0, done / total_safe * 100.0)
    if done <= 0 or elapsed_sec <= 0.0:
        return f"{pct:5.1f}% | 経過 0s | 残り計算中..."
    rate = done / elapsed_sec
    eta_sec = max(0.0, (total_safe - done) / max(rate, 1e-6))
    return (
        f"{pct:5.1f}% | 経過 {_format_duration(elapsed_sec)} "
        f"| 残り約 {_format_duration(eta_sec)} ({rate:.1f}件/s)"
    )


def cleanup_vllm_memory(llm_instance: Any) -> None:
    """2モデル順次切り替えで OOM を防ぐための完全メモリ解放"""
    import torch
    try:
        from vllm.distributed.parallel_state import destroy_model_parallel
        destroy_model_parallel()
    except Exception:
        pass
    try:
        del llm_instance
    except Exception:
        pass
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


# ==============================================================================
# Stage 1: QAG モデル推論 + Pre-Filter + 第1層・第2層
# ==============================================================================

def _is_numeric_or_date_answer(ans: str) -> bool:
    """マルチホップのブリッジ語に使えない年号・数値・数量のみの回答かどうかを判定する。"""
    raw = normalize_text(ans).strip("『』「」〈〉《》")
    if not raw or len(raw) < 2:
        return True
    if re.fullmatch(r"[0-9０-９一二三四五六七八九十百千万億兆年月日世紀年代人個回位度%％・\-ー\s\.]+", raw):
        return True
    if re.search(
        r"(年|月|日|世紀|年代|歳|才|人|名|個|本|枚|冊|台|件|位|回|度|倍|割|%|％|円|ドル|"
        r"メートル|キロ|トン|cm|mm|km|kg|g|平方|マイル|時間|分|秒)$",
        raw,
    ):
        return True
    return False


def _make_qag_candidate_record(
    chunk_item: Dict[str, Any],
    pf: Dict[str, Any],
    gen_text: str,
    qag_logprob: float,
    min_qag_logprob: float,
    variant_index: int = 0,
    retry_recovered: bool = False,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    l1_res, parsed = validate_layer1_deterministic(chunk_item, gen_text)
    layer2_ok = bool(qag_logprob >= min_qag_logprob)
    rec = dict(chunk_item)
    rec.update({
        "clean_title": get_clean_title(chunk_item["title"]),
        "evidence": parsed["根拠文"] if parsed else "",
        "question": parsed["質問"] if parsed else "",
        "answer": parsed["答え"] if parsed else "",
        "raw_answer": parsed["raw_答え"] if parsed else "",
        "raw_generated_text": gen_text,
        "qa_variant_index": variant_index,
        "qag_retry_recovered": retry_recovered,
        **pf,
        **l1_res,
        "qag_mean_logprob": round(float(qag_logprob), 4),
        "layer2_ok": layer2_ok,
    })
    return rec, l1_res


def run_stage1_qag_generation(
    chunks: List[Dict[str, Any]],
    qag_model_path: str,
    min_qag_logprob: float,
    runtime_cfg: Dict[str, Any],
    fast_funnel: bool = True,
    qag_retry_n: int = 3,
    qag_retry_temp: float = 0.7,
    max_qa_per_chunk: int = 2,
    qag_retry_mode: str = "smart",
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Counter]:
    from vllm import SamplingParams
    from transformers import AutoTokenizer
    try:
        from vllm.sampling_params import GuidedDecodingParams
    except ImportError:
        GuidedDecodingParams = None

    stats = Counter()
    stats["input_chunks"] = len(chunks)

    # 0. Pre-Filter (全サブ項目を記録)
    valid_chunks: List[Dict[str, Any]] = []
    all_records: List[Dict[str, Any]] = []

    for ch in chunks:
        pf = evaluate_prefilter(ch)
        if not pf["prefilter_ok"]:
            for r in pf["prefilter_failed_rules"]:
                stats[f"fail_{r}"] += 1
            rec = dict(ch)
            rec.update({
                "clean_title": get_clean_title(ch.get("title", "")),
                **pf,
                "status": "FAIL_PRE_FILTER",
                "reject_reason": ", ".join(pf["prefilter_failed_rules"]),
            })
            all_records.append(rec)
        else:
            ch_copy = dict(ch)
            ch_copy["_pf_cache"] = pf
            valid_chunks.append(ch_copy)

    stats["prefilter_pass"] = len(valid_chunks)
    print(f"\n[Stage 1] Pre-Filter 通過: {len(valid_chunks):,}/{len(chunks):,} 件")
    if not valid_chunks:
        return [], all_records, stats

    # QAG Guided Decoding 設定
    if GuidedDecodingParams is not None:
        try:
            guided_arg = GuidedDecodingParams(regex=JSON_QA_REGEX)
        except Exception:
            guided_arg = {"regex": JSON_QA_REGEX}
    else:
        guided_arg = {"regex": JSON_QA_REGEX}

    def _make_qag_sp(temp: float, n_out: int) -> SamplingParams:
        top_p = 0.95 if temp > 0 else 1.0
        try:
            return SamplingParams(
                temperature=temp,
                top_p=top_p,
                n=n_out,
                max_tokens=256,
                logprobs=1,
                guided_decoding=guided_arg,
            )
        except Exception:
            return SamplingParams(
                temperature=temp,
                top_p=top_p,
                n=n_out,
                max_tokens=256,
                logprobs=1,
            )

    sampling_greedy = _make_qag_sp(0.0, 1)
    enable_retry = (qag_retry_mode != "off") and (qag_retry_n > 1)
    sampling_retry = _make_qag_sp(qag_retry_temp, max(int(qag_retry_n), 1)) if enable_retry else None

    max_model_len = int(runtime_cfg.get("max_model_len", 4096))
    max_input_tokens = max_model_len - 280
    print(
        f"[Stage 1] QAG Champion モデルをロード中: {qag_model_path} "
        f"(max_model_len={max_model_len}, retry_mode={qag_retry_mode}, retry_n={qag_retry_n}, max_qa_per_chunk={max_qa_per_chunk})"
    )
    tokenizer = AutoTokenizer.from_pretrained(qag_model_path, trust_remote_code=True)
    llm = create_vllm_engine(qag_model_path, runtime_cfg, max_model_len=max_model_len)

    reader_eval_targets: List[Dict[str, Any]] = []
    batch_size = runtime_cfg["batch_size"]
    pass1_entries: List[Tuple[Dict[str, Any], Dict[str, Any], str, Dict[str, Any], Dict[str, Any]]] = []
    retry_indices: List[int] = []

    t0 = time.time()
    for start in range(0, len(valid_chunks), batch_size):
        batch = valid_chunks[start : start + batch_size]
        safe_items: List[Dict[str, Any]] = []
        prompts: List[str] = []

        for it in batch:
            clean_title = get_clean_title(it["title"])
            text = normalize_text(it["text"])
            usr_msg = f"記事タイトル：{clean_title}\n本文：{text}\n"
            conv = [
                {"role": "system", "content": QAG_SYSTEM_PROMPT},
                {"role": "user", "content": usr_msg},
            ]
            prompt_str = tokenizer.apply_chat_template(conv, tokenize=False, add_generation_prompt=True)
            n_tok = len(tokenizer.encode(prompt_str, add_special_tokens=False))
            if n_tok > max_input_tokens:
                pf = it.pop("_pf_cache")
                stats["fail_prompt_too_long"] += 1
                rec = dict(it)
                rec.update({
                    "clean_title": clean_title,
                    **pf,
                    "l1_json_parse_ok": False,
                    "layer1_ok": False,
                    "layer1_failed_rules": [f"prompt_too_long ({n_tok} toks)"],
                    "status": "FAIL_PROMPT_TOO_LONG",
                    "reject_reason": f"prompt_too_long ({n_tok} > {max_input_tokens})",
                })
                all_records.append(rec)
                continue
            safe_items.append(it)
            prompts.append(prompt_str)

        outputs = llm.generate(prompts, sampling_greedy, use_tqdm=False) if prompts else []

        for it, p_str, out in zip(safe_items, prompts, outputs):
            pf = it.pop("_pf_cache")
            cand0 = out.outputs[0]
            gen_text = cand0.text.strip()
            num_toks = max(len(cand0.token_ids), 1)
            qag_logprob = cand0.cumulative_logprob / num_toks if cand0.cumulative_logprob is not None else -999.0

            rec, l1_res = _make_qag_candidate_record(
                it, pf, gen_text, qag_logprob, min_qag_logprob, variant_index=0, retry_recovered=False
            )
            e_idx = len(pass1_entries)
            pass1_entries.append((it, pf, p_str, rec, l1_res))

            if sampling_retry is not None:
                p1_ok = bool(l1_res["layer1_ok"] and rec["layer2_ok"])
                if qag_retry_mode == "all":
                    retry_indices.append(e_idx)
                elif qag_retry_mode == "smart":
                    if (not p1_ok) or _is_numeric_or_date_answer(rec.get("answer", "")):
                        retry_indices.append(e_idx)
                elif qag_retry_mode == "fail_only":
                    if not p1_ok:
                        retry_indices.append(e_idx)

        done = min(start + batch_size, len(valid_chunks))
        eta_str = format_progress_eta(done, len(valid_chunks), time.time() - t0)
        p1_ok_cnt = sum(1 for _, _, _, r, l1 in pass1_entries if l1["layer1_ok"] and r["layer2_ok"])
        print(
            f"  [Stage 1 Pass1] {done:,}/{len(valid_chunks):,} 件 ({eta_str}) "
            f"| L1+L2通過: {p1_ok_cnt:,} | Pass2対象: {len(retry_indices):,}"
        )

    # Pass 2: 不合格または数値答えチャンクの多様サンプリング回収（Prefix Cache再利用）
    extra_cands_by_idx: Dict[int, List[Tuple[Dict[str, Any], Dict[str, Any]]]] = defaultdict(list)
    if retry_indices and sampling_retry is not None:
        retry_bs = max(batch_size // max(int(qag_retry_n), 1), 32)
        t_r0 = time.time()
        print(f"  [Stage 1 Pass2] {len(retry_indices):,} チャンクに対し n={qag_retry_n} 多様生成を実行中...")
        for start in range(0, len(retry_indices), retry_bs):
            sub_idxs = retry_indices[start : start + retry_bs]
            sub_prompts = [pass1_entries[i][2] for i in sub_idxs]
            outputs = llm.generate(sub_prompts, sampling_retry, use_tqdm=False)
            for e_idx, out in zip(sub_idxs, outputs):
                it, pf, _, _, _ = pass1_entries[e_idx]
                for cand in out.outputs:
                    gen_text = cand.text.strip()
                    num_toks = max(len(cand.token_ids), 1)
                    qag_logprob = cand.cumulative_logprob / num_toks if cand.cumulative_logprob is not None else -999.0
                    c_rec, c_l1 = _make_qag_candidate_record(
                        it, pf, gen_text, qag_logprob, min_qag_logprob
                    )
                    extra_cands_by_idx[e_idx].append((c_rec, c_l1))
        print(f"  [Stage 1 Pass2] 完了 ({time.time() - t_r0:.1f}s)")

    # Pass 1 + Pass 2 の候補統合（答えの正規化一致で重複除去、非数値エンティティ＆高logprobを優先）
    max_per_chunk = max(int(max_qa_per_chunk), 1)
    for e_idx, (it, pf, _, p1_rec, p1_l1) in enumerate(pass1_entries):
        p1_passed = bool(p1_l1["layer1_ok"] and p1_rec["layer2_ok"])
        pool = [(p1_rec, p1_l1)] + extra_cands_by_idx.get(e_idx, [])
        passing = [(r, l1) for r, l1 in pool if l1["layer1_ok"] and r["layer2_ok"]]

        if passing:
            passing.sort(
                key=lambda x: (
                    0 if _is_numeric_or_date_answer(x[0].get("answer", "")) else 1,
                    float(x[0].get("qag_mean_logprob", -999.0)),
                ),
                reverse=True,
            )
            chosen: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []
            seen_ans_norm: Set[str] = set()
            for c_rec, c_l1 in passing:
                a_norm = normalize_for_eval(c_rec.get("answer", ""))
                if not a_norm or a_norm in seen_ans_norm:
                    continue
                seen_ans_norm.add(a_norm)
                chosen.append((c_rec, c_l1))
                if len(chosen) >= max_per_chunk:
                    break

            for v_idx, (c_rec, c_l1) in enumerate(chosen):
                c_rec["qa_variant_index"] = v_idx
                c_rec["qag_retry_recovered"] = (not p1_passed)
                if not p1_passed and v_idx == 0:
                    stats["qag_retry_recovered"] += 1
                if v_idx > 0:
                    stats["multi_qa_extra_variants"] += 1
                stats["layer1_pass"] += 1
                stats["layer2_pass"] += 1
                all_records.append(c_rec)
                reader_eval_targets.append(c_rec)
        else:
            for r in p1_l1["layer1_failed_rules"]:
                stats[f"fail_{r}"] += 1
            if not p1_rec["layer2_ok"]:
                stats["fail_layer2_logprob"] += 1
            if p1_l1["layer1_ok"]:
                stats["layer1_pass"] += 1
            all_records.append(p1_rec)
            if not fast_funnel and p1_l1["l1_json_parse_ok"] and p1_rec["question"] and p1_rec["answer"]:
                reader_eval_targets.append(p1_rec)

    elapsed = time.time() - t0
    mode_label = "高速足切りモード" if fast_funnel else "全件フルスコア分析モード"
    print(
        f"[Stage 1] 完了 ({elapsed:.1f}s, {mode_label}) -> Stage 2 (Reader) 計測対象: {len(reader_eval_targets):,} 件 "
        f"(リトライ救済={stats['qag_retry_recovered']:,}, 追加多様QA={stats['multi_qa_extra_variants']:,})"
    )

    cleanup_vllm_memory(llm)
    return reader_eval_targets, all_records, stats


# ==============================================================================
# Stage 2: QA Reader (Step 1780) による読解往復一貫性検証 (第3層)
# ==============================================================================

def run_stage2_reader_roundtrip(
    targets: List[Dict[str, Any]],
    reader_model_path: str,
    min_reader_f1: float,
    min_reader_logprob: float,
    runtime_cfg: Dict[str, Any],
    fast_funnel: bool = True,
) -> Tuple[List[Dict[str, Any]], Counter]:
    from vllm import LLM, SamplingParams
    from transformers import AutoTokenizer

    stats = Counter()
    if not targets:
        return [], stats

    max_model_len = int(runtime_cfg.get("max_model_len", 4096))
    max_input_tokens = max_model_len - 80
    print(f"\n[Stage 2] QA Reader Champion モデルをロード中: {reader_model_path} (max_model_len={max_model_len})")
    tokenizer = AutoTokenizer.from_pretrained(reader_model_path, trust_remote_code=True)
    llm = create_vllm_engine(reader_model_path, runtime_cfg, max_model_len=max_model_len)

    sampling_params = SamplingParams(
        temperature=0.0,
        max_tokens=64,
        logprobs=1,
    )

    reranker_targets: List[Dict[str, Any]] = []
    batch_size = runtime_cfg["batch_size"]
    t0 = time.time()

    for start in range(0, len(targets), batch_size):
        batch = targets[start : start + batch_size]
        safe_recs: List[Dict[str, Any]] = []
        prompts: List[str] = []
        for rec in batch:
            conv = [
                {"role": "system", "content": READER_SYSTEM_PROMPT},
                {"role": "user", "content": build_reader_user_prompt(
                    rec["clean_title"], normalize_text(rec["text"]), rec["question"]
                )},
            ]
            prompt_str = tokenizer.apply_chat_template(conv, tokenize=False, add_generation_prompt=True)
            n_tok = len(tokenizer.encode(prompt_str, add_special_tokens=False))
            if n_tok > max_input_tokens:
                stats["fail_l3_prompt_too_long"] += 1
                rec["l3_roundtrip_f1_ok"] = False
                rec["l3_reader_logprob_ok"] = False
                rec["layer3_ok"] = False
                continue
            safe_recs.append(rec)
            prompts.append(prompt_str)

        outputs = llm.generate(prompts, sampling_params, use_tqdm=False) if prompts else []

        for rec, out in zip(safe_recs, outputs):
            cand = out.outputs[0]
            pred = normalize_text(cand.text)
            num_toks = max(len(cand.token_ids), 1)
            r_logprob = (
                cand.cumulative_logprob / num_toks
                if cand.cumulative_logprob is not None
                else -999.0
            )

            gold = rec["answer"]
            prec, recall, char_f1 = compute_char_f1(pred, gold)
            p_norm, g_norm = normalize_for_eval(pred), normalize_for_eval(gold)
            is_em = bool(p_norm and g_norm and p_norm == g_norm)
            is_contained = bool(p_norm and g_norm and (g_norm in p_norm or p_norm in g_norm))

            l3_roundtrip_f1_ok = (
                (char_f1 >= min_reader_f1) or (is_contained and char_f1 >= 0.70)
            ) and not has_numeric_mismatch(p_norm, g_norm)
            l3_reader_logprob_ok = (r_logprob >= min_reader_logprob)
            layer3_ok = l3_roundtrip_f1_ok and l3_reader_logprob_ok

            rec["reader_pred"] = pred
            rec["reader_em"] = is_em
            rec["reader_contained"] = is_contained
            rec["reader_precision"] = round(float(prec), 4)
            rec["reader_recall"] = round(float(recall), 4)
            rec["reader_char_f1"] = round(float(char_f1), 4)
            rec["reader_mean_logprob"] = round(float(r_logprob), 4)
            rec["l3_roundtrip_f1_ok"] = l3_roundtrip_f1_ok
            rec["l3_reader_logprob_ok"] = l3_reader_logprob_ok
            rec["layer3_ok"] = layer3_ok

            if not l3_roundtrip_f1_ok:
                stats["fail_l3_roundtrip_f1_ok"] += 1
            if not l3_reader_logprob_ok:
                stats["fail_l3_reader_logprob_ok"] += 1
            if layer3_ok:
                stats["layer3_pass_all_evaluated"] += 1

            if fast_funnel:
                if layer3_ok:
                    reranker_targets.append(rec)
            else:
                reranker_targets.append(rec)

        done = min(start + batch_size, len(targets))
        eta_str = format_progress_eta(done, len(targets), time.time() - t0)
        print(
            f"  [Stage 2] {done:,}/{len(targets):,} 件 ({eta_str}) "
            f"| Reader一致合格: {stats['layer3_pass_all_evaluated']:,}"
        )

    elapsed = time.time() - t0
    print(f"[Stage 2] 完了 ({elapsed:.1f}s) -> Reader往復合格 (計測対象内): {stats['layer3_pass_all_evaluated']:,}/{len(targets):,} 件")

    cleanup_vllm_memory(llm)
    return reranker_targets, stats


# ==============================================================================
# Stage 3 (オプション): Ruri v3 Reranker による関連度スコア選別 (第4層)
# ==============================================================================

def run_stage3_ruri_reranker(
    targets: List[Dict[str, Any]],
    min_reranker_score: float,
    runtime_cfg: Optional[Dict[str, Any]] = None,
    batch_size: Optional[int] = None,
) -> Counter:
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification

    stats = Counter()
    if not targets:
        return stats

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        use_bf16 = (runtime_cfg or {}).get("dtype") == "bfloat16"
        dtype = torch.bfloat16 if use_bf16 else torch.float16
    else:
        dtype = torch.float32

    if batch_size is None:
        batch_size = int((runtime_cfg or {}).get("reranker_batch_size", 16))

    print(
        f"\n[Stage 3] Ruri Reranker ({RURI_RERANKER_ID}) をロード中 "
        f"(device={device}, dtype={dtype}, batch_size={batch_size})..."
    )

    tokenizer = AutoTokenizer.from_pretrained(RURI_RERANKER_ID, revision=RURI_RERANKER_REV)
    model = AutoModelForSequenceClassification.from_pretrained(
        RURI_RERANKER_ID, revision=RURI_RERANKER_REV, torch_dtype=dtype
    ).to(device).eval()

    t0 = time.time()
    total_batches = (len(targets) + batch_size - 1) // batch_size
    log_every = max(1, total_batches // 10)

    with torch.inference_mode():
        for b_idx, i in enumerate(range(0, len(targets), batch_size), start=1):
            batch = targets[i : i + batch_size]
            queries = [rec["question"] for rec in batch]
            passages = [f"{rec['clean_title']}\n{normalize_text(rec['text'])}" for rec in batch]

            tok = tokenizer(
                queries, passages, padding=True, truncation=True, max_length=512, return_tensors="pt"
            ).to(device)
            logits = model(**tok).logits.float()

            # T4 float16 等で NaN が発生した場合は float32 へ自動フォールバック
            if torch.isnan(logits).any() and dtype != torch.float32:
                print("[!] Reranker で NaN を検知したため torch.float32 へフォールバックします...")
                model = model.to(torch.float32)
                dtype = torch.float32
                logits = model(**tok).logits.float()

            raw_scores = logits[:, 0] if logits.shape[-1] == 1 else logits[:, -1]
            probs = torch.sigmoid(raw_scores).cpu().tolist()

            for rec, raw_logit, prob in zip(batch, raw_scores.cpu().tolist(), probs):
                layer4_ok = bool(prob >= min_reranker_score)
                rec["ruri_reranker_logit"] = round(float(raw_logit), 4)
                rec["ruri_reranker_score"] = round(float(prob), 4)
                rec["layer4_ok"] = layer4_ok
                if layer4_ok:
                    stats["layer4_reranker_pass"] += 1
                else:
                    stats["fail_layer4_reranker"] += 1

            done = min(i + batch_size, len(targets))
            if b_idx == 1 or b_idx % log_every == 0 or done == len(targets):
                eta_str = format_progress_eta(done, len(targets), time.time() - t0)
                print(
                    f"  [Stage 3] {done:,}/{len(targets):,} 件 ({eta_str}) "
                    f"| Reranker合格: {stats['layer4_reranker_pass']:,}"
                )

    elapsed = time.time() - t0
    del model, tokenizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print(f"[Stage 3] 完了 ({elapsed:.1f}s) -> Reranker合格: {stats['layer4_reranker_pass']:,}/{len(targets):,} 件")
    return stats


# ==============================================================================
# 最終判定統合・マルチホップ接続メタデータ付与
# ==============================================================================

def enrich_multihop_metadata(records: List[Dict[str, Any]], corpus_titles: Set[str]) -> None:
    """次工程 (ボトムアップ・マルチホップ合成) に直結するメタデータを全レコードに付与"""
    for rec in records:
        q = rec.get("question", "")
        ans = rec.get("answer", "")
        ct = rec.get("clean_title", "")
        rec["has_subject_in_question"] = bool(ct and q and ct in q)
        rec["relativized_question"] = relativize_question(q) if q else ""
        rec["is_bridge_candidate"] = bool(ans and ans != ct and ans in corpus_titles)


def finalize_all_records(
    all_records: List[Dict[str, Any]],
    use_reranker: bool,
    corpus_titles: Set[str],
) -> List[Dict[str, Any]]:
    """
    全レコードに対して全フィルターの最終統合判定 (all_filters_ok, failed_filters, status) と
    不足スコアのデフォルト値 (None) を統一付与し、分析用・合格用レコードを完成させる。
    """
    enrich_multihop_metadata(all_records, corpus_titles)
    final_passed: List[Dict[str, Any]] = []

    for rec in all_records:
        # 未計測ステージのデフォルト補完
        rec.setdefault("evidence", "")
        rec.setdefault("question", "")
        rec.setdefault("answer", "")
        rec.setdefault("raw_answer", "")
        rec.setdefault("qag_mean_logprob", None)
        rec.setdefault("layer1_ok", False)
        rec.setdefault("layer1_failed_rules", [])
        rec.setdefault("layer2_ok", False)
        rec.setdefault("reader_pred", None)
        rec.setdefault("reader_em", None)
        rec.setdefault("reader_contained", None)
        rec.setdefault("reader_precision", None)
        rec.setdefault("reader_recall", None)
        rec.setdefault("reader_char_f1", None)
        rec.setdefault("reader_mean_logprob", None)
        rec.setdefault("l3_roundtrip_f1_ok", None)
        rec.setdefault("l3_reader_logprob_ok", None)
        rec.setdefault("layer3_ok", False)
        rec.setdefault("ruri_reranker_logit", None)
        rec.setdefault("ruri_reranker_score", None)
        rec.setdefault("layer4_ok", None)

        failed_filters: List[str] = []
        if not rec.get("prefilter_ok", False):
            failed_filters.extend(rec.get("prefilter_failed_rules", ["prefilter_ok"]))
        else:
            if not rec.get("layer1_ok", False):
                failed_filters.extend(rec.get("layer1_failed_rules", ["layer1_ok"]))
            if not rec.get("layer2_ok", False):
                failed_filters.append("layer2_qag_logprob")
            if rec.get("l3_roundtrip_f1_ok") is False:
                failed_filters.append("l3_roundtrip_f1_ok")
            if rec.get("l3_reader_logprob_ok") is False:
                failed_filters.append("l3_reader_logprob_ok")
            if rec.get("l3_roundtrip_f1_ok") is None:
                failed_filters.append("layer3_not_evaluated")
            if use_reranker:
                if rec.get("layer4_ok") is False:
                    failed_filters.append("layer4_reranker")
                elif rec.get("layer4_ok") is None:
                    failed_filters.append("layer4_not_evaluated")

        all_ok = (len(failed_filters) == 0)
        rec["failed_filters"] = failed_filters
        rec["all_filters_ok"] = all_ok
        rec["status"] = "PASS" if all_ok else "FAIL"
        rec["reject_reason"] = "OK" if all_ok else ", ".join(failed_filters)

        if all_ok:
            final_passed.append(rec)

    return final_passed


# ==============================================================================
# セルフテスト (--self_test: GPU不要でローカル環境でも完全動作確認可能)
# ==============================================================================

def run_self_test() -> None:
    print("=================================================================")
    print(" 🧪 【セルフテスト開始】 全フィルター全項目記録 / 形態素境界 / 統計統合")
    print("=================================================================")

    sample_chunk = {
        "chunk_id": 1001,
        "title": "ルーヴル美術館（フランス）",
        "section_heading": "概要",
        "text": "ルーヴル美術館は、フランスのパリにある国立美術館である。1793年に開館し、モナ・リザなどの名画を所蔵している。毎年世界各国から数百万人の来館者が訪れる有名な文化施設として知られる。",
    }

    # Pre-filter test
    pf_ok = evaluate_prefilter(sample_chunk)
    assert pf_ok["prefilter_ok"] is True and pf_ok["prefilter_failed_rules"] == []
    print(f"[PASS] Pre-Filter (有効): {pf_ok}")

    noise_chunk = {"chunk_id": 1002, "title": "パリ (曖昧さ回避)", "section_heading": "脚注", "text": "短い文。"}
    pf_ng = evaluate_prefilter(noise_chunk)
    assert pf_ng["prefilter_ok"] is False
    assert set(pf_ng["prefilter_failed_rules"]) >= {"pf_title_ok", "pf_section_ok", "pf_length_ok", "pf_sentence_count_ok"}
    print(f"[PASS] Pre-Filter (複合違反全記録): {pf_ng['prefilter_failed_rules']}")

    one_sent_rich = {
        "chunk_id": 1003,
        "title": "ルーヴル美術館",
        "section_heading": "概要",
        "text": "ルーヴル美術館は、1793年にフランスのパリ中心部で開館した歴史的な施設であり、レオナルド・ダ・ヴィンチのモナ・リザをはじめ数多くの著名な美術作品を所蔵・展示している世界最大級の国立美術館である。",
    }
    assert evaluate_prefilter(one_sent_rich)["prefilter_ok"] is True
    assert _is_numeric_or_date_answer("1793年") is True
    assert _is_numeric_or_date_answer("モナ・リザ") is False
    assert has_numeric_mismatch("2020年", "2021年") is True
    assert has_numeric_mismatch("2021", "2021年") is False
    print("[PASS] 1文充実チャンク許容 Pre-Filter & 数値/固有実体判別 & 数値一致ガード")

    # Layer 1 tests (非早期リターンで全サブ項目が記録されることを確認)
    cases = [
        (
            "正常なQA",
            json.dumps({
                "根拠文": "ルーヴル美術館は、フランスのパリにある国立美術館である。",
                "質問": "ルーヴル美術館が所在する都市はどこですか？",
                "答え": "パリ"
            }, ensure_ascii=False),
            True,
            [],
        ),
        (
            "複合違反: 指示語 + 答え漏洩",
            json.dumps({
                "根拠文": "ルーヴル美術館は、フランスのパリにある国立美術館である。",
                "質問": "このパリにある美術館はどこですか？",
                "答え": "パリ"
            }, ensure_ascii=False),
            False,
            ["l1_no_ambiguous_pronoun_ok", "l1_no_answer_leak_ok"],
        ),
        (
            "根拠文改変 + 簡体字 + 根拠に答えなし + タイトル答え",
            json.dumps({
                "根拠文": "フランスにある世界最大の美術館だ。",
                "質問": "ルーヴル美術館在哪个？",
                "答え": "ルーヴル美術館"
            }, ensure_ascii=False),
            False,
            ["l1_no_chinese_ok", "l1_evidence_exact_ok", "l1_answer_in_evidence_ok", "l1_no_answer_leak_ok", "l1_answer_not_title_ok"],
        ),
    ]

    for label, raw_json, expected_ok, expected_failed in cases:
        l1_res, parsed = validate_layer1_deterministic(sample_chunk, raw_json)
        assert l1_res["layer1_ok"] == expected_ok, f"Test '{label}' failed: got {l1_res}"
        for ef in expected_failed:
            assert ef in l1_res["layer1_failed_rules"], f"Missing expected rule '{ef}' in {l1_res['layer1_failed_rules']}"
        print(f"[PASS] Layer 1 [{label}]: ok={l1_res['layer1_ok']}, failed={l1_res['layer1_failed_rules']}")

    # 統合ファイナライズテスト (NGレコードにも Reader F1 が残ることを確認)
    mock_records = [
        {
            **sample_chunk,
            "clean_title": "ルーヴル美術館",
            **pf_ok,
            **(validate_layer1_deterministic(sample_chunk, cases[0][1])[0]),
            "evidence": "ルーヴル美術館は、フランスのパリにある国立美術館である。",
            "question": "ルーヴル美術館が所在する都市はどこですか？",
            "answer": "パリ",
            "qag_mean_logprob": -0.15,
            "layer2_ok": True,
            "reader_pred": "パリ",
            "reader_em": True,
            "reader_contained": True,
            "reader_char_f1": 1.0,
            "reader_mean_logprob": -0.05,
            "l3_roundtrip_f1_ok": True,
            "l3_reader_logprob_ok": True,
            "layer3_ok": True,
        },
        {
            **sample_chunk,
            "clean_title": "ルーヴル美術館",
            **pf_ok,
            **(validate_layer1_deterministic(sample_chunk, cases[1][1])[0]),
            "evidence": "ルーヴル美術館は、フランスのパリにある国立美術館である。",
            "question": "このパリにある美術館はどこですか？",
            "answer": "パリ",
            "qag_mean_logprob": -0.52,
            "layer2_ok": False,
            "reader_pred": "パリ",
            "reader_em": True,
            "reader_contained": True,
            "reader_char_f1": 1.0,
            "reader_mean_logprob": -0.12,
            "l3_roundtrip_f1_ok": True,
            "l3_reader_logprob_ok": True,
            "layer3_ok": True,
        },
    ]
    gold_out = finalize_all_records(mock_records, use_reranker=False, corpus_titles={"ルーヴル美術館", "パリ"})
    assert len(gold_out) == 1
    assert mock_records[1]["all_filters_ok"] is False
    assert mock_records[1]["reader_char_f1"] == 1.0
    assert set(mock_records[1]["failed_filters"]) == {"l1_no_ambiguous_pronoun_ok", "l1_no_answer_leak_ok", "layer2_qag_logprob"}
    print(f"[PASS] 全件詳細統合 (NG品もF1=1.0と全失敗理由を保持): failed_filters={mock_records[1]['failed_filters']}")

    # GPU 自動プロファイル検出テスト (G4 Blackwell / H100 / A100 / L4 / T4)
    g4_96 = compute_gpu_profile_from_specs("NVIDIA RTX PRO 6000 Blackwell Server Edition", 96.0, 10, 0)
    assert "Blackwell" in g4_96["arch_family"] and g4_96["dtype"] == "bfloat16" and g4_96["batch_size"] == 2000 and g4_96["tf32"] is True
    g4_48 = compute_gpu_profile_from_specs("NVIDIA G4 Blackwell", 48.0, 10, 0)
    assert "Blackwell" in g4_48["arch_family"] and g4_48["dtype"] == "bfloat16" and g4_48["batch_size"] == 2000
    h100 = compute_gpu_profile_from_specs("NVIDIA H100 80GB HBM3", 80.0, 9, 0)
    assert "Hopper" in h100["arch_family"] and h100["dtype"] == "bfloat16" and h100["batch_size"] == 2000
    a100 = compute_gpu_profile_from_specs("NVIDIA A100-SXM4-40GB", 40.0, 8, 0)
    assert a100["dtype"] == "bfloat16" and a100["batch_size"] == 1500
    l4 = compute_gpu_profile_from_specs("NVIDIA L4", 22.5, 8, 9)
    assert l4["dtype"] == "bfloat16" and l4["batch_size"] == 600
    t4 = compute_gpu_profile_from_specs("Tesla T4", 15.0, 7, 5)
    assert t4["dtype"] == "float16" and t4["enforce_eager"] is True and t4["batch_size"] == 250 and t4["tf32"] is False
    print("[PASS] GPU全世代自動最適化プロファイル (G4 Blackwell / H100 / A100 / L4 / T4) 判定正常")
    print("=================================================================")
    print(" 🎉 全セルフテスト正常合格！")
    print("=================================================================")


# ==============================================================================
# 可視化・Google Drive 自動同期ユーティリティ
# ==============================================================================

def _safe_mean(vals: List[Optional[float]]) -> Optional[float]:
    valid = [v for v in vals if v is not None]
    return round(sum(valid) / len(valid), 4) if valid else None


def plot_filter_diagnostics(all_records: List[Dict[str, Any]], output_dir: str) -> Optional[str]:
    """
    合否カテゴリ別の Reader 文字 F1 ヒストグラム、および
    QAG 平均対数尤度 × Reader 文字 F1 の散布図を描画して保存する。
    """
    evaluated = [
        r for r in all_records
        if r.get("prefilter_ok") and r.get("l1_json_parse_ok") and r.get("reader_char_f1") is not None
    ]
    if not evaluated:
        return None

    try:
        import matplotlib.pyplot as plt
    except Exception as e:
        print(f"[*] グラフ描画スキップ (matplotlib未導入): {e}")
        return None

    pass_f1 = [r["reader_char_f1"] for r in evaluated if r.get("all_filters_ok")]
    l1_fail_f1 = [r["reader_char_f1"] for r in evaluated if not r.get("layer1_ok")]
    l2_fail_f1 = [r["reader_char_f1"] for r in evaluated if r.get("layer1_ok") and not r.get("layer2_ok")]
    l3_fail_f1 = [
        r["reader_char_f1"] for r in evaluated
        if r.get("layer1_ok") and r.get("layer2_ok") and not r.get("layer3_ok")
    ]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # 左図: 合否グループ別 Reader F1 ヒストグラム
    ax1 = axes[0]
    bins = [i / 10.0 for i in range(0, 11)]
    if pass_f1:
        ax1.hist(pass_f1, bins=bins, alpha=0.65, label=f"PASS (n={len(pass_f1)})", color="forestgreen")
    if l1_fail_f1:
        ax1.hist(l1_fail_f1, bins=bins, alpha=0.55, label=f"Layer1 Fail (n={len(l1_fail_f1)})", color="crimson")
    if l2_fail_f1:
        ax1.hist(l2_fail_f1, bins=bins, alpha=0.55, label=f"Layer2 Fail (n={len(l2_fail_f1)})", color="darkorange")
    if l3_fail_f1:
        ax1.hist(l3_fail_f1, bins=bins, alpha=0.55, label=f"Layer3 Fail (n={len(l3_fail_f1)})", color="royalblue")

    ax1.set_title("Reader Char-F1 Distribution by Filter Status", fontsize=12, fontweight="bold")
    ax1.set_xlabel("Reader Char-F1 Score", fontsize=11)
    ax1.set_ylabel("Count", fontsize=11)
    ax1.grid(True, linestyle="--", alpha=0.5)
    ax1.legend(loc="upper left", fontsize=9)

    # 右図: QAG Logprob vs Reader F1 散布図
    ax2 = axes[1]
    for label, subset, color in [
        ("PASS", [r for r in evaluated if r.get("all_filters_ok")], "forestgreen"),
        ("Layer1 Fail", [r for r in evaluated if not r.get("layer1_ok")], "crimson"),
        ("Layer2 Fail", [r for r in evaluated if r.get("layer1_ok") and not r.get("layer2_ok")], "darkorange"),
        ("Layer3 Fail", [r for r in evaluated if r.get("layer1_ok") and r.get("layer2_ok") and not r.get("layer3_ok")], "royalblue"),
    ]:
        pts = [(r.get("qag_mean_logprob"), r.get("reader_char_f1")) for r in subset if r.get("qag_mean_logprob") is not None]
        if pts:
            xs, ys = zip(*pts)
            ax2.scatter(xs, ys, alpha=0.55, s=18, label=label, color=color)

    ax2.set_title("QAG Mean LogProb vs Reader Char-F1", fontsize=12, fontweight="bold")
    ax2.set_xlabel("QAG Mean LogProb", fontsize=11)
    ax2.set_ylabel("Reader Char-F1 Score", fontsize=11)
    ax2.grid(True, linestyle="--", alpha=0.5)
    ax2.legend(loc="lower right", fontsize=9)

    plt.tight_layout()
    plot_path = os.path.join(output_dir, "filter_f1_diagnostics.png")
    plt.savefig(plot_path, dpi=150)
    plt.close(fig)
    print(f"[*] 📊 F1 診断グラフを保存しました: {plot_path}")

    try:
        if any(k in sys.modules for k in ["google.colab", "ipykernel"]):
            from IPython.display import display, Image
            display(Image(filename=plot_path))
    except Exception:
        pass

    return plot_path


def sync_outputs_to_drive(output_dir: str) -> Optional[str]:
    """Google Colab 環境で Google Drive へ出力ファイル一式を自動同期"""
    drive_root = "/content/drive/MyDrive"
    if not os.path.exists(drive_root):
        return None
    folder_name = os.path.basename(os.path.abspath(output_dir))
    drive_dest = os.path.join(drive_root, "generate_eval_data", "Qwen-LoRA", folder_name)
    if os.path.abspath(output_dir) == os.path.abspath(drive_dest):
        return drive_dest
    try:
        os.makedirs(drive_dest, exist_ok=True)
        shutil.copytree(output_dir, drive_dest, dirs_exist_ok=True)
        print(f"☁️ Google Drive へ出力一式を自動同期完了: {drive_dest}")
        return drive_dest
    except Exception as e:
        print(f"⚠️ Google Drive 自動同期スキップ: {e}")
        return None


# ==============================================================================
# メイン処理
# ==============================================================================


def main():
    parser = argparse.ArgumentParser(description="High-Purity Single-Hop Gold QA Synthesis with Full Filter Diagnostics")
    parser.add_argument("--chunks_source", type=str, default=None, help="配布チャンクフォルダまたはjsonlファイル")
    parser.add_argument("--output_dir", type=str, default="single_hop_gold_qa_out", help="出力ディレクトリ")
    parser.add_argument("--qag_model_path", type=str, default=None, help="学習済みQAGマージモデルのパス")
    parser.add_argument("--answerer_model_path", "--reader_model_path", dest="answerer_model_path", type=str, default=None, help="学習済みAnswerer/Readerマージモデルのパス")
    parser.add_argument("--max_chunks", type=int, default=200000, help="処理対象チャンク上限数 (デフォルト: 200000)")
    parser.add_argument("--max_per_article", type=int, default=5, help="1記事あたりの最大チャンク抽出数 (多様性確保, デフォルト: 5)")
    parser.add_argument("--seed", type=int, default=42, help="サンプリング用乱数シード")
    parser.add_argument("--qag_retry_n", type=int, default=3, help="Pass2 多様リトライ生成サンプル数 (1で無効, デフォルト: 3)")
    parser.add_argument("--qag_retry_temp", type=float, default=0.7, help="Pass2 生成温度 (デフォルト: 0.7)")
    parser.add_argument("--max_qa_per_chunk", type=int, default=2, help="1チャンクあたり採用する異なる答えの最大QA数 (デフォルト: 2)")
    parser.add_argument("--qag_retry_mode", type=str, default="smart", choices=["smart", "all", "fail_only", "off"], help="Pass2 対象選定 (smart=失敗+数値答えのみ, all=全チャンク)")
    parser.add_argument("--min_qag_logprob", type=float, default=-0.25, help="第2層: QAG平均対数尤度しきい値 (デフォルト: -0.25)")
    parser.add_argument("--min_answerer_f1", "--min_reader_f1", dest="min_answerer_f1", type=float, default=0.80, help="第3層: Answerer/Reader読解往復の文字F1しきい値")
    parser.add_argument("--min_answerer_logprob", "--min_reader_logprob", dest="min_answerer_logprob", type=float, default=-0.40, help="第3層: Answerer/Reader平均対数尤度しきい値")
    parser.add_argument("--use_reranker", action="store_true", help="第4層: Ruri v3 Reranker 検証を有効化")
    parser.add_argument("--min_reranker_score", type=float, default=0.85, help="第4層: Ruriスコアしきい値 (sigmoid後)")
    parser.add_argument("--full_diagnostics", action="store_true", help="全件全層検査モード (L1/L2/L3不合格品も以降で全件評価)")
    parser.add_argument("--fast_funnel", action="store_true", help="(デフォルト有効・互換用) 途中フィルター不合格品をスキップして高速実行")
    parser.add_argument("--self_test", action="store_true", help="GPU不要のセルフテストを実行")
    args = parser.parse_args()
    args.reader_model_path = args.answerer_model_path
    args.min_reader_f1 = args.min_answerer_f1
    args.min_reader_logprob = args.min_answerer_logprob

    if args.self_test:
        run_self_test()
        return

    fast_funnel = not args.full_diagnostics

    chunks_source = auto_find_chunks_source(args.chunks_source)
    if not chunks_source:
        raise FileNotFoundError("チャンクデータが見つかりません。--chunks_source でパスを指定してください。")

    qag_model_path = auto_find_qag_model(args.qag_model_path)
    reader_model_path = auto_find_reader_model(args.answerer_model_path)
    os.makedirs(args.output_dir, exist_ok=True)

    runtime_cfg = get_vllm_runtime_config()
    print(f"[*] 実行GPU環境: {runtime_cfg.get('device_name', 'CPU')} (世代={runtime_cfg.get('arch_family')}, VRAM {runtime_cfg.get('mem_gb', 0)} GB, dtype={runtime_cfg['dtype']})")
    print(f"[*] フィルタ実行モード: {'高速漏斗スキップ (fast_funnel / 本番標準)' if fast_funnel else '全件全層検査 (full_diagnostics)'}")

    # 1. チャンクロード
    chunks, corpus_titles = load_corpus_chunks(
        chunks_source,
        max_chunks=args.max_chunks,
        max_per_article=args.max_per_article,
        seed=args.seed,
    )

    # 2. Stage 1: QAG生成 + Pre-Filter + 第1層 + 第2層 (Pass2 多様回収含む)
    stage2_targets, all_records, stats1 = run_stage1_qag_generation(
        chunks=chunks,
        qag_model_path=qag_model_path,
        min_qag_logprob=args.min_qag_logprob,
        runtime_cfg=runtime_cfg,
        fast_funnel=fast_funnel,
        qag_retry_n=args.qag_retry_n,
        qag_retry_temp=args.qag_retry_temp,
        max_qa_per_chunk=args.max_qa_per_chunk,
        qag_retry_mode=args.qag_retry_mode,
    )

    # 3. Stage 2: QA Reader 読解往復一貫性検証 (第3層)
    stage3_targets, stats2 = run_stage2_reader_roundtrip(
        targets=stage2_targets,
        reader_model_path=reader_model_path,
        min_reader_f1=args.min_answerer_f1,
        min_reader_logprob=args.min_answerer_logprob,
        runtime_cfg=runtime_cfg,
        fast_funnel=fast_funnel,
    )

    # 4. Stage 3 (オプション): Ruri Reranker (第4層)
    stats3 = Counter()
    if args.use_reranker and stage3_targets:
        stats3 = run_stage3_ruri_reranker(
            targets=stage3_targets,
            min_reranker_score=args.min_reranker_score,
            runtime_cfg=runtime_cfg,
        )

    # 5. 全レコードの最終統合判定 & マルチホップ接続メタデータ付与
    final_passed = finalize_all_records(
        all_records=all_records,
        use_reranker=args.use_reranker,
        corpus_titles=corpus_titles,
    )

    gold_path = os.path.join(args.output_dir, "single_hop_gold_qa.jsonl")
    with open(gold_path, "w", encoding="utf-8") as f:
        for r in final_passed:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    details_path = os.path.join(args.output_dir, "single_hop_all_details.jsonl")
    with open(details_path, "w", encoding="utf-8") as f:
        for r in all_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # 6. 詳細分析サマリー集計
    evaluated_qa = [r for r in all_records if r.get("prefilter_ok") and r.get("l1_json_parse_ok")]
    pass_group = [r for r in evaluated_qa if r["all_filters_ok"]]
    fail_group = [r for r in evaluated_qa if not r["all_filters_ok"]]
    l1_fail_group = [r for r in evaluated_qa if not r["layer1_ok"]]
    l2_fail_group = [r for r in evaluated_qa if not r["layer2_ok"]]

    cum_l1 = sum(1 for r in evaluated_qa if r["layer1_ok"])
    cum_l12 = sum(1 for r in evaluated_qa if r["layer1_ok"] and r["layer2_ok"])
    cum_l123 = sum(1 for r in evaluated_qa if r["layer1_ok"] and r["layer2_ok"] and r["layer3_ok"])

    rule_fail_counts = Counter()
    for r in all_records:
        for fr in r.get("failed_filters", []):
            rule_fail_counts[fr] += 1

    bridge_cnt = sum(1 for r in final_passed if r.get("is_bridge_candidate"))
    subj_cnt = sum(1 for r in final_passed if r.get("has_subject_in_question"))

    summary = {
        "mode": "fast_funnel" if fast_funnel else "full_diagnostics",
        "gpu_runtime_config": runtime_cfg,
        "input_chunks": len(chunks),
        "prefilter_pass": stats1["prefilter_pass"],
        "qag_json_valid_count": len(evaluated_qa),
        "qag_retry_recovered": stats1.get("qag_retry_recovered", 0),
        "multi_qa_extra_variants": stats1.get("multi_qa_extra_variants", 0),
        "funnel_cumulative_counts": {
            "layer1_pass": cum_l1,
            "layer1_and_2_pass": cum_l12,
            "layer1_2_and_3_pass": cum_l123,
            "final_all_filters_pass": len(final_passed),
        },
        "overall_yield_pct": round(len(final_passed) / max(len(chunks), 1) * 100, 2),
        "bridge_candidates_count": bridge_cnt,
        "subject_explicit_count": subj_cnt,
        "diagnostics_pass_vs_fail": {
            "pass_group": {
                "count": len(pass_group),
                "avg_reader_char_f1": _safe_mean([r.get("reader_char_f1") for r in pass_group]),
                "reader_em_rate": _safe_mean([1.0 if r.get("reader_em") else (0.0 if r.get("reader_em") is False else None) for r in pass_group]),
                "avg_qag_logprob": _safe_mean([r.get("qag_mean_logprob") for r in pass_group]),
                "avg_reader_logprob": _safe_mean([r.get("reader_mean_logprob") for r in pass_group]),
                "avg_ruri_score": _safe_mean([r.get("ruri_reranker_score") for r in pass_group]),
            },
            "all_fail_group": {
                "count": len(fail_group),
                "avg_reader_char_f1": _safe_mean([r.get("reader_char_f1") for r in fail_group]),
                "reader_em_rate": _safe_mean([1.0 if r.get("reader_em") else (0.0 if r.get("reader_em") is False else None) for r in fail_group]),
                "avg_qag_logprob": _safe_mean([r.get("qag_mean_logprob") for r in fail_group]),
                "avg_reader_logprob": _safe_mean([r.get("reader_mean_logprob") for r in fail_group]),
                "avg_ruri_score": _safe_mean([r.get("ruri_reranker_score") for r in fail_group]),
            },
            "layer1_fail_only": {
                "count": len(l1_fail_group),
                "avg_reader_char_f1": _safe_mean([r.get("reader_char_f1") for r in l1_fail_group]),
            },
            "layer2_fail_only": {
                "count": len(l2_fail_group),
                "avg_reader_char_f1": _safe_mean([r.get("reader_char_f1") for r in l2_fail_group]),
            },
        },
        "individual_rule_fail_counts": dict(rule_fail_counts.most_common()),
    }
    summary_path = os.path.join(args.output_dir, "generation_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    plot_filter_diagnostics(all_records, args.output_dir)
    sync_outputs_to_drive(args.output_dir)

    print("\n=================================================================")
    print(" 🏆 高品質シングルホップ Gold QA 生成＆全件分析サマリー")
    print("=================================================================")
    print(f"入力チャンク数       : {summary['input_chunks']:,} 件")
    print(f"Pre-Filter 通過      : {summary['prefilter_pass']:,} 件")
    print(f"第1層 (ガードレール) : {cum_l1:,} 件")
    print(f"第2層 (QAG対数尤度)  : {cum_l12:,} 件")
    print(f"第3層 (Reader往復)   : {cum_l123:,} 件")
    print(f"👑 最終 Gold QA 数   : {len(final_passed):,} 件 (歩留まり {summary['overall_yield_pct']}%)")
    print(f"   ├ Bridge候補 (別記事タイトル一致): {bridge_cnt:,} 件")
    print(f"   └ 主語明記済み (Hop2即用可能)    : {subj_cnt:,} 件")
    print(f"📊 平均 Reader 文字F1 (合格群 vs 不合格群): "
          f"{summary['diagnostics_pass_vs_fail']['pass_group']['avg_reader_char_f1']} vs "
          f"{summary['diagnostics_pass_vs_fail']['all_fail_group']['avg_reader_char_f1']}")
    print(f"全件詳細ログ (分析用): {details_path}")
    print(f"合格 Gold QA 保存先  : {gold_path}")
    print("=================================================================\n")


if __name__ == "__main__":
    main()
