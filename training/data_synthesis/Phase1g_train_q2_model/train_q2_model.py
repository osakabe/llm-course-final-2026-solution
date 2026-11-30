"""
================================================================================
🌟 Qwen3.5-0.8B 本番用 Q2-qwen (指定語付きQA生成) 2軸ハイブリッド損失検証パイプライン
================================================================================
【設計思想・黄金パラメータ】
 - ベースモデル: Qwen/Qwen3.5-0.8B (Revision: 2fc06364715b967f1860aea9cf38778875588b17)
 - 訓練データ: jaquad_q2_train_full.jsonl (5条件厳選 14,124件, 文頭率 68.7%)
 - 検証データ: jaquad_q2_val.jsonl (823件)
 - テストデータ: jaquad_q2_test.jsonl (完全未知記事 861件中 先頭300件)
 - 目標エポック数: 1 エポック (約883ステップ: batch=16実効で過学習抑制・高速完走)
 - LoRA設定: r=16, alpha=32, target_modules=All-Linear, lr=2e-4
 - 安全設計: batch=8, grad_accum=2 (実効バッチ16), Val回答部Loss最小ステップ自動選定

【🔥 主な機能】
 1. 入力に「指定語（Q1の答え）」を受け取り、チャンク本文から指定語を含む根拠文を抜き出し、
    必ず指定語を質問文に含めて別の事実を問う Q2-qwen を学習。
 2. 3系統 Loss の同時計測 ＆ 2軸リアルタイム可視化:
    - Train Loss (全体)
    - Val Full Loss (全体)
    - Val Target Loss (回答JSON部分のみ) 👑:
      プロンプト部分（記事タイトル＋指定語＋本文）を -100 でマスクし、
      出力JSON（根拠文＋質問＋答え）の生成力だけを直接追跡して最良ステップを自動選定・マージ。
 3. 未知記事テストデータ（300件）に対する「指定語含有率」＋「第1層・第2層合格率」の自動検証
    (generate_single_hop_gold_qa.py の GPU 自動最適化エンジンを共通再利用)。
================================================================================
"""

import os
import re
import sys

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import gc
import glob
import time
import json
import shutil
import argparse
from typing import List, Dict, Any, Tuple, Optional

from prepare_q2_jaquad_splits import (
    Q2_SYSTEM_PROMPT,
    PARTICLE_AFTER_RE,
    convert_records_to_q2_format,
    load_jsonl,
    save_jsonl,
)
from generate_single_hop_gold_qa import (
    JSON_QA_REGEX,
    SIMPLIFIED_CHINESE_CHARS,
    AMBIGUOUS_PRONOUN_PATTERNS,
    INTERROGATIVE_KEYWORDS,
    normalize_text,
    get_clean_title,
    normalize_for_eval,
    strip_trailing_particle,
    check_answer_span_boundaries,
    get_vllm_runtime_config,
    create_vllm_engine,
    cleanup_vllm_memory,
)

BASE_MODEL_ID = "Qwen/Qwen3.5-0.8B"
BASE_REVISION = "2fc06364715b967f1860aea9cf38778875588b17"


# ==============================================================================
# Q2 生成結果の決定論的バリデーション（学習評価 ＆ Step 3合成で共有）
# ==============================================================================

def build_q2_user_prompt(title: str, target_word: str, context: str) -> str:
    return f"記事タイトル：{title}\n指定語：{target_word}\n本文：{context}\n"


def validate_q2_generated_output(
    title: str,
    target_word: str,
    context_text: str,
    generated_text: str,
) -> Tuple[Dict[str, Any], Optional[Dict[str, str]]]:
    """
    Q2-qwen の出力JSONを厳格に検証する。
    (1) JSONパース & 空フィールドチェック
    (2) 疑問文成立・質問長・簡体字排除・曖昧指示語排除
    (3) 根拠文が本文に一字一句存在
    (4) 指定語が根拠文・質問文の双方に存在し、質問文中で1回だけ出現 & 直後に助詞が接続
    (5) 答えが根拠文に存在し、質問文・指定語・記事タイトルと重複せず、Sudachi境界も正常
    """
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
        return {
            "parse_ok": False,
            "is_query": False,
            "target_in_evidence": False,
            "target_in_question": False,
            "target_particle_ok": False,
            "layer1_ok": False,
            "layer1_reason": "JSON_PARSE_ERROR",
        }, None

    ev = normalize_text(parsed.get("根拠文", ""))
    q = normalize_text(parsed.get("質問", ""))
    raw_ans = normalize_text(parsed.get("答え", ""))
    ans = strip_trailing_particle(raw_ans)
    ctx_norm = normalize_text(context_text)
    target_norm = normalize_text(target_word)
    clean_t2 = get_clean_title(title)

    if not (ev and q and ans):
        return {
            "parse_ok": False,
            "is_query": False,
            "target_in_evidence": target_norm in ev,
            "target_in_question": target_norm in q,
            "target_particle_ok": False,
            "layer1_ok": False,
            "layer1_reason": "EMPTY_JSON_FIELDS",
        }, {"根拠文": ev, "質問": q, "答え": ans}

    is_query = q.endswith(("?", "？")) or any(kw in q for kw in INTERROGATIVE_KEYWORDS)
    has_target_ev = target_norm in ev
    has_target_q = target_norm in q
    q_count = q.count(target_norm)

    # 置換しても破綻しない助詞境界チェック（括弧囲みまたはひらがな/句読点/文頭境界＋直後に助詞が接続しているか）
    raw_t = target_norm.strip("『』「」〈〉《》")
    target_boundary_pat = re.compile(
        r"(?:"
        r"(?:『" + re.escape(raw_t) + r"』|「" + re.escape(raw_t) + r"」)"
        r"|"
        r"(?:^|(?<=[ぁ-ん、。・：「『（(\s]))" + re.escape(target_norm)
        + r")"
        + PARTICLE_AFTER_RE
    )
    target_particle_ok = bool(target_boundary_pat.search(q))

    span_ok, span_reason = check_answer_span_boundaries(ans)
    raw_a = ans.strip("『』「」〈〉《》")

    reason = "OK"
    if not is_query:
        reason = "NOT_A_QUESTION"
    elif not (8 <= len(q) <= 120):
        reason = "QUESTION_LENGTH_NG"
    elif any(ch in SIMPLIFIED_CHINESE_CHARS for ch in (q + raw_ans + ev)):
        reason = "SIMPLIFIED_CHINESE"
    elif any(re.search(pat, q) for pat in AMBIGUOUS_PRONOUN_PATTERNS):
        reason = "AMBIGUOUS_PRONOUN"
    elif ev not in ctx_norm:
        reason = "EVIDENCE_MODIFIED"
    elif not has_target_ev:
        reason = "TARGET_WORD_NOT_IN_EVIDENCE"
    elif not has_target_q:
        reason = "TARGET_WORD_NOT_IN_QUESTION"
    elif q_count != 1:
        reason = f"TARGET_WORD_COUNT_{q_count}"
    elif not target_particle_ok:
        reason = "TARGET_NO_PARTICLE_BOUNDARY"
    elif not span_ok:
        reason = f"ANSWER_SPAN_{span_reason}"
    elif ans not in ev:
        reason = "ANSWER_NOT_IN_EVIDENCE"
    elif ans in q:
        reason = "ANSWER_LEAK_IN_QUESTION"
    elif raw_t in raw_a or raw_a in raw_t:
        reason = "ANSWER_OVERLAPS_TARGET_WORD"

    layer1_ok = (reason == "OK")
    return {
        "parse_ok": True,
        "is_query": is_query,
        "target_in_evidence": has_target_ev,
        "target_in_question": has_target_q,
        "target_particle_ok": target_particle_ok,
        "layer1_ok": layer1_ok,
        "layer1_reason": reason,
    }, {"根拠文": ev, "質問": q, "答え": ans}


# ==============================================================================
# ファイル自動探索 ＆ Q2データ自動生成フォールバック
# ==============================================================================

def auto_find_file(filename_patterns: List[str], desc: str) -> Optional[str]:
    search_dirs = [
        ".",
        "jaquad_q2_splits",
        "jaquad_splits",
        "/content",
        "/content/jaquad_q2_splits",
        "/content/jaquad_splits",
        "/content/drive/MyDrive/5_大規模言語モデル2026/2",
        "/content/drive/MyDrive/5_大規模言語モデル2026/2/jaquad_q2_splits",
        "/content/drive/MyDrive/5_大規模言語モデル2026/2/jaquad_splits",
        "/content/drive/MyDrive/generate_eval_data/Qwen-LoRA/data",
        "g:/マイドライブ/5_大規模言語モデル2026/2",
        "g:/マイドライブ/5_大規模言語モデル2026/2/jaquad_q2_splits",
        "g:/マイドライブ/5_大規模言語モデル2026/2/jaquad_splits",
        "g:/マイドライブ/generate_eval_data/Qwen-LoRA/data",
    ]

    for ptn in filename_patterns:
        if os.path.exists(ptn):
            print(f"[*] 自動検出 ({desc}): {os.path.abspath(ptn)}")
            return ptn
        for sdir in search_dirs:
            candidate = os.path.join(sdir, ptn)
            if os.path.exists(candidate):
                print(f"[*] 自動検出 ({desc}): {os.path.abspath(candidate)}")
                return candidate
            matched = glob.glob(os.path.join(sdir, ptn))
            if matched:
                print(f"[*] 自動検出 ({desc}): {os.path.abspath(matched[0])}")
                return matched[0]

    return None


def ensure_q2_splits_exist() -> Tuple[str, str, str]:
    """Q2用JSONLが存在しない場合、jaquad_splitsからその場で自動生成する"""
    train_f = auto_find_file(["jaquad_q2_train_full.jsonl"], "Q2訓練データ")
    val_f = auto_find_file(["jaquad_q2_val.jsonl"], "Q2検証データ")
    test_f = auto_find_file(["jaquad_q2_test.jsonl"], "Q2テストデータ")

    if train_f and val_f and test_f:
        return train_f, val_f, test_f

    print("[*] Q2用データセットが未作成のため、既存の jaquad_splits から自動生成します...")
    raw_train_f = auto_find_file(["jaquad_train_full.jsonl"], "元JaQuAD訓練データ")
    raw_val_f = auto_find_file(["jaquad_val.jsonl"], "元JaQuAD検証データ")
    raw_test_f = auto_find_file(["jaquad_test.jsonl"], "元JaQuADテストデータ")
    if not (raw_train_f and raw_val_f and raw_test_f):
        raise FileNotFoundError("jaquad_q2_*.jsonl および元の jaquad_*.jsonl が見つかりません。")

    out_dir = "jaquad_q2_splits"
    os.makedirs(out_dir, exist_ok=True)
    train_f = os.path.join(out_dir, "jaquad_q2_train_full.jsonl")
    val_f = os.path.join(out_dir, "jaquad_q2_val.jsonl")
    test_f = os.path.join(out_dir, "jaquad_q2_test.jsonl")

    save_jsonl(train_f, convert_records_to_q2_format(load_jsonl(raw_train_f)))
    save_jsonl(val_f, convert_records_to_q2_format(load_jsonl(raw_val_f)))
    save_jsonl(test_f, convert_records_to_q2_format(load_jsonl(raw_test_f)))
    print(f"[*] Q2用データセット自動生成完了: {out_dir}")
    return train_f, val_f, test_f


def auto_find_latest_checkpoint(search_dirs: Optional[List[str]] = None) -> Optional[str]:
    if search_dirs is None:
        search_dirs = [
            "/content/production_q2_model/checkpoints",
            "/content/drive/MyDrive/generate_eval_data/Qwen-LoRA/production_q2_model/checkpoints",
            "production_q2_model/checkpoints",
        ]
    found_checkpoints = []
    for d in search_dirs:
        if os.path.exists(d):
            try:
                for item in os.listdir(d):
                    if item.startswith("checkpoint-"):
                        full_p = os.path.join(d, item)
                        if os.path.isdir(full_p):
                            try:
                                step_num = int(item.split("-")[1])
                                if any(
                                    os.path.exists(os.path.join(full_p, f))
                                    for f in ["adapter_model.safetensors", "adapter_model.bin", "model.safetensors"]
                                ):
                                    found_checkpoints.append((step_num, full_p))
                            except ValueError:
                                pass
            except Exception as e:
                print(f"    ⚠️ ディレクトリ探索警告 ({d}): {e}")
    if found_checkpoints:
        found_checkpoints.sort(key=lambda x: x[0], reverse=True)
        latest_step, latest_path = found_checkpoints[0]
        print(f"[*] 🔍 最新チェックポイントを自動検出: {latest_path} (Step {latest_step})")
        return latest_path
    return None


def load_jsonl_records(file_path: str, max_samples: Optional[int] = None) -> List[Dict[str, Any]]:
    records = []
    with open(file_path, "r", encoding="utf-8") as fp:
        for line in fp:
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))
            if max_samples and len(records) >= max_samples:
                break
    return records


# ==============================================================================
# データセット準備 (3系統: Train全体 / Val全体 / Val回答部分のみ)
# ==============================================================================

def prepare_q2_datasets(
    train_file: str,
    val_file: str,
    tokenizer: Any,
    max_train_samples: Optional[int] = None,
    max_val_samples: Optional[int] = 1000,
    max_seq_length: int = 1024,
    train_target_only: bool = True,
) -> Tuple[Any, Any, Any]:
    from datasets import Dataset

    print("\n[*] 本番 Q2-qwen データセットをロード中...")
    train_records = load_jsonl_records(train_file, max_train_samples)
    val_records = load_jsonl_records(val_file, max_val_samples)
    print(f"    - 訓練ファイル: {os.path.basename(train_file)}")
    print(f"    - 検証ファイル: {os.path.basename(val_file)}")
    print(f"    - 訓練Loss対象: {'応答部分のみ (-100マスク)' if train_target_only else '全トークン (Full Sequence)'}")
    print(f"    -> 有効訓練件数: {len(train_records):,} 件 | 有効検証件数: {len(val_records):,} 件")

    train_ids = []
    train_labels = []
    for r in train_records:
        title = r.get("article_title", "")
        target_word = r.get("target_word", "")
        context = r.get("context", "")
        evidence = r.get("evidence", "")
        question = r.get("question", "")
        answer = r.get("answer", "")
        if not (target_word and context and evidence and question and answer):
            continue

        user_msg = build_q2_user_prompt(title, target_word, context)
        asst_msg = json.dumps({
            "根拠文": evidence,
            "質問": question,
            "答え": answer,
        }, ensure_ascii=False)

        messages = [
            {"role": "system", "content": Q2_SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
            {"role": "assistant", "content": asst_msg},
        ]

        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
        tokens = tokenizer(text, truncation=True, max_length=max_seq_length, padding=False)
        ids = tokens["input_ids"]
        labels = list(ids)
        if train_target_only:
            prompt_msgs = [
                {"role": "system", "content": Q2_SYSTEM_PROMPT},
                {"role": "user", "content": user_msg},
            ]
            prompt_text = tokenizer.apply_chat_template(prompt_msgs, tokenize=False, add_generation_prompt=True)
            prompt_len = len(tokenizer(prompt_text, truncation=False, padding=False)["input_ids"])
            for i in range(min(prompt_len, len(labels))):
                labels[i] = -100
            if not any(x != -100 for x in labels):
                continue
        train_ids.append(ids)
        train_labels.append(labels)
    train_ds = Dataset.from_dict({"input_ids": train_ids, "labels": train_labels})

    val_full_ids = []
    val_full_labels = []
    val_target_ids = []
    val_target_labels = []

    for r in val_records:
        title = r.get("article_title", "")
        target_word = r.get("target_word", "")
        context = r.get("context", "")
        evidence = r.get("evidence", "")
        question = r.get("question", "")
        answer = r.get("answer", "")
        if not (target_word and context and evidence and question and answer):
            continue

        user_msg = build_q2_user_prompt(title, target_word, context)
        asst_msg = json.dumps({
            "根拠文": evidence,
            "質問": question,
            "答え": answer,
        }, ensure_ascii=False)

        prompt_msgs = [
            {"role": "system", "content": Q2_SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ]
        prompt_text = tokenizer.apply_chat_template(prompt_msgs, tokenize=False, add_generation_prompt=True)
        prompt_tokens = tokenizer(prompt_text, truncation=False, padding=False)["input_ids"]
        prompt_len = len(prompt_tokens)

        full_msgs = [
            {"role": "system", "content": Q2_SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
            {"role": "assistant", "content": asst_msg},
        ]
        full_text = tokenizer.apply_chat_template(full_msgs, tokenize=False, add_generation_prompt=False)
        tokens = tokenizer(full_text, truncation=True, max_length=max_seq_length, padding=False)
        ids = tokens["input_ids"]

        val_full_ids.append(ids)
        val_full_labels.append(list(ids))

        mask_labels = list(ids)
        for i in range(min(prompt_len, len(mask_labels))):
            mask_labels[i] = -100

        if any(x != -100 for x in mask_labels):
            val_target_ids.append(ids)
            val_target_labels.append(mask_labels)

    val_ds_full = Dataset.from_dict({"input_ids": val_full_ids, "labels": val_full_labels})
    val_ds_target = Dataset.from_dict({"input_ids": val_target_ids, "labels": val_target_labels})

    print(f"    -> 構築完了: Train={len(train_ds):,}件 | Val全体={len(val_ds_full):,}件 | Val回答部分のみ={len(val_ds_target):,}件")
    return train_ds, val_ds_full, val_ds_target


# ==============================================================================
# リアルタイム損失可視化 ＆ CSV 更新ルーチン
# ==============================================================================

def update_q2_loss_plot_and_csv(
    log_history: List[Dict[str, Any]],
    output_base_dir: str,
    best_step: Optional[Any] = None,
    best_target_loss: Optional[float] = None,
    show_in_notebook: bool = True,
    current_step: Optional[int] = None,
    best_full_step: Optional[Any] = None,
    best_full_loss: Optional[float] = None,
) -> Optional[str]:
    import matplotlib.pyplot as plt

    csv_path = os.path.join(output_base_dir, "training_loss_history.csv")
    steps_logged = {}
    for entry in log_history:
        s = entry.get("step")
        if s is None:
            continue
        if s not in steps_logged:
            steps_logged[s] = {"epoch": entry.get("epoch", 0.0), "train_loss": "", "val_full_loss": "", "val_target_loss": ""}
        if "loss" in entry:
            steps_logged[s]["train_loss"] = entry["loss"]
        if "eval_val_full_loss" in entry:
            steps_logged[s]["val_full_loss"] = entry["eval_val_full_loss"]
        if "eval_val_target_loss" in entry:
            steps_logged[s]["val_target_loss"] = entry["eval_val_target_loss"]

    try:
        with open(csv_path, "w", encoding="utf-8") as f:
            f.write("step,epoch,train_loss,val_full_loss,val_target_loss\n")
            for s in sorted(steps_logged.keys()):
                row = steps_logged[s]
                f.write(f"{s},{row['epoch']},{row['train_loss']},{row['val_full_loss']},{row['val_target_loss']}\n")
    except Exception as e:
        print(f"    ⚠️ CSV 更新スキップ: {e}")

    train_pts = [(e["step"], e["loss"]) for e in log_history if "loss" in e and "step" in e]
    val_full_pts = [(e["step"], e["eval_val_full_loss"]) for e in log_history if "eval_val_full_loss" in e and "step" in e]
    val_target_pts = [(e["step"], e["eval_val_target_loss"]) for e in log_history if "eval_val_target_loss" in e and "step" in e]

    if not train_pts and not val_target_pts:
        return None

    try:
        fig, ax1 = plt.subplots(figsize=(11, 6))

        if train_pts:
            tx, ty = zip(*train_pts)
            ax1.plot(tx, ty, label="Train Loss (Full Sequence)", color="royalblue", alpha=0.5, linewidth=1.5)
        if val_full_pts:
            vfx, vfy = zip(*val_full_pts)
            ax1.plot(vfx, vfy, label="Val Loss (Full Sequence)", color="crimson", marker="o", linewidth=2.0)
            if best_full_step is not None and best_full_loss is not None and best_full_loss < float("inf"):
                step_str = str(best_full_step).split()[0]
                if step_str.isdigit() and int(step_str) in vfx:
                    s_int = int(step_str)
                    ax1.scatter(
                        [s_int],
                        [best_full_loss],
                        color="crimson",
                        marker="*",
                        s=260,
                        zorder=6,
                        edgecolors="black",
                        linewidth=1.2,
                        label=f"Best Full Loss (Step {s_int}: {best_full_loss:.4f})",
                    )

        ax1.set_xlabel("Training Steps", fontsize=12)
        ax1.set_ylabel("Full Sequence Loss (Train & Val Full)", color="royalblue", fontsize=12)
        ax1.grid(True, linestyle="--", alpha=0.6)

        if val_target_pts:
            ax2 = ax1.twinx()
            vtx, vty = zip(*val_target_pts)
            ax2.plot(vtx, vty, label="Val Loss (Q2 Target Only) [Primary]", color="forestgreen", marker="s", linewidth=2.5, linestyle="-")

            if best_step is not None and best_target_loss is not None and best_target_loss < float("inf"):
                step_str = str(best_step).split()[0]
                if step_str.isdigit():
                    s_int = int(step_str)
                    if s_int in vtx:
                        ax2.scatter(
                            [s_int],
                            [best_target_loss],
                            color="gold",
                            s=220,
                            zorder=6,
                            edgecolors="black",
                            linewidth=1.5,
                            label=f"Best Q2 Target Loss (Step {s_int}: {best_target_loss:.4f})"
                        )
            ax2.set_ylabel("Q2 Target Loss (Rationale+Q2+A2 Only)", color="forestgreen", fontsize=12, fontweight="bold")

            lines1, labels1 = ax1.get_legend_handles_labels()
            lines2, labels2 = ax2.get_legend_handles_labels()
            ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper right", fontsize=10)
        else:
            ax1.legend(loc="upper right", fontsize=10)

        step_label = f"Step {current_step}" if current_step else "Monitor"
        plt.title(f"Qwen3.5-0.8B Production Q2-qwen: Real-Time Loss Monitor ({step_label})", fontsize=14, fontweight="bold")
        loss_curve_path = os.path.join(output_base_dir, "loss_curve.png")
        plt.tight_layout()
        plt.savefig(loss_curve_path, dpi=150)
        plt.close(fig)

        folder_name = os.path.basename(os.path.abspath(output_base_dir))
        drive_dir = f"/content/drive/MyDrive/generate_eval_data/Qwen-LoRA/{folder_name}"
        if os.path.exists("/content/drive/MyDrive"):
            try:
                os.makedirs(drive_dir, exist_ok=True)
                shutil.copy2(loss_curve_path, os.path.join(drive_dir, "loss_curve.png"))
                shutil.copy2(csv_path, os.path.join(drive_dir, "training_loss_history.csv"))
            except Exception:
                pass

        if show_in_notebook:
            try:
                if any(k in sys.modules for k in ["google.colab", "ipykernel"]):
                    from IPython.display import clear_output, display, Image
                    clear_output(wait=True)
                    display(Image(filename=loss_curve_path))
            except Exception:
                pass

        return loss_curve_path
    except Exception as ex:
        print(f"    ⚠️ グラフ描画スキップ: {ex}")
        return None


def make_live_q2_monitor_callback(
    output_base_dir: str,
    patience: int = 0,
    eval_metric: str = "eval_val_target_loss",
    total_steps: Optional[int] = None,
) -> Any:
    from transformers import TrainerCallback

    class LiveQ2MonitorCallback(TrainerCallback):
        def __init__(self):
            self.output_base_dir = output_base_dir
            self.patience = patience
            self.eval_metric = eval_metric
            self.total_steps = total_steps
            self.best_loss = float("inf")
            self.best_step = 0
            self.patience_counter = 0

        def on_evaluate(self, args, state, control, metrics=None, **kwargs):
            current_step = state.global_step
            current_target_loss = metrics.get(self.eval_metric) if metrics else None
            current_full_loss = metrics.get("eval_val_full_loss") if metrics else None

            status_msg = "計測中..."
            if current_target_loss is not None:
                if current_target_loss < self.best_loss:
                    diff = self.best_loss - current_target_loss if self.best_loss < float("inf") else 0.0
                    self.best_loss = current_target_loss
                    self.best_step = current_step
                    self.patience_counter = 0
                    status_msg = f"🎉 過去最良を更新！ (損失: {current_target_loss:.4f}, 改善: -{diff:.4f})"
                else:
                    self.patience_counter += 1
                    diff = current_target_loss - self.best_loss
                    patience_str = f"{self.patience_counter}/{self.patience}" if self.patience > 0 else "無効"
                    status_msg = f"⚠️ 最良より +{diff:.4f} (停滞カウント: {patience_str})"

                if self.patience > 0 and self.patience_counter >= self.patience:
                    control.should_training_stop = True
                    print("\n" + "!" * 68)
                    print(f" 🛑 【自動早期停止発動】 Val 回答部分のみ Loss が {self.patience} 回連続で改善しませんでした。")
                    print(f"    (最良ステップ: Step {self.best_step}, Loss {self.best_loss:.4f})")
                    print("!" * 68)

            update_q2_loss_plot_and_csv(
                log_history=state.log_history,
                output_base_dir=self.output_base_dir,
                best_step=self.best_step,
                best_target_loss=self.best_loss,
                show_in_notebook=True,
                current_step=current_step,
            )

            steps_total_str = f" / {self.total_steps}" if self.total_steps else ""
            full_loss_str = f"{current_full_loss:.4f}" if current_full_loss is not None else "N/A"
            print("\n" + "=" * 68)
            print(f" 📊 【Q2-qwen リアルタイム監視スコアボード】 Step {current_step}{steps_total_str}")
            if current_target_loss is not None:
                print(f"    - 今回の Val 回答部分のみ Loss: {current_target_loss:.4f} 👑 (全体Val: {full_loss_str})")
            print(f"    - 全期間最良 回答部分のみ Loss: {self.best_loss:.4f} (Step {self.best_step})")
            print(f"    - 判定ステータス:               {status_msg}")
            print("=" * 68 + "\n")

        def on_save(self, args, state, control, **kwargs):
            folder_name = os.path.basename(os.path.abspath(self.output_base_dir))
            drive_base = f"/content/drive/MyDrive/generate_eval_data/Qwen-LoRA/{folder_name}/checkpoints"
            if os.path.exists("/content/drive/MyDrive"):
                try:
                    latest_cp = os.path.join(args.output_dir, f"checkpoint-{state.global_step}")
                    if os.path.exists(latest_cp):
                        target = os.path.join(drive_base, f"checkpoint-{state.global_step}")
                        os.makedirs(target, exist_ok=True)
                        shutil.copytree(latest_cp, target, dirs_exist_ok=True)
                        print(f"    ☁️ Google Drive へ checkpoint-{state.global_step} を自動同期完了")
                except Exception as e:
                    print(f"    ⚠️ Google Drive 同期スキップ: {e}")

    return LiveQ2MonitorCallback()


# ==============================================================================
# 本番学習 ＆ 最良チェックポイント自動マージ
# ==============================================================================

def train_production_q2_model(
    output_base_dir: str,
    train_ds: Any,
    val_ds_full: Any,
    val_ds_target: Any,
    tokenizer: Any,
    compute_dtype: Any,
    has_bf16: bool,
    epochs: int = 1,
    lr: float = 2e-4,
    eval_steps: int = 100,
    save_steps: int = 100,
    patience: int = 0,
    resume_from_checkpoint: Optional[str] = None,
) -> Tuple[str, str, float, float]:
    import torch
    from transformers import (
        AutoModelForCausalLM,
        TrainingArguments,
        Trainer,
        DataCollatorForSeq2Seq,
    )
    from peft import LoraConfig, get_peft_model, PeftModel

    total_planned_steps = epochs * max(len(train_ds) // 16, 1)
    print("\n" + "=" * 68)
    print(" 🚀 【Q2-qwen 本番モデル学習開始】 指定語付きQA生成 2軸検証")
    print(f"    訓練データ数:         {len(train_ds):,} 件 (総予定 {total_planned_steps:,} ステップ)")
    print(f"    設定:                 r=16, alpha=32, lr={lr}, epochs={epochs} (All-Linear LoRA)")
    print(f"    判定基準メトリクス:   【Val 回答部分のみ Loss (根拠文+質問+答え)】 👑")
    print("=" * 68)

    checkpoints_dir = os.path.join(output_base_dir, "checkpoints")
    os.makedirs(checkpoints_dir, exist_ok=True)

    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_ID,
        revision=BASE_REVISION,
        torch_dtype=compute_dtype,
        device_map="auto",
        trust_remote_code=True,
    )
    model.config.use_cache = False

    peft_config = LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, peft_config)
    model.print_trainable_parameters()

    training_args = TrainingArguments(
        output_dir=checkpoints_dir,
        num_train_epochs=epochs,
        per_device_train_batch_size=8,
        per_device_eval_batch_size=8,
        gradient_accumulation_steps=2,
        learning_rate=lr,
        lr_scheduler_type="cosine",
        warmup_steps=50,
        weight_decay=0.01,
        logging_steps=20,
        eval_strategy="steps",
        eval_steps=eval_steps,
        save_strategy="steps",
        save_steps=save_steps,
        save_total_limit=max(12, epochs * 10),
        metric_for_best_model="eval_val_target_loss",
        greater_is_better=False,
        load_best_model_at_end=False,
        fp16=(not has_bf16),
        bf16=has_bf16,
        tf32=has_bf16,
        report_to="none",
        gradient_checkpointing=False,
    )

    monitor_callback = make_live_q2_monitor_callback(
        output_base_dir=output_base_dir,
        patience=patience,
        eval_metric="eval_val_target_loss",
        total_steps=total_planned_steps,
    )

    data_collator = DataCollatorForSeq2Seq(tokenizer, pad_to_multiple_of=8, return_tensors="pt", padding=True)

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset={
            "val_full": val_ds_full,
            "val_target": val_ds_target,
        },
        data_collator=data_collator,
        callbacks=[monitor_callback],
    )

    t0 = time.time()
    interrupted = False
    try:
        if resume_from_checkpoint and os.path.exists(resume_from_checkpoint):
            print(f"\n[*] 🚀 チェックポイントから継続学習を開始します: {resume_from_checkpoint}")
            trainer.train(resume_from_checkpoint=resume_from_checkpoint)
        else:
            trainer.train()
    except KeyboardInterrupt:
        interrupted = True
        print("\n🛑 【手動停止を検知】 最良チェックポイントを自動特定してマージへ進みます...")
    elapsed = time.time() - t0

    step_val_full_losses = {}
    step_val_target_losses = {}
    for entry in trainer.state.log_history:
        st = entry.get("step")
        if st is not None:
            if "eval_val_full_loss" in entry:
                step_val_full_losses[st] = entry["eval_val_full_loss"]
            if "eval_val_target_loss" in entry:
                step_val_target_losses[st] = entry["eval_val_target_loss"]

    status_label = "学習中断" if interrupted else "学習終了"
    print(f"[*] {status_label} (所要時間: {elapsed/60:.1f} 分)")

    def _resolve_cp_path(step: Any) -> Optional[str]:
        if step is None:
            return None
        cp_name = f"checkpoint-{step}"
        candidate_paths = [
            os.path.join(checkpoints_dir, cp_name),
            os.path.join(output_base_dir, "checkpoints", cp_name),
            os.path.join("/content/drive/MyDrive/generate_eval_data/Qwen-LoRA", os.path.basename(output_base_dir), "checkpoints", cp_name),
            os.path.join("g:/マイドライブ/generate_eval_data/Qwen-LoRA", os.path.basename(output_base_dir), "checkpoints", cp_name),
        ]
        for cp in candidate_paths:
            if os.path.exists(cp):
                return cp
        return None

    best_target_step, best_target_loss, best_target_cp = select_best_checkpoint_from_losses(
        step_val_target_losses, _resolve_cp_path
    )
    best_full_step, best_full_loss, best_full_cp = select_best_checkpoint_from_losses(
        step_val_full_losses, _resolve_cp_path
    )

    target_val_full_at_best = step_val_full_losses.get(best_target_step, float("inf")) if best_target_step is not None else float("inf")
    full_val_target_at_best = step_val_target_losses.get(best_full_step, float("inf")) if best_full_step is not None else float("inf")

    print("\n🏆 【2基準 最良チェックポイント自動選定】")
    print(f"  1) 回答部分のみ Loss 最良 (target): Step {best_target_step} | val_target_loss={best_target_loss:.4f} | val_full_loss={target_val_full_at_best:.4f}")
    print(f"  2) 全体 Loss 最良         (full):   Step {best_full_step} | val_full_loss={best_full_loss:.4f} | val_target_loss={full_val_target_at_best:.4f}")

    plot_step = best_target_step if isinstance(best_target_step, int) else None
    update_q2_loss_plot_and_csv(
        log_history=trainer.state.log_history,
        output_base_dir=output_base_dir,
        best_step=best_target_step,
        best_target_loss=best_target_loss if best_target_loss < float("inf") else None,
        show_in_notebook=True,
        current_step=plot_step,
        best_full_step=best_full_step,
        best_full_loss=best_full_loss if best_full_loss < float("inf") else None,
    )

    target_lora_dir = os.path.join(output_base_dir, "best_q2_lora_model_target")
    full_lora_dir = os.path.join(output_base_dir, "best_q2_lora_model_full")
    target_merged_dir = os.path.join(output_base_dir, "production_q2_merged_model_target")
    full_merged_dir = os.path.join(output_base_dir, "production_q2_merged_model_full")

    def _prepare_lora_dir(cp_path: Optional[str], dst_lora_dir: str) -> str:
        os.makedirs(dst_lora_dir, exist_ok=True)
        if cp_path and os.path.exists(cp_path):
            shutil.copytree(cp_path, dst_lora_dir, dirs_exist_ok=True)
            src = cp_path
        else:
            trainer.model.save_pretrained(dst_lora_dir)
            src = dst_lora_dir
        tokenizer.save_pretrained(dst_lora_dir)
        return src

    target_merge_src = _prepare_lora_dir(best_target_cp, target_lora_dir)
    full_merge_src = _prepare_lora_dir(best_full_cp, full_lora_dir)

    del model, trainer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    def _merge_to_dir(src_lora: str, dst_merged: str) -> None:
        print(f"\n[*] チェックポイント ({src_lora}) をベースモデルへマージ中 -> {dst_merged}")
        base_m = AutoModelForCausalLM.from_pretrained(
            BASE_MODEL_ID,
            revision=BASE_REVISION,
            torch_dtype=compute_dtype,
            device_map="cpu",
            trust_remote_code=True,
        )
        peft_m = PeftModel.from_pretrained(base_m, src_lora)
        merged_m = peft_m.merge_and_unload()
        os.makedirs(dst_merged, exist_ok=True)
        merged_m.save_pretrained(dst_merged, safe_serialization=True)
        tokenizer.save_pretrained(dst_merged)
        print(f"✅ マージ完了: {dst_merged}")
        del base_m, peft_m, merged_m
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    _merge_to_dir(target_merge_src, target_merged_dir)
    if best_full_step is not None and best_full_step == best_target_step and full_merge_src == target_merge_src:
        print(f"\n[*] 全体 Loss 最良と回答部 Loss 最良が同一ステップ (Step {best_full_step}) のためマージ済みモデルを複製保存します -> {full_merged_dir}")
        os.makedirs(full_merged_dir, exist_ok=True)
        shutil.copytree(target_merged_dir, full_merged_dir, dirs_exist_ok=True)
    else:
        _merge_to_dir(full_merge_src, full_merged_dir)

    return {
        "target": {
            "criterion": "val_target_loss",
            "step": str(best_target_step),
            "val_target_loss": float(best_target_loss),
            "val_full_loss": float(target_val_full_at_best),
            "lora_dir": target_lora_dir,
            "merged_dir": target_merged_dir,
        },
        "full": {
            "criterion": "val_full_loss",
            "step": str(best_full_step),
            "val_target_loss": float(full_val_target_at_best),
            "val_full_loss": float(best_full_loss),
            "lora_dir": full_lora_dir,
            "merged_dir": full_merged_dir,
        },
    }


def select_best_checkpoint_from_losses(
    step_losses: Dict[int, float],
    cp_resolver: Any,
) -> Tuple[Optional[Any], float, Optional[str]]:
    """損失マップから最小ステップを選定する（保存済みチェックポイントがあるステップを優先）。"""
    if not step_losses:
        return None, float("inf"), None
    existing = [(st, loss, cp_resolver(st)) for st, loss in step_losses.items()]
    with_cp = [item for item in existing if item[2] is not None]
    pool = with_cp if with_cp else existing
    best_st, best_val, best_cp = min(pool, key=lambda x: x[1])
    return best_st, float(best_val), best_cp


# ==============================================================================
# 未知記事テストデータに対する自動推論 ＆ 指定語追従・2層検証
# ==============================================================================

def evaluate_production_q2_model(
    merged_dir: str,
    test_file: str,
    output_base_dir: str,
    max_test_samples: Optional[int] = None,
    min_q2_logprob: float = -0.25,
    model_tag: str = "target",
) -> Dict[str, Any]:
    from vllm import SamplingParams
    from transformers import AutoTokenizer
    try:
        from vllm.sampling_params import GuidedDecodingParams
    except ImportError:
        GuidedDecodingParams = None

    sample_limit = max_test_samples if (max_test_samples and max_test_samples > 0) else None
    limit_label = f"{sample_limit} 件" if sample_limit else "全件"
    print(f"\n" + "=" * 68)
    print(f" 🧪 【本番 Q2-qwen 未知記事検証 ({model_tag})】 テストデータ ({limit_label}) で推論評価中...")
    print(f"=" * 68)

    records = load_jsonl_records(test_file, sample_limit)
    print(f"    -> ロード件数: {len(records)} 件 (完全未知のWikipedia記事)")

    runtime_cfg = get_vllm_runtime_config()
    max_model_len = int(runtime_cfg.get("max_model_len", 4096))
    max_input_tokens = max_model_len - 300

    tokenizer = AutoTokenizer.from_pretrained(merged_dir, trust_remote_code=True)
    llm = create_vllm_engine(merged_dir, runtime_cfg, max_model_len=max_model_len)

    if GuidedDecodingParams is not None:
        try:
            guided_arg = GuidedDecodingParams(regex=JSON_QA_REGEX)
        except Exception:
            guided_arg = {"regex": JSON_QA_REGEX}
    else:
        guided_arg = {"regex": JSON_QA_REGEX}

    try:
        sampling_params = SamplingParams(
            temperature=0.0,
            max_tokens=256,
            logprobs=1,
            guided_decoding=guided_arg,
        )
    except (TypeError, Exception):
        sampling_params = SamplingParams(
            temperature=0.0,
            max_tokens=256,
            logprobs=1,
        )

    prompts = []
    safe_records = []
    skipped_long = 0
    for r in records:
        title = r.get("article_title", "")
        target_word = r.get("target_word", "")
        context = r.get("context", "")
        usr_msg = build_q2_user_prompt(title, target_word, context)
        conv = [
            {"role": "system", "content": Q2_SYSTEM_PROMPT},
            {"role": "user", "content": usr_msg},
        ]
        p_str = tokenizer.apply_chat_template(conv, tokenize=False, add_generation_prompt=True)
        if len(tokenizer.encode(p_str, add_special_tokens=False)) > max_input_tokens:
            skipped_long += 1
            continue
        safe_records.append(r)
        prompts.append(p_str)

    t0 = time.time()
    outputs = llm.generate(prompts, sampling_params, use_tqdm=False) if prompts else []
    elapsed = time.time() - t0

    total = len(outputs)
    l1_pass = 0
    l2_pass = 0
    final_pass = 0
    question_is_query_count = 0
    target_in_question_count = 0
    target_in_evidence_count = 0
    target_particle_count = 0

    detailed_records = []
    passed_samples = []
    for r, out in zip(safe_records, outputs):
        title = r.get("article_title", "")
        target_word = r.get("target_word", "")
        text_chunk = r.get("context", "")
        gen_text = out.outputs[0].text.strip()
        num_tok = max(len(out.outputs[0].token_ids), 1)
        mean_logp = (
            out.outputs[0].cumulative_logprob / num_tok
            if out.outputs[0].cumulative_logprob is not None
            else -999.0
        )

        l1_res, parsed = validate_q2_generated_output(title, target_word, text_chunk, gen_text)
        ev = parsed["根拠文"] if parsed else ""
        q = parsed["質問"] if parsed else ""
        ans = parsed["答え"] if parsed else ""

        if l1_res["is_query"]:
            question_is_query_count += 1
        if l1_res["target_in_question"]:
            target_in_question_count += 1
        if l1_res["target_in_evidence"]:
            target_in_evidence_count += 1
        if l1_res["target_particle_ok"]:
            target_particle_count += 1

        pass_l1 = l1_res["layer1_ok"]
        if pass_l1:
            l1_pass += 1

        pass_l2 = False
        l2_reason = "NOT_EVALUATED" if not pass_l1 else "OK"
        if pass_l1:
            pass_l2 = bool(mean_logp >= min_q2_logprob)
            if pass_l2:
                l2_pass += 1
                final_pass += 1
            else:
                l2_reason = f"LOW_CONFIDENCE (mean_logprob={mean_logp:.3f})"

        rec = {
            "chunk_id": r.get("id", ""),
            "title": title,
            "target_word": target_word,
            "evidence": ev,
            "question": q,
            "answer": ans,
            "mean_logprob": round(float(mean_logp), 4),
            "is_query": l1_res["is_query"],
            "target_in_question": l1_res["target_in_question"],
            "target_in_evidence": l1_res["target_in_evidence"],
            "target_particle_ok": l1_res["target_particle_ok"],
            "layer1_pass": pass_l1,
            "layer1_reason": l1_res["layer1_reason"],
            "layer2_pass": pass_l2,
            "layer2_reason": l2_reason,
            "status": "PASS" if (pass_l1 and pass_l2) else ("FAIL_LAYER2" if pass_l1 else "FAIL_LAYER1"),
        }
        detailed_records.append(rec)
        if rec["status"] == "PASS" and len(passed_samples) < 5:
            passed_samples.append(rec)

    cleanup_vllm_memory(llm)

    metrics = {
        "total_test": total,
        "skipped_too_long": skipped_long,
        "infer_time_sec": round(elapsed, 2),
        "throughput": round(total / max(elapsed, 0.001), 1),
        "query_validity_rate": round(question_is_query_count / max(total, 1) * 100, 1),
        "target_in_evidence_rate": round(target_in_evidence_count / max(total, 1) * 100, 1),
        "target_in_question_rate": round(target_in_question_count / max(total, 1) * 100, 1),
        "target_particle_clean_rate": round(target_particle_count / max(total, 1) * 100, 1),
        "l1_pass_rate": round(l1_pass / max(total, 1) * 100, 1),
        "final_pass_rate": round(final_pass / max(total, 1) * 100, 1),
        "passed_count": final_pass,
    }

    detail_path = os.path.join(output_base_dir, f"production_q2_test_details_{model_tag}.jsonl")
    with open(detail_path, "w", encoding="utf-8") as f:
        for rec in detailed_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(f"\n📊 【本番 Q2-qwen モデル 未知記事検証結果 ({model_tag})】")
    print(f"    -> 指定語・根拠文含有率:   {metrics['target_in_evidence_rate']}%")
    print(f"    -> 指定語・質問文含有率:   {metrics['target_in_question_rate']}% 👑")
    print(f"    -> 指定語+助詞境界成立率:  {metrics['target_particle_clean_rate']}%")
    print(f"    -> 疑問文成立率:           {metrics['query_validity_rate']}%")
    print(f"    -> 第1層合格率 (全制約):   {metrics['l1_pass_rate']}%")
    print(f"    -> 👑 最終合格率:          {metrics['final_pass_rate']}% ({final_pass}/{total} 件)")
    print(f"    -> 詳細ログ保存:           {detail_path}")

    if passed_samples:
        print(f"\n--- [未知記事テスト PASS 生成例 ({model_tag} / 最大5件)] ---")
        for idx, s in enumerate(passed_samples, start=1):
            print(f"  [{idx}] 指定語='{s['target_word']}' | Q2={s['question']} | A2={s['answer']}")

    return metrics


def choose_test_champion(
    metrics_by_tag: Dict[str, Dict[str, Any]],
) -> str:
    """test 最終合格率（同点時は L1 合格率 → 指定語含有率 → target 優先）で勝者モデルを選定する。"""
    def _score_key(tag: str) -> Tuple[float, float, float, int]:
        m = metrics_by_tag[tag]
        return (
            float(m.get("final_pass_rate", 0.0)),
            float(m.get("l1_pass_rate", 0.0)),
            float(m.get("target_in_question_rate", 0.0)),
            1 if tag == "target" else 0,
        )

    return max(metrics_by_tag.keys(), key=_score_key)


def run_self_test() -> None:
    print("=================================================================")
    print(" 🧪 【セルフテスト開始】 Q2-qwen プロンプト・出力検証・データ分割検出")
    print("=================================================================")

    # 1. Q2プロンプト・出力バリデーション（正常系）
    ctx = "パリはフランスの首都である。現在のパリ市長はアンヌ・イダルゴが務めている。"
    good_json = json.dumps({
        "根拠文": "現在のパリ市長はアンヌ・イダルゴが務めている。",
        "質問": "パリの市長は誰ですか？",
        "答え": "アンヌ・イダルゴ",
    }, ensure_ascii=False)
    res_ok, parsed_ok = validate_q2_generated_output("パリ", "パリ", ctx, good_json)
    assert res_ok["layer1_ok"] is True and parsed_ok["答え"] == "アンヌ・イダルゴ", res_ok
    print(f"[PASS] Q2正常出力検証: {res_ok}")

    # 2. 指定語が質問に入っていない異常系
    bad_no_target = json.dumps({
        "根拠文": "現在のパリ市長はアンヌ・イダルゴが務めている。",
        "質問": "フランスの首都の市長は誰ですか？",
        "答え": "アンヌ・イダルゴ",
    }, ensure_ascii=False)
    res_nt, _ = validate_q2_generated_output("パリ", "パリ", ctx, bad_no_target)
    assert res_nt["layer1_ok"] is False and res_nt["layer1_reason"] == "TARGET_WORD_NOT_IN_QUESTION"
    print(f"[PASS] 指定語欠落ガード: {res_nt['layer1_reason']}")

    # 3. 指定語と答えが重複する異常系
    bad_overlap = json.dumps({
        "根拠文": "現在のパリ市長はアンヌ・イダルゴが務めている。",
        "質問": "パリの市長は誰ですか？",
        "答え": "パリ",
    }, ensure_ascii=False)
    res_ov, _ = validate_q2_generated_output("パリ", "パリ", ctx, bad_overlap)
    assert res_ov["layer1_ok"] is False
    print(f"[PASS] 指定語=答え重複ガード: {res_ov['layer1_reason']}")

    # 4. Q2データ分割自動検出テスト
    tr, va, te = ensure_q2_splits_exist()
    assert os.path.exists(tr) and os.path.exists(va) and os.path.exists(te)
    print(f"[PASS] Q2データセット検出: train={os.path.basename(tr)}, val={os.path.basename(va)}, test={os.path.basename(te)}")

    # 5. 2基準チェックポイント選定 & test 勝者選定テスト
    mock_target_losses = {100: 1.20, 200: 0.95, 300: 0.98}
    mock_full_losses = {100: 1.50, 200: 1.32, 300: 1.25}
    st_t, _, _ = select_best_checkpoint_from_losses(mock_target_losses, lambda s: f"checkpoint-{s}")
    st_f, _, _ = select_best_checkpoint_from_losses(mock_full_losses, lambda s: f"checkpoint-{s}")
    assert st_t == 200 and st_f == 300, f"Unexpected steps: target={st_t}, full={st_f}"
    winner = choose_test_champion({
        "target": {"final_pass_rate": 84.5, "l1_pass_rate": 89.0, "target_in_question_rate": 98.0},
        "full": {"final_pass_rate": 81.0, "l1_pass_rate": 86.0, "target_in_question_rate": 97.5},
    })
    assert winner == "target"
    print(f"[PASS] 2基準最良ステップ選定 (target=Step {st_t}, full=Step {st_f}) & test比較判定 (winner={winner})")

    print("=================================================================")
    print(" 🎉 Q2-qwen 学習パイプライン セルフテスト全合格！")
    print("=================================================================")


def main():
    parser = argparse.ArgumentParser(description="Train Full Production Q2-qwen Model with 2-Axis Loss")
    parser.add_argument("--train_file", type=str, default=None)
    parser.add_argument("--val_file", type=str, default=None)
    parser.add_argument("--test_file", type=str, default=None)
    parser.add_argument("--output_dir", type=str, default="production_q2_model", help="出力ディレクトリ")
    parser.add_argument("--epochs", type=int, default=1, help="目標総エポック数 (デフォルト: 1)")
    parser.add_argument("--lr", type=float, default=2e-4, help="学習率 (デフォルト: 2e-4)")
    parser.add_argument("--eval_steps", type=int, default=100, help="検証頻度ステップ (デフォルト: 100)")
    parser.add_argument("--save_steps", type=int, default=100, help="保存頻度ステップ (デフォルト: 100)")
    parser.add_argument("--patience", type=int, default=0, help="早期停止猶予 (デフォルト: 0 = 完走)")
    parser.add_argument("--max_test_samples", type=int, default=0, help="test 評価件数 (0 = 全件)")
    parser.add_argument("--eval_only", action="store_true", help="学習をスキップし、保存済みの target/full 2モデルを test で比較評価")
    parser.add_argument("--resume", action="store_true", help="最新チェックポイントから自動再開")
    parser.add_argument("--resume_from_checkpoint", type=str, default=None)
    parser.add_argument("--self_test", action="store_true", help="GPU不要のローカルセルフテストを実行")
    args = parser.parse_args()

    if args.self_test:
        run_self_test()
        return

    import torch
    from transformers import AutoTokenizer

    if args.train_file and args.val_file and args.test_file:
        train_file, val_file, test_file = args.train_file, args.val_file, args.test_file
    else:
        auto_train, auto_val, auto_test = ensure_q2_splits_exist()
        train_file = args.train_file or auto_train
        val_file = args.val_file or auto_val
        test_file = args.test_file or auto_test
    os.makedirs(args.output_dir, exist_ok=True)

    train_samples_count = None
    if args.eval_only:
        target_merged = os.path.join(args.output_dir, "production_q2_merged_model_target")
        full_merged = os.path.join(args.output_dir, "production_q2_merged_model_full")
        if not (os.path.exists(target_merged) and os.path.exists(full_merged)):
            raise FileNotFoundError(f"比較対象モデルが見つかりません: {target_merged} / {full_merged}")
        best_models_info = {
            "target": {
                "criterion": "val_target_loss",
                "step": "saved",
                "val_target_loss": None,
                "val_full_loss": None,
                "lora_dir": os.path.join(args.output_dir, "best_q2_lora_model_target"),
                "merged_dir": target_merged,
            },
            "full": {
                "criterion": "val_full_loss",
                "step": "saved",
                "val_target_loss": None,
                "val_full_loss": None,
                "lora_dir": os.path.join(args.output_dir, "best_q2_lora_model_full"),
                "merged_dir": full_merged,
            },
        }
    else:
        resume_checkpoint = None
        if args.resume or (args.resume_from_checkpoint and args.resume_from_checkpoint.lower() == "auto"):
            resume_checkpoint = auto_find_latest_checkpoint()
        elif args.resume_from_checkpoint:
            resume_checkpoint = args.resume_from_checkpoint

        has_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
        compute_dtype = torch.bfloat16 if has_bf16 else torch.float16
        if has_bf16:
            try:
                torch.backends.cuda.matmul.allow_tf32 = True
                torch.backends.cudnn.allow_tf32 = True
            except Exception:
                pass

        tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID, revision=BASE_REVISION, trust_remote_code=True)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        train_ds, val_ds_full, val_ds_target = prepare_q2_datasets(train_file, val_file, tokenizer)
        train_samples_count = len(train_ds)

        best_models_info = train_production_q2_model(
            output_base_dir=args.output_dir,
            train_ds=train_ds,
            val_ds_full=val_ds_full,
            val_ds_target=val_ds_target,
            tokenizer=tokenizer,
            compute_dtype=compute_dtype,
            has_bf16=has_bf16,
            epochs=args.epochs,
            lr=args.lr,
            eval_steps=args.eval_steps,
            save_steps=args.save_steps,
            patience=args.patience,
            resume_from_checkpoint=resume_checkpoint,
        )

    # 保存した2モデル (回答部Loss最良 vs 全体Loss最良) を test データで比較評価
    target_metrics = evaluate_production_q2_model(
        merged_dir=best_models_info["target"]["merged_dir"],
        test_file=test_file,
        output_base_dir=args.output_dir,
        max_test_samples=args.max_test_samples,
        model_tag="target",
    )

    if (
        not args.eval_only
        and best_models_info["target"]["step"] == best_models_info["full"]["step"]
    ):
        print("\n[*] target / full が同一ステップのため full 側の再推論を省略し、結果を共有します。")
        full_metrics = dict(target_metrics)
        src_det = os.path.join(args.output_dir, "production_q2_test_details_target.jsonl")
        dst_det = os.path.join(args.output_dir, "production_q2_test_details_full.jsonl")
        if os.path.exists(src_det):
            shutil.copy2(src_det, dst_det)
    else:
        full_metrics = evaluate_production_q2_model(
            merged_dir=best_models_info["full"]["merged_dir"],
            test_file=test_file,
            output_base_dir=args.output_dir,
            max_test_samples=args.max_test_samples,
            model_tag="full",
        )

    metrics_by_tag = {"target": target_metrics, "full": full_metrics}
    winner_tag = choose_test_champion(metrics_by_tag)
    winner_info = best_models_info[winner_tag]

    # 後続の generate_q2_gold_qa.py が自動検出する標準パスへ勝者モデルを同期
    default_merged_dir = os.path.join(args.output_dir, "production_q2_merged_model")
    default_lora_dir = os.path.join(args.output_dir, "best_q2_lora_model")
    shutil.copytree(winner_info["merged_dir"], default_merged_dir, dirs_exist_ok=True)
    if os.path.exists(winner_info["lora_dir"]):
        shutil.copytree(winner_info["lora_dir"], default_lora_dir, dirs_exist_ok=True)

    print("\n" + "=" * 72)
    print(" ⚖️  【test 比較結果】 回答部分のみ Loss 最良 (target) vs 全体 Loss 最良 (full)")
    print("=" * 72)
    for tag, label in (("target", "回答部Loss最良"), ("full", "全体Loss最良  ")):
        info = best_models_info[tag]
        m = metrics_by_tag[tag]
        crown = " 👑 CHAMPION" if tag == winner_tag else ""
        print(
            f"  [{tag:6s} | {label}] Step {info['step']:>4s} | "
            f"最終合格={m['final_pass_rate']:5.1f}% ({m['passed_count']}/{m['total_test']}) | "
            f"L1={m['l1_pass_rate']:5.1f}% | 指定語含有={m['target_in_question_rate']:5.1f}% | "
            f"助詞境界={m['target_particle_clean_rate']:5.1f}%{crown}"
        )
    print(f"  -> 標準出力パス ({default_merged_dir}) へ '{winner_tag}' モデルを反映しました。")
    print("=" * 72)

    summary = {
        "model_name": f"Qwen3.5-0.8B-Q2-Targeted-Production-{args.epochs}ep",
        "training_data": train_file,
        "test_data": test_file,
        "train_samples": train_samples_count,
        "test_winner_tag": winner_tag,
        "merged_model_path": default_merged_dir,
        "models": {
            tag: {
                "step": best_models_info[tag]["step"],
                "val_target_loss": (
                    round(float(best_models_info[tag]["val_target_loss"]), 4)
                    if best_models_info[tag]["val_target_loss"] is not None
                    else None
                ),
                "val_full_loss": (
                    round(float(best_models_info[tag]["val_full_loss"]), 4)
                    if best_models_info[tag]["val_full_loss"] is not None
                    else None
                ),
                "lora_dir": best_models_info[tag]["lora_dir"],
                "merged_dir": best_models_info[tag]["merged_dir"],
                "test_metrics": metrics_by_tag[tag],
            }
            for tag in ("target", "full")
        },
    }

    summary_file = os.path.join(args.output_dir, "production_q2_model_summary.json")
    with open(summary_file, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    folder_name = os.path.basename(os.path.abspath(args.output_dir))
    drive_backup_dir = f"/content/drive/MyDrive/generate_eval_data/Qwen-LoRA/{folder_name}"
    if os.path.exists("/content/drive/MyDrive/generate_eval_data/Qwen-LoRA"):
        print(f"\n[*] Google Drive へ結果をバックアップ中: {drive_backup_dir} ...")
        try:
            shutil.copytree(args.output_dir, drive_backup_dir, dirs_exist_ok=True)
            print("✅ Google Drive へのバックアップ完了！")
        except Exception as ex:
            print(f"⚠️ バックアップスキップ: {ex}")


if __name__ == "__main__":
    main()
