"""
================================================================================
🌟 Qwen3.5-0.8B 本番用 QA Answerer (回答者) 2軸ハイブリッド損失検証パイプライン
================================================================================
【設計思想・黄金パラメータ】
 - ベースモデル: Qwen/Qwen3.5-0.8B (Revision: 2fc06364715b967f1860aea9cf38778875588b17)
 - 訓練データ: jaquad_train_full.jsonl (本番全量 28,471件)
 - 検証データ: jaquad_val.jsonl (1,000件)
 - テストデータ: 未知記事QA (production_test_details.jsonl / jaquad_val.jsonl)
 - エポック数: デフォルト 2 エポック (継続学習で 2 エポック目をピンポイント追加可能)
 - LoRA設定: r=16, alpha=32, target_modules=All-Linear, lr=2e-4 (Reader_Case2 黄金設定)
 - 安全設計: batch=8, grad_accum=2 (実効バッチ16), expandable_segments=True

【🔥 主な機能】
 1. 3系統 Loss の同時計測 ＆ 2軸可視化:
    - Train Loss (全体)
    - Val Full Loss (全体)
    - Val Answer Loss (答えのみ) 👑: プロンプト部分を -100 でマスクし、
      「答えの語句を当てる力」だけをダイレクトに追跡！
 2. 最良チェックポイント自動判定 ＆ マージ:
    - Val Answer Loss が全ステップ中最小の瞬間を自動選定。過学習が起きても改悪リスクゼロ！
 3. 継続学習 (Resume) 対応:
    - `--resume` を指定するだけで、既存の checkpoint-1780 から 2 エポック目 (Step 1781〜3560) を
      即座に継続学習可能！
================================================================================
"""

import os
import sys
import gc
import json
import time
import math
import shutil
import argparse
from typing import List, Dict, Any, Optional, Tuple
from collections import Counter

# GPU メモリ断片化防止
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import torch
import matplotlib.pyplot as plt
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
    TrainerCallback,
    DataCollatorForSeq2Seq,
)
from peft import LoraConfig, get_peft_model, PeftModel
from datasets import Dataset

# ==============================================================================
# グローバル設定・プロンプト定数
# ==============================================================================

BASE_MODEL_ID = "Qwen/Qwen3.5-0.8B"
BASE_REVISION = "2fc06364715b967f1860aea9cf38778875588b17"

ANSWERER_SYSTEM_PROMPT = """与えられた参考テキストを元に、質問に対する最も適切な答えをテキスト中から正確に抜き出して答えてください。"""


def build_answerer_user_prompt(title: str, context: str, question: str) -> str:
    return (
        f"記事タイトル：{title}\n"
        f"参考テキスト：{context}\n"
        f"質問：{question}\n\n"
        f"指示：答えとなる語句のみを参考テキストからそのまま抜き出して簡潔に出力してください。余計な解説や前置きは書かないでください。"
    )


# ==============================================================================
# 評価メトリクス関数 (完全一致 EM, 包含一致 Contained, 文字単位 F1)
# ==============================================================================

def compute_char_f1(pred: str, gold: str) -> Tuple[float, float, float]:
    pred_clean = pred.strip()
    gold_clean = gold.strip()
    if not pred_clean or not gold_clean:
        is_same = float(pred_clean == gold_clean)
        return is_same, is_same, is_same

    pred_chars = list(pred_clean)
    gold_chars = list(gold_clean)
    common = Counter(pred_chars) & Counter(gold_chars)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0, 0.0, 0.0

    precision = 1.0 * num_same / len(pred_chars)
    recall = 1.0 * num_same / len(gold_chars)
    f1 = (2 * precision * recall) / (precision + recall)
    return precision, recall, f1


# ==============================================================================
# ファイル自動探索 (Auto-Discovery)
# ==============================================================================

def auto_find_file(filename_patterns: List[str], desc: str) -> Optional[str]:
    search_dirs = [
        ".",
        "/content",
        "jaquad_splits",
        "/content/jaquad_splits",
        "g:/マイドライブ/5_大規模言語モデル2026/2/jaquad_splits",
        "g:/マイドライブ/generate_eval_data/Qwen-LoRA/data",
        "/content/drive/MyDrive/generate_eval_data/Qwen-LoRA/data",
        "/content/production_qag_model",
        "production_qag_model",
        "g:/マイドライブ/generate_eval_data/Qwen-LoRA/production_qag_model",
        "/content/drive/MyDrive/generate_eval_data/Qwen-LoRA/production_qag_model",
    ]
    for d in search_dirs:
        for pat in filename_patterns:
            candidate = os.path.join(d, pat)
            if os.path.exists(candidate):
                print(f"[*] 自動検出 ({desc}): {os.path.abspath(candidate)}")
                return os.path.abspath(candidate)
    return None


def auto_find_latest_checkpoint(search_dirs: Optional[List[str]] = None) -> Optional[str]:
    """過去の学習チェックポイントを探索し、最もステップ番号が大きいものを返す"""
    if search_dirs is None:
        search_dirs = [
            "/content/production_answerer_model/checkpoints",
            "/content/drive/MyDrive/generate_eval_data/Qwen-LoRA/production_answerer_model/checkpoints",
            "production_answerer_model/checkpoints",
            "g:/マイドライブ/generate_eval_data/Qwen-LoRA/production_answerer_model/checkpoints",
            "checkpoints",
            "/content/checkpoints",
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
                                if any(os.path.exists(os.path.join(full_p, f)) for f in ["adapter_model.safetensors", "adapter_model.bin", "model.safetensors"]):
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


def auto_find_checkpoint_1780() -> Optional[str]:
    """1エポック最良記録 (Val Answer Loss 0.1368) を持つ checkpoint-1780 を探索"""
    candidates = [
        "/content/production_answerer_model/checkpoints/checkpoint-1780",
        "/content/drive/MyDrive/generate_eval_data/Qwen-LoRA/production_answerer_model/checkpoints/checkpoint-1780",
        "production_answerer_model/checkpoints/checkpoint-1780",
        "g:/マイドライブ/generate_eval_data/Qwen-LoRA/production_answerer_model/checkpoints/checkpoint-1780",
        "/content/production_answerer_model_ep2/checkpoints/checkpoint-1780",
        "/content/drive/MyDrive/generate_eval_data/Qwen-LoRA/production_answerer_model_ep2/checkpoints/checkpoint-1780",
    ]
    for p in candidates:
        if os.path.exists(p) and any(os.path.exists(os.path.join(p, f)) for f in ["adapter_model.safetensors", "adapter_model.bin"]):
            print(f"[*] 🔍 1エポック最良チェックポイント (checkpoint-1780) を検出: {os.path.abspath(p)}")
            return os.path.abspath(p)
    return auto_find_latest_checkpoint()


def load_jsonl_records(file_path: str, max_samples: Optional[int] = None) -> List[Dict[str, Any]]:
    records = []
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))
            if max_samples and len(records) >= max_samples:
                break
    return records


# ==============================================================================
# データセット準備 (3系統: Train全体 / Val全体 / Val答えのみ)
# ==============================================================================

def prepare_answerer_datasets(
    train_file: str,
    val_file: str,
    tokenizer: AutoTokenizer,
    max_train_samples: Optional[int] = None,
    max_val_samples: Optional[int] = 1000,
    max_seq_length: int = 1024,
    train_target_only: bool = True,
) -> Tuple[Dataset, Dataset, Dataset]:
    print("\n[*] 本番 Reader データセットをロード中...")
    train_records = load_jsonl_records(train_file, max_train_samples)
    val_records = load_jsonl_records(val_file, max_val_samples)
    print(f"    - 訓練ファイル: {os.path.basename(train_file)}")
    print(f"    - 検証ファイル: {os.path.basename(val_file)}")
    print(f"    - 訓練Loss対象: {'答え部分のみ (-100マスク)' if train_target_only else '全トークン (Full Sequence)'}")
    print(f"    -> 有効訓練件数: {len(train_records):,} 件 | 有効検証件数: {len(val_records):,} 件")

    # 1. 訓練データセット (デフォルト: 答え部分のみ Loss / --train_full_sequence 指定時は全体 Loss)
    train_ids = []
    train_labels = []
    for r in train_records:
        title = r.get("article_title") or r.get("title", "")
        context = r.get("context") or r.get("text", "")
        question = r.get("question", "")
        answer = r.get("answer", "")
        if not question or not answer or not context:
            continue
        user_msg = build_answerer_user_prompt(title, context, question)
        messages = [
            {"role": "system", "content": ANSWERER_SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
            {"role": "assistant", "content": answer},
        ]
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
        tokens = tokenizer(text, truncation=True, max_length=max_seq_length, padding=False)
        ids = tokens["input_ids"]
        labels = list(ids)
        if train_target_only:
            prompt_msgs = [
                {"role": "system", "content": ANSWERER_SYSTEM_PROMPT},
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

    # 2. 検証データセット (全体 Loss 版 & 答えのみ Loss 版の2系統を同時構築)
    val_full_ids = []
    val_full_labels = []
    val_ans_ids = []
    val_ans_labels = []

    for r in val_records:
        title = r.get("article_title") or r.get("title", "")
        context = r.get("context") or r.get("text", "")
        question = r.get("question", "")
        answer = r.get("answer", "")
        if not question or not answer or not context:
            continue

        user_msg = build_answerer_user_prompt(title, context, question)

        # プロンプト部分 (add_generation_prompt=True)
        prompt_msgs = [
            {"role": "system", "content": ANSWERER_SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ]
        prompt_text = tokenizer.apply_chat_template(prompt_msgs, tokenize=False, add_generation_prompt=True)
        prompt_tokens = tokenizer(prompt_text, truncation=False, padding=False)["input_ids"]
        prompt_len = len(prompt_tokens)

        # フルメッセージ (プロンプト + アシスタント回答)
        full_msgs = [
            {"role": "system", "content": ANSWERER_SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
            {"role": "assistant", "content": answer},
        ]
        full_text = tokenizer.apply_chat_template(full_msgs, tokenize=False, add_generation_prompt=False)
        tokens = tokenizer(full_text, truncation=True, max_length=max_seq_length, padding=False)
        ids = tokens["input_ids"]

        # A. 全体 Loss 用 (すべて計算対象)
        val_full_ids.append(ids)
        val_full_labels.append(list(ids))

        # B. 答えのみ Loss 用 (プロンプト部分は -100 でマスク、答えのみ計算対象)
        mask_labels = list(ids)
        for i in range(min(prompt_len, len(mask_labels))):
            mask_labels[i] = -100

        # 答えのトークンが残っているか確認
        if any(x != -100 for x in mask_labels):
            val_ans_ids.append(ids)
            val_ans_labels.append(mask_labels)

    val_ds_full = Dataset.from_dict({"input_ids": val_full_ids, "labels": val_full_labels})
    val_ds_ans = Dataset.from_dict({"input_ids": val_ans_ids, "labels": val_ans_labels})

    print(f"    -> 構築完了: Train={len(train_ds):,}件 | Val全体={len(val_ds_full):,}件 | Val答えのみ={len(val_ds_ans):,}件")
    return train_ds, val_ds_full, val_ds_ans


# ==============================================================================
# リアルタイム損失可視化 ＆ CSV 更新ルーチン
# ==============================================================================

def update_loss_plot_and_csv(
    log_history: List[Dict[str, Any]],
    output_base_dir: str,
    baseline_loss: Optional[float] = None,
    best_step: Optional[Any] = None,
    best_ans_loss: Optional[float] = None,
    show_in_notebook: bool = True,
    current_step: Optional[int] = None,
    train_target_only: bool = True,
) -> Optional[str]:
    """学習中のログ履歴から CSV を更新し、リアルタイム2軸グラフ (loss_curve.png) を生成・表示"""
    # 1. CSV の更新
    csv_path = os.path.join(output_base_dir, "training_loss_history.csv")
    steps_logged = {}
    for entry in log_history:
        s = entry.get("step")
        if s is None:
            continue
        if s not in steps_logged:
            steps_logged[s] = {"epoch": entry.get("epoch", 0.0), "train_loss": "", "val_full_loss": "", "val_answer_loss": ""}
        if "loss" in entry:
            steps_logged[s]["train_loss"] = entry["loss"]
        if "eval_val_full_loss" in entry:
            steps_logged[s]["val_full_loss"] = entry["eval_val_full_loss"]
        if "eval_val_answer_loss" in entry:
            steps_logged[s]["val_answer_loss"] = entry["eval_val_answer_loss"]

    try:
        with open(csv_path, "w", encoding="utf-8") as f:
            f.write("step,epoch,train_loss,val_full_loss,val_answer_loss\n")
            for s in sorted(steps_logged.keys()):
                row = steps_logged[s]
                f.write(f"{s},{row['epoch']},{row['train_loss']},{row['val_full_loss']},{row['val_answer_loss']}\n")
    except Exception as e:
        print(f"    ⚠️ CSV 更新スキップ: {e}")

    # 2. プロット用データの抽出
    train_pts = [(e["step"], e["loss"]) for e in log_history if "loss" in e and "step" in e]
    val_full_pts = [(e["step"], e["eval_val_full_loss"]) for e in log_history if "eval_val_full_loss" in e and "step" in e]
    val_ans_pts = [(e["step"], e["eval_val_answer_loss"]) for e in log_history if "eval_val_answer_loss" in e and "step" in e]

    if not train_pts and not val_ans_pts:
        return None

    try:
        fig, ax1 = plt.subplots(figsize=(11, 6))

        if train_target_only:
            if train_pts:
                tx, ty = zip(*train_pts)
                ax1.plot(tx, ty, label="Train Loss (Answer Only)", color="royalblue", alpha=0.6, linewidth=1.5)
            if val_ans_pts:
                vax, vay = zip(*val_ans_pts)
                ax1.plot(vax, vay, label="Val Loss (Answer Only) [Primary]", color="forestgreen", marker="s", linewidth=2.5, linestyle="-")
                if baseline_loss is not None:
                    ax1.axhline(
                        baseline_loss,
                        color="darkorange",
                        linestyle="--",
                        linewidth=1.8,
                        label=f"Baseline: 1ep Champion ({baseline_loss:.4f})"
                    )
                if best_step is not None and best_ans_loss is not None and best_ans_loss < float("inf"):
                    step_str = str(best_step).split()[0]
                    if step_str.isdigit():
                        s_int = int(step_str)
                        if s_int in vax:
                            ax1.scatter(
                                [s_int],
                                [best_ans_loss],
                                color="gold",
                                s=220,
                                zorder=6,
                                edgecolors="black",
                                linewidth=1.5,
                                label=f"Best Ans Loss (Step {s_int}: {best_ans_loss:.4f})"
                            )
            ax1.set_xlabel("Training Steps", fontsize=12)
            ax1.set_ylabel("Answer-Only Loss (Target Tokens Only)", color="forestgreen", fontsize=12, fontweight="bold")
            ax1.grid(True, linestyle="--", alpha=0.6)

            if val_full_pts:
                ax2 = ax1.twinx()
                vfx, vfy = zip(*val_full_pts)
                ax2.plot(vfx, vfy, label="Val Loss (Full Sequence) [Ref]", color="crimson", marker="o", linewidth=1.5, linestyle="--", alpha=0.7)
                ax2.set_ylabel("Full Sequence Loss (Reference)", color="crimson", fontsize=11)
                lines1, labels1 = ax1.get_legend_handles_labels()
                lines2, labels2 = ax2.get_legend_handles_labels()
                ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper right", fontsize=10)
            else:
                ax1.legend(loc="upper right", fontsize=10)
        else:
            if train_pts:
                tx, ty = zip(*train_pts)
                ax1.plot(tx, ty, label="Train Loss (Full Sequence)", color="royalblue", alpha=0.5, linewidth=1.5)
            if val_full_pts:
                vfx, vfy = zip(*val_full_pts)
                ax1.plot(vfx, vfy, label="Val Loss (Full Sequence)", color="crimson", marker="o", linewidth=2.0)

            ax1.set_xlabel("Training Steps", fontsize=12)
            ax1.set_ylabel("Full Sequence Loss (Train & Val Full)", color="royalblue", fontsize=12)
            ax1.grid(True, linestyle="--", alpha=0.6)

            # 答えのみ Loss を第2軸 (右軸) で描画
            if val_ans_pts:
                ax2 = ax1.twinx()
                vax, vay = zip(*val_ans_pts)
                ax2.plot(vax, vay, label="Val Loss (Answer Only) [Primary]", color="forestgreen", marker="s", linewidth=2.5, linestyle="-")

                # 基準線 (1エポック最良記録: 0.1368) の描画
                if baseline_loss is not None:
                    ax2.axhline(
                        baseline_loss,
                        color="darkorange",
                        linestyle="--",
                        linewidth=1.8,
                        label=f"Baseline: 1ep Champion ({baseline_loss:.4f})"
                    )

                # 最良ポイントの強調表示 (現在のプロット範囲内に存在する場合のみ強調描画)
                if best_step is not None and best_ans_loss is not None and best_ans_loss < float("inf"):
                    step_str = str(best_step).split()[0]
                    if step_str.isdigit():
                        s_int = int(step_str)
                        if s_int in vax:
                            ax2.scatter(
                                [s_int],
                                [best_ans_loss],
                                color="gold",
                                s=220,
                                zorder=6,
                                edgecolors="black",
                                linewidth=1.5,
                                label=f"Best Ans Loss (Step {s_int}: {best_ans_loss:.4f})"
                            )
                ax2.set_ylabel("Answer-Only Loss (Target Tokens Only)", color="forestgreen", fontsize=12, fontweight="bold")

                lines1, labels1 = ax1.get_legend_handles_labels()
                lines2, labels2 = ax2.get_legend_handles_labels()
                ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper right", fontsize=10)
            else:
                ax1.legend(loc="upper right", fontsize=10)

        step_label = f"Step {current_step}" if current_step else "Monitor"
        plt.title(f"Qwen3.5-0.8B Production QA Answerer: Real-Time Monitor ({step_label})", fontsize=14, fontweight="bold")
        loss_curve_path = os.path.join(output_base_dir, "loss_curve.png")
        plt.tight_layout()
        plt.savefig(loss_curve_path, dpi=150)
        plt.close(fig)

        # Google Drive へのリアルタイム即時同期
        folder_name = os.path.basename(os.path.abspath(output_base_dir))
        drive_dir = f"/content/drive/MyDrive/generate_eval_data/Qwen-LoRA/{folder_name}"
        if os.path.exists("/content/drive/MyDrive"):
            try:
                os.makedirs(drive_dir, exist_ok=True)
                shutil.copy2(loss_curve_path, os.path.join(drive_dir, "loss_curve.png"))
                shutil.copy2(csv_path, os.path.join(drive_dir, "training_loss_history.csv"))
            except Exception:
                pass

        # Google Colab / Jupyter ノートブック環境内でのインラインリアルタイム更新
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


# ==============================================================================
# リアルタイム監視＆早期終了コールバック (LiveMonitorCallback)
# ==============================================================================

class LiveMonitorCallback(TrainerCallback):
    """学習中に評価が走るたびに損失曲線をリアルタイム描画し、停滞時は安全に早期終了するコールバック"""
    def __init__(
        self,
        output_base_dir: str,
        baseline_answer_loss: Optional[float] = None,
        patience: int = 4,
        eval_metric: str = "eval_val_answer_loss",
        total_steps: Optional[int] = None,
        train_target_only: bool = True,
    ):
        self.output_base_dir = output_base_dir
        self.baseline_answer_loss = baseline_answer_loss
        self.patience = patience
        self.eval_metric = eval_metric
        self.total_steps = total_steps
        self.train_target_only = train_target_only
        self.best_loss = baseline_answer_loss if baseline_answer_loss is not None else float("inf")
        self.best_step = 1780 if baseline_answer_loss is not None else 0
        self.patience_counter = 0

    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        current_step = state.global_step
        current_ans_loss = metrics.get(self.eval_metric) if metrics else None
        current_full_loss = metrics.get("eval_val_full_loss") if metrics else None

        status_msg = "計測中..."
        if current_ans_loss is not None:
            if current_ans_loss < self.best_loss:
                diff = self.best_loss - current_ans_loss
                self.best_loss = current_ans_loss
                self.best_step = current_step
                self.patience_counter = 0
                status_msg = f"🎉 過去最良を更新！ (-{diff:.4f})"
            else:
                self.patience_counter += 1
                diff = current_ans_loss - self.best_loss
                patience_str = f"{self.patience_counter}/{self.patience}" if self.patience > 0 else "無効"
                status_msg = f"⚠️ 過去最良より +{diff:.4f} (停滞カウント: {patience_str})"

            # 早期停止判定
            if self.patience > 0 and self.patience_counter >= self.patience:
                control.should_training_stop = True
                print("\n" + "!" * 68)
                print(f" 🛑 【自動早期停止発動】 Val 答えのみ Loss が {self.patience} 回連続で改善しませんでした。")
                print(f"    過学習の進行を防ぐため、安全に学習を自動停止します。")
                print(f"    (全期間最良: Step {self.best_step}, Loss {self.best_loss:.4f})")
                print("!" * 68)

        # リアルタイムでグラフ描画＆CSV保存
        update_loss_plot_and_csv(
            log_history=state.log_history,
            output_base_dir=self.output_base_dir,
            baseline_loss=self.baseline_answer_loss,
            best_step=self.best_step,
            best_ans_loss=self.best_loss,
            show_in_notebook=True,
            current_step=current_step,
            train_target_only=self.train_target_only,
        )

        # コンソール進捗スコアボード表示
        steps_total_str = f" / {self.total_steps}" if self.total_steps else ""
        full_loss_str = f"{current_full_loss:.4f}" if current_full_loss is not None else "N/A"
        print("\n" + "=" * 68)
        print(f" 📊 【リアルタイム監視スコアボード】 Step {current_step}{steps_total_str}")
        if current_ans_loss is not None:
            print(f"    - 今回の Val 答えのみ Loss:  {current_ans_loss:.4f} (全体Val: {full_loss_str})")
        print(f"    - 全期間最良 答えのみ Loss:  {self.best_loss:.4f} (Step {self.best_step})")
        if self.baseline_answer_loss is not None:
            baseline_diff = current_ans_loss - self.baseline_answer_loss if current_ans_loss is not None else 0.0
            sign = "+" if baseline_diff >= 0 else ""
            print(f"    - 基準値 (Step 1780: {self.baseline_answer_loss:.4f}) との差: {sign}{baseline_diff:.4f}")
        print(f"    - 判定ステータス:            {status_msg}")
        print(f"    💡 【手動中断案内】 損失が悪化していると感じた場合、Colab の停止ボタン（■）を押せば")
        print(f"       いつでも安全に最良チェックポイントを自動救出してマージ完了できます！")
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


# ==============================================================================
# 本番学習 ＆ 最良チェックポイント自動マージ
# ==============================================================================

def train_production_answerer_model(
    output_base_dir: str,
    train_ds: Dataset,
    val_ds_full: Dataset,
    val_ds_ans: Dataset,
    tokenizer: AutoTokenizer,
    compute_dtype: torch.dtype,
    has_bf16: bool,
    epochs: int = 1,
    resume_from_checkpoint: Optional[str] = None,
    is_polish: bool = False,
    polish_checkpoint: Optional[str] = None,
    polish_lr: float = 2e-5,
    polish_steps: int = 600,
    eval_steps: int = 50,
    save_steps: int = 50,
    patience: int = 4,
    baseline_answer_loss: float = 0.1368,
    train_target_only: bool = True,
) -> Tuple[str, str, float, float]:
    print("\n" + "=" * 68)
    if is_polish:
        print(" 🌟 【微細研磨 (Polishing) 学習開始】 Qwen3.5-0.8B QA Answerer")
        print(f"    訓練データ数:           {len(train_ds):,} 件 (本番全量規模)")
        print(f"    研磨元チェックポイント: {polish_checkpoint}")
        print(f"    研磨学習率 (微小):      {polish_lr} (通常 2e-4 の 1/10)")
        print(f"    目標最大ステップ:       {polish_steps} ステップ (いつでも手動中断可能)")
        print(f"    リアルタイム更新頻度:   {eval_steps} ステップごと (約1.5分ごとにグラフ更新！)")
        print(f"    早期停止 (Patience):    {patience} 回連続停滞で安全停止")
        print(f"    更新目標基準 (Loss):    {baseline_answer_loss:.4f} (これを下回れば新記録！)")
    else:
        print(" 🚀 【本番モデル学習開始】 Qwen3.5-0.8B QA Answerer Full Production")
        print(f"    訓練データ数:           {len(train_ds):,} 件 (本番全量規模)")
        print(f"    設定:                   r=16, alpha=32, lr=2e-4, epochs={epochs} (All-Linear LoRA)")
        if resume_from_checkpoint:
            print(f"    再開元チェックポイント: {resume_from_checkpoint}")
        print(f"    検証・グラフ更新頻度:   {eval_steps} ステップごと")
    print("=" * 68)

    checkpoints_dir = os.path.join(output_base_dir, "checkpoints")
    os.makedirs(checkpoints_dir, exist_ok=True)

    # 1. モデルロード ＆ LoRA 構築
    if is_polish and polish_checkpoint and os.path.exists(polish_checkpoint):
        print(f"\n[*] 研磨元 LoRA チェックポイントをロード中: {polish_checkpoint}")
        base_model = AutoModelForCausalLM.from_pretrained(
            BASE_MODEL_ID,
            revision=BASE_REVISION,
            torch_dtype=compute_dtype,
            device_map="auto",
            trust_remote_code=True,
        )
        base_model.config.use_cache = False
        model = PeftModel.from_pretrained(base_model, polish_checkpoint, is_trainable=True)
        # LoRA パラメータの学習可能状態を確認・有効化
        for name, param in model.named_parameters():
            if "lora_" in name:
                param.requires_grad = True
        print("[*] 研磨用パラメータ構成:")
        model.print_trainable_parameters()
    else:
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

    # 2. 訓練引数設定
    if is_polish:
        training_args = TrainingArguments(
            output_dir=checkpoints_dir,
            max_steps=polish_steps,
            per_device_train_batch_size=8,
            per_device_eval_batch_size=8,
            gradient_accumulation_steps=2,
            learning_rate=polish_lr,
            lr_scheduler_type="cosine",
            warmup_steps=0,
            weight_decay=0.01,
            logging_steps=10,
            eval_strategy="steps",
            eval_steps=eval_steps,
            save_strategy="steps",
            save_steps=save_steps,
            save_total_limit=10,
            metric_for_best_model="eval_val_answer_loss",
            greater_is_better=False,
            load_best_model_at_end=False,
            fp16=(not has_bf16),
            bf16=has_bf16,
            report_to="none",
            gradient_checkpointing=False,
        )
        total_planned_steps = polish_steps
    else:
        training_args = TrainingArguments(
            output_dir=checkpoints_dir,
            num_train_epochs=epochs,
            per_device_train_batch_size=8,
            per_device_eval_batch_size=8,
            gradient_accumulation_steps=2,
            learning_rate=2e-4,
            lr_scheduler_type="cosine",
            warmup_steps=50,
            weight_decay=0.01,
            logging_steps=20,
            eval_strategy="steps",
            eval_steps=eval_steps,
            save_strategy="steps",
            save_steps=save_steps,
            save_total_limit=10,
            metric_for_best_model="eval_val_answer_loss",
            greater_is_better=False,
            load_best_model_at_end=False,
            fp16=(not has_bf16),
            bf16=has_bf16,
            report_to="none",
            gradient_checkpointing=False,
        )
        total_planned_steps = epochs * (len(train_ds) // 16)

    # 3. リアルタイム監視コールバック登録
    monitor_callback = LiveMonitorCallback(
        output_base_dir=output_base_dir,
        baseline_answer_loss=baseline_answer_loss if is_polish else None,
        patience=patience,
        eval_metric="eval_val_answer_loss",
        total_steps=total_planned_steps,
        train_target_only=train_target_only,
    )

    data_collator = DataCollatorForSeq2Seq(tokenizer, pad_to_multiple_of=8, return_tensors="pt", padding=True)

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset={
            "val_full": val_ds_full,
            "val_answer": val_ds_ans,
        },
        data_collator=data_collator,
        callbacks=[monitor_callback],
    )

    # 4. 学習実行 (KeyboardInterrupt / 手動停止の完全セーフガード対応！)
    t0 = time.time()
    interrupted = False
    try:
        if resume_from_checkpoint and os.path.exists(resume_from_checkpoint) and not is_polish:
            print(f"\n[*] 🚀 チェックポイントから継続学習を開始します: {resume_from_checkpoint}")
            trainer.train(resume_from_checkpoint=resume_from_checkpoint)
        else:
            trainer.train()
    except KeyboardInterrupt:
        interrupted = True
        print("\n" + "!" * 68)
        print(" 🛑 【手動停止を検知】 ユーザーにより学習が安全に中断されました！")
        print("    これまでに記録・保存された最良チェックポイントを自動特定し、")
        print("    安全にマージ処理と未知記事評価へ進みます...")
        print("!" * 68)
    elapsed = time.time() - t0

    # 5. ログ履歴から最良チェックポイントを特定
    step_val_full_losses = {}
    step_val_ans_losses = {}
    for entry in trainer.state.log_history:
        st = entry.get("step")
        if st is not None:
            if "eval_val_full_loss" in entry:
                step_val_full_losses[st] = entry["eval_val_full_loss"]
            if "eval_val_answer_loss" in entry:
                step_val_ans_losses[st] = entry["eval_val_answer_loss"]

    print("\n" + "-" * 68)
    status_label = "学習中断" if interrupted else "学習終了"
    print(f"[*] {status_label} (所要時間: {elapsed/60:.1f} 分)")

    best_step = None
    best_ans_loss = float("inf")
    best_full_loss = 0.0
    best_checkpoint_path = None

    if step_val_ans_losses:
        best_step = min(step_val_ans_losses, key=step_val_ans_losses.get)
        best_ans_loss = step_val_ans_losses[best_step]
        best_full_loss = step_val_full_losses.get(best_step, 0.0)
        best_cp_name = f"checkpoint-{best_step}"

        candidate_paths = [
            os.path.join(checkpoints_dir, best_cp_name),
            os.path.join(output_base_dir, "checkpoints", best_cp_name),
        ]
        candidate_paths.extend([
            os.path.join("/content/drive/MyDrive/generate_eval_data/Qwen-LoRA", os.path.basename(output_base_dir), "checkpoints", best_cp_name),
            os.path.join("g:/マイドライブ/generate_eval_data/Qwen-LoRA", os.path.basename(output_base_dir), "checkpoints", best_cp_name),
        ])
        for cp in candidate_paths:
            if os.path.exists(cp):
                best_checkpoint_path = cp
                break

    # 6. マージ元チェックポイントの確定 (セーフガード判定)
    best_lora_dir = os.path.join(output_base_dir, "best_lora_model")
    merge_source_path = None

    if is_polish:
        # 研磨モード: 基準値 0.1368 (baseline_answer_loss) を下回ったか判定
        if best_ans_loss < baseline_answer_loss and best_checkpoint_path:
            print("\n" + "🎉" * 25)
            print(f" 🏆 【新記録達成！】 研磨によって Val 答えのみ Loss が {best_ans_loss:.4f} に到達！")
            print(f"    (基準値 {baseline_answer_loss:.4f} より {baseline_answer_loss - best_ans_loss:.4f} の更なる改善)")
            print(f"    -> 最新最良チェックポイント ({best_checkpoint_path}) を本番モデルへマージします！")
            print("🎉" * 25)
            merge_source_path = best_checkpoint_path
        else:
            print("\n" + "🛡️" * 25)
            print(f" 🛡️ 【セーフガード発動: 最高精度完全担保】")
            print(f"    研磨中の最良 Loss ({best_ans_loss:.4f}) は、元の最良記録 ({baseline_answer_loss:.4f}) を更新しませんでした。")
            print(f"    -> モデルの改悪を防ぐため、史上最良の 【{polish_checkpoint}】 (Loss {baseline_answer_loss:.4f}) を")
            print(f"       そのまま安全に本番モデルへマージします！")
            print("🛡️" * 25)
            merge_source_path = polish_checkpoint
            best_step = f"1780 (Polished Best: Step {best_step} ({best_ans_loss:.4f}))"
            best_ans_loss = baseline_answer_loss
    else:
        merge_source_path = best_checkpoint_path if (best_checkpoint_path and os.path.exists(best_checkpoint_path)) else best_lora_dir
        if not (best_checkpoint_path and os.path.exists(best_checkpoint_path)):
            trainer.model.save_pretrained(best_lora_dir)
            tokenizer.save_pretrained(best_lora_dir)

    print(f"\n🏆 【確定採用モデル】: {merge_source_path}")
    print(f"    - 最終 Val 答えのみ Loss: {best_ans_loss:.4f}")
    print(f"    - 最終 Val 全体 Loss:     {best_full_loss:.4f}")
    print("-" * 68)

    # 最終グラフ＆CSV更新
    update_loss_plot_and_csv(
        log_history=trainer.state.log_history,
        output_base_dir=output_base_dir,
        baseline_loss=baseline_answer_loss if is_polish else None,
        best_step=best_step,
        best_ans_loss=best_ans_loss,
        show_in_notebook=True,
        current_step=best_step if isinstance(best_step, int) else None,
        train_target_only=train_target_only,
    )

    # 7. ベースモデルへ完全マージ
    merged_dir = os.path.join(output_base_dir, "production_answerer_merged_model")
    print(f"\n[*] 最良チェックポイント ({merge_source_path}) をベースモデルへマージ中...")

    del model, trainer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_ID,
        revision=BASE_REVISION,
        torch_dtype=compute_dtype,
        device_map="cpu",
        trust_remote_code=True,
    )
    peft_model = PeftModel.from_pretrained(base_model, merge_source_path)
    merged_model = peft_model.merge_and_unload()

    os.makedirs(merged_dir, exist_ok=True)
    merged_model.save_pretrained(merged_dir, safe_serialization=True)
    tokenizer.save_pretrained(merged_dir)
    print(f"✅ マージ完了: {merged_dir}")

    del base_model, peft_model, merged_model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return merged_dir, str(best_step), float(best_ans_loss), float(best_full_loss)


# ==============================================================================
# 未知記事テストデータに対する往復推論評価 (EM / Contained / F1 / Logprob)
# ==============================================================================

def evaluate_production_answerer_model(
    merged_dir: str,
    test_eval_file: str,
    output_base_dir: str,
    raw_test_file: Optional[str] = None,
    max_test_samples: int = 300,
) -> Dict[str, Any]:
    print(f"\n" + "=" * 65)
    print(f" 🧪 【本番回答者モデル未知記事検証】 テストデータで推論評価中...")
    print(f"=" * 65)

    from vllm import LLM, SamplingParams

    context_map = {}
    if raw_test_file and os.path.exists(raw_test_file):
        with open(raw_test_file, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rec = json.loads(line)
                    cid = rec.get("id") or rec.get("chunk_id", "")
                    ctx = rec.get("context") or rec.get("text", "")
                    if cid and ctx:
                        context_map[cid] = ctx

    eval_records = []
    with open(test_eval_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                eval_records.append(json.loads(line))
            if max_test_samples and len(eval_records) >= max_test_samples:
                break
    print(f"    -> ロード件数: {len(eval_records)} 件 (評価対象)")

    llm = LLM(
        model=merged_dir,
        trust_remote_code=True,
        gpu_memory_utilization=0.85,
        max_model_len=1024,
    )

    sampling_params = SamplingParams(
        temperature=0.0,
        max_tokens=64,
        logprobs=1,
    )

    conversations = []
    prompts_data = []
    for r in eval_records:
        title = r.get("article_title") or r.get("title", "")
        cid = r.get("chunk_id", "")
        c_text = r.get("context") or r.get("text") or context_map.get(cid, "")
        
        if "parsed" in r and r["parsed"]:
            q = r["parsed"].get("質問", "")
            gold = r["parsed"].get("答え", "")
        else:
            q = r.get("question", "")
            gold = r.get("answer", "")

        user_msg = build_answerer_user_prompt(title, c_text, q)
        conv = [
            {"role": "system", "content": ANSWERER_SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ]
        conversations.append(conv)
        prompts_data.append({"title": title, "context": c_text, "question": q, "gold_answer": gold})

    tokenizer = AutoTokenizer.from_pretrained(merged_dir, trust_remote_code=True)
    formatted_prompts = [tokenizer.apply_chat_template(c, tokenize=False, add_generation_prompt=True) for c in conversations]

    outputs = llm.generate(formatted_prompts, sampling_params)

    em_count = 0
    contained_count = 0
    f1_list = []
    logprob_list = []
    detail_records = []

    for item, out in zip(prompts_data, outputs):
        pred_text = out.outputs[0].text.strip()
        gold_text = item["gold_answer"].strip()

        token_logprobs = []
        if out.outputs[0].logprobs:
            for lp_dict in out.outputs[0].logprobs:
                if lp_dict:
                    token_logprobs.append(list(lp_dict.values())[0].logprob)
        mean_lp = float(sum(token_logprobs) / len(token_logprobs)) if token_logprobs else -999.0

        is_em = (pred_text == gold_text)
        is_contained = (pred_text in gold_text or gold_text in pred_text) and (len(pred_text) > 0 and len(gold_text) > 0)
        _, _, char_f1 = compute_char_f1(pred_text, gold_text)

        if is_em:
            em_count += 1
        if is_contained:
            contained_count += 1
        f1_list.append(char_f1)
        if mean_lp > -900:
            logprob_list.append(mean_lp)

        detail_records.append({
            "title": item["title"],
            "question": item["question"],
            "gold_answer": gold_text,
            "predicted_answer": pred_text,
            "is_exact_match": is_em,
            "is_contained_match": is_contained,
            "char_f1": round(char_f1, 4),
            "mean_logprob": round(mean_lp, 4),
        })

    total = len(prompts_data)
    em_rate = round(em_count / total * 100, 2) if total else 0.0
    contained_rate = round(contained_count / total * 100, 2) if total else 0.0
    avg_f1 = round(sum(f1_list) / total * 100, 2) if total else 0.0
    avg_lp = round(sum(logprob_list) / len(logprob_list), 4) if logprob_list else 0.0

    print("\n" + "=" * 65)
    print(" 📊 【本番回答者モデル 未知記事検証結果】")
    print(f"    -> 👑 完全一致率 (EM):     {em_rate}% ({em_count}/{total} 件)")
    print(f"    -> 包含一致率 (Contained): {contained_rate}% ({contained_count}/{total} 件)")
    print(f"    -> 平均文字 F1 スコア:     {avg_f1}%")
    print(f"    -> 平均確信度 (Logprob):   {avg_lp}")
    print("=" * 65)

    detail_path = os.path.join(output_base_dir, "production_reader_test_details.jsonl")
    with open(detail_path, "w", encoding="utf-8") as f:
        for r in detail_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"    💾 詳細ログ保存: {detail_path}")

    return {
        "total_test_samples": total,
        "exact_match_rate": em_rate,
        "contained_match_rate": contained_rate,
        "average_char_f1": avg_f1,
        "mean_logprob": avg_lp,
    }


# ==============================================================================
# メイン実行ルーチン
# ==============================================================================

def main():
    parser = argparse.ArgumentParser(description="Train Full Production QA Answerer Model")
    parser.add_argument("--train_file", type=str, default=None)
    parser.add_argument("--val_file", type=str, default=None)
    parser.add_argument("--test_file", type=str, default=None)
    parser.add_argument("--output_dir", type=str, default=None, help="出力ディレクトリ")
    parser.add_argument("--epochs", type=int, default=2, help="目標総エポック数 (例: 2)")
    parser.add_argument("--resume", action="store_true", help="最新のチェックポイントを自動検出して継続学習")
    parser.add_argument("--resume_from_checkpoint", type=str, default=None, help="再開するチェックポイントのパス (または 'auto')")
    # 微細研磨 (Polishing) & リアルタイム監視オプション
    parser.add_argument("--polish", action="store_true", help="1エポック最良モデル (checkpoint-1780) を微小学習率で研磨 (Polishing)")
    parser.add_argument("--polish_checkpoint", type=str, default=None, help="研磨元チェックポイント (デフォルト: checkpoint-1780 を自動探索)")
    parser.add_argument("--polish_lr", type=float, default=2e-5, help="微細研磨の学習率 (デフォルト: 2e-5 = 2e-4の1/10)")
    parser.add_argument("--polish_steps", type=int, default=600, help="微細研磨の最大ステップ数 (デフォルト: 600、いつでも手動停止可能)")
    parser.add_argument("--eval_steps", type=int, default=50, help="評価およびリアルタイムグラフ更新の頻度ステップ (デフォルト: 50)")
    parser.add_argument("--save_steps", type=int, default=50, help="チェックポイント保存頻度ステップ (デフォルト: 50)")
    parser.add_argument("--patience", type=int, default=4, help="早期停止の猶予評価回数 (0で無効、デフォルト: 4 = 200ステップ改善なしで安全停止)")
    parser.add_argument("--train_full_sequence", action="store_true", help="訓練時もプロンプトを含めて全トークンでLoss計算（デフォルトは答え部分のみ）")
    args = parser.parse_args()

    # モード判定とチェックポイント特定
    resume_checkpoint = None
    polish_checkpoint = None

    if args.polish:
        if args.polish_checkpoint:
            polish_checkpoint = args.polish_checkpoint
        else:
            polish_checkpoint = auto_find_checkpoint_1780()
        if not polish_checkpoint or not os.path.exists(polish_checkpoint):
            raise FileNotFoundError(f"研磨元チェックポイントが見つかりませんでした: {polish_checkpoint}")
        output_dir = args.output_dir or "production_answerer_model_polished"
    else:
        if args.resume or (args.resume_from_checkpoint and args.resume_from_checkpoint.lower() == "auto"):
            resume_checkpoint = auto_find_latest_checkpoint()
        elif args.resume_from_checkpoint:
            resume_checkpoint = args.resume_from_checkpoint
            if not os.path.exists(resume_checkpoint):
                print(f"⚠️ 指定されたパスが存在しません: {resume_checkpoint}。自動探索を試みます...")
                resume_checkpoint = auto_find_latest_checkpoint()
        output_dir = args.output_dir or ("production_answerer_model_ep2" if resume_checkpoint else "production_answerer_model")

    print("=================================================================")
    print(" 🌟 Qwen3.5-0.8B 本番用 QA Answerer (回答者) 2軸損失検証パイプライン")
    if args.polish:
        print("    動作モード:         ✨ 微細研磨 (Polishing) モード")
        print(f"    研磨元LoRA:         {polish_checkpoint}")
        print(f"    研磨学習率 (微小):  {args.polish_lr} (通常の1/10)")
        print(f"    最大ステップ数:     {args.polish_steps} ステップ (いつでも手動中断可能)")
        print(f"    監視・更新頻度:     {args.eval_steps} ステップごと (リアルタイム曲線描画！)")
        patience_label = f"{args.patience} 回停滞で自動終了" if args.patience > 0 else "無効"
        print(f"    早期停止 (Patience):{patience_label}")
    elif resume_checkpoint:
        print(f"    目標エポック数:     {args.epochs} ep (約{args.epochs * 1780:,}ステップ)")
        print(f"    継続学習 (Resume):   🔄 有効 ({resume_checkpoint} から再開)")
        print(f"    監視・更新頻度:     {args.eval_steps} ステップごと (リアルタイム曲線描画！)")
    else:
        print(f"    目標エポック数:     {args.epochs} ep (約{args.epochs * 1780:,}ステップ)")
        print(f"    継続学習 (Resume):   🆕 無効 (新規ゼロから開始)")
        print(f"    監視・更新頻度:     {args.eval_steps} ステップごと (リアルタイム曲線描画！)")
    print(f"    出力先ディレクトリ: {output_dir}")
    print("    リアルタイム監視:   【Train全体Loss】 vs 【Val全体Loss】 vs 【Val答えのみLoss👑】")
    print("=================================================================")

    # 入力ファイル自動探索
    train_file = args.train_file or auto_find_file(
        ["jaquad_train_full.jsonl", "jaquad_train_3000.jsonl"],
        "本番訓練データ (Full 2.8万件)"
    )
    if not train_file:
        raise FileNotFoundError("本番訓練データ (jaquad_train_full.jsonl) が見つかりませんでした。")

    val_file = args.val_file or auto_find_file(
        ["jaquad_val.jsonl"],
        "検証データセット"
    )
    if not val_file:
        raise FileNotFoundError("検証データセット (jaquad_val.jsonl) が見つかりませんでした。")

    test_eval_file = args.test_file or auto_find_file(
        [
            "production_test_details.jsonl",
            "Case2_r16_lr2e-4_ep2_details.jsonl",
            "jaquad_val.jsonl",
        ],
        "往復評価用テスト出題データ"
    )
    raw_test_file = auto_find_file(["jaquad_test.jsonl"], "未知記事元チャンク")

    os.makedirs(output_dir, exist_ok=True)

    has_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    compute_dtype = torch.bfloat16 if has_bf16 else torch.float16

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID, revision=BASE_REVISION, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # 1. データセット準備 (Train答えのみ / Val全体 / Val答えのみ)
    train_ds, val_ds_full, val_ds_ans = prepare_answerer_datasets(
        train_file, val_file, tokenizer, train_target_only=not args.train_full_sequence
    )
    train_samples_count = len(train_ds)

    # 2. 本番学習 ＆ マージ (リアルタイム2軸可視化・答えのみLossでベスト自動判定)
    merged_dir, best_step, best_ans_loss, best_full_loss = train_production_answerer_model(
        output_base_dir=output_dir,
        train_ds=train_ds,
        val_ds_full=val_ds_full,
        val_ds_ans=val_ds_ans,
        tokenizer=tokenizer,
        compute_dtype=compute_dtype,
        has_bf16=has_bf16,
        epochs=args.epochs,
        resume_from_checkpoint=resume_checkpoint,
        is_polish=args.polish,
        polish_checkpoint=polish_checkpoint,
        polish_lr=args.polish_lr,
        polish_steps=args.polish_steps,
        eval_steps=args.eval_steps,
        save_steps=args.save_steps,
        patience=args.patience,
        baseline_answer_loss=0.1368,
        train_target_only=not args.train_full_sequence,
    )

    # 3. 未知記事テストデータに対する往復推論評価
    test_metrics = evaluate_production_answerer_model(
        merged_dir=merged_dir,
        test_eval_file=test_eval_file,
        output_base_dir=output_dir,
        raw_test_file=raw_test_file,
        max_test_samples=300,
    )

    # 4. 総合結果サマリー保存
    summary = {
        "model_name": "Qwen3.5-0.8B-QA-Answerer-Full-Production",
        "mode": "polishing" if args.polish else ("resume" if resume_checkpoint else "initial"),
        "training_data": train_file,
        "train_samples": train_samples_count,
        "selected_best_checkpoint": str(best_step),
        "best_val_answer_loss": round(float(best_ans_loss), 4),
        "best_val_full_loss": round(float(best_full_loss), 4),
        "merged_model_path": merged_dir,
        "benchmark_comparison": {
            "3000件探索時_Reader_Case2_EM": 69.0,
            "3000件探索時_Reader_Case2_F1": 81.2,
            "1ep本番時_EM": 79.0,
            "1ep本番時_F1": 88.41,
            "本番Full2.8万件_最終_EM": test_metrics["exact_match_rate"],
            "本番Full2.8万件_最終_F1": test_metrics["average_char_f1"],
            "F1向上幅(対3000件)": round(test_metrics["average_char_f1"] - 81.2, 2),
        },
        "evaluation_metrics": test_metrics,
    }

    summary_file = os.path.join(output_dir, "production_answerer_summary.json")
    with open(summary_file, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 65)
    print(f" 🎉 本番回答者モデルの全自動パイプラインが完了しました！")
    print(f"    - マージ済み本番回答者モデル: {merged_dir}")
    print(f"    - 最良 Val 答えのみ Loss:     {best_ans_loss:.4f} (Step {best_step})")
    print(f"    - 完全一致率 (EM):            {test_metrics['exact_match_rate']}% (3,000件時: 69.0%)")
    print(f"    - 平均文字 F1 スコア:         {test_metrics['average_char_f1']}% (3,000件時: 81.2%)")
    print(f"    - 要約ファイル:               {summary_file}")
    print("=" * 65)

    # Google Drive への自動バックアップ
    folder_name = os.path.basename(os.path.abspath(output_dir))
    drive_backup_dir = f"/content/drive/MyDrive/generate_eval_data/Qwen-LoRA/{folder_name}"
    if os.path.exists("/content/drive/MyDrive/generate_eval_data/Qwen-LoRA"):
        print(f"\n[*] Google Drive へ結果をバックアップ中: {drive_backup_dir} ...")
        try:
            shutil.copytree(output_dir, drive_backup_dir, dirs_exist_ok=True)
            print(f"✅ Google Drive へのバックアップ完了！")
        except Exception as ex:
            print(f"⚠️ バックアップスキップ: {ex}")


if __name__ == "__main__":
    main()
