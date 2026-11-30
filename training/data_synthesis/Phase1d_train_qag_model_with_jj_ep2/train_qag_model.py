"""
================================================================================
🌟 Qwen3.5-0.8B 本番用 QAG (出題者) 2軸ハイブリッド損失検証パイプライン
================================================================================
【設計思想・黄金パラメータ】
 - ベースモデル: Qwen/Qwen3.5-0.8B (Revision: 2fc06364715b967f1860aea9cf38778875588b17)
 - 訓練データ: jaquad_train_full.jsonl (本番全量 28,471件)
 - 検証データ: jaquad_val.jsonl (1,000件)
 - テストデータ: jaquad_test.jsonl (完全未知記事 300件)
 - 目標エポック数: 1 エポック (約1,780ステップ)
 - LoRA設定: r=16, alpha=32, target_modules=All-Linear, lr=2e-4 (QAG 黄金設定)
 - 安全設計: batch=8, grad_accum=2 (実効バッチ16), expandable_segments=True

【🔥 主な機能】
 1. 3系統 Loss の同時計測 ＆ 2軸リアルタイム可視化:
    - Train Loss (全体: 本文+根拠文+質問+答え)
    - Val Full Loss (全体: 本文+根拠文+質問+答え)
    - Val Target Loss (回答部分のみ) 👑:
      プロンプト部分（記事タイトル＋本文）を -100 でマスクし、
      AIが出題・生成する「根拠文＋質問文＋答え」の JSON 生成力だけを直接追跡！
 2. 回答部分のみの損失から最適な学習ステップを自動特定 ＆ マージ:
    - Val Target Loss が全ステップ中最小の瞬間を自動選定。
    - 過学習（暗記）が発生しても、汎化性能が最も高い瞬間を安全に特定・マージ！
 3. 学習中のリアルタイム監視 ＆ 手動停止安全救出:
    - 学習中に Colab 画面上で損失曲線をリアルタイム更新描画。
    - 途中で悪化傾向が見られた場合は、Colabの停止ボタン（■）でいつでも安全中断可能！
 4. 未知記事テストデータ（300件）に対する 2層検証（PASS率）の自動計測。
================================================================================
"""

import os
import sys

# GPU メモリ断片化防止
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import gc
import glob
import time
import json
import shutil
import argparse
from typing import List, Dict, Any, Tuple, Optional

import torch
import matplotlib.pyplot as plt
from datasets import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    TrainerCallback,
    DataCollatorForSeq2Seq,
)
from peft import LoraConfig, get_peft_model, PeftModel


# ==============================================================================
# グローバル設定・プロンプト定数
# ==============================================================================

BASE_MODEL_ID = "Qwen/Qwen3.5-0.8B"
BASE_REVISION = "2fc06364715b967f1860aea9cf38778875588b17"

SYSTEM_PROMPT = """あなたはWikipediaの記事から高品質な質問応答（QA）を作成するAIです。
記事タイトル及び本文に書かれている記載（事実）のみに基づき、以下の3つの絶対ルールを守って根拠文・質問・答えを抽出してください。

【制約ルール】
1. 根拠文の抜き出す（一語一句そのままコピー）:
   - 本文の中から、具体的な事実（人物・年代・出来事・数値・名称など）が書かれた文をそのまま丸ごとコピーしてください。
   - 要約したり、言葉を変えたり、途中で切ったりしてはいけません。本文の文字列と完全に一致させてください。
2. 質問の作成:
   - 抽出した根拠文に基づき、答えとなる語句を問う自然な日本語の疑問文（末尾は必ず「？」）を作成してください。「〜は何ですか？」「〜は誰ですか？」「〜はどこですか？」などの疑問形にしてください。
3. 答えの抜粋:
   - 根拠文の中から、答えとなる語句のみ（出来事・人物・時期・場所・数値など）をそのまま抜き出してください。質問文の中に答えを含めてはいけません。"""


# ==============================================================================
# ファイル自動探索 (Auto-Discovery)
# ==============================================================================

def auto_find_file(filename_patterns: List[str], desc: str) -> Optional[str]:
    search_dirs = [
        ".",
        "jaquad_splits",
        "/content",
        "/content/jaquad_splits",
        "/content/drive/MyDrive/5_大規模言語モデル2026/2",
        "/content/drive/MyDrive/5_大規模言語モデル2026/2/jaquad_splits",
        "/content/drive/MyDrive/generate_eval_data/Qwen-LoRA/data",
        "g:/マイドライブ/5_大規模言語モデル2026/2",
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


def auto_find_latest_checkpoint(search_dirs: Optional[List[str]] = None) -> Optional[str]:
    """過去の学習チェックポイントを探索し、最もステップ番号が大きいものを返す"""
    if search_dirs is None:
        search_dirs = [
            "/content/production_qag_model_1ep/checkpoints",
            "/content/drive/MyDrive/generate_eval_data/Qwen-LoRA/production_qag_model_1ep/checkpoints",
            "/content/production_qag_model/checkpoints",
            "/content/drive/MyDrive/generate_eval_data/Qwen-LoRA/production_qag_model/checkpoints",
            "production_qag_model_1ep/checkpoints",
            "production_qag_model/checkpoints",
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

def prepare_qag_datasets(
    train_file: str,
    val_file: str,
    tokenizer: AutoTokenizer,
    max_train_samples: Optional[int] = None,
    max_val_samples: Optional[int] = 1000,
    max_seq_length: int = 1024,
    train_target_only: bool = True,
) -> Tuple[Dataset, Dataset, Dataset]:
    print("\n[*] 本番 QAG データセットをロード中...")
    train_records = load_jsonl_records(train_file, max_train_samples)
    val_records = load_jsonl_records(val_file, max_val_samples)
    print(f"    - 訓練ファイル: {os.path.basename(train_file)}")
    print(f"    - 検証ファイル: {os.path.basename(val_file)}")
    print(f"    - 訓練Loss対象: {'応答部分のみ (-100マスク)' if train_target_only else '全トークン (Full Sequence)'}")
    print(f"    -> 有効訓練件数: {len(train_records):,} 件 | 有効検証件数: {len(val_records):,} 件")

    # 1. 訓練データセット (デフォルト: 応答部分のみ Loss / --train_full_sequence 指定時は全体 Loss)
    train_ids = []
    train_labels = []
    for r in train_records:
        title = r.get("article_title") or r.get("title", "")
        context = r.get("context") or r.get("text", "")
        evidence = r.get("evidence", "")
        question = r.get("question", "")
        answer = r.get("answer", "")
        if not (context and evidence and question and answer):
            continue

        user_msg = f"記事タイトル：{title}\n本文：{context}\n"
        asst_msg = json.dumps({
            "根拠文": evidence,
            "質問": question,
            "答え": answer,
        }, ensure_ascii=False)

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
            {"role": "assistant", "content": asst_msg},
        ]

        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
        tokens = tokenizer(text, truncation=True, max_length=max_seq_length, padding=False)
        ids = tokens["input_ids"]
        labels = list(ids)
        if train_target_only:
            prompt_msgs = [
                {"role": "system", "content": SYSTEM_PROMPT},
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

    # 2. 検証データセット (全体 Loss 版 ＆ 回答部分のみ Loss 版の 2 系統を同時構築)
    val_full_ids = []
    val_full_labels = []
    val_target_ids = []
    val_target_labels = []

    for r in val_records:
        title = r.get("article_title") or r.get("title", "")
        context = r.get("context") or r.get("text", "")
        evidence = r.get("evidence", "")
        question = r.get("question", "")
        answer = r.get("answer", "")
        if not (context and evidence and question and answer):
            continue

        user_msg = f"記事タイトル：{title}\n本文：{context}\n"
        asst_msg = json.dumps({
            "根拠文": evidence,
            "質問": question,
            "答え": answer,
        }, ensure_ascii=False)

        # プロンプト部分 (add_generation_prompt=True)
        prompt_msgs = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ]
        prompt_text = tokenizer.apply_chat_template(prompt_msgs, tokenize=False, add_generation_prompt=True)
        prompt_tokens = tokenizer(prompt_text, truncation=False, padding=False)["input_ids"]
        prompt_len = len(prompt_tokens)

        # フルメッセージ (プロンプト ＋ アシスタント出力)
        full_msgs = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
            {"role": "assistant", "content": asst_msg},
        ]
        full_text = tokenizer.apply_chat_template(full_msgs, tokenize=False, add_generation_prompt=False)
        tokens = tokenizer(full_text, truncation=True, max_length=max_seq_length, padding=False)
        ids = tokens["input_ids"]

        # A. 全体 Loss 用 (すべて計算対象)
        val_full_ids.append(ids)
        val_full_labels.append(list(ids))

        # B. 回答部分のみ Loss 用 (プロンプト部分は -100 でマスク、根拠文＋質問＋答え のみ計算対象)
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

def update_qag_loss_plot_and_csv(
    log_history: List[Dict[str, Any]],
    output_base_dir: str,
    best_step: Optional[Any] = None,
    best_target_loss: Optional[float] = None,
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

    # 2. プロット用データの抽出
    train_pts = [(e["step"], e["loss"]) for e in log_history if "loss" in e and "step" in e]
    val_full_pts = [(e["step"], e["eval_val_full_loss"]) for e in log_history if "eval_val_full_loss" in e and "step" in e]
    val_target_pts = [(e["step"], e["eval_val_target_loss"]) for e in log_history if "eval_val_target_loss" in e and "step" in e]

    if not train_pts and not val_target_pts:
        return None

    try:
        fig, ax1 = plt.subplots(figsize=(11, 6))

        if train_target_only:
            # 応答部分のみ学習時は Train Loss と Val Target Loss を同一左軸に揃えて過学習を直接比較
            if train_pts:
                tx, ty = zip(*train_pts)
                ax1.plot(tx, ty, label="Train Loss (QA Target Only)", color="royalblue", alpha=0.6, linewidth=1.5)
            if val_target_pts:
                vtx, vty = zip(*val_target_pts)
                ax1.plot(vtx, vty, label="Val Loss (QA Target Only) [Primary]", color="forestgreen", marker="s", linewidth=2.5, linestyle="-")
                if best_step is not None and best_target_loss is not None and best_target_loss < float("inf"):
                    step_str = str(best_step).split()[0]
                    if step_str.isdigit():
                        s_int = int(step_str)
                        if s_int in vtx:
                            ax1.scatter(
                                [s_int],
                                [best_target_loss],
                                color="gold",
                                s=220,
                                zorder=6,
                                edgecolors="black",
                                linewidth=1.5,
                                label=f"Best QA Target Loss (Step {s_int}: {best_target_loss:.4f})",
                            )
            ax1.set_xlabel("Training Steps", fontsize=12)
            ax1.set_ylabel("QA Target Loss (Rationale+Q+A Only)", color="forestgreen", fontsize=12, fontweight="bold")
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

            if val_target_pts:
                ax2 = ax1.twinx()
                vtx, vty = zip(*val_target_pts)
                ax2.plot(vtx, vty, label="Val Loss (QA Target Only) [Primary]", color="forestgreen", marker="s", linewidth=2.5, linestyle="-")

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
                                label=f"Best QA Target Loss (Step {s_int}: {best_target_loss:.4f})"
                            )
                ax2.set_ylabel("QA Target Loss (Rationale+Q+A Only)", color="forestgreen", fontsize=12, fontweight="bold")

                lines1, labels1 = ax1.get_legend_handles_labels()
                lines2, labels2 = ax2.get_legend_handles_labels()
                ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper right", fontsize=10)
            else:
                ax1.legend(loc="upper right", fontsize=10)

        step_label = f"Step {current_step}" if current_step else "Monitor"
        plt.title(f"Qwen3.5-0.8B Production QAG: Real-Time Loss Monitor ({step_label})", fontsize=14, fontweight="bold")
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
# リアルタイム監視＆早期終了コールバック (LiveQAGMonitorCallback)
# ==============================================================================

class LiveQAGMonitorCallback(TrainerCallback):
    """QAG学習中に評価が走るたびに損失曲線をリアルタイム描画し、停滞時は安全に早期終了するコールバック"""
    def __init__(
        self,
        output_base_dir: str,
        patience: int = 0,
        eval_metric: str = "eval_val_target_loss",
        total_steps: Optional[int] = None,
        train_target_only: bool = True,
    ):
        self.output_base_dir = output_base_dir
        self.patience = patience
        self.eval_metric = eval_metric
        self.total_steps = total_steps
        self.train_target_only = train_target_only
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

            # 早期停止判定 (patience > 0 の場合)
            if self.patience > 0 and self.patience_counter >= self.patience:
                control.should_training_stop = True
                print("\n" + "!" * 68)
                print(f" 🛑 【自動早期停止発動】 Val 回答部分のみ Loss が {self.patience} 回連続で改善しませんでした。")
                print(f"    過学習の進行を防ぐため、安全に学習を自動停止します。")
                print(f"    (最良ステップ: Step {self.best_step}, Loss {self.best_loss:.4f})")
                print("!" * 68)

        # リアルタイムでグラフ描画＆CSV保存
        update_qag_loss_plot_and_csv(
            log_history=state.log_history,
            output_base_dir=self.output_base_dir,
            best_step=self.best_step,
            best_target_loss=self.best_loss,
            show_in_notebook=True,
            current_step=current_step,
            train_target_only=self.train_target_only,
        )

        # コンソール進捗スコアボード表示
        steps_total_str = f" / {self.total_steps}" if self.total_steps else ""
        full_loss_str = f"{current_full_loss:.4f}" if current_full_loss is not None else "N/A"
        print("\n" + "=" * 68)
        print(f" 📊 【QAG リアルタイム監視スコアボード】 Step {current_step}{steps_total_str}")
        if current_target_loss is not None:
            print(f"    - 今回の Val 回答部分のみ Loss: {current_target_loss:.4f} 👑 (全体Val: {full_loss_str})")
        print(f"    - 全期間最良 回答部分のみ Loss: {self.best_loss:.4f} (Step {self.best_step})")
        print(f"    - 判定ステータス:               {status_msg}")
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

def train_production_qag_model(
    output_base_dir: str,
    train_ds: Dataset,
    val_ds_full: Dataset,
    val_ds_target: Dataset,
    tokenizer: AutoTokenizer,
    compute_dtype: torch.dtype,
    has_bf16: bool,
    epochs: int = 1,
    lr: float = 2e-4,
    eval_steps: int = 100,
    save_steps: int = 100,
    patience: int = 0,
    resume_from_checkpoint: Optional[str] = None,
    train_target_only: bool = True,
) -> Tuple[str, str, float, float]:
    print("\n" + "=" * 68)
    print(" 🚀 【QAG 本番モデル学習開始】 Qwen3.5-0.8B QA Generator 2軸検証")
    print(f"    訓練データ数:         {len(train_ds):,} 件 (本番全量規模)")
    print(f"    設定:                 r=16, alpha=32, lr={lr}, epochs={epochs} (All-Linear LoRA)")
    if resume_from_checkpoint:
        print(f"    再開元チェックポイント: {resume_from_checkpoint}")
    print(f"    監視・更新頻度:       {eval_steps} ステップごと (リアルタイム2軸曲線描画！)")
    print(f"    判定基準メトリクス:   【Val 回答部分のみ Loss (根拠文+質問+答え)】 👑")
    print("=" * 68)

    checkpoints_dir = os.path.join(output_base_dir, "checkpoints")
    os.makedirs(checkpoints_dir, exist_ok=True)

    # 1. モデルロード ＆ LoRA 構築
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
    print("[*] LoRA パラメータ構成:")
    model.print_trainable_parameters()

    # 2. 訓練引数設定 (完走実績のある絶対安定設定: バッチ8, 勾配蓄積2 = 実効16)
    total_planned_steps = epochs * (len(train_ds) // 16)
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
        save_total_limit=10,
        metric_for_best_model="eval_val_target_loss",  # 根拠文+質問+答え の Loss が最小の瞬間を自動選定！
        greater_is_better=False,
        load_best_model_at_end=False,
        fp16=(not has_bf16),
        bf16=has_bf16,
        report_to="none",
        gradient_checkpointing=False,
    )

    # 3. リアルタイム監視コールバック登録
    monitor_callback = LiveQAGMonitorCallback(
        output_base_dir=output_base_dir,
        patience=patience,
        eval_metric="eval_val_target_loss",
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
            "val_target": val_ds_target,
        },
        data_collator=data_collator,
        callbacks=[monitor_callback],
    )

    # 4. 学習実行 (手動停止の完全セーフガード対応！)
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
        print("\n" + "!" * 68)
        print(" 🛑 【手動停止を検知】 ユーザーにより学習が安全に中断されました！")
        print("    これまでに記録・保存された最良チェックポイントを自動特定し、")
        print("    安全にマージ処理と未知記事評価へ進みます...")
        print("!" * 68)
    elapsed = time.time() - t0

    # 5. ログ履歴から最良チェックポイントを特定 (判定基準: 回答部分のみ Loss 👑)
    step_val_full_losses = {}
    step_val_target_losses = {}
    for entry in trainer.state.log_history:
        st = entry.get("step")
        if st is not None:
            if "eval_val_full_loss" in entry:
                step_val_full_losses[st] = entry["eval_val_full_loss"]
            if "eval_val_target_loss" in entry:
                step_val_target_losses[st] = entry["eval_val_target_loss"]

    print("\n" + "-" * 68)
    status_label = "学習中断" if interrupted else "学習終了"
    print(f"[*] {status_label} (所要時間: {elapsed/60:.1f} 分)")

    best_step = None
    best_target_loss = float("inf")
    best_full_loss = 0.0
    best_checkpoint_path = None

    if step_val_target_losses:
        best_step = min(step_val_target_losses, key=step_val_target_losses.get)
        best_target_loss = step_val_target_losses[best_step]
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

    best_lora_dir = os.path.join(output_base_dir, "best_lora_model")
    if best_checkpoint_path and os.path.exists(best_checkpoint_path):
        os.makedirs(best_lora_dir, exist_ok=True)
        shutil.copytree(best_checkpoint_path, best_lora_dir, dirs_exist_ok=True)
        merge_source_path = best_checkpoint_path
    else:
        trainer.model.save_pretrained(best_lora_dir)
        merge_source_path = best_lora_dir
    tokenizer.save_pretrained(best_lora_dir)

    print(f"\n🏆 【自動選定】 最良ステップ: Step {best_step} ({merge_source_path})")
    print(f"    - Val 回答部分のみ Loss (判定基準): {best_target_loss:.4f} 👑")
    print(f"    - Val 全体 Loss:                    {best_full_loss:.4f}")
    print("-" * 68)

    # 最終グラフ＆CSV更新
    update_qag_loss_plot_and_csv(
        log_history=trainer.state.log_history,
        output_base_dir=output_base_dir,
        best_step=best_step,
        best_target_loss=best_target_loss,
        show_in_notebook=True,
        current_step=best_step if isinstance(best_step, int) else None,
        train_target_only=train_target_only,
    )

    # 6. ベースモデルへ完全マージ
    merged_dir = os.path.join(output_base_dir, "production_merged_model")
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

    return merged_dir, str(best_step), float(best_target_loss), float(best_full_loss)


# ==============================================================================
# 未知記事テストデータ（300件）に対する自動推論 ＆ 2層検証
# ==============================================================================

def evaluate_production_model(
    merged_dir: str,
    test_file: str,
    output_base_dir: str,
    max_test_samples: int = 300,
) -> Dict[str, Any]:
    print(f"\n" + "=" * 68)
    print(f" 🧪 【本番QAGモデル 未知記事検証】 テストデータ ({max_test_samples} 件) で推論評価中...")
    print(f"=" * 68)

    from vllm import LLM, SamplingParams
    try:
        from vllm.sampling_params import GuidedDecodingParams
    except ImportError:
        GuidedDecodingParams = None

    records = load_jsonl_records(test_file, max_test_samples)
    print(f"    -> ロード件数: {len(records)} 件 (完全未知のWikipedia記事)")

    llm = LLM(
        model=merged_dir,
        trust_remote_code=True,
        gpu_memory_utilization=0.85,
        max_model_len=1024,
    )

    json_regex = (
        r'\{\s*"根拠文"\s*:\s*"[^"\\\n\r\t]+"\s*,'
        r'\s*"質問"\s*:\s*"[^"\\\n\r\t]+"\s*,'
        r'\s*"答え"\s*:\s*"[^"\\\n\r\t]+"\s*\}'
    )

    if GuidedDecodingParams is not None:
        try:
            guided_arg = GuidedDecodingParams(regex=json_regex)
        except Exception:
            guided_arg = {"regex": json_regex}
    else:
        guided_arg = {"regex": json_regex}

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

    conversations = []
    for r in records:
        title = r.get("article_title") or r.get("title", "")
        text = r.get("context") or r.get("text", "")
        usr_msg = f"記事タイトル：{title}\n本文：{context}\n" if 'context' in locals() else f"記事タイトル：{title}\n本文：{text}\n"
        conv = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": usr_msg},
        ]
        conversations.append(conv)

    t0 = time.time()
    outputs = llm.chat(conversations, sampling_params=sampling_params, use_tqdm=False)
    elapsed = time.time() - t0

    total = len(outputs)
    l1_pass = 0
    l2_pass = 0
    final_pass = 0
    question_is_query_count = 0

    detailed_records = []
    for r, out in zip(records, outputs):
        title = r.get("article_title") or r.get("title", "")
        text_chunk = r.get("context") or r.get("text", "")
        gen_text = out.outputs[0].text.strip()
        mean_logp = out.outputs[0].cumulative_logprob / max(len(out.outputs[0].token_ids), 1)

        ev, q, ans = "", "", ""
        parse_ok = False
        l1_reason = "OK"

        try:
            parsed = json.loads(gen_text)
            ev = parsed.get("根拠文", "").strip()
            q = parsed.get("質問", "").strip()
            ans = parsed.get("答え", "").strip()
            parse_ok = bool(ev and q and ans)
            if not parse_ok:
                l1_reason = "EMPTY_JSON_FIELDS"
        except Exception as e:
            l1_reason = f"JSON_PARSE_ERROR: {e}"

        is_query = False
        if parse_ok:
            is_query = q.endswith(("?", "？")) or any(k in q for k in ["何", "誰", "いつ", "どこ", "どう", "なぜ", "どの"])
            if is_query:
                question_is_query_count += 1
            else:
                l1_reason = "NOT_A_QUESTION"

        pass_l1 = False
        if parse_ok and is_query:
            if ev not in text_chunk:
                l1_reason = "EVIDENCE_MODIFIED"
            elif ans not in ev:
                l1_reason = "ANSWER_NOT_IN_EVIDENCE"
            elif ans in q:
                l1_reason = "ANSWER_LEAK_IN_QUESTION"
            else:
                pass_l1 = True
                l1_pass += 1

        pass_l2 = False
        l2_reason = "NOT_EVALUATED" if not pass_l1 else "OK"
        if pass_l1:
            pass_l2 = bool(mean_logp >= -0.35)
            if pass_l2:
                l2_pass += 1
                final_pass += 1
            else:
                l2_reason = f"LOW_CONFIDENCE (mean_logprob={mean_logp:.3f})"

        detailed_records.append({
            "chunk_id": r.get("id") or r.get("chunk_id", ""),
            "title": title,
            "evidence": ev,
            "question": q,
            "answer": ans,
            "mean_logprob": round(float(mean_logp), 4),
            "is_query": is_query,
            "layer1_pass": pass_l1,
            "layer1_reason": l1_reason,
            "layer2_pass": pass_l2,
            "layer2_reason": l2_reason,
            "status": "PASS" if (pass_l1 and pass_l2) else ("FAIL_LAYER2" if pass_l1 else "FAIL_LAYER1"),
            "raw_generated_text": gen_text,
        })

    del llm
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    metrics = {
        "total_test": total,
        "infer_time_sec": round(elapsed, 2),
        "throughput": round(total / max(elapsed, 0.001), 1),
        "query_validity_rate": round(question_is_query_count / max(total, 1) * 100, 1),
        "l1_pass_rate": round(l1_pass / max(total, 1) * 100, 1),
        "final_pass_rate": round(final_pass / max(total, 1) * 100, 1),
        "passed_count": final_pass,
    }

    detail_path = os.path.join(output_base_dir, "production_test_details.jsonl")
    with open(detail_path, "w", encoding="utf-8") as f:
        for rec in detailed_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(f"\n📊 【本番 QAG モデル 検証結果】")
    print(f"    -> 疑問文成立率:   {metrics['query_validity_rate']}%")
    print(f"    -> 第1層合格率:     {metrics['l1_pass_rate']}%")
    print(f"    -> 👑 最終合格率:  {metrics['final_pass_rate']}% ({final_pass}/{total} 件)")
    print(f"    -> 詳細ログ保存:   {detail_path}")

    return metrics


# ==============================================================================
# メイン処理
# ==============================================================================

def main():
    parser = argparse.ArgumentParser(description="Train Full Production QAG Model with 2-Axis Loss")
    parser.add_argument("--train_file", type=str, default=None)
    parser.add_argument("--val_file", type=str, default=None)
    parser.add_argument("--test_file", type=str, default=None)
    parser.add_argument("--output_dir", type=str, default="production_qag_model_1ep", help="出力ディレクトリ")
    parser.add_argument("--epochs", type=int, default=1, help="目標総エポック数 (デフォルト: 1)")
    parser.add_argument("--lr", type=float, default=2e-4, help="学習率 (デフォルト: 2e-4)")
    parser.add_argument("--eval_steps", type=int, default=100, help="検証およびリアルタイム可視化の頻度ステップ (デフォルト: 100)")
    parser.add_argument("--save_steps", type=int, default=100, help="チェックポイント保存頻度ステップ (デフォルト: 100)")
    parser.add_argument("--patience", type=int, default=0, help="早期停止の猶予評価回数 (デフォルト: 0 = 1エポック完走)")
    parser.add_argument("--resume", action="store_true", help="最新チェックポイントから自動再開")
    parser.add_argument("--resume_from_checkpoint", type=str, default=None, help="再開チェックポイントパス")
    parser.add_argument("--train_full_sequence", action="store_true", help="訓練時もプロンプトを含めて全トークンでLoss計算（デフォルトは応答部分のみ）")
    args = parser.parse_args()

    # 再開チェックポイントの決定
    resume_checkpoint = None
    if args.resume or (args.resume_from_checkpoint and args.resume_from_checkpoint.lower() == "auto"):
        resume_checkpoint = auto_find_latest_checkpoint()
    elif args.resume_from_checkpoint:
        resume_checkpoint = args.resume_from_checkpoint
        if not os.path.exists(resume_checkpoint):
            print(f"⚠️ 指定されたパスが存在しません: {resume_checkpoint}。自動探索を試みます...")
            resume_checkpoint = auto_find_latest_checkpoint()

    print("=================================================================")
    print(" 🌟 Qwen3.5-0.8B 本番用 QAG (出題者) 2軸損失検証パイプライン")
    print(f"    目標エポック数:     {args.epochs} ep (約{args.epochs * 1780:,}ステップ)")
    if resume_checkpoint:
        print(f"    継続学習 (Resume):   🔄 有効 ({resume_checkpoint} から再開)")
    else:
        print(f"    継続学習 (Resume):   🆕 新規開始 (1エポック全量学習)")
    print(f"    出力先ディレクトリ: {args.output_dir}")
    print(f"    検証・可視化頻度:   {args.eval_steps} ステップごと (リアルタイム2軸グラフ更新)")
    print(f"    判定基準メトリクス: 【Val 回答部分のみ Loss (根拠文+質問+答え)】 👑")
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

    test_file = args.test_file or auto_find_file(
        ["jaquad_test.jsonl"],
        "テストデータセット (未知記事)"
    )
    if not test_file:
        raise FileNotFoundError("テストデータセット (jaquad_test.jsonl) が見つかりませんでした。")

    os.makedirs(args.output_dir, exist_ok=True)

    has_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    compute_dtype = torch.bfloat16 if has_bf16 else torch.float16

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID, revision=BASE_REVISION, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # 1. データセット準備 (Train / Val全体 / Val回答部分のみ)
    train_ds, val_ds_full, val_ds_target = prepare_qag_datasets(
        train_file, val_file, tokenizer, train_target_only=not args.train_full_sequence
    )
    train_samples_count = len(train_ds)

    # 2. 本番学習 ＆ マージ（回答部分のみLossでベスト自動判定）
    merged_dir, best_step, best_target_loss, best_full_loss = train_production_qag_model(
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
        train_target_only=not args.train_full_sequence,
    )

    # 3. 未知記事テストデータ（300件）に対する推論評価
    test_metrics = evaluate_production_model(
        merged_dir=merged_dir,
        test_file=test_file,
        output_base_dir=args.output_dir,
        max_test_samples=300,
    )

    # 4. 総合結果サマリー保存
    summary = {
        "model_name": "Qwen3.5-0.8B-QAG-Full-Production-1ep",
        "training_data": train_file,
        "train_samples": train_samples_count,
        "selected_best_checkpoint": str(best_step),
        "best_val_target_loss": round(float(best_target_loss), 4),
        "best_val_full_loss": round(float(best_full_loss), 4),
        "merged_model_path": merged_dir,
        "benchmark_comparison": {
            "3000件探索時_Case2_PASS率": 81.3,
            "2エポック探索時_Step800_PASS率": 88.7,
            "本番Full1エポック_最終PASS率": test_metrics["final_pass_rate"],
            "疑問文成立率": test_metrics["query_validity_rate"],
            "第1層合格率": test_metrics["l1_pass_rate"],
        },
        "evaluation_metrics": test_metrics,
    }

    summary_file = os.path.join(args.output_dir, "production_model_summary.json")
    with open(summary_file, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 65)
    print(f" 🎉 QAG 本番モデルの全自動パイプラインが完了しました！")
    print(f"    - マージ済み本番モデル:       {merged_dir}")
    print(f"    - 最良 Val 回答部分のみ Loss: {best_target_loss:.4f} (Step {best_step})")
    print(f"    - 最終合格率 (PASS率):        {test_metrics['final_pass_rate']}% (2ep時: 88.7%)")
    print(f"    - 要約ファイル:               {summary_file}")
    print("=" * 65)

    # Google Drive への自動バックアップ
    folder_name = os.path.basename(os.path.abspath(args.output_dir))
    drive_backup_dir = f"/content/drive/MyDrive/generate_eval_data/Qwen-LoRA/{folder_name}"
    if os.path.exists("/content/drive/MyDrive/generate_eval_data/Qwen-LoRA"):
        print(f"\n[*] Google Drive へ結果をバックアップ中: {drive_backup_dir} ...")
        try:
            shutil.copytree(args.output_dir, drive_backup_dir, dirs_exist_ok=True)
            print(f"✅ Google Drive へのバックアップ完了！")
        except Exception as ex:
            print(f"⚠️ バックアップスキップ: {ex}")


if __name__ == "__main__":
    main()
