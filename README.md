# LLM講座2 2026 最終課題ソリューション（2-Pass Multi-Hop Japanese RAG）

日本語 Wikipedia（約 49,000 記事 / 100 万チャンク）を対象としたクローズド環境・小型モデル（`Qwen3.5-0.8B` ベース）による 2-Pass Multi-Hop RAG 実装一式です。  
**Public Leaderboard 最高スコア：`0.84385`**（`254.0 / 301` 問、Tesla T4 推論実測 `102.67 分 / 180 分制限`）を達成した最終提出構成の **検索・推論コード（提出ノートブック）**、**学習用コード一式**、および **技術報告書** を収録しています。

---

## リポジトリ構成

```text
llm-course-final-2026-solution/
├── inference/
│   ├── rag_baseline_phase16_soup_70_15b_30_ltr_v4_hf.ipynb   # ★ 最終提出ノートブック（LB 0.84385・出力消去済）
│   └── upload_step13_ltr_v4_hf.py                            #    提出ノートブック生成・HFアセット登録スクリプト
├── training/
│   ├── data_synthesis/                                       # Phase 1：非リーク QA データ合成・往復逆検証一式
│   └── pipeline/                                             # Reranker / Q2 / Pair-CE / LTR v4 / Answerer 学習一式
├── reports/
│   ├── 00_FINAL_PRESENTATION_REPORT.md                       # 統合技術報告書（全体総括・数値・数理仕様）
│   └── 01..09_*.md                                           # フェーズ別詳細レポート ＆ 想定問答集 200 選
├── requirements.txt
└── README.md
```

---

## 1. 提出時の検索・推論コード（Public LB `0.84385`）

* **提出ノートブック**：[`inference/rag_baseline_phase16_soup_70_15b_30_ltr_v4_hf.ipynb`](./inference/rag_baseline_phase16_soup_70_15b_30_ltr_v4_hf.ipynb)
  * 運営配布のベースラインノートブックに対し、許可された検索・推論設定エリア（`[step5.1 pipeline]` 検索パイプライン、プロンプト関数 `answer_prompt`、生成設定 `presence_penalty=0.0`, `max_new_tokens=128`, `temperature=0.0`）のみを差し替えた提出コードです（編集禁止セル `[step7.2]` / `[step8.1]` は標準のまま無改変・自動検証済み）。
  * ノートブック生成元ロジックは [`inference/upload_step13_ltr_v4_hf.py`](./inference/upload_step13_ltr_v4_hf.py) に含まれます。

### パイプライン全体像
1. **Pass-1 検索 ＆ リランク**：`BM25 (2.2)` + `BGE-M3 Dense (1.3)` + `Ruri-v3 Dense (1.0)` の 3-way Weighted RRF（上位 100 件）に対し、ファインチューン済み Cross-Encoder 2 者（`FT-Ruri` + `Full FT-BGE`）で再採点（`0.55 * z(Ruri) + 0.45 * z(BGE)`）。
2. **Pass-2 クエリ生成（`Q2 v2 Soup`）**：Pass-1 上位 4 件（1 記事上限 2 チャンク）から不足情報を補う検索クエリ `Q2_a`（十分なら `NONE`）を生成。必要な問いに限り、最上位記事を除外した別仮説 `Branch-B (Q2_b)` および新出記事に基づく `Cond Hop-3 (Q3)` を条件付き実行（各 80 件 RRF＋リランク、ラウンドロビン統合上限 140 件）。
3. **文脈選定（`Pair-Primary-CE` ＋ `LTR_v4_KNIT_Slot33`）**：最大 240 件の候補プールから順序付きペア識別器（上位 24 ペア × 逆順 16 ペア）および 2 段階ランカー（ノード 57 次元 ＋ ペア 24 次元）で 1-hop 時 5 件／2-hop 時 7 件を選定。
4. **回答 ＆ 根拠特定（`Soup_16_70_15B_30`）**：`Query-Sandwich` 形式（資料の前後を質問文で挟むプロンプト）で入力し、JSON `{"answer": ..., "chunk_id": ...}` を生成。

---

## 2. 公開 Hugging Face モデル（`LB 0.84385` 構成）

| 役割 | Hugging Face リポジトリ | 最終提出ノートブック参照リビジョン |
| :--- | :--- | :--- |
| **Answerer (`Soup_16_70_15B_30`)** | [`haruaki-lab/qwen3.5-0.8b-rag-answerer`](https://huggingface.co/haruaki-lab/qwen3.5-0.8b-rag-answerer) | `2c2b132222a33b5a5c8cdb9a29323830bcf292ae` *(現 `main` と同一重み)* |
| **Q2 生成器 ＆ Retrieval v4 資産** | [`haruaki-lab/qwen3.5-0.8b-rag-q2-generator`](https://huggingface.co/haruaki-lab/qwen3.5-0.8b-rag-q2-generator) | ルート `183099297f3c5067c931ca77b379268d9c9645b3` / `v4_assets`: `8d3d71bb804a523a19bdb717c1028d76e815deab` |
| **Reranker ① (`FT-Ruri`)** | [`haruaki-lab/ruri-v3-reranker-310m-for-multihop`](https://huggingface.co/haruaki-lab/ruri-v3-reranker-310m-for-multihop) | `d2952349d95abc5d880009d0a3a01bd54905e768` |
| **Reranker ② (`Full FT-BGE`)** | [`haruaki-lab/bge-reranker-v2-m3-for-multihop`](https://huggingface.co/haruaki-lab/bge-reranker-v2-m3-for-multihop) | `2a9ce21a...` |

---

## 3. 学習用コード一覧（最高スコア構成の再構築手順）

### (A) データ合成 ＆ 非リーク分割（[`training/data_synthesis/`](./training/data_synthesis/)）
1. `Phase1a`〜`Phase1g`：`JaQuAD + JSQuAD` から QAG（質問生成）・Answerer（逆検証用）・Q2 生成器を学習（`Qwen/Qwen3.5-0.8B` 起点）。
2. `Phase1h`〜`Phase1i`：Wikipedia コーパス上で 1-hop / Multi-hop / Comparison QA を合成し、往復一致検証（`F1 >= 0.80 or EM`, `logp >= -0.40`）＋ Perplexity フィルタ（`p95 = 264.93`）＋評価記事重複完全除外（`Title Overlap = 0`）を適用して `199,731` 件の訓練プールを構築。

### (B) 検索・リランカー・LTR 学習（[`training/pipeline/`](./training/pipeline/)）
| コンポーネント | 実行スクリプト | 主な内容 |
| :--- | :--- | :--- |
| **Ruri Reranker (`FT-Ruri`)** | `prepare_p2_reranker_data.py` → `train_p2_reranker.py` | 2 者教師＋偽陰性 `174,393` ペア除去（`49,876` 群）、`InfoNCE + 0.5*MarginMSE` |
| **BGE Reranker (`Full FT-BGE`)** | `step13_1_train_full_bge_reranker.py` | 全量 `49,876` 群フル FT（`val_top1: 0.635 → 0.735`） |
| **Q2 v2 Soup (`Step 7`)** | `prepare_q2_v2_step7.py` → `train_q2_v2_sft_step7.py` → `train_q2_v2_grpo_step7.py` | SFT `17,275` 件 → 検索改善報酬 GRPO → 70:30 Soup（1-hop `NONE` 精度 `96.5%`） |
| **Pair-Primary-CE (`Step 13.2`)** | `step13_2_train_full_pair_primary_ce.py` | `FT-Ruri` 起点で `32,290` 群の順序付きペア識別学習（`val_top1: 0.3733 → 0.6700`） |
| **LTR v4 (`Step 13.3〜13.4`)** | `step13_3_extract_c3_features.py` → `step13_4_train_ltr_v4.py` | 3 分岐 C3 特徴量抽出（ノード 57 次元＋ペア 24 次元）＆ `LTR_v4_KNIT_Slot33` 学習 |

### (C) Answerer 学習 ＆ 70:30 WiSE-FT Soup（[`training/pipeline/`](./training/pipeline/)）
| コンポーネント | 実行スクリプト | 主な内容 |
| :--- | :--- | :--- |
| **軌道① SFT (`FooterFull_Seed42`)** | `step14_train_full_footer_answerer.py` | `Qwen/Qwen3.5-0.8B` から `50,098` 件 Query-Sandwich 全文脈 SFT（LB `0.80897`） |
| **軌道② 圧縮文脈 SFT ＋ GRPO (`Step15B`)** | `step15_1_prep_full50k_lplus.py` → `step15_2_train_fresh_lplus_50k.py` → `step15b_grpo_fresh50k.py` | 圧縮文脈＋`15.2%` 全文脈リプレイ `50,098` 件 SFT → 段階報酬 GRPO |
| **軌道① GRPO ＋ 最終 70:30 Soup (`Step16`)** | `step16_2_train_fullctx_grpo.py` | `FooterFull` 起点で `Pass@6` 境界選別＋全文脈 Mean-Centered GRPO → **`Step16 (70%) × Step15B (30%)` 純線形統合（LB `0.84385`）** |

> **※ パス設定について**：各学習スクリプトは Google Colab 環境のドライブパス（`/content/drive/MyDrive/...`）をデフォルト引数として持つため、別環境で再実行する場合は `--train_pool` や `--out_dir` 等の CLI 引数を指定してください。また、学習時のインポート依存を解決するため、関連ヘルパーモジュール一式を `training/pipeline/` に同梱しています。

---

## 4. 技術報告書・検証資料（[`reports/`](./reports/)）

開発全フェーズの実験記録・失敗要因分析・数理仕様・想定問答 200 選は [`reports/00_FINAL_PRESENTATION_REPORT.md`](./reports/00_FINAL_PRESENTATION_REPORT.md) から参照できます。

---

## ライセンス ＆ データ出典

* **本リポジトリのソースコード ＆ `Qwen3.5-0.8B` / `Ruri-v3` 派生モデル**：Apache-2.0
* **`BAAI/bge-reranker-v2-m3` 派生モデル**：MIT License
* **使用データセット規約**：
  * `bumbuboon/llm-course-final-2026`（CC BY-SA 4.0）
  * `JaQuAD`（CC BY-SA 3.0） / `JSQuAD`（`yahoojapan/JGLUE`, CC BY-SA 4.0）
  * `JEMHopQA`（CC BY-SA 4.0；合成マルチホップ文書の Perplexity 閾値較正 `p95 = 264.93` にのみ使用し、Answerer 学習データへは未投入）
