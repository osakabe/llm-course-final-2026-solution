# 日本語 2-Pass Multi-Hop RAG 開発・最適化 全体統合報告書（Final Technical & Closure Report）

* **研究・開発期間**: 2026-11-18 〜 2026-11-29（Phase 0 〜 Phase 7 Final Closure / Step 20a）
* **最終確定ベストスコア (Public LB, $N=301$)**: **`0.84385`**（`254.0 / 301` 問、二項標準誤差 $\pm 2.09\%$・$95\%\text{CI}\,[0.8028,\,0.8849]$）
  * 本番初提出 `Phase 5`（`0.70930`）比 **`+13.46pt`**、同一評価系における未学習 `Qwen3.5-0.8B`（ローカル E2E `0.2692`）比 **`+54.74pt`**（ローカル `dual_joint = 0.8166–0.8168`）
* **最終確定構成**: `Soup_16_70_15B_30`（HF `main`: `a4475557...` ＝ `2c2b1322...`） ＋ `LTR_v4_KNIT_Slot33` ＋ `FT-Ruri` ＋ `Full FT-BGE` ＋ `Pair-Primary-CE` ＋ `Q2 v2 Soup`（Tesla T4 全 301 問推論実測 **`102.67 分 / 180 分制限`**）
* **エビデンス区分表記**: 本文書では検証水準を `[本番LB実証済]`（301 問テスト実測）、`[ローカル統制実証済]`（1,650 問リークゼロ評価実測）、`[設計・仮説]`（工学的設計根拠・推測）として厳密に区別します。

> **各フェーズ詳細章 & 補足資料**:
> 1. [第 01 章：Phase 0〜1 学習データ合成と非リーク基盤](./01_Phase0_to_1_Data_Synthesis.md)
> 2. [第 02 章：Phase 2〜6 2-Pass RAG と初期 LB 確立 (`0.70930 → 0.73256`)](./02_Phase2_to_6_TwoPass_RAG_Baseline.md)
> 3. [第 03 章：Phase 7 Step 0〜11 二軸評価・LTR v3・Answerer 連続進化 (`0.73256 → 0.79900`)](./03_Phase7_Step6_to_11_DualAxis_LTRv3_Answerer.md)
> 4. [第 04 章：Phase 7 Step 12〜13 Pilot 検証・FT-BGE・Pair-Primary-CE・LTR v4 の確立](./04_Phase7_Step12_to_13_Reranker_C3_LTRv4.md)
> 5. [第 05 章：Phase 7 Step 14〜16 Footer Sandwich・`L_plus` 廃棄・LB `0.84385` 到達](./05_Phase7_Step14_to_16_FullCtx_Soup_Breakthrough.md)
> 6. [第 06 章：Phase 7 Step 17〜18.5 設計（`LTR_v5` 境界検証と Step 18 軌道解析）](./06_Phase7_Step17_to_18_5_Boundary_and_Next.md)
> 7. [第 07 章：Phase 7 Step 18.5〜20a 境界検証・`DO-Merge` ＆括弧ドリフト解剖・最終確定](./07_Phase7_Step18_5_to_20a_Final_Closure.md)
> 8. [想定問答集 100 選（初学者向け基礎〜研究深掘り＆更問対策）](./08_FAQ_100_Questions_and_Followups.md)
> 9. [専門家・大学院修士向け 技術問答集 100 選（方法論・数理・統計・実装・転用性）](./09_Expert_Graduate_QA_100.md)

---

## 1. 問題定義・評価指標・統計的信頼性設計

### 1.1 タスク設定と制約条件
約 **100 万チャンク（1,003,139 チャンク / 49,043 記事）** の日本語 Wikipedia コーパスから根拠を検索し、`Qwen/Qwen3.5-0.8B`（`2fc06364...`, `bfloat16`）を用いて短スパン回答文字列と一次根拠 `chunk_id` を JSON 出力するマルチホップ RAG タスクです。外部大型商用 LLM の利用は合成・推論ともに禁止され、提出推論は **Google Colab Tesla T4（16GB VRAM）1 枚・制限時間 180 分以内** で 301 問を完走する制約下で最適化を行いました。

### 1.2 評価指標の数式定義と `normalize_ja_answer` の盲点
各問題 $i \in \{1,\dots,N_s\}$（軸 $s \in \{A, B\}$）の予測 $(\hat{a}_i, \hat{c}_i)$ と正解 $(a_i, c_i^{\mathrm{prim}})$ に対し、文字列完全一致 $\mathrm{EM}_i$ と一次根拠完全一致 $\mathrm{CID}_i$ の軸別スコア $\mathrm{Score}_{\mathrm{joint}}^{(s)}$ を算出し、**Axis A（450 問）と Axis B（1,200 問）の 50:50 マクロ平均**として `dual_joint` を定義しています（`summarize_dual_metrics`, `pilot_step12a_zero_train_prompt_and_slot.py#L266-L272`）：

$$\mathrm{EM}_i = \mathbb{I}\!\left[\mathrm{norm}(\hat{a}_i) = \mathrm{norm}(a_i)\right], \qquad \mathrm{CID}_i = \mathbb{I}\!\left[\hat{c}_i = c_i^{\mathrm{prim}}\right]$$

$$\mathrm{Score}_{\mathrm{joint}}^{(s)} = \frac{1}{2}\left(\frac{1}{N_s}\sum_{i\in s}\mathrm{EM}_i + \frac{1}{N_s}\sum_{i\in s}\mathrm{CID}_i\right), \qquad \mathrm{dual\_joint} = \frac{1}{2}\left(\mathrm{Score}_{\mathrm{joint}}^{(A)} + \mathrm{Score}_{\mathrm{joint}}^{(B)}\right) = \frac{\mathrm{EM}_A + \mathrm{CID}_A + \mathrm{EM}_B + \mathrm{CID}_B}{4}$$

*(注：第 5.1 節の `Soup_16_70_15B_30` では $\mathrm{Score}_{\mathrm{joint}}^{(A)} = \frac{0.8200+0.8889}{2} = 0.8545$、$\mathrm{Score}_{\mathrm{joint}}^{(B)} = \frac{0.8000+0.7575}{2} = 0.7788$ より、マクロ平均 $\mathrm{dual\_joint} = \mathbf{0.8166}$ となり完全一致します。一方、全 1,650 問プールでのマイクロ単純平均では Axis B 比率 72.7% が強く効き `0.7997` となります)*

**ローカル評価関数 `normalize_ja_answer`（`prepare_answerer_v3_step8.py#L83-L89`）の厳密実装**：
```python
t = unicodedata.normalize("NFKC", str(s)).strip().lower()
t = re.sub(r"[\s\u3000]+", "", t)
t = re.sub(r"[。、．，,\.！？!?\(\)（）「」『』\[\]【】\"'`]+", "", t)
```
> [!WARNING]
> **終盤で判明した評価関数の構造的盲点**:
> 上記第 3 行の正規表現が **`「」『』（）【】`** をすべて剥がしていたため、ローカル OOF 評価では `「〇〇」` と `〇〇` が同一視されました。一方本番評価では外側括弧の過剰付与（+2 文字）が EM 減点となり、これが Step 19c でのローカル↑・本番↓（真因 ②）を生む決定的な盲点となりました。

### 1.3 デュアル評価軸（1,650 問）・統計的信頼性（95% CI / McNemar 検定）・相関分析
Phase 6 での合成評価 1 軸過適合（`0.70266`）を受け、Phase 7 から人間作成の自然 QA（**Axis A**: `JaQuAD 150 + JSQuAD 300 = 450` 問）と合成マルチホップ/1-hop（**Axis B**: `1,200` 問：`single_hop 400`, `bridge_normal 160`, `bridge_relational 40`, `bridge_strict 200`, `comparison_cross_date 200`, `comparison_same_pred 200`）の **二軸 1,650 問**（記事タイトル重複＝0）をローカル審査基準に設定しました。

* **小標本（$N=301$）の二項標準誤差と対応のある有意差検証（McNemar 検定）**:
  * Public LB は $N=301$ 問であり、$p=0.84385$ における単群の標準誤差は $\mathrm{SE}=\sqrt{p(1-p)/N}=\pm 2.09\%$、**95% 信頼区間は $[0.8028,\,0.8849]$（$\pm 4.10\%$）** です。
  * 同一問題セット上の **対応のある検定（McNemar 正確二項検定）** をローカル 1,650 問における `Step 16 (Soup_16_70_15B_30)` vs `Step 14 (FooterFull)` の勝敗フリップ数に適用すると、**Axis B EM（`+31 / -10`, $p = 1.45\times 10^{-3}$）・Axis B CID（`+39 / -14`, $p = 8.02\times 10^{-4}$）・Axis A EM（`+13 / -1`, $p = 1.83\times 10^{-3}$）** いずれも $p < 0.002$ で高度に統計的有意です（一方 Axis A CID `+8 / -4` は $p=0.388$）。また本番 301 問でも `Step 19b` は `21` 問差分、`Step 19c` は `20` 問差分（+2 文字括弧ずれ 6/6）の明確な偏りにより劣化しました。
* **ローカル `dual_joint` と本番 LB の相関（母集団別・全 8 ペア完全開示：Step 10〜19c）**：
  読者が検算できるよう、1,650 問評価（各提出と同一モード・同一構成下）と本番 LB の対応 **8 ペア** を明示します：
  `Step 10 (0.7933, 0.79900)`, `Step 14 (0.7984, 0.80897)`, `Step 14F [L_plus fix] (0.8096, 0.79236)`, `Step 16.1 (0.8095, 0.82558)`, `Step 16 (0.8166, 0.84385)`, `Step 17 (0.8195, 0.81561)`, `Step 19b (0.8193, 0.83223)`, `Step 19c (0.8208, 0.82558)`。
  * **提出済み全 8 ラン**（検索改変・`L_plus`・`DO-Merge` 含む全数）：Pearson $r = \mathbf{0.6341}$, Spearman $\rho = \mathbf{0.4910}$
  * **検索 `LTR_v4_KNIT_Slot33` 固定の 6 ラン**（`Step 14, 14F [L_plus], 16.1, 16, 19b, 19c`）：$r = \mathbf{0.5896}$, $\rho = \mathbf{0.4928}$（`fullctx` 固定 5 ランでは $r = \mathbf{0.7533}$, $\rho = \mathbf{0.4617}$）
  * **`fullctx` 正常系 4 ラン**（`L_plus`・`LTR_v5`・`DO-Merge` 等を除外した `Step 10, 14, 16.1, 16`）：$r = \mathbf{0.9937}$, $\rho = \mathbf{1.0000}$
  この差が示す通り、単一ベンチマーク上の順位相関は検索条件・正規化条件が崩れると一気に低下するため、OOF ゲートと構造検査の併用が不可欠でした。

### 1.4 合否・検索動作の仮想例（評価データ非開示方針に準拠した架空 Wikipedia 記述例）
評価データ保護・非開示方針（生テキストのログ出力・転載禁止）に基づき、架空記事で 1-hop / Multi-hop / Comparison の挙動を示します：
1. **1-hop 例**：`[chunk_id=101]「桜川橋は1998年に開通した全長420mの橋である。」` への「桜川橋の全長は？」→ Q2 モデルが Pass-1 のみで十分と判定して **`NONE`** を出力し `Top-5` で解答 `{"answer":"420m","chunk_id":101}`。
2. **Bridge (2-hop) 例**：質問「桜川橋を設計した建築家の出身県は？」→ Pass-1 で `[101] 設計者は佐藤健一` を取得 → Q2 モデルが **`佐藤健一 出身地`** を生成して Pass-2 検索 → `[842]「佐藤健一（建築家）は長野県松本市出身…」` を回収。ここで `[101]` は橋梁情報（Bridge）、`[842]` が答えの出身県を持つ **一次根拠（Primary）** となるため、出力すべき正解は **`{"answer":"長野県","chunk_id":842}`**。
3. **Comparison 例**：比較問題「桜川橋と青葉橋ではどちらが長いですか？」→ 答えが「桜川橋」であれば、比較相手 `[205] 青葉橋` のチャンクではなく、答えである桜川橋側のチャンク `101` を `chunk_id` に選択。

---

## 2. 全提出履歴（Leaderboard Progression）と全体アーキテクチャ

### 2.1 検証済み全提出スコア推移（`Phase 5` 〜 `Step 19c`, $N=301$）

```
Public LB (N=301)
0.850 ┼──────────────────────────────────────────────────────────────────────────
0.844 ┼                                          ★ 0.84385 (Step 16 Soup Final)
0.832 ┼                                                ● 0.83223 (Step 19b)
0.826 ┼                                    ● 0.82558 (Step 16.1) ● 0.82558 (Step 19c)
0.809 ┼                        ● 0.80897 (Step 14)   × 0.81561 (Step 17)
0.799 ┼                  ● 0.79900 (Step 10)
0.767 ┼              ● 0.76744 (Step 8)
0.733 ┼      ● 0.73256 (Phase 6 Best)
0.709 ┼  ● 0.70930 (Phase 5 初提出)
      └──────────────────────────────────────────────────────────────────────────> 開発Step
```

| 時期 / Step | 提出ラン識別子（Notebook / Run ID） | 検索構成 | Answerer 構成 | ローカル値 | **Public LB (95% CI)** | 推論実測 / 備考 |
| :--- | :--- | :--- | :--- | :---: | :---: | :--- |
| 未学習ベース | *(ローカル基準のみ・未提出)* | RRF (`K=7`) | 生 `Qwen3.5-0.8B` | `0.2692` (`1,200` EM) | — | Zero-shot 起点 |
| Phase 5 (11/17) | `phase5_hf_final` | P5 30特徴 LTR + base Ruri + Q2 SFT | Phase 4 Reader SFT | `0.7475` (`K=5` EM) | **`0.70930`** (`±5.13%`) | T4 **`79.35分`** (検索 37.9m) / 初 LB |
| Phase 6 (11/22) | `phase6_hf_final` | 42特徴 LTR + P2 Ruri + GRPO Q2 (`K=5, nocap`) | P6 Answerer GRPO | `0.7592` (`1,200` EM) | `0.70266` (`-0.66pt`) | 42特徴＋`nocap`過適合発覚 |
| Phase 6 Best | `phase6_p5ltr_p2rerank_grpoq2` | **P5 30特徴 + P2 Ruri + GRPO Q2** (`K=5/7, cap=2`) | P6 Answerer GRPO | — | **`0.73256`** (`+2.33pt`) | Pass-2 `141/301` (`46.8%`) / 7本アブレーション勝者 |
| Step 2 | `rag_baseline_phase6_lean_ltr_v2` | `lean_ltr_v2` (LGBM重み `0.00`) | P6 Answerer GRPO | — | `0.69767` (`-3.49pt`) | 非線形特徴消滅の教訓 |
| Step 6 fixed | `phase7_step6_hf_v3` | P5 LTR (`K=5/7 desc`) | Answerer v2 SFT Soup | `0.7554` (`1,650` EM) | `0.72425` | 初期提出ミス `0.68605` 修正版 |
| Step 7 (11/23) | `phase7_step7_q2_hf` → `q2_grpo_soup_hf` | P5 LTR + **Q2 v2 SFT / GRPO Soup** | P6 / Step6 系 | — | `0.74086` → **`0.74751`** | T4 **`66.37分`** (`Q2 v2` で +1.50pt) |
| Step 8 (11/24) | `phase8_step8_answerer_v3_hf` | P5 LTR + Q2 v2 Soup | **Answerer v3 RS-SFT/GRPO Soup** | `0.7837` (`1,650` EM) | **`0.76744`** (`+1.99pt`) | G4 `8.67分` |
| Step 10 | `step10_ltr_v3_soup_v4_50_v3_50_hf` | **LTR v3 Lean55** + Q2 v2 Soup | **Soup v4 SFT (50) × v3 (50)** | **`0.7933`** (`dual_joint`; EM `0.7912`) | **`0.79900`** (`+3.16pt`) | T4 **`50.59分`** (Pass-2 `181/301 = 60.1%`) |
| Step 13 (11/25) | `step13_ltr_v4_knit_old_champ_ans_hf` | **LTR v4 KNIT_Slot33 (C3)** | 旧 v4 Soup (`p0`) | `0.7933` (`dual_joint`) | `0.71761` *(途中停止)* | **`270/301` で T4 停止事故**（完走比例換算 `~0.800`） |
| Step 14 | `step14_footer_seed42_ltr_v4_hf` | `LTR_v4_KNIT_Slot33` (C3) | **`FooterFull_Seed42`** (50,098件 SFT) | **`0.7984`** (`dual_joint`) | **`0.80897`** (`+1.00pt`) | T4 **`83.31分`** / **GRPO 無しで 0.80 突破** |
| Step 14E/14F | `14e_lplus` → `14f_fullctx` / `14f_lplus_fix` | `LTR_v4` (`fullctx` vs `L_plus`) | `Soup_14E` / `Soup_14F` | `14E: 0.8089` / **`14F L_plus: 0.8096`** | `14E: 0.78571` / `14F fullctx: 0.80233` / **`14F L_plus: 0.79236`** | **`L_plus` (`0.8096 → LB 0.79236`) が `fullctx (0.80233)` に `-1.00pt` 敗北し廃棄** |
| Step 16.1 (11/26) | `step16_1_soup15b50_footer50_fullctx_hf` | `LTR_v4_KNIT_Slot33` (C3, fullctx) | **`Soup_15B_50_FooterFull_50`** | `0.8095` (`dual_joint`) | **`0.82558`** (`+1.66pt`) | T4 **`80.84分`** / 異軌道 Soup の威力実証 |
| **Step 16 (Final)** | **`step16_soup_70_15b_30_ltr_v4_hf`** | **`LTR_v4_KNIT_Slot33` (C3, fullctx)** | **`Soup_16_70_15B_30` (`Step 16`×`15B`)** | **`0.8166–0.8168`** | **`0.84385` (`±4.10%`)** | **T4 `102.67分` (`254.0 / 301`) / 自己最高確定** |
| Step 17 | `step17_ltr_v5_soup16_hf` | **LTR v5** + P1救済 + `SurgicalSlot33` | `Soup_16_70_15B_30` | `0.8195` (`dual_joint`) | `0.81561` (`-2.82pt`) | 48問変化で過適合敗北・`LTR_v4` 固定決定 |
| Step 19b (11/28) | `step19b_s16_70_lorasft_30_hf` | `LTR_v4_KNIT_Slot33` (C3, fullctx) | `S19b` (70/30 `DO-Merge`, NO_GO参考提出) | `0.8193` (`dual_joint`) | `0.83223` (`-1.16pt`) | T4 **`74.15分`** / OOF `NO_GO` の正当性を実証 |
| Step 19c (11/28) | `step19c_rl_85_15_hf` | `LTR_v4_KNIT_Slot33` (C3, fullctx) | `S19c_RL_85_15` (`DO-Merge`, NO_GO参考提出) | `0.8208` (`dual_joint`) | `0.82558` (`-1.83pt`) | A100 `18.76分` / 増幅＆括弧バグの引き金 |
| Step 20a (11/29) | *(提出なし・純線形＋括弧ガード最終監査)* | `LTR_v4_KNIT_Slot33` (C3, fullctx) | `Baseline_Soup16` vs 純線形候補群 | `0.8168` vs `0.8180` | **未提出 (`NO_GO`)** | **純血 70:30 (`0.84385`) 最終確定・クローズ** |

*(注1：`Step16_FullCtx_GRPO` 単体はローカル `0.8099` で本番未提出、`0.82558` は `Soup_15B_50_FooterFull_50` の記録です)*  
*(注2：Step 10 と Step 13 は同一 Answerer `Soup_v4sft_50_v3_50` をそれぞれ異なる検索器で評価した結果、偶然同じ 4 桁値 `0.7933` となりました：Step 10 `LTR_v3` [`soup_eval_v4_sft_step10_summary.json`] は `AxA=0.8112 (EM 0.7756/CID 0.8467), AxB=0.7755 (0.8067/0.7442) → 0.7933`、Step 13 `LTR_v4_KNIT_Slot33` [`ltr_v4_summary.json`] は `AxA=0.8100 (0.7667/0.8533), AxB=0.7767 (0.8025/0.7508) → 0.7933`)*

### 2.2 最終システム全体パイプライン（`LB 0.84385`）

```mermaid
flowchart TD
    Q1["入力質問 Q1"] --> P1["Pass-1 3-way RRF (Top-100)<br>BM25:2.2 + FT-BGE:1.3 + FT-Ruri:1.0"]
    P1 --> R1["P1 Rerank (FT-Ruri + FT-BGE)"]
    R1 --> Q2["司令塔 Q2 v2 Soup (max_new_tokens=48)<br>P1 Top-4 (cap=2) → NONE (96.5%) or Q2"]
    Q2 -->|Q2 生成時| P2["Pass-2 3-way RRF (Top-80) ＋ Branch-B / Cond Hop-3<br>統合候補プール C3 (MergeCap=140)"]
    P2 --> PCE["Pair-Primary-CE (310M ModernBERT)<br>上位 24 ペア × 逆順 16 ペア (max_len=768)"]
    Q2 -->|NONE 時| LTR
    PCE --> LTR["LTR_v4_KNIT_Slot33 (Pair 24次元 + Node 57次元 LGBM+LR)<br>K=7 (1-hop時 K=5), 同一記事3つ目以降ペナルティ 0.14"]
    R1 --> LTR
    LTR --> ANS["p3_footer_sandwich プロンプト組み立て<br>→ Answerer Soup_16_70_15B_30 (Qwen3.5-0.8B)"]
    ANS --> OUT["確定 JSON: answer + primary chunk_id"]
```

---

## 3. データ構築・リーク管理と各フェーズの学習データ明細

### 3.1 Phase 1 合成・検証パイプラインと会計内訳
`Qwen3.5-0.8B` 自身を用いた高品質 QA 量産のため、`evaluate_qag_v2_comparison.py` による厳格 3 段階ファネルを構築しました：
* **L1 (構造・整合性)**：JSON 有効、疑問文判定、`ev in context`、`ans in ev`、質問内回答非リーク、曖昧指示語除外。
* **L2 (生成確信度)**：L1 通過 かつ QAG 平均対数確率 $\ge \tau_{\mathrm{QAG}}$。
* **L3 (Answerer 逆検証)**：独立学習 Answerer に再解答させ **`(Char-F1 >= 0.80 or EM) and Answerer mean logprob >= -0.40`**。

結果として機械生成 `auto-wiki-qa` は L3 `19.3%`（混合でも `39.7%`）に終わり全面廃棄し、`JaQuAD (25,202) + JSQuAD (22,546)` のみで学習した **`JJ_2ep`（L3 = `65.7%`, F1 = `0.9095`, JSON = `98.7%`）** を採用しました。Phase 1h→1i の全数会計は以下の通り完全に一致しています：
* **Phase 1h 合成**：`Q1 = 167,265`（整合除外20後）＋ `Multihop = 31,559`（うち `bridge_strict = 1,951`, JEMHopQA 参照 PPL 95%点閾値 `264.9258` フィルタ済）＋ `Comparison = 9,030` ＝ **入力 `207,854` 件**。
* **Phase 1i リーク完全除去**：`rag_eval_1200`（1,997 記事タイトル・2,000 チャンク）とのタイトル重複 `-7,455` 件およびプール内重複 `-668` 件を除外し、**`Full = 199,731` 件**／**`Balanced = 100,000` 件**（`single_hop` のみ `61,882` へ削減、`title/chunk/question overlap = 0`）を確立。

### 3.2 主要 SFT / GRPO フェーズのデータ構成比較（Step 14〜18c）

| 構築段階                                                |   SFT 学習総件数    | 主な内訳・ソース（検証済み実測値）                                                                                                                                                       |          Unans 比率          | Slot / 文脈 / 負例設計                                                                           | GRPO / Dr. DAPO プール仕様                                                                                     |
| :-------------------------------------------------- | :------------: | :---------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :------------------------: | :----------------------------------------------------------------------------------------- | :-------------------------------------------------------------------------------------------------------- |
| **Step 14 (`FooterFull`) & Step 15 (`FreshLplus`)** | **`50,098` 件** | `v4_sft_count = 35,098` + `Phase1i = 15,000` (`bridge_normal 20,502`, `single_hop 12,852`, `cmp_cd 5,197`, `bridge_strict 4,242`, `cmp_sp 3,799`, `cmp_yn 3,506`)       |   **`311` 件 (`0.62%`)**    | **Step 14**: 全文 `fullctx`<br>**Step 15**: `L_plus` + **`7,613` 件 (`15.2%`) `replay_full`** | Step 15B/16 とも `answerer_v4_grpo` + 実 `LTR_v4_C3` holdout（Step 16 は `Pass@6` 選別）                          |
| **Step 18b (`LoRA SFT + Dr. DAPO`)**                | **`26,864` 件** | `single_hop 9,952`, `bridge_normal 5,992`, `bridge_strict 4,249`, `cmp_cd 4,089`, `cmp_sp 1,693`, `cmp_yn 889`（うち **`sft_natural_total = 5,345`**）                      | `107` 件 (`0.40%`, nat `0`) | **同タイトル兄弟負例 `17,063` 件**, `C3 2,180` 件, `oc_pairs 2,916` 件 (`adv_slot0/recency/uniform`)   | **`4,642` 件** (`C3 1,091` + heldout `1,750` + nat `1,800`, 棄権 `0` 件, 重複 `0`)                              |
| **Step 18c (`LoRA SFT + Pass@6 Dr. DAPO`)**         | **`39,481` 件** | `single_hop 15,918`, `bridge_normal 6,866`, `cmp_cd 5,227`, `cmp_yn 4,009`, `bridge_strict 3,754`, `cmp_sp 3,707`（**`nat_jaquad 5,043` + `nat_jsquad 6,256 = 11,299`**） |    **`0` 件 (`0.00%`)**     | 同タイトル兄弟負例 **`18,474` 件**, `oc_pairs 2,636` 件（※`JaQuAD` 正解に **6.6〜7.0%** の外側括弧を含有）          | **`4,929` 件** (`single_hop 2,632`, `bn 1,145`, `cd 567`, `bs 295`, `sp 290`) → **`Pass@6` で `2,333` 件通過** |

*(注：旧来の一部スクリプト docstrings に残っていた「53k」は未フィルタ見積もりの名残であり、実際の Step 14/15 `step15_data_summary.json` 上の学習件数は **`50,098`** 件です)*

---

## 4. 全コンポーネントの厳密仕様（再現可能な技術リファレンス）

### 4.1 回答プロンプト比較：`p0_current` vs `p3_footer_sandwich`
`prepare_answerer_v2_step6.py#L46-L71` および `pilot_step12a_zero_train_prompt_and_slot.py#L70-L104` の実装に厳密準拠しています。
* **旧 `p0_current`**: ヘッダ指示（比較問題の根拠規約文なし）→ `資料:\n[chunk_id=N] {title}\n{text}`（閉じタグなし）→ 末尾 `\n\n質問: {q}` のみ。
* **`p3_footer_sandwich`（最終採用）**: 比較問題の一次根拠規則を含む `PRIM_RULE_HEADER` → 先頭 `質問: {question}` → `[/chunk_id=N]` 閉じタグ付きの複数資料ブロック → 末尾に再度 **`質問: {question}`** を再掲（サンドイッチ構造）：
```text
次の資料だけを根拠に質問に答えてください。資料から答えを確定できない場合はanswer を「資料からは特定できません」、chunk_id を null としてください。
回答の説明は含めず、JSONだけを返してください。キーは answer と chunk_id の2つです。answer は短い回答文字列、chunk_id は回答の根拠として最も直接的な資料の chunk_id(整数)を1つだけにしてください。
複数の資料から答えを導く場合、最終的な答えそのものが書かれた資料の chunk_id を選び、比較問題では答えとなる側の資料の chunk_id を選んでください。
形式: {"answer":"回答文字列","chunk_id":整数}

質問: {question}

資料:
[chunk_id=101] {title_1}
{text_1}
[/chunk_id=101]
...

質問: {question}
```

### 4.2 2-Pass Retrieval（C3 拡張・Fine-tuned Rerankers・`Pair-Primary-CE`）
1. **3-way Weighted RRF**：各質問に対し BM25 (`bm25-sudachi-c`, 重み `2.2`)・`FT-BGE` Dense (`1.3`)・`FT-Ruri` Dense (`1.0`) の順位を $S_{\mathrm{RRF}}(d) = \sum_{r} \frac{w_r}{60 + \mathrm{rank}_r(d)}$ で統合。Pass-1 上位 `100`、Pass-2 上位 `80` に加え、`C3` 拡張として Disjoint Branch-B（`Q2_A != NONE` 時の第2候補分岐）と条件付き `Hop-3` を統合し最大 **`MergeCap = 140`** 候補へ集約。
2. **単体クロスエンコーダ学習 (`FT-Ruri`, `Full FT-BGE`)**：`49,876` 群（偽陰性 `174,393` ペア除外）に対し、**`InfoNCE + 0.5 * MarginMSE`** でファインチューンし、単体 Val Top-1 をそれぞれ `0.677→0.754`（Ruri）・`0.635→0.735`（BGE）へ向上。
3. **順序付き `Pair-Primary-CE`（`step13_2` / `step9b_extract_pair_features.py#L184-L204`）**：`haruaki-lab/ruri-v3-reranker-310m-for-multihop`（ModernBERT 310M）を基盤に、`32,290` グループの順序付きペア **`(Q1, pack(c1→c2))`** で **`max_length = 768`** 追加学習（Val Top-1: **`0.3733 → 0.6700`**）。
   * 入力パッキング `pack_pair_ce_passage(c1, c2)` は、`c1`（Bridge 側想定）の「先頭文＋`c2` 記事タイトルやブリッジ語を含む文（上限 `280` 文字）」と、`c2`（Primary 側想定）の全本文を **`\n関連資料: {c2.title}\n{c2.text}`** で連結。推論時は上位 **`24` 順ペア (`(c1,c2)`) ＋ `16` 逆ペア (`(c2,c1)`)** を評価し、Primary 役の向きを非対称特徴として抽出。

### 4.3 `LTR_v4_KNIT_Slot33` 全特徴量（ノード 57 次元 + ペア 24 次元）＆選別アルゴリズム
`step13_4_train_ltr_v4.py` / `train_ltr_v3_step9.py` / `train_lean_ltr_v2.py` の厳密な特徴量構成です：

* **ペアモデル入力（`24` 次元）**：
  * 基礎 `21` 次元 (`PAIR_FEATURE_NAMES`): `same_title`, `p1_rb_c1`, `p2_rb_c2`, `p1_ruri_raw_c1`, `p2_ruri_raw_c2`, `p1_bge_raw_c1`, `p2_bge_raw_c2`, `rescov_{ruri,bge,qwen,mean}`, `dspan_{ruri,bge,qwen,mean}`, `pure_bridge_cnt`, `q2_bridge_ov`, `c1_ment_c2`, `c2_ment_c1`, `pair_ce_score`, `pair_ce_delta`
  * v4 非対称拡張 `3` 次元 (`V4_EXTRA_PAIR_NAMES`): **`pair_ce_rev`, `pair_ce_max`, `pair_ce_asym`**
* **ノードモデル入力（`57` 次元 = `29 + 18 + 7 + 3`）**：
  * `PHASE5_30` から `text_len_log` を除外した `29` 次元: `pass2_active`, `p1_rrf`, `p1_rrf_z`, `p2_rrf`, `p2_rrf_z`, `p1_hit_count`, `p2_hit_count`, `p1_rerank_ruri_z`, `p1_rerank_bge_z`, `p1_rb_mean_z`, `p1_rb_max_z`, `p1_rb_min_z`, `p1_gap_top1`, `p1_gap_top2`, `p1_rr`, `p2_rerank_ruri_z`, `p2_rerank_bge_z`, `p2_rb_mean_z`, `p2_rb_max_z`, `p2_gap_top1`, `p2_rr`, `max_p1_p2_rb`, `mean_p1_p2_rb`, `p2_minus_p1_rb`, `is_pass2_specialist`, `q1_tok_overlap`, `q2_tok_overlap`, `max_q_tok_overlap`, `title_in_q1`
  * Step 9B 追加 `18` 次元 (`EXTRA_NODE_FEATURE_NAMES`): `p{1,2}_rerank_{ruri,bge}_raw` (4), `within_title_rank`, `same_title_count`, `title_in_q2`, `title_in_p1_top3`, `q1_{ruri,bge,qwen}_sim`, `q1_qwen_sim_z`, `q1_dense_spread`, `q2_{ruri,bge,qwen}_sim`, `q2_qwen_sim_z`, `q2_dense_spread`
  * Pair-to-Node 集約 `7` 次元: `node_max_pair_prob`, `node_top2_pair_prob`, `node_max_rescov`, `node_max_dspan`, `node_max_pair_ce`, `node_max_pair_ce_delta`, `node_has_title_link`
  * v4 有向 Primary-vs-Bridge 集約 `3` 次元 (`V4_DIRECTED_NODE_NAMES`): **`node_max_pair_ce_as_prim`, `node_max_pair_ce_as_bridge`, `node_prim_minus_bridge_ce`**（`role swap` により $\max_{(b,c)} \text{PairCE}(b\to c)$ と $\max_{(c,b)} \text{PairCE}(c\to b)$ の差を算出し Primary を直接識別）

* **選別器 `LTR_v4_KNIT_Slot33` の動作論理（`adaptive_knit_ses_select` + `order_selected_as_slot33`）**：
  1. Pair モデル（`w_lr=0.50`）と Node 2 モデル `s_supp`, `s_prim`（`w_lr=0.55`, L2-LogReg `C=0.10/0.05` + LGBM `max_depth=3, num_leaves=7, reg_lambda=10.0, n_estimators=160`）を学習し、総合スコア $s_{\mathrm{node}} = 0.55\,z(s_{\mathrm{supp}}) + 0.45\,z(s_{\mathrm{prim}})$ を算出。
  2. `pass2_active = False`（1-hop）時は `s_node` 上位 **`K=5`**。
  3. `pass2_active = True` 時は、`Top-2 Pass-1`＋`Top-1 Pass-2` を防御アンカーとして確保し、最良ブリッジペア $(c_1^*,c_2^*)$（$W \ge \tau_{\mathrm{bridge}}=0.45$ かつ $0.35\tilde{s}_1 + 0.30\tilde{s}_2 + 0.85 W$ 最大）を強制収容した後、`rank <= 24` から以下の貪欲利得で **`K=7`** まで補充：
     $$\mathrm{gain}(c \mid S) = \tilde{s}_{\mathrm{node}}(c) + 0.65 \cdot \mathrm{link}(c,S)\min\!\left(1,\frac{\tilde{s}_{\mathrm{node}}(c)}{0.15}\right) - 0.12 \max_{s\in S}\cos(v_c, v_s) - 0.14\cdot\mathbb{I}[\mathrm{count}_S(\mathrm{title}(c))\ge 2]$$
     同一記事の 1・2 チャンク目は無罰で保持し **3 チャンク目以降のみ `0.14` 減点**＋Ruri コサイン類似度 `0.12` 減点を行うため、`SurgicalSlot33`（ローカル E2E `0.7909`）を上回る `0.7933`（特に `all_2hop EM +1.12pt`）を達成し、最後に Answerer 向けに **`slot_rank(3,3)` 順**（Pass-1 3 枠＋Pass-2 3 枠＋総合 1 枠を優先配置）へ整列して出力します。

### 4.4 SFT 重み設計・強化学習目的関数（On-Policy GRPO vs Dr. DAPO）＆ ハイパーパラメータ
* **SFT Critical-Token Weighting** `[設計・仮説]`：Step 14 (`FooterFull_Seed42`) では分岐末尾 `chunk_id` の予測桁重み付け（`cid_prefix=1.5`, `cid_suffix=4.5`, 他 `1.0`）、Step 15 (`Step15_FreshLplus_100`) ではさらに定型 JSON 構文を軽くし根拠末尾を強調する **`syntax=0.50, answer=1.50, cid_prefix=1.50, cid_suffix=4.50`** を採用しました（※同一 50k データ上での単体有無アブレーションは未実施）。
* **Step 15B / 16 採用系（Mean-Centered On-Policy Staircase GRPO, `step14d_2_train_lplus_sft_grpo.py#L672-L700`）**：
  Step 8〜18.5 の Answerer GRPO では既にグループ標準偏差（`std`）による除算を排したゼロ平均アドバンテージ $A_{i,g} = R(x_i, y_{i,g}) - \frac{1}{G}\sum_{k=1}^G R(x_i, y_{i,k})$ を用い、非ゼロ分散グループ（$\max R - \min R \ge 10^{-4}$）のみで応答長 $|y_{i,g}|$ あたりの 1 ステップ方策勾配＋クランプ付き Schulman k3 KL（$\beta=0.04$）を最小化しました（Step 16：`lr=1.0e-5`, `group_size G=6`, `T=0.90`, `max_prompt_len=4608`, `effective_batch=16`, `LoRA r=16/alpha=32`, `best_step=153`）：
  $$\mathcal{L}_{\mathrm{Step16}}(\theta) = -\frac{1}{|\mathcal{B}_{\mathrm{act}}|\,G}\sum_{i\in \mathcal{B}_{\mathrm{act}}}\sum_{g=1}^{G}\frac{1}{|y_{i,g}|}\sum_{t=1}^{|y_{i,g}|}\left[A_{i,g}\frac{\pi_\theta(y_{i,g,t}\mid\cdot)}{\pi_{\theta_{\mathrm{sg}}}(y_{i,g,t}\mid\cdot)} - \beta\,\mathrm{clip}_{[0,20]}\!\left(e^{d_t}-d_t-1\right)\right],\quad d_t=\log\frac{\pi_{\mathrm{ref}}(y_t\mid\cdot)}{\pi_\theta(y_t\mid\cdot)}$$
* **段階報酬 `compute_step14d_staircase_reward` $\in [-0.45,\,+1.00]$**：
  JSON 不正 `-0.35` / 正解ありなのに誤棄権 **`-0.45`** / 文脈外 `chunk_id` **`-0.20`**（正当棄権は `+0.85`）。正解可能時：$(\mathrm{EM}=1,\mathrm{prim}=1)\mapsto\mathbf{+1.00}$、$(\mathrm{EM}=1,\mathrm{supp}=1)\mapsto\mathbf{+0.55}$、$(\mathrm{EM}=1,\mathrm{else})\mapsto\mathbf{+0.25}$、$(\mathrm{EM}=0,\mathrm{prim}=1)\mapsto 0.12\cdot\mathrm{F1}+0.08\ (\le 0.20)$、$(\mathrm{EM}=0,\mathrm{prim}=0)\mapsto 0.10\cdot\mathrm{F1}+0.03\cdot\mathrm{supp}$。
* **Step 18b/18c 検証系（Dr. DAPO, `step18b_2_train_sft_drdapo.py#L569-L603`）**：
  Step 16 の系列長平均（$\frac{1}{|y_{i,g}|}\sum_t$）と非クリッピング 1-step 更新に代え、**非対称クリッピング（$\epsilon_{\mathrm{low}}=0.20, \epsilon_{\mathrm{high}}=0.28$）** と **ミニバッチ全体総有効トークン数 $T_{\mathrm{tot}}=\sum_{i,g}|y_{i,g}|$ によるグローバル正規化**（応答長バイアス除去）を導入しました：
  $$\mathcal{L}_{\mathrm{Dr.DAPO}}(\theta) = \frac{1}{T_{\mathrm{tot}}}\sum_{i\in \mathcal{B}_{\mathrm{act}}}\sum_{g=1}^{G}\sum_{t=1}^{|y_{i,g}|}\left[-\min\!\left(r_t A_{i,g},\,\mathrm{clip}(r_t, 1-\epsilon_{\mathrm{low}}, 1+\epsilon_{\mathrm{high}})\,A_{i,g}\right) + \beta_{\mathrm{adp}}\left(e^{\tilde{d}_t}-\tilde{d}_t-1\right)\right]$$
  ここで $r_t = \exp(\mathrm{clip}_{[-10,10]}(\log\pi_\theta - \log\pi_{\mathrm{old}}))$、$\tilde{d}_t = \mathrm{clip}_{[-10,10]}(\log\pi_{\mathrm{ref}}-\log\pi_\theta)$ です。Step 18c では $\beta_{\mathrm{adp}}\ge 0.015$ で SFT 比 `+1.16pt` を出しましたが、SFT 側 JaQuAD 括弧ドリフトのため Step 20a で不採用となりました。

### 4.5 WiSE-FT 純線形統合 vs `DO-Merge`（`trim_p=0.15`）バグの方程式と L2 証拠
* **採用式（Step 16 / Step 20a 純線形 FP32 Soup）**：同一ベース `Qwen/Qwen3.5-0.8B` (`2fc06364`) から派生した重み $W_A$ (`Step16_FullCtx_GRPO`), $W_B$ (`Step15B_GRPO`) に対し：
  $$W_{\mathrm{soup}} = (1 - \alpha)\,W_A + \alpha\,W_B, \qquad \alpha = 0.30\quad(\text{Trim無し } \mathrm{trim\_p}=0.0)$$
* **Step 19b/19c で LB 連敗を招いた `DO-Merge` バグ（`step19_merge_karcher_oof.py#L206-L234`）**：
  タスク差分 $\tau_k = W_k - v_b$（ただし $v_b = W_{\mathrm{Raw\,Qwen}}$）に対し、下位 $|\tau_k|$ `15%` をゼロ化する $\tilde{\tau}_k = \tau_k \odot m_k$ を適用した後、有効座標分母 $\sum_k \alpha_k m_k$ で正規化する式になっていました。その結果、`S16` の下位 15% がゼロに落ちた座標（$m_0 = 0, m_1 = 1$）では **分母が $\alpha_1 = 0.15$ に縮退して $\tau_{\mathrm{mix}} = \frac{0.15}{0.15}\tau_1 = 1.0\cdot\tau_1$（完全上書き＋列ノルムリスケール最大 2.0x）** が発動しました。
  * **重みテンソル実測 L2 距離（各テンソル先頭 4,096 要素, 対 `Soup16`）**：名目 15% (`S19c_RL_85_15`) のはずが、`18c_RL` 全距離の **32.4%〜38.3%**（純線形 20% 混合比 **1.6〜1.9 倍**）も移動していたことが事後検証で確定しました：
    * `layers.10.linear_attn.in_proj_qkv.weight`: `Linear_20_80 = 0.00963` vs **`DO_RL_85_15 = 0.01544`** (`18c_RL = 0.04767` の **32.4%**)
    * `layers.11.mlp.down_proj.weight`: `Linear_20_80 = 0.00530` vs **`DO_RL_85_15 = 0.00985`** (`18c_RL = 0.02574` の **38.3%**)

---

## 5. 最終王者 `Soup_16_70_15B_30` の詳細誤差解剖と施策ランキング

### 5.1 Retrieval → Answerer エラー滝（1,650 問）
基準値は `step16_summary.json`（`bfloat16` 正規ラン：`dual_joint = 0.8166`, `AxA = 0.8200 / 0.8889`, `AxB = 0.8000 / 0.7575`）に固定し、誤差内訳は同一モデルの `audit_step18_error_buckets.json`（`AxB EM = 0.8008` [`961/1200`], `AxB CID = 0.7575` [`909/1200`] — 精度・乱数差はわずか `±1/1200 = ±0.08pt`、`step20a` fp16 監査は `0.8168 / 0.7583`）を参照しています。最大の未解決ボトルネックは **同記事内チャンク取り違え（CID 衝突）** です：

| サブセット (`N`) | 検索 `prim@7` | 検索 `both@7` | E2E `EM` | E2E `F1` | E2E `prim_CID` | 条件付き `prim@7` 内の勝敗内訳 / 誤差要因 |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **全体 (`1,650`)** | **94.36%** (`1,557`) | **92.36%** (`1,524`) | `80.61%` *(audit)* | `88.28%` | `79.33%` *(audit)* | 両方正解 `1,156` / EMのみ `149` / CIDのみ `153` / 両方ミス `98`<br>*(Axis A+B 50:50 マクロ平均 `dual_joint = 0.8166`)* |
| **Axis A 自然 (`450`)** | **94.67%** (`426`) | **94.67%** (`426`) | **82.00%** | `90.64%` | **88.89%** | EM=0 計 `81`（うち `F1>=0.70` 境界惜敗 **`24`**） |
| **Axis B 合計 (`1,200`)** | **94.25%** (`1,131`) | **91.50%** (`1,098`) | **80.00%** *(Step16正規; audit 80.08%)* | `87.39%` | **75.75%** | `bridge_strict`: 検索 `84.0%/75.0%` → EM `54.5%` / CID `57.5%`<br>`comparison_cross_date`: 検索 `99.0%` → EM **`94.5%`** vs CID **`79.5%`** *(audit 79.0%)* |

* **`EM=1 & CID=0`（主根拠誤選択, `prim@7` 成功中の `149` 件）の内訳**：
  * **同記事の別チャンク誤選択 (`attr_same_title_as_prim`) = `114 / 149`（`76.5%`！）**、無関係チャンク `35` 件。
  * **`132 / 149`（`88.6%`）** で予測文字列そのものが誤選択チャンク内にも出現しており（部分文字列ショートカットTrap）、**`61 / 149`（`40.9%`）** でモデルが先頭 `slot 0` を無批判に選択していました。
* **`EM=0`（`320` 件）の内訳**：**`88` 件 (`27.5%`) が `F1 >= 0.70` のスパン境界惜敗**（助詞・単位・括弧等の 1〜数文字ズレ）、`76` 件が `0.40..0.70`、`156` 件が `<0.40` の抽出・推論失敗でした。
* **Step 16 対 Step 14 (`FooterFull`) フリップ**：`Axis B` 単体で EM `+31/-10`（純増 **`+21` 問**, $p=1.45\times 10^{-3}$）、CID `+39/-14`（純増 **`+25` 問**, $p=8.02\times 10^{-4}$）、`Axis A` で EM `+13/-1`（$p=1.83\times 10^{-3}$）を獲得。

### 5.2 効いた施策・失敗した施策ランキング（寄与の正確な帰属）

| 順位 | 効果的だった施策（上位から） | 実測根拠・帰属分解（`[本番LB実証済]` / `[ローカル統制実証済]`） |
| :---: | :--- | :--- |
| **🥇 1位** | **同一ベース純血系統の純線形 WiSE-FT Soup** | `[本番LB実証済]` 追加推論コスト 0 秒で **`FooterFull` → `Soup_15B_50_FooterFull_50` (Step 16.1) で単独 `+1.66pt` (`0.80897 → 0.82558`)**。さらに 70% 側を `Step 16` GRPO へ差し替えた 70:30 Soup (`Step 16 Final`) で **`+1.83pt` (`0.82558 → 0.84385`)** へ到達。 |
| **🥈 2位** | **本番同一 `fullctx` 実検索 Holdout 直接 GRPO（`Step 16`）** | `[本番LB/ローカル実証済]` 過棄権 `0.44%→0.0%`、`dual_prim_cid +1.40pt`（`0.8084→0.8224`）。Soup 母体を `FooterFull (50%)` から `Step16_GRPO (70%)` へ置換し **`0.82558 → 0.84385` (`+1.83pt`)** 押し上げの主因（単独未提出）。 |
| **🥉 3位** | **3 分岐 `C3` + `Full FT-BGE` + 順序識別 `Pair-Primary-CE` (`LTR_v4_KNIT_Slot33`)** | `[本番LB/ローカル実証済]` `FT-BGE` Top-1 `+10.0pt`、`Pair-CE` Top-1 **`+29.7pt`**。検索再現率 `94.36%` 達成の土台。 |
| **4位** | **`p3_footer_sandwich` 末尾質問再掲＋ RAW 0.8B 1ep SFT (`FooterFull`)** | `[本番LB実証済]` 小型モデル長文忘却を一撃解消（Pilot `+2.15pt`、GRPO 無し単体で **LB `0.80897`**）。 |
| **5位** | **`Q2 v2 Soup` + 2-Pass RAG (`NONE` 96.5%) ＋初期 GRPO/LTR v3** | `[本番LB実証済]` 初 LB **`0.70930 → 0.79900` (+8.97pt)** を牽引。 |
| **6位** | **Dual-Axis 1,650 問評価 ＋ 厳格 5-Fold OOF ゲート** | `[本番LB実証済]` Step 19b/19c の `NO_GO` 判定が後の実提出下落を 2 回とも事前予測して防衛。 |
| **7位** | **同タイトル兄弟負例・Anti-Shortcut 構造対照 SFT** | `[本番LB実証済]` Step 10 (`+3.16pt`) および `Step 15B` 30% 成分の抽出基盤を形成。 |

| 順位 | うまくいかなかった施策・踏んだ地雷 | 実測結果と教訓 |
| :---: | :--- | :--- |
| **❌ 1位** | **検索一括変更 `Step 17` (`LTR_v5` + `Rescue20` + `SurgicalSlot33`)** | `[本番LB実証済]` **LB -2.82pt** (`0.81561`, `48/301` 変化)。擬似分布への過適合＆ `KNIT` 解除・同時変更交絡の罠。 |
| **❌ 2位** | **`L_plus_K10_Cap6` 文単位 60% 刈り込み** | `[本番LB実証済]` ローカル `+1.95pt` に対し本番 **`-1.00〜-2.33pt`** (`0.78571/0.79236`)。文脈切断による境界破壊。 |
| **❌ 3位** | **`DO-Merge` (`trim_p=0.15`) 増幅バグ ＋ `JaQuAD` 外側括弧ドリフト** | `[本番LB実証済]` 19b (`0.83223`), 19c (`0.82558`) で **-1.16〜-1.83pt**。テストなしの幾何/トリムマージ＆ `normalize` 盲点は厳禁。 |
| **❌ 4位** | **合成 1 軸過適合 `42特徴 Dual-LTR` (`phase6_hf_final`)** | `[本番LB実証済]` ローカル最良から **LB `0.70266`** へ失速（`P5 LTR` 復帰で即 `0.73256`）。 |
| **❌ 5位** | **既 Soup モデルへの追加 SFT / GRPO（Step 11 / Step 18.5）・Listwise 0.8B / CPO / PPR** | `[ローカル統制実証済]` Soup 上書きで Basin 破壊（`-1.49pt` / `-0.34pt`）、0.8B リランカ（`+0.0005`）・CPO（`-2.59pt`）・PPR（`+2問`）は費用対効果なく廃棄。 |

---

## 6. 計算コスト・T4 推論プロファイル・汎用性マトリクス

### 6.1 本番 T4 推論時間プロファイル ＆ 最短再現の学習コスト見積もり
* **本番 Tesla T4 推論プロファイル（`Step 16 Final`: `6,160.3s = 102.67 分` / 301 問）**：
  * **Retrieval 計 `4,214.1s` (約 `70.2 分`, 68.4%)**: BM25＋Dense RRF (Pass-1/2), `FT-Ruri` + `FT-BGE`（P2 BGE `412.8s`, P3 Ruri `33.4s` / BGE `36.4s`）, `Pair-Primary-CE` (`186.1s`), `LTR_v4_KNIT_Slot33`。
  * **Generation 計 `~1,946.2s` (約 `32.4 分`, 31.6%)**: `Q2 v2` + `Answerer Soup_16_70_15B_30`（`temperature=0.0`）。
  * *(T4 実行時間の個体変動注記：同一検索 `LTR_v4_KNIT_Slot33`・同一 0.8B 構成でも、Step 14=`83.31m [ret 48.4m]`、Step 16.1=`80.84m [ret 49.0m / gen 31.8m]`、Step 19b=`74.15m [ret 50.4m / gen 23.8m]`、Step 16=`102.67m [ret 70.2m / gen 32.4m]` と約 28 分の差が出ました。検索処理は同一仕様のため、主に Colab 無料/標準 T4 VM の CPU・ホスト I/O 個体差および生成長差に起因します)*

* **ゼロから最終 `0.84385` 構成を最短再現する場合の学習計算コスト（バッチ実測時間 `elapsed_sec` 合計）**：
  *(探索・失敗実験を除き、最終パイプライン構成パーツのみのバッチ実行時間実測)*

| 再現ステージ | 対象スクリプト / コンポーネント | 実行 GPU 環境 | 実測時間 (`elapsed_sec`) |
| :--- | :--- | :--- | :---: |
| **1. Retrieval v4 構築** | `Q2 v2 Prep` (`6,212s`) + `Full FT-BGE` (`4,099s`) + `Pair-CE` (`2,483s`) + `C3 Extract` (`3,120s`) + `LTR_v4` (`134s`) | Colab `G4 Blackwell` (`Q2`) ＋ 高 VRAM `bf16` GPU 群 (`L4 / A100 / G4`) ＋ CPU/LGBM | **約 4.46 時間** (`16,048s`) |
| **2. Step 14 軌道** | `FooterFull_Seed42` 50,098 件 1ep SFT (`8,427s`) | 高 VRAM `bf16` GPU (`L4 / G4 / A100` クラス) | **約 2.34 時間** (`8,427s`) |
| **3. Step 15/15B 軌道** | `L_plus` Prep (`1,299s`) + `Step 15 SFT` (`5,273s`) + `Step 15B GRPO` (`2,379s`) | 高 VRAM `bf16` GPU (`L4 / G4 / A100` クラス) | **約 2.49 時間** (`8,951s`) |
| **4. Step 16 & Soup** | `Step16_FullCtx_GRPO` (`3,972s`) ＋ FP32 線形 Soup (`<1 分`) | 高 VRAM `bf16` GPU ＋ CPU (FP32 Soup) | **約 1.10 時間** (`3,972s`) |
| **再現パイプライン総計** | **上記 Step 1〜4 合計** *(Phase 1 データ合成・Q2/P2 Ruri 初期学習を除く中核実行)* | **Colab `G4 / L4 / A100` (`bf16`) 環境概算** *(個別 JSON に機種名フィールド未記録)* | **約 10.4 時間 (`37,398s`)** |

### 6.2 知見の汎用性マトリクス（0.8B/T4 固有 vs 普遍的 RAG・RL 原則）

| 区分 | 知見・手法 | 適用範囲と一般化可能性 |
| :--- | :--- | :--- |
| **0.8B / 小型・制約環境固有** | **`p3_footer_sandwich`（末尾質問再掲）** | Gated DeltaNet / 小型モデルの長文脈忘却対策として特に劇的（大型 70B+ でも *Lost in the Middle* 緩和に寄与するが相対幅は縮小する可能性 `[設計・仮説]`）。 |
| | **300M 専用 Cross-Encoder ＞ 0.8B Listwise** | 16GB/T4 制約下では専用 CE（`ruri-310m`/`bge-m3`）が速度・精度とも圧倒（大型 7B+ Listwise リランカと比較した場合は結論が異なる可能性）。 |
| | **`K=7 fullctx` vs `L_plus` 抜粋** | 0.8B は抜粋による文脈断絶に極端に弱かったが、より強い要約力・長文推論力を持つ大型モデルでは圧縮挙動が変わりうる。 |
| **普遍的 RAG / ML 原則** | **二軸評価（自然＋合成）＆ 厳格タイトル非重複分割** | モデルサイズに依らず、合成評価 1 軸最適化（Phase 6・Step 17）が本番汎化を壊す現象を確実に防ぐ普遍基準。 |
| | **`Pair-Primary-CE` + 有向 Pair-to-Node 集約** | Multi-hop QA 一般における「つなぎ文書（Bridge）と直接根拠（Primary）の識別」という構造問題に対する普遍的解。 |
| | **同一 Init Basin 上の On-policy RL + 純線形 WiSE-FT** | 独立シード追加ではなく「データバイアスの異なる 2 軌道の線形統合」と「OOF 事前ゲート」の有効性は広く転移可能。 |
| | **評価正規化と学習ターゲット形式の一致監査** | `normalize_ja_answer` の括弧問題のような「評価盲点」を防ぐため、文字列長差・文字種別の差分検査はあらゆる NLP 実務で必須。 |

---

## 7. 先行研究（Related Work）・妥当性への脅威（Limitations）・実務プレイブック

### 7.1 関連研究との位置づけ（References）
* **Model Soups & WiSE-FT**: Wortsman et al., *"Model soups: averaging weights of multiple fine-tuned models improves accuracy without increasing inference time"* (ICML 2022); Wortsman et al., *"Robust fine-tuning of zero-shot models"* (CVPR 2022)。本研究は同一 Init Basin 上で「データ構成（`FullCtx` vs `L_plus+Replay`）の異なる RL 軌道を線形平均する」ことで推論ゼロコストの優位性（`FooterFull` → Step 16.1 で `+1.66pt`、さらに `Step 16` GRPO 導入＋70:30 化で `+1.83pt` の合計 `+3.49pt`）を実証。
* **TIES-Merging / Pruning Merges**: Yadav et al., *"TIES-Merging: Resolving Interference When Merging Models"* (NeurIPS 2023)。本研究では Pilot 12A にて TIES が `-0.99pt` で線形 Soup に劣後し、Step 19b/19c の `trim_p=0.15` 実装バグと相まって純線形 FP32 の安全性を再確認。
* **GRPO / DAPO / Dr. GRPO**: Shao et al., *"DeepSeekMath"* (GRPO, 2024); Yu et al., *"DAPO"* (2025); Liu et al., *"Understanding R1-Zero-Like Training"* (Dr. GRPO / グループ標準偏差除算廃止, 2025)。
* **長文脈位置バイアス & リランカ**: Liu et al., *"Lost in the Middle: How Language Models Use Long Contexts"* (TACL 2024); `cl-nagoya/ruri-v3-reranker-310m`; `BAAI/bge-reranker-v2-m3`。
* **日本語 QA コーパス**: So et al., *JaQuAD* (2022); Kurihara et al., *JGLUE / JSQuAD* (LREC 2022); Ishii et al., *JEMHopQA* (COLING 2024); `bumbuboon/llm-course-final-2026` (Wikipedia コーパス)。

### 7.2 妥当性への脅威と本研究の限界（Limitations & Threats to Validity）
1. **単一乱数シード（`seed=42`）依存**: 主要モデル（`FooterFull_Seed42`, `Step15B`, `Step16`）は単一シードで学習されており、シード間の標準偏差（Run-to-run variance）の網羅測定は計算枠制約により未実施です。
2. **本番テストの小標本分散（$N=301$）と McNemar 検定の使い分け**: 1.3 節の通り単群 $95\%\text{CI}$ は $\pm 4.10\%$ であり、1.5〜4.5 問差は単群区間上では重なります。そのため本研究では同一問題セット上の対応のある McNemar 検定（ローカル 1,650 問で `Step 16 vs Step 14` が $p < 0.002$）および本番差分 20/21 問の構造解剖と 5-Fold OOF ゲートを組み合わせました。
3. **事後設定された OOF 閾値・重み**: Step 19c での `AxA` 重み `w_axa = 0.65` や Step 20a の括弧増加上限 `<= +0.001` は、Step 19b/19c の本番誤差解剖を受けて事後的に設計した監査ルールであり、完全に事前の交差検証外（Out-of-time）テストへの一般化保証ではありません。
4. **ドメイン前提**: 対象コーパスは日本語 Wikipedia の均質な百科事典チャンク群（記事タイトル単位の結合構造）に依存しており、法務文書・PDF 表・会話ログ等の非定型ドメインではチャンク設計や括弧・単位規約が異なります。

### 7.3 実践者が持ち帰れる 5-Step RAG 開発プレイブック
1. **リークゼロ 2 軸ベンチマークの先行構築**（記事単位重複＝0 の自然テスト＋合成難問を固定）
2. **小型（300M）専用 Cross-Encoder ＋ 有向ペア採点（`Pair-Primary-CE`）＋ スロット多様性選別（`KNIT`）** で検索想起率 `94%+` を固める
3. **末尾質問サンドイッチ（`p3_footer_sandwich`）＋ 長文全文 SFT** を生ベースモデルから 1 epoch 構築する
4. **本番と同一検索環境・正規化一致下での `Pass@k` 境界絞り込み On-policy GRPO** を回す
5. **同一 Init Basin の異なるデータ軌道モデルを `trim_p=0` 純線形 Soup** し、**文字数/括弧差分検査＋OOF ゲート通過時のみ昇格** させる

---

## 付録 A：初学者・ビジネス・自治体実務家向け 30 秒ガイド

| 用語 / 仕組み | かんたんな意味（たとえ話） | 実務（企業規定・自治体要綱等）への持ち帰り指針 |
| :--- | :--- | :--- |
| **2-Pass RAG ＋ Q2 (`NONE`)** | 1回調べて足りなければ追加検索キーワードを自動生成する「2段階探偵検索」 | 単純検索で解ける質問を邪魔せず（96.5% 停止）、複合質問だけ追加検索して社外秘閉域でも高精度を実現。 |
| **`chunk_id` 明記 ＋ 棄権制御** | 「答え」と「根拠ページ番号」を JSON で必須出力し、根拠ゼロ時は「特定できません」と回答 | 生成 AI 最大の壁「嘘の作り話（ハルシネーション）」を構造的に防ぎ、担当者が即座に裏取り確認できる。 |
| **`p3_footer_sandwich`（サンドイッチ法）** | 長い資料を読ませた **最後（末尾）** にもう一度質問文を書く工夫 | LLM を再学習しなくてもプロンプト配置を変えるだけで「長文末尾での問い忘れ」を大幅に減らせる即戦力テク。 |
| **WiSE-FT 純線形 Soup (`70:30`)** | 別角度で育てた 2 つの小型 AI の脳の重みを足して混ぜる無コスト合体技 | 推論時に 2 モデル動かす必要がないため、GPU 1 枚のまま応答速度を落とさず安定性と精度を両立できる。 |

---

## 付録 B：公開 Hugging Face リポジトリ ＆ 最終確定リビジョン台帳

| リポジトリ / アセット | 最終確定リビジョン（`main` / SHA） | 役割・ライセンス |
| :--- | :--- | :--- |
| [`haruaki-lab/qwen3.5-0.8b-rag-answerer`](https://huggingface.co/haruaki-lab/qwen3.5-0.8b-rag-answerer) | **`main`: `a44755578afa78531c3930bdfb83dc7f285579b2`**<br>*(旧 `2c2b132222a33b5a5c8cdb9a29323830bcf292ae` と完全バイナリ一致)* | **最終 Answerer (`Soup_16_70_15B_30`)**, Base: `Qwen/Qwen3.5-0.8B` (`2fc06364`, Apache-2.0) |
| [`haruaki-lab/qwen3.5-0.8b-rag-q2-generator`](https://huggingface.co/haruaki-lab/qwen3.5-0.8b-rag-q2-generator) | ルート (`Step 7 Q2 v2`): `18309929...`<br>`v4_assets/` (`Pair-Primary-CE` & `ltr_v4_bundle.pkl`): `8d3d71bb...` | Pass-2 クエリ生成器 ＋ **Step 13 Retrieval v4 資産一式 (`LTR_v4_KNIT_Slot33`)** |
| [`haruaki-lab/ruri-v3-reranker-310m-for-multihop`](https://huggingface.co/haruaki-lab/ruri-v3-reranker-310m-for-multihop) | `d2952349d95abc5d880009d0a3a01bd54905e768` | Fine-tuned Ruri Reranker (P2, `InfoNCE + 0.5*MarginMSE`) |
| [`haruaki-lab/bge-reranker-v2-m3-for-multihop`](https://huggingface.co/haruaki-lab/bge-reranker-v2-m3-for-multihop) | `2a9ce21a...` | Full Fine-tuned BGE-M3 Reranker (Step 13.1, 49,876 群) |

👉 講義・学会・実務向けの深掘り質疑応答は、対象に合わせて以下の 2 冊を参照してください：
* 初学者・非専門・実務家向けの解説＆切り返し：**[想定問答集 100 選（Q001〜Q100＋更問対策）](./08_FAQ_100_Questions_and_Followups.md)**
* AI 研究者・NLP/RL 専門家・大学院修士学生向け：**[専門家・大学院修士向け 技術問答集 100 選（Q01〜Q100）](./09_Expert_Graduate_QA_100.md)**
