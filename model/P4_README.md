# 基準方法與共用實驗評估（P4）

本文件說明 P4 負責的**基準方法（Baselines）**、**全組共用評估與格式檢查程式**，以及已鎖定模型設定後的**正式 Test Set（2021 年，n = 4,079）**統一評測結果與交接路徑。

> **防洩漏與正式測試說明**
> - 所有模型僅使用 P1 `data/dataset/history.csv`（2012–2019，`Liked == 1`）與 `wines.csv` / `catalog.csv` 建置。
> - P4 補實作的 Baseline 超參數皆僅於 **Validation A（奇數題）** 選出，於 Validation B 預演驗證，鎖定後再於 **Test Set（2021）只評測一次**。
> - 排名生成階段與答案評分階段採**雙行程隔離**：`p4_check.py` 與 `run_p4.py` 的 Stage 1 皆不讀取任何答案檔；唯有 Stage 2 呼叫 `p4_evaluate.py --allow-test` 才開啟 `test_answers.jsonl`。

---

## 1. 檔案一覽

| 檔案 | 職責 |
|---|---|
| `model/p4_baselines.py` | 補實作課程第 8 講與作業投影片提及、但 P3 未涵蓋的經典 Baseline：`UserCF`、`BPR_MF`（另附 `PureSVD`、`Random` 供驗證對照） |
| `model/p4_check.py` | 專職**格式檢查與統一排序規則**（不讀答案）：分數量化至 `1e-9`、同分 `WineID` 遞增、JSONL.gz 逐位元可重現讀寫、候選集排列驗證 |
| `model/p4_evaluate.py` | 專職**指標計算與統計評測**：HR@10、NDCG@10、MRR、MRR@10、Head/Tail 與歷史長度分群、Coverage@10、TailShare@10、Paired Bootstrap 95% CI 與 Holm-Bonferroni 校正 |
| `model/run_p4.py` | 一鍵執行入口：整合 P4 Baselines（`UserCF`、`BPR_MF` × 3 seeds）與 P3 全部 11 個候選模型，執行格式檢查、成本計時與統一評測 |
| `model/run_p4_baselines_val.py` | P4 新 Baselines 在 Validation A（調參）與 Validation B（探索對照）的驗證腳本 |
| `model/tests/test_p4_evaluate.py` | 7 項單元測試（排序量化、NaN 防呆、候選排列檢查、指標公式、Test 防誤開鎖、Bootstrap 與 Holm 校正） |

---

## 2. 共用評估規則（回覆 `model/P3_HANDOFF.md` 第 9 節）

| 項目 | P4 定案規則 |
|---|---|
| 候選集合 | 嚴格使用 P1 `catalog.csv`（911 支）扣掉該題 `exclude`，每題皆由 `p4_check.py` 驗證為精確排列 |
| 排序與同分規則 | 排序前先以 `np.round(scores, 9)` 量化分數（消除 MKL / OpenBLAS 浮點捨入差異），再依**分數降冪、同分 `WineID` 升冪**排序 |
| Ranking Schema | 沿用 `rankings_<split>_<model>.jsonl.gz`（每題一行完整候選排名，gzip `mtime=0`），不強制輸出 `scores` 欄位 |
| 主要準確性指標 | **HR@10**（`1[rank ≤ 10]`）、**NDCG@10**（`1 / log2(rank + 1)` if `rank ≤ 10` else `0`，單一正解 IDCG = 1） |
| 輔助與曝光指標 | **MRR**（完整排名 `1 / rank`）、**MRR@10**、**Coverage@10**（Top-10 聯集占 911 比例）、**TailShare@10**（Top-10 中 tail 酒比例） |
| 分群切片（§7.2） | `overall`、`head items`、`tail items`（依正解酒款在 P1 `catalog.csv` 的 `PopGroup`）、使用者歷史長度 `3–4`、`5–6`、`7–9`、`10+` |
| 統計檢定 | Paired Bootstrap（2,000 次重抽、seed=0、百分位 95% CI 與雙尾 p 值）＋ **Holm-Bonferroni** 多重比較校正（α = 0.05） |
| 隨機模型不確定性 | `BPR_MF` 固定 3 組隨機種子（`seed = 0, 1, 2`）回報 `mean ± std` |

---

## 3. P4 補實作之 Baseline 與選擇理由（對應 §4.2、§6.2）

| Baseline | 方法家族（對應第 8 講） | 資料處理（§4.2） | 鎖定設定（Validation A 選出） | 選擇理由（§6.2） |
|---|---|---|---|---|
| `MostPop`（P3 已實作） | 非個人化統計 | 計算 2012–2019 `HistoryLikes` 取 `log(1 + n_i)` | 無超參數 | 非個人化下界，確認模型是否學到個人偏好 |
| `UserCF`（P4 實作） | 鄰居型協同過濾（P6） | 由 `history.csv` 建立二元喜歡矩陣 `R`（`Liked == 1`），列做 L2 正規化並排除自身相似度 | `cosine, top_k=200, shrink=0.0` | 經典使用者協同過濾強基準；與 `ItemCF` 整體接近，但能清楚對照純互動模型在冷門酒上的盲點 |
| `BPR_MF`（P4 實作） | 隱式回饋矩陣分解（P7–8、作業投影片 P13） | 由二元喜歡矩陣 `R` 抽樣 `(u, i+, i-)` 三元組做 mini-batch SGD | `d=64, lr=0.05, reg=0.02, epochs=50`（3 seeds） | 助教投影片明確列舉之經典隱式回饋 MF 基準，並可量測隨機初始化之 `mean ± std` |
| `Content_Raw` vs `Content_Processed` | 純內容式控制變因組（P9） | 固定同一 cosine 模型，僅切換 P2 `raw`（1,476 維 one-hot）與 `processed`（1,403 維正規化/階層/IDF/欄位平衡） | 預設權重（無調參） | 嚴格控制變因比較，直接驗證 P2 資料前處理對推薦與冷門酒的效果 |

---

## 4. 執行方式

從專案根目錄執行（Python 3.12+，需 `numpy`、`scipy`、`pandas`、`scikit-learn`、`pytest`）：

```bash
# 1. 執行 P4 單元測試（7 項）
python -m pytest model/tests/test_p4_evaluate.py -v

# 2. 單獨檢查排名檔格式與候選排列（不讀答案）
python model/p4_check.py --split val --rankings <dir>/rankings_val_*.jsonl.gz

# 3. 驗證集預演（安全，不碰 Test Set）
python model/run_p4.py --split val --val-half B

# 4. 正式 Test Set 評測（鎖定後僅執行一次）
python model/run_p4.py --split test --allow-test
```

---

## 5. 正式 Test Set 主結果摘要（2021 年，n = 4,079，Tail 題數 = 1,078）

完整檔案位於 `results/P4/test/`：

| 來源 | 模型 | HR@10 | NDCG@10 | MRR | Head NDCG | Tail NDCG | Tail 命中 | Coverage@10 | 總離線成本(秒) | 單題推論(毫秒) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| P3 | `MostPop` | 0.1103 | 0.0501 | 0.0492 | 0.0681 | 0.0000 | 0 | 2.1% | 0.02 | 0.11 |
| P4 | `BPR_MF` (3 seeds) | 0.1902 ± 0.0049 | 0.0908 ± 0.0033 | 0.0795 | 0.1234 | 0.0001 | 0.3 | 17.6% | 4.08 | 0.002 |
| P4 | `UserCF` | **0.2135** | 0.1060 | 0.0909 | 0.1439 | 0.0006 | 2 | 19.4% | 0.01 | 0.09 |
| P3 | `ItemCF` | 0.2072 | 0.1046 | 0.0923 | 0.1410 | 0.0035 | 9 | 76.1% | 0.005 | 0.14 |
| P3 | `EASE` | 0.2113 | 0.1073 | 0.0937 | **0.1455** | 0.0008 | 2 | 23.7% | 0.02 | 0.14 |
| P3 | `Content_Raw` | 0.0716 | 0.0379 | 0.0382 | 0.0473 | 0.0118 | 30 | 75.4% | 0.47 | 0.89 |
| P3 | `Content_Processed` | 0.0887 | 0.0458 | 0.0438 | 0.0540 | **0.0230** | **48** | 80.6% | 0.47 | 0.39 |
| P3 | `FixedHybrid_Raw` | 0.2037 | 0.1029 | 0.0908 | 0.1392 | 0.0019 | 4 | 54.7% | 0.47 | 0.94 |
| P3 | `FixedHybrid_Processed` | 0.2133 | 0.1061 | 0.0922 | 0.1430 | 0.0034 | 9 | 57.4% | 0.47 | 0.43 |
| P3 | `FE_EASEmax_Raw` (ρ=0.3) | 0.2101 | **0.1075** | **0.0939** | 0.1449 | 0.0035 | 10 | 55.9% | 0.49 | 0.15 |
| P3 | `FE_EASEmax_Processed` (ρ=0.3) | 0.2106 | 0.1070 | 0.0932 | 0.1433 | 0.0059 | 17 | 61.8% | 0.49 | 0.14 |
| P3 | `FE_EASE_Raw` (ρ=3) | 0.1844 | 0.0959 | 0.0850 | 0.1237 | 0.0186 | 36 | **93.3%** | 0.49 | 0.14 |
| P3 | `FE_EASE_Processed` (ρ=3) | 0.1589 | 0.0780 | 0.0702 | 0.0983 | 0.0215 | 45 | 90.1% | 0.49 | 0.14 |

*註：用到 P2 特徵之模型總離線成本均已計入 P2 前處理時間 0.47 秒；全部實驗皆於單機 CPU 完成，未使用 GPU、LLM 或付費 API。*

### 控制變因（Processed vs. Raw）顯著性檢定摘要（Test Set）

| 配對比較 | 指標 | 差值（Processed − Raw） | 95% Bootstrap CI | Holm 校正 p 值 | 判定 |
|---|---|---:|---|---:|---|
| `Content_Processed` vs `Content_Raw` | NDCG@10 | +0.0079 | [+0.0032, +0.0127] | 0.024 | **顯著提升**（Tail 命中 30 → 48） |
| `Content_Processed` vs `Content_Raw` | HR@10 | +0.0172 | [+0.0091, +0.0260] | <0.001 | **顯著提升** |
| `FixedHybrid_Processed` vs `FixedHybrid_Raw` | HR@10 | +0.0096 | [+0.0027, +0.0162] | 0.024 | **顯著提升**（Tail 命中 4 → 9） |
| `FixedHybrid_Processed` vs `FixedHybrid_Raw` | NDCG@10 | +0.0032 | [+0.0003, +0.0060] | 0.224 | CI 不含 0，Holm 後未達 0.05 |
| `FE_EASEmax_Processed` vs `FE_EASEmax_Raw` | NDCG@10 | −0.0006 | [−0.0023, +0.0011] | 1.000 | 整體無差異（Tail 命中 10 → 17） |
| `FE_EASE_Processed` vs `FE_EASE_Raw` (ρ=3) | NDCG@10 | −0.0179 | [−0.0215, −0.0144] | <0.001 | 整體顯著下降（Tail 命中 36 → 45） |

---

## 6. 給 P5、I1、W1 的交付檔案清單（`results/P4/test/`）

| 檔案 | 內容與用途 | 接收角色 |
|---|---|---|
| `main_results_test.csv` | 正式 Test Set 全模型主成績表（含 `BPR_MF` 3-seed 平均 ± 標準差） | I1（總表）、W1（摘要/結論）、P4（§7.1） |
| `slice_results_test.csv` | 各模型在 `overall`、`head`、`tail` 及歷史長度 `3–4 / 5–6 / 7–9 / 10+` 的分群成績 | P5（§7.2 分群分析） |
| `pairwise_stats_test.csv` | 16 組配對比較的 Bootstrap 95% CI 與 Holm 校正 p 值（NDCG@10 & HR@10） | P4（§7.1）、P5（§7.2） |
| `cost_summary_test.csv` | 各模型離線建置、P2 前處理與單題推論時間成本 | P5（§8.1 成本分析） |
| `per_question_test.csv.gz` | 全部 4,079 題的逐題正解名次、HR@10、NDCG@10、MRR 與 Top-10 酒單 | P5（§8.2 案例研究與錯誤分析） |
| `bpr_mf_multiseed_test.json` | `BPR_MF` 3 個隨機種子的詳細平均與標準差 | P4（§7.1）、I1 |
