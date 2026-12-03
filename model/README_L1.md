# P3 主要推薦方法：Baseline（P2 重現 + 固定權重 Hybrid）

> 這是 **L1／Gate 1 的研究紀錄**（原 `model/p3/README.md`，歷史路徑）。P3 的主要入口是 [`README.md`](README.md)。

狀態：**Gate 1 待驗收**。只用歷史資料（2012–2019）與驗證集（2020）；沒有讀取測試答案，沒有做正式測試。
Validation B 已被 P2 用過，**不是獨立測試集**。

後續：L2-A Multi-representation Benchmark（EASE、KG-PPR、Text embedding）見 [`README_L2.md`](README_L2.md)，結果在 `results/P3_L2/`。
L2-B Interaction-aware Adaptive Hybrid 見 [`README_L2B.md`](README_L2B.md)，結果在 `results/P3_L2B/`。
L2-C Learnable Hybrid（LightFM）與 Strong CF（Item-KNN、RP3beta、SLIM）見 [`README_L2C.md`](README_L2C.md)，結果在 `results/P3_L2C/`。
L2-D Feature-enhanced EASE 見 [`README_L2D.md`](README_L2D.md)，結果在 `results/P3_L2D/`。

**交接與總整理**：[`P3_HANDOFF.md`](P3_HANDOFF.md)（給 P4／P5 的 API、排名格式、指標定義、正式測試流程）、`P3_Final.ipynb`（最終展示）、`results/P3_Final/`（全部模型總表、raw vs processed、成本、稽核）。

## 方法

```
s(u, i) = α · Ĉ(u, i) + β · F̂(u, i) + γ · P̂(i)        α, β, γ ≥ 0，總和 1
```

| 分支 | 定義 | 資料來源 |
|---|---|---|
| C 內容 | 使用者歷史喜歡酒的特徵平均後做 L2，與候選酒做 cosine（uniform pooling，無 recency） | P2 `item_features`（raw 1007×1476／processed 1007×1403） |
| F Item-CF | 二元喜歡矩陣 R（10,024×1,007）的欄向量 cosine 得 S；候選酒對歷史喜歡酒的平均相似度 | P1 `history.csv` |
| P 熱門度 | `log(1 + HistoryLikes)` | P1 `catalog.csv`（2019 年底前） |

三個分支各自在「該題的候選酒」內做 min-max（最大減最小 ≤ 1e-12 時該分支全設 0），再加權相加；
依分數由高到低排序，同分時 WineID 小的在前（**暫定規則，待 P4 公布共用評估程式後替換**）。
流程圖：`results/P3/method_pipeline.svg`。

## 執行（專案根目錄）

```
python model/check_data_p3.py                 # 資料驗收（只看 history / validation）
python model/reproduce_p2.py                  # P3-V0：重現 P2 Content+Pop
python model/run_validation.py --stage all    # Stage A 調權重並凍結設定 → Stage B 評估
python model/predict.py                       # 用單題 API 重新輸出 M0 / M1 完整排名
python model/draw_pipeline.py                 # 流程圖
python -m pytest model/tests -q               # 48 個測試
```

環境：Python 3.13.5、numpy 2.1.3、scipy 1.15.3、pandas 2.2.3（P2 的 requirements 指定 pandas 3.1.1，本次未使用該版本）。
全部流程約 2 分鐘，CPU 即可，沒有隨機訓練；bootstrap 的 seed 為 0。

## 程式

| 檔案 | 內容 |
|---|---|
| `guard.py` | 執行期防護：任何開啟 `test_answers.jsonl` 或 `data/source/` 的動作都會丟出 `PermissionError` |
| `p3data.py` | 包裝 P1 loader：題目、候選遮罩、A/B 切分、索引對應 |
| `content.py`、`collaborative.py`、`hybrid.py` | 三個分支、正規化、融合、排序 |
| `predict.py` | `HybridRecommender`（單題 API）與批次分數矩陣；**不接觸答案** |
| `evaluate.py` | 暫定評估程式，唯一讀驗證答案的模組；拒絕 test |
| `tune.py`、`run_validation.py` | 66 組權重搜尋（只用 Validation A）、凍結設定、Stage B 全部分析 |
| `reproduce_p2.py` | 以 P2 原規則獨立重寫並與 P2 結果逐格比對 |
| `check_data_p3.py` | P3 專用資料驗收 |
| `P3_Baseline.ipynb` | 展示用，只呼叫上述模組與讀結果檔 |

## 實驗協定

1. **Stage A**：只用 Validation A（題號奇數，2,268 題）。α、β、γ ∈ {0, 0.1, …, 1}、總和 1，共 66 組；以 NDCG@10 → HR@10 → MRR → 最小 (a,b,c) 的固定順序選擇。
   - 嚴格控制實驗的共同權重：在 **raw** Hybrid、α ≥ 0.1 的組合中選出，寫入 `candidate_config.json` 並記錄 SHA256。
2. **Stage B**：先核對設定檔 SHA256，才讀 Validation B（題號偶數，2,267 題）的答案並評估。之後算出的任何數字都不回頭改設定。
3. **M0 vs M1**：Item-CF、熱門度、權重、候選、排序規則、評估全部相同，只換特徵矩陣（raw ↔ processed default）。
4. 各自調參與 P2 tuned 特徵的結果另列（`separately_tuned`、`extra_p2_tuned_features`），不與嚴格控制實驗混用。

## 結果（Validation B，n = 2,267，共同評估程式）

凍結的共同權重：**α = 0.2、β = 0.6、γ = 0.2**。

| 模型 | HR@10 | NDCG@10 | MRR | Tail NDCG@10 | Coverage@10 | Top-10 tail 比例 |
|---|---:|---:|---:|---:|---:|---:|
| B0 MostPop | 0.1195 | 0.0555 | 0.0523 | 0.0000 | 0.020 | 0.000 |
| B1 Item-CF | 0.2078 | 0.1034 | 0.0897 | 0.0035 | 0.648 | 0.052 |
| Content raw | 0.0723 | 0.0380 | 0.0379 | 0.0133 | 0.694 | 0.450 |
| Content processed | 0.0869 | 0.0467 | 0.0453 | 0.0169 | 0.752 | 0.465 |
| B2 Content+Pop raw（β=1.0） | 0.1539 | 0.0777 | 0.0695 | 0.0012 | 0.175 | 0.005 |
| B2 Content+Pop processed（β=1.5） | 0.1672 | 0.0840 | 0.0755 | 0.0000 | 0.170 | 0.003 |
| **M0 Hybrid raw** | 0.2034 | 0.1018 | 0.0890 | 0.0028 | 0.425 | 0.022 |
| **M1 Hybrid processed** | 0.2056 | 0.1042 | 0.0916 | 0.0043 | 0.457 | 0.027 |

嚴格控制比較 M1 − M0（paired bootstrap，2,000 次，95% CI）：

| 切片 | n | NDCG@10 差 | 95% CI |
|---|---:|---:|---|
| Overall | 2,267 | +0.0024 | [−0.0015, +0.0063] |
| Head | 1,692 | +0.0027 | [−0.0027, +0.0082] |
| Tail | 575 | +0.0015 | [+0.0002, +0.0033] |
| History 3–4 | 712 | +0.0054 | [−0.0013, +0.0124] |
| History 5–6 | 598 | −0.0036 | [−0.0124, +0.0051] |
| History 7–9 | 508 | +0.0051 | [−0.0034, +0.0141] |
| History 10+ | 449 | +0.0026 | [−0.0058, +0.0106] |

要照實說的幾件事：

- **資料處理在 Hybrid 裡的效果很小，整體差異的信賴區間包含 0。** 只看內容分支時 processed 明顯較好（Content：+0.0087，CI [+0.0022, +0.0148]），但內容分支在融合中只占 0.2，效果被稀釋。
- **Hybrid 沒有明顯贏過單獨的 Item-CF**：M1 − Item-CF = +0.0008，CI [−0.0034, +0.0047]。
- **拿掉內容分支幾乎不影響整體分數**（M1：+0.0001，CI [−0.0044, +0.0043]），只在 tail 答案上有小幅差異（+0.0025，CI [+0.0006, +0.0048]）。拿掉 Item-CF 則掉 0.0276。目前的準確度主要來自 Item-CF。
- **Tail 幾乎推不到**：tail 答案的 HR@10 只有約 1%，所有含熱門度或 Item-CF 的模型都一樣。
- 各自調參時 processed 在 A 上選到 (0.2, 0.4, 0.4)，在 B 上反而略低於共同權重（0.1027 vs 0.1042），coverage 也從 0.457 降到 0.229。
- Validation A 上 M1 − M0 只有 +0.0003。

## P2 重現（P2 原規則）

105 個比對格中 99 格與 P2 已提交的表完全相同；其餘 6 格都在「content: raw」，差 0.0001–0.0002。
P2 原腳本在隔離副本中原封不動重跑也得到同樣的 6 格差異，而 P3 的獨立重寫與該重跑結果 105 格全部一致。
調出的欄位權重與 β（raw 1.0／processed 1.5／tuned 1.5）與 P2 相同。
可能原因：raw one-hot 特徵有大量幾乎同分的候選（B 的 2,267 題中有 1,584 題在答案分數 ±1e-5 內有其他候選），
float32 矩陣乘法在不同平台（P2：Windows/AMD；本次：Linux/Intel）的捨入不同，會改變悲觀排名下的同分計數。
對後續比較沒有影響：正式比較全部在共同評估程式（float64、WineID 同分規則）下重算。

## 與任務說明不一致之處

| 項目 | 實際情況 | 處理 |
|---|---|---|
| 工作目錄有 45 個「已修改」檔 | 只有換行差異（index 是 LF，工作目錄是 CRLF），內容相同 | 沒有更動；commit 只加入 `model/`、`results/P3/` |
| `data/dataset/SHA256SUMS` 驗證 | 工作目錄因 CRLF 直接算會不符；折回 LF 後與 git blob、SHA256SUMS 皆相符 | `check_data_p3.py` 兩種都驗；只涵蓋允許讀取的檔案 |
| `data/check_data.py` | 會讀含 2020–2021 的原始評分與 test answers | **未執行**，改用 `check_data_p3.py`（45 項全過） |
| `EDA/check_features.py` | 在隔離副本執行：19 項中 18 項通過；「重建後位元組相同」不通過，原因是 npz 容器位元組不同，陣列內容完全相同 | 記錄，不影響特徵 |
| 候選數 | 驗證集為 852–908（846 是測試集下限） | 依實際資料 |
| P4 評估程式 | 尚未存在 | `evaluate.py` 為暫定版，同分規則為 WineID 遞增 |

## 輸出（`results/P3/`）

| 檔案 | 內容 |
|---|---|
| `data_acceptance.json` | 資料驗收結果 |
| `reproduction_results.csv`、`reproduction/` | P2 原值／原腳本重跑／P3 重寫與差值 |
| `validation_grid_search.csv` | Stage A：66 組 × 3 種特徵，只有 Validation A |
| `candidate_config.json`、`.sha256` | 凍結的設定 |
| `validation_results.csv`、`validation_slice_results.csv` | 主表與切片（A／B／all） |
| `bootstrap_results.json` | paired bootstrap |
| `validation_ablation_results.csv` | 分支消融（固定權重、依原比例重新正規化） |
| `validation_popularity_sensitivity.csv` | γ 由 0 到 1 的整體／tail／coverage |
| `validation_grid_search_B_postfreeze.csv` | 凍結後才算的 B 網格，僅供觀察 |
| `per_question_metrics.csv.gz` | 每個模型、每題的答案名次與指標 |
| `validation_top10.csv.gz` | 14 個模型每題 Top-10 |
| `validation_score_components.csv.gz` | 每題「8 個正式模型 Top-10 聯集 + 答案」的分支分數（原始與正規化）及 M0／M1 名次 |
| `cost_log.json`、`experiment_manifest.json` | 成本、環境、輸入與輸出雜湊 |
| `rankings/`（未提交，98 MB） | 14 個模型的完整候選排名；`run_validation.py --stage B` 可重建，gzip 以 mtime=0 寫出，雜湊在 manifest |
| `cache/`（未提交） | Item 相似度矩陣（key = history 雜湊 + 索引 + 參數）與完整分數矩陣 |

## 成本

| 項目 | 時間 |
|---|---:|
| 讀取 P2 特徵（raw／processed） | 約 0.02 秒 |
| 建 R 與 item 相似度矩陣 | 約 0.1 秒 |
| 權重搜尋（3 種特徵 × 66 組，一次性） | 約 6 秒 |
| 單題推薦（含排序約 900 個候選） | 平均約 1 毫秒，p95 約 1–2 毫秒 |

無 GPU、無 LLM、無付費 API。數字隨機器變動，以 `cost_log.json` 為準。

## 尚未解決

- 同分規則、排名檔格式與指標定義需與 P4 確認後換成共用評估程式重算。
- Tail 推薦幾乎為零；內容分支在融合後貢獻不明顯。
- 測試集尚未使用；最終設定鎖定後才由 P4 統一評估。
