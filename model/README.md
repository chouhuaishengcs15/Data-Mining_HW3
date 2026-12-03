# 推薦方法（P3）

本資料夾是 P3 的推薦模型、實驗與交接材料。P4、P5 與其他組員從這份文件開始讀即可，不需要先理解全部研究迭代。

> **目前狀態（請先看）**
> - 所有數字都是 **Validation（2020）結果**，不是正式 Test 成效。Test（2021）尚未使用，test answers 從未被讀取。
> - **正式主要方法與最終設定尚未鎖定**，由組員共同決定。下面列的是「候選模型」。
> - 共用評估程式（P4）尚未提供；本資料夾的 `evaluate.py` 是 P3 的暫定版，同分規則也是暫定。

| 我想… | 看這裡 |
|---|---|
| 直接跑模型、產生排名 | [3. Quick Start](#3-quick-start) |
| 知道每個模型怎麼算 | [2. Implemented Models](#2-implemented-models) |
| 接 P4 評估／P5 案例 | [7. P4／P5 Handoff](#7-p4p5-handoff)、[`P3_HANDOFF.md`](P3_HANDOFF.md) |
| 看一題完整的輸入輸出 | [4. Input／Output Example](#4-inputoutput-example)、[`P3_Final.ipynb`](P3_Final.ipynb) |
| 看全部實驗結果 | [6. Experimental Results](#6-experimental-results)、[`results/P3_Final/`](../results/P3_Final/) |
| 看每一輪研究紀錄 | [8. 研究紀錄](#8-研究紀錄與檔案對照) |

---

## 1. Recommendation Task

**資料**：X-Wines Slim（1,007 支酒、約 15 萬筆評分），由 P1 清理並切分，P3 只透過 P1 的 loader（`data/load_data.py`）讀取。

**時間切分**（P1 固定，P3 沒有重切）

| 部分 | 期間 | 用途 | P3 是否使用 |
|---|---|---|---|
| History | 2012–2019 | 模型建置的唯一資料來源：105,143 筆評分、57,696 筆喜歡、10,024 位使用者 | 是 |
| Validation | 2020 | 4,535 題；**A = 題號奇數（2,268 題）用來選設定，B = 題號偶數（2,267 題）在設定凍結後評估** | 是 |
| Test | 2021 | 正式測試 | **否**（尚未使用） |

**Positive feedback**：評分 ≥ 4 視為「喜歡」（P1 的 `Liked == 1`）。沒有喜歡紀錄不等於不喜歡。

**一題的輸入與輸出**

| | 內容 |
|---|---|
| Model Input | `history`：該使用者在切分日之前喜歡的 WineID；`candidates`：要排序的酒 |
| Model Output | 全部候選的完整排名（每個候選恰好一次，由好到壞）與對應分數 |
| Ground Truth | 該使用者在目標年份喜歡的一支酒（每題一個正解），只由評估程式讀取 |

**Candidate filtering**：候選 = P1 `catalog.csv` 的 911 支酒，扣掉該題的 `exclude`（使用者已評分過的酒）。驗證集每題 852–908 個候選，正解一定在候選內。
`exclude` **只用來遮罩候選**，不當作偏好訊號、模型輸入或熱門度統計。

**完整排名規則**：分數由高到低；分數相同時 WineID 小的在前（暫定，待 P4 確認）。

**禁止的 Data Leakage**

- 模型建置只用 `history.csv`（2019 年底前）；不使用 2020–2021 的互動。
- 超參數只用 Validation A 選；不用 Validation B 或 Test 選型。
- 驗證答案只在 `evaluate.py` 讀取，不進入任何模型的訓練或計分。
- `guard.py` 在執行期阻擋開啟 `test_answers.jsonl` 與 `data/source/`（原始完整評分）；有單元測試。

---

## 2. Implemented Models

符號：`R` = 二元喜歡矩陣（10,024 使用者 × 1,007 酒，只用 History）；`H(u)` = 使用者喜歡的酒；`x_i` = P2 的酒款特徵向量（每列 L2 範數為 1）；`n_i` = 酒 `i` 在 History 的喜歡數。
Validation 欄位為 **Validation B**（n = 2,267）的 HR@10／NDCG@10／tail 命中題數（共 575 題 tail 答案）。名稱是 `recommend.build("名稱")` 用的字串。

### 2.1 MostPop — `MostPop`

- **概念**：推薦最多人喜歡的酒，所有使用者的排名相同。
- **資料**：`catalog.csv` 的 `HistoryLikes`。
- **分數**：`s(i) = log(1 + n_i)`
- **程式**：`hybrid.log_popularity`、`recommend.py`
- **超參數**：無。
- **推論**：查表後排序。
- **Validation**：0.1195／0.0555／0 題。
- **優點**：最簡單的基準。**限制**：沒有個人化；推不到任何 tail 酒（Coverage@10 = 0.020）。

### 2.2 Item-based Collaborative Filtering — `ItemCF`

- **概念**：喜歡同一批酒的人也喜歡的酒。
- **資料**：`R`。
- **分數**：`S[j,i] = c_ji / sqrt(n_j · n_i)`（`c_ji` = 同時喜歡 j 與 i 的人數）；`s(u,i) = mean_{j∈H(u)} S[j,i]`
- **程式**：`collaborative.py`
- **超參數**：無（不取 top-K、不做 shrinkage）。
- **推論**：取出使用者喜歡的酒在 `S` 中的列，對候選取平均，排序。
- **Validation**：0.2078／0.1034／6 題。
- **優點**：沒有超參數、建置 0.1 秒、整體準確度與最佳模型的差距在信賴區間內、覆蓋率高（0.648）。
  **限制**：冷門酒的共現資料少，tail 答案很難命中。

### 2.3 Content-based Filtering — `Content_Raw`、`Content_Processed`

- **概念**：推薦與使用者喜歡的酒在屬性上相似的酒。
- **資料**：P2 的 item feature（`EDA/processed/item_features_{raw,processed}.npz`）。raw = 原始欄位 one-hot（1,476 維）；processed = P2 處理後（1,403 維：食物正規化、階層、IDF、欄位平衡）。
- **分數**：`p_u = L2( mean_{j∈H(u)} x_j )`；`s(u,i) = p_u · x_i`
- **程式**：`content.py`
- **超參數**：無（processed 使用 P2 的預設欄位權重）。
- **推論**：平均、正規化、一次矩陣乘向量、排序。
- **Validation**：raw 0.0723／0.0380／16 題；processed 0.0869／0.0467／19 題。
- **優點**：不依賴其他使用者，能推到冷門酒；processed 相對 raw 有明確改善（+0.0087，95% CI [+0.0022, +0.0148]，A、B 兩半一致）——這是 P2 資料處理效果最清楚的證據。
  **限制**：整體準確度約為 Item-CF 的一半。

### 2.4 EASE — `EASE`

- **概念**：用閉式解學一個 item–item 權重矩陣，讓每支酒由其他酒重建（Steck, WWW 2019）。
- **資料**：`R`。
- **分數**：`G = RᵀR + λI`，`P = G⁻¹`，`B_ij = −P_ij / P_jj`（`B_jj = 0`）；`s(u,i) = Σ_{j∈H(u)} B[j,i]`
- **程式**：`ease.py`
- **超參數**：λ = 300，在 Validation A 上由 {1, 10, 30, 100, 300, 1000} 選出（[`results/P3_L2/candidate_config.json`](../results/P3_L2/candidate_config.json)）。
- **推論**：對使用者喜歡的酒在 `B` 中的列求和，排序。
- **Validation**：0.2157／0.1078／1 題。
- **優點**：整體 NDCG@10 最高的 CF 模型之一，建置 0.03 秒。
  **限制**：相對 Item-CF 的整體優勢在 B 上的區間包含 0（+0.0044 [−0.0003, +0.0090]）；明顯偏向熱門酒（Coverage@10 = 0.209，tail 幾乎為 0）。

### 2.5 Fixed Hybrid — `FixedHybrid_Raw`、`FixedHybrid_Processed`

- **概念**：把內容、Item-CF、熱門度三個分數用固定權重相加。
- **資料**：`R`、P2 特徵、`HistoryLikes`。
- **分數**：三個分數各自在**該題候選內** min-max 到 [0, 1]（最大減最小 ≤ 1e-12 時該分支設為 0），再 `s = 0.2·Ĉ + 0.6·F̂ + 0.2·P̂`
- **程式**：`hybrid.py`、`predict.py`
- **超參數**：α/β/γ = 0.2/0.6/0.2，在 Validation A 上由 66 組權重選出，raw 與 processed 共用（[`results/P3/candidate_config.json`](../results/P3/candidate_config.json)）。
- **推論**：三個分支計分 → 各自 min-max → 加權 → 排序。
- **Validation**：raw 0.2034／0.1018／4 題；processed 0.2056／0.1042／6 題。
- **優點**：直觀、可解釋每個分支的貢獻。
  **限制**：沒有明顯贏過單獨的 Item-CF（+0.0008 [−0.0034, +0.0047]）；processed 相對 raw 的差異區間包含 0。

### 2.6 Feature-enhanced EASE（CEASE 式改編）— `FE_EASEmax_*`、`FE_EASE_*`

- **概念**：把酒款 metadata 直接放進 EASE 的學習問題：每個特徵當成一個「虛擬使用者」，喜歡帶有該特徵的酒。
- **資料**：`R`、P2 特徵 `X`。
- **分數**：`G = RᵀR + η·X·Xᵀ + λI`，其餘與 EASE 相同。尺度規則 `η = ρ · mean(diag RᵀR) / mean(diag XXᵀ)`；ρ = 0 就是原始 EASE。
- **程式**：`fease.py`
- **超參數**：λ = 300（沿用 EASE）；ρ 在 Validation A 上選（[`results/P3_L2D/candidate_config.json`](../results/P3_L2D/candidate_config.json)）：
  - `FE_EASEmax_Raw`／`FE_EASEmax_Processed`：**ρ = 0.3**（整體 NDCG 最高）。
  - `FE_EASE_Raw`／`FE_EASE_Processed`：**ρ = 3**（在整體損失容忍範圍內 tail 最高）。
- **推論**：與 EASE 相同。
- **Validation**：ρ = 0.3 raw 0.2139／0.1083／9 題、processed 0.2139／0.1080／9 題；ρ = 3 raw 0.1959／0.0975／22 題、processed 0.1663／0.0792／21 題。
- **優點**：ρ = 0.3 的整體與 EASE 相同，tail 與覆蓋率較好；ρ = 3 是所有模型中唯一明顯提高 tail 命中的 hybrid。成本與 EASE 相同。
  **限制**：ρ = 3 的整體損失（−0.0059）略超過預設容忍值 0.005；ρ = 0.3 相對 Item-CF 的優勢在 A、B 兩半不一致；沒有 processed 優於 raw 的證據。
- **命名說明**：這是 collective-EASE（CEASE，Jeunen et al. 2020）只用 item side information 的形式，也就是 FEASE 論文（arXiv:2504.02288）相關工作中的式 (6)。**它不是 FEASE 的重現**（FEASE 另有使用者屬性與冷啟動先驗項，本實作沒有）。

### 2.7 其他做過的模型（不在候選名單，結果完整保留）

| 模型 | 一句話 | 程式 | Validation B：NDCG@10／tail 命中 | 結論 | 詳細紀錄 |
|---|---|---|---|---|---|
| KG-PPR（raw／processed） | 酒–屬性知識圖譜上的 Personalized PageRank | `kg.py` | 0.0363／26、0.0355／23 | 整體弱、tail 與覆蓋率最高；processed 沒有改善 | [`README_L2.md`](README_L2.md) |
| Text embedding（raw／processed） | 酒卡文字用凍結的 e5-small-v2 編碼後取 cosine（沒有生成式 LLM） | `textcards.py`、`text_encode.py` | 0.0373／13、0.0368／16 | 不優於特徵向量；processed 沒有改善 | [`README_L2.md`](README_L2.md) |
| Adaptive hybrid | 依候選酒的喜歡數調整 CF 與內容的權重 | `adaptive.py` | 0.1048／6 | 未達預設標準；曝光增加但命中沒有 | [`README_L2B.md`](README_L2B.md) |
| LightFM（LF0／LF1／LF2） | 由互動學習 metadata embedding | `lightfm_train.py` | 0.0982／1、0.0919／3、0.0947／5.3 | 低於 Item-CF；沒有有效利用 P2 特徵 | [`README_L2C.md`](README_L2C.md) |
| Item-KNN（tuned） | Item-CF 加 asymmetric cosine、top-K、shrinkage | `neighbors.py` | 0.1038／1 | 與 Item-CF 無差別，tail 變差 | [`README_L2C.md`](README_L2C.md) |
| RP3beta | 使用者–酒二部圖上的三步隨機遊走 | `neighbors.py` | 0.1063／1 | 與 EASE 無差別；覆蓋率 0.705 | [`README_L2C.md`](README_L2C.md) |
| SLIM-ElasticNet | 稀疏的 item–item 線性模型 | `neighbors.py` | 0.1061／3 | 與 EASE 無差別 | [`README_L2C.md`](README_L2C.md) |

---

## 3. Quick Start

以下指令都從 **repository 根目錄**執行，並已在乾淨的 checkout 與全新的虛擬環境中實際跑過（Python 3.13.5，Linux／WSL2）。

> **數值環境提醒**：已提交的結果是用 Anaconda 的 numpy（MKL）產生的。用下面的 `pip` 環境（numpy 底層是 OpenBLAS）時，
> 9 個候選模型的排名與已提交結果**逐題完全相同**；只有純內容模型不同：`Content_Raw` 有 424／4,535 題的正解名次不同
> （Validation B 的 NDCG@10 0.0380 → 0.0383），`Content_Processed` 有 8 題不同（0.04665 → 0.04664）。原因與量測見 7 的「已知限制」。

### 3.1 安裝

```bash
python -m venv .venv
source .venv/bin/activate                 # Windows: .venv\Scripts\activate
pip install -r model/requirements.txt
```

`model/requirements.txt` 只含主要模型、測試與 notebook 需要的套件（numpy、scipy、pandas、scikit-learn、matplotlib、pytest、nbformat、nbconvert、ipykernel）。
LightFM 與文字編碼的額外依賴**分開**列在 [`requirements-optional.txt`](requirements-optional.txt)，只有要重新訓練 LightFM 或重新編碼酒卡時才需要；它們的輸出已提交在 `results/`，不裝也能跑其餘全部內容。

### 3.2 檢查 P1／P2 資料

```bash
python model/check_data_p3.py
```

45 項檢查（History、catalog、wines、validation 題目與答案、P2 特徵、WineID 對應）；只看 History 與 Validation。

### 3.3 執行推薦（單題示範）

```bash
python model/recommend.py --list
python model/recommend.py --model ItemCF --question val_00050 --top 10
```

印出該題的 Top-10（WineID、分數、酒名）。只讀題目，不讀答案。

Python API：

```python
import sys; sys.path.insert(0, "model")
import recommend
from p3data import load_questions            # P1 的 loader

rec = recommend.build("ItemCF")              # 名稱見 2. 或 recommend.CANDIDATES
q = load_questions("val")[49]                # val_00050
candidates = recommend.candidate_ids(q)      # catalog 扣掉 q["exclude"]
ranked_ids, scores = rec.recommend(q["history"], candidates)
print(ranked_ids[:10], scores[:10])
```

### 3.4 產生 Validation 完整排名

```bash
python model/export_rankings.py --model ItemCF --split val --out /tmp/p3_rankings
python model/export_rankings.py --model all    --split val --out /tmp/p3_rankings   # 11 個候選，約 80 MB、3 分鐘
```

輸出 `rankings_val_<model>.jsonl.gz`（格式見第 7 節）。`--split test` 需要 `--approved-by-peter`，否則程式拒絕執行；**正式測試前不要使用**。

### 3.5 Validation 評估

```bash
python model/evaluate.py --rankings /tmp/p3_rankings/rankings_val_ItemCF.jsonl.gz
```

先檢查每題排名恰為候選集合的一個排列，再印出 Validation A／B 的 HR@10、NDCG@10、MRR、head／tail NDCG 與 tail 命中數。
ItemCF 應得到 Validation B：HR@10 0.207764、NDCG@10 0.103420、MRR 0.089749。

### 3.6 單元測試

```bash
python -m pytest model/tests -q
```

### 3.7 最終 Notebook

```bash
jupyter nbconvert --to notebook --execute model/P3_Final.ipynb --output-dir /tmp/p3_nb     # 從頭重新執行
jupyter lab model/P3_Final.ipynb                                                            # 或互動開啟（需另裝 jupyterlab）
```

[`P3_Final.ipynb`](P3_Final.ipynb) 是建議優先閱讀的展示 notebook（已含執行結果，可直接在 GitHub 上看）。

### 3.8 重跑各輪實驗（需要時）

```bash
python model/run_validation.py --stage all     # L1 Gate 1：Fixed hybrid（會輸出約 100 MB 的完整排名到 results/P3/rankings/）
python model/run_l2.py  --stage all            # L2-A：EASE、KG-PPR、Text embedding
python model/run_l2b.py --stage all            # L2-B：Adaptive hybrid
python model/run_l2c.py --stage B              # L2-C：LightFM、Item-KNN、RP3beta、SLIM（Stage A 需要 LightFM 環境，見 README_L2C.md）
python model/run_l2d.py --stage all            # L2-D：Feature-enhanced EASE
python model/finalize.py --run-tests           # 整合表、圖、排名輸出檢查、稽核
```

每個腳本先在 Validation A 選設定並寫出凍結的 `candidate_config.json`，再評估 Validation B。

**重現性檢查**（[`results/P3_Final/reproducibility_check.json`](../results/P3_Final/reproducibility_check.json)）：搬移到 `model/` 之後，五輪實驗在乾淨的 worktree 中從頭重跑了兩次。
用原環境（Anaconda，MKL）時，凍結設定與全部指標完全重現，manifest 列出的 55 個結果檔有 54 個逐位元相同
（唯一不同的 `results/P3_L2C/tuning_lightfm_A.csv` 含訓練秒數欄位）。用 3.1 的 pip 環境時，五個凍結設定仍完全相同，只有純內容模型的數字不同（NDCG@10 最多差 0.00035）。重跑會覆寫 `results/` 下對應的檔案（指標檔內容相同；含計時的檔案會變）。

---

## 4. Input／Output Example

真實的驗證題目 `val_00050`，模型 `ItemCF`。以下全部是實際輸出（`python model/recommend.py --model ItemCF --question val_00050`，以及 `P3_Final.ipynb`）。

**Input**

- Question ID：`val_00050`；UserID：`1000705`
- 歷史喜歡的酒（5 支）：

| WineID | 酒名 | Type | Elaborate | Grapes | 產區／國家 | 酒莊 | ABV | History 喜歡數 |
|---|---|---|---|---|---|---|---:|---:|
| 111927 | Rare Vintage Brut Champagne | Sparkling | Assemblage/Champagne Blend | Chardonnay, Pinot Noir, Pinot Meunier | Champagne／France | Veuve Clicquot | 12.0 | 175 |
| 111457 | Châteauneuf-du-Pape | Red | Varietal/100% | Syrah/Shiraz | Châteauneuf-du-Pape／France | Château Mont-Redon | 14.5 | 362 |
| 116995 | Cuvée des Grands Vintages Brut Champagne Grand Cru 'Ambonnay' | Sparkling | Assemblage/Blend | Chardonnay, Pinot Noir | Champagne Grand Cru 'Ambonnay'／France | Eric Rodez | 12.0 | 48 |
| 111461 | Brut (R de Ruinart) Champagne | Sparkling | Assemblage/Blend | Chardonnay, Pinot Noir | Champagne／France | Ruinart | 12.0 | 445 |
| 111468 | Blanc de Blancs Brut Champagne | Sparkling | Varietal/100% | Chardonnay | Champagne／France | Ruinart | 12.5 | 405 |

- Candidate exclusion：`exclude` 有 6 支酒 = 上面 5 支喜歡的酒，加上 1 支評過但不喜歡的酒（WineID 179039）。
  候選 = 911 − 6 = **905 支**。那支不喜歡的酒只被排除，沒有被當成任何訊號。

**Output**（Item-CF 分數 = 候選酒與 5 支喜歡的酒的平均 cosine 相似度）

| 名次 | WineID | 分數 | 酒名 | Type | History 喜歡數 | |
|---:|---|---:|---|---|---:|---|
| 1 | 112834 | 0.107606 | Dom Ruinart Rosé Brut Champagne | Sparkling | 135 | |
| 2 | 111544 | 0.099707 | Dom Ruinart Blanc de Blancs Brut Champagne | Sparkling | 318 | |
| 3 | 111521 | 0.097955 | Grand Vintage Brut Champagne | Sparkling | 395 | |
| **4** | **111448** | **0.095195** | **Brut Vintage Champagne (Extra Cuvée de Réserve)** | Sparkling | 492 | **← Ground Truth** |
| 5 | 111431 | 0.077359 | Saint-Julien (Grand Cru Classé) | Red | 533 | |
| 6 | 135860 | 0.076671 | Brunello di Montalcino | Red | 508 | |
| 7 | 111713 | 0.072302 | Corton-Charlemagne Grand Cru | White | 202 | |
| 8 | 113321 | 0.072072 | V.O. Version Originale Blanc de Blancs Extra Brut Champagne Grand Cru | Sparkling | 110 | |
| 9 | 111434 | 0.071676 | Saint-Julien (Grand Cru Classé) | Red | 392 | |
| 10 | 111429 | 0.071334 | Saint-Estèphe (Grand Cru Classé) | Red | 545 | |

完整輸出是全部 905 個候選的排名；這裡只列前 10 名。

**Ground Truth**：WineID 111448（Brut Vintage Champagne，France，head 酒款），在 905 個候選中排第 **4** 名。

**指標手算**（rank = 4）

| 指標 | 計算 | 值 |
|---|---|---:|
| HR@10 | rank ≤ 10 → 1 | 1 |
| NDCG@10 | 1 / log2(4 + 1) = 1 / 2.3219 | 0.4307 |
| RR（MRR 的單題值） | 1 / 4 | 0.2500 |

**同一題、其他候選模型的正解名次**

| 模型 | 正解名次 | HR@10 | NDCG@10 | RR |
|---|---:|---:|---:|---:|
| MostPop | 19 | 0 | 0 | 0.0526 |
| ItemCF | 4 | 1 | 0.4307 | 0.2500 |
| Content_Raw | 9 | 1 | 0.3010 | 0.1111 |
| Content_Processed | 7 | 1 | 0.3333 | 0.1429 |
| FixedHybrid_Raw | 4 | 1 | 0.4307 | 0.2500 |
| FixedHybrid_Processed | 4 | 1 | 0.4307 | 0.2500 |
| EASE | 3 | 1 | 0.5000 | 0.3333 |
| FE_EASEmax_Raw（ρ = 0.3） | 3 | 1 | 0.5000 | 0.3333 |
| FE_EASEmax_Processed（ρ = 0.3） | 4 | 1 | 0.4307 | 0.2500 |
| FE_EASE_Raw（ρ = 3） | 4 | 1 | 0.4307 | 0.2500 |
| FE_EASE_Processed（ρ = 3） | 4 | 1 | 0.4307 | 0.2500 |

這只是一題的示範，不代表模型的整體優劣；整體結果見第 6 節。

---

## 5. Recommendation Pipeline

```mermaid
flowchart LR
  subgraph OFFLINE["OFFLINE：只做一次，只用 2019 年底前的資料"]
    H["P1 history.csv<br/>57,696 筆喜歡"] --> R["Interaction matrix R<br/>10,024 × 1,007，二元"]
    W["P1 wines.csv<br/>酒款原始屬性"] --> X["P2 特徵處理<br/>raw 1,476 維／processed 1,403 維"]
    C["P1 catalog.csv<br/>911 支可推薦酒款、HistoryLikes"] --> P["Popularity<br/>log(1 + HistoryLikes)"]
    R --> S["Item-CF 相似度矩陣 S"]
    R --> B["EASE 權重矩陣 B"]
    X -. "Feature-enhanced EASE：加上 η·X·Xᵀ" .-> B
  end
  subgraph ONLINE["ONLINE：每一題"]
    U["User history<br/>喜歡的 WineID"] --> SC["Score computation<br/>對每個候選計分"]
    F["Candidate filtering<br/>catalog − exclude，約 900 支"] --> SC
    SC --> RK["Ranking<br/>分數由高到低；同分 WineID 小者在前"]
    RK --> O["Recommendation output<br/>完整排名（Top-10 用於指標）"]
  end
  S --> SC
  B --> SC
  X --> SC
  P --> SC
  O -. "只有評估程式讀答案" .-> E["Evaluation<br/>HR@10、NDCG@10、MRR"]
```

同一張圖的 SVG 版本（可直接放進報告與簡報）：[`results/P3_Final/final_pipeline.svg`](../results/P3_Final/final_pipeline.svg)。
各輪的方法圖：[`results/P3/method_pipeline.svg`](../results/P3/method_pipeline.svg)、[`results/P3_L2/method_pipeline_l2.svg`](../results/P3_L2/method_pipeline_l2.svg)、[`results/P3_L2C/method_architecture_l2c.svg`](../results/P3_L2C/method_architecture_l2c.svg)。

- **Offline** 沒有任何迭代訓練（候選模型全是閉式解或計數）；全部建置在 1 秒內。
- **Online** 每題約 0.03–0.9 毫秒（計分約 900 個候選並排序）。
- **Fixed hybrid** 在計分後多一步：三個分支在該題候選內各自 min-max，再加權相加。

---

## 6. Experimental Results

> **全部是 Validation B（n = 2,267）的探索性結果**。Validation B 在每一輪都被看過，不是獨立測試證據；模型之間 0.002–0.005 的差距多半在信賴區間內。
> Tail 命中 = 575 題 tail 答案中排進 Top-10 的題數。

### 6.1 候選模型

| 模型 | HR@10 | NDCG@10 | MRR | Head NDCG | Tail NDCG | Tail 命中 | Coverage@10 | 離線成本（秒） | 單題推論（毫秒） |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MostPop | 0.1195 | 0.0555 | 0.0523 | 0.0743 | 0.0000 | 0 | 0.020 | 0 | 0.03 |
| ItemCF | 0.2078 | 0.1034 | 0.0897 | 0.1374 | 0.0035 | 6 | 0.648 | 0.10 | 0.06 |
| Content_Raw | 0.0723 | 0.0380 | 0.0379 | 0.0464 | 0.0133 | 16 | 0.694 | 0.48 | 0.77 |
| Content_Processed | 0.0869 | 0.0467 | 0.0453 | 0.0568 | 0.0169 | 19 | 0.752 | 0.48 | 0.77 |
| FixedHybrid_Raw | 0.2034 | 0.1018 | 0.0890 | 0.1354 | 0.0028 | 4 | 0.425 | 0.58 | 0.86 |
| FixedHybrid_Processed | 0.2056 | 0.1042 | 0.0916 | 0.1381 | 0.0043 | 6 | 0.457 | 0.58 | 0.86 |
| EASE | 0.2157 | 0.1078 | 0.0923 | 0.1442 | 0.0006 | 1 | 0.209 | 0.03 | 0.06 |
| FE_EASEmax_Raw（ρ = 0.3） | 0.2139 | 0.1083 | 0.0934 | 0.1432 | 0.0056 | 9 | 0.448 | 0.52 | 0.05 |
| FE_EASEmax_Processed（ρ = 0.3） | 0.2139 | 0.1080 | 0.0929 | 0.1425 | 0.0065 | 9 | 0.504 | 0.52 | 0.05 |
| FE_EASE_Raw（ρ = 3） | 0.1959 | 0.0975 | 0.0824 | 0.1249 | 0.0170 | 22 | 0.867 | 0.52 | 0.05 |
| FE_EASE_Processed（ρ = 3） | 0.1663 | 0.0792 | 0.0691 | 0.1000 | 0.0182 | 21 | 0.855 | 0.52 | 0.05 |

離線成本 = 特徵前處理（P2 回報的 0.47 秒，用到 P2 特徵的模型才計入）＋模型建置；沒有任何候選模型需要迭代訓練。無 GPU、無 LLM、無付費 API。

### 6.2 其他模型

| 模型 | HR@10 | NDCG@10 | MRR | Head NDCG | Tail NDCG | Tail 命中 | Coverage@10 |
|---|---:|---:|---:|---:|---:|---:|---:|
| KG-PPR raw | 0.0741 | 0.0363 | 0.0348 | 0.0416 | 0.0206 | 26 | 0.877 |
| KG-PPR processed | 0.0723 | 0.0355 | 0.0335 | 0.0409 | 0.0198 | 23 | 0.845 |
| Text embedding raw | 0.0759 | 0.0373 | 0.0356 | 0.0466 | 0.0098 | 13 | 0.619 |
| Text embedding processed | 0.0768 | 0.0368 | 0.0348 | 0.0456 | 0.0109 | 16 | 0.616 |
| Adaptive hybrid（τ = 1） | 0.2095 | 0.1048 | 0.0910 | 0.1392 | 0.0036 | 6 | 0.603 |
| Adaptive Item-CF + KG（τ = 30） | 0.1989 | 0.1018 | 0.0903 | 0.1338 | 0.0079 | 9 | 0.593 |
| LightFM identity（3 seeds 平均） | 0.1970 | 0.0982 | 0.0865 | 0.1314 | 0.0007 | 1.0 | 0.157 |
| LightFM + processed（3 seeds 平均） | 0.1895 | 0.0947 | 0.0834 | 0.1258 | 0.0031 | 5.3 | 0.293 |
| Item-KNN（tuned） | 0.2060 | 0.1038 | 0.0908 | 0.1388 | 0.0007 | 1 | 0.267 |
| RP3beta | 0.2091 | 0.1063 | 0.0927 | 0.1422 | 0.0007 | 1 | 0.705 |
| SLIM-ElasticNet | 0.2069 | 0.1061 | 0.0926 | 0.1416 | 0.0015 | 3 | 0.246 |

### 6.3 幾個要照實說的結論

- **簡單的 Item-CF 已經接近可達到的整體準確度。** EASE、RP3beta、SLIM、Feature-enhanced EASE（ρ = 0.3）整體略高，但與 Item-CF 的差異區間都包含 0 或剛好碰到 0。
- **整體準確度與 tail 幾乎是取捨。** 整體較高的 CF 模型 tail 命中都很少；只用酒款知識的模型相反。
- **P2 的資料處理只在純內容模型中有明確改善**（+0.0087，A、B 一致）。在 13 組嚴格控制的 raw vs processed 比較中，其餘 hybrid、KG、文字、LightFM 都沒有可靠的改善證據；Feature-enhanced EASE 在 ρ = 3 時 processed 反而較差。
- **四個研究假說沒有被支持**（KG／文字優於特徵向量、Adaptive 融合、LightFM 學習特徵、更強的 CF 勝過 Item-CF），一個部分成立（Feature-enhanced EASE 提高 tail 命中，但未通過預設的整體損失門檻）。
- **Tail 的數字很小**：575 題中多數模型只命中 1–22 題，結論的不確定性大。

### 6.4 完整結果

| 內容 | 檔案 |
|---|---|
| 55 組模型設定 × Validation A／B（含輪次、設定、證據等級） | [`results/P3_Final/all_models_validation.csv`](../results/P3_Final/all_models_validation.csv) |
| 13 組 raw vs processed（差、95% CI、A 上的差） | [`results/P3_Final/raw_vs_processed_all.csv`](../results/P3_Final/raw_vs_processed_all.csv) |
| 各輪假說、判準、結果、判定 | [`results/P3_Final/hypotheses_summary.csv`](../results/P3_Final/hypotheses_summary.csv) |
| 成本總表與定義 | [`cost_summary.csv`](../results/P3_Final/cost_summary.csv)、[`cost_definitions.json`](../results/P3_Final/cost_definitions.json) |
| 圖：整體比較、整體 vs tail、raw vs processed、成本、FE-EASE 取捨曲線 | [`results/P3_Final/figures/`](../results/P3_Final/figures/) |

![Overall vs tail](../results/P3_Final/figures/fig2_overall_vs_tail.png)

![Raw vs processed](../results/P3_Final/figures/fig3_raw_vs_processed.png)

---

## 7. P4／P5 Handoff

詳細介面規格在 [`P3_HANDOFF.md`](P3_HANDOFF.md)，這裡是重點。

**Unified Recommendation API**（`recommend.py`）

```python
rec = recommend.build(name)                               # name 見下表
ranked_ids, scores = rec.recommend(history, candidates)   # 完整排名，每個候選恰好一次
unsorted = rec.scores(history, candidates)                # 與 candidates 對齊的分數
candidates = recommend.candidate_ids(question)            # catalog − exclude，依 WineID 遞增
```

**Model identifiers**

`MostPop`、`ItemCF`、`Content_Raw`、`Content_Processed`、`FixedHybrid_Raw`、`FixedHybrid_Processed`、`EASE`、`FE_EASEmax_Raw`、`FE_EASEmax_Processed`、`FE_EASE_Raw`、`FE_EASE_Processed`。
機器可讀的設定與來源：[`results/P3_Final/final_candidates.json`](../results/P3_Final/final_candidates.json)。

**Ranking JSONL schema**（`export_rankings.py`；每題一行，gzip，逐位元可重現）

```json
{"question_id": "val_00050", "user_id": 1000705, "model": "ItemCF", "n_candidates": 905, "ranked_wine_ids": [112834, 111544, 111521, 111448, "..."]}
```

`ranked_wine_ids` 是該題**全部候選**的完整排名。檔名 `rankings_<split>_<model>.jsonl.gz`。

**Candidate mask**：catalog（911）扣掉 `exclude`；等於 P1 題目自帶的 `candidates` 欄位（已對 4,535 題驗證集逐題核對）。

**Tie-breaking**（暫定）：分數相同時 WineID 遞增。

**Metric definitions**（`evaluate.py`；每題一個正解，`rank` = 正解在完整排名中的名次）

| 指標 | 定義 |
|---|---|
| HR@10 | `rank ≤ 10` 為 1，否則 0 |
| NDCG@10 | `rank ≤ 10` 時 `1 / log2(rank + 1)`，否則 0 |
| MRR | `1 / rank`，在完整排名上計算，不截斷在 10 |
| Head／Tail | 依正解酒款在 P1 `catalog.csv` 的 `PopGroup`（tail = History 喜歡數 ≤ 79） |
| Coverage@10／TailShare@10 | Top-10 聯集占 911 支的比例／Top-10 名額中 tail 酒款的比例（離線曝光代理指標） |
| 信賴區間 | 對題目做 paired bootstrap，2,000 次，seed 0，百分位 95% CI |

**重建完整排名**：見 3.4。11 個候選的驗證集排名已輸出並驗證（[`ranking_export_check.json`](../results/P3_Final/ranking_export_check.json)）：每題恰為候選集合的排列、正解名次與各輪結果一致、重寫一次逐位元相同。檔案未提交（每個模型 6–9 MB）。

**P5 可用的材料**：每題名次與指標（各輪 `per_question_metrics.csv.gz`）、每題 Top-10（`validation_top10.csv.gz`）、分支分數（`results/P3/validation_score_components.csv.gz`）、已挑好的案例（`results/P3_L2B/case_studies.json`）、KG 路徑解釋（`kg.explain()`）。

**尚待 P4 確認**

- 共用評估程式（尚未提供）。提供後 P3 會用它重算全部驗證數字。
- 同分規則、排名檔欄位（是否需要分數、是否只要 Top-K）、檔名規則。
- **近似同分的處理**：是否在同分規則前先把分數量化（見已知限制），讓純內容模型的排名不隨執行環境改變。
- MRR 是否改為 MRR@10；NDCG 與 head／tail 的定義是否一致。
- 正式測試要報告哪些比較、是否做多重比較校正；要送評估的模型清單。

**已知限制**

- 所有數字來自驗證集，A、B 兩半都被反覆使用。
- Tail 的結論建立在很少的命中數上。
- P2 重現：105 格中 6 格（content: raw）差 0.0001–0.0002，P2 原腳本重跑也有同樣差異；推測是 float32 近似同分在不同平台的捨入不同，未進一步驗證。
- P2 特徵 npz 的位元組不可重現（陣列內容相同）。兩者都屬於 P2 的檔案，P3 沒有修改。
- **純內容模型的排名會隨數值函式庫改變**（本次稽核新發現，也解釋了上一點的 P2 重現差異）。raw one-hot 特徵讓許多候選的分數在數學上相等，
  實際計算時只差最後幾個位元；它們之間的先後就由浮點捨入決定，而不是由「WineID 遞增」的同分規則決定。
  同一台機器、同一份程式、同一版 numpy，只是 BLAS 不同（MKL 對 OpenBLAS）：`Content_Raw` 424 題名次不同（最多差 35 名，5 題進出 Top-10），
  `Content_Processed` 8 題；Item-CF、EASE、Fixed hybrid、Feature-enhanced EASE、MostPop 完全相同。
  量測：`python model/check_environment_sensitivity.py`，紀錄在 [`environment_sensitivity.csv`](../results/P3_Final/environment_sensitivity.csv)。
  **沒有修正**：修正方式是在套用同分規則前把分數量化（例如四捨五入到 1e-9），但那會改變排名規則與已凍結的結果，應由 P4 在共用評估程式中統一決定。
  影響範圍：raw vs processed 的內容模型比較（+0.0087）在兩種環境下方向與量級相同（pip 環境約 +0.0083）。
- 環境是 pandas 2.2.3；P2 的 `EDA/requirements.txt` 指定 pandas 3.1.1，P3 沒有在該版本下測試。
- Feature-enhanced EASE 的尺度規則只對齊對角線，同一個 ρ 對 raw 與 processed 的實際強度不同。

**正式測試流程（尚未執行，需要授權）**：鎖定模型與設定 → 與 P4 確認介面 → `export_rankings.py --split test --approved-by-peter`（只讀 test questions）→ P4 用共用評估程式計分。P3 的程式不開啟 test answers。

---

## 8. 研究紀錄與檔案對照

| 輪次 | 內容 | 說明文件 | Notebook | 主程式 | 結果 |
|---|---|---|---|---|---|
| L0／L1（Gate 1） | 資料驗收、P2 重現、Fixed hybrid | [`README_L1.md`](README_L1.md) | [`P3_Baseline.ipynb`](P3_Baseline.ipynb) | `check_data_p3.py`、`reproduce_p2.py`、`run_validation.py` | [`results/P3/`](../results/P3/) |
| L2-A（Gate 2） | EASE、KG-PPR、Text embedding | [`README_L2.md`](README_L2.md) | [`P3_MultiRepresentation.ipynb`](P3_MultiRepresentation.ipynb) | `run_l2.py` | [`results/P3_L2/`](../results/P3_L2/) |
| L2-B（Gate 3） | Adaptive hybrid | [`README_L2B.md`](README_L2B.md) | [`P3_AdaptiveHybrid.ipynb`](P3_AdaptiveHybrid.ipynb) | `run_l2b.py` | [`results/P3_L2B/`](../results/P3_L2B/) |
| L2-C（Gate 4） | LightFM、Item-KNN、RP3beta、SLIM | [`README_L2C.md`](README_L2C.md) | [`P3_LearnableHybrid.ipynb`](P3_LearnableHybrid.ipynb) | `run_l2c.py`、`lightfm_train.py` | [`results/P3_L2C/`](../results/P3_L2C/) |
| L2-D（Gate 5） | Feature-enhanced EASE | [`README_L2D.md`](README_L2D.md) | [`P3_Final.ipynb`](P3_Final.ipynb) 第 13 節 | `run_l2d.py` | [`results/P3_L2D/`](../results/P3_L2D/) |
| L3 | 整合、交接、稽核 | 本文件、[`P3_HANDOFF.md`](P3_HANDOFF.md) | [`P3_Final.ipynb`](P3_Final.ipynb) | `finalize.py` | [`results/P3_Final/`](../results/P3_Final/) |

**程式檔一覽**

| 檔案 | 內容 |
|---|---|
| `recommend.py` | 統一推薦 API 與單題示範 |
| `export_rankings.py` | 完整排名輸出 |
| `evaluate.py` | 暫定評估程式（唯一讀驗證答案的模組） |
| `p3data.py`、`guard.py` | 讀題目與候選遮罩；執行期防護 |
| `collaborative.py`、`content.py`、`hybrid.py`、`predict.py`、`tune.py` | Item-CF、Content、熱門度／正規化／融合／排序、Gate 1 的批次流程與權重搜尋 |
| `ease.py`、`fease.py` | EASE、Feature-enhanced EASE |
| `kg.py`、`textcards.py`、`text_encode.py`、`adaptive.py`、`neighbors.py`、`lightfm_train.py` | 其他模型 |
| `run_validation.py`、`run_l2.py`、`run_l2b.py`、`run_l2c.py`、`run_l2d.py` | 各輪實驗 |
| `reproduce_p2.py`、`check_data_p3.py`、`finalize.py` | P2 重現、資料驗收、整合與稽核 |
| `draw_pipeline*.py` | 流程圖 |
| `tests/` | 單元測試 |

**關於舊路徑 `model/p3/`（歷史路徑）**：這些檔案原本放在 `model/p3/`，已全部搬到 `model/`（以 `git mv` 保留搬移紀錄）。
`results/P3*/experiment_manifest.json` 是各輪當時產生的歷史紀錄，其中 `commands` 等欄位仍寫著 `python model/p3/...`；為了不改動歷史 manifest，這些字串**刻意保留原樣**。現在請把其中的 `model/p3/` 讀成 `model/`。

---

## 9. 分工與共用實驗條件（原 `model/README.md` 的內容）

**分工**

- P3：主要推薦方法、模型設定、驗證、最終測試與完整推薦流程圖。
- P4：至少兩個基準方法、選擇理由、基準資料處理及共用評估程式。
- P2、P3、P4：共同設計固定推薦模型與其他條件的資料處理比較。

**共用實驗條件**

- 使用 P1 的固定資料切分與候選項目，避免各自重切。
- P4 統一至少兩項推薦準確性指標，記錄指標定義與推薦名次範圍。
- 模型或提示詞等設定僅依訓練／歷史與驗證資料決定，鎖定後才正式測試。
- 記錄實驗設定、資料版本與隨機種子（若適用）。
- 保留逐筆推薦項目、排名及評估結果，供 P5 分析。
- 記錄各方法的建置、訓練及推論成本。

**原「待補資訊」的現況**

| 項目 | 現況 |
|---|---|
| 主要方法與程式位置 | 候選模型已備妥（第 2 節），**正式主要方法尚未鎖定** |
| 基準方法與程式位置 | P3 已實作 MostPop、Item-CF、Content、EASE 等可作為基準的模型；P4 的基準方法與選擇理由**待 P4 補上** |
| 共用評估程式與指標 | **待 P4 提供**；P3 的暫定版是 `evaluate.py` |
| 模型輸入／輸出與完整流程 | 第 1、4、5 節 |
| 套件需求與執行指令 | 第 3 節 |
| 結果位置 | `results/P3*/`，總表在 `results/P3_Final/` |

**書面與簡報**

- P3：§5 Method；簡報介紹主要方法、模型架構與推薦流程，並暫定負責後半段口頭報告。
- P4：§4.2 Data Processing of the Baselines、§6.2 Metrics & Baselines、§7.1 Main Results，協助 §7.2。
- P4 簡報介紹基準方法、評估指標、實驗設定與主要結果。
