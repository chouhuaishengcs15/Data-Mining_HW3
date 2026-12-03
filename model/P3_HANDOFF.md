# P3 交接文件（給 P4 評估、P5 案例研究與報告）

狀態：**候選模型已備妥，正式主要方法與最終設定尚未鎖定**（由 Peter 與組員決定）。
到目前為止 P3 只用了歷史資料（2012–2019）與驗證集（2020）。**沒有讀取 test answers，沒有做正式 Test Evaluation。**
所有驗證集數字都是 exploratory：Validation A 用來選設定，Validation B 在每一輪都被看過，不能當作獨立測試證據。

分支：`p3-final`（包含 Gate 1 到 L2-D 的全部程式與結果）。

## 1. 候選模型

名稱是 `recommend.build(名稱)` 使用的字串。數字為 Validation B（n = 2,267）。

| 名稱 | 方法 | 設定 | 設定來源 | HR@10 | NDCG@10 | Tail NDCG | Coverage@10 |
|---|---|---|---|---:|---:|---:|---:|
| `MostPop` | 依 `log(1 + HistoryLikes)` 排序 | 無 | — | 0.1195 | 0.0555 | 0.0000 | 0.020 |
| `ItemCF` | 二元喜歡矩陣的 item-item cosine，對使用者喜歡的酒取平均 | 無超參數 | — | 0.2078 | 0.1034 | 0.0035 | 0.648 |
| `Content_Raw` | 使用者向量 = 喜歡酒的特徵平均 → L2；與候選酒的 cosine | P2 raw 特徵 | — | 0.0723 | 0.0380 | 0.0133 | 0.694 |
| `Content_Processed` | 同上 | P2 processed 特徵（預設欄位權重） | — | 0.0869 | 0.0467 | 0.0169 | 0.752 |
| `FixedHybrid_Raw` | 0.2·內容 + 0.6·Item-CF + 0.2·熱門度，每題候選內 min-max | α/β/γ = 0.2/0.6/0.2 | `results/P3/candidate_config.json` | 0.2034 | 0.1018 | 0.0028 | 0.425 |
| `FixedHybrid_Processed` | 同上 | 同上 | 同上 | 0.2056 | 0.1042 | 0.0043 | 0.457 |
| `EASE` | `B` 由 `(RᵀR + λI)⁻¹` 閉式求得 | λ = 300 | `results/P3_L2/candidate_config.json` | 0.2157 | 0.1078 | 0.0006 | 0.209 |
| `FE_EASEmax_Raw` | Feature-enhanced EASE：`G = RᵀR + η·XXᵀ + λI` | ρ = 0.3、λ = 300 | `results/P3_L2D/candidate_config.json`（次要規則） | 0.2139 | 0.1083 | 0.0056 | 0.448 |
| `FE_EASEmax_Processed` | 同上 | 同上 | 同上 | 0.2139 | 0.1080 | 0.0065 | 0.504 |
| `FE_EASE_Raw` | 同上 | ρ = 3、λ = 300 | 同上（主要規則） | 0.1959 | 0.0975 | 0.0170 | 0.867 |
| `FE_EASE_Processed` | 同上 | 同上 | 同上 | 0.1663 | 0.0792 | 0.0182 | 0.855 |

- 機器可讀版本：`results/P3_Final/final_candidates.json`（含 Validation A／B 的全部指標與設定來源）。
- 暫定主要方法是 Item-CF（Peter 指定，尚未鎖定）。**本文件與程式都沒有替團隊做選型。**
- 其他做過但不在候選名單的模型（KG-PPR、Text embedding、Adaptive hybrid、LightFM、Item-KNN tuned、RP3beta、SLIM）
  的結果在 `results/P3_Final/all_models_validation.csv`，程式仍在 `model/`。

### 程式位置

| 內容 | 檔案 |
|---|---|
| 統一推薦 API | `model/recommend.py` |
| 完整排名輸出 | `model/export_rankings.py` |
| Item-CF | `collaborative.py` |
| Content | `content.py`（特徵由 P2 的 `EDA/wine_kg.py` 與 `EDA/processed/item_features_*.npz` 提供） |
| 熱門度、min-max、融合、排序 | `hybrid.py` |
| EASE／Feature-enhanced EASE | `ease.py`、`fease.py` |
| 驗證集評估（暫定） | `evaluate.py` |
| 讀題目、候選遮罩、防護 | `p3data.py`、`guard.py` |
| 各輪實驗 | `run_validation.py`（Gate 1）、`run_l2.py`、`run_l2b.py`、`run_l2c.py`、`run_l2d.py` |
| 整合與稽核 | `finalize.py` |

## 2. 推薦 API

```python
import sys; sys.path.insert(0, "model")
import recommend
from load_data import load_questions          # P1 的 loader

rec = recommend.build("ItemCF")
q = load_questions("val")[0]
candidates = recommend.candidate_ids(q)        # catalog 扣掉 q["exclude"]，依 WineID 遞增
ranked_ids, scores = rec.recommend(q["history"], candidates)
```

- `history`：使用者在切分日之前喜歡的 WineID（P1 題目的 `history`）。
- `candidates`：要排序的 WineID。
- 回傳：`ranked_ids` 含**每一個候選恰好一次**，由好到壞；`scores` 與之對齊。
- `rec.scores(history, candidates)` 回傳未排序、與 `candidates` 對齊的分數。
- 離線結構（特徵、相似度矩陣、EASE 的 B）每個行程只建一次。所有設定都讀自凍結的設定檔，這個 API 不做任何調參。
- 本檔與所有計分模組都不讀答案；`guard.py` 會在執行期阻擋開啟 `test_answers.jsonl` 與 `data/source/`。

## 3. Candidate mask 規則

- 候選 = P1 `catalog.csv` 的 911 支酒，扣掉該題的 `exclude` 清單。驗證集每題 852–908 個候選。
- `exclude` **只用來遮罩候選**，不作為使用者偏好、模型輸入或熱門度統計。
- 使用者偏好只來自 `history`（喜歡的酒）。模型建置只用 `history.csv`（2019 年底前）。
- 答案一定在候選內（已對驗證集全部 4,535 題檢查）。

## 4. Tie-breaking 規則（暫定，待 P4 確認）

分數由高到低；**分數相同時 WineID 小的在前**。實作在 `hybrid.rank_order`（`np.lexsort((wine_ids, -scores))`）。
MostPop 有大量同分，這條規則對它的名次影響最大。P2 自己的檢查腳本用的是悲觀排名加 `1e-6·pop` 的打平項，與此不同
（所以 P2 表格與 P3 表格的 MostPop／Content 數字略有差異，例如 MostPop HR@10 0.1187 對 0.1195）。

## 5. Ranking output schema

`export_rankings.py` 每題輸出一行 JSON，gzip 壓縮（`mtime = 0`，檔案逐位元可重現）：

```json
{"question_id": "val_00001", "user_id": 1000004, "model": "ItemCF", "n_candidates": 895, "ranked_wine_ids": [111422, 111417, "..."]}
```

- 鍵的順序固定如上。`ranked_wine_ids` 是該題**全部候選**的完整排名（不是 Top-10）。
- 檔名：`rankings_<split>_<model>.jsonl.gz`。驗證集每個模型約 6–9 MB（MostPop 0.3 MB）。
- 目前不輸出分數；若 P4 需要，可在 schema 加一個 `scores` 欄位（見第 9 節）。

## 6. 評估指標定義（P3 暫定評估程式 `evaluate.py`）

每題只有一個正解。`rank` = 正解在完整候選排名中的名次（從 1 起算）。

| 指標 | 定義 |
|---|---|
| HR@10 | `1` 若 `rank ≤ 10`，否則 `0`；對題目取平均 |
| NDCG@10 | `1 / log2(rank + 1)` 若 `rank ≤ 10`，否則 `0`；對題目取平均（單一正解時 IDCG = 1） |
| MRR | `1 / rank`，**在完整候選排名上計算，不截斷在 10**；對題目取平均 |
| Head／Tail | 依**正解那支酒**在 P1 `catalog.csv` 的 `PopGroup`（tail = 2019 年底前喜歡數 ≤ 79）。沒有重新定義 |
| 歷史長度切片 | 依題目 `history` 的長度：3–4、5–6、7–9、10 以上 |
| Coverage@10 | 所有題目的 Top-10 聯集的酒款數 ÷ 911 |
| TailShare@10 | Top-10 名額中 tail 酒款的比例 |
| 信賴區間 | 對題目做 paired bootstrap，2,000 次，seed 0，百分位 95% CI |

Coverage@10 與 TailShare@10 是離線曝光代理指標，不是公平性結論。
Validation A = 題號為奇數（2,268 題，選設定用）；Validation B = 題號為偶數（2,267 題）。

## 7. 產生完整排名的指令（驗證集，已驗證）

```
python model/export_rankings.py --model ItemCF --split val --out <輸出資料夾>
python model/export_rankings.py --model all    --split val --out <輸出資料夾>     # 11 個候選，約 80 MB、3 分鐘
```

`finalize.py` 已對 11 個候選各輸出一次驗證集排名並檢查（結果在 `results/P3_Final/ranking_export_check.json`）：
每題的排名恰好是候選集合的一個排列、正解名次與各輪結果檔完全一致、重寫一次檔案逐位元相同。
檢查後檔案已刪除（磁碟空間考量），用上面的指令可重建。

各輪實驗另有自己的完整排名輸出（含不在候選名單的模型）：
`python model/run_l2.py --stage B --write-rankings`、`run_l2b.py`、`run_l2c.py`、`run_l2d.py` 相同。

## 8. 正式測試的執行方式（**尚未執行，需要 Peter 授權**）

1. Peter 與組員決定正式主要方法與要報告的 baseline，鎖定設定（建議把選定的名稱與各設定檔的 SHA256 寫成一個 `final_config.json`）。
2. 與 P4 確認第 9 節的介面事項。
3. P3 只讀 **test questions**（`history` 與 `exclude`），輸出完整排名：
   ```
   python model/export_rankings.py --model <名稱> --split test --approved-by-peter --out <輸出資料夾>
   ```
   沒有 `--approved-by-peter` 旗標時程式會直接拒絕。模型建置仍然只用 `history.csv`，不會用到 2020–2021 的互動。
4. P4 用共用評估程式與 test answers 計分。**P3 的程式不開啟 test answers**（`guard.py` 會阻擋，`evaluate.py` 也只接受驗證集）。
5. 正式測試只跑一次；之後不再依測試結果修改模型或設定。

## 9. 尚待 P4 提供或確認的事項

| 項目 | P3 目前的做法 | 需要 P4 決定 |
|---|---|---|
| 共用評估程式 | `main` 上還沒有；P3 用自己的 `evaluate.py` | 提供後 P3 會用它重算 Gate 1 到 L2-D 的全部驗證數字 |
| Tie-breaking | 分數相同時 WineID 遞增 | 是否採用；或由評估程式統一處理同分 |
| 近似同分 | 不處理：分數只差浮點誤差的候選，先後隨數值函式庫改變（只影響純內容模型） | 是否在同分規則前把分數量化（例如四捨五入到 1e-9） |
| Ranking schema | 第 5 節的 JSONL | 欄位名稱、是否需要 `scores`、是否只要 Top-K、檔名規則 |
| MRR | 在完整排名上計算 | 是否改為 MRR@10 |
| NDCG | 單一正解，`1/log2(rank+1)` | 確認相同 |
| Head／Tail | 正解酒款的 P1 `PopGroup` | 確認相同 |
| 統計方法 | paired bootstrap 2,000 次、seed 0；L2-C 的 7 組主要比較做了 Holm 校正 | 正式測試要報告哪些比較、是否校正 |
| 要評估的模型 | 11 個候選都能輸出 | 正式測試要送哪幾個 |
| 候選集合 | catalog 扣掉 `exclude` | 確認評估程式用同一集合 |

## 10. 已知限制

- **所有數字都來自驗證集**，而且 A、B 兩半都被反覆使用；模型之間 0.002–0.005 的差距多半在信賴區間內。
- **Tail 的結論建立在很少的命中數上**：Validation B 有 575 題 tail 答案，多數模型只命中 1–10 題。
- **P2 重現差異**：P2 表中 105 格有 6 格（都在 content: raw）差 0.0001–0.0002；P2 原腳本原封不動重跑也有同樣差異，
  推測是 float32 近似同分在不同平台的捨入不同，沒有進一步驗證。
- **純內容模型的排名會隨數值函式庫改變**：已提交的結果用 Anaconda 的 numpy（MKL）產生。改用 pip 的 numpy（OpenBLAS）時，
  `Content_Raw` 有 424／4,535 題的正解名次不同（最多差 35 名；Validation B NDCG@10 0.0380 → 0.0383），`Content_Processed` 有 8 題不同；
  其餘 9 個候選模型逐題完全相同。原因是 raw one-hot 特徵產生大量數學上相等的分數，先後由浮點捨入決定。
  量測腳本 `check_environment_sensitivity.py`，紀錄在 `results/P3_Final/environment_sensitivity.csv`。沒有修正（修正會改變排名規則，應由 P4 統一決定）。
  這也是上一點 P2 重現差異最可能的原因。
- **P2 特徵 npz 的位元組不可重現**（`EDA/check_features.py` 19 項中 1 項不過）；陣列內容完全相同。
- **環境**：Python 3.13.5、numpy 2.1.3、scipy 1.15.3、pandas 2.2.3（P2 指定 pandas 3.1.1，未使用）。
  LightFM 需要另一個 Python 3.9 環境，文字編碼需要 torch；候選名單上的 11 個模型都不需要這兩者。
- **工作目錄的換行**：P1／P2 的 45 個檔案在工作目錄是 CRLF、在 git 是 LF，所以 `git status` 顯示為已修改；內容相同，P3 沒有更動它們。
- **Feature-enhanced EASE** 是 CEASE 式的改寫，不是 FEASE 論文的重現；尺度規則只對齊對角線。
- 沒有使用 GPU、LLM 或付費 API。

## 11. 給 P5 的材料

| 需要 | 位置 |
|---|---|
| 每個模型每題的正解名次與指標 | 各輪的 `per_question_metrics.csv.gz`（`results/P3`、`P3_L2`、`P3_L2B`、`P3_L2C`、`P3_L2D`） |
| 每題 Top-10 | 各輪的 `validation_top10.csv.gz` |
| 分支分數（內容／Item-CF／熱門度，原始與正規化） | `results/P3/validation_score_components.csv.gz` |
| 已挑好的案例（有幫助／造成退步／與固定融合不同） | `results/P3_L2B/case_studies.json` |
| KG 路徑解釋（只用圖中實際存在的邊） | `kg.explain()`，範例在 `P3_MultiRepresentation.ipynb` |
| 全部模型總表、raw vs processed、成本、假說摘要 | `results/P3_Final/` |
| 架構圖 | `results/P3_Final/final_pipeline.svg`、各輪的 `method_*.svg` |
| 展示 notebook | `model/P3_Final.ipynb` |
