# 探索式資料分析與資料處理（P2）

輸入只有 P1 的 `data/dataset/{history,wines,catalog}.csv`（2020 年以前）。EDA 另外讀取驗證題的**歷史長度**，`validate_features.py` 只讀**驗證集**答案。**沒有任何程式讀取測試答案或 `data/source/`**（`check_features.py` 會檢查）。

## 快速開始

```bash
pip install -r EDA/requirements.txt        # pandas==3.1.1, numpy, matplotlib
python EDA/build_features.py               # 產生 EDA/processed/（約 0.3 秒，結果每次相同）
python EDA/check_features.py               # 19 項洩漏 / 一致性 / 可重現檢查
python EDA/eda.py                          # EDA 圖表與統計 -> results/EDA/
python EDA/validate_features.py            # 只用驗證集檢查處理後特徵是否有用（約 20 秒）
python EDA/draw_pipeline.py                # 資料處理流程圖
```

P3 / P4 讀取處理後的資料：

```python
import sys; sys.path.insert(0, "EDA")
from wine_kg import load_item_features, load_kg, load_cards, load_normalized_wines, user_profile

X, wine_ids, vocab = load_item_features("processed")   # 或 "raw"（未處理，用來做公平比較）
kg    = load_kg()                    # DataFrame: head, relation, tail
cards = load_cards()                 # WineID -> 知識卡文字（給 LLM 或文字嵌入）
wines = load_normalized_wines()      # 正規化後的屬性表

# 每一題：歷史喜歡的酒 -> 使用者向量 -> 幫候選酒打分數
p = user_profile(q["history"], X, wine_ids)
pos = {w: i for i, w in enumerate(wine_ids)}
scores = {w: float(X[pos[w]] @ p) for w in q["candidates"]}
```

## 檔案

| 檔案 | 內容 |
|---|---|
| `wine_kg.py` | 所有處理邏輯（正規化、KG、特徵、知識卡、讀取函式） |
| `build_features.py` | 產生 `processed/` 全部檔案並記錄成本 |
| `check_features.py` | 洩漏、一致性、可重現性檢查 |
| `eda.py` | EDA 圖表與統計 |
| `validate_features.py` | 驗證集上的特徵檢查（**非正式實驗**） |
| `draw_pipeline.py` | 流程圖 |
| `processed/wines_normalized.csv` | 1,007 支酒的正規化屬性 |
| `processed/kg_triples.tsv` | 知識圖譜：12,053 筆三元組、2,410 個實體、11 種關係 |
| `processed/item_features_{processed,raw}.npz` | 特徵矩陣 `X`（1,007 × 1,403 / 1,476）、`wine_ids`、`vocab` |
| `processed/item_stats.csv` | 每支酒 2020 年以前的評分數、喜歡數、喜歡率、平均分 |
| `processed/wine_cards.jsonl` | 每支酒一張模板知識卡（平均 50 字） |
| `processed/example_before_after.md` | **處理前後範例**（WineID 102341, Fine Ruby Port） |
| `processed/cost_log.json` | 每步驟的時間、檔案大小與雜湊值 |
| `../results/EDA/` | 圖 1–7、統計表、`eda_summary.json`、`feature_check_val.json` |

## EDA 主要發現（皆為 2020 年以前的資料）

| 圖 / 表 | 發現 |
|---|---|
| 圖 1 長尾 | Gini 0.73；前 5%（46 支）占 38.7% 的喜歡；tail 728 支占 catalog 80%，但只占 35% 的評分 |
| 圖 1、`eda_summary.json` | tail 酒不只是「少人看」：平均分 3.49 vs head 3.93，喜歡率 34.8% vs 66.2% |
| 圖 2 使用者 | 每人中位數 9 筆評分、5 支喜歡；18.3% 的使用者喜歡不到 3 支；驗證題 32% 只有 3–4 支歷史 |
| 稀疏度 | 評分矩陣 98.94%；只看「喜歡 × catalog」為 99.37% |
| 圖 3 評分 | 4.0 分最多；喜歡率逐年上升（2014 年 50% → 2019 年 60%），評分量也逐年增加 |
| 圖 4 屬性 | 6 種類型、29 國、170 種葡萄、303 產區、725 酒莊（catalog）；酒莊中位數只有 1 支酒 |
| 圖 5 屬性提升 | 在歷史期內，把每人最後一支喜歡的酒拿出來：和過去喜歡的酒**同酒莊**的機率是隨機酒的 8.4 倍，**同產區** 4.5 倍、同國家 1.9 倍、同主要葡萄 1.7 倍、同類型 1.2 倍；**餐點與釀造方式幾乎沒有訊號**（1.0 倍） |
| 圖 6 tail 連結 | 只有 8% 的 tail 酒和 head 酒同酒莊，但 46% 同產區、73% 同主要葡萄、89% 同國家 → 階層（產區→國家）讓冷門酒能連到熱門酒 |
| 使用者一致性 | 使用者喜歡的酒平均 74% 是同一種類型，23% 只喜歡一種類型 |

## 研究假說

- **H1**：使用者下一支喜歡的酒，和過去喜歡的酒共享具體屬性（酒莊、產區、國家、葡萄）→ 結構化的酒屬性帶有偏好訊號（圖 5）。
- **H2**：熱門度推薦完全推不到 tail 酒（驗證集 tail 答案 HR@10 = 0），而 25% 的驗證答案是 tail → 屬性可以把冷門酒連到使用者喜歡的熱門酒（圖 6），應改善 tail。
- **H3**：同一個模型下，經過正規化、階層化、IDF 與欄位平衡的屬性，比直接 one-hot 原始欄位更好。

## 資料處理設計與理由

| 步驟 | 做法 | 理由（對應 EDA） |
|---|---|---|
| 1. 餐點正規化 | 46 種 → 37 種（合併同義詞，例如 Chicken→Poultry、Cake→Sweet Dessert），再分成 8 個餐點群組 | 20 種餐點出現在不到 5 支酒，同義詞會讓相同意思的酒對不上 |
| 1. 釀造方式拆分 | `Assemblage/Port Blend` → 方式 `Assemblage` + 混釀家族 `Port Blend` | 原始字串把兩層資訊綁在一起，拆開才能共享「混釀」這層 |
| 1. 酒精濃度分級 | 連續 ABV → 5 級（<11、11–12.5、12.5–14、14–16、≥16%） | 原始值有 50 多種，13.0 和 13.5 會被當成完全不同的值 |
| 2. 知識圖譜 | 酒 → 類型 / 方式 / 混釀 / 葡萄 / 餐點 / 酒精等級 / 酒莊 / 產區；產區 → 國家、酒莊 → 產區、餐點 → 群組 | 圖 6：酒莊只能連到 8% 的 tail 酒，加上產區、國家階層後可連到 46–89% |
| 3. 特徵向量 | 每個欄位總權重 1（多值欄位平分）× IDF × 欄位權重，最後 L2 正規化 | 不讓 9 種葡萄的混釀壓過單一品種；罕見的共同值（同酒莊）比常見值（同為紅酒）更有意義，與圖 5 的提升倍數一致 |
| 4. 知識卡 | 每支酒一段模板文字，每一行都直接來自資料 | 若 P3 使用 LLM 或文字嵌入可以直接用；模板產生，沒有幻覺、成本為 0 |
| 歷史統計 | 每支酒在 2020 年以前的評分數、喜歡數、喜歡率 | 只用歷史期；可作為熱門度特徵 |

**刻意不做的事**：不使用 `Body`、`Acidity`、`Vintages`（P1 已移除，可能含 2022 年評論）；歷史統計只用 `history.csv`；餐點與釀造方式雖然訊號弱仍保留，交由欄位權重在驗證集決定。

## 流程圖

![processing pipeline](../results/EDA/fig7_processing_pipeline.png)

```mermaid
flowchart LR
  subgraph A[事前建置：只用 2020 年以前的資料]
    W[wines.csv] --> N[1 正規化<br/>餐點同義詞 + 群組<br/>釀造方式拆分<br/>ABV 分級]
    H[history.csv] --> S[歷史統計]
    N --> KG[2 知識圖譜<br/>12,053 筆三元組]
    N --> F[3 特徵向量<br/>欄位平衡 × IDF × 權重]
    N --> C[4 知識卡]
    S --> C
  end
  subgraph B[每次推薦]
    Q[使用者歷史喜歡的酒] --> P[使用者向量 = 喜歡酒的平均]
    P --> R[為候選酒打分數 → Top-10]
  end
  F --> P
  KG -.-> M[P3 主要模型]
  C -.-> M
```

## 驗證集檢查（非正式實驗，給 P3 / P4 參考）

固定一個最簡單的模型（使用者向量與酒向量的餘弦相似度，可再加熱門度 `beta × log 熱門度`），**只改變資料處理**。驗證題依編號分成兩半：奇數題（A）調整欄位權重與 beta，偶數題（B，2,267 題）報告結果。測試集沒有打開。

| 方法（驗證集 B） | HR@10 | NDCG@10 | tail 答案 NDCG@10 |
|---|---:|---:|---:|
| MostPop | 0.119 | 0.055 | 0.000 |
| 內容推薦：原始屬性 | 0.075 | 0.039 | 0.014 |
| 內容推薦：**處理後屬性**（A 調權重） | 0.090 | 0.049 | **0.020** |
| 內容 + 熱門度：原始屬性 | 0.154 | 0.078 | 0.001 |
| 內容 + 熱門度：**處理後屬性**（A 調權重） | **0.176** | **0.091** | 0.002 |

- 處理後 − 原始（同模型）：NDCG@10 +0.010，bootstrap 95% CI [0.004, 0.017]；加上熱門度後 +0.014，CI [0.007, 0.021] → **H3 成立**（驗證集）。
- 混合方法比 MostPop 高 0.036 NDCG@10，CI [0.028, 0.045]。
- **取捨**：加入熱門度提升整體分數，但 tail 答案幾乎全部推不到（0.020 → 0.002）。H2 只有在不加熱門度時成立，這是 P3 設計主要方法時要處理的問題（例如分開排名或限制熱門度權重）。
- 在 A 調出的欄位權重：國家 4、類型 2、餐點 2、酒莊 1，葡萄 0。消融實驗中拿掉國家下降最多（−0.018）。

完整數字：`results/EDA/table_feature_check_val.csv`、`table_feature_ablation_val.csv`、`feature_check_val.json`。

## 名詞與縮寫

每一題驗證題只有一個正確答案（使用者在 2020 年第一支喜歡、且在 catalog 中的酒），模型從候選酒中排出前 10 名。

| 縮寫 | 全名 | 意思 |
|---|---|---|
| HR@10 | Hit Rate at 10 | 正確答案出現在前 10 名的題目比例。答案在第 1 名或第 10 名都算 1 分，沒進前 10 名算 0 分 |
| NDCG@10 | Normalized Discounted Cumulative Gain at 10 | 同樣只看前 10 名，但排越前面分數越高：答案在第 r 名得 1 / log2(r + 1) 分（第 1 名 1 分、第 2 名 0.63、第 10 名 0.29），沒進前 10 名 0 分，再對所有題目取平均。因為每題只有一個答案，理想分數就是 1 |
| MostPop | Most Popular | 基準方法：不看使用者，只依 2020 年以前每支酒被喜歡的次數排序 |
| head / tail | 熱門 / 冷門酒 | P1 依 2020 年以前的喜歡數，把 catalog 的酒分成熱門的 head（183 支）和冷門的 tail（728 支，占 80%） |
| tail NDCG@10 | — | 只計算「正確答案是 tail 酒」的題目的 NDCG@10，看方法能不能推到冷門酒 |
| Gini | Gini 係數 | 熱門度集中程度，0 = 每支酒一樣熱門，1 = 全部集中在一支酒 |
| lift（提升倍數） | — | 圖 5：「下一支喜歡的酒」與過去喜歡的酒同屬性的比例 ÷ 隨機未評分酒同屬性的比例。8.4× 表示比隨機高 8.4 倍 |
| KG | Knowledge Graph（知識圖譜） | 以（頭實體, 關係, 尾實體）三元組表示的資料，例如 (酒, 來自產區, Porto) |
| IDF | Inverse Document Frequency | 平滑版 log((1 + 總酒數) / (1 + 擁有該值的酒數)) + 1，越少酒共有的值權重越高 |
| L2 正規化 | — | 把向量長度調成 1，兩支酒的內積就等於餘弦相似度 |
| ABV | Alcohol By Volume | 酒精濃度（%） |
| CI | Confidence Interval（信賴區間） | 本專案用 bootstrap：從題目中有放回地重抽 1,000 次，取差值的 2.5% 與 97.5% 分位數。區間不包含 0 才視為差距可信 |
| beta | — | 混合方法中熱門度的權重：分數 = 餘弦相似度 + beta × log(1 + 喜歡數) / 最大值（喜歡數只算 2020 年以前） |
| 驗證集 A / B | — | 驗證題依編號分成奇數（A，用來調整權重）與偶數（B，用來報告結果），避免在同一批題目上調整又評估 |

## 交接

- **P3**：`item_features` 可直接用於內容式或混合式模型；`kg_triples.tsv` 可用於 KG 模型（如 KGAT、路徑推薦）；`wine_cards.jsonl` 可用於 LLM。欄位權重只能用驗證集調整。
- **P4**：建議以「同一模型、`raw` vs `processed`」作為控制變因的資料處理比較，兩者都由 `wine_kg.item_features()` 從同一份 `wines.csv` 產生，只有處理方式不同。
- **P5**：`wines_normalized.csv` 和 `wine_cards.jsonl` 可用於案例研究，描述使用者歷史與答案的屬性；`cost_log.json` 為資料建置成本。

## 成本

| 項目 | 數值 |
|---|---|
| 建置全部處理後資料 | 0.3 秒（單核 CPU），不使用 GPU、LLM 或付費 API，費用 0 元 |
| EDA | 約 6 秒 |
| 驗證集特徵檢查（含約 80 次權重搜尋） | 約 20 秒 |
| 輸出大小 | 約 1.3 MB（`processed/`） |
| 新增一支酒 | 只要加一列屬性並重跑 `build_features.py` |

## 限制

- 屬性是 2022 年蒐集的，P1 已移除已知受影響欄位，但無法完全排除其他欄位的洩漏。
- 餐點同義詞與群組、ABV 分級是人工定義，沒有外部標準。
- 酒莊中位數只有 1 支酒，酒莊特徵對大多數酒沒有作用；冷門酒主要靠產區、國家與葡萄連結。
- 驗證集檢查只用了最簡單的模型，結論是「處理後的特徵有訊號」，不代表主要方法的最終效果。

## 書面與簡報

§4.1 與 §3.2 資料特性的內容寫在全組的書面共筆，簡報內容放在共用簡報（連結見根目錄 README）。
