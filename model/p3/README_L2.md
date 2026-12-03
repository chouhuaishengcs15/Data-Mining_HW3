# P3 L2-A：Multi-representation Benchmark（Feature／Knowledge Graph／Text）

狀態：**Gate 2 待驗收**。延續 Gate 1（commit `dbce92d`），分支 `p3-multi-representation`。
只用歷史資料（2012–2019）與驗證集（2020）；沒有讀取測試答案，沒有做正式測試。
Validation B 已被 P2 與 Gate 1 用過，本輪所有數字標記為 **exploratory iteration L2-A**，不是獨立測試證據。
Gate 1 的 `results/P3/` 只被讀取，沒有改動；本輪輸出在 `results/P3_L2/`。

## 比較的方法

| 方向 | 模型 | raw 版本 | processed 版本 | 共同演算法 |
|---|---|---|---|---|
| A 特徵 | Feature content（沿用 Gate 1） | 原始欄位 one-hot（1,476 維） | P2 特徵（1,403 維） | 使用者向量 = 喜歡酒的平均 → L2 → cosine |
| A 協同 | Item-CF（沿用）、**EASE**（新增） | — | — | 同一個二元矩陣 R（10,024 × 1,007） |
| B 知識圖譜 | **KG-PPR** | 由 `wines.csv` 原始欄位建的酒–屬性圖（2,483 節點、11,825 邊） | P2 `kg_triples.tsv`（2,410 節點、12,053 邊） | Personalized PageRank |
| C 文字 | **Text embedding** | 原始屬性的 6 行酒卡（平均 63 tokens） | P2 酒卡（平均 85 tokens） | 凍結的 `intfloat/e5-small-v2` → cosine |

- **EASE**：`G = RᵀR + λI`，以 Cholesky 解 `P = G⁻¹`，`B_ij = −P_ij / P_jj`、對角線 0，分數 `r_u B`。float64，無迭代。
- **KG-PPR**：每筆三元組是一條權重 1 的無向邊；隨機遊走轉移矩陣；以 `1 − damping` 的機率跳回使用者喜歡的酒（均勻）；
  power iteration 到 L1 變化 < 1e-10。兩個圖都**不含使用者或互動**。PPR 對種子是線性的，所以先算每支酒當種子的向量，單題只做平均。
- **Text**：依模型卡的對稱相似度慣例加 `query: ` 前綴、mean pooling、L2、最長 512 tokens（沒有任何酒卡被截斷）。
  沒有 fine-tuning，也**沒有用生成式 LLM 排序**；這是 Semantic／Text Embedding-based Recommendation。
  兩種酒卡都移除了 P2 原卡的「Before 2020: likes / ratings / mean」統計行與標題的 WineID，避免互動資訊只出現在一邊。
- 流程圖：`results/P3_L2/method_pipeline_l2.svg`。

## 執行（專案根目錄）

```
python model/p3/textcards.py                     # 產生 raw / processed 酒卡
python model/p3/text_encode.py                   # 離線編碼（需要 torch + transformers；只需跑一次）
python model/p3/run_l2.py --stage all            # Stage A 調參並凍結 → Stage B 評估
python model/p3/run_l2.py --stage B --write-rankings   # 另外輸出全部模型的完整排名（檔案大，未提交）
python model/p3/draw_pipeline_l2.py
python -m pytest model/p3/tests -q               # 72 個測試
```

`text_encode.py` 以外的程式只需要 numpy／scipy／pandas；酒卡向量已提交在 `results/P3_L2/text/`，不裝 torch 也能重跑其餘流程。
本次編碼環境：Python 3.9.19、torch 2.8.0、transformers 4.57.1、CPU。全部流程約 2 分鐘。

## 實驗協定

1. **Stage A**（只用 Validation A，2,268 題）：EASE 的 λ ∈ {1, 10, 30, 100, 300, 1000}；KG-PPR 的 damping ∈ {0.5, 0.75, 0.85, 0.95}；
   Text 沒有超參數。選擇規則 NDCG@10 → HR@10 → MRR → 參數值小者。
   KG 的嚴格控制實驗用**同一個 damping**：取 raw 圖與 processed 圖在 A 上 NDCG@10 平均最高者。
   結果寫入 `results/P3_L2/candidate_config.json` 並記錄 SHA256。
2. **Stage B**：核對設定雜湊後才評估 Validation B。之後的數字不回頭改設定。
3. Gate 1 的模型由 Gate 1 凍結的設定重建，沒有重新調參；程式會檢查重建出的數字與 `results/P3/validation_results.csv` 完全一致。
4. 同一種模型的 raw vs processed 是嚴格控制實驗（演算法與超參數相同）。不同表示法之間的比較是 model／representation benchmark，不是單變因實驗。
5. 預先定義的比較全部保存在 `bootstrap_results.json`（28 組 × 切片 × 指標），不論正負。信賴區間沒有做多重比較校正。

## 結果（Validation B，n = 2,267）

Stage A 選到：EASE λ = 300；KG damping = 0.5（共同；各自調時 raw 0.75、processed 0.5）。

| 模型 | HR@10 | NDCG@10 | MRR | Head NDCG | Tail NDCG | Tail HR@10 | Coverage@10 | TailShare@10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| MostPop | 0.1195 | 0.0555 | 0.0523 | 0.0743 | 0.0000 | 0.0000 | 0.020 | 0.000 |
| Item-CF | 0.2078 | 0.1034 | 0.0897 | 0.1374 | 0.0035 | 0.0104 | 0.648 | 0.052 |
| **EASE**（λ=300） | 0.2157 | 0.1078 | 0.0923 | 0.1442 | 0.0006 | 0.0017 | 0.209 | 0.003 |
| Feature content raw | 0.0723 | 0.0380 | 0.0379 | 0.0464 | 0.0133 | 0.0278 | 0.694 | 0.450 |
| Feature content processed | 0.0869 | 0.0467 | 0.0453 | 0.0568 | 0.0169 | 0.0330 | 0.752 | 0.465 |
| **KG-PPR raw** | 0.0741 | 0.0363 | 0.0348 | 0.0416 | 0.0206 | 0.0452 | 0.877 | 0.592 |
| **KG-PPR processed** | 0.0723 | 0.0355 | 0.0335 | 0.0409 | 0.0198 | 0.0400 | 0.845 | 0.597 |
| **Text raw** | 0.0759 | 0.0373 | 0.0356 | 0.0466 | 0.0098 | 0.0226 | 0.619 | 0.516 |
| **Text processed** | 0.0768 | 0.0368 | 0.0348 | 0.0456 | 0.0109 | 0.0278 | 0.616 | 0.517 |
| Fixed hybrid raw（M0） | 0.2034 | 0.1018 | 0.0890 | 0.1354 | 0.0028 | 0.0070 | 0.425 | 0.022 |
| Fixed hybrid processed（M1） | 0.2056 | 0.1042 | 0.0916 | 0.1381 | 0.0043 | 0.0104 | 0.457 | 0.027 |

### Raw vs Processed（嚴格控制，NDCG@10 差與 95% CI）

| 模型 | raw | processed | 差 | 95% CI | Tail 差（95% CI） | A 上的差 |
|---|---:|---:|---:|---|---|---:|
| Feature content | 0.0380 | 0.0467 | **+0.0087** | [+0.0022, +0.0148] | +0.0036 [−0.0048, +0.0115] | +0.0088 |
| Fixed hybrid（feature） | 0.1018 | 0.1042 | +0.0024 | [−0.0015, +0.0063] | +0.0015 [+0.0002, +0.0033] | +0.0003 |
| KG-PPR | 0.0363 | 0.0355 | −0.0008 | [−0.0028, +0.0013] | −0.0009 [−0.0054, +0.0033] | −0.0022 |
| Text embedding | 0.0373 | 0.0368 | −0.0005 | [−0.0029, +0.0020] | +0.0010 [−0.0008, +0.0033] | −0.0012 |
| Hybrid，KG 取代內容分支（0.2/0.6/0.2） | 0.1042 | 0.1040 | −0.0002 | [−0.0014, +0.0011] | +0.0001 | −0.0015 |
| Hybrid，Text 取代內容分支（0.2/0.6/0.2） | 0.1007 | 0.1007 | −0.0001 | [−0.0017, +0.0014] | 0.0000 | −0.0008 |

### 模型之間（Validation B，NDCG@10 差與 95% CI）

| 比較 | Overall | Head | Tail |
|---|---|---|---|
| EASE − Item-CF | +0.0044 [−0.0003, +0.0090] | +0.0069 [+0.0008, +0.0131] | −0.0029 [−0.0058, −0.0005] |
| EASE − M1 | +0.0036 [−0.0017, +0.0089] | +0.0061 [−0.0008, +0.0133] | −0.0036 [−0.0072, −0.0008] |
| KG-PPR processed − Feature processed | −0.0111 [−0.0164, −0.0058] | −0.0159 [−0.0223, −0.0089] | +0.0029 [−0.0046, +0.0102] |
| Text processed − Feature processed | −0.0099 [−0.0156, −0.0039] | −0.0112 [−0.0193, −0.0036] | −0.0060 [−0.0134, +0.0014] |
| Hybrid(KG) − M1 | −0.0002 [−0.0034, +0.0030] | | |
| Hybrid(Text) − M1 | −0.0035 [−0.0073, +0.0002] | | |

EASE − Item-CF 在 Validation A 上是 +0.0071，CI [+0.0024, +0.0117]。

### 要照實說的幾件事

- **EASE 的整體分數略高於 Item-CF，但代價是長尾與覆蓋率。** A、B 兩半方向一致，但 B 的區間剛好包含 0；
  tail NDCG 由 0.0035 降到 0.0006（差異區間不含 0），Coverage@10 由 0.648 降到 0.209。λ 越大越偏熱門。
- **三種知識表示法中，只有 P2 的 processed 特徵向量有資料處理的改善證據。** KG 與 Text 的 processed 版本都沒有比 raw 好，
  KG 在 A 上甚至是顯著的負值（−0.0022，CI [−0.0043, −0.0001]）。
- **KG-PPR 與 Text embedding 的整體準確度都明顯低於 processed 特徵**，只和 raw one-hot 相當。
- **KG-PPR 的 tail 分數與覆蓋率最高**（tail NDCG 0.020、Coverage@10 0.88），但它與 Feature processed 在 tail 上的差異區間包含 0。
- **固定權重的融合用不到這些長尾訊號。** 把 KG 或 Text 放進內容分支後，整體與 tail 都沒有改善（Hybrid(KG) tail NDCG 0.0042，M1 為 0.0043）。
- 訊號有互補性但目前沒被利用：Validation B 的 575 題 tail 答案中，Item-CF 命中 6 題、M1 命中 6 題，
  而 Item-CF、Feature、KG、Text 任一命中的有 38 題（這是不可達成的上界，只用來說明互補程度）。
- KG 的 damping 選在網格下界 0.5；B 上（凍結後才算）0.5–0.85 幾乎沒有差別，0.95 明顯較差。沒有為此擴大網格。
- Text encoder 是外部預訓練模型，可能帶有酒款的外部知識，也可能在預訓練語料看過 2020 年後的文字，
  嚴格說不受本資料集時間切分的約束；實際結果沒有優勢，這項疑慮沒有造成有利偏差的跡象，但無法排除。

## 成本

| 項目 | 離線建置 | 單題推論（約 900 候選計分＋排序，平均） |
|---|---:|---:|
| Item-CF | 0.12 秒 | 0.06 毫秒 |
| EASE | 0.04 秒（RᵀR ＋ 一次 Cholesky） | 0.06 毫秒 |
| Feature content | 0.01 秒（讀 P2 矩陣） | 0.7–0.8 毫秒 |
| KG-PPR | 0.7 秒（建圖＋1,007 個種子的 PPR，32 次迭代） | 0.06 毫秒 |
| Text embedding | 13–19 秒（CPU 編碼 1,007 張卡；模型 33.4M 參數、下載 129 MB） | 0.22 毫秒 |
| Fixed hybrid（M1） | — | 0.8–0.9 毫秒 |

Stage A 調參共 280 組設定、約 9 秒。無 GPU、無付費 API、沒有生成式 LLM。數字隨機器變動，以 `cost_log.json` 為準。

## 輸出（`results/P3_L2/`）

| 檔案 | 內容 |
|---|---|
| `candidate_config.json`、`.sha256` | 凍結的設定 |
| `tuning_validation_A.csv`、`fusion_grid_search_A.csv` | Stage A 的全部調參結果（只有 Validation A） |
| `model_comparison.csv` | 27 個模型 × A／B／all：指標、head／tail、coverage、tail share、成本 |
| `representation_comparison.csv` | 各表示法 raw vs processed 的差與信賴區間（含非控制的各自調參版本） |
| `slice_results.csv` | 切片（overall／head／tail／歷史長度） |
| `bootstrap_results.json` | 全部預先定義的 paired bootstrap |
| `sensitivity_B_postfreeze.csv` | 凍結後才算的 λ 與 damping 在 B 上的結果，僅供觀察 |
| `per_question_metrics.csv.gz`、`validation_top10.csv.gz` | 每個模型每題的名次、指標與 Top-10 |
| `kg_stats.json` | 兩個圖的節點、邊、度數分布、PPR 迭代次數與時間 |
| `text/` | raw／processed 酒卡、向量（`.npy`）、編碼設定與 token 統計 |
| `cost_log.json`、`experiment_manifest.json` | 成本、環境、輸入與輸出雜湊 |
| `method_pipeline_l2.svg` | 三種表示法的流程圖 |
| `rankings/`（未提交，預設不產生） | 完整候選排名；用 `--write-rankings` 重建 |

## 尚未解決／限制

- P4 尚無共用評估程式；同分規則（WineID 遞增）與排名格式仍是暫定。
- Gate 1 留下的兩個問題仍在：P2 表中 6 格 0.0001–0.0002 的重現差異、P2 特徵 npz 位元組不可重現（陣列內容相同）。
- Validation B 已被重複查看；本輪 28 組比較沒有做多重比較校正，區間只能當描述性證據。
- KG 只測了 PPR 一種演算法與單位邊權重；Text 只測了一個小型 encoder 與一種酒卡格式。結論限於這些設定。
- 測試集尚未使用。
