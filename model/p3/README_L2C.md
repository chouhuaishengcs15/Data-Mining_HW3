# P3 L2-C：Learnable Hybrid（LightFM）與 Strong CF Benchmark

狀態：**Gate 4 待驗收**。延續 Gate 3（commit `a64a0cf`），分支 `p3-learnable-hybrid`。
只用歷史資料（2012–2019）與驗證集（2020）；沒有讀取測試答案，沒有做正式測試，沒有把驗證答案用於訓練。
Validation A、B 都已在前四輪用過，本輪數字標記為 **exploratory iteration L2-C**。
Gate 1–3 的結果只被讀取；本輪輸出在 `results/P3_L2C/`。Gate 3 的假說與 δ = ε = 0.005 沒有更動。

**結論先講：本輪沒有明確改善。** LightFM 沒有有效利用 P2 特徵，整體低於 Item-CF；
Tuned Item-KNN、RP3beta、SLIM-ElasticNet 與原始 Item-CF、EASE 的差異在 Holm 校正後都不顯著。

## 方法

| 模型 | 說明 | 設定（Validation A 選出） |
|---|---|---|
| LightFM LF0／LF1／LF2 | 酒的向量 = 其特徵向量的和，由歷史喜歡紀錄學習。LF0 只有 identity；LF1 加 P2 raw 特徵；LF2 加 P2 processed 特徵 | WARP、32 維、5 epochs、learning rate 0.05、無正則化、單執行緒；三個變體共用 |
| Item-KNN（tuned） | `W[j,i] = c[j,i] / (n[i]^a · n[j]^(1−a) + shrink)`，每個候選保留 top-K 鄰居 | asymmetric cosine a = 0.4、top-100、shrink 50 |
| RP3beta | 使用者–酒二部圖上的三步隨機遊走，對候選的熱門度做 `n[i]^β` 懲罰 | α = 0.75、β = 0.4、top-100 |
| SLIM-ElasticNet | 每支酒一個非負 elastic-net 迴歸 | alpha = 0.003、l1_ratio = 0.1 |

- Item-KNN、RP3beta、SLIM 的公式依 PoliMi RecSys 課程框架的參考實作（`Compute_Similarity_Python`、`RP3betaRecommender`、`SLIMElasticNetRecommender`）。
- 全部模型都以 `score(u, i) = Σ_{j ∈ 歷史} W[j, i]` 計分（LightFM 為 `使用者向量 · 酒向量 + 酒的 bias`），同一個二元矩陣 R（10,024 × 1,007）。
- RP3beta 走的是使用者–酒的互動圖，與 L2-A 的酒–屬性 KG-PPR 是不同方法。
- 架構圖：`results/P3_L2C/method_architecture_l2c.svg`。

### LightFM 實際輸入的 item feature 矩陣

LightFM 只在 `Dataset.build_item_features(normalize=True)` 裡做列正規化；本實作不使用該函式，
直接把自己組好的稀疏矩陣交給 `fit_partial`，所以模型看到的就是下表，沒有被再次正規化。

| 變體 | 矩陣 | 形狀 | metadata 區塊 |
|---|---|---|---|
| LF0 | `[ I ]` | 1,007 × 1,007 | 無 |
| LF1 | `[ I \| X_raw ]` | 1,007 × 2,483 | P2 `item_features_raw.npz` 原樣；每列 L2 範數 1；平均 11.7 個非零 |
| LF2 | `[ I \| X_processed ]` | 1,007 × 2,410 | P2 `item_features_processed.npz` 原樣（保留 IDF 與欄位權重）；每列 L2 範數 1；平均 14.5 個非零 |

Identity 區塊每列是一個 1，metadata 區塊每列範數也是 1，兩個變體的區塊比例相同（`METADATA_SCALE = 1`）。
使用者特徵只有 UserID。訓練資料是 `history.csv` 中 `Liked == 1` 的 57,696 筆。

## 執行（專案根目錄）

```
~/.venvs/hw03-lightfm/bin/python model/p3/lightfm_train.py --mode search   # LightFM 搜尋用訓練（seed 0）
python model/p3/run_l2c.py --stage A                                       # 全部模型在 Validation A 上選設定並凍結
~/.venvs/hw03-lightfm/bin/python model/p3/lightfm_train.py --mode final    # 以凍結設定訓練 3 個 seed
python model/p3/run_l2c.py --stage B                                       # Validation B 評估
python -m pytest model/p3/tests -q                                         # 100 個測試
```

LightFM 1.17 在 Python 3.13 無法安裝，所以放在獨立的 Python 3.9 虛擬環境（`~/.venvs/hw03-lightfm`，只裝 numpy、scipy、lightfm），
沒有動到既有環境。主流程不需要 lightfm：3 個 seed 的最終向量（只保留驗證題目的使用者）已提交在 `results/P3_L2C/lightfm/final_compact/`，
不裝 lightfm 也能重跑 Stage B。重新訓練得到的向量雜湊完全相同。

## 實驗協定

1. **Stage A**（只用 Validation A）：NDCG@10 → HR@10 → MRR → 網格順序。共 144 組設定，全部保存在 `tuning_*_A.csv`。
   - Item-KNN 分兩階段：先 cosine 的 top-K × shrink（20 組），再在最佳點測 asymmetric 指數（4 組）。
   - RP3beta：α × β × top-K 共 24 組。SLIM：6 組。
   - LightFM：{WARP, BPR} × {16, 32, 64} × epochs，seed 0。LF0／LF1／LF2 的共同設定**在 LF1（raw）上選**。
2. **LightFM 的 epoch 網格延伸過一次**：原訂 {10, 30, 50}，第一次 Stage A 三個變體的最佳值都落在 10（下界），而且越訓練越差，
   所以加入 {2, 5} 重跑 Stage A。這是在評估任何 L2-C 模型的 Validation B 之前做的，已寫入凍結的設定檔。其他網格沒有更動。
3. **Stage B**：凍結後才評估。LightFM 用 3 個 seed（0、1、2），每題指標先對 seed 取平均再做 paired bootstrap；另列各 seed 的結果。
4. **多重比較**：7 組主要比較在看 B 之前固定（寫在 `run_l2c.py` 的 `PRIMARY` 與設定檔），以整體 NDCG@10 的 bootstrap p 值做 Holm 校正。
   其餘比較都是未校正的探索性結果。

## 結果（Validation B，n = 2,267）

| 模型 | HR@10 | NDCG@10 | MRR | Head NDCG | Tail NDCG | Tail 命中（共 575） | Coverage@10 | TailShare@10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| MostPop | 0.1195 | 0.0555 | 0.0523 | 0.0743 | 0.0000 | 0 | 0.020 | 0.000 |
| Feature content raw | 0.0723 | 0.0380 | 0.0379 | 0.0464 | 0.0133 | 16 | 0.694 | 0.450 |
| Feature content processed | 0.0869 | 0.0467 | 0.0453 | 0.0568 | 0.0169 | 19 | 0.752 | 0.465 |
| Item-CF（原始） | 0.2078 | 0.1034 | 0.0897 | 0.1374 | 0.0035 | 6 | 0.648 | 0.052 |
| Gate 1 Fixed hybrid processed | 0.2056 | 0.1042 | 0.0916 | 0.1381 | 0.0043 | 6 | 0.457 | 0.027 |
| EASE（λ=300） | 0.2157 | 0.1078 | 0.0923 | 0.1442 | 0.0006 | 1 | 0.209 | 0.003 |
| **Item-KNN（tuned）** | 0.2060 | 0.1038 | 0.0908 | 0.1388 | 0.0007 | 1 | 0.267 | 0.007 |
| **RP3beta** | 0.2091 | 0.1063 | 0.0927 | 0.1422 | 0.0007 | 1 | 0.705 | 0.062 |
| **SLIM-ElasticNet** | 0.2069 | 0.1061 | 0.0926 | 0.1416 | 0.0015 | 3 | 0.246 | 0.008 |
| **LightFM LF0**（identity） | 0.1970 | 0.0982 | 0.0865 | 0.1314 | 0.0007 | 1.0 | 0.157 | 0.002 |
| **LightFM LF1**（+ raw） | 0.1886 | 0.0919 | 0.0801 | 0.1225 | 0.0018 | 3.0 | 0.270 | 0.017 |
| **LightFM LF2**（+ processed） | 0.1895 | 0.0947 | 0.0834 | 0.1258 | 0.0031 | 5.3 | 0.293 | 0.021 |

LightFM 為 3 個 seed 的平均。NDCG@10 的 seed 標準差：LF0 0.0002、LF1 0.0001、LF2 0.0024（三個 seed 為 0.0926／0.0973／0.0942）。

### 七組主要比較（整體 NDCG@10，Holm 校正）

| 比較 | 差 | 95% CI | p | Holm p | Tail 差（95% CI） | A 上的差（95% CI） |
|---|---:|---|---:|---:|---|---|
| LightFM processed − raw（LF2 − LF1） | +0.0028 | [−0.0021, +0.0078] | 0.246 | 1.000 | +0.0013 [+0.0001, +0.0028] | −0.0040 [−0.0085, +0.0004] |
| LightFM metadata − identity（LF2 − LF0） | −0.0035 | [−0.0095, +0.0023] | 0.242 | 1.000 | +0.0024 [+0.0004, +0.0049] | −0.0030 [−0.0090, +0.0027] |
| LightFM − Item-CF（LF2） | −0.0087 | [−0.0163, −0.0015] | 0.017 | 0.102 | −0.0004 [−0.0031, +0.0022] | −0.0119 [−0.0192, −0.0043] |
| LightFM − EASE（LF2） | −0.0131 | [−0.0199, −0.0062] | 0.001 | **0.007** | +0.0025 [+0.0004, +0.0051] | −0.0190 [−0.0257, −0.0121] |
| Tuned Item-KNN − Item-CF | +0.0003 | [−0.0035, +0.0041] | 0.839 | 1.000 | −0.0028 [−0.0058, −0.0005] | +0.0039 [+0.0001, +0.0082] |
| RP3beta − Item-CF | +0.0029 | [−0.0022, +0.0078] | 0.243 | 1.000 | −0.0028 [−0.0058, −0.0005] | +0.0053 [+0.0001, +0.0107] |
| RP3beta − EASE | −0.0015 | [−0.0061, +0.0030] | 0.536 | 1.000 | +0.0001 [0.0000, +0.0002] | −0.0018 [−0.0067, +0.0032] |

校正後唯一顯著的是 **LightFM 低於 EASE**。

### 要照實說的幾件事

- **LightFM 沒有有效利用 P2 特徵。** 加入 metadata 後整體分數不升反降（LF2 − LF0 = −0.0035，LF1 − LF0 = −0.0064），
  三個變體都低於 Item-CF。Metadata 的可見效果只在 tail 與覆蓋率：tail 命中由 1 題增到 3–5 題，Coverage@10 由 0.157 增到 0.27–0.29。
- **Raw vs Processed 在 LightFM 下沒有一致的方向。** B 上 +0.0028、A 上 −0.0040，兩者區間都包含 0；
  LF2 的 seed 標準差（0.0024）與這個差距同量級。
- **LightFM 很快過擬合。** 在 A 上 5 個 epoch 之後準確度持續下降；選到的設定是搜尋範圍內最少訓練的那一端附近。
  沒有測正則化（`item_alpha`、`user_alpha` 固定為 0）與其他 learning rate，這是本輪搜尋範圍的限制。
- **用單一 seed 選設定偏樂觀。** LF1 在搜尋時（seed 0）A 上是 0.0959，凍結後 3 個 seed 的平均是 0.0903。
- **各自調參的 LF2（16 維）在 B 上沒有比較好**：0.0935，低於共同設定的 0.0947。
- **Tuned Item-KNN 在 A 上的改善沒有延續到 B。** A：+0.0039（CI [+0.0001, +0.0082]）；B：+0.0003。
  而且它的 tail 命中由 6 題掉到 1 題，Coverage@10 由 0.648 掉到 0.267。調參讓它變得更像 EASE。
- **RP3beta 是本輪最接近「有用」的模型，但也沒有明確勝出。** 整體 0.1063，與 EASE 的差 −0.0015 不顯著；
  Coverage@10 0.705 是所有強 CF 模型中最高的（EASE 0.209）。但 tail 答案只命中 1 題，比 Item-CF 的 6 題差（差異區間不含 0）。
  也就是說它推出很多不同的酒，包括冷門酒（TailShare 0.062），卻沒有命中 tail 答案。A 上它的 tail NDCG 是 0.0115，B 上是 0.0007，兩半差很多。
- **SLIM-ElasticNet 與 EASE 沒有可分辨的差異**（−0.0017，CI [−0.0058, +0.0024]）。
- **沒有任何模型同時在整體與 tail 上優於 Item-CF**（`overall_tail_vs_itemcf_B.csv`；Gate 3 的門檻只作為參考線列出，沒有用於選型）。

## 成本

| 模型 | 離線建置／訓練（選定設定） | 單題推論（約 900 候選計分＋排序，平均） |
|---|---:|---:|
| Item-CF（原始） | 0.09 秒 | 0.05 毫秒 |
| Item-KNN（tuned） | 0.02 秒（共現矩陣已有） | 0.06 毫秒 |
| RP3beta | 0.02 秒 | 0.04 毫秒 |
| EASE | 0.04 秒 | 0.06 毫秒 |
| SLIM-ElasticNet | 1.1 秒（1,007 個迴歸） | 0.03 毫秒 |
| LightFM | 0.2 秒（LF0）／0.8–0.9 秒（LF1、LF2），每個 seed | 0.05 毫秒 |

Stage A 搜尋：Item-KNN 7 秒、RP3beta 6 秒、SLIM 6 秒、LightFM 訓練 129 秒（90 個快照，單執行緒）。
無 GPU、無付費 API。LightFM 對新使用者需要重新訓練或 fold-in，其他模型只需要使用者的歷史清單。

## 參考資料的確認情況

- **LightFM**（Kula 2015）：使用官方套件 1.17；已確認正規化只發生在 `Dataset.build_item_features`，`fit_partial` 不會動輸入矩陣。
- **Item-KNN／RP3beta／SLIM**：公式依 PoliMi 課程框架的原始碼逐項對照（分母、top-K 保留方向、β 懲罰位置、列正規化）。
- **Kaggle 2025 Recommender Challenge**（ZhengJinFa168）：該 repo 用 ItemKNN（shrink 10、topK 100）、SLIM-ElasticNet、RP3beta、EASE 與混合；
  其 README 也回報 SLIM + RP3beta 混合與 XGBoost 重排沒有可量測的提升。資料集與指標（MAP@20）不同，數字不能比較。
- **X-Model4Rec**：其 GitHub README 只有資料集介紹，沒有實驗協定細節；我沒有讀到論文本文，
  因此沒有自行確認它的 rating threshold 與過濾規則，也沒有與它的成績做任何比較。

## 輸出（`results/P3_L2C/`）

| 檔案 | 內容 |
|---|---|
| `candidate_config.json`、`.sha256` | 凍結的設定、主要比較清單、LightFM 輸入矩陣描述、epoch 網格延伸紀錄 |
| `tuning_itemknn_A.csv`、`tuning_rp3beta_A.csv`、`tuning_slim_A.csv`、`tuning_lightfm_A.csv` | Stage A 全部 144 組設定（只有 Validation A），含 head／tail／coverage |
| `model_comparison.csv`、`slice_results.csv` | 13 個模型 × A／B／all 與切片（LightFM 為 seed 平均，含 seed 標準差） |
| `seed_variability.csv` | LightFM 各 seed 的指標 |
| `primary_comparisons_holm.csv` | 七組主要比較：差、CI、p、Holm p、head／tail、A 上的差 |
| `bootstrap_results.json` | 22 組比較的 paired bootstrap（主要＋探索性） |
| `overall_tail_vs_itemcf_B.csv` | 各模型相對 Item-CF 的整體／head／tail 差 |
| `per_question_metrics.csv.gz`、`validation_top10.csv.gz` | 每題指標與 Top-10（LightFM 的 Top-10 為 seed 0） |
| `lightfm/final_compact/*.npz`、`lightfm/train_log_*.json`、`lightfm/user_ids.npy` | 最終 LightFM 向量（3 seeds）與訓練紀錄 |
| `cost_log.json`、`experiment_manifest.json` | 成本、環境、輸入與輸出雜湊 |
| `method_architecture_l2c.svg` | 模型架構圖 |

## 限制

- P4 尚無共用評估程式（`main` 上仍沒有）；同分規則（WineID 遞增）與排名格式仍是暫定。
- A、B 兩半都已被反覆使用；只有七組主要比較做了 Holm 校正。
- LightFM 的搜尋範圍有限（兩種 loss、三種維度、五個 epoch 值、單一 learning rate、無正則化、metadata 區塊比例固定為 1）。
  結論是「在這個範圍內 LightFM 沒有用到 P2 特徵」，不是「可學習的 hybrid 一定無效」。
- Tail 的結論建立在 575 題中 1–6 題的命中數上。
- Gate 1 留下的 P2 重現差異與 npz 位元組問題照舊。測試集尚未使用。
