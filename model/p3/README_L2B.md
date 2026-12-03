# P3 L2-B：Interaction-aware Adaptive Hybrid

狀態：**Gate 3 待驗收**。延續 Gate 2（commit `431d361`），分支 `p3-adaptive-hybrid`。
只用歷史資料（2012–2019）與驗證集（2020）；沒有讀取測試答案，沒有做正式測試。
Validation B 已在 P2、Gate 1、Gate 2 用過，本輪數字標記為 **exploratory iteration L2-B**。
Gate 1（`results/P3/`）與 Gate 2（`results/P3_L2/`）的結果只被讀取；本輪輸出在 `results/P3_L2B/`。

**結論先講：假說沒有被支持。** 在事先凍結的門檻下，沒有任何設定能同時把整體 NDCG 損失控制在 0.005 內並讓 tail NDCG 提升 0.005。

## 假說與方法

固定權重的融合對每支候選酒用同一組權重；冷門酒的協同過濾證據少，可能應該更依賴知識分數。

```
s(u, i) = g(i) · F̂(u, i) + (1 − g(i)) · Ĉ(u, i)          g(i) = HistoryLikes_i / (HistoryLikes_i + τ)
```

- `F̂`：Item-CF 分數；`Ĉ`：P2 Feature content 分數；兩者沿用 Gate 1 的每題候選內 min-max。沒有額外的熱門度分支。
- `g` 只看**候選酒自己**在 2019 年底前的喜歡數。不看答案、不看答案的 head／tail 標籤、不看使用者。
- `HistoryLikes` 只是協同過濾證據量的代理，不是校準過的信心或不確定性。
- 對照的固定兩分支模型：`s = w · F̂ + (1 − w) · Ĉ`，`w ∈ {0, 0.1, …, 1}`。

## 事先凍結的驗收標準

寫在 `run_l2b.py` 的 `CRITERIA`，並存入凍結的設定檔；在算出任何數字前決定。

| 項目 | 值 |
|---|---|
| 參考模型 | 同一 split 上的 Item-CF |
| 整體 NDCG@10 容忍損失 δ | 0.005 |
| Tail NDCG@10 改善目標 ε | 0.005 |

Validation A 上的選擇規則（Adaptive 與 Fixed 相同）：

1. 保留整體 NDCG@10 ≥ Item-CF − δ 的非退化設定（固定模型的純 CF、純內容兩個端點不算）。
2. 取 tail NDCG@10 最高者。
3. 同分時取整體 NDCG@10 高者，再依固定順序（τ 小者／CF 權重大者）。
4. 沒有可行設定就不選，不放寬門檻。

Raw／Processed 的嚴格控制實驗共用**在 raw 上選出**的設定。
Validation B 上只有在「模型 − Item-CF」整體差的 95% CI 下限高於 −δ 時，才說 non-inferior；CI 包含 0 不當作沒有退步的證據。

## 執行（專案根目錄）

```
python model/p3/run_l2b.py --stage all                 # Stage A 選設定並凍結 → Stage B 評估與機制分析
python model/p3/run_l2b.py --stage B --write-rankings  # 另外輸出完整排名（未提交）
python -m pytest model/p3/tests -q                     # 85 個測試
```

全部流程約 1 分鐘，CPU。只需要 numpy／scipy／pandas（Gate 2 的酒卡向量本輪沒有用到）。

## Stage A（Validation A，n = 2,268）

Item-CF：整體 NDCG@10 = 0.0981、tail NDCG@10 = 0.0120。可行條件為整體 ≥ 0.0931，tail 目標為 ≥ 0.0170。

| 模型 | 依規則選到 | A 整體差 | A tail 差 | 達到 ε？ |
|---|---|---:|---:|---|
| Adaptive Item-CF + Feature（主要方法） | τ = 1 | +0.0004 | +0.0002 | 否 |
| Fixed Item-CF + Feature | CF 權重 0.6 | −0.0009 | +0.0018 | 否 |
| Adaptive EASE + Feature | τ = 1 | +0.0061 | −0.0096 | 否 |
| Adaptive Item-CF + KG-PPR | τ = 30 | −0.0016 | +0.0023 | 否 |

58 組設定（含 raw／processed）中，**同時可行且達到 tail 目標的是 0 組**。
能把 tail 提高 0.005 以上的設定（例如 Adaptive + Feature processed 的 τ = 300，tail +0.0114）整體都掉 0.01 以上。
主要方法選到的 τ = 1 讓 head 酒的 g ≈ 0.99、tail 酒的 g 中位數 0.91，實際上幾乎就是 Item-CF。

## Stage B（Validation B，n = 2,267，凍結設定）

| 模型 | 設定 | HR@10 | NDCG@10 | Head NDCG | Tail NDCG | Tail 命中（共 575） | Coverage@10 | TailShare@10 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| MostPop | | 0.1195 | 0.0555 | 0.0743 | 0.0000 | 0 | 0.020 | 0.000 |
| Item-CF（參考） | | 0.2078 | 0.1034 | 0.1374 | 0.0035 | 6 | 0.648 | 0.052 |
| EASE | λ = 300 | 0.2157 | 0.1078 | 0.1442 | 0.0006 | 1 | 0.209 | 0.003 |
| Feature content raw / processed | | 0.0723 / 0.0869 | 0.0380 / 0.0467 | 0.0464 / 0.0568 | 0.0133 / 0.0169 | 16 / 19 | 0.694 / 0.752 | 0.450 / 0.465 |
| Gate 1 Fixed hybrid raw / processed | 0.2/0.6/0.2 | 0.2034 / 0.2056 | 0.1018 / 0.1042 | 0.1354 / 0.1381 | 0.0028 / 0.0043 | 4 / 6 | 0.425 / 0.457 | 0.022 / 0.027 |
| Fixed Item-CF + Feature raw / processed | w = 0.6 | 0.1941 / 0.1945 | 0.0982 / 0.0975 | 0.1294 / 0.1282 | 0.0064 / 0.0073 | 10 / 10 | 0.586 / 0.639 | 0.051 / 0.080 |
| **Adaptive Item-CF + Feature raw / processed** | τ = 1 | 0.2078 / 0.2095 | 0.1039 / 0.1048 | 0.1382 / 0.1392 | 0.0030 / 0.0036 | 5 / 6 | 0.645 / 0.603 | 0.050 / 0.042 |
| Adaptive EASE + Feature raw / processed | τ = 1 | 0.2095 / 0.2139 | 0.1058 / 0.1073 | 0.1416 / 0.1435 | 0.0006 / 0.0006 | 1 / 1 | 0.244 / 0.233 | 0.039 / 0.007 |
| Adaptive Item-CF + KG-PPR raw / processed | τ = 30 | 0.2007 / 0.1989 | 0.1021 / 0.1018 | 0.1342 / 0.1338 | 0.0074 / 0.0079 | 8 / 9 | 0.597 / 0.593 | 0.081 / 0.086 |

### 對驗收標準的檢查（相對 Item-CF，NDCG@10 差與 95% CI）

| 模型 | Overall | Non-inferior（下限 > −0.005） | Tail | Tail ≥ +0.005 | Head |
|---|---|---|---|---|---|
| **Adaptive Item-CF + Feature processed**（τ=1） | +0.0014 [+0.0007, +0.0023] | 是 | +0.0001 [0.0000, +0.0002] | **否** | +0.0018 [+0.0009, +0.0029] |
| Adaptive Item-CF + Feature raw（τ=1） | +0.0005 [0.0000, +0.0011] | 是 | −0.0005 [−0.0016, +0.0001] | 否 | +0.0008 [+0.0002, +0.0016] |
| Fixed Item-CF + Feature processed（w=0.6） | −0.0059 [−0.0120, 0.0000] | 否 | +0.0037 [+0.0014, +0.0067] | 否 | −0.0092 [−0.0171, −0.0009] |
| Fixed Item-CF + Feature raw（w=0.6） | −0.0052 [−0.0099, −0.0009] | 否 | +0.0029 [+0.0008, +0.0057] | 否 | −0.0079 [−0.0140, −0.0021] |
| Adaptive EASE + Feature processed（τ=1） | +0.0039 [−0.0008, +0.0084] | 是 | −0.0029 [−0.0058, −0.0005] | 否 | +0.0062 [0.0000, +0.0124] |
| Adaptive Item-CF + KG-PPR processed（τ=30） | −0.0016 [−0.0044, +0.0011] | 是 | +0.0044 [+0.0009, +0.0085] | 否（差 0.0006） | −0.0036 [−0.0073, −0.0001] |
| Adaptive Item-CF + Feature processed，各自調參（τ=30，非控制） | −0.0044 [−0.0074, −0.0016] | 否 | +0.0033 [+0.0003, +0.0069] | 否 | −0.0071 [−0.0107, −0.0033] |

**沒有任何模型同時滿足兩個條件。**

### 四組指定的比較（主要方法，processed，Validation B）

| 比較 | Overall | Head | Tail |
|---|---|---|---|
| Adaptive − Item-CF | +0.0014 [+0.0007, +0.0023] | +0.0018 [+0.0009, +0.0029] | +0.0001 [0.0000, +0.0002] |
| Adaptive − EASE | −0.0030 [−0.0077, +0.0016] | −0.0050 [−0.0112, +0.0011] | +0.0030 [+0.0005, +0.0060] |
| Adaptive − Fixed Item-CF + Feature | +0.0073 [+0.0014, +0.0134] | +0.0110 [+0.0024, +0.0190] | −0.0036 [−0.0066, −0.0013] |
| Adaptive processed − Adaptive raw（嚴格控制） | +0.0009 [+0.0003, +0.0015] | +0.0010 [+0.0003, +0.0018] | +0.0006 [0.0000, +0.0017] |

- Adaptive 與 Fixed 的差異不是「誰比較好」，而是兩者被選在取捨曲線上不同的位置：Adaptive（τ=1）整體較高、tail 較低。
- Adaptive − Item-CF 的 +0.0014 在 Validation A 上是 +0.0006，CI [−0.0004, +0.0017]，兩半不一致，而且量級只有 δ 的四分之一。
- 其他主幹的 raw vs processed：Adaptive EASE +0.0015 [+0.0007, +0.0024]；Adaptive Item-CF + KG −0.0002 [−0.0015, +0.0011]。

## 機制分析

- **Gate 的分布**：τ = 1 時 head 酒 g 的中位數 0.995、tail 酒 0.909，gate 幾乎不作用；τ = 30 時 0.868 對 0.250；τ = 300 時 0.398 對 0.032。
- **取捨曲線**（`tradeoff_B_postfreeze.csv`，凍結後才算）：Adaptive 曲線沒有壓過 Fixed 曲線。
  在整體損失相近的點上，Fixed（w=0.7：整體 −0.0004、tail +0.0026）與 Adaptive（τ=10：−0.0001、+0.0016）差不多；
  A 上 Fixed processed 的曲線反而在 Adaptive 之上。兩條曲線在 A、B 都沒有進入目標區域。
- **曝光增加多於命中增加**：Adaptive + Feature processed 由 τ=1 到 τ=30，Top-10 中的 tail 名額由 959 增到 3,145（3.3 倍），
  tail 答案命中只由 6 題增到 8 題；每 1,000 個 tail 名額的命中數由 6.3 降到 2.5。tail 答案的名次中位數沒有改善（213 → 252）。
  也就是說，gate 主要是把更多冷門酒推上榜，而不是把真正的答案推上去。
- **Tail 改善伴隨 Head 下降**：所有 tail 有提升的設定，head NDCG 都下降（Fixed w=0.6：−0.0092；Adaptive + KG τ=30：−0.0036；Adaptive + Feature τ=30：−0.0071）。
- **命中互補性**（Validation B，HR@10）：575 題 tail 答案中 Item-CF 命中 6、Feature processed 19、KG-PPR 23；任一命中 33（不可達成的上界）。
  Feature 命中而 Item-CF 沒命中的有 14 題，主要方法（τ=1）一題也沒有接住；τ=30 版本接住 3 題。
- **歷史長度**：主要方法相對 Item-CF 的差異集中在歷史 3–4 筆的使用者（+0.0037，CI [+0.0015, +0.0063]），其餘幾乎為 0。
  Adaptive + KG 在歷史 10 筆以上的使用者是負的（−0.0057，CI [−0.0113, −0.0006]）。
- **Adaptive + KG 的 tail 改善在兩半不一致**：B 上 +0.0044（CI 不含 0），A 上 +0.0018（CI [−0.0027, +0.0062]）。

## 案例（`case_studies.json`）

以固定規則在凍結後挑選，答案只用於分析。主要方法（τ=1）相對 Item-CF 沒有任何題目由未命中變命中或由命中變未命中，
所以「有幫助」「造成退步」兩類依規則改用同一模型的 τ=30 版本，並在檔案中註明。

| 類型 | 題號 | 答案 | 答案名次 | 說明 |
|---|---|---|---|---|
| 有幫助（τ=30） | val_04478 | Cabernet Sauvignon（美國，6 個喜歡，tail，g=0.17） | Item-CF 302 → Adaptive 4（Feature 6、Fixed 22） | 使用者歷史以美國 Cabernet 為主；答案的內容分數 0.97、CF 分數 0.13，gate 讓內容分數主導 |
| 造成退步（τ=30） | val_02118 | Barbaresco（義大利，361 個喜歡，head，g=0.92） | Item-CF 8 → Adaptive 26 | 喜歡數只有 2、4 的冷門酒因內容相似被推進前 5 名，把答案擠出 Top-10 |
| 與 Fixed 不同（τ=1） | val_01384 | 10 Year Old Tawny Port（268 個喜歡，head） | Adaptive 10、Fixed 91、Item-CF 12 | 答案的內容分數幾乎是 0；Fixed 的 0.4 內容權重把它壓下去，Adaptive 幾乎只看 CF |
| 與 Fixed 不同，反向（τ=1） | val_00600 | Les Cédres Châteauneuf-du-Pape（65 個喜歡，tail，g=0.98） | Fixed 8、Adaptive 104、Feature 3 | 65 個喜歡在 τ=1 下 g 仍是 0.98，內容分數 0.91 完全沒被用到；「tail」酒不等於喜歡數接近 0 |

最後一個案例說明 gate 的一個結構性問題：PopGroup 的 tail 門檻是 79 個喜歡，要讓這些酒的 g 明顯下降需要很大的 τ，而大的 τ 會同時犧牲 head。

## 成本

沒有訓練。相對 Gate 1 只多一個 911 維的 gate 向量（由 `catalog.csv` 算一次）。
Stage A 共 58 組設定、約 1.3 秒。主要方法單題推論平均約 1.0–1.2 毫秒（計分約 900 個候選並排序），與 Gate 1 Hybrid 相同量級。

## 輸出（`results/P3_L2B/`）

| 檔案 | 內容 |
|---|---|
| `candidate_config.json`、`.sha256` | 凍結的設定、驗收標準與選擇規則 |
| `tuning_validation_A.csv` | Stage A 全部 58 組設定（只有 Validation A），含 feasible／meets_tail_target 欄位 |
| `model_comparison.csv`、`slice_results.csv` | 17 個模型 × A／B／all 與切片 |
| `acceptance_check_B.csv` | 各模型對 δ、ε 的檢查 |
| `bootstrap_results.json` | 35 組預先定義的 paired bootstrap（overall／head／tail／歷史長度） |
| `tradeoff_B_postfreeze.csv` | 凍結後才算的 B 上全部設定（取捨曲線），僅供觀察 |
| `gate_distribution.csv`、`gate_by_wine.csv` | gate 權重分布與每支酒的 g |
| `exposure_vs_accuracy_B.csv`、`mechanism_analysis.json` | 曝光對命中、命中互補性 |
| `case_studies.json` | 案例 |
| `per_question_metrics.csv.gz`、`validation_top10.csv.gz` | 每題名次、指標與 Top-10 |
| `cost_log.json`、`experiment_manifest.json` | 成本、環境、輸入與輸出雜湊 |

## 限制

- P4 尚無共用評估程式（`main` 上仍沒有）；同分規則（WineID 遞增）與排名格式仍是暫定。
- Tail 的結論建立在很少的命中數上（575 題中 6–10 題），區間很寬；本輪 35 組比較沒有做多重比較校正。
- 只測了一種 gate 形式（`likes / (likes + τ)`）與 6 個 τ。其他形式（例如依排名分位數、或對使用者而非候選酒做 gate）沒有測。
- Gate 1 留下的 P2 重現差異與 npz 位元組問題照舊。
- 測試集尚未使用。
