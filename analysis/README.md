# P5 正式 Test 結果分析與案例研究

P5 交付使用 P4 已提交的 `results/P4/test/`。正式準確度分析共 4,079 題、15 個種子層級輸出；將 BPR 三種子彙整後為 13 種方法。內容涵蓋分群、方法比較、成本、三個案例、可解釋性與錯誤分析，以及 §7.2、§8.1、§8.2 和簡報講稿。

## 重現指令

從專案根目錄執行。這些指令使用 P4 已提交的 Test 結果和已保存的同範圍成本量測。

```bash
conda activate GTCN
python analysis/p5_test_analysis.py --out analysis/p5_results
PYTHONDONTWRITEBYTECODE=1 python -m unittest discover -s analysis -p test_p5_test_analysis.py -v
```

如需在自己的機器重測成本，可先執行 `python analysis/benchmark_p5_costs.py --out analysis/p5_results`，再重建 Excel 與圖表。量測時間會隨環境而變。依賴套件見 `analysis/requirements.txt`。可用 `P5_WORK_DIR` 指定分析 cache 位置。

## 分析檔案

| 檔案 | 用途 |
| --- | --- |
| `p5_results/P5_Test_Analysis.xlsx` | 正式 Test 主表、分群、統計比較、成本與案例總表 |
| `p5_results/slice_results_test.csv`、`pairwise_stats_test.csv`、`hit_transitions_test.csv` | 分群、配對差異與共同錯誤 |
| `p5_results/case_studies_test.json`、`case_ranks_test.csv`、`attribute_audit_test.csv` | R1–R3 的完整案例、排名與屬性核對 |
| `p5_results/cost_comparison_test.csv`、`comparable_costs_validation.csv`、`comparable_cost_protocol.json` | P4 成本、補充量測與計時規則 |
| `p5_results/figures/` | 分群、不確定性、整體與長尾、成本、案例排名圖 |
| `p5_test_analysis.py`、`benchmark_p5_costs.py`、`test_p5_test_analysis.py` | 分析、成本量測與驗證程式 |

本次提交以 `analysis/` 裡的程式和結果為範圍，報告與簡報待全組共編。

## 正式結果來源與核對

只使用 P4 保存的正式預測，P5 不重新產生 Test 排名、不依 Test 選參數。P4 基準為 UserCF（top-200）與 BPR-MF（固定 seeds 0、1、2）；ItemCF 是 P3 方法的比較對象，Raw／Processed 是資料處理控制組。

- 用 `data/load_data.py` 讀取 P1 題目、答案、catalog 與酒品，沿用 P1 候選集合。
- 驗證 61,185 筆逐題紀錄的使用者、答案、歷史長度、正解名次與合法 Top-10。
- 從正解名次重算 HR@10、NDCG@10、完整 MRR 與 MRR@10，核對 P4 保存值。
- 重現 1,016 個主表／分群數值、32 筆 bootstrap 結果及 Holm 校正。
- 保存輸入 SHA256 與來源 commit，避免數字無法追溯。

## 分群與統計口徑

- Head／tail 依正解酒的 P1 `PopGroup`；歷史長度為 3–4、5–6、7–9、10+。
- 額外提供酒類切片及命中轉移計數，均標明為事後分析。
- P4 整體檢定：每個指標各 16 組配對比較，bootstrap 2,000 次、seed 0、95% percentile CI，Holm 校正。
- CI 不含零不等於 Holm 後顯著。P4 p=0 為有限重抽結果，報告寫為 <0.001。
- 補充分群 CI 未作多重比較校正，不將它們當成事先規劃的因果或顯著性主張。
- BPR 主表是三種子平均±樣本標準差；P4 既定配對比較用 seed 0，不能說成對三種子平均已做相同檢定。種子不合併成額外獨立使用者，也不建立虛構的平均排名。

## 案例與可解釋性

三個案例為 `test_00481`、`test_02349`、`test_02872`，對應 R1／R2／R3。依改善、退步、長尾處理差異的固定條件選最大名次差，再以題號打平；屬事後例示，不估計普遍發生率。

每例包含完整使用者歷史、答案、全部 15 個實際輸出之排名與 Top-10、歷史期酒對共喜歡人數及 cosine，以及 Raw／Processed 的內容分數逐欄位貢獻。算式分解僅針對已選案例，不重新生成正式 Test 排名。

模型沒有輸出自然語言推薦理由。屬性事實與分數貢獻不冒充人類理由評分或使用者偏好的因果忠實度。

## 成本比較

原 P4 成本仍保存在 `cost_comparison_test.csv`，含原始計時範圍說明。因 P4 基準只計批次分數、P3 包含逐題排序且共享快取，另補做同範圍量測：

- 固定前 200 題 Validation 輸入，所有方法完全相同，不讀答案。
- 每模型全新行程，先預載相同 P1 資料；BLAS／OMP 執行緒設為 1。
- UserCF、BPR 及 P3 所有方法均沿用已鎖定設定。BPR 僅以 2019 年底前歷史擬合，目的為量成本。
- 推論一律包含計分、候選遮罩、P4 量化排序及紀錄組裝，排除寫檔與評分。
- 模型擬合與推論分開計時。P2 已產生特徵載入計入建置，但既有 0.47 秒特徵產生時間另列，不混加不同機器的時間。
- worker 的 Python audit hook 封鎖 `val_answers.jsonl`、`test_answers.jsonl` 和 `data/source/`，不讀 Test 題、不產生新 Test 預測。
- 每模型一個硬體快照；BPR 三種子成本取平均。是批次攤提時間，不是單次請求延遲分布，也不聲稱清空作業系統檔案快取。

數據與環境記於 `comparable_costs_validation.csv`、`comparable_cost_protocol.json`。重跑成本量測可能得到不同時間；建置程式會從最新 CSV 重新填寫報告數字。

## 共編交接

分析以 ItemCF 為案例比較對象，UserCF、BPR-MF 為 P4 基準。同一模型的 Raw／Processed 用於檢查前處理效果。正式主方法名稱請與全組 §5 的定案對齊。共編開放後，可直接從 Excel、案例 JSON 與圖檔取用結果。
