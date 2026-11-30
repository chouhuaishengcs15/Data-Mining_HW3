# 資料、基本清理與共用切分（P1）

資料集為 **X-Wines Slim v1.0（Kaggle 版）**。全組共用 `dataset/` 裡的同一份資料，**修改前先共同確認**。主要方法的額外處理由 P2 放在 `EDA/`，基準方法需要的處理由 P4 放在 `model/`。

## 快速開始

資料已經產生好，直接用共用程式讀取（從專案根目錄執行，只需要 pandas，測試版本為 3.1.1）：

```python
import sys; sys.path.insert(0, "data")
from load_data import load_history, load_wines, load_catalog, load_questions

history = load_history()          # 2020 年以前的所有評分，唯一可用來訓練的互動資料
wines   = load_wines()            # 酒的屬性；Grapes、Harmonize 已轉成 list
catalog = load_catalog()          # 可推薦的 911 支酒、歷史熱門度、head / tail

for q in load_questions("val"):   # 測試時改成 "test"
    q["history"]                  # 使用者 2020 年以前喜歡的酒（舊 → 新）
    q["candidates"]               # 要排序的酒，所有方法都用同一份
```

請保存每題的完整排名（`question_id` 加上排序後的 `WineID`），P5 的分群和案例分析會用到。

## 任務定義

> 根據使用者過去喜歡的酒，把他還沒評過的酒排序，讓他**下一支喜歡的新酒**排在越前面越好。

| 項目 | 定義 |
|---|---|
| User | `UserID`（匿名編號） |
| Item | `WineID`。不同年份（Vintage）視為同一支酒 |
| 正向互動 | `Rating` ≥ 4.0，即 `Liked = 1` |
| 輸入 | 使用者在 2020 年以前喜歡的酒，以及酒的屬性 |
| 輸出 | 候選酒的排序，取 Top-10 |
| 出題條件 | 2020 年以前至少有 3 支喜歡的酒，且該期間有符合條件的答案 |
| 答案 | 該期間第一支喜歡、且在 catalog 中的酒。每人一題，一個答案 |
| 候選 | catalog（911 支）減去該期間**開始前**評過的酒，不論分數。每題 846～908 支 |

不從候選中隨機抽 99 支：初步分析中，光猜熱門酒在驗證集的 HR@10 就有 0.554，改用全部候選則是 0.112，較能看出方法差異。

## 時間切分

| 期間 | 時間 | 題數 | 用途 |
|---|---|---:|---|
| 歷史 | 2012-04-19 ～ 2019-12-31 | – | 使用者歷史、資料處理、訓練 |
| 驗證 | 2020 年 | 4,535 | 調整資料處理、模型與超參數 |
| 測試 | 2021 年 | 4,079 | 設定全部鎖定後，**只評估一次** |

推薦時間固定為每個期間的第一刻。測試時的使用者歷史和訓練資料**仍然只到 2019 年底**；2020 年的評分只用來排除已經評過的酒。

## 檔案

| 檔案 | 內容 |
|---|---|
| `source/*.csv` | Kaggle 原始檔。**包含驗證期和測試期的評分，只有 `prepare_data.py` 和 `check_data.py` 可以讀取** |
| `dataset/history.csv` | `UserID, WineID, Rating, Liked, Date`，共 105,143 筆，含低分評分 |
| `dataset/wines.csv` | 1,007 支酒的屬性（12 欄） |
| `dataset/catalog.csv` | `WineID, HistoryLikes, PopGroup`，共 911 支 |
| `dataset/{val,test}_questions.jsonl` | `question_id, user_id, history, exclude`。候選由 `load_questions()` 產生 |
| `dataset/{val,test}_answers.jsonl` | `question_id, answer`。**只給評分程式（P4）和最後的分析（P5）使用** |
| `dataset/stats.json` | 所有統計數字與設定 |
| `dataset/SHA256SUMS` | 確認大家用的是同一份檔案 |

`exclude` 只能用來排除候選，**不能當作特徵或使用者歷史**，因為測試題的 `exclude` 包含 2020 年的評分。

## 資料概況

| | 全部 | 歷史期 |
|---|---:|---:|
| 評分 | 150,000 | 105,143 |
| 喜歡（≥ 4.0） | 87,593（58.4%） | 57,696（54.9%） |
| 使用者 | 10,561 | 10,024 |
| 酒 | 1,007 | 990 |
| 稀疏度 | 98.59% | 98.94% |

以下為 catalog 的歷史期統計：
- **長尾：** 前 5% 的酒（46 支）占 38.7% 的喜歡紀錄，39.1% 的酒不到 10 筆，Gini 係數為 0.729。
- **head / tail：** head 為歷史喜歡數前 20%（同數量一併納入），共 183 支，每支至少 81 筆；其餘 728 支為 tail。

題目的分群（可用於 §7.2）：

| | 驗證 | 測試 |
|---|---:|---:|
| 答案為 tail | 1,153 | 1,078 |
| 歷史喜歡 3–4 支（歷史較少） | 1,459 | 1,326 |
| 歷史喜歡 5–6 支 | 1,222 | 1,141 |
| 歷史喜歡 7–9 支 | 1,009 | 852 |
| 歷史喜歡 10 支以上 | 845 | 760 |

門檻設為 3 支，是為了能分析**歷史紀錄較少的使用者**，同時保留基本的喜好資訊。門檻只影響誰要出題，不影響訓練資料和 catalog。題目**沒有涵蓋完全沒有紀錄的新使用者**，所以報告要寫「歷史較少」，不要寫「新使用者」。

## 清理與原因

| 步驟 | 原因 |
|---|---|
| 檢查缺失、分數範圍與日期 | 評分檔沒有缺值，分數都是 1～5 分、每級 0.5 分，日期都有效 |
| 同一人對同一支酒只保留第一次 | 避免把重複評分當成新酒。Slim 沒有重複，移除 0 筆 |
| **移除 `Body`、`Acidity`** | 作者說明這兩欄大量取自使用者評論，資料收集於 2022 年 2～3 月，**可能包含測試期的評論** |
| **移除 `Vintages`** | 2022 年收集，可能列出推薦當時還不存在的年份 |
| 移除 `Website`、`Code` | `Website` 有 10.6% 缺值且不是酒的特性；`Code` 和 `Country` 重複 |
| `Grapes`、`Harmonize` 轉成標準清單 | 原始檔是文字，例如 `"['Beef', 'Lamb']"` |
| 保留酒精濃度高於 30% 的 8 支 | 查過都是 Grappa 或 Marc（葡萄渣蒸餾酒），不是錯誤 |
| 訓練時保留喜歡數不到 3 支的使用者 | 他們的紀錄仍可用來學習酒和酒的關係，只是不出題 |

請用 `WineID`、`WineryID`、`RegionID` 識別，不要用名稱：1,007 支酒只有 803 個不同的酒名。

## 防止資料洩漏

`check_data.py` 共有 30 項檢查，目前全部通過，包括：
- 歷史、熱門度和候選目錄只使用 2020 年以前的資料。
- `exclude` 只包含該期間開始前的評分，而且題目檔沒有答案。
- 刪除 2021 年的資料後重建，歷史、catalog 和驗證題**完全不變**。
- 把 2021 年的評分全部換掉後，4,079 位測試使用者的輸入（`history`、`exclude`）**完全不變**。

另外也在程式副本中故意加入 3 種洩漏，檢查程式全部抓到：使用期間內的評分、用全部年份計算熱門度、保留 `Body` 和 `Acidity`。

**大家也要遵守：** 特徵、KG、相似度和熱門度只能用 `history.csv`、`wines.csv` 和 `catalog.csv` 計算。`check_data.py` 只檢查 P1 的檔案，**無法檢查後續步驟有沒有洩漏**。

## 已知限制

1. **資料集本身用了未來的資料篩選。** 作者要求 Full 的每支酒和每位使用者至少有 5 筆評分，計算範圍包含 2020–2021 年。我們無法還原。
2. **Slim 的抽樣方式不清楚。** 論文寫「隨機抽樣 1%」，但如果分別隨機抽 1% 的使用者和酒，預期只會剩約 2 千筆評分，不是 15 萬筆。因此結果不一定能代表 Full。
3. **其他屬性也是 2022 年收集的。** 作者提到少部分資訊來自使用者評論，但沒有列出所有受影響的欄位，所以不能完全排除洩漏。`ABV` 和葡萄品種也可能因年份而不同。
4. **沒評過不代表不喜歡**，評分時間也不一定是喝酒的時間。
5. 測試時看不到使用者在 2020 年的新喜好。
6. 資料沒有記錄使用者當時吃什麼，**不能用來評估依餐點推薦酒的效果**。

## 重新產生

```bash
python3 -m venv .venv && .venv/bin/pip install pandas==3.1.1
python3 data/download_xwines.py            # 從 Kaggle 下載，並核對 SHA-256（不需要帳號）
.venv/bin/python data/prepare_data.py      # 產生 dataset/，每次結果都相同
.venv/bin/python data/check_data.py        # 檢查，有問題時以錯誤狀態結束
```

## 來源、授權與引用

- Kaggle：https://www.kaggle.com/datasets/rogerioxavier/x-wines-slim-version （2026-11-30 下載，CSV 與作者公布的 SHA-256 相同）
- 作者的 GitHub：https://github.com/rogerioxavier/X-Wines

**兩處標示的授權不同：** Kaggle 標示為 Open Database License（ODbL）+ Database Contents License（DbCL），GitHub 標示為 CC0-1.0。本專案使用 Kaggle 版，因此採用較嚴格的條款：

> This project contains information from X-Wines Slim v1.0 by Rogério Xavier de Azambuja, which is made available under the [Open Database License (ODbL) 1.0](https://opendatacommons.org/licenses/odbl/1-0/). Individual contents are under the [Database Contents License (DbCL) 1.0](https://opendatacommons.org/licenses/dbcl/1-0/). The derived database in `data/dataset/` is also made available under the ODbL 1.0.

作者要求引用第一篇論文；第二篇用來說明收集與篩選方式。

- de Azambuja, Morais & Filipe (2023). *X-Wines: A Wine Dataset for Recommender Systems and Machine Learning.* Big Data and Cognitive Computing, 7(1), 20. https://doi.org/10.3390/bdcc7010020
- de Azambuja, Morais & Filipe (2024). *X-Wines: Dados sobre Vinhos para Ampla Utilização.* ERBD 2024, 131–140. https://doi.org/10.5753/erbd.2024.238852

## 書面與簡報

- §3、§6.1：P1 已有英文初稿，尚未放入 repo
- 簡報（任務定義、資料來源、切分與資料洩漏防範）：待完成

選題時的初步分析在 `analyze_xwines.py`，**不屬於正式實驗**。它還需要作者 [Google Drive](https://drive.google.com/drive/folders/1LqguJNV-aKh1PuWMVx5ELA61LPfGfuu_) 上的 Full 版，檔案要放在 `data/raw/xwines/`（不追蹤），並另外安裝 numpy 和 scipy。
