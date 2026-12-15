# 台股量化選股平台（142-2）

用技術面與三大法人資料，從成交值前段班的股票裡挑出「值得再研究」的名單。
**這是篩選工具，不是買賣建議。** 目前的歷史驗證沒有證明評分排名能打敗「全部買下」（見下方〈驗證結果〉）。

## 設計原則（優先順序）

選股準確度 > 資料可信度 > 可解釋性 > 歷史可追溯 > 策略可驗證 > 穩定性 > UI／通知

- 資料抓不到就明說，不把缺資料當成正常，也不把失敗偽裝成成功。
- 法人資料日期和價格日期不同就不計分；盤中（未收盤）的 K 線不當成訊號。
- 回測一律「訊號日收盤後決策、隔天開盤進場」，扣手續費 0.1425%×2、證交稅 0.3%、滑價 0.1%×2（來回約 0.78%）。
- 驗證結果不好就如實寫出來（`validation_status.json` 會直接顯示在網頁上）。

## 功能

| 區塊 | 說明 |
|---|---|
| 🔍 查詢 | 單一股票的技術分析、法人、新聞 |
| ⭐ 我的最愛 | 自選股清單，自動保存（見〈雲端保存〉） |
| 🚀 潛力股掃描 | 掃描「我的最愛」或「成交值前 N 名」；可依市場別、價格區間、均量篩選；「分數明細」欄列出每檔的分數來源；掃描後可推播 |
| 📈 前向追蹤 | 收盤後掃描會自動記錄當天推薦（同一天只記第一次、不可修改），日後用真實走勢檢驗推薦是否優於同日全部掃描股票 |
| 🔔 推播狀態 | 推播管道設定與測試；若有雲端自動推播紀錄也顯示在這裡 |

## 檔案

- `app.py`：Streamlit 介面　`core.py`：資料、評分、掃描、推播　`notify_job.py`：本機排程
- `institutional.py`／`institutional_history.py`：三大法人（TWSE／TPEx 官方報表）
- `backtest_engine.py`：含成本的回測引擎　`forward_test.py`：前向追蹤
- `remote_store.py`：把最愛與設定存到 GitHub 資料分支　`cloud_job.py`：雲端自動推播（目前未啟用）
- `scripts/`：驗證與資料檢查腳本（在 GitHub Actions 上執行，因為需要連外網）
- `validation_status.json`：目前的驗證結論，網頁掃描頁直接讀它

## 本機執行

```bash
pip install -r requirements.txt
streamlit run app.py
python -m pytest -q          # 全部測試（約 2 分鐘）
```

## 設定與密鑰

密鑰只放在 Streamlit Cloud 的 **Secrets**（或本機 `.streamlit/secrets.toml`、環境變數），**不要貼在聊天室、不要寫進程式或 commit**。
格式範例見 `secrets.toml.example`。Secrets 內每一行必須是 `名稱 = "值"`，引號用半形。

推播管道（選用）：`LINE_CHANNEL_ACCESS_TOKEN`＋`LINE_USER_ID`、`TELEGRAM_TOKEN`＋`TELEGRAM_CHAT_ID`、`DISCORD_WEBHOOK`。

## 雲端保存（最愛、設定、前向追蹤紀錄）

Streamlit Cloud 重啟後本機檔案會消失。設定下面兩項後，最愛／設定／前向追蹤紀錄會自動存到本 repo 的 `app-data` 分支（和程式分支分開）：

1. GitHub → Settings → Developer settings → Fine-grained tokens，只授權這個 repo，權限只開 **Contents: Read and write**。
2. 把權杖貼到 Streamlit 的 Secrets：`STATE_GITHUB_TOKEN = "..."`、`STATE_GITHUB_REPO = "owner/repo"`（選填 `STATE_GITHUB_BRANCH`）。

安全做法：讀取失敗時**不會**用空資料覆蓋雲端；雲端檔案損毀會顯示錯誤；Telegram Chat ID 不會上傳；錯誤訊息不會顯示權杖。
⚠️ 這個 repo 目前是**公開**的，`app-data` 裡的最愛清單與設定任何人都看得到（不含密鑰）。介意的話請把 repo 改成 Private。

## 驗證結果（截至 2026-12）

詳見網頁「🧪 回測驗證」頁與 `validation_status.json`，重點：

- **5 年驗證（2022-01～2026-12，118 期，含 2022 年空頭）**：技術面分數前 5 名每期平均 −0.00%，全樣本 +0.21%，差異 −0.21%（95% 區間 −1.16%～+0.75%）；多頭期、弱勢期（29 期）區間都包含 0。**判定：證據不足**（看不出優勢，也無法斷定有害）。
- **2 年驗證（2025-01～2026-12，45 期）**：差異 −1.82%（區間 −3.29%～−0.21%），**判定：較差**。
- **兩次結果不一致本身就是發現**：同樣一段 2025～2026，只因為訊號日的取樣日期錯開，差異就從 −1.82% 變成約 +0.05%。單次結果不能當定論；共同點是沒有任何一次顯示優於全樣本平均。
- 較早的 91 檔精選股票池結果為「無法區分」，那個股票池有挑選偏誤，不應採信為優勢。
- 各項分數（多頭排列、放量收紅…）拆解後沒有任何一項在前後兩段期間都一致有效，所以**沒有調整權重**。
- 法人趨勢：證據不足，僅供觀察，不納入排名。
- 限制：股票池取自今日成交值排名（存活者偏差，已下市股票不在其中）、行情只粗分兩類、只涵蓋技術面。區間包含 0 代表「無法判斷」，不代表「確定無效」。

要重跑：GitHub → Actions → `technical-validation-long`（輸入回溯天數，730＝2 年、1825＝5 年）。跑完下載 artifact，把 `technical_validation_series.json` 與 `technical_validation_report.md` 分別覆蓋成 `validation_series.json`、`validation_report.md`，網頁的回測驗證頁就會更新。前向追蹤則是時間久了自然累積，是最沒有「事後挑選」問題的檢驗。

## 自動推播現況

**目前沒有啟用。** 程式（`cloud_job.py`、`.github/workflows/daily-push.yml`）在開發分支，但 GitHub 的排程只會執行預設分支（main）上的 workflow，且還沒有選定推播管道。需要時請在本機執行 `python notify_job.py --loop`。

## 分支與合併計畫

- `main`：穩定分支，**未經同意不更動**。
- `improve-data-quality-phase1`：開發分支，所有改進都在這裡，測試全過才推送。
- `app-data`：只放使用者資料（最愛、設定、前向追蹤紀錄），不要手動編輯。

合併到 main 的建議流程（由維護者決定時機）：

1. 開一個 Pull Request（`improve-data-quality-phase1` → `main`），先看 diff 與 Actions 的 `tests` 結果。
2. 確認 Streamlit 以該分支部署時各分頁正常、最愛與設定能跨重啟保留。
3. 合併後把 Streamlit 的部署分支改回 `main`；若要啟用自動推播，再把 `daily-push.yml` 一併合入並設定 Actions Secrets。
4. 合併前建議先備份 main（建立一個 tag 或備份分支）。
