<div align="center">

# AI Robo-Advisor

### 個人智慧投顧系統

結合財務健檢、行為分析、Black–Litterman 與機器學習，<br>
探索符合個人風險畫像的資產配置。

**[下載 Windows 版](https://github.com/Dese-Mind/RoboAdvisor-Project/releases/latest)** · **[使用流程](#使用流程)** · **[從原始碼執行](#從原始碼執行)** · **[專案結構](#專案結構)**

</div>

> **研究與模擬用途**：本系統不構成投資建議；歷史回測不代表未來績效。

---

## 系統特色

| 功能 | 說明 |
| --- | --- |
| 財務與行為健檢 | 透過分步問卷，分析投資目標、財務能力與風險容忍度。 |
| 個人化資產配置 | 結合 Black–Litterman 與機器學習觀點，依風險限制產生配置建議。 |
| 稽核與回測 | 檢視模型訊號、歷史回測、交易帳本與壓力測試；可帶入問卷畫像。 |
| 模擬帳戶 | 預覽再平衡委託，並提供本機模擬帳戶與 Alpaca Paper 介面。 |
| 彈性顧問解說 | 支援雲端模型、本機 Ollama 與離線規則式解說；不含模型權重。 |
| 行情安全檢查 | 檢查缺漏與異常行情；離線時可切換固定種子合成行情進行模擬。 |

## 快速開始｜Windows 版

1. 開啟 **[下載頁面](https://github.com/Dese-Mind/RoboAdvisor-Project/releases/latest)**，或[直接下載 Windows 執行檔](https://github.com/Dese-Mind/RoboAdvisor-Project/releases/latest/download/AI_Robo_Advisor.exe)。
2. 在 **Assets** 下點選 `AI_Robo_Advisor.exe`。若未看到清單，請先展開 Assets。
3. 下載完成後，雙擊執行檔；首次啟動可能需要等待。

也可以在 GitHub 專案首頁右側，點選 **Releases** 下的版本名稱進入下載頁面。

> 執行檔已完成打包，但尚未實際啟動驗證；建議在目標電腦測試。

## 使用流程

1. **完成財務健檢**：進入客戶端，依序填寫投資目標、財務狀況與風險情境問卷。
2. **查看投資建議**：產生配置建議，詳細計算與風控依據可在進階資料中查看。
3. **選擇執行帳戶**：產生建議後，可在帳戶頁面預覽模擬再平衡委託。
4. **進入稽核端**：在風險畫像區點選「將我的投資畫像帶入稽核端回測」。進入後先估計當期訊號與配置，再到「② 歷史回測」執行回測。

稽核端也提供預設測試畫像。使用目前畫像回測過往行情僅為模擬，不代表當時實際提供的建議。若沒有網路，可在行情設定中選擇**固定種子合成行情**；合成行情僅供模擬，不能用來送出委託。

### 操作示範

第一次使用時，可用下列**虛構資料**體驗流程（問卷金額單位為新臺幣萬元）：

| 項目 | 測試輸入 |
| --- | --- |
| 背景 | 42 歲、一般上班族、無撫養人、投資經驗 1～3 年 |
| 投資目標 | 資產穩健增值；目標 574 萬、現有本金 118 萬、每月投入 2.1 萬、18 年 |
| 財務狀況 | 稅後年收入 163 萬、月支出 5 萬、流動資產 154 萬；不動產、負債及一年內大額現金需求填 0 |
| 風險情境 | 依自身想法選擇各題，或依序選第 2、2、3、1、3、3、3、3、1、2、3、2 個選項 |

完成問卷後，在「② 您的投資建議」的進階行情設定選擇合成行情，按下「產生我的投資建議」。要進行回測，可回到風險畫像區，點「將我的投資畫像帶入稽核端回測」，在稽核端先估計訊號，再執行歷史回測。

以上為示範資料，不代表建議採用這些數字。模型估計與歷史回測均可能與未來結果不同。

## 從原始碼執行

在 Windows PowerShell 中：

```powershell
git clone https://github.com/Dese-Mind/RoboAdvisor-Project.git
cd RoboAdvisor-Project
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

需要先安裝 Python。`xgboost` 為選用套件；未安裝時，系統會使用替代模型並顯示實際啟用的模型名稱。雲端顧問需要自行提供金鑰；Ollama 需要自行安裝服務與模型，未提供時可使用本機規則式解說。

## 資料與隱私

健檢與建議可儲存在本機帳戶資料目錄。桌面打包版預設位置為 `%LOCALAPPDATA%\AI Robo-Advisor\client_account`；也可透過 `ROBO_ACCOUNT_DIR` 指定位置。`client_account/` 已加入 `.gitignore`，請勿將個人紀錄或 API 金鑰上傳至公開儲存庫。

問卷畫像可在目前使用期間帶入稽核端；行情與回測設定以稽核端選擇為準。客戶端「隱私與本機資料」可選擇刪除健檢與建議紀錄、本機模擬帳戶與交易紀錄，或兩者一起刪除；不會刪除下載的檔案、備份或外部服務的資料。

雲端顧問須先勾選同意並提供金鑰，可能接收開放題、雷達分數及財務與行為摘要；請勿在開放題輸入可識別個資。Yahoo Finance 會收到查詢標的與期間，Alpaca Paper 會收到帳戶查詢及模擬委託。

## 專案結構

```text
RoboAdvisor-Project/
├── app.py                 # Streamlit 入口與首頁
├── app_client.py          # 客戶端：健檢、建議與模擬帳戶
├── app_audit.py           # 稽核端：模型、回測與風控
├── kyc_engine.py          # 投資畫像與風險評估
├── ml_bl_engine.py        # 行情、機器學習與 Black–Litterman
├── backtest_engine.py     # 歷史回測
├── stress_test_engine.py  # 壓力測試
├── execution_agent.py     # 模擬帳戶與再平衡
├── config.py              # 共用設定
├── desktop_app.spec       # Windows 打包設定
├── .streamlit/            # 介面主題
└── docs/                  # 補充文件與範例
```

更多打包說明請參閱 [專案結構與打包說明](docs/project_structure.md)。

---

<div align="center">
開發者：許家恩（長庚大學醫學系） · <a href="https://github.com/Dese-Mind">Dese-Mind</a>
</div>
