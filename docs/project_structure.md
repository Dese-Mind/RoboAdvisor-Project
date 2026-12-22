# 專案結構與打包說明

- `app.py`：Streamlit 主入口；`app_client.py`、`app_audit.py`、`app_market.py`、`stress_test_tab.py`：客戶端、稽核端、市場看盤與壓力測試介面。
- `kyc_engine.py`、`ml_bl_engine.py`、`backtest_engine.py`、`stress_test_engine.py`、`execution_agent.py`：核心引擎。
- `desktop_app.py`、`desktop_app.spec`：桌面啟動器及 PyInstaller 設定。
- `.streamlit/config.toml`：介面主題；`requirements.txt`：執行所需套件。
- `client_account/`：以原始碼執行時使用的本機帳戶資料；`docs/`：歸檔範例與說明。

桌面打包版預設將帳戶資料寫入 `%LOCALAPPDATA%\AI Robo-Advisor\client_account`，不會自動帶入專案中的帳戶資料。需要指定其他資料位置時，可設定 `ROBO_ACCOUNT_DIR` 環境變數。繳交前請自行確認 `client_account/` 不含不應分享的資料。

PyInstaller 是另外安裝的打包工具，並非程式執行依賴。從專案根目錄使用虛擬環境打包：

```powershell
.\.venv\Scripts\python.exe -m pip install pyinstaller
.\.venv\Scripts\python.exe -m PyInstaller desktop_app.spec
```

打包完成的檔案位於 `dist/`。打包結果與實際執行仍需在目標電腦驗證。
