# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller 設定：包含 Streamlit 靜態資源及應用程式原始碼。"""

from importlib.util import find_spec
from pathlib import Path
from PyInstaller.utils.hooks import collect_all

project = Path(SPECPATH)
datas, binaries, hiddenimports = [], [], []
packages = ["streamlit", "webview", "sklearn", "scipy", "plotly", "yfinance", "threadpoolctl", "tzdata"]
if find_spec("xgboost") is not None:
    packages.append("xgboost")
for package in packages:
    package_data, package_binaries, package_modules = collect_all(package)
    datas += package_data
    binaries += package_binaries
    hiddenimports += package_modules
sources = ["app.py", "app_client.py", "app_audit.py", "app_market.py", "advisor.py", "kyc_wizard.py", "client_records.py", "config.py", "kyc_engine.py", "ml_bl_engine.py",
           "backtest_engine.py", "stress_test_engine.py", "stress_test_tab.py", "execution_agent.py"]
analysis = Analysis(
    [str(project / "desktop_app.py")], pathex=[str(project)], binaries=binaries,
    datas=datas + [(str(project / name), ".") for name in sources]
    + [(str(project / ".streamlit" / "config.toml"), ".streamlit")],
    hiddenimports=hiddenimports + [Path(name).stem for name in sources if name != "app.py"],
    hookspath=[], hooksconfig={}, runtime_hooks=[], excludes=[], noarchive=False,
    module_collection_mode={"sklearn": "pyz+py", "scipy": "pyz+py", "plotly": "pyz+py", "yfinance": "pyz+py"},
)
archive = PYZ(analysis.pure)
exe = EXE(archive, analysis.scripts, analysis.binaries, analysis.datas, [],
          name="AI_Robo_Advisor", debug=False, bootloader_ignore_signals=False,
          strip=False, upx=False, console=False)
