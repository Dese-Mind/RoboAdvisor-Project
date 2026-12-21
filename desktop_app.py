"""以獨立桌面視窗開啟本機 Streamlit 應用程式。"""

from __future__ import annotations

import html
import multiprocessing
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
from urllib.error import URLError
from urllib.request import ProxyHandler, build_opener


TITLE = "AI Robo-Advisor｜個人智慧投顧系統"
STARTUP_TIMEOUT = 120
SERVER_ARGUMENT = "--streamlit-server"


def resource_path(filename: str) -> Path:
    base = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))
    return base / filename


def available_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def run_streamlit(port: int) -> None:
    app_path = resource_path("app.py")
    if not app_path.is_file():
        raise FileNotFoundError(f"找不到應用程式檔案：{app_path}")
    # Streamlit resolves project configuration from the current directory.
    os.chdir(app_path.parent)
    sys.path.insert(0, str(app_path.parent))
    if getattr(sys, "frozen", False):
        import streamlit

        streamlit.__file__ = str(app_path.parent / "streamlit" / "__init__.py")
        streamlit.__path__.insert(0, str(app_path.parent / "streamlit"))
    from streamlit.web import cli as streamlit_cli

    # Frozen builds are not installed in site-packages, so Streamlit otherwise
    # infers development mode and rejects the dynamically selected server port.
    sys.argv = ["streamlit", "run", str(app_path), "--global.developmentMode=false", "--server.headless=true",
                "--server.address=127.0.0.1", f"--server.port={port}",
                "--server.fileWatcherType=none", "--browser.gatherUsageStats=false"]
    raise SystemExit(streamlit_cli.main())


def show_when_ready(window: object, server: subprocess.Popen, port: int) -> None:
    base_url = f"http://127.0.0.1:{port}"
    opener = build_opener(ProxyHandler({}))
    deadline = time.monotonic() + STARTUP_TIMEOUT
    message = "啟動逾時，請檢查本機環境後重試。"
    while time.monotonic() < deadline:
        code = server.poll()
        if code is not None:
            message = f"應用程式服務啟動失敗（代碼 {code}）。請在終端機執行以查看錯誤。"
            break
        try:
            with opener.open(base_url + "/_stcore/health", timeout=1) as response:
                if response.status == 200 and response.read().strip() == b"ok":
                    window.load_url(base_url)
                    return
        except (OSError, URLError):
            pass
        time.sleep(0.25)
    if server.poll() is None:
        server.terminate()
    try:
        window.load_html(f"<h2>無法開啟應用程式</h2><p>{html.escape(message)}</p>")
    except Exception:
        pass


def main() -> None:
    import webview

    port = available_port()
    if getattr(sys, "frozen", False):
        command = [sys.executable, SERVER_ARGUMENT, str(port)]
    else:
        command = [sys.executable, str(Path(__file__).resolve()), SERVER_ARGUMENT, str(port)]
    env = os.environ.copy()
    account_dir = env.get("ROBO_ACCOUNT_DIR")
    if account_dir:
        env["ROBO_ACCOUNT_DIR"] = str(Path(account_dir).expanduser().resolve())
    if getattr(sys, "frozen", False):
        if not account_dir:
            data_root = Path(env.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
            env["ROBO_ACCOUNT_DIR"] = str(data_root / "AI Robo-Advisor" / "client_account")
        env["PYINSTALLER_RESET_ENVIRONMENT"] = "0"
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
    server = subprocess.Popen(command, env=env, creationflags=flags)
    try:
        window = webview.create_window(TITLE, html="<h2>正在啟動個人智慧投顧系統…</h2>",
                                       width=1360, height=860)
        webview.start(show_when_ready, (window, server, port))
    finally:
        if server.poll() is None:
            server.terminate()
            try:
                server.wait(timeout=5)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait()


if __name__ == "__main__":
    multiprocessing.freeze_support()
    if len(sys.argv) == 3 and sys.argv[1] == SERVER_ARGUMENT:
        run_streamlit(int(sys.argv[2]))
    else:
        main()
