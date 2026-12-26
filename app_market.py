"""唯讀市場看盤：使用者可查詢 Yahoo Finance 支援的代碼。"""

import logging
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from config import DEFAULT_ASSETS
from ml_bl_engine import (
    MarketDataError,
    SYNTHETIC_SOURCE,
    YAHOO_SOURCE,
)

_LOG = logging.getLogger(__name__)

_NAMES = {
    "SPY": "美國大型股", "QQQ": "美國科技股", "TLT": "美國長期公債",
    "IEF": "美國中期公債", "GLD": "黃金", "VNQ": "美國不動產", "SGOV": "美國短期國庫券",
}
_PERIODS = {"1 個月": 1, "3 個月": 3, "6 個月": 6, "1 年": 12, "2 年": 24, "5 年": 60}
_SYMBOL = re.compile(r"[A-Z0-9^][A-Z0-9.\-=^]{0,24}")
_WATCHLIST_PATH = Path(os.getenv("ROBO_ACCOUNT_DIR") or Path(__file__).resolve().parent / "client_account").expanduser().resolve() / "market_watchlist.json"


def _read_watchlist() -> list[str]:
    if not _WATCHLIST_PATH.exists():
        return list(DEFAULT_ASSETS)
    data = json.loads(_WATCHLIST_PATH.read_text(encoding="utf-8"))
    if (not isinstance(data, list) or any(not isinstance(item, str) or not _SYMBOL.fullmatch(item) for item in data)
            or len(data) != len(set(data))):
        raise ValueError("自選清單格式無效。")
    return data


def _save_watchlist(symbols: list[str]) -> None:
    from execution_agent import _atomic_write

    try:
        _WATCHLIST_PATH.parent.mkdir(parents=True, exist_ok=True)
        _atomic_write(_WATCHLIST_PATH, json.dumps(symbols, ensure_ascii=False, indent=2))
        st.session_state.pop("market_watchlist_error", None)
    except OSError:
        st.session_state["market_watchlist_error"] = "自選清單無法儲存到本機，目前變更只保留於本次操作。"


@st.cache_data(ttl=300, max_entries=32, show_spinner=False)
def _load_market(source: str, symbol: str, months: int, refresh: str) -> tuple[pd.DataFrame, str]:
    """Cache one symbol at a time; market observations never feed order execution."""
    del refresh
    if source == SYNTHETIC_SOURCE:
        from backtest_engine import _offline_data

        close, opens, volume = _offline_data()
        if symbol not in close.columns:
            raise MarketDataError("離線合成行情只提供預設 ETF、IWM 和 BIL；請改用 Yahoo Finance 查詢此代碼。")
        # Synthetic history has no independently generated highs or lows.
        frame = pd.DataFrame({"Open": opens[symbol], "Close": close[symbol], "Volume": volume[symbol]})
    else:
        import yfinance as yf
        from yfinance.exceptions import YFException

        end = pd.Timestamp.now(tz="UTC").normalize().tz_localize(None) + pd.Timedelta(days=1)
        start = end - pd.DateOffset(months=months, days=200)
        try:
            frame = yf.download(symbol, start=start.date().isoformat(), end=end.date().isoformat(),
                                auto_adjust=True, group_by="column", progress=False, threads=False,
                                timeout=12, keepna=True)
        except (OSError, RuntimeError, ValueError, YFException) as error:
            raise MarketDataError(f"無法下載 {symbol} 的行情，請檢查代碼與網路連線。") from error
        if frame is None or frame.empty:
            raise MarketDataError(f"找不到 {symbol} 的行情。請確認 Yahoo Finance 代碼與市場後綴。")
        if isinstance(frame.columns, pd.MultiIndex):
            if symbol not in frame.columns.get_level_values(-1):
                raise MarketDataError(f"{symbol} 沒有回傳可用行情。")
            frame = frame.xs(symbol, axis=1, level=-1)
    if "Close" not in frame:
        raise MarketDataError(f"{symbol} 沒有可用的收盤價。")
    frame = frame.copy()
    frame.index = pd.DatetimeIndex(frame.index).tz_localize(None).normalize()
    frame = frame.sort_index()
    if frame.index.has_duplicates or frame.index.hasnans:
        raise MarketDataError(f"{symbol} 的行情日期有重複或無效資料。")
    for column in ("Open", "High", "Low", "Close", "Volume"):
        if column not in frame:
            frame[column] = np.nan
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    valid_close = np.isfinite(frame["Close"]) & frame["Close"].gt(0)
    if not valid_close.any():
        raise MarketDataError(f"{symbol} 沒有有效的收盤價。")
    # Trim the leading listing gap, but retain interior missing sessions as chart gaps.
    frame = frame.loc[valid_close.idxmax():, ["Open", "High", "Low", "Close", "Volume"]]
    frame.loc[~valid_close.reindex(frame.index), "Close"] = np.nan
    if frame["Close"].notna().sum() < 2:
        raise MarketDataError(f"{symbol} 的有效收盤價不足兩筆，無法顯示走勢。")
    frame = frame.loc[:frame["Close"].last_valid_index()]
    return frame, datetime.now(timezone.utc).isoformat()


def _chart(frame: pd.DataFrame, ticker: str, candles: bool, averages: tuple[int, ...] = (20, 60),
           show_volume: bool = True) -> go.Figure:
    has_volume = show_volume and (np.isfinite(frame["Volume"]) & frame["Volume"].ge(0)).any()
    figure = make_subplots(rows=2 if has_volume else 1, cols=1, shared_xaxes=True,
                           vertical_spacing=0.05, row_heights=[0.78, 0.22] if has_volume else [1.0])
    if candles:
        figure.add_trace(go.Candlestick(x=frame.index, open=frame["Open"], high=frame["High"],
                                        low=frame["Low"], close=frame["Close"], name=ticker,
                                        increasing_line_color="#177B5B", decreasing_line_color="#C34646"), row=1, col=1)
    else:
        figure.add_trace(go.Scatter(x=frame.index, y=frame["Close"], mode="lines", name=ticker,
                                    line={"color": "#1B5E4A", "width": 3},
                                    hovertemplate="%{x|%Y-%m-%d}<br>還原收盤價：%{y:,.2f}<extra></extra>"), row=1, col=1)
    for window, color in ((5, "#DE7A46"), (20, "#D19B42"), (60, "#6786B3"), (120, "#A277AE")):
        if window not in averages:
            continue
        average = frame["Close"].rolling(window).mean()
        if average.notna().any():
            figure.add_trace(go.Scatter(x=frame.index, y=average, mode="lines", name=f"{window} 日均線",
                                        line={"color": color, "width": 1.5}), row=1, col=1)
    if has_volume:
        figure.add_trace(go.Bar(x=frame.index, y=frame["Volume"], name="成交量", marker_color="#9DBBB0"), row=2, col=1)
        figure.update_yaxes(title_text="成交量", gridcolor="#E2E8F0", row=2, col=1)
    figure.update_yaxes(rangemode="normal", title_text="還原價格", gridcolor="#E2E8F0", row=1, col=1)
    figure.update_xaxes(title_text=None, gridcolor="#F1F5F9", rangeslider_visible=False)
    figure.update_layout(
        template="plotly_white", paper_bgcolor="#FFFFFF", plot_bgcolor="#FFFFFF",
        font={"color": "#0F172A"}, margin={"l": 10, "r": 15, "t": 20, "b": 10},
        height=480 if has_volume else 380, hovermode="x unified",
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 0},
    )
    return figure


def render_market_app() -> None:
    st.markdown("""
    <div class="hero">
        <div class="eyebrow">MARKET OVERVIEW</div>
        <h1 style="font-family: sans-serif; font-size: 2rem; font-weight: 700;">市場看盤</h1>
        <p>建立自選清單，查看走勢並比較您關注的市場。</p>
    </div>
    """, unsafe_allow_html=True)
    st.caption("Yahoo Finance 每日行情可能延遲，當日日線可能尚未收盤；價格已還原配息等因素，不是委託報價。"
               "不同市場的價格可能使用不同幣別，請向資料來源確認。")
    source = st.radio("行情來源", (YAHOO_SOURCE, SYNTHETIC_SOURCE), horizontal=True, key="market_data_source")
    if source == SYNTHETIC_SOURCE:
        st.warning("目前顯示固定種子合成行情，僅供離線示範，並非真實市場價格；僅支援預設 ETF、IWM 和 BIL。")
    st.session_state.setdefault("market_selected_symbol", "SPY")
    st.session_state.setdefault("market_symbol_input", st.session_state["market_selected_symbol"])
    if "market_watchlist" not in st.session_state:
        try:
            st.session_state["market_watchlist"] = _read_watchlist()
        except (OSError, ValueError):
            st.session_state["market_watchlist"] = list(DEFAULT_ASSETS)
            st.session_state["market_watchlist_error"] = "無法讀取本機自選清單，已顯示預設標的。"
        if st.session_state["market_watchlist"]:
            first_symbol = st.session_state["market_watchlist"][0]
            st.session_state["market_selected_symbol"] = first_symbol
            st.session_state["market_symbol_input"] = first_symbol
    st.subheader("我的自選清單")
    st.caption("輸入 Yahoo Finance 代碼並加入清單，例如 AAPL、MSFT、0050.TW、2330.TW、^GSPC。清單儲存於本機。")
    with st.form("market_search"):
        search, submit, add = st.columns([4, 1, 1], vertical_alignment="bottom")
        with search:
            st.text_input("自選標的代碼", key="market_symbol_input", max_chars=25)
        with submit:
            search_clicked = st.form_submit_button("查詢", type="primary", width="stretch")
        with add:
            add_clicked = st.form_submit_button("加入清單", width="stretch")
    if search_clicked or add_clicked:
        requested = st.session_state["market_symbol_input"].strip().upper()
        if not _SYMBOL.fullmatch(requested):
            st.error("請輸入單一有效的 Yahoo Finance 代碼，例如 AAPL、0050.TW 或 ^GSPC。")
        else:
            st.session_state["market_selected_symbol"] = requested
            if add_clicked and requested not in st.session_state["market_watchlist"]:
                st.session_state["market_watchlist"].append(requested)
                _save_watchlist(st.session_state["market_watchlist"])
            if requested in st.session_state["market_watchlist"]:
                st.session_state["market_watchlist_choice"] = requested

    watchlist = st.session_state["market_watchlist"]
    if watchlist:
        def select_symbol() -> None:
            selected_symbol = st.session_state["market_watchlist_choice"]
            st.session_state["market_selected_symbol"] = selected_symbol
            st.session_state["market_symbol_input"] = selected_symbol

        def remove_symbol() -> None:
            chosen = st.session_state["market_watchlist_choice"]
            st.session_state["market_watchlist"] = [item for item in st.session_state["market_watchlist"] if item != chosen]
            _save_watchlist(st.session_state["market_watchlist"])
            st.session_state.pop("market_watchlist_choice", None)

        choose, remove = st.columns([4, 1], vertical_alignment="bottom")
        with choose:
            st.selectbox("切換自選標的", watchlist, key="market_watchlist_choice", on_change=select_symbol,
                         format_func=lambda item: f"{item}｜{_NAMES[item]}" if item in _NAMES else item)
        with remove:
            st.button("移出清單", key="market_remove_symbol", on_click=remove_symbol, width="stretch")
    if st.session_state.get("market_watchlist_error"):
        st.warning(st.session_state["market_watchlist_error"])

    ticker = st.session_state["market_selected_symbol"]
    def add_to_portfolio() -> None:
        from config import valid_symbols
        if not valid_symbols((ticker, "SPY")):
            st.session_state["market_portfolio_error"] = "此代碼無法加入投資標的池；請選擇股票或 ETF 代碼。"
            return
        existing = st.session_state.get("client_assets", DEFAULT_ASSETS)
        st.session_state["client_assets"] = tuple(dict.fromkeys((*existing, ticker)))
        st.session_state["client_steps"] = "② 您的投資建議"
        st.session_state["app_page"] = "client"
        st.session_state.pop("market_portfolio_error", None)

    st.button("將目前標的加入投資配置 →", key="market_to_portfolio", on_click=add_to_portfolio)
    if st.session_state.get("market_portfolio_error"):
        st.warning(st.session_state["market_portfolio_error"])
    period_column, style_column, refresh_column = st.columns([2, 2, 1], vertical_alignment="bottom")
    with period_column:
        period = st.selectbox("觀察期間", tuple(_PERIODS), index=1, key="market_period")
    with style_column:
        style = st.selectbox("圖表類型", ("K 線", "收盤價走勢"), key="market_chart_style")
    with refresh_column:
        if st.button("更新行情", key="market_refresh", width="stretch"):
            st.session_state["market_refresh_nonce"] = uuid4().hex
    chart_options, volume_option = st.columns([3, 1])
    with chart_options:
        averages = st.multiselect("顯示均線（日）", (5, 20, 60, 120), default=(20, 60), key="market_averages")
    with volume_option:
        show_volume = st.checkbox("顯示成交量", value=True, key="market_show_volume")
    frame = None
    try:
        with st.spinner(f"正在讀取 {ticker} 行情，網路較慢時可能需要一些時間…"):
            frame, updated_at = _load_market(source, ticker, _PERIODS[period],
                                             st.session_state.get("market_refresh_nonce", ""))
    except MarketDataError as error:
        st.warning(str(error))
    except Exception:
        _LOG.exception("Unable to load market dashboard data")
        st.warning("行情暫時無法載入，請確認代碼與網路後再試。")

    if frame is not None:
        selected = frame.loc[frame.index >= frame.index[-1] - pd.DateOffset(months=_PERIODS[period])]
        series = frame["Close"].dropna()
        latest_change_available = bool(frame["Close"].iloc[-2:].notna().all())
        daily_change = series.iloc[-1] / series.iloc[-2] - 1 if latest_change_available else None
        selected_prices = selected["Close"].dropna()
        period_change = selected_prices.iloc[-1] / selected_prices.iloc[0] - 1
        name = _NAMES.get(ticker)
        st.subheader(f"{ticker}｜{name}" if name else ticker)
        fetched = datetime.fromisoformat(updated_at).astimezone().strftime("%Y-%m-%d %H:%M %Z")
        st.caption(f"{source}｜最新行情日 {series.index[-1]:%Y-%m-%d}（當日日線可能尚未收盤）｜資料讀取時間 {fetched}")
        cards = st.columns(3)
        cards[0].metric("最新日線還原價", f"{series.iloc[-1]:,.2f}")
        cards[1].metric("較前一交易日", f"{daily_change:+.2%}" if daily_change is not None else "資料不足")
        cards[2].metric("所選期間漲跌", f"{period_change:+.2%}")
        candle_columns = selected[["Open", "High", "Low", "Close"]]
        candles_available = bool((np.isfinite(candle_columns) & candle_columns.gt(0)).to_numpy().all())
        if style == "K 線" and not candles_available:
            st.info("此標的缺少完整開高低收資料，改以收盤價走勢顯示。")
        if selected["Close"].isna().any():
            st.warning("部分日期缺少有效行情；圖表以斷線表示，請向資料來源確認。")
        st.plotly_chart(_chart(frame, ticker, style == "K 線" and candles_available, tuple(averages), show_volume)
                        .update_xaxes(range=[selected.index[0], selected.index[-1]]),
                        width="stretch", config={"displayModeBar": False}, key="market_chart")
        st.caption(f"{selected.index[0]:%Y-%m-%d} 至 {selected.index[-1]:%Y-%m-%d}｜"
                   f"區間收盤價 {selected['Close'].min():,.2f} – {selected['Close'].max():,.2f}；"
                   "均線使用可取得的先前資料計算。")
        with st.expander("查看每日行情明細", expanded=False):
            st.dataframe(selected.rename(columns={"Open": "開盤", "High": "最高", "Low": "最低",
                                                  "Close": "收盤", "Volume": "成交量"})
                         .sort_index(ascending=False), width="stretch")
    st.subheader("比較自選標的")
    st.caption("以各標的所選期間的第一筆有效收盤價為 100，比較相對走勢；不同市場的交易日和幣別可能不同。")
    comparison = st.multiselect("選擇要比較的標的", watchlist, key="market_comparison")
    if comparison:
        figure = go.Figure()
        for item in comparison:
            try:
                other, _ = _load_market(source, item, _PERIODS[period], st.session_state.get("market_refresh_nonce", ""))
                series = other.loc[other.index >= other.index[-1] - pd.DateOffset(months=_PERIODS[period]), "Close"]
                valid = series.dropna()
                if not valid.empty:
                    figure.add_scatter(x=series.index, y=series / valid.iloc[0] * 100, mode="lines", name=item,
                                       connectgaps=False)
            except MarketDataError as error:
                st.warning(str(error))
            except Exception:
                _LOG.exception("Unable to load comparison data for %s", item)
                st.warning(f"{item} 的比較行情暫時無法載入。")
        if figure.data:
            figure.update_layout(template="plotly_white", height=380, margin={"l": 10, "r": 15, "t": 20, "b": 10},
                                 yaxis_title="起始值 = 100", hovermode="x unified")
            st.plotly_chart(figure, width="stretch", key="market_compare_chart")
    st.caption("看盤介面僅供學術研究與觀察；市場資料與歷史表現不構成投資建議。")
