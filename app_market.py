"""唯讀市場看盤：使用已檢核的每日還原收盤價。"""

import logging
from datetime import datetime
from uuid import uuid4

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from config import DEFAULT_ASSETS
from ml_bl_engine import (
    MarketDataError,
    SYNTHETIC_SOURCE,
    YAHOO_SOURCE,
    download_market_snapshot,
    latest_us_data_cutoff,
    market_snapshot,
)

_LOG = logging.getLogger(__name__)

_NAMES = {
    "SPY": "美國大型股", "QQQ": "美國科技股", "TLT": "美國長期公債",
    "IEF": "美國中期公債", "GLD": "黃金", "VNQ": "美國不動產", "SGOV": "美國短期國庫券",
}
_PERIODS = {"1 個月": 1, "3 個月": 3, "6 個月": 6, "1 年": 12}


@st.cache_data(ttl=300, max_entries=8, show_spinner=False)
def _load_market(source: str, cutoff_date: str, refresh: str):
    """快取五分鐘；更新按鈕及截止日變化會要求重新讀取。"""
    del refresh
    if source == SYNTHETIC_SOURCE:
        from backtest_engine import _offline_data

        close, opens, volume = _offline_data()
        return market_snapshot(
            close, opens, volume, DEFAULT_ASSETS, close.index[-1], source, require_open=False,
        )
    cutoff = pd.Timestamp(cutoff_date)
    start = cutoff - pd.DateOffset(years=1, days=7)
    return download_market_snapshot(DEFAULT_ASSETS, start, cutoff)


def _chart(prices: pd.Series, ticker: str) -> go.Figure:
    figure = go.Figure(go.Scatter(
        x=prices.index, y=prices.values, mode="lines", name=ticker,
        line={"color": "#1B5E4A", "width": 3},
        hovertemplate="%{x|%Y-%m-%d}<br>還原收盤價：$%{y:,.2f}<extra></extra>",
    ))
    figure.update_yaxes(rangemode="normal", title_text="還原收盤價（美元）", gridcolor="#E2E8F0")
    figure.update_xaxes(title_text=None, gridcolor="#F1F5F9")
    figure.update_layout(
        template="plotly_white", paper_bgcolor="#FFFFFF", plot_bgcolor="#FFFFFF",
        font={"color": "#0F172A"}, margin={"l": 10, "r": 15, "t": 20, "b": 10},
        height=370, hovermode="x unified", showlegend=False,
    )
    return figure


def render_market_app() -> None:
    st.markdown("""
    <div class="hero" style="padding: 2rem 2.3rem;">
        <div class="eyebrow">MARKET OVERVIEW</div>
        <h1 style="font-family: sans-serif; font-size: 2rem; font-weight: 700;">市場看盤</h1>
        <p>掌握資產池的每日收盤表現，從走勢認識市場。</p>
    </div>
    """, unsafe_allow_html=True)
    st.caption("每日還原收盤價以美元顯示，可能延遲且已調整配息等因素；僅供觀察，並非即時價格或委託報價。")

    source_column, refresh_column = st.columns([4, 1], vertical_alignment="bottom")
    with source_column:
        source = st.radio(
            "行情來源", (YAHOO_SOURCE, SYNTHETIC_SOURCE), horizontal=True,
            key="market_data_source",
        )
    with refresh_column:
        if st.button("更新行情", key="market_refresh", width="stretch"):
            st.session_state["market_refresh_nonce"] = uuid4().hex

    if source == SYNTHETIC_SOURCE:
        st.warning("目前顯示固定種子合成行情，僅供離線示範，並非真實市場價格。")

    try:
        with st.spinner("正在準備行情，網路較慢時可能需要一些時間…"):
            snapshot = _load_market(
                source, latest_us_data_cutoff().date().isoformat(),
                st.session_state.get("market_refresh_nonce", ""),
            )
    except MarketDataError as error:
        st.warning(f"行情暫時無法顯示：{error}")
        st.info("請檢查網路後按「更新行情」，或切換至固定種子合成行情體驗版面。")
        return
    except Exception:
        _LOG.exception("Unable to load market dashboard data")
        st.warning("行情暫時無法載入，請稍後重試，或切換至固定種子合成行情。")
        return

    close = snapshot.close
    if len(close) < 2:
        st.warning("行情資料不足兩個交易日，暫時無法計算漲跌。請更新行情或切換資料來源。")
        return

    as_of = close.index[-1].strftime("%Y-%m-%d")
    fetched = datetime.fromisoformat(snapshot.updated_at).astimezone().strftime("%Y-%m-%d %H:%M %Z")
    st.caption(f"資料來源：{snapshot.source}　｜　最新收盤日：{as_of}　｜　資料讀取時間：{fetched}")

    st.subheader("資產走勢")
    ticker_column, period_column = st.columns([3, 2])
    with ticker_column:
        ticker = st.selectbox(
            "選擇投資標的", DEFAULT_ASSETS,
            format_func=lambda symbol: f"{symbol}｜{_NAMES.get(symbol, symbol)}", key="market_ticker",
        )
    with period_column:
        period = st.selectbox("觀察期間", tuple(_PERIODS), index=1, key="market_period")

    series = close[ticker]
    selected = series.loc[series.index >= series.index[-1] - pd.DateOffset(months=_PERIODS[period])]
    daily_change = series.iloc[-1] / series.iloc[-2] - 1
    period_change = selected.iloc[-1] / selected.iloc[0] - 1
    cards = st.columns(4)
    cards[0].metric("最新還原收盤價", f"${series.iloc[-1]:,.2f}")
    cards[1].metric("較前一交易日", f"{daily_change:+.2%}")
    cards[2].metric("所選期間漲跌", f"{period_change:+.2%}")
    cards[3].metric("所選期間收盤價範圍", f"${selected.min():,.2f} – ${selected.max():,.2f}")
    st.caption(f"區間漲跌由 {selected.index[0]:%Y-%m-%d} 至 {selected.index[-1]:%Y-%m-%d} 的收盤價計算。")
    st.plotly_chart(_chart(selected, ticker), width="stretch", config={"displayModeBar": False}, key="market_chart")

    st.subheader("預設資產池")
    returns = close.iloc[-1] / close.iloc[-2] - 1
    table = pd.DataFrame({
        "代碼": list(DEFAULT_ASSETS),
        "資產": [_NAMES.get(symbol, symbol) for symbol in DEFAULT_ASSETS],
        "最新還原收盤價（美元）": [f"${close[symbol].iloc[-1]:,.2f}" for symbol in DEFAULT_ASSETS],
        "較前一交易日": [f"{returns[symbol]:+.2%}" for symbol in DEFAULT_ASSETS],
    })
    st.dataframe(table, hide_index=True, width="stretch")
    st.caption("看盤介面僅供學術研究與觀察；市場資料與歷史表現不構成投資建議。")
