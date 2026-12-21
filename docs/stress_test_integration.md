# Tab 5｜壓力測試與穩健性

> 歷史接線範例：目前專案已在 `app_audit.py` 整合壓力測試，以下內容保留供參考，不需再貼入 `app.py`。

把 `stress_test_engine.py`、`stress_test_tab.py` 放在 `app.py` 和三個既有引擎的同一目錄。

在 `app.py` 頂部加入 `from stress_test_tab import render_stress_test_tab`，並讓 `dataclasses` 的匯入包含 `asdict`。在 `main()` 建立 `tabs` 的原 tuple 末尾加入 `"壓力測試與穩健性"`。如果目前直接以 `replace(settings, ...)` 當作 session 結果的設定鍵，將兩行改為以下寫法，讓 Streamlit 重跑時用欄位值比對。

~~~python
current_settings = asdict(replace(settings, initial_cash=0.0, fee_rate=0.0))
history_settings = asdict(replace(settings, views=()))
~~~

在 `main()` 中，於既有 `with tabs[3]:` 整個區塊後貼入下列程式。沿用 `app.py` 既有的 `pandas as pd`、`replace`、`AssetClass`、`BacktestConfig`、`BacktestResult` 和 `run_backtest` 匯入。貼上後重新產生一次當期配置與回測。

~~~python
    with tabs[4]:
        saved_history = st.session_state.get("backtest_result")
        saved_market = st.session_state.get("market_result")
        base = (
            saved_history[1]
            if issue is None and saved_history is not None and saved_history[0] == history_settings
            else None
        )
        recommendation = (
            saved_market[1]
            if issue is None and saved_market is not None and saved_market[0] == current_settings
            else None
        )
        classes = asset_classes(settings.tickers)
        risky = [ticker for ticker, kind in classes.items() if kind in (AssetClass.EQUITY, AssetClass.REIT)]
        quotes = None

        def load_quotes() -> History:
            nonlocal quotes
            if quotes is None:
                quotes = build_history(settings)
            return quotes

        def current_asset_returns() -> pd.DataFrame:
            assert recommendation is not None
            history = load_quotes()
            closes = history.closes.loc[:recommendation.market.last_price_date, list(settings.tickers)].dropna()
            return closes.pct_change(fill_method=None).dropna().tail(252)

        def run_at_tau(tau: float) -> BacktestResult:
            assert base is not None and profile is not None
            history = load_quotes()
            config = BacktestConfig(
                initial_cash=settings.initial_cash,
                transaction_cost_rate=settings.fee_rate,
                model=replace(settings.model, tau=tau),
            )
            return run_backtest(
                history.closes, profile, model_prices=history.model_prices, volume=history.volume,
                market_weights=pd.Series(settings.market_weights, index=settings.tickers),
                asset_classes=classes, single_asset_caps=single_asset_caps(settings.tickers),
                risk_free_rate=settings.rf,
                start=pd.Timestamp(settings.end) - pd.DateOffset(years=settings.years),
                end=base.nav.index[-1], config=config,
            )

        render_stress_test_tab(
            base, initial_cash=settings.initial_cash, risk_free_rate=settings.rf, tau=settings.model.tau,
            run_with_tau=run_at_tau if base is not None and profile is not None else None,
            current_weights=recommendation.weights["個人化 AI-BL"] if recommendation is not None else None,
            load_asset_returns=current_asset_returns if recommendation is not None else None,
            risky_assets=risky,
            max_volatility=profile.constraints.max_annual_volatility if profile is not None else None,
            as_of=recommendation.market.last_price_date if recommendation is not None else None,
        )
~~~

市場狀態與成本比較會沿用既有回測。危機模擬使用當期權重與最多 252 日的實際資產報酬。τ 網格按需重跑樣本外回測，沿用設定相同的既有基準回測。若行情供應商更新了舊資料，請先重新執行基準回測，再比較網格結果。

以 `python stress_test_engine.py` 可執行固定種子合成行情的離線示範。

