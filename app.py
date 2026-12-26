"""首頁與客戶端、稽核端、市場看盤的統一入口。"""

import streamlit as st

st.set_page_config(page_title="AI Robo-Advisor｜個人智慧投顧系統", page_icon="🤖", layout="wide")

st.markdown("""
<style>
/* Keep each surface and its foreground together across both views. */
.stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {
    background-color: #F4F6F8; color: #0F172A;
}
[data-testid="stHeader"] {background-color: #F4F6F8; color: #0F172A;}
[data-testid="stSidebar"], [data-testid="stSidebarContent"] {
    background-color: #FFFFFF; color: #0F172A;
}
[data-testid="stMainBlockContainer"] {max-width: 1240px; padding-top: 2rem; padding-bottom: 3rem;}
[data-testid="stSidebarContent"] {border-right: 1px solid #E2E8F0;}
[data-testid="stMain"] h2, [data-testid="stMain"] h3 {letter-spacing: -.02em;}
[data-testid="stMain"] [data-testid="stCaptionContainer"] {color: #475569;}
[data-testid="stMain"] h1, [data-testid="stMain"] h2,
[data-testid="stMain"] h3, [data-testid="stMain"] h4,
[data-testid="stMain"] h5, [data-testid="stMain"] h6,
[data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3, [data-testid="stSidebar"] h4,
[data-testid="stSidebar"] h5, [data-testid="stSidebar"] h6,
[data-testid="stWidgetLabel"], [data-testid="stWidgetLabel"] p,
[data-testid="stRadio"] label, [data-testid="stCheckbox"] label {
    color: #0F172A;
}

/* Input surfaces, including menu options rendered in a portal. */
[data-baseweb="input"], [data-baseweb="base-input"],
[data-baseweb="textarea"], [data-baseweb="select"] > div {
    background-color: #FFFFFF; color: #0F172A;
}
input, textarea, [data-baseweb="select"] input,
[data-baseweb="select"] [data-baseweb="select-value"] {
    background-color: #FFFFFF; color: #0F172A; caret-color: #0F172A;
}
input::placeholder, textarea::placeholder {color: #475569; opacity: 1;}
[data-baseweb="select"] svg {fill: #0F172A;}
[data-baseweb="popover"] [role="listbox"], [data-baseweb="menu"] {
    background-color: #FFFFFF; color: #0F172A;
}
[data-baseweb="popover"] [role="option"], [data-baseweb="menu"] [role="option"] {
    background-color: #FFFFFF; color: #0F172A;
}
[data-baseweb="popover"] [role="option"]:hover,
[data-baseweb="popover"] [role="option"][aria-selected="true"],
[data-baseweb="menu"] [role="option"]:hover {
    background-color: #E4F0EB; color: #0F172A;
}

/* Buttons and tabs retain distinct hover, focus and disabled states. */
[data-testid="stBaseButton-secondary"], [data-testid="stBaseButton-secondaryFormSubmit"] {
    background-color: #FFFFFF; color: #0F172A; border: 1px solid #94A3B8;
}
[data-testid="stBaseButton-primary"], [data-testid="stBaseButton-primaryFormSubmit"] {
    background-color: #1B5E4A; color: #FFFFFF; border: 1px solid #1B5E4A;
}
[data-testid="stBaseButton-secondary"]:hover, [data-testid="stBaseButton-secondaryFormSubmit"]:hover {
    background-color: #E4F0EB; color: #0F172A; border-color: #1B5E4A;
}
[data-testid="stBaseButton-primary"]:hover, [data-testid="stBaseButton-primaryFormSubmit"]:hover {
    background-color: #124535; color: #FFFFFF; border-color: #124535;
}
[data-testid^="stBaseButton"]:disabled {
    background-color: #E2E8F0; color: #475569; border-color: #CBD5E1;
}
[data-testid="stTabs"] [role="tablist"] {
    background-color: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 14px;
    padding: .3rem; gap: .25rem; overflow-x: auto;
}
[data-testid="stTabs"] [role="tab"] {
    background-color: #FFFFFF; color: #0F172A; border-radius: 10px;
    min-height: 2.75rem; padding: .45rem .9rem; white-space: nowrap;
}
[data-testid="stTabs"] [role="tab"][aria-selected="true"] {
    background-color: #E4F0EB; color: #124535;
}
[data-testid="stTabs"] [role="tab"] p {color: inherit;}

[data-testid="stAlertContainer"]:has([data-testid="stAlertContentWarning"]) {
    background-color: #FFF4D9; color: #0F172A; border: 1px solid #D9AA58;
}
[data-testid="stAlertContentWarning"],
[data-testid="stAlertContentWarning"] p {color: #0F172A;}
[data-testid="stAlertContainer"]:has([data-testid="stAlertContentInfo"]) {
    background-color: #EDF6FC; color: #0F172A; border: 1px solid #9CBED3;
}
[data-testid="stAlertContentInfo"],
[data-testid="stAlertContentInfo"] p {color: #0F172A;}

[data-testid="stMetric"] {
    background-color: #FFFFFF; color: #0F172A;
    border: 1px solid #D9E2E8; border-radius: 15px; padding: 1rem 1.15rem;
    height: 100%; box-shadow: 0 3px 12px #0F172A08;
}
[data-testid="stExpander"] {background: #FFFFFF; color: #0F172A;
    border: 1px solid #D9E2E8; border-radius: 12px;}
[data-testid="stExpander"] summary {color: #0F172A;}
[data-testid="stPopoverBody"] {background: #FFFFFF; color: #0F172A;}
[data-testid="stMain"] [data-testid="stButton"] button {border-radius: 10px;}
[data-testid="stProgress"] [role="progressbar"] {background-color: #D9E2E8;}
[data-testid="stProgress"] [role="progressbar"] > div {background-color: #1B5E4A;}
[data-testid="stProgress"] [data-baseweb="progress-bar"] > div:first-child {background-color: #D9E2E8;}
[data-testid="stProgress"] [data-baseweb="progress-bar"] > div:first-child > div {background-color: #1B5E4A;}
[data-testid="stProgress"] p {color: #0F172A;}

/* Questionnaire choices remain native accessible radio controls; each label is the full hit area. */
.st-key-kyc_choice_cards [data-testid="stRadio"] {margin: .4rem 0 1.2rem;}
.st-key-kyc_choice_cards [data-testid="stWidgetLabel"] p {font-weight: 700; line-height: 1.6;}
.st-key-kyc_choice_cards [role="radiogroup"] {gap: .7rem; width: 100%;}
.st-key-kyc_choice_cards [role="radiogroup"] label {
    display: flex; align-items: center; box-sizing: border-box; width: 100%; min-height: 4.4rem;
    padding: 1.1rem 1.2rem; border: 1px solid #CBD5E1; border-radius: 12px;
    background: #FFFFFF; color: #0F172A; cursor: pointer;
}
.st-key-kyc_choice_cards [role="radiogroup"] label:hover {
    background: #F0F7F3; border-color: #1B5E4A;
}
.st-key-kyc_choice_cards [role="radiogroup"] label:has(input:checked) {
    background: #E4F0EB; border: 2px solid #1B5E4A; color: #0F172A;
}
.st-key-kyc_choice_cards [role="radiogroup"] label:focus-within {outline: 2px solid #1B5E4A; outline-offset: 2px;}
.st-key-kyc_choice_cards [role="radiogroup"] label > div:last-child {flex: 1;}
.st-key-kyc_choice_cards [role="radiogroup"] label p {color: #0F172A; line-height: 1.55;}

/* Custom cards use explicit foreground colours on every surface. */
.hero {padding: 1.8rem 2rem; border-radius: 20px;
    background: linear-gradient(110deg, #103D34, #1B5E4A); color: #FFFFFF;
    margin: 0 0 1.5rem; box-shadow: 0 16px 40px #173c3021;}
.hero, .hero * {color: #FFFFFF !important;}
.hero .eyebrow {text-transform: uppercase; letter-spacing: .16em; font-size: .75rem;}
.hero h1 {font-family: sans-serif; font-size: clamp(1.7rem, 3vw, 2.4rem); font-weight: 700; margin: .35rem 0;}
.hero p {margin: 0; font-size: 1rem; line-height: 1.65;}
.audit-head {padding: 1.8rem 2rem; border-radius: 20px;
    background: linear-gradient(110deg, #103D34, #1B5E4A); color: #FFFFFF; margin-bottom: 1rem;}
.audit-head, .audit-head * {color: #FFFFFF !important;}
.audit-head h1 {margin: 0; font-size: 2rem;}
.audit-head p {margin: .35rem 0 0;}
.market-card {border: 1px solid #D6E7DC; border-radius: 18px; background: #EDF6EF;
    color: #0F172A; padding: 1.15rem 1.3rem; margin: .3rem 0 1rem;}
.market-card h4 {margin: 0 0 .35rem; color: #185346;}
.market-card p {margin: 0; color: #304B3D; line-height: 1.6;}
.profile-summary {display: flex; gap: 1rem; align-items: center; flex-wrap: wrap;
    color: #24483B; font-weight: 600; margin: .8rem 0;}
.light, .level-badge {border-radius: 99px; padding: .25rem .7rem; font-size: .78rem; font-weight: 700;}
.light-red, .level-badge.low {color: #8B3030; background: #FFF0F0;}
.light-yellow, .level-badge.moderate {color: #74500A; background: #FFF4D9;}
.light-green, .level-badge.high {color: #10594C; background: #DCF4E7;}
.diagnostic-border {border-radius: 19px; padding: 1.5px; background: linear-gradient(120deg, #2BC1AC, #E9F5F1, #8FDCE1);}
.diagnostic-border.blue {background: linear-gradient(120deg, #65A9ED, #EDF6FF, #9EC8FB);}
.diagnostic-border.violet {background: linear-gradient(120deg, #A28CE0, #F5F0FF, #C2B1ED);}
.diagnostic-card {background: #FFFFFF; color: #0F172A; border-radius: 18px; min-height: 155px; padding: 1.15rem 1.25rem;}
.diagnostic-head {display: flex; justify-content: space-between; gap: .5rem; color: #315266; font-size: .88rem; font-weight: 700;}
.diagnostic-value {color: #102F45; font-size: 2rem; font-weight: 750; margin: .42rem 0;}
.diagnostic-detail {color: #405E6D; font-size: .82rem;}
.insight-grid {display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: .7rem;}
.insight-card {border-radius: 13px; padding: .8rem .9rem; min-height: 112px;
    border-left: 4px solid #31AD9E; background: #EAF8F5; color: #0F172A; overflow-wrap: anywhere;}
.insight-card.amber {border-color: #DDA449; background: #FFF8E9; color: #0F172A;}
.insight-card.blue {border-color: #5EA9DF; background: #EDF7FE; color: #0F172A;}
.insight-card.violet {border-color: #9C8AD4; background: #F4F0FD; color: #0F172A;}
.insight-card.coral {border-color: #DF8078; background: #FFF1EF; color: #0F172A;}
.insight-card.mint {border-color: #70B995; background: #EFF9F2; color: #0F172A;}
.insight-label {color: #244558; font-size: .82rem; font-weight: 750; display: flex; gap: .4rem;}
.insight-body {margin-top: .42rem; color: #405E6D; font-size: .82rem; line-height: 1.55; white-space: pre-wrap;}
.st-key-landing {max-width: 1060px; width: 100%; margin: 0 auto;}
.landing-hero {position: relative; overflow: hidden; text-align: center;
    padding: 4.2rem 2rem 4rem; margin: .5rem 0 1rem;
    background: linear-gradient(120deg, #103D34 0%, #1B5E4A 65%, #236F59 100%);}
.landing-hero::before {content: ""; position: absolute; width: 260px; height: 260px;
    top: -160px; right: -55px; border: 1px solid #FFFFFF30; border-radius: 50%;
    box-shadow: 0 0 0 48px #FFFFFF08, 0 0 0 96px #FFFFFF06; pointer-events: none;}
.landing-eyebrow {display: inline-block; border: 1px solid #FFFFFF70;
    background: #FFFFFF12; border-radius: 999px; padding: .4rem .85rem;
    font-size: .7rem; font-weight: 700; letter-spacing: .12em; line-height: 1.4;}
.landing-hero h1 {font-family: sans-serif; font-size: clamp(1.8rem, 3.5vw, 2.8rem);
    font-weight: 700; line-height: 1.3; margin: 1.3rem 0 0; overflow-wrap: anywhere;}
.landing-hero p {max-width: 650px; margin: 1rem auto 0; font-size: 1.02rem; line-height: 1.8;}
.st-key-home_client, .st-key-home_secondary {width: 100%; margin: 0 auto;}
.st-key-home_client {max-width: 470px;}
.st-key-home_secondary {max-width: 720px;}
.st-key-home_client button, .st-key-home_audit button, .st-key-home_market button {
    white-space: normal; text-align: center;
}
.st-key-home_client button {min-height: 3.8rem; padding: .75rem 1rem;
    box-shadow: 0 8px 18px #1B5E4A30; transition: background-color .2s, box-shadow .2s, transform .2s;}
.st-key-home_client button p {font-size: 1.08rem; font-weight: 700; line-height: 1.5;}
.st-key-home_client button:hover {box-shadow: 0 11px 24px #1B5E4A40; transform: translateY(-2px);}
.st-key-home_audit button, .st-key-home_market button {
    min-height: 3.25rem; padding: .55rem .8rem; border-color: #CBD5E1;
}
.st-key-home_audit button p, .st-key-home_market button p {font-size: .9rem; line-height: 1.5;}
.landing-features {display: grid; grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 1rem; margin: 1.8rem 0 1rem;}
.landing-feature {background: #FFFFFF; color: #0F172A; border: 1px solid #D9E2E8;
    border-radius: 16px; padding: 1.5rem; min-width: 0;}
.landing-feature-number {display: inline-block; color: #1B5E4A; background: #EAF4EF;
    border-radius: 8px; padding: .35rem .55rem; font-size: .75rem; font-weight: 700; letter-spacing: .08em;}
.landing-feature h3 {color: #0F172A; font-size: 1.05rem; line-height: 1.45; margin: 1rem 0 .55rem;}
.landing-feature p {color: #334155; font-size: .9rem; line-height: 1.75; margin: 0;}
.landing-footer {display: flex; justify-content: space-between; align-items: center;
    flex-wrap: wrap; gap: .6rem 1.5rem; border-top: 1px solid #D9E2E8;
    padding: 1.2rem 0 .5rem; margin-top: 1rem; color: #475569; font-size: .85rem; line-height: 1.6;}
.landing-footer a {color: #1B5E4A; font-weight: 700; text-decoration: none;}
.landing-footer a:hover {color: #124535; text-decoration: underline;}
.risk-disclosure {background: #FFFFFF; color: #0F172A; border: 1px solid #CBD5E1;
    border-radius: 10px; padding: .8rem 1rem; font-size: .9rem; line-height: 1.6;}
.landing-disclosure {flex-basis: 100%; margin-top: .4rem;}
@media (max-width: 700px) {
    [data-testid="stMainBlockContainer"] {padding-top: 1rem;}
    .insight-grid {grid-template-columns: 1fr;}
    .hero {padding: 1.5rem;}
    .hero h1 {font-size: 1.8rem;}
    .audit-head {padding: 1.5rem;}
    .landing-hero {padding: 3rem 1.25rem;}
    .landing-hero h1 {font-size: clamp(1.6rem, 6vw, 2.2rem);}
    .landing-features {grid-template-columns: 1fr;}
}
</style>
""", unsafe_allow_html=True)

def navigate(page: str) -> None:
    """Switch views before the next Streamlit rerun."""
    st.session_state["app_page"] = page


if "app_page" not in st.session_state:
    st.session_state["app_page"] = "home"

page = st.session_state["app_page"]

if page == "home":
    with st.container(key="landing"):
        st.markdown("""
        <div class="hero landing-hero">
            <div class="landing-eyebrow">QUANTITATIVE WEALTH MANAGEMENT</div>
            <h1>AI Robo-Advisor｜個人智慧投顧系統</h1>
            <p>結合 Black-Litterman 與機器學習的個人化資產配置與風控系統</p>
        </div>
        """, unsafe_allow_html=True)
        st.button(
            "開始使用｜個人財務健檢與 AI 配置", key="home_client", type="primary",
            width="stretch", on_click=navigate, args=("client",),
        )
        with st.container(key="home_secondary"):
            audit_column, market_column = st.columns(2)
            with audit_column:
                st.button(
                    "進入稽核端｜量化驗證與回測", key="home_audit", type="secondary",
                    width="stretch", on_click=navigate, args=("audit",),
                )
            with market_column:
                st.button(
                    "市場看盤｜股票、ETF 與指數", key="home_market", type="secondary",
                    width="stretch", on_click=navigate, args=("market",),
                )
        st.markdown("""
        <div class="landing-features">
            <article class="landing-feature">
                <span class="landing-feature-number">01</span>
                <h3>行為與財務雙重健檢</h3>
                <p>結合風險需求、客觀財務能力與心理偏誤分析，認識自己的投資輪廓。</p>
            </article>
            <article class="landing-feature">
                <span class="landing-feature-number">02</span>
                <h3>Black-Litterman × ML</h3>
                <p>融合市場均衡與機器學習觀點，建立符合個人風險限制的動態配置。</p>
            </article>
            <article class="landing-feature">
                <span class="landing-feature-number">03</span>
                <h3>完整回測與壓力測試</h3>
                <p>支援 5 年歷史回測與極端行情壓力測試，從多個角度檢視投資風險。</p>
            </article>
        </div>
        <footer class="landing-footer">
            <span>開發者：許家恩（長庚大學醫學系）</span>
            <span>GitHub：<a href="https://github.com/Dese-Mind"
                target="_blank" rel="noopener noreferrer">Dese-Mind</a></span>
            <div class="risk-disclosure landing-disclosure">本系統僅供學術研究與模擬演示，不構成投資建議；歷史回測不代表未來績效。</div>
        </footer>
        """, unsafe_allow_html=True)
else:
    st.sidebar.button("← 返回首頁", key="back_to_home", width="stretch", on_click=navigate, args=("home",))

if page == "client":
    with st.spinner("正在載入客戶端，首次啟動可能需要一些時間…"):
        from app_client import render_client_app

    render_client_app()
elif page == "audit":
    with st.spinner("正在載入稽核端，首次啟動可能需要一些時間…"):
        from app_audit import render_audit_app

    render_audit_app()
elif page == "market":
    with st.spinner("正在載入市場看盤…"):
        from app_market import render_market_app

    render_market_app()
