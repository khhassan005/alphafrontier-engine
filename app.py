import io
import streamlit as st
import streamlit.components.v1 as components
import numpy as np
import pandas as pd
import yfinance as yf
from scipy.optimize import minimize
import plotly.graph_objects as go
import plotly.express as px

st.set_page_config(
    page_title="AlphaFrontier Engine | Dark Quant Terminal",
    page_icon="💹",
    layout="wide",
    initial_sidebar_state="expanded",
)

# High-Contrast Bloomberg / Koyfin Dark Quant Terminal Styling
st.markdown("""
<style>
    /* Main app & top header bar */
    .stApp, [data-testid="stAppViewContainer"], [data-testid="stHeader"] {
        background-color: #0B1120 !important;
        color: #F8FAFC !important;
    }
    /* Sidebar dark styling */
    [data-testid="stSidebar"], [data-testid="stSidebar"] > div:first-child {
        background-color: #0F172A !important;
        border-right: 1px solid #1E293B !important;
    }
    [data-testid="stSidebar"] * {
        color: #E2E8F0 !important;
    }
    [data-testid="stSidebar"] input, [data-testid="stSidebar"] select {
        background-color: #1E293B !important;
        color: #F8FAFC !important;
    }

    /* Hero header banner */
    .quant-header {
        background: linear-gradient(120deg, #090E1A 0%, #111827 65%, #064E3B 100%);
        border: 1px solid #1E293B;
        border-left: 4px solid #10B981;
        border-radius: 12px;
        padding: 1.2rem 1.5rem;
        margin-bottom: 1rem;
    }
    .quant-header h1 {
        color: #F8FAFC !important;
        font-size: 1.8rem;
        font-weight: 700;
        margin: 0;
        letter-spacing: 0.02em;
    }
    .quant-header p {
        color: #CBD5E1 !important;
        margin: 0.3rem 0 0.65rem 0;
        font-size: 0.92rem;
    }
    .emerald-badge {
        display: inline-block;
        background: rgba(16, 185, 129, 0.18);
        color: #34D399 !important;
        border: 1px solid rgba(16, 185, 129, 0.45);
        padding: 0.18rem 0.7rem;
        border-radius: 999px;
        font-size: 0.76rem;
        font-weight: 600;
        margin-right: 0.45rem;
    }
    .cyan-badge {
        display: inline-block;
        background: rgba(56, 189, 248, 0.18);
        color: #7DD3FC !important;
        border: 1px solid rgba(56, 189, 248, 0.45);
        padding: 0.18rem 0.7rem;
        border-radius: 999px;
        font-size: 0.76rem;
        font-weight: 600;
    }

    /* Custom High-Contrast KPI Cards */
    .kpi-card {
        background-color: #111827;
        border: 1px solid #1E293B;
        border-top: 3px solid #10B981;
        border-radius: 10px;
        padding: 0.95rem 1.1rem;
    }
    .kpi-card.cyan-top { border-top-color: #38BDF8; }
    .kpi-card.amber-top { border-top-color: #F59E0B; }
    .kpi-title {
        color: #94A3B8;
        font-size: 0.82rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        margin-bottom: 0.3rem;
    }
    .kpi-value {
        color: #34D399;
        font-size: 1.65rem;
        font-weight: 700;
        line-height: 1.2;
        margin-bottom: 0.35rem;
    }
    .kpi-value.white-val { color: #F8FAFC; }
    .kpi-value.cyan-val { color: #38BDF8; }
    .kpi-value.amber-val { color: #FBBF24; }
    .kpi-sub {
        color: #CBD5E1;
        font-size: 0.82rem;
        background: #1E293B;
        display: inline-block;
        padding: 0.16rem 0.55rem;
        border-radius: 6px;
    }

    /* Moving stock ticker */
    .tk-wrap {
        overflow: hidden;
        white-space: nowrap;
        background: #111827;
        border: 1px solid #1E293B;
        border-radius: 10px;
        padding: 0.6rem 0;
        margin-bottom: 1rem;
    }
    .tk-track {
        display: inline-block;
        animation: tkscroll 40s linear infinite;
    }
    .tk-wrap:hover .tk-track { animation-play-state: paused; }
    @keyframes tkscroll {
        from { transform: translateX(0); }
        to { transform: translateX(-50%); }
    }
    .tk-item {
        display: inline-block;
        margin: 0 1.4rem;
        color: #CBD5E1;
        font-size: 0.9rem;
    }
    .tk-item b { color: #F8FAFC; margin-right: 0.4rem; }
    .tk-up { color: #34D399; font-weight: 600; }
    .tk-down { color: #F87171; font-weight: 600; }
    .tk-flat { color: #94A3B8; }

    /* Radio & labels visibility */
    .stRadio label, .stCheckbox label, h1, h2, h3, p {
        color: #F8FAFC !important;
    }
    .sub-caption {
        color: #CBD5E1 !important;
        font-size: 0.9rem;
        margin-bottom: 0.75rem;
    }
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="quant-header">
    <h1>ALPHAFRONTIER ENGINE</h1>
    <p>Markowitz Mean-Variance Optimizer • SLSQP Solver • Capital Allocation Line • PSX Stress Lab</p>
    <span class="emerald-badge">PSX QUANT TERMINAL</span>
    <span class="cyan-badge">MATHEMATICAL ANALYSIS FOR FINANCE</span>
</div>
""", unsafe_allow_html=True)

# Reference PSX universe for multi-select & offline fallback parameters
PSX_UNIVERSE = {
    "OGDC.KA": {"price": 165.0, "lb_ret": 48.0, "mu": 24.0, "sigma": 32.0},
    "MEBL.KA": {"price": 240.0, "lb_ret": 62.0, "mu": 28.0, "sigma": 26.0},
    "SYS.KA":  {"price": 480.0, "lb_ret": 35.0, "mu": 22.0, "sigma": 29.0},
    "LUCK.KA": {"price": 890.0, "lb_ret": 42.0, "mu": 21.0, "sigma": 30.0},
    "FFC.KA":  {"price": 210.0, "lb_ret": 55.0, "mu": 25.0, "sigma": 22.0},
    "MCB.KA":  {"price": 265.0, "lb_ret": 46.0, "mu": 23.5, "sigma": 25.0},
    "HUBC.KA": {"price": 145.0, "lb_ret": 51.0, "mu": 24.5, "sigma": 28.0},
    "PSO.KA":  {"price": 285.0, "lb_ret": 40.0, "mu": 23.0, "sigma": 34.0},
    "ENGRO.KA":{"price": 330.0, "lb_ret": 44.0, "mu": 22.5, "sigma": 24.0},
    "TRG.KA":  {"price": 68.0,  "lb_ret": 25.0, "mu": 20.0, "sigma": 42.0},
}

# ---------------- SIDEBAR CONTROLS ----------------
st.sidebar.header("Terminal Controls")

data_source = st.sidebar.radio(
    "Data Source",
    ["Live PSX Market (Yahoo Finance)", "PSX Manual / Offline Backup"],
    help="Select 1, 2, or more PSX stocks below. Use .KA suffix for extra custom tickers."
)

st.sidebar.divider()
st.sidebar.subheader("PSX Stock Selection")

selected_psx = st.sidebar.multiselect(
    "Select PSX Stocks (1 or more)",
    options=list(PSX_UNIVERSE.keys()),
    default=["OGDC.KA", "MEBL.KA", "SYS.KA", "LUCK.KA", "FFC.KA"],
    help="Pick 1 stock for single-asset analysis, or 2+ stocks for portfolio optimization & covariance."
)

extra_raw = st.sidebar.text_input(
    "Additional Custom Tickers (Optional)",
    "",
    placeholder="e.g., MARI.KA, PPL.KA"
)

extra_tickers = [t.strip().upper() for t in extra_raw.split(",") if t.strip()]
combined_tickers = []
for tk in selected_psx + extra_tickers:
    if tk not in combined_tickers:
        combined_tickers.append(tk)

if len(combined_tickers) < 1:
    st.error("Please select at least 1 PSX stock from the sidebar.")
    st.stop()

rf = st.sidebar.slider("Risk-Free Rate (%)", 0.0, 22.0, 11.0, 0.5) / 100.0
max_w = st.sidebar.slider("Max Asset Weight (%)", 20, 100, 40, 5) / 100.0
min_w = st.sidebar.slider("Min Asset Weight (%)", 0, 10, 0, 1) / 100.0
min_neff = st.sidebar.slider("Min Diversification (effective no. of stocks)", 1.0, 6.0, 1.0, 0.5)
n_sim = st.sidebar.select_slider("Monte Carlo Portfolios", options=[1000, 2000, 2500, 4000], value=2500)

st.sidebar.divider()
st.sidebar.subheader("Horizon & Capital")
horizon_yrs = st.sidebar.slider("Projection Horizon (Years)", 1, 15, 5, 1)
initial_capital = st.sidebar.number_input("Initial Capital (PKR)", min_value=10000, value=100000, step=10000)

st.sidebar.divider()
st.sidebar.subheader("Stress Regime")
active_scenario = st.sidebar.selectbox(
    "Market Scenario",
    [
        "Baseline",
        "Bull Rally (+20% Ret, -15% Vol)",
        "Bear Correction (-25% Ret, +35% Vol)",
        "High Rate / Tight Liquidity Shock",
        "Custom Shock"
    ]
)
custom_ret_shock = st.sidebar.slider("Custom Return Shock (%)", -40.0, 40.0, 0.0, 1.0) / 100.0
custom_vol_mult = st.sidebar.slider("Custom Volatility Multiplier", 0.5, 2.5, 1.0, 0.05)


@st.cache_data(ttl=900, show_spinner=False)
def load_psx_history(tickers, period):
    df = yf.download(tickers, period=period, auto_adjust=True, progress=False)["Close"]
    if isinstance(df, pd.Series):
        df = df.to_frame(name=tickers[0])
    df = df.dropna(axis=1, how="all").ffill().dropna()
    return df


def build_synthetic_corr(n):
    if n == 1:
        return np.array([[1.0]])
    idx_i, idx_j = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    dist = np.abs(idx_i - idx_j)
    corr = np.where(idx_i == idx_j, 1.0, np.clip(0.42 - 0.05 * dist, 0.15, 0.45))
    return corr


if data_source == "Live PSX Market (Yahoo Finance)":
    period = st.sidebar.selectbox("Lookback Period", ["1y", "3y", "5y"], index=1)

    with st.spinner("Fetching PSX historical prices & building covariance matrix..."):
        prices = load_psx_history(combined_tickers, period)

    if prices.empty or prices.shape[1] < 1:
        st.warning("Could not fetch live PSX data right now. Switch to 'PSX Manual / Offline Backup' in the sidebar.")
        st.stop()

    assets = list(prices.columns)
    latest_px = prices.iloc[-1].values.astype(float)
    lookback_ret = (prices.iloc[-1].values / prices.iloc[0].values - 1.0) * 100.0

    if len(prices) >= 2 and len(assets) >= 2:
        daily_ret = prices.pct_change().dropna()
        mu_base = daily_ret.mean().values * 252.0
        cov_base = daily_ret.cov().values * 252.0
    else:
        # Single-asset live series fallback
        daily_ret = prices.pct_change().dropna()
        ann_ret = float(daily_ret[assets[0]].mean() * 252.0) if len(daily_ret) > 0 else (PSX_UNIVERSE.get(assets[0], {}).get("mu", 22.0) / 100.0)
        ann_vol = float(daily_ret[assets[0]].std() * np.sqrt(252.0)) if len(daily_ret) > 1 else (PSX_UNIVERSE.get(assets[0], {}).get("sigma", 28.0) / 100.0)
        mu_base = np.array([ann_ret], dtype=float)
        cov_base = np.array([[max(ann_vol, 0.05) ** 2]], dtype=float)
else:
    st.sidebar.divider()
    st.sidebar.subheader("Manual PSX Inputs")
    assets = combined_tickers
    n_m = len(assets)

    latest_px = np.array([
        PSX_UNIVERSE.get(a, {"price": 200.0 + i * 35.0})["price"]
        for i, a in enumerate(assets)
    ], dtype=float)

    lookback_ret = np.array([
        PSX_UNIVERSE.get(a, {"lb_ret": 40.0})["lb_ret"]
        for a in assets
    ], dtype=float)

    mu_base = np.array([
        st.sidebar.slider(
            f"{a} Exp. Return (%)",
            -20.0,
            50.0,
            float(PSX_UNIVERSE.get(a, {"mu": 23.0})["mu"]),
            0.5
        )
        for a in assets
    ], dtype=float) / 100.0

    sig_base = np.array([
        st.sidebar.slider(
            f"{a} Volatility (%)",
            5.0,
            65.0,
            float(PSX_UNIVERSE.get(a, {"sigma": 28.0})["sigma"]),
            0.5
        )
        for a in assets
    ], dtype=float) / 100.0

    corr_base = build_synthetic_corr(n_m)
    cov_base = np.outer(sig_base, sig_base) * corr_base


def apply_regime(mu_arr, cov_arr, rf_val, regime_name):
    mu_adj = mu_arr.copy()
    vol_mult = 1.0
    rf_adj = rf_val

    if regime_name == "Bull Rally (+20% Ret, -15% Vol)":
        mu_adj = mu_arr + 0.20
        vol_mult = 0.85
    elif regime_name == "Bear Correction (-25% Ret, +35% Vol)":
        mu_adj = mu_arr - 0.25
        vol_mult = 1.35
    elif regime_name == "High Rate / Tight Liquidity Shock":
        mu_adj = mu_arr - 0.08
        vol_mult = 1.20
        rf_adj = max(rf_val, 0.16)
    elif regime_name == "Custom Shock":
        mu_adj = mu_arr + custom_ret_shock
        vol_mult = custom_vol_mult

    cov_adj = cov_arr * (vol_mult ** 2)
    sig_adj = np.sqrt(np.maximum(np.diag(cov_adj), 1e-12))
    return mu_adj, cov_adj, sig_adj, rf_adj


mu, cov, sigma, rf_eff = apply_regime(mu_base, cov_base, rf, active_scenario)
n_assets = len(assets)

if "custom_w_arr" not in st.session_state or len(st.session_state["custom_w_arr"]) != n_assets:
    st.session_state["custom_w_arr"] = np.ones(n_assets) / n_assets

if n_assets > 1:
    st.sidebar.divider()
    st.sidebar.subheader("Custom Weight Presets")
    p_col1, p_col2, p_col3 = st.sidebar.columns(3)
    if p_col1.button("Equal", width="stretch"):
        st.session_state["custom_w_arr"] = np.ones(n_assets) / n_assets
    if p_col2.button("Defensive", width="stretch"):
        w_def = np.linspace(1.3, 0.7, n_assets)
        st.session_state["custom_w_arr"] = w_def / w_def.sum()
    if p_col3.button("Growth", width="stretch"):
        w_grw = np.linspace(0.7, 1.3, n_assets)
        st.session_state["custom_w_arr"] = w_grw / w_grw.sum()
else:
    st.session_state["custom_w_arr"] = np.array([1.0])

w_custom = np.array(st.session_state["custom_w_arr"], dtype=float)
w_custom = w_custom / w_custom.sum()


def stats(w, m_vec, c_mat, r_free):
    r = float(np.dot(w, m_vec))
    v = float(np.sqrt(max(float(np.dot(w.T, np.dot(c_mat, w))), 0.0)))
    sr = (r - r_free) / v if v > 1e-12 else 0.0
    return r, v, sr


def neff_constraint(n_a):
    # Diversification limit: sum(w^2) <= 1 / N_eff
    return {'type': 'ineq', 'fun': lambda w: 1.0 / min(min_neff, n_a) - np.sum(w ** 2)}


def solve_optimal_weights(m_vec, c_mat, r_free, cap):
    n_a = len(m_vec)
    if n_a == 1:
        w_one = np.array([1.0])
        return w_one, w_one, 1.0, ((0.0, 1.0),)

    w_init = np.ones(n_a) / n_a
    eff_cap = max(cap, 1.0 / n_a)
    bnds = tuple((min(min_w, 1.0 / n_a), eff_cap) for _ in range(n_a))
    cons = (
        {'type': 'eq', 'fun': lambda w: np.sum(w) - 1.0},
        neff_constraint(n_a),
    )

    r_gmv = minimize(
        lambda w: np.sqrt(max(float(np.dot(w.T, np.dot(c_mat, w))), 1e-16)),
        w_init, method="SLSQP", bounds=bnds, constraints=cons
    )
    w_gmv = r_gmv.x / np.sum(r_gmv.x) if r_gmv.success else w_init

    r_msr = minimize(
        lambda w: -stats(w, m_vec, c_mat, r_free)[2],
        w_init, method="SLSQP", bounds=bnds, constraints=cons
    )
    w_msr = r_msr.x / np.sum(r_msr.x) if r_msr.success else w_init
    return w_gmv, w_msr, eff_cap, bnds


w_min, w_sr, eff_cap, bounds = solve_optimal_weights(mu, cov, rf_eff, max_w)
r_c, v_c, sr_c = stats(w_custom, mu, cov, rf_eff)
r_min, v_min, sr_min = stats(w_min, mu, cov, rf_eff)
r_sr, v_sr, sr_max = stats(w_sr, mu, cov, rf_eff)

palette = ["#10B981", "#38BDF8", "#F59E0B", "#A78BFA", "#F43F5E", "#2DD4BF", "#FB923C", "#60A5FA", "#C084FC", "#4ADE80"]
chart_bg = "#111827"
chart_font = "#F8FAFC"
grid_col = "#1E293B"

# ---------------- EXPORT REPORTS IN SIDEBAR ----------------
proj_end_sr = initial_capital * ((1.0 + r_sr) ** horizon_yrs)

st.sidebar.divider()
st.sidebar.subheader("📥 Download Reports")

weights_report_df = pd.DataFrame({
    "Asset": assets,
    "Latest_Price_PKR": np.round(latest_px, 2),
    "Exp_Return_Pct": np.round(mu * 100, 2),
    "Volatility_Pct": np.round(sigma * 100, 2),
    "Custom_Weight_Pct": np.round(w_custom * 100, 2),
    "Min_Risk_Weight_Pct": np.round(w_min * 100, 2),
    "Max_Sharpe_Weight_Pct": np.round(w_sr * 100, 2),
})

st.sidebar.download_button(
    label="Portfolio Weights (CSV)",
    data=weights_report_df.to_csv(index=False).encode("utf-8"),
    file_name="alphafrontier_portfolio_weights.csv",
    mime="text/csv",
    width="stretch",
)

brief_lines = [
    "ALPHAFRONTIER ENGINE — EXECUTIVE QUANT SUMMARY",
    f"Selected Assets ({n_assets}): {', '.join(assets)}",
    f"Scenario: {active_scenario}",
    f"Risk-Free Rate: {rf_eff*100:.2f}% | Max Asset Cap: {eff_cap*100:.0f}%",
    f"Initial Capital: PKR {initial_capital:,.0f} | Horizon: {horizon_yrs} Years",
    "",
    f"Custom Holdings -> Return: {r_c*100:.2f}%, Vol: {v_c*100:.2f}%, Sharpe: {sr_c:.2f}",
    f"Min Risk (GMV)  -> Return: {r_min*100:.2f}%, Vol: {v_min*100:.2f}%, Sharpe: {sr_min:.2f}",
    f"Max Sharpe      -> Return: {r_sr*100:.2f}%, Vol: {v_sr*100:.2f}%, Sharpe: {sr_max:.2f}",
    f"Projected {horizon_yrs}Y Max Sharpe Value: PKR {proj_end_sr:,.0f}",
]

st.sidebar.download_button(
    label="Executive Brief (TXT)",
    data="\n".join(brief_lines).encode("utf-8"),
    file_name="alphafrontier_executive_brief.txt",
    mime="text/plain",
    width="stretch",
)

# ---------------- MOVING STOCK TICKER ----------------
def render_ticker():
    is_live = data_source == "Live PSX Market (Yahoo Finance)" and len(prices) >= 2
    items = ""
    for i, a in enumerate(assets):
        sym = a.replace(".KA", "")
        price_txt = f"{latest_px[i]:,.2f}"
        if is_live:
            ch = float(prices[a].iloc[-1] / prices[a].iloc[-2] - 1.0) * 100.0
            cls = "tk-up" if ch >= 0 else "tk-down"
            arrow = "▲" if ch >= 0 else "▼"
            ch_txt = f'<span class="{cls}">{arrow} {abs(ch):.2f}%</span>'
        else:
            ch_txt = '<span class="tk-flat">offline</span>'
        items += f'<span class="tk-item"><b>{sym}</b> {price_txt} {ch_txt}</span>'
    track_html = items.replace('tk-item', 'item') * 6
    ticker_html = f"""
    <style>
        body {{ margin: 0; background: transparent; font-family: "Segoe UI", Arial, sans-serif; }}
        .wrap {{ overflow: hidden; white-space: nowrap; background: #111827;
                 border: 1px solid #1E293B; border-radius: 10px; padding: 12px 0; }}
        .track {{ display: inline-block; animation: slide 40s linear infinite; }}
        .wrap:hover .track {{ animation-play-state: paused; }}
        @keyframes slide {{ from {{ transform: translateX(0); }} to {{ transform: translateX(-50%); }} }}
        .item {{ display: inline-block; margin: 0 24px; color: #CBD5E1; font-size: 14px; }}
        .item b {{ color: #F8FAFC; margin-right: 6px; }}
        .tk-up {{ color: #34D399; font-weight: 600; }}
        .tk-down {{ color: #F87171; font-weight: 600; }}
        .tk-flat {{ color: #94A3B8; }}
    </style>
    <div class="wrap"><div class="track">{track_html}</div></div>
    """
    components.html(ticker_html, height=56)


render_ticker()

# ---------------- HIGH-CONTRAST TOP KPI CARDS ----------------
k1, k2, k3, k4 = st.columns(4)

with k1:
    st.markdown(f"""
    <div class="kpi-card amber-top">
        <div class="kpi-title">Your Own Mix ({n_assets} stocks)</div>
        <div class="kpi-value amber-val">{r_c*100:.2f}% / yr</div>
        <div class="kpi-sub">Vol: {v_c*100:.2f}% &nbsp;|&nbsp; SR: {sr_c:.2f}</div>
    </div>
    """, unsafe_allow_html=True)

with k2:
    st.markdown(f"""
    <div class="kpi-card cyan-top">
        <div class="kpi-title">Safest Mix (Minimum Risk)</div>
        <div class="kpi-value cyan-val">{r_min*100:.2f}% / yr</div>
        <div class="kpi-sub">Vol: {v_min*100:.2f}% &nbsp;|&nbsp; SR: {sr_min:.2f}</div>
    </div>
    """, unsafe_allow_html=True)

with k3:
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-title">Best Return per Risk (Max Sharpe)</div>
        <div class="kpi-value">{r_sr*100:.2f}% / yr</div>
        <div class="kpi-sub">Vol: {v_sr*100:.2f}% &nbsp;|&nbsp; SR: {sr_max:.2f}</div>
    </div>
    """, unsafe_allow_html=True)

with k4:
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-title">{horizon_yrs}Y Tangency Value</div>
        <div class="kpi-value white-val">Rs. {proj_end_sr:,.0f}</div>
        <div class="kpi-sub">From Rs. {initial_capital:,.0f}</div>
    </div>
    """, unsafe_allow_html=True)

if n_assets == 1:
    st.info(f"Single-asset mode active for **{assets[0]}** (100% weight). Select 2 or more stocks in the sidebar to run multi-asset portfolio optimization and covariance analysis.")

st.caption(
    "In simple words: **Return** = expected yearly profit. **Risk (Volatility)** = how much the price goes up and down. "
    "**Sharpe** = profit earned for each unit of risk (higher is better)."
)

st.markdown("")

# ---------------- SUB-DASHBOARD NAVIGATION ----------------
view = st.radio(
    "Terminal Module",
    [
        "1. Executive Overview",
        "2. Efficient Frontier Studio",
        "3. PSX & Covariance Matrix",
        "4. Stress-Testing Lab",
        "5. Wealth Projection",
        "6. Risk & Diversification",
        "7. Maths Behind"
    ],
    horizontal=True
)

if view == "1. Executive Overview":
    st.markdown('<div class="sub-caption">Comparative view of Custom, Minimum Variance (GMV), and Max Sharpe allocations under active constraints.</div>', unsafe_allow_html=True)

    c_left, c_right = st.columns([1.3, 1.0])

    with c_left:
        comp_df = pd.DataFrame({
            "Asset": assets,
            "Custom": np.round(w_custom * 100, 1),
            "Min Risk": np.round(w_min * 100, 1),
            "Max Sharpe": np.round(w_sr * 100, 1),
        })
        comp_melt = comp_df.melt(id_vars="Asset", var_name="Strategy", value_name="Weight (%)")
        fig_bar = px.bar(
            comp_melt, x="Asset", y="Weight (%)", color="Strategy",
            barmode="group",
            color_discrete_map={"Custom": "#F59E0B", "Min Risk": "#38BDF8", "Max Sharpe": "#10B981"},
            title="Portfolio Weight Comparison (%)"
        )
        fig_bar.update_layout(
            height=390, template="plotly_dark",
            paper_bgcolor=chart_bg, plot_bgcolor=chart_bg,
            font=dict(color=chart_font),
            xaxis=dict(gridcolor=grid_col), yaxis=dict(gridcolor=grid_col)
        )
        st.plotly_chart(fig_bar, width="stretch")

    with c_right:
        fig_donut = px.pie(
            names=assets, values=np.round(w_sr * 100, 2), hole=0.48,
            color_discrete_sequence=palette,
            title="Max Sharpe Optimal Allocation (%)"
        )
        fig_donut.update_traces(textposition="inside", textinfo="percent+label")
        fig_donut.update_layout(
            height=390, showlegend=False, template="plotly_dark",
            paper_bgcolor=chart_bg, font=dict(color=chart_font)
        )
        st.plotly_chart(fig_donut, width="stretch")

    st.subheader("Portfolio Summary & Mathematical Constraints")
    summary_tbl = pd.DataFrame({
        "Portfolio": ["Custom Holdings", "Minimum Risk (GMV)", "Max Sharpe (Tangency)"],
        "Exp. Return (%)": [round(r_c * 100, 2), round(r_min * 100, 2), round(r_sr * 100, 2)],
        "Volatility (%)": [round(v_c * 100, 2), round(v_min * 100, 2), round(v_sr * 100, 2)],
        "Sharpe Ratio": [round(sr_c, 2), round(sr_min, 2), round(sr_max, 2)],
        "Budget Sum": ["100.0%", "100.0%", "100.0%"],
        "Max Cap": [f"{eff_cap*100:.0f}%", f"{eff_cap*100:.0f}%", f"{eff_cap*100:.0f}%"],
    })
    st.dataframe(summary_tbl, width="stretch", hide_index=True)

    st.subheader("Investment Plan (Max Sharpe Portfolio)")
    px_safe = np.where(latest_px > 0, latest_px, 1.0)
    amount_pkr = w_sr * initial_capital
    plan_df = pd.DataFrame({
        "Asset": assets,
        "Weight (%)": np.round(w_sr * 100, 2),
        "Amount (PKR)": np.round(amount_pkr, 0).astype(int),
        "Latest Price (PKR)": np.round(latest_px, 2),
        "Approx. Shares": np.floor(amount_pkr / px_safe).astype(int),
    })
    st.dataframe(plan_df, width="stretch", hide_index=True)
    st.download_button(
        label="Download Investment Plan (CSV)",
        data=plan_df.to_csv(index=False).encode("utf-8"),
        file_name="alphafrontier_investment_plan.csv",
        mime="text/csv",
    )

elif view == "2. Efficient Frontier Studio":
    if n_assets < 2:
        st.warning("Select at least **2 stocks** in the sidebar to simulate feasible portfolios and plot the Efficient Frontier.")
    else:
        show_cal = st.checkbox("Display Capital Allocation Line (CAL)", value=True)

        rng = np.random.default_rng(42)
        mc_r, mc_v, mc_sr = [], [], []
        for _ in range(n_sim):
            w_rand = rng.random(n_assets)
            for _ in range(6):
                w_rand = np.minimum(w_rand, eff_cap)
                w_rand = w_rand / w_rand.sum()
            rr, vv, ss = stats(w_rand, mu, cov, rf_eff)
            mc_r.append(rr * 100.0)
            mc_v.append(vv * 100.0)
            mc_sr.append(ss)

        # Frontier runs from Minimum Risk up to the Maximum Return portfolio
        res_top = minimize(
            lambda w: -np.dot(w, mu),
            np.ones(n_assets) / n_assets, method="SLSQP", bounds=bounds,
            constraints=({'type': 'eq', 'fun': lambda w: np.sum(w) - 1.0},
                         neff_constraint(n_assets),)
        )
        r_top = float(np.dot(res_top.x, mu)) if res_top.success else max(r_min, r_sr)
        r_lo = r_min
        r_hi = max(r_top, r_lo + 0.02)
        targets = np.linspace(r_lo, r_lo + (r_hi - r_lo) * 0.999, 35)

        ef_v = []
        for tr in targets:
            cons_ef = (
                {'type': 'eq', 'fun': lambda w: np.sum(w) - 1.0},
                {'type': 'eq', 'fun': lambda w, t=tr: np.dot(w, mu) - t},
                neff_constraint(n_assets),
            )
            res_ef = minimize(
                lambda w: np.sqrt(max(float(np.dot(w.T, np.dot(cov, w))), 1e-16)),
                np.ones(n_assets) / n_assets, method="SLSQP", bounds=bounds, constraints=cons_ef
            )
            ef_v.append(res_ef.fun * 100.0 if res_ef.success else np.nan)

        fig_ef = go.Figure()
        fig_ef.add_trace(go.Scatter(
            x=mc_v, y=mc_r, mode="markers",
            name=f"Monte Carlo ({n_sim:,})",
            marker=dict(size=6, color=mc_sr, colorscale="Viridis", colorbar=dict(title="Sharpe"), opacity=0.6),
            hovertemplate="Risk: %{x:.2f}%<br>Return: %{y:.2f}%<br>Sharpe: %{marker.color:.2f}<extra></extra>"
        ))
        fig_ef.add_trace(go.Scatter(
            x=ef_v, y=targets * 100.0, mode="lines",
            name="Efficient Frontier", line=dict(color="#10B981", width=3)
        ))

        if show_cal and v_sr > 1e-6:
            max_x = max(max(mc_v), v_sr * 100.0, 1.0)
            cal_x = np.array([0.0, max_x])
            cal_y = rf_eff * 100.0 + sr_max * cal_x
            fig_ef.add_trace(go.Scatter(
                x=cal_x, y=cal_y, mode="lines",
                name="Capital Allocation Line",
                line=dict(color="#F59E0B", width=2.2, dash="dash")
            ))

        markers = [
            ("Custom", v_c * 100, r_c * 100, "#F59E0B", "diamond"),
            ("Min Risk (GMV)", v_min * 100, r_min * 100, "#38BDF8", "circle"),
            ("Max Sharpe", v_sr * 100, r_sr * 100, "#10B981", "star"),
        ]
        for lbl, xv, yv, col, sym in markers:
            fig_ef.add_trace(go.Scatter(
                x=[xv], y=[yv], mode="markers", name=lbl,
                marker=dict(size=14, color=col, symbol=sym, line=dict(color="#F8FAFC", width=1.2)),
                hovertemplate=f"<b>{lbl}</b><br>Risk: {xv:.2f}%<br>Return: {yv:.2f}%<extra></extra>"
            ))

        fig_ef.update_layout(
            title="Efficient Frontier & Feasible Portfolio Set",
            xaxis_title="Annualized Volatility (%)",
            yaxis_title="Annualized Expected Return (%)",
            height=470, template="plotly_dark",
            paper_bgcolor=chart_bg, plot_bgcolor=chart_bg,
            font=dict(color=chart_font),
            xaxis=dict(gridcolor=grid_col), yaxis=dict(gridcolor=grid_col)
        )
        st.plotly_chart(fig_ef, width="stretch")

elif view == "3. PSX & Covariance Matrix":
    st.subheader("Asset Statistics & Correlation Structure")
    asset_tbl = pd.DataFrame({
        "Asset": assets,
        "Latest Price (PKR)": np.round(latest_px, 2),
        "Lookback Return (%)": np.round(lookback_ret, 2),
        "Adj. Exp. Return (%)": np.round(mu * 100, 2),
        "Adj. Volatility (%)": np.round(sigma * 100, 2),
    })
    st.dataframe(asset_tbl, width="stretch", hide_index=True)

    c_hm, c_tr = st.columns(2)
    with c_hm:
        denom = np.outer(sigma, sigma)
        corr_mat = np.where(denom > 1e-12, cov / np.where(denom > 1e-12, denom, 1.0), 0.0)
        np.fill_diagonal(corr_mat, 1.0)
        fig_hm = px.imshow(
            np.round(corr_mat, 2), x=assets, y=assets, text_auto=True,
            color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
            title="Correlation Matrix"
        )
        fig_hm.update_layout(height=380, template="plotly_dark", paper_bgcolor=chart_bg, font=dict(color=chart_font))
        st.plotly_chart(fig_hm, width="stretch")

    with c_tr:
        if data_source == "Live PSX Market (Yahoo Finance)" and len(prices) >= 2:
            norm_prices = (prices / prices.iloc[0]) * 100.0
            fig_pr = px.line(
                norm_prices,
                color_discrete_sequence=palette,
                title="Normalized Historical Price Index (Base = 100)"
            )
            fig_pr.update_layout(
                height=380, yaxis_title="Index (Base = 100)", template="plotly_dark",
                paper_bgcolor=chart_bg, plot_bgcolor=chart_bg, font=dict(color=chart_font),
                xaxis=dict(gridcolor=grid_col), yaxis=dict(gridcolor=grid_col)
            )
            st.plotly_chart(fig_pr, width="stretch")
        else:
            fig_vol = px.bar(
                x=assets, y=np.round(sigma * 100, 2),
                color_discrete_sequence=["#10B981"],
                title="Annualized Volatility by Asset (%)",
                labels={"x": "Asset", "y": "Volatility (%)"}
            )
            fig_vol.update_layout(
                height=380, template="plotly_dark",
                paper_bgcolor=chart_bg, plot_bgcolor=chart_bg, font=dict(color=chart_font),
                xaxis=dict(gridcolor=grid_col), yaxis=dict(gridcolor=grid_col)
            )
            st.plotly_chart(fig_vol, width="stretch")

elif view == "4. Stress-Testing Lab":
    st.subheader("Scenario Stress Comparison (Max Sharpe Strategy)")
    scenarios_list = [
        "Baseline",
        "Bull Rally (+20% Ret, -15% Vol)",
        "Bear Correction (-25% Ret, +35% Vol)",
        "High Rate / Tight Liquidity Shock",
        "Custom Shock"
    ]
    rows = []
    for sc_name in scenarios_list:
        m_s, c_s, _, rf_s = apply_regime(mu_base, cov_base, rf, sc_name)
        _, w_m_s, _, _ = solve_optimal_weights(m_s, c_s, rf_s, max_w)
        r_s, v_s, sr_s = stats(w_m_s, m_s, c_s, rf_s)
        end_val_s = initial_capital * ((1.0 + r_s) ** horizon_yrs)
        rows.append({
            "Scenario": sc_name,
            "Exp. Return (%)": round(r_s * 100, 2),
            "Volatility (%)": round(v_s * 100, 2),
            "Sharpe Ratio": round(sr_s, 2),
            f"{horizon_yrs}Y Projected Value (PKR)": int(round(end_val_s, 0)),
        })
    stress_df = pd.DataFrame(rows)
    st.dataframe(stress_df, width="stretch", hide_index=True)

    st.download_button(
        label="Download Stress-Test Report (CSV)",
        data=stress_df.to_csv(index=False).encode("utf-8"),
        file_name="alphafrontier_stress_test.csv",
        mime="text/csv",
    )

    fig_sc = px.bar(
        stress_df, x="Scenario", y=["Exp. Return (%)", "Volatility (%)"],
        barmode="group",
        color_discrete_map={"Exp. Return (%)": "#10B981", "Volatility (%)": "#F59E0B"},
        title="Expected Return vs. Volatility Across Scenarios"
    )
    fig_sc.update_layout(
        height=380, template="plotly_dark",
        paper_bgcolor=chart_bg, plot_bgcolor=chart_bg, font=dict(color=chart_font),
        xaxis=dict(gridcolor=grid_col), yaxis=dict(gridcolor=grid_col)
    )
    st.plotly_chart(fig_sc, width="stretch")

elif view == "5. Wealth Projection":
    yrs = np.arange(0, horizon_yrs + 1)
    p_custom = initial_capital * ((1.0 + r_c) ** yrs)
    p_min = initial_capital * ((1.0 + r_min) ** yrs)
    p_sr = initial_capital * ((1.0 + r_sr) ** yrs)
    p_hi = initial_capital * np.exp((r_sr - 0.5 * v_sr**2) * yrs + v_sr * np.sqrt(yrs))
    p_lo = initial_capital * np.exp((r_sr - 0.5 * v_sr**2) * yrs - v_sr * np.sqrt(yrs))

    fig_w = go.Figure()
    fig_w.add_trace(go.Scatter(
        x=np.concatenate([yrs, yrs[::-1]]),
        y=np.concatenate([p_hi, p_lo[::-1]]),
        fill="toself", fillcolor="rgba(16, 185, 129, 0.14)",
        line=dict(color="rgba(255,255,255,0)"),
        name="Max Sharpe ±1σ Band", hoverinfo="skip"
    ))
    fig_w.add_trace(go.Scatter(
        x=yrs, y=p_sr, mode="lines+markers",
        name=f"Max Sharpe (Rs. {p_sr[-1]:,.0f})", line=dict(color="#10B981", width=3)
    ))
    fig_w.add_trace(go.Scatter(
        x=yrs, y=p_min, mode="lines+markers",
        name=f"Min Risk (Rs. {p_min[-1]:,.0f})", line=dict(color="#38BDF8", width=2.5)
    ))
    fig_w.add_trace(go.Scatter(
        x=yrs, y=p_custom, mode="lines+markers",
        name=f"Custom (Rs. {p_custom[-1]:,.0f})", line=dict(color="#F59E0B", width=2.5, dash="dash")
    ))
    fig_w.update_layout(
        title=f"{horizon_yrs}-Year Wealth Projection (PKR)",
        xaxis_title="Years Ahead", yaxis_title="Portfolio Value (PKR)",
        height=420, template="plotly_dark",
        paper_bgcolor=chart_bg, plot_bgcolor=chart_bg, font=dict(color=chart_font),
        xaxis=dict(gridcolor=grid_col), yaxis=dict(gridcolor=grid_col)
    )
    st.plotly_chart(fig_w, width="stretch")

    w_tbl = pd.DataFrame({
        "Year": yrs,
        "Custom (PKR)": np.round(p_custom, 0).astype(int),
        "Min Risk (PKR)": np.round(p_min, 0).astype(int),
        "Max Sharpe (PKR)": np.round(p_sr, 0).astype(int),
        "Max Sharpe -1σ (PKR)": np.round(p_lo, 0).astype(int),
        "Max Sharpe +1σ (PKR)": np.round(p_hi, 0).astype(int),
    })
    st.dataframe(w_tbl, width="stretch", hide_index=True)

    st.download_button(
        label="Download Wealth Projection (CSV)",
        data=w_tbl.to_csv(index=False).encode("utf-8"),
        file_name="alphafrontier_wealth_projection.csv",
        mime="text/csv",
    )

elif view == "6. Risk & Diversification":
    st.subheader("Diversification and Realized Volatility")
    portfolios = {"Custom": w_custom, "Min Risk": w_min, "Max Sharpe": w_sr}

    rows = []
    for pname, wv in portfolios.items():
        r_p, v_p, s_p = stats(wv, mu, cov, rf_eff)
        hhi = float(np.sum(wv ** 2))
        rows.append({
            "Portfolio": pname,
            "Sharpe Ratio": round(s_p, 2),
            "HHI (sum of squared weights)": round(hhi, 3),
            "Effective no. of stocks": round(1.0 / hhi, 2),
            "Diversification ratio": round(float(np.dot(wv, sigma)) / v_p, 2) if v_p > 1e-12 else 1.0,
        })
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
    st.caption("Effective no. of stocks = 1 / HHI. Diversification ratio = weighted average stock volatility divided by portfolio volatility; higher means more diversification benefit.")

    total_var = float(w_sr @ cov @ w_sr)
    rc = w_sr * (cov @ w_sr) / total_var
    fig_rc = go.Figure()
    fig_rc.add_trace(go.Bar(x=assets, y=w_sr * 100, name="Weight (%)", marker_color="#38BDF8"))
    fig_rc.add_trace(go.Bar(x=assets, y=rc * 100, name="Share of risk (%)", marker_color="#F43F5E"))
    fig_rc.update_layout(
        title="Max Sharpe: Weight vs Share of Total Risk", barmode="group", height=380,
        template="plotly_dark", paper_bgcolor=chart_bg, plot_bgcolor=chart_bg,
        font=dict(color=chart_font), xaxis=dict(gridcolor=grid_col), yaxis=dict(gridcolor=grid_col)
    )
    st.plotly_chart(fig_rc, width="stretch")

    st.subheader("Realized Volatility (Max Sharpe weights on past data)")
    if data_source == "Live PSX Market (Yahoo Finance)" and len(prices) >= 2:
        hist_ret = prices.pct_change().dropna()
        port_daily = pd.Series(hist_ret.to_numpy() @ w_sr, index=hist_ret.index)
        realized = float(port_daily.std() * np.sqrt(252) * 100)
        roll_vol = port_daily.rolling(30).std() * np.sqrt(252) * 100
        m1, m2 = st.columns(2)
        m1.metric("Realized volatility (yearly)", f"{realized:.2f}%")
        m2.metric("Model volatility (from covariance)", f"{v_sr * 100:.2f}%")
        fig_rv = go.Figure(go.Scatter(x=roll_vol.index, y=roll_vol, name="30-day rolling volatility",
                                      line=dict(color="#10B981", width=2)))
        fig_rv.update_layout(
            title="Rolling 30-day Realized Volatility (%)", height=380, template="plotly_dark",
            paper_bgcolor=chart_bg, plot_bgcolor=chart_bg, font=dict(color=chart_font),
            xaxis=dict(gridcolor=grid_col), yaxis=dict(gridcolor=grid_col)
        )
        st.plotly_chart(fig_rv, width="stretch")
    else:
        st.info("Realized volatility needs real price history. Select 'Live PSX Market (Yahoo Finance)' in the sidebar.")

elif view == "7. Maths Behind":
    st.subheader("Mathematics Used in AlphaFrontier Engine")

    st.markdown("**1. Daily return and expected return**")
    st.latex(r"r_{i,t}=\frac{P_{i,t}}{P_{i,t-1}}-1,\qquad \mu_i = 252\cdot \overline{r_i}")

    st.markdown("**2. Covariance matrix (annualised)**")
    st.latex(r"\Sigma_{ij}=252\cdot \mathrm{Cov}(r_i,r_j)")

    st.markdown("**3. Portfolio return**")
    st.latex(r"\mu_p = w^{T}\mu=\sum_i w_i\mu_i")

    st.markdown("**4. Portfolio risk (a quadratic form)**")
    st.latex(r"\sigma_p^2 = w^{T}\Sigma w=\sum_i\sum_j w_i w_j \Sigma_{ij},\qquad \sigma_p=\sqrt{w^{T}\Sigma w}")

    st.markdown("**5. Sharpe ratio**")
    st.latex(r"S=\frac{\mu_p-r_f}{\sigma_p}")

    st.markdown("**6. Constrained optimisation problems solved (SLSQP)**")
    st.latex(r"\min_w\; w^{T}\Sigma w \quad\text{(Minimum Risk)}")
    st.latex(r"\max_w\; \frac{w^{T}\mu-r_f}{\sqrt{w^{T}\Sigma w}} \quad\text{(Maximum Sharpe)}")
    st.latex(r"\text{subject to}\quad \sum_i w_i=1,\quad l\le w_i\le u,\quad \sum_i w_i^2\le \frac{1}{N_{\min}}")

    st.markdown("**7. Diversification measures**")
    st.latex(r"HHI=\sum_i w_i^2,\qquad N_{eff}=\frac{1}{HHI},\qquad DR=\frac{\sum_i w_i\sigma_i}{\sigma_p}")

    st.markdown("**8. Efficient frontier and Capital Allocation Line**")
    st.latex(r"\min_w\; w^{T}\Sigma w \;\; \text{s.t.}\;\; w^{T}\mu = \mu_{target}")
    st.latex(r"E[R]=r_f+S_{max}\cdot\sigma")

    st.markdown("**Live check with your current Max Sharpe portfolio**")
    quad = float(w_sr @ cov @ w_sr)
    st.write(f"w^T Σ w = {quad:.6f}  →  σ_p = √{quad:.6f} = {np.sqrt(quad) * 100:.2f}%")
    st.write(f"w^T μ = {float(w_sr @ mu) * 100:.2f}%   |   Sharpe = {sr_max:.2f}")
    st.write(f"Sum of weights = {w_sr.sum() * 100:.1f}%   |   Effective no. of stocks = {1.0 / float(np.sum(w_sr ** 2)):.2f}")
    st.dataframe(pd.DataFrame(np.round(cov, 4), index=assets, columns=assets), width="stretch")
    st.caption("Table above: annualised covariance matrix Σ used in the quadratic form.")
