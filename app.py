import streamlit as st
import streamlit.components.v1 as components
import numpy as np
import pandas as pd
import yfinance as yf
from scipy.optimize import minimize
import plotly.graph_objects as go
import plotly.express as px

st.set_page_config(
    page_title="Manzil | Har Rupay Ka Rasta, Aap Ki Manzil Tak",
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
    <h1>MANZIL <span style="font-size:0.95rem; font-weight:500; color:#94A3B8;">powered by AlphaFrontier Engine</span></h1>
    <p style="color:#34D399 !important; font-weight:600; margin-bottom:0.1rem;">Har rupay ka rasta, aap ki manzil tak</p>
    <p>Simple Portfolio Planner • Risk vs Profit Optimizer (Markowitz SLSQP) • Market Stress Check • Goal Planner & Monthly Plan</p>
    <span class="emerald-badge">PSX PORTFOLIO PLANNER</span>
    <span class="cyan-badge">MATHEMATICAL ANALYSIS FOR FINANCE</span>
</div>
""", unsafe_allow_html=True)

# Reference PSX universe (KSE-100 names checked on Yahoo Finance, Dec 2026) with sector tags.
# price / lb_ret / mu / sigma are only used in Offline mode when no saved data snapshot exists.
PSX_UNIVERSE = {
    # Commercial banks
    "MEBL.KA":  {"price": 545.0, "lb_ret": 363.0, "mu": 28.0, "sigma": 31.0, "sector": "Banking"},
    "MCB.KA":   {"price": 395.0, "lb_ret": 239.0, "mu": 24.0, "sigma": 28.0, "sector": "Banking"},
    "HBL.KA":   {"price": 296.0, "lb_ret": 248.0, "mu": 25.0, "sigma": 35.0, "sector": "Banking"},
    "UBL.KA":   {"price": 343.0, "lb_ret": 380.0, "mu": 27.0, "sigma": 35.0, "sector": "Banking"},
    "NBP.KA":   {"price": 173.0, "lb_ret": 596.0, "mu": 30.0, "sigma": 45.0, "sector": "Banking"},
    "BAHL.KA":  {"price": 164.0, "sector": "Banking"},
    # Oil & gas exploration
    "OGDC.KA":  {"price": 307.0, "lb_ret": 221.0, "mu": 24.0, "sigma": 36.0, "sector": "Oil & Gas Exploration"},
    "MARI.KA":  {"price": 719.0, "lb_ret": 312.0, "mu": 26.0, "sigma": 38.0, "sector": "Oil & Gas Exploration"},
    "PPL.KA":   {"price": 219.0, "lb_ret": 156.0, "mu": 23.0, "sigma": 39.0, "sector": "Oil & Gas Exploration"},
    "POL.KA":   {"price": 669.0, "lb_ret": 124.0, "mu": 21.0, "sigma": 30.0, "sector": "Oil & Gas Exploration"},
    # Oil marketing, refining, power
    "PSO.KA":   {"price": 353.0, "lb_ret": 112.0, "mu": 21.0, "sigma": 38.0, "sector": "Oil Marketing"},
    "APL.KA":   {"sector": "Oil Marketing"},
    "ATRL.KA":  {"sector": "Refinery"},
    "HUBC.KA":  {"sector": "Power"},
    # Fertilizer
    "FFC.KA":   {"price": 579.0, "lb_ret": 612.0, "mu": 30.0, "sigma": 31.0, "sector": "Fertilizer"},
    "EFERT.KA": {"price": 221.0, "sector": "Fertilizer"},
    # Cement
    "LUCK.KA":  {"price": 418.0, "lb_ret": 158.0, "mu": 22.0, "sigma": 35.0, "sector": "Cement"},
    "DGKC.KA":  {"price": 197.0, "sector": "Cement"},
    "FCCL.KA":  {"price": 58.0,  "sector": "Cement"},
    "MLCF.KA":  {"price": 101.0, "lb_ret": 141.0, "mu": 22.0, "sigma": 43.0, "sector": "Cement"},
    # Technology and textile
    "SYS.KA":   {"price": 117.0, "lb_ret": 32.0,  "mu": 18.0, "sigma": 35.0, "sector": "Technology"},
    "TRG.KA":   {"price": 55.0,  "lb_ret": -36.0, "mu": 12.0, "sigma": 50.0, "sector": "Technology"},
    "NML.KA":   {"price": 129.0, "lb_ret": 68.0,  "mu": 18.0, "sigma": 41.0, "sector": "Textile"},
}

# Last real prices are saved here whenever live data loads, so Offline mode uses real history
from pathlib import Path
SNAPSHOT_FILE = Path(__file__).resolve().parent / "psx_snapshot.csv"

# ---------------- SIDEBAR CONTROLS ----------------
st.sidebar.header("Portfolio Settings")

data_source = st.sidebar.radio(
    "Data Source",
    ["Live PSX Market (Yahoo Finance)", "PSX Manual / Offline Backup"],
    help="Live = daily closing prices from Yahoo Finance. Offline = the last real prices saved "
         "from a live run (psx_snapshot.csv); if none are saved, manual estimates are used."
)
is_live = data_source.startswith("Live")

st.sidebar.divider()
st.sidebar.subheader("Pick Your Stocks (PSX)")

selected_psx = st.sidebar.multiselect(
    "Select PSX Stocks (1 or more)",
    options=list(PSX_UNIVERSE.keys()),
    default=["OGDC.KA", "MEBL.KA", "HBL.KA", "MARI.KA", "FFC.KA", "EFERT.KA", "LUCK.KA", "SYS.KA"],
    help="Pick 1 stock for single-asset analysis, or 2+ stocks for portfolio optimization & covariance. "
         "23 KSE-100 companies across 9 sectors; 15 to 25 stocks is a good maximum."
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
shrink_pct = st.sidebar.slider(
    "Return Shrinkage toward Group Mean (%)",
    0, 80, 35, 5,
    help="Pulls extreme historical rally returns toward the average to prevent over-concentrating in recent winners."
) / 100.0
fee_drag = st.sidebar.slider(
    "Est. Annual Fee & Tax Drag (%)",
    0.0, 5.0, 0.0, 0.25,
    help="Optional deduction for brokerage commissions, slippage, and CGT/dividend tax drag."
) / 100.0
n_sim = st.sidebar.select_slider("Monte Carlo Portfolios", options=[1000, 2000, 2500, 4000], value=2500)

st.sidebar.divider()
st.sidebar.subheader("Investment Amount & Time")
horizon_yrs = st.sidebar.slider("Projection Horizon (Years)", 1, 15, 5, 1)
initial_capital = st.sidebar.number_input("Initial Capital (PKR)", min_value=10000, value=100000, step=10000)

st.sidebar.divider()
st.sidebar.subheader("Market Conditions (What-If Test)")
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


def fix_split_jumps(df, limit=0.30):
    """PSX has a ~10% daily price limit, so a one-day jump above 30% is a
    stock split or data error, not a real trade. Rescale earlier prices."""
    df = df.copy()
    for col in df.columns:
        s = df[col].to_numpy(dtype=float).copy()
        for t in range(len(s) - 1, 0, -1):
            ratio = s[t] / s[t - 1]
            if ratio < 1 - limit or ratio > 1 / (1 - limit):
                s[:t] = s[:t] * ratio
        df[col] = s
    return df


@st.cache_data(ttl=900, show_spinner=False)
def load_psx_history(tickers, period):
    try:
        raw = yf.download(tickers, period=period, auto_adjust=True, progress=False)
    except Exception:
        return pd.DataFrame(), list(tickers), []

    if raw is None or raw.empty:
        return pd.DataFrame(), list(tickers), []

    if isinstance(raw.columns, pd.MultiIndex):
        if "Close" not in raw.columns.get_level_values(0):
            return pd.DataFrame(), list(tickers), []
        df = raw["Close"].copy()
    elif "Close" in raw.columns:
        df = raw[["Close"]].copy()
        df.columns = [tickers[0]]
    else:
        df = raw.copy()

    if isinstance(df, pd.Series):
        df = df.to_frame(name=tickers[0])

    df = df.dropna(axis=1, how="all")
    missing = [t for t in tickers if t not in df.columns]
    # Drop sparsely traded tickers (< 30 real observations) instead of ffill()-ing fake 0% returns
    sparse = [c for c in df.columns if int(df[c].notna().sum()) < 30]
    if sparse:
        df = df.drop(columns=sparse)
    if df.empty:
        return df, missing, sparse

    # Align to genuine common trading dates without forward-filling missing quotes
    df = df.dropna(how="any")
    # Repair unadjusted stock splits / bad ticks (e.g., LUCK, SYS) before computing returns
    df = fix_split_jumps(df)
    return df, missing, sparse


def build_synthetic_corr(asset_list):
    n = len(asset_list)
    if n == 1:
        return np.array([[1.0]])
    sectors = [PSX_UNIVERSE.get(a, {}).get("sector", "Other") for a in asset_list]
    corr = np.full((n, n), 0.25, dtype=float)
    for i in range(n):
        for j in range(n):
            if i == j:
                corr[i, j] = 1.0
            elif sectors[i] == sectors[j] and sectors[i] != "Other":
                corr[i, j] = 0.55
    return corr


def save_snapshot(price_df):
    """Merge the latest real prices into psx_snapshot.csv (best effort; never stops the app)."""
    try:
        snap = price_df.copy()
        if SNAPSHOT_FILE.exists():
            old = pd.read_csv(SNAPSHOT_FILE, index_col=0, parse_dates=True)
            keep_old = [c for c in old.columns if c not in snap.columns]
            snap = snap.join(old[keep_old], how="outer") if keep_old else snap
        snap.sort_index().to_csv(SNAPSHOT_FILE)
    except Exception:
        pass


def load_snapshot():
    try:
        if SNAPSHOT_FILE.exists():
            return pd.read_csv(SNAPSHOT_FILE, index_col=0, parse_dates=True)
    except Exception:
        pass
    return pd.DataFrame()


def stats_from_prices(price_df):
    """Expected returns and covariance from real daily closing prices."""
    names = list(price_df.columns)
    last_px = price_df.iloc[-1].values.astype(float)
    lb_ret = (price_df.iloc[-1].values / price_df.iloc[0].values - 1.0) * 100.0
    d_ret = price_df.pct_change(fill_method=None).dropna()
    if len(names) >= 2 and len(d_ret) >= 2:
        m_raw = d_ret.mean().values * 252.0
        c_base = d_ret.cov().values * 252.0
    else:
        a0 = names[0]
        ann_ret = float(d_ret[a0].mean() * 252.0) if len(d_ret) > 0 else 0.22
        ann_vol = float(d_ret[a0].std() * np.sqrt(252.0)) if len(d_ret) > 1 else 0.28
        m_raw = np.array([ann_ret], dtype=float)
        c_base = np.array([[max(ann_vol, 0.05) ** 2]], dtype=float)
    return names, last_px, lb_ret, m_raw, c_base


prices = pd.DataFrame()
has_history = False

if is_live:
    period = st.sidebar.selectbox("Lookback Period", ["1y", "3y", "5y"], index=1)

    with st.spinner("Fetching PSX historical prices & building covariance matrix..."):
        prices, missing_tickers, sparse_tickers = load_psx_history(combined_tickers, period)

    if missing_tickers:
        st.sidebar.warning(f"No live data found for: {', '.join(missing_tickers)}")
    if sparse_tickers:
        st.sidebar.warning(f"Dropped illiquid/short history (<30 days): {', '.join(sparse_tickers)}")

    if prices.empty or prices.shape[1] < 1:
        st.warning("Could not fetch enough common trading history. Switch to 'PSX Manual / Offline Backup' in the sidebar.")
        st.stop()

    save_snapshot(prices)
    has_history = len(prices) >= 2
    assets, latest_px, lookback_ret, mu_raw, cov_base = stats_from_prices(prices)
    st.sidebar.caption(
        f"Live overlap: {len(prices)} common trading days "
        f"({prices.index[0].strftime('%Y-%m-%d')} → {prices.index[-1].strftime('%Y-%m-%d')})"
    )
else:
    snap_all = load_snapshot()
    snap_cols = [t for t in combined_tickers if t in snap_all.columns]
    snap_px = snap_all[snap_cols].dropna(how="any") if snap_cols else pd.DataFrame()

    if not snap_px.empty and len(snap_px) >= 30:
        prices = snap_px
        has_history = True
        not_saved = [t for t in combined_tickers if t not in snap_cols]
        if not_saved:
            st.sidebar.warning(
                f"Not in the saved offline data: {', '.join(not_saved)}. "
                "Run once in Live mode with these stocks selected to save them."
            )
        assets, latest_px, lookback_ret, mu_raw, cov_base = stats_from_prices(prices)
        st.sidebar.success(
            f"Offline mode: using real saved prices, {len(prices)} trading days "
            f"({prices.index[0].strftime('%Y-%m-%d')} → {prices.index[-1].strftime('%Y-%m-%d')})"
        )
    else:
        st.sidebar.divider()
        st.sidebar.subheader("Manual PSX Inputs")
        st.sidebar.caption(
            "No saved real data yet, so these are rough manual estimates. "
            "Run the app once in Live mode to save real prices for offline use."
        )
        assets = combined_tickers

        latest_px = np.array([
            float(PSX_UNIVERSE.get(a, {}).get("price", 200.0 + i * 35.0))
            for i, a in enumerate(assets)
        ], dtype=float)

        lookback_ret = np.array([
            float(PSX_UNIVERSE.get(a, {}).get("lb_ret", 40.0))
            for a in assets
        ], dtype=float)

        mu_raw = np.array([
            st.sidebar.slider(
                f"{a} Exp. Return (%)",
                -20.0,
                50.0,
                float(PSX_UNIVERSE.get(a, {}).get("mu", 23.0)),
                0.5
            )
            for a in assets
        ], dtype=float) / 100.0

        sig_base = np.array([
            st.sidebar.slider(
                f"{a} Volatility (%)",
                5.0,
                65.0,
                float(PSX_UNIVERSE.get(a, {}).get("sigma", 30.0)),
                0.5
            )
            for a in assets
        ], dtype=float) / 100.0

        corr_base = build_synthetic_corr(assets)
        cov_base = np.outer(sig_base, sig_base) * corr_base

# Bayes-Stein style return shrinkage toward equal-weighted group mean + fee/tax drag
if len(assets) > 1 and shrink_pct > 0.0:
    mu_base = (1.0 - shrink_pct) * mu_raw + shrink_pct * float(np.mean(mu_raw)) - fee_drag
else:
    mu_base = mu_raw - fee_drag


def apply_regime(mu_arr, cov_arr, rf_val, regime_name):
    mu_adj = mu_arr.copy()
    vol_mult = 1.0
    corr_stress = 0.0
    rf_adj = rf_val

    if regime_name == "Bull Rally (+20% Ret, -15% Vol)":
        mu_adj = mu_arr + 0.20
        vol_mult = 0.85
    elif regime_name == "Bear Correction (-25% Ret, +35% Vol)":
        mu_adj = mu_arr - 0.25
        vol_mult = 1.35
        corr_stress = 0.35
    elif regime_name == "High Rate / Tight Liquidity Shock":
        mu_adj = mu_arr - 0.08
        vol_mult = 1.20
        corr_stress = 0.20
        rf_adj = max(rf_val, 0.16)
    elif regime_name == "Custom Shock":
        mu_adj = mu_arr + custom_ret_shock
        vol_mult = custom_vol_mult

    sig_base_arr = np.sqrt(np.maximum(np.diag(cov_arr), 1e-12))
    denom = np.outer(sig_base_arr, sig_base_arr)
    corr_arr = np.where(denom > 1e-12, cov_arr / np.where(denom > 1e-12, denom, 1.0), 0.0)
    np.fill_diagonal(corr_arr, 1.0)
    if corr_stress > 0.0 and len(sig_base_arr) > 1:
        corr_arr = (1.0 - corr_stress) * corr_arr + corr_stress * np.ones_like(corr_arr)
        np.fill_diagonal(corr_arr, 1.0)

    sig_adj = sig_base_arr * vol_mult
    cov_adj = np.outer(sig_adj, sig_adj) * corr_arr
    return mu_adj, cov_adj, sig_adj, rf_adj


mu, cov, sigma, rf_eff = apply_regime(mu_base, cov_base, rf, active_scenario)
n_assets = len(assets)

def _sync_custom_inputs(weights):
    for idx, a in enumerate(assets):
        st.session_state[f"cw_{a}"] = round(float(weights[idx]) * 100.0, 2)


if "custom_w_arr" not in st.session_state or len(st.session_state["custom_w_arr"]) != n_assets:
    st.session_state["custom_w_arr"] = np.ones(n_assets) / n_assets
    _sync_custom_inputs(st.session_state["custom_w_arr"])

if n_assets > 1:
    st.sidebar.divider()
    st.sidebar.subheader("Your Own Mix Presets")
    p_col1, p_col2, p_col3 = st.sidebar.columns(3)
    if p_col1.button("Equal", width="stretch"):
        w_eq = np.ones(n_assets) / n_assets
        st.session_state["custom_w_arr"] = w_eq
        _sync_custom_inputs(w_eq)
    if p_col2.button("Defensive", width="stretch"):
        inv_vol = 1.0 / np.maximum(sigma, 1e-4)
        w_def = inv_vol / inv_vol.sum()
        st.session_state["custom_w_arr"] = w_def
        _sync_custom_inputs(w_def)
    if p_col3.button("Growth", width="stretch"):
        ret_tilt = np.maximum(mu - np.min(mu), 0.0) + 0.03
        w_grw = ret_tilt / ret_tilt.sum()
        st.session_state["custom_w_arr"] = w_grw
        _sync_custom_inputs(w_grw)

    with st.sidebar.expander("Edit Custom Weights (%)", expanded=False):
        raw_cw = []
        for idx, a in enumerate(assets):
            key = f"cw_{a}"
            if key not in st.session_state:
                st.session_state[key] = round(float(st.session_state["custom_w_arr"][idx]) * 100.0, 2)
            val = st.number_input(
                f"{a.replace('.KA', '')} (%)",
                min_value=0.0,
                max_value=100.0,
                step=1.0,
                key=key,
            )
            raw_cw.append(val)
        cw_arr = np.array(raw_cw, dtype=float)
        if cw_arr.sum() > 1e-9:
            w_custom = cw_arr / cw_arr.sum()
            st.session_state["custom_w_arr"] = w_custom
        else:
            w_custom = np.ones(n_assets) / n_assets
            st.warning("All weights were 0%; defaulted to equal weights.")
        st.caption("Weights automatically normalize to 100%.")
else:
    st.session_state["custom_w_arr"] = np.array([1.0])
    w_custom = np.array([1.0])


def stats(w, m_vec, c_mat, r_free):
    r = float(np.dot(w, m_vec))
    v = float(np.sqrt(max(float(np.dot(w.T, np.dot(c_mat, w))), 0.0)))
    sr = (r - r_free) / v if v > 1e-12 else 0.0
    return r, v, sr


def neff_constraint(n_a):
    # Diversification limit: sum(w^2) <= 1 / N_eff
    return {'type': 'ineq', 'fun': lambda w: 1.0 / min(min_neff, n_a) - np.sum(w ** 2)}


def _feasible_bounds(n_a, lo_w, hi_w):
    eff_min = min(lo_w, 1.0 / n_a)
    eff_cap = max(hi_w, 1.0 / n_a)
    bnds = tuple((eff_min, eff_cap) for _ in range(n_a))
    return eff_min, eff_cap, bnds


def _run_slsqp(obj_fn, bnds, cons, m_vec):
    n_a = len(m_vec)
    w_eq = np.ones(n_a) / n_a
    # Try equal-weight start and rank-tilted feasible starts so SLSQP avoids local stalls
    order = np.argsort(m_vec)
    tilt_hi = np.linspace(0.7, 1.3, n_a)[np.argsort(order)]
    tilt_hi = np.clip(tilt_hi / tilt_hi.sum(), bnds[0][0], bnds[0][1])
    tilt_hi = tilt_hi / tilt_hi.sum()

    best_res = None
    for x0 in (w_eq, tilt_hi):
        res = minimize(
            obj_fn, x0, method="SLSQP", bounds=bnds, constraints=cons,
            options={"maxiter": 500, "ftol": 1e-9}
        )
        if res.success and (best_res is None or res.fun < best_res.fun):
            best_res = res

    if best_res is not None:
        w_opt = np.clip(best_res.x, bnds[0][0], bnds[0][1])
        return w_opt / w_opt.sum(), True
    return w_eq, False


def solve_optimal_weights(m_vec, c_mat, r_free, cap):
    n_a = len(m_vec)
    if n_a == 1:
        w_one = np.array([1.0])
        return w_one, w_one, 0.0, 1.0, ((0.0, 1.0),), True, (float(m_vec[0]) <= r_free)

    eff_min, eff_cap, bnds = _feasible_bounds(n_a, min_w, cap)
    cons = (
        {'type': 'eq', 'fun': lambda w: np.sum(w) - 1.0},
        neff_constraint(n_a),
    )

    w_gmv, ok_gmv = _run_slsqp(
        lambda w: np.sqrt(max(float(np.dot(w.T, np.dot(c_mat, w))), 1e-16)),
        bnds, cons, m_vec
    )
    w_maxret, ok_maxret = _run_slsqp(
        lambda w: -float(np.dot(w, m_vec)),
        bnds, cons, m_vec
    )
    max_ret_feasible = float(np.dot(w_maxret, m_vec)) if ok_maxret else float(np.dot(w_gmv, m_vec))

    # Guard against Bear-Market Sharpe Inversion: when all feasible returns <= r_free,
    # maximizing a negative Sharpe rewards higher volatility; fall back to Minimum Risk (GMV).
    if max_ret_feasible <= r_free + 1e-9:
        return w_gmv, w_gmv, eff_min, eff_cap, bnds, ok_gmv, True

    w_msr, ok_msr = _run_slsqp(
        lambda w: -stats(w, m_vec, c_mat, r_free)[2],
        bnds, cons, m_vec
    )
    return w_gmv, w_msr, eff_min, eff_cap, bnds, (ok_gmv and ok_msr), False


def solve_target_return(m_vec, c_mat, target_ret, bnds):
    n_a = len(m_vec)
    if n_a == 1:
        return np.array([1.0]), True
    cons = (
        {'type': 'eq', 'fun': lambda w: np.sum(w) - 1.0},
        {'type': 'ineq', 'fun': lambda w, t=target_ret: np.dot(w, m_vec) - t},
        neff_constraint(n_a),
    )
    return _run_slsqp(
        lambda w: np.sqrt(max(float(np.dot(w.T, np.dot(c_mat, w))), 1e-16)),
        bnds, cons, m_vec
    )


def median_wealth(capital, r_ann, v_ann, t_yrs):
    mu_log = np.log1p(max(float(r_ann), -0.95))
    return capital * np.exp((mu_log - 0.5 * (float(v_ann) ** 2)) * t_yrs)


# ---------------- GOAL PLANNER HELPERS ----------------
def monthly_buy_plan(target_w, prices_arr, held_shares, budget, fee_rate):
    """Split this month's money across stocks in WHOLE shares.
    New money goes to the stocks furthest below their target weight first,
    so the portfolio moves toward the optimal mix without selling anything."""
    target_w = np.asarray(target_w, dtype=float)
    prices_arr = np.maximum(np.asarray(prices_arr, dtype=float), 1e-6)
    held_val = np.asarray(held_shares, dtype=float) * prices_arr
    total_after = float(held_val.sum()) + float(budget)
    gap = np.maximum(target_w * total_after - held_val, 0.0)
    if gap.sum() <= 1e-9:
        gap = target_w.copy()
    alloc = float(budget) * gap / gap.sum()
    unit_cost = prices_arr * (1.0 + fee_rate)
    shares = np.floor(alloc / unit_cost).astype(int)
    cash = float(budget) - float(np.sum(shares * unit_cost))
    # Spend leftover cash one share at a time on the most under-weight affordable stock
    for _ in range(5000):
        affordable = unit_cost <= cash + 1e-9
        if not affordable.any():
            break
        short = target_w * total_after - (held_val + shares * prices_arr)
        k = int(np.argmax(np.where(affordable, short, -np.inf)))
        shares[k] += 1
        cash -= float(unit_cost[k])
    return shares, max(cash, 0.0)


def goal_paths(start_val, monthly, r_ann, v_ann, months, n_paths=2000, seed=7):
    """Monte Carlo wealth paths: money is added at the start of each month,
    then grows by a random lognormal monthly return (same drift as median_wealth)."""
    mu_log = np.log1p(max(float(r_ann), -0.95))
    m_drift = (mu_log - 0.5 * float(v_ann) ** 2) / 12.0
    m_vol = float(v_ann) / np.sqrt(12.0)
    rng = np.random.default_rng(seed)
    shocks = rng.normal(m_drift, m_vol, size=(n_paths, months))
    vals = np.empty((n_paths, months + 1))
    vals[:, 0] = start_val
    for t in range(months):
        vals[:, t + 1] = (vals[:, t] + monthly) * np.exp(shocks[:, t])
    return vals


def fixed_rate_path(start_val, monthly, rate_ann, months):
    """Same deposits at a fixed yearly rate (bank, National Savings, gold, cash)."""
    g = (1.0 + float(rate_ann)) ** (1.0 / 12.0)
    vals = np.empty(months + 1)
    vals[0] = start_val
    for t in range(months):
        vals[t + 1] = (vals[t] + monthly) * g
    return vals


def required_monthly(target_nom, start_val, g_month, months):
    """Monthly saving needed so the median path hits the target (deposits at month start)."""
    grow = g_month ** months
    if abs(g_month - 1.0) < 1e-12:
        annuity = float(months)
    else:
        annuity = g_month * (grow - 1.0) / (g_month - 1.0)
    return max((target_nom - start_val * grow) / annuity, 0.0) if annuity > 0 else 0.0


w_min, w_sr, eff_min, eff_cap, bounds, opt_ok, neg_sharpe = solve_optimal_weights(mu, cov, rf_eff, max_w)
r_c, v_c, sr_c = stats(w_custom, mu, cov, rf_eff)
r_min, v_min, sr_min = stats(w_min, mu, cov, rf_eff)
r_sr, v_sr, sr_max = stats(w_sr, mu, cov, rf_eff)

if n_assets > 1 and (eff_cap > max_w + 1e-6 or eff_min < min_w - 1e-6):
    st.sidebar.warning(
        f"Constraint bounds adjusted to [{eff_min*100:.1f}%, {eff_cap*100:.1f}%] "
        f"so {n_assets} weights can sum to 100%."
    )
if not opt_ok:
    st.warning("SLSQP solver fell back to equal weights under strict constraints; try relaxing min/max bounds or N_eff.")
if neg_sharpe:
    st.warning(
        f"Negative Sharpe regime: all feasible portfolios earn <= {rf_eff*100:.1f}% (Risk-Free Rate). "
        "Max Sharpe switched to Safest Mix (Minimum Risk) instead of seeking higher volatility."
    )

palette = ["#10B981", "#38BDF8", "#F59E0B", "#A78BFA", "#F43F5E", "#2DD4BF", "#FB923C", "#60A5FA", "#C084FC", "#4ADE80"]
chart_bg = "#111827"
chart_font = "#F8FAFC"
grid_col = "#1E293B"

# ---------------- EXPORT REPORTS IN SIDEBAR ----------------
proj_end_sr = float(median_wealth(initial_capital, r_sr, v_sr, horizon_yrs))

st.sidebar.divider()
st.sidebar.subheader("📥 Save Your Reports")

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
    file_name="manzil_portfolio_weights.csv",
    mime="text/csv",
    width="stretch",
)

brief_lines = [
    "MANZIL (powered by AlphaFrontier Engine) — EXECUTIVE QUANT SUMMARY",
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
    file_name="manzil_executive_brief.txt",
    mime="text/plain",
    width="stretch",
)

# ---------------- MOVING STOCK TICKER ----------------
def render_ticker():
    show_change = has_history and len(prices) >= 2
    items = ""
    for i, a in enumerate(assets):
        sym = a.replace(".KA", "")
        price_txt = f"{latest_px[i]:,.2f}"
        if show_change:
            ch = float(prices[a].iloc[-1] / prices[a].iloc[-2] - 1.0) * 100.0
            cls = "tk-up" if ch >= 0 else "tk-down"
            arrow = "▲" if ch >= 0 else "▼"
            ch_txt = f'<span class="{cls}">{arrow} {abs(ch):.2f}%</span>'
        else:
            ch_txt = '<span class="tk-flat">offline</span>'
        items += f'<span class="tk-item"><b>{sym}</b> {price_txt} {ch_txt}</span>'
    # Same reading speed whatever the number of stocks: each stock gets a fixed number of seconds
    # on screen. The track is the list repeated (an even number of times, enough to fill a wide
    # screen) and slides by half its length, so the loop is seamless.
    n_items = max(len(assets), 1)
    reps = max(2, -(-16 // n_items))
    if reps % 2 != 0:
        reps += 1
    secs_per_item = 3.5
    loop_secs = secs_per_item * n_items * (reps // 2)
    track_html = items.replace('tk-item', 'item') * reps
    ticker_html = f"""
    <style>
        body {{ margin: 0; background: transparent; font-family: "Segoe UI", Arial, sans-serif; }}
        .wrap {{ overflow: hidden; white-space: nowrap; background: #111827;
                 border: 1px solid #1E293B; border-radius: 10px; padding: 12px 0; }}
        .track {{ display: inline-block; animation: slide {loop_secs:.0f}s linear infinite; }}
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
        <div class="kpi-title">Expected Median Money After {horizon_yrs} Years</div>
        <div class="kpi-value white-val">Rs. {proj_end_sr:,.0f}</div>
        <div class="kpi-sub">After volatility drag (from Rs. {initial_capital:,.0f})</div>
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
    "Choose a View",
    [
        "1. Summary & Money Split (Overview)",
        "2. Risk vs Profit Map (Efficient Frontier)",
        "3. Stock Performance & Co-Movement (Covariance)",
        "4. Market Crash & Boom Test (Stress Lab)",
        "5. Future Money Growth (Wealth Projection)",
        "6. Safety & Spread Check (Diversification)",
        "7. How the Math Works (Formulas)",
        "8. Goal Planner & Monthly Plan (New)"
    ],
    horizontal=True
)

if view == "1. Summary & Money Split (Overview)":
    st.markdown('<div class="sub-caption">Easy comparison of Your Own Mix, Safest Mix (Min Risk), and Best Profit-per-Risk (Max Sharpe) under your rules.</div>', unsafe_allow_html=True)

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
            title="How Much Money Goes in Each Stock (%)"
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
            title="Best Recommended Split — Max Sharpe (%)"
        )
        fig_donut.update_traces(textposition="inside", textinfo="percent+label")
        fig_donut.update_layout(
            height=390, showlegend=False, template="plotly_dark",
            paper_bgcolor=chart_bg, font=dict(color=chart_font)
        )
        st.plotly_chart(fig_donut, width="stretch")

    st.subheader("Quick Comparison & Investment Rules")
    summary_tbl = pd.DataFrame({
        "Portfolio": ["Custom Holdings", "Minimum Risk (GMV)", "Max Sharpe (Tangency)"],
        "Exp. Return (%)": [round(r_c * 100, 2), round(r_min * 100, 2), round(r_sr * 100, 2)],
        "Volatility (%)": [round(v_c * 100, 2), round(v_min * 100, 2), round(v_sr * 100, 2)],
        "Sharpe Ratio": [round(sr_c, 2), round(sr_min, 2), round(sr_max, 2)],
        "Budget Sum": ["100.0%", "100.0%", "100.0%"],
        "Max Cap": [f"{eff_cap*100:.0f}%", f"{eff_cap*100:.0f}%", f"{eff_cap*100:.0f}%"],
    })
    st.dataframe(summary_tbl, width="stretch", hide_index=True)

    st.subheader("Step-by-Step Buying Plan (Best Risk-Reward Mix)")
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
        file_name="manzil_investment_plan.csv",
        mime="text/csv",
    )

elif view == "2. Risk vs Profit Map (Efficient Frontier)":
    if n_assets < 2:
        st.warning("Select at least **2 stocks** in the sidebar to simulate feasible portfolios and plot the Efficient Frontier.")
    else:
        # Frontier runs from Minimum Risk up to the Maximum Return portfolio
        res_top = minimize(
            lambda w: -np.dot(w, mu),
            np.ones(n_assets) / n_assets, method="SLSQP", bounds=bounds,
            constraints=({'type': 'eq', 'fun': lambda w: np.sum(w) - 1.0},
                         neff_constraint(n_assets),),
            options={"maxiter": 500, "ftol": 1e-9}
        )
        r_top = float(np.dot(res_top.x, mu)) if res_top.success else max(r_min, r_sr)
        r_lo = r_min
        r_hi = max(r_top, r_lo + 0.005)

        ef_ctrl1, ef_ctrl2, ef_ctrl3 = st.columns([1.0, 1.0, 1.5])
        with ef_ctrl1:
            show_cal = st.checkbox("Display Capital Allocation Line (CAL)", value=True)
        with ef_ctrl2:
            allow_leverage = st.checkbox("Allow Borrowing / Leverage on CAL", value=False)
        with ef_ctrl3:
            lo_pct = round(r_lo * 100.0, 1)
            hi_pct = round(r_hi * 100.0, 1)
            if hi_pct > lo_pct + 0.1:
                def_tgt = float(np.clip(round(r_sr * 100.0, 1), lo_pct, hi_pct))
                target_ret_pct = st.slider(
                    "Target Expected Return (%)",
                    min_value=lo_pct, max_value=hi_pct, value=def_tgt, step=0.1,
                    help="Finds the lowest-risk feasible portfolio achieving at least this target return."
                )
            else:
                target_ret_pct = lo_pct
                st.caption(f"Target return fixed near {lo_pct:.1f}% under current constraints.")

        w_tgt, tgt_ok = solve_target_return(mu, cov, target_ret_pct / 100.0, bounds)
        r_t, v_t, sr_t = stats(w_tgt, mu, cov, rf_eff)

        rng = np.random.default_rng(42)
        neff_req = min(min_neff, float(n_assets))
        # Use higher Dirichlet concentration when min_neff is strict so feasible samples are found quickly
        alpha = 1.0 if neff_req <= 1.5 else max(1.5, neff_req * 1.4)
        mc_r, mc_v, mc_sr = [], [], []
        max_attempts = n_sim * 25
        attempts = 0
        while len(mc_r) < n_sim and attempts < max_attempts:
            batch = min(1500, max_attempts - attempts)
            attempts += batch
            cand = rng.dirichlet(np.full(n_assets, alpha), size=batch)
            for _ in range(12):
                cand = np.clip(cand, eff_min, eff_cap)
                cand = cand / cand.sum(axis=1, keepdims=True)
            in_bounds = np.all((cand >= eff_min - 1e-6) & (cand <= eff_cap + 1e-6), axis=1)
            neff_vals = 1.0 / np.sum(cand ** 2, axis=1)
            valid = cand[in_bounds & (neff_vals >= neff_req - 1e-5)]
            for w_rand in valid[: n_sim - len(mc_r)]:
                rr, vv, ss = stats(w_rand, mu, cov, rf_eff)
                mc_r.append(rr * 100.0)
                mc_v.append(vv * 100.0)
                mc_sr.append(ss)

        if len(mc_r) < n_sim:
            st.caption(
                f"Showing {len(mc_r):,} feasible Monte Carlo portfolios satisfying "
                f"weights in [{eff_min*100:.1f}%, {eff_cap*100:.1f}%] and N_eff >= {neff_req:.1f}."
            )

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
                np.ones(n_assets) / n_assets, method="SLSQP", bounds=bounds, constraints=cons_ef,
                options={"maxiter": 500, "ftol": 1e-9}
            )
            ef_v.append(res_ef.fun * 100.0 if res_ef.success else np.nan)

        fig_ef = go.Figure()
        if mc_r:
            fig_ef.add_trace(go.Scatter(
                x=mc_v, y=mc_r, mode="markers",
                name=f"Feasible Monte Carlo ({len(mc_r):,})",
                marker=dict(size=6, color=mc_sr, colorscale="Viridis", colorbar=dict(title="Sharpe"), opacity=0.6),
                hovertemplate="Risk: %{x:.2f}%<br>Return: %{y:.2f}%<br>Sharpe: %{marker.color:.2f}<extra></extra>"
            ))
        fig_ef.add_trace(go.Scatter(
            x=ef_v, y=targets * 100.0, mode="lines",
            name="Efficient Frontier", line=dict(color="#10B981", width=3)
        ))

        if show_cal and v_sr > 1e-6 and not neg_sharpe and sr_max > 0:
            cal_unlev_x = np.array([0.0, v_sr * 100.0])
            cal_unlev_y = rf_eff * 100.0 + sr_max * cal_unlev_x
            fig_ef.add_trace(go.Scatter(
                x=cal_unlev_x, y=cal_unlev_y, mode="lines",
                name="Capital Allocation Line (Cash + Stocks)",
                line=dict(color="#F59E0B", width=2.4)
            ))
            if allow_leverage:
                max_x = max(max(mc_v) if mc_v else 0.0, v_sr * 100.0 * 1.25, 1.0)
                if max_x > v_sr * 100.0:
                    cal_lev_x = np.array([v_sr * 100.0, max_x])
                    cal_lev_y = rf_eff * 100.0 + sr_max * cal_lev_x
                    fig_ef.add_trace(go.Scatter(
                        x=cal_lev_x, y=cal_lev_y, mode="lines",
                        name="CAL (Leveraged / Borrowed Cash)",
                        line=dict(color="#F59E0B", width=1.8, dash="dot")
                    ))

        markers = [
            ("Custom", v_c * 100, r_c * 100, "#F59E0B", "diamond"),
            ("Min Risk (GMV)", v_min * 100, r_min * 100, "#38BDF8", "circle"),
            ("Max Sharpe", v_sr * 100, r_sr * 100, "#10B981", "star"),
            ("Target Return", v_t * 100, r_t * 100, "#A78BFA", "triangle-up"),
        ]
        for lbl, xv, yv, col, sym in markers:
            fig_ef.add_trace(go.Scatter(
                x=[xv], y=[yv], mode="markers", name=lbl,
                marker=dict(size=14, color=col, symbol=sym, line=dict(color="#F8FAFC", width=1.2)),
                hovertemplate=f"<b>{lbl}</b><br>Risk: {xv:.2f}%<br>Return: {yv:.2f}%<extra></extra>"
            ))

        fig_ef.update_layout(
            title="Risk vs Profit Map (Efficient Frontier & Feasible Portfolios)",
            xaxis_title="Yearly Price Swings / Risk (%)",
            yaxis_title="Expected Yearly Profit (%)",
            height=470, template="plotly_dark",
            paper_bgcolor=chart_bg, plot_bgcolor=chart_bg,
            font=dict(color=chart_font),
            xaxis=dict(gridcolor=grid_col), yaxis=dict(gridcolor=grid_col)
        )
        st.plotly_chart(fig_ef, width="stretch")

        st.subheader(f"Custom Profit Goal Plan (Target ≥ {target_ret_pct:.1f}% / yr)")
        if not tgt_ok:
            st.warning("Target return could not be strictly satisfied under current constraints; showing closest fallback.")
        t1, t2, t3 = st.columns(3)
        t1.metric("Achieved Return", f"{r_t*100:.2f}%")
        t2.metric("Minimum Volatility", f"{v_t*100:.2f}%")
        t3.metric("Sharpe Ratio", f"{sr_t:.2f}")
        tgt_df = pd.DataFrame({
            "Asset": assets,
            "Target Portfolio Weight (%)": np.round(w_tgt * 100, 2),
            "Allocated Amount (PKR)": np.round(w_tgt * initial_capital, 0).astype(int),
        })
        st.dataframe(tgt_df, width="stretch", hide_index=True)

elif view == "3. Stock Performance & Co-Movement (Covariance)":
    st.subheader("Individual Stock Health & Price Co-Movement")
    asset_tbl = pd.DataFrame({
        "Asset": assets,
        "Latest Price (PKR)": np.round(latest_px, 2),
        "Lookback Return (%)": np.round(lookback_ret, 2),
        "Adj. Exp. Return (%)": np.round(mu * 100, 2),
        "Adj. Volatility (%)": np.round(sigma * 100, 2),
    })
    st.dataframe(asset_tbl, width="stretch", hide_index=True)

    chart_h = 380 if n_assets <= 10 else 540
    if n_assets > 12:
        st.caption("Many stocks selected: hover over a heatmap cell to see its correlation value.")
    c_hm, c_tr = st.columns(2)
    with c_hm:
        denom = np.outer(sigma, sigma)
        corr_mat = np.where(denom > 1e-12, cov / np.where(denom > 1e-12, denom, 1.0), 0.0)
        np.fill_diagonal(corr_mat, 1.0)
        short_names = [a.replace(".KA", "") for a in assets]
        fig_hm = px.imshow(
            np.round(corr_mat, 2), x=short_names, y=short_names, text_auto=(n_assets <= 12),
            color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
            title="Do These Stocks Move Together? (Correlation)"
        )
        fig_hm.update_layout(height=chart_h, template="plotly_dark", paper_bgcolor=chart_bg, font=dict(color=chart_font))
        st.plotly_chart(fig_hm, width="stretch")

    with c_tr:
        if has_history and len(prices) >= 2:
            norm_prices = (prices / prices.iloc[0]) * 100.0
            fig_pr = px.line(
                norm_prices,
                color_discrete_sequence=palette + px.colors.qualitative.Light24,
                title="Stock Growth Comparison Over Time (Start = 100)"
            )
            fig_pr.update_layout(
                height=chart_h, yaxis_title="Index (Base = 100)", template="plotly_dark",
                paper_bgcolor=chart_bg, plot_bgcolor=chart_bg, font=dict(color=chart_font),
                xaxis=dict(gridcolor=grid_col), yaxis=dict(gridcolor=grid_col)
            )
            st.plotly_chart(fig_pr, width="stretch")
        else:
            fig_vol = px.bar(
                x=assets, y=np.round(sigma * 100, 2),
                color_discrete_sequence=["#10B981"],
                title="How Bumpy Each Stock Is — Yearly Risk (%)",
                labels={"x": "Asset", "y": "Volatility (%)"}
            )
            fig_vol.update_layout(
                height=380, template="plotly_dark",
                paper_bgcolor=chart_bg, plot_bgcolor=chart_bg, font=dict(color=chart_font),
                xaxis=dict(gridcolor=grid_col), yaxis=dict(gridcolor=grid_col)
            )
            st.plotly_chart(fig_vol, width="stretch")

elif view == "4. Market Crash & Boom Test (Stress Lab)":
    st.subheader("How Your Current Mix Handles Good & Bad Markets (1-Year Stress Test)")
    st.caption(
        "Tests your **current baseline weights** (fixed without hindsight re-optimization) against sudden 1-year market shocks. "
        "Crisis scenarios also model correlation spikes toward +1 across stocks."
    )
    w_base_min, w_base_sr, _, _, _, _, _ = solve_optimal_weights(mu_base, cov_base, rf, max_w)

    scenarios_list = [
        "Baseline",
        "Bull Rally (+20% Ret, -15% Vol)",
        "Bear Correction (-25% Ret, +35% Vol)",
        "High Rate / Tight Liquidity Shock",
        "Custom Shock"
    ]
    rows = []
    cmp_rows = []
    for sc_name in scenarios_list:
        m_s, c_s, _, rf_s = apply_regime(mu_base, cov_base, rf, sc_name)
        r_s, v_s, sr_s = stats(w_base_sr, m_s, c_s, rf_s)
        val_1y_sr = initial_capital * (1.0 + r_s)
        rows.append({
            "Scenario": sc_name,
            "1Y Stressed Return (%)": round(r_s * 100, 2),
            "Stressed Volatility (%)": round(v_s * 100, 2),
            "Stressed Sharpe": round(sr_s, 2),
            "1Y Stressed Value (PKR)": int(round(val_1y_sr, 0)),
        })
        for pname, w_fixed in [("Custom", w_custom), ("Min Risk", w_base_min), ("Max Sharpe", w_base_sr)]:
            rp_s, _, _ = stats(w_fixed, m_s, c_s, rf_s)
            cmp_rows.append({
                "Scenario": sc_name,
                "Strategy": pname,
                "1Y Stressed Return (%)": round(rp_s * 100, 2),
            })

    stress_df = pd.DataFrame(rows)
    st.dataframe(stress_df, width="stretch", hide_index=True)

    st.download_button(
        label="Download Stress-Test Report (CSV)",
        data=stress_df.to_csv(index=False).encode("utf-8"),
        file_name="manzil_stress_test.csv",
        mime="text/csv",
    )

    cmp_stress_df = pd.DataFrame(cmp_rows)
    fig_sc = px.bar(
        cmp_stress_df, x="Scenario", y="1Y Stressed Return (%)", color="Strategy",
        barmode="group",
        color_discrete_map={"Custom": "#F59E0B", "Min Risk": "#38BDF8", "Max Sharpe": "#10B981"},
        title="1-Year Stressed Return Across Fixed Portfolios (%)"
    )
    fig_sc.update_layout(
        height=390, template="plotly_dark",
        paper_bgcolor=chart_bg, plot_bgcolor=chart_bg, font=dict(color=chart_font),
        xaxis=dict(gridcolor=grid_col), yaxis=dict(gridcolor=grid_col)
    )
    st.plotly_chart(fig_sc, width="stretch")

elif view == "5. Future Money Growth (Wealth Projection)":
    yrs = np.arange(0, horizon_yrs + 1)
    p_custom = median_wealth(initial_capital, r_c, v_c, yrs)
    p_min = median_wealth(initial_capital, r_min, v_min, yrs)
    p_sr_med = median_wealth(initial_capital, r_sr, v_sr, yrs)
    p_sr_mean = initial_capital * ((1.0 + r_sr) ** yrs)
    p_hi = p_sr_med * np.exp(v_sr * np.sqrt(yrs))
    p_lo = p_sr_med * np.exp(-v_sr * np.sqrt(yrs))

    fig_w = go.Figure()
    fig_w.add_trace(go.Scatter(
        x=np.concatenate([yrs, yrs[::-1]]),
        y=np.concatenate([p_hi, p_lo[::-1]]),
        fill="toself", fillcolor="rgba(16, 185, 129, 0.14)",
        line=dict(color="rgba(255,255,255,0)"),
        name="Max Sharpe ±1σ Band (centered on median)", hoverinfo="skip"
    ))
    fig_w.add_trace(go.Scatter(
        x=yrs, y=p_sr_med, mode="lines+markers",
        name=f"Max Sharpe Median (Rs. {p_sr_med[-1]:,.0f})", line=dict(color="#10B981", width=3)
    ))
    fig_w.add_trace(go.Scatter(
        x=yrs, y=p_min, mode="lines+markers",
        name=f"Min Risk Median (Rs. {p_min[-1]:,.0f})", line=dict(color="#38BDF8", width=2.5)
    ))
    fig_w.add_trace(go.Scatter(
        x=yrs, y=p_custom, mode="lines+markers",
        name=f"Custom Median (Rs. {p_custom[-1]:,.0f})", line=dict(color="#F59E0B", width=2.5, dash="dash")
    ))
    fig_w.update_layout(
        title=f"Expected Median Money Growth Over {horizon_yrs} Years (PKR)",
        xaxis_title="Years From Now", yaxis_title="Estimated Portfolio Value (PKR)",
        height=420, template="plotly_dark",
        paper_bgcolor=chart_bg, plot_bgcolor=chart_bg, font=dict(color=chart_font),
        xaxis=dict(gridcolor=grid_col), yaxis=dict(gridcolor=grid_col)
    )
    st.plotly_chart(fig_w, width="stretch")
    st.caption(
        "Median curves include **volatility drag** ($-\\frac{1}{2}\\sigma^2$), so the Max Sharpe line sits at the true center of its ±1σ uncertainty band."
    )

    w_tbl = pd.DataFrame({
        "Year": yrs,
        "Custom Median (PKR)": np.round(p_custom, 0).astype(int),
        "Min Risk Median (PKR)": np.round(p_min, 0).astype(int),
        "Max Sharpe Median (PKR)": np.round(p_sr_med, 0).astype(int),
        "Max Sharpe Mean No-Drag (PKR)": np.round(p_sr_mean, 0).astype(int),
        "Max Sharpe -1σ (PKR)": np.round(p_lo, 0).astype(int),
        "Max Sharpe +1σ (PKR)": np.round(p_hi, 0).astype(int),
    })
    st.dataframe(w_tbl, width="stretch", hide_index=True)

    st.download_button(
        label="Download Wealth Projection (CSV)",
        data=w_tbl.to_csv(index=False).encode("utf-8"),
        file_name="manzil_wealth_projection.csv",
        mime="text/csv",
    )

elif view == "6. Safety & Spread Check (Diversification)":
    st.subheader("How Well Spread Out & Steady Your Portfolio Is (Diversification)")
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
    rc = (w_sr * (cov @ w_sr) / total_var) if total_var > 1e-12 else np.zeros_like(w_sr)
    fig_rc = go.Figure()
    fig_rc.add_trace(go.Bar(x=assets, y=w_sr * 100, name="Weight (%)", marker_color="#38BDF8"))
    fig_rc.add_trace(go.Bar(x=assets, y=rc * 100, name="Share of risk (%)", marker_color="#F43F5E"))
    fig_rc.update_layout(
        title="Money Put In vs Risk Added by Each Stock (Max Sharpe)", barmode="group", height=380,
        template="plotly_dark", paper_bgcolor=chart_bg, plot_bgcolor=chart_bg,
        font=dict(color=chart_font), xaxis=dict(gridcolor=grid_col), yaxis=dict(gridcolor=grid_col)
    )
    st.plotly_chart(fig_rc, width="stretch")

    st.subheader("Actual Past Price Swings vs Model Estimate (Realized Volatility)")
    if has_history and len(prices) >= 3:
        hist_ret = prices.pct_change(fill_method=None).dropna()
        port_daily = pd.Series(hist_ret.to_numpy() @ w_sr, index=hist_ret.index)
        realized = float(port_daily.std() * np.sqrt(252) * 100)
        roll_vol = port_daily.rolling(30).std() * np.sqrt(252) * 100
        m1, m2 = st.columns(2)
        m1.metric("Realized volatility (yearly)", f"{realized:.2f}%")
        m2.metric("Model volatility (from covariance)", f"{v_sr * 100:.2f}%")
        if roll_vol.notna().any():
            fig_rv = go.Figure(go.Scatter(x=roll_vol.index, y=roll_vol, name="30-day rolling volatility",
                                          line=dict(color="#10B981", width=2)))
            fig_rv.update_layout(
                title="How Bumpy Prices Actually Were — 30-Day Rolling Risk (%)", height=380, template="plotly_dark",
                paper_bgcolor=chart_bg, plot_bgcolor=chart_bg, font=dict(color=chart_font),
                xaxis=dict(gridcolor=grid_col), yaxis=dict(gridcolor=grid_col)
            )
            st.plotly_chart(fig_rv, width="stretch")
        else:
            st.info("Need at least 31 trading days to plot the 30-day rolling volatility chart.")
    else:
        st.info("Realized volatility needs real price history. Run once in 'Live PSX Market (Yahoo Finance)' mode to save it.")

elif view == "7. How the Math Works (Formulas)":
    st.subheader("How the Math Works Behind the Scenes")

    st.markdown("**1. Daily price change & average yearly profit (Expected Return)**")
    st.latex(r"r_{i,t}=\frac{P_{i,t}}{P_{i,t-1}}-1,\qquad \mu_i = 252\cdot \overline{r_i}")

    st.markdown("**2. How stocks move together (Annualised Covariance Matrix)**")
    st.latex(r"\Sigma_{ij}=252\cdot \mathrm{Cov}(r_i,r_j)")

    st.markdown("**3. Overall portfolio profit (Portfolio Return)**")
    st.latex(r"\mu_p = w^{T}\mu=\sum_i w_i\mu_i")

    st.markdown("**4. Overall portfolio risk (Quadratic Form)**")
    st.latex(r"\sigma_p^2 = w^{T}\Sigma w=\sum_i\sum_j w_i w_j \Sigma_{ij},\qquad \sigma_p=\sqrt{w^{T}\Sigma w}")

    st.markdown("**5. Profit earned per unit of risk (Sharpe Ratio)**")
    st.latex(r"S=\frac{\mu_p-r_f}{\sigma_p}")

    st.markdown("**6. Finding the best mix under your rules (Constrained Optimisation — SLSQP)**")
    st.latex(r"\min_w\; w^{T}\Sigma w \quad\text{(Minimum Risk)}")
    st.latex(r"\max_w\; \frac{w^{T}\mu-r_f}{\sqrt{w^{T}\Sigma w}} \quad\text{(Maximum Sharpe)}")
    st.latex(r"\text{subject to}\quad \sum_i w_i=1,\quad l\le w_i\le u,\quad \sum_i w_i^2\le \frac{1}{N_{\min}}")

    st.markdown("**7. How well spread out your money is (Diversification Measures)**")
    st.latex(r"HHI=\sum_i w_i^2,\qquad N_{eff}=\frac{1}{HHI},\qquad DR=\frac{\sum_i w_i\sigma_i}{\sigma_p}")

    st.markdown("**8. Best risk-vs-profit curve & cash mix line (Efficient Frontier & CAL)**")
    st.latex(r"\min_w\; w^{T}\Sigma w \;\; \text{s.t.}\;\; w^{T}\mu = \mu_{target}")
    st.latex(r"E[R]=r_f+S_{max}\cdot\sigma")

    st.markdown("**9. Goal Planner: real return, goal in future rupees, and monthly saving needed**")
    st.latex(r"r_{real}=\frac{1+r_{nominal}}{1+\pi}-1 \qquad \text{(Fisher equation, } \pi = \text{inflation)}")
    st.latex(r"G_{T}=G_{0}\,(1+\pi)^{T} \qquad \text{(goal in today's rupees grown by inflation)}")
    st.latex(r"FV = S\,g^{n} + m\,g\,\frac{g^{n}-1}{g-1},\qquad g=e^{(\ln(1+\mu_p)-\frac{1}{2}\sigma_p^{2})/12}")
    st.latex(r"m_{required}=\frac{(G_T - S\,g^{n})(g-1)}{g\,(g^{n}-1)}")
    st.caption("S = money invested now, m = monthly saving, n = number of months, g = median monthly growth factor. "
               "The chance of reaching the goal comes from 2,000 Monte Carlo paths of lognormal monthly returns.")

    st.markdown("**Live check with your current Max Sharpe portfolio**")
    quad = float(w_sr @ cov @ w_sr)
    st.write(f"w^T Σ w = {quad:.6f}  →  σ_p = √{quad:.6f} = {np.sqrt(quad) * 100:.2f}%")
    st.write(f"w^T μ = {float(w_sr @ mu) * 100:.2f}%   |   Sharpe = {sr_max:.2f}")
    st.write(f"Sum of weights = {w_sr.sum() * 100:.1f}%   |   Effective no. of stocks = {1.0 / float(np.sum(w_sr ** 2)):.2f}")
    st.dataframe(pd.DataFrame(np.round(cov, 4), index=assets, columns=assets), width="stretch")
    st.caption("Table above: annualised covariance matrix Σ used in the quadratic form.")

elif view == "8. Goal Planner & Monthly Plan (New)":
    st.subheader("Goal Planner & Monthly Investment Plan")
    st.markdown(
        '<div class="sub-caption">Tell the app your goal and how much you save each month. '
        'It tells you exactly which shares to buy this month, whether you are beating inflation, '
        'how likely you are to reach the goal, and how PSX compares with a bank, National Savings or gold.</div>',
        unsafe_allow_html=True
    )

    # ---- Inputs ----
    g1, g2, g3 = st.columns(3)
    with g1:
        goal_name = st.text_input("Your goal", "House down payment")
        goal_amount = st.number_input("Goal amount in today's rupees (PKR)", min_value=10000, value=2000000, step=50000)
        goal_years = st.slider("Years to reach the goal", 1, 25, 5, 1)
    with g2:
        monthly_save = st.number_input("Monthly saving (PKR)", min_value=1000, value=15000, step=1000)
        start_cash = st.number_input("Lump sum to invest now (PKR)", min_value=0, value=0, step=10000)
        inflation = st.slider(
            "Expected inflation (% per year)", 0.0, 30.0, 8.0, 0.5,
            help="Set this to the latest CPI inflation figure before presenting."
        ) / 100.0
    with g3:
        plan_choice = st.selectbox(
            "Portfolio to follow",
            ["Max Sharpe (best return per risk)", "Min Risk (safest)", "Your Own Mix"]
        )
        buy_fee = st.slider(
            "Brokerage + charges per purchase (%)", 0.0, 1.0, 0.15, 0.05,
            help="Cost added on top of each share's price when buying."
        ) / 100.0

    with st.expander("Compare with other options (set these to today's rates before presenting)", expanded=False):
        a1, a2, a3 = st.columns(3)
        bank_rate = a1.number_input("Bank savings account (% / yr)", 0.0, 30.0, 9.0, 0.5) / 100.0
        nss_rate = a2.number_input("National Savings (% / yr)", 0.0, 30.0, 11.5, 0.5) / 100.0
        gold_rate = a3.number_input("Gold, expected (% / yr)", -20.0, 40.0, 12.0, 0.5) / 100.0
        st.caption("These are example rates only. Update them so the comparison is fair.")

    with st.expander("Shares you already hold (optional)", expanded=False):
        held = []
        h_cols = st.columns(min(4, n_assets))
        for idx, a in enumerate(assets):
            held.append(h_cols[idx % len(h_cols)].number_input(
                f"{a.replace('.KA', '')} shares", min_value=0, value=0, step=1, key=f"hold_{a}"
            ))
        held = np.array(held, dtype=float)

    if plan_choice.startswith("Max Sharpe"):
        w_plan, r_plan, v_plan = w_sr, r_sr, v_sr
    elif plan_choice.startswith("Min Risk"):
        w_plan, r_plan, v_plan = w_min, r_min, v_min
    else:
        w_plan, r_plan, v_plan = w_custom, r_c, v_c

    # ---- 1. This month's buying plan ----
    px_safe = np.where(latest_px > 0, latest_px, 1.0)
    budget_now = float(monthly_save + start_cash)
    shares_buy, cash_left = monthly_buy_plan(w_plan, px_safe, held, budget_now, buy_fee)
    cost_buy = shares_buy * px_safe * (1.0 + buy_fee)
    held_value = float(np.sum(held * px_safe))
    after_val = (held + shares_buy) * px_safe
    after_w = after_val / after_val.sum() if after_val.sum() > 0 else np.zeros(n_assets)

    st.markdown(f"#### 1. What to buy this month (Rs. {budget_now:,.0f})")
    buy_df = pd.DataFrame({
        "Asset": assets,
        "Price (PKR)": np.round(px_safe, 2),
        "Target Weight (%)": np.round(w_plan * 100, 1),
        "Shares to Buy": shares_buy.astype(int),
        "Cost incl. Charges (PKR)": np.round(cost_buy, 0).astype(int),
        "Weight After Buying (%)": np.round(after_w * 100, 1),
    })
    st.dataframe(buy_df, width="stretch", hide_index=True)
    b1, b2, b3 = st.columns(3)
    b1.metric("Invested this month", f"Rs. {float(cost_buy.sum()):,.0f}")
    b2.metric("Cash left over", f"Rs. {cash_left:,.0f}")
    b3.metric("Portfolio value after buying", f"Rs. {held_value + float(np.sum(shares_buy * px_safe)):,.0f}")
    st.caption(
        "Money goes to the stocks furthest below their target weight first, so you move toward the optimal mix "
        "every month without selling (and without paying tax on a sale). Leftover cash carries to next month."
    )
    st.download_button(
        label="Download This Month's Buy List (CSV)",
        data=buy_df.to_csv(index=False).encode("utf-8"),
        file_name="manzil_monthly_buy_list.csv",
        mime="text/csv",
    )

    # ---- 2. Goal check ----
    months = int(goal_years * 12)
    start_val = held_value + float(start_cash)
    target_nom = goal_amount * (1.0 + inflation) ** goal_years
    paths = goal_paths(start_val, monthly_save, r_plan, v_plan, months)
    deflator = (1.0 + inflation) ** (np.arange(months + 1) / 12.0)
    real_paths = paths / deflator
    final_nom = paths[:, -1]
    prob_goal = float(np.mean(final_nom >= target_nom))
    med_final_real = float(np.median(real_paths[:, -1]))
    g_med = float(np.exp((np.log1p(max(float(r_plan), -0.95)) - 0.5 * float(v_plan) ** 2) / 12.0))
    real_growth = (g_med ** 12) / (1.0 + inflation) - 1.0
    need_monthly = required_monthly(target_nom, start_val, g_med, months)
    total_saved = start_val + monthly_save * months

    st.markdown(f"#### 2. Will you reach '{goal_name}' in {goal_years} years?")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Chance of reaching the goal", f"{prob_goal * 100:.0f}%")
    m2.metric("Expected value (today's rupees)", f"Rs. {med_final_real:,.0f}")
    m3.metric("Real growth after inflation", f"{real_growth * 100:.1f}% / yr")
    m4.metric("Monthly saving needed (median case)", f"Rs. {need_monthly:,.0f}")

    if prob_goal >= 0.75:
        st.success(f"On track: in about {prob_goal * 100:.0f}% of 2,000 simulated markets you reach your goal.")
    elif prob_goal >= 0.40:
        st.warning(
            f"Possible but not safe: {prob_goal * 100:.0f}% chance. Saving about Rs. {need_monthly:,.0f} a month "
            "or giving yourself more years would make it likely."
        )
    else:
        st.error(
            f"Unlikely ({prob_goal * 100:.0f}% chance). You would need about Rs. {need_monthly:,.0f} a month, "
            "or a longer time frame."
        )
    st.caption(
        f"Goal of Rs. {goal_amount:,.0f} in today's money = Rs. {target_nom:,.0f} in {goal_years} years at "
        f"{inflation * 100:.1f}% inflation. You will put in Rs. {total_saved:,.0f} in total."
    )

    # ---- 3. Fan chart in today's rupees vs other options ----
    yrs_axis = np.arange(months + 1) / 12.0
    p10, p50, p90 = np.percentile(real_paths, [10, 50, 90], axis=0)
    alt_opts = [
        ("Bank savings", bank_rate, "#94A3B8", "dot"),
        ("National Savings", nss_rate, "#38BDF8", "dash"),
        ("Gold", gold_rate, "#F59E0B", "dashdot"),
        ("Cash at home (0%)", 0.0, "#F43F5E", "dot"),
    ]
    fig_goal = go.Figure()
    fig_goal.add_trace(go.Scatter(
        x=np.concatenate([yrs_axis, yrs_axis[::-1]]), y=np.concatenate([p90, p10[::-1]]),
        fill="toself", fillcolor="rgba(16, 185, 129, 0.14)", line=dict(color="rgba(255,255,255,0)"),
        name="PSX plan: 80% of outcomes", hoverinfo="skip"
    ))
    fig_goal.add_trace(go.Scatter(
        x=yrs_axis, y=p50, mode="lines", name="PSX plan (median)", line=dict(color="#10B981", width=3)
    ))
    alt_rows = []
    for lbl, rate, col, dash in alt_opts:
        alt_real = fixed_rate_path(start_val, monthly_save, rate, months) / deflator
        fig_goal.add_trace(go.Scatter(
            x=yrs_axis, y=alt_real, mode="lines", name=lbl, line=dict(color=col, width=2, dash=dash)
        ))
        alt_rows.append({
            "Option": lbl,
            "Value at Deadline (today's PKR)": int(round(float(alt_real[-1]), 0)),
            "Real Return after Inflation (% / yr)": round(((1.0 + rate) / (1.0 + inflation) - 1.0) * 100, 2),
            "Reaches Goal?": "Yes" if alt_real[-1] >= goal_amount else "No",
        })
    fig_goal.add_hline(
        y=goal_amount, line=dict(color="#F8FAFC", width=1.5, dash="dash"),
        annotation_text=f"Goal: Rs. {goal_amount:,.0f}", annotation_font_color="#F8FAFC"
    )
    fig_goal.update_layout(
        title="Your Money in Today's Rupees: PSX Plan vs Other Options",
        xaxis_title="Years From Now", yaxis_title="Value in Today's Rupees (PKR)",
        height=440, template="plotly_dark",
        paper_bgcolor=chart_bg, plot_bgcolor=chart_bg, font=dict(color=chart_font),
        xaxis=dict(gridcolor=grid_col), yaxis=dict(gridcolor=grid_col)
    )
    st.markdown("#### 3. PSX plan vs bank, National Savings, gold and cash")
    st.plotly_chart(fig_goal, width="stretch")

    cmp_goal_df = pd.DataFrame([{
        "Option": f"PSX plan ({plan_choice.split(' (')[0]}), median",
        "Value at Deadline (today's PKR)": int(round(med_final_real, 0)),
        "Real Return after Inflation (% / yr)": round(real_growth * 100, 2),
        "Reaches Goal?": f"{prob_goal * 100:.0f}% chance",
    }] + alt_rows)
    st.dataframe(cmp_goal_df, width="stretch", hide_index=True)
    st.caption(
        "All values are shown in today's rupees, so a line that falls means inflation is eating the savings. "
        "The green band shows the range in which 8 of 10 simulated outcomes fall; stocks can also end below it."
    )

st.divider()
st.caption(
    "Educational & decision-support model (Mathematical Analysis for Finance). "
    "Not licensed investment advice; real-world PSX trading involves brokerage fees, bid-ask spreads, "
    "CGT/dividend taxes, and liquidity limits (use the Fee & Tax Drag slider in the sidebar to test net returns)."
)
