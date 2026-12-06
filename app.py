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
    <p>Simple Portfolio Planner • Risk vs Profit Optimizer (Markowitz SLSQP) • Market Stress Check</p>
    <span class="emerald-badge">PSX PORTFOLIO PLANNER</span>
    <span class="cyan-badge">MATHEMATICAL ANALYSIS FOR FINANCE</span>
</div>
""", unsafe_allow_html=True)

# Reference PSX universe with sector tags for multi-select & offline fallback parameters
PSX_UNIVERSE = {
    "OGDC.KA":  {"price": 165.0, "lb_ret": 48.0, "mu": 24.0, "sigma": 32.0, "sector": "Energy"},
    "MEBL.KA":  {"price": 240.0, "lb_ret": 62.0, "mu": 28.0, "sigma": 26.0, "sector": "Banking"},
    "SYS.KA":   {"price": 480.0, "lb_ret": 35.0, "mu": 22.0, "sigma": 29.0, "sector": "Tech"},
    "LUCK.KA":  {"price": 890.0, "lb_ret": 42.0, "mu": 21.0, "sigma": 30.0, "sector": "Cement"},
    "FFC.KA":   {"price": 210.0, "lb_ret": 55.0, "mu": 25.0, "sigma": 22.0, "sector": "Fertilizer"},
    "MCB.KA":   {"price": 265.0, "lb_ret": 46.0, "mu": 23.5, "sigma": 25.0, "sector": "Banking"},
    "HUBC.KA":  {"price": 145.0, "lb_ret": 51.0, "mu": 24.5, "sigma": 28.0, "sector": "Energy"},
    "PSO.KA":   {"price": 285.0, "lb_ret": 40.0, "mu": 23.0, "sigma": 34.0, "sector": "Energy"},
    "ENGRO.KA": {"price": 330.0, "lb_ret": 44.0, "mu": 22.5, "sigma": 24.0, "sector": "Fertilizer"},
    "TRG.KA":   {"price": 68.0,  "lb_ret": 25.0, "mu": 20.0, "sigma": 42.0, "sector": "Tech"},
}

# ---------------- SIDEBAR CONTROLS ----------------
st.sidebar.header("Portfolio Settings")

data_source = st.sidebar.radio(
    "Data Source",
    ["Live PSX Market (Yahoo Finance)", "PSX Manual / Offline Backup"],
    help="Select 1, 2, or more PSX stocks below. Use .KA suffix for extra custom tickers."
)

st.sidebar.divider()
st.sidebar.subheader("Pick Your Stocks (PSX)")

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


if data_source == "Live PSX Market (Yahoo Finance)":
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

    assets = list(prices.columns)
    latest_px = prices.iloc[-1].values.astype(float)
    lookback_ret = (prices.iloc[-1].values / prices.iloc[0].values - 1.0) * 100.0
    st.sidebar.caption(
        f"Live overlap: {len(prices)} common trading days "
        f"({prices.index[0].strftime('%Y-%m-%d')} → {prices.index[-1].strftime('%Y-%m-%d')})"
    )

    if len(prices) >= 2 and len(assets) >= 2:
        daily_ret = prices.pct_change(fill_method=None).dropna()
        mu_raw = daily_ret.mean().values * 252.0
        cov_base = daily_ret.cov().values * 252.0
    else:
        # Single-asset live series fallback
        daily_ret = prices.pct_change(fill_method=None).dropna()
        ann_ret = float(daily_ret[assets[0]].mean() * 252.0) if len(daily_ret) > 0 else (PSX_UNIVERSE.get(assets[0], {}).get("mu", 22.0) / 100.0)
        ann_vol = float(daily_ret[assets[0]].std() * np.sqrt(252.0)) if len(daily_ret) > 1 else (PSX_UNIVERSE.get(assets[0], {}).get("sigma", 28.0) / 100.0)
        mu_raw = np.array([ann_ret], dtype=float)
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

    mu_raw = np.array([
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
    reps = max(6, 16 // max(len(assets), 1))
    if reps % 2 != 0:
        reps += 1
    track_html = items.replace('tk-item', 'item') * reps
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
        "7. How the Math Works (Formulas)"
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
        file_name="alphafrontier_investment_plan.csv",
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

    c_hm, c_tr = st.columns(2)
    with c_hm:
        denom = np.outer(sigma, sigma)
        corr_mat = np.where(denom > 1e-12, cov / np.where(denom > 1e-12, denom, 1.0), 0.0)
        np.fill_diagonal(corr_mat, 1.0)
        fig_hm = px.imshow(
            np.round(corr_mat, 2), x=assets, y=assets, text_auto=True,
            color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
            title="Do These Stocks Move Together? (Correlation)"
        )
        fig_hm.update_layout(height=380, template="plotly_dark", paper_bgcolor=chart_bg, font=dict(color=chart_font))
        st.plotly_chart(fig_hm, width="stretch")

    with c_tr:
        if data_source == "Live PSX Market (Yahoo Finance)" and len(prices) >= 2:
            norm_prices = (prices / prices.iloc[0]) * 100.0
            fig_pr = px.line(
                norm_prices,
                color_discrete_sequence=palette,
                title="Stock Growth Comparison Over Time (Start = 100)"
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
        file_name="alphafrontier_stress_test.csv",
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
        file_name="alphafrontier_wealth_projection.csv",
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
    if data_source == "Live PSX Market (Yahoo Finance)" and len(prices) >= 3:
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
        st.info("Realized volatility needs real price history. Select 'Live PSX Market (Yahoo Finance)' in the sidebar.")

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

    st.markdown("**Live check with your current Max Sharpe portfolio**")
    quad = float(w_sr @ cov @ w_sr)
    st.write(f"w^T Σ w = {quad:.6f}  →  σ_p = √{quad:.6f} = {np.sqrt(quad) * 100:.2f}%")
    st.write(f"w^T μ = {float(w_sr @ mu) * 100:.2f}%   |   Sharpe = {sr_max:.2f}")
    st.write(f"Sum of weights = {w_sr.sum() * 100:.1f}%   |   Effective no. of stocks = {1.0 / float(np.sum(w_sr ** 2)):.2f}")
    st.dataframe(pd.DataFrame(np.round(cov, 4), index=assets, columns=assets), width="stretch")
    st.caption("Table above: annualised covariance matrix Σ used in the quadratic form.")

st.divider()
st.caption(
    "Educational & decision-support model (Mathematical Analysis for Finance). "
    "Not licensed investment advice; real-world PSX trading involves brokerage fees, bid-ask spreads, "
    "CGT/dividend taxes, and liquidity limits (use the Fee & Tax Drag slider in the sidebar to test net returns)."
)
