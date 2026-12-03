# AlphaFrontier Engine — Portfolio Return and Risk Optimizer

An interactive **Mathematical Analysis for Finance** decision-intelligence dashboard built with Streamlit, NumPy, SciPy, Plotly, and Yahoo Finance for Pakistan Stock Exchange (PSX) equities.

## Mathematical Scope
- **Expected Returns ($\mu$) & Covariance Matrix ($\Sigma$):** Annualized from daily returns ($252$ trading days) or manual scenario inputs.
- **Quadratic Form for Portfolio Risk:** $\sigma_p^2 = w^T \Sigma w$, $\sigma_p = \sqrt{w^T \Sigma w}$.
- **Constrained Optimization (SLSQP):**
  - **Global Minimum Variance (GMV):** $\min_w \; w^T \Sigma w$
  - **Maximum Sharpe (Tangency):** $\max_w \; \frac{w^T \mu - r_f}{\sqrt{w^T \Sigma w}}$
  - **Target-Return Optimizer:** $\min_w \; w^T \Sigma w \quad \text{s.t.} \quad w^T \mu \ge \mu_{\text{target}}$
  - Subject to budget ($\sum w_i = 1$), weight bounds ($l \le w_i \le u$), and diversification floor ($\sum w_i^2 \le 1 / N_{\text{eff}}$).
- **Measurable Value & Diagnostics:** Sharpe ratio, Herfindahl–Hirschman Index (HHI), effective number of stocks ($N_{\text{eff}} = 1/\text{HHI}$), diversification ratio, risk-contribution decomposition, realized vs. model volatility, stress testing, and median wealth projections.
- **Quantitative Safeguards:**
  - **Bear-Market Sharpe Guard:** Falls back to Minimum Risk (GMV) if all feasible returns are below the risk-free rate, preventing negative-Sharpe volatility chasing.
  - **Bayes-Stein Return Shrinkage & Fee/Tax Drag:** Mitigates sample-mean error maximization and allows testing net-of-cost returns.
  - **No `ffill()` Distortion:** Uses genuine overlapping PSX trading days without injecting synthetic 0% returns on missing quotes.
  - **Sector-Aware Offline Correlations & Crisis Breakdown:** Models intra-sector vs. cross-sector correlations and crisis correlation spikes toward $+1$ during bear/liquidity shocks on fixed baseline portfolios.
  - **Volatility-Drag Wealth Alignment:** Centers the $\pm 1\sigma$ uncertainty band on the true geometric median growth path ($\ln(1+r) - \frac{1}{2}\sigma^2$).

## Setup & Run
```bash
pip install -r requirements.txt
python -m streamlit run app.py
```

## Included Modules
1. **Summary & Money Split (Overview):** Strategy comparison, optimal allocation chart, and PKR buying plan.
2. **Risk vs Profit Map (Efficient Frontier):** Constraint-synced Monte Carlo cloud, Efficient Frontier curve, Capital Allocation Line (CAL), and interactive Target-Return solver.
3. **Stock Performance & Co-Movement (Covariance):** Asset statistics, correlation heatmap, and normalized price history.
4. **Market Crash & Boom Test (Stress Lab):** Baseline, Bull, Bear, High-Rate, and Custom shock comparisons.
5. **Future Money Growth (Wealth Projection):** Multi-year compounding forecast with aligned $\pm 1\sigma$ log-normal confidence band.
6. **Safety & Spread Check (Diversification):** HHI, effective stocks, diversification ratio, risk share, and 30-day rolling realized volatility.
7. **How the Math Works (Formulas):** Full LaTeX derivations and live covariance matrix check.
