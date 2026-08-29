# -*- coding: utf-8 -*-
"""
Bayesian Portfolio Optimization with MCMC — Indian Equities (Nifty Top 10)
============================================================================
Idea: classical Markowitz portfolio optimization plugs in the *sample*
mean returns and covariance matrix as if they were the true parameters.
In reality both are estimated with error (especially the mean), which is
exactly what causes Markowitz portfolios to be unstable and concentrated
in a few names.

Bayesian portfolio optimization instead treats the mean return vector and
covariance matrix as random variables with a posterior distribution, and
uses MCMC (via PyMC's NUTS sampler) to draw samples from that posterior
because it has no closed-form solution once you add priors. For every
posterior draw we compute the optimal (max-Sharpe / tangency) portfolio,
then average the resulting weights across all draws. This "Bayesian
averaged" portfolio automatically shrinks noisy, uncertain parameter
estimates towards more conservative values instead of trusting a single
point estimate.

Baseline for comparison: the classical *plug-in* Markowitz max-Sharpe
portfolio, computed with the exact same optimization formula but using
the raw sample mean/covariance instead of the MCMC posterior. This is a
deliberately close, apples-to-apples baseline — both are tangency
portfolios; the only difference is whether parameter uncertainty is
accounted for. A naive equal-weight (1/N) portfolio is included as a
second, simpler benchmark.

Universe: top 10 NSE-listed companies by Nifty 50 index weight (as of
mid-2026): HDFC Bank, Reliance Industries, ICICI Bank, Infosys, Bharti
Airtel, TCS, ITC, State Bank of India, Larsen & Toubro, Kotak Mahindra
Bank. Re-check current index weights before reusing this list, since
Nifty 50 constituents/weights are rebalanced periodically.

Data source: Yahoo Finance via the `yfinance` package (needs internet
access — this will NOT run in a network-sandboxed environment).
"""

import numpy as np
import pandas as pd
import yfinance as yf
import pymc as pm
import matplotlib.pyplot as plt

RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

# ============================================================
# 1) Universe & data download
# ============================================================
TICKERS = [
    'HDFCBANK.NS', 'RELIANCE.NS', 'ICICIBANK.NS', 'INFY.NS', 'BHARTIARTL.NS',
    'TCS.NS', 'ITC.NS', 'SBIN.NS', 'LT.NS', 'KOTAKBANK.NS'
]

prices = yf.download(TICKERS, period='5y', auto_adjust=True)['Close'].dropna()
print(f"Downloaded {prices.shape[0]} trading days for {prices.shape[1]} stocks: "
      f"{prices.index[0].date()} to {prices.index[-1].date()}")

returns = np.log(prices / prices.shift(1)).dropna()

# ============================================================
# 2) Train / test split (chronological — last 1 year held out)
# ============================================================
test_days = 252
train_returns = returns.iloc[:-test_days]
test_returns = returns.iloc[-test_days:]
print(f"Train: {train_returns.index[0].date()} to {train_returns.index[-1].date()} "
      f"({len(train_returns)} days)")
print(f"Test:  {test_returns.index[0].date()} to {test_returns.index[-1].date()} "
      f"({len(test_returns)} days)")

# India 10Y G-Sec yield as the risk-free rate proxy (annual -> daily).
# Update this to the current yield when you re-run the notebook.
RF_ANNUAL = 0.07
rf_daily = RF_ANNUAL / 252

# ============================================================
# 3) Baseline: classical (plug-in) Markowitz max-Sharpe portfolio
#    w ∝ Σ⁻¹ (μ - rf), using the raw sample mean & covariance
# ============================================================
def tangency_weights(mu_vec, cov_mat, rf):
    inv_cov = np.linalg.inv(cov_mat)
    w = inv_cov @ (mu_vec - rf)
    return w / w.sum()

mu_sample = train_returns.mean().values
cov_sample = train_returns.cov().values
w_classical = tangency_weights(mu_sample, cov_sample, rf_daily)

print("\nClassical Markowitz weights:")
print(pd.Series(w_classical, index=returns.columns).round(3))

# ============================================================
# 4) Bayesian model: sample the posterior of (mu, Sigma) via MCMC
#    - mu: weakly-informative Normal prior per asset
#    - Sigma: LKJ prior on the correlation matrix + Exponential priors
#      on volatilities (standard weakly-informative choice for covariance
#      matrices, avoids the instability of a flat/improper prior)
#    NUTS is the MCMC algorithm PyMC uses by default for continuous models.
# ============================================================
n_assets = train_returns.shape[1]

with pm.Model() as bayes_model:
    mu = pm.Normal('mu', mu=0, sigma=0.01, shape=n_assets)
    chol, corr, sigmas = pm.LKJCholeskyCov(
        'chol', n=n_assets, eta=2.0, sd_dist=pm.Exponential.dist(50.0), compute_corr=True
    )
    cov = pm.Deterministic('cov', chol.dot(chol.T))
    pm.MvNormal('obs', mu=mu, chol=chol, observed=train_returns.values)

    # NOTE: this is the slow step. ~1000+1000 draws over 10 assets typically
    # takes a few minutes on a laptop CPU. Reduce draws/tune for a quicker,
    # noisier run while testing.
    trace = pm.sample(draws=1000, tune=1000, chains=2, cores=2,
                       target_accept=0.9, random_seed=RANDOM_SEED, progressbar=True)

# ============================================================
# 5) Average the optimal portfolio over the posterior
#    For every MCMC draw of (mu, Sigma) compute the tangency portfolio,
#    then average the weights across all draws. This is what "integrating
#    over parameter uncertainty" means in practice.
# ============================================================
mu_draws = trace.posterior['mu'].values.reshape(-1, n_assets)
cov_draws = trace.posterior['cov'].values.reshape(-1, n_assets, n_assets)

weight_draws = np.array([
    tangency_weights(mu_draws[i], cov_draws[i], rf_daily)
    for i in range(mu_draws.shape[0])
])
w_bayes = weight_draws.mean(axis=0)
w_bayes_std = weight_draws.std(axis=0)  # posterior uncertainty on each weight

print("\nBayesian (MCMC-averaged) weights, with posterior std. dev.:")
print(pd.DataFrame({'weight': w_bayes, 'std': w_bayes_std}, index=returns.columns).round(3))

# ============================================================
# 6) Equal-weight benchmark
# ============================================================
w_ew = np.full(n_assets, 1 / n_assets)

# ============================================================
# 7) Out-of-sample backtest
# ============================================================
def performance_metrics(port_returns, rf=RF_ANNUAL, freq=252):
    ann_return = port_returns.mean() * freq
    ann_vol = port_returns.std() * np.sqrt(freq)
    sharpe = (ann_return - rf) / ann_vol
    cum = (1 + port_returns).cumprod()
    max_dd = ((cum - cum.cummax()) / cum.cummax()).min()
    return pd.Series({'Annual Return': ann_return, 'Annual Volatility': ann_vol,
                       'Sharpe Ratio': sharpe, 'Max Drawdown': max_dd})

port_returns = {
    'Classical Markowitz': test_returns.values @ w_classical,
    'Bayesian MCMC': test_returns.values @ w_bayes,
    'Equal Weight': test_returns.values @ w_ew,
}
port_returns = {k: pd.Series(v, index=test_returns.index) for k, v in port_returns.items()}

metrics = pd.DataFrame({k: performance_metrics(v) for k, v in port_returns.items()})
print("\nOut-of-sample performance comparison (test set):")
print(metrics.round(4))

# ============================================================
# 8) Plot cumulative returns
# ============================================================
plt.figure(figsize=(12, 6))
for name, ret in port_returns.items():
    plt.plot((1 + ret).cumprod(), label=name)
plt.title('Out-of-Sample Cumulative Returns: Bayesian MCMC vs Classical Markowitz')
plt.xlabel('Date')
plt.ylabel('Cumulative Return (growth of ₹1)')
plt.legend()
plt.show()
