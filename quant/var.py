"""Value at Risk three ways, Expected Shortfall, and a Kupiec backtest.

All losses are returned as positive fractions of portfolio value, e.g. 0.021 = 2.1%.
"""
from __future__ import annotations

import math
from statistics import NormalDist

import numpy as np
import pandas as pd


def historical_var(returns: pd.Series, level: float = 0.99) -> float:
    """Loss not exceeded on `level` of past days."""
    return float(-np.quantile(returns.dropna(), 1 - level))


def parametric_var(returns: pd.Series, level: float = 0.99, horizon: int = 1) -> float:
    """Normal (variance-covariance) VaR, scaled by the square root of time."""
    r = returns.dropna()
    z = NormalDist().inv_cdf(1 - level)
    return float(-(r.mean() * horizon + z * r.std() * math.sqrt(horizon)))


def monte_carlo_var(
    returns: pd.Series,
    level: float = 0.99,
    horizon: int = 1,
    n_paths: int = 20_000,
    method: str = "bootstrap",
    seed: int | None = 42,
) -> tuple[float, float, np.ndarray]:
    """Simulate `horizon`-day portfolio returns and read VaR and ES off the simulated losses.

    method="bootstrap" resamples real past days (keeps fat tails);
    method="normal" draws from a normal with the same mean and volatility.
    Returns (VaR, ES, simulated horizon returns).
    """
    r = returns.dropna().to_numpy()
    rng = np.random.default_rng(seed)
    if method == "bootstrap":
        draws = rng.choice(r, size=(n_paths, horizon), replace=True)
    elif method == "normal":
        draws = rng.normal(r.mean(), r.std(ddof=1), size=(n_paths, horizon))
    else:
        raise ValueError("method must be 'bootstrap' or 'normal'")
    sims = np.prod(1 + draws, axis=1) - 1
    var = float(-np.quantile(sims, 1 - level))
    tail = sims[sims <= -var]
    es = float(-tail.mean()) if tail.size else var
    return var, es, sims


def expected_shortfall(returns: pd.Series, level: float = 0.99) -> float:
    """Average loss on the days worse than historical VaR."""
    r = returns.dropna()
    var = historical_var(r, level)
    return float(-r[r <= -var].mean())


def kupiec_test(returns: pd.Series, var_forecasts: pd.Series, level: float = 0.99) -> dict:
    """Proportion-of-failures test: are VaR breaches as rare as the model promised?

    var_forecasts must be positive losses forecast for each day *before* it happened.
    A p-value under 0.05 means the model breaches too often or too rarely.
    """
    df = pd.concat({"r": returns, "var": var_forecasts}, axis=1).dropna()
    n = len(df)
    x = int((df["r"] < -df["var"]).sum())
    p = 1 - level
    phat = x / n if n else 0.0

    def ll(prob: float) -> float:
        if prob in (0.0, 1.0):
            return 0.0 if (prob == 0.0 and x == 0) or (prob == 1.0 and x == n) else -math.inf
        return (n - x) * math.log(1 - prob) + x * math.log(prob)

    lr = -2 * (ll(p) - ll(phat))
    p_value = math.erfc(math.sqrt(max(lr, 0.0) / 2))  # chi-square with 1 df
    return {"days": n, "breaches": x, "expected": n * p, "breach_rate": phat,
            "lr_stat": lr, "p_value": p_value}


def rolling_var_forecasts(returns: pd.Series, window: int = 500, level: float = 0.99,
                          method: str = "historical") -> pd.Series:
    """Each day's VaR using only the previous `window` days (no look-ahead)."""
    r = returns.dropna()
    if method == "historical":
        f = r.rolling(window).quantile(1 - level)
        return (-f).shift(1)
    if method == "parametric":
        z = NormalDist().inv_cdf(1 - level)
        f = r.rolling(window).mean() + z * r.rolling(window).std()
        return (-f).shift(1)
    raise ValueError("method must be 'historical' or 'parametric'")
