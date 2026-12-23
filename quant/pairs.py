"""Pairs trading: Engle-Granger cointegration test and a z-score strategy."""
from __future__ import annotations

import numpy as np
import pandas as pd

# MacKinnon (2010) critical values for the Engle-Granger test, 2 variables, with constant.
EG_CRITICAL = {0.01: -3.90, 0.05: -3.34, 0.10: -3.04}


def hedge_ratio(y: pd.Series, x: pd.Series) -> tuple[float, float]:
    """OLS of y on x with a constant. Returns (alpha, beta)."""
    df = pd.concat([y, x], axis=1).dropna()
    X = np.column_stack([np.ones(len(df)), df.iloc[:, 1].to_numpy()])
    alpha, beta = np.linalg.lstsq(X, df.iloc[:, 0].to_numpy(), rcond=None)[0]
    return float(alpha), float(beta)


def adf_stat(series: pd.Series, lags: int = 1) -> float:
    """Augmented Dickey-Fuller t-statistic (no constant, for a regression residual)."""
    s = pd.Series(series).dropna().to_numpy()
    ds = np.diff(s)
    rows = len(ds) - lags
    y = ds[lags:]
    cols = [s[lags:-1]]
    for k in range(1, lags + 1):
        cols.append(ds[lags - k:-k])
    X = np.column_stack(cols)
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ coef
    sigma2 = resid @ resid / (rows - X.shape[1])
    se = np.sqrt(sigma2 * np.linalg.inv(X.T @ X)[0, 0])
    return float(coef[0] / se)


def engle_granger(y: pd.Series, x: pd.Series, lags: int = 1) -> dict:
    """Is y - beta*x stationary? Returns beta, the ADF stat and the verdict at 5%."""
    alpha, beta = hedge_ratio(y, x)
    spread = (y - alpha - beta * x).dropna()
    stat = adf_stat(spread, lags)
    return {"alpha": alpha, "beta": beta, "adf_stat": stat,
            "cointegrated_5pct": stat < EG_CRITICAL[0.05],
            "half_life_days": half_life(spread)}


def half_life(spread: pd.Series) -> float:
    """Days for a gap to halve, from an AR(1) fit of the spread's changes."""
    s = spread.dropna()
    lagged = s.shift(1).dropna()
    delta = s.diff().dropna()
    X = np.column_stack([np.ones(len(lagged)), lagged.to_numpy()])
    b = np.linalg.lstsq(X, delta.to_numpy(), rcond=None)[0][1]
    return float(-np.log(2) / b) if b < 0 else float("inf")


def zscore_positions(spread: pd.Series, window: int = 60, entry: float = 2.0,
                     exit: float = 0.5) -> pd.Series:
    """+1 = long the spread, -1 = short it, 0 = flat. Uses only past data and acts next day."""
    mean = spread.rolling(window).mean()
    sd = spread.rolling(window).std()
    z = (spread - mean) / sd
    pos = np.zeros(len(z))
    state = 0
    for i, zi in enumerate(z.to_numpy()):
        if np.isnan(zi):
            state = 0
        elif state == 0 and zi > entry:
            state = -1
        elif state == 0 and zi < -entry:
            state = 1
        elif state != 0 and abs(zi) < exit:
            state = 0
        pos[i] = state
    return pd.Series(pos, index=spread.index).shift(1).fillna(0)


def backtest_pair(y: pd.Series, x: pd.Series, beta: float, positions: pd.Series,
                  cost_rate: float = 0.0002) -> pd.Series:
    """Daily return of holding `positions` units of (y - beta*x), scaled by gross exposure."""
    ry, rx = y.pct_change(), x.pct_change()
    gross = 1 + abs(beta)
    pnl = positions * (ry - beta * rx) / gross
    cost = cost_rate * positions.diff().abs()  # both legs trade each time the position changes
    return (pnl - cost).fillna(0)
