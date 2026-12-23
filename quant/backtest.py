"""Moving-average trend rule, with trading costs and optional interest carry."""
from __future__ import annotations

import numpy as np
import pandas as pd

TRADING_DAYS = 252


def ma_position(px: pd.Series, fast: int, slow: int) -> pd.Series:
    """1 when the fast average is above the slow one, else 0, acted on the NEXT day."""
    if fast >= slow:
        raise ValueError("fast window must be shorter than slow window")
    signal = (px.rolling(fast).mean() > px.rolling(slow).mean()).astype(float)
    signal[px.rolling(slow).mean().isna()] = np.nan
    return signal.shift(1)


def carry_returns(index: pd.DatetimeIndex, rate_diff_pct: pd.Series) -> pd.Series:
    """Daily carry earned by holding the position, from an annual rate gap in percent.

    rate_diff_pct is a step series (e.g. AUD cash rate minus NZD OCR) indexed by the
    date each level took effect. Interest accrues per calendar day, so a Monday return
    includes the weekend.
    """
    gap = rate_diff_pct.sort_index().reindex(index.union(rate_diff_pct.index)).ffill()
    gap = gap.reindex(index)
    days = pd.Series(index, index=index).diff().dt.days.fillna(0)
    # interest earned over the gap since the previous close, at the previous day's rate
    return gap.shift(1).fillna(0) / 100.0 * days / 365.0


def run_backtest(
    px: pd.Series,
    fast: int,
    slow: int,
    cost_rate: float = 0.0002,
    rate_diff_pct: pd.Series | None = None,
) -> pd.DataFrame:
    """Daily returns of the long-or-cash rule. Columns: position, price, carry, cost, strategy."""
    pos = ma_position(px, fast, slow)
    price_ret = px.pct_change()
    carry = carry_returns(px.index, rate_diff_pct) if rate_diff_pct is not None else 0.0 * price_ret
    cost = cost_rate * pos.diff().abs()
    out = pd.DataFrame({
        "position": pos,
        "price": (pos * price_ret),
        "carry": (pos * carry),
        "cost": cost,
    }).fillna(0.0)
    out["strategy"] = out["price"] + out["carry"] - out["cost"]
    return out


def perf_stats(daily: pd.Series) -> pd.Series:
    """CAGR, volatility, Sharpe (rf = 0) and max drawdown from daily returns."""
    daily = daily.dropna()
    equity = (1 + daily).cumprod()
    years = (daily.index[-1] - daily.index[0]).days / 365.25
    vol = daily.std() * np.sqrt(TRADING_DAYS)
    return pd.Series({
        "CAGR": equity.iloc[-1] ** (1 / years) - 1 if years > 0 else np.nan,
        "Volatility": vol,
        "Sharpe": daily.mean() * TRADING_DAYS / vol if vol > 0 else np.nan,
        "Max drawdown": (equity / equity.cummax() - 1).min(),
    })
