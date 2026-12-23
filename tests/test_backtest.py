import numpy as np
import pandas as pd
import pytest

from quant.backtest import carry_returns, ma_position, perf_stats, run_backtest


def prices(values, start="2024-01-01"):
    return pd.Series(values, index=pd.bdate_range(start, periods=len(values)), dtype=float)


def test_position_acts_next_day_no_lookahead():
    px = prices([1, 1, 1, 2, 3, 4, 5])
    pos = ma_position(px, 1, 3)
    raw = (px.rolling(1).mean() > px.rolling(3).mean()).astype(float)
    # the position on day t equals the signal from day t-1
    assert pos.iloc[4] == raw.iloc[3]
    assert np.isnan(pos.iloc[0])


def test_fast_must_be_shorter():
    with pytest.raises(ValueError):
        ma_position(prices([1, 2, 3]), 5, 3)


def test_carry_accrues_over_weekends():
    idx = pd.DatetimeIndex(["2024-01-05", "2024-01-08"])  # Friday, Monday
    gap = pd.Series([3.65], index=pd.DatetimeIndex(["2024-01-01"]))
    c = carry_returns(idx, gap)
    assert c.iloc[1] == pytest.approx(0.0365 * 3 / 365)


def test_costs_charged_only_on_switches():
    px = prices([1] * 5 + list(np.linspace(1, 2, 10)))
    bt = run_backtest(px, 2, 4, cost_rate=0.001)
    switches = bt["position"].diff().abs().fillna(0).sum()
    assert bt["cost"].sum() == pytest.approx(0.001 * switches)


def test_flat_market_with_carry_earns_carry_when_long():
    px = prices(np.linspace(1, 1.5, 300))  # steady uptrend, always long after warm-up
    gap = pd.Series([2.0], index=pd.DatetimeIndex(["2020-01-01"]))
    with_carry = run_backtest(px, 5, 20, rate_diff_pct=gap)["strategy"].sum()
    without = run_backtest(px, 5, 20)["strategy"].sum()
    assert with_carry > without


def test_perf_stats_keys():
    d = pd.Series(np.random.default_rng(0).normal(0, 0.01, 500),
                  index=pd.bdate_range("2020-01-01", periods=500))
    s = perf_stats(d)
    assert set(s.index) == {"CAGR", "Volatility", "Sharpe", "Max drawdown"}
    assert s["Max drawdown"] <= 0
