import numpy as np
import pandas as pd

from quant.pairs import backtest_pair, engle_granger, hedge_ratio, zscore_positions


def make_pair(cointegrated=True, n=1500, seed=3):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2015-01-01", periods=n)
    x = 100 + np.cumsum(rng.normal(0, 1, n))
    if cointegrated:
        noise = np.zeros(n)
        for i in range(1, n):  # mean-reverting spread
            noise[i] = 0.9 * noise[i - 1] + rng.normal(0, 1)
        y = 5 + 1.5 * x + noise
    else:
        y = 100 + np.cumsum(rng.normal(0, 1, n))
    return pd.Series(y, idx), pd.Series(x, idx)


def test_hedge_ratio_recovers_beta():
    y, x = make_pair()
    _, beta = hedge_ratio(y, x)
    assert abs(beta - 1.5) < 0.05


def test_engle_granger_tells_the_two_apart():
    assert engle_granger(*make_pair(True))["cointegrated_5pct"]
    assert not engle_granger(*make_pair(False))["cointegrated_5pct"]


def test_half_life_is_short_for_fast_reversion():
    res = engle_granger(*make_pair(True))
    assert 2 < res["half_life_days"] < 15


def test_positions_are_lagged_and_bounded():
    y, x = make_pair()
    a, b = hedge_ratio(y, x)
    pos = zscore_positions(y - a - b * x)
    assert set(pos.unique()) <= {-1.0, 0.0, 1.0}
    assert pos.iloc[0] == 0


def test_strategy_makes_money_on_a_true_pair_before_costs():
    y, x = make_pair()
    a, b = hedge_ratio(y, x)
    pos = zscore_positions(y - a - b * x)
    assert backtest_pair(y, x, b, pos, cost_rate=0).sum() > 0
