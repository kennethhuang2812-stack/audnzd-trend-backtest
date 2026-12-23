import numpy as np
import pandas as pd
import pytest

from quant.var import (expected_shortfall, historical_var, kupiec_test, monte_carlo_var,
                       parametric_var, rolling_var_forecasts)


@pytest.fixture
def normal_returns():
    rng = np.random.default_rng(1)
    return pd.Series(rng.normal(0, 0.01, 20_000), index=pd.bdate_range("2000-01-01", periods=20_000))


def test_parametric_matches_textbook(normal_returns):
    # 99% one-day VaR of N(0, 1%) is about 2.33%
    assert parametric_var(normal_returns, 0.99) == pytest.approx(0.0233, abs=0.0005)


def test_methods_agree_on_normal_data(normal_returns):
    h = historical_var(normal_returns)
    p = parametric_var(normal_returns)
    mc, es, _ = monte_carlo_var(normal_returns, n_paths=50_000)
    assert h == pytest.approx(p, rel=0.05)
    assert mc == pytest.approx(p, rel=0.05)
    assert es > mc


def test_ten_day_var_scales_roughly_with_root_time(normal_returns):
    one = parametric_var(normal_returns, horizon=1)
    ten = parametric_var(normal_returns, horizon=10)
    assert ten / one == pytest.approx(np.sqrt(10), rel=0.05)


def test_es_beyond_var(normal_returns):
    assert expected_shortfall(normal_returns) > historical_var(normal_returns)


def test_kupiec_accepts_a_correct_model(normal_returns):
    f = rolling_var_forecasts(normal_returns, window=500, method="parametric")
    res = kupiec_test(normal_returns, f)
    assert res["p_value"] > 0.05


def test_kupiec_rejects_a_model_that_is_too_tight(normal_returns):
    f = pd.Series(0.01, index=normal_returns.index)  # far too small: breached ~16% of days
    assert kupiec_test(normal_returns, f)["p_value"] < 0.01


def test_bad_method():
    with pytest.raises(ValueError):
        monte_carlo_var(pd.Series([0.01, -0.01]), method="nope")
