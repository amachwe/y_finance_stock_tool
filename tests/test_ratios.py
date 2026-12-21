"""Offline tests for analysis/ratios.py (network calls are mocked with sample data).

Run from the y_finance_stock_tool directory:
    python -m pytest tests -q
"""

import math
import os
import sys

import numpy as np
import pandas as pd
import pytest

_HERE = os.path.dirname(__file__)
_ROOT = os.path.join(_HERE, "..")
for _p in (_ROOT, os.path.join(_ROOT, "analysis"), os.path.join(_ROOT, "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import ratios  # noqa: E402


def _sample_frame(n=420, seed=7):
    """Daily OHLCV with a known mean/vol shift: rows 0-199 calm, 210-419 higher mean."""
    rng = np.random.default_rng(seed)
    rets = np.concatenate([
        rng.normal(0.0005, 0.010, 200),   # rows 0..199
        rng.normal(0.0000, 0.010, 10),    # rows 200..209 (gap)
        rng.normal(0.0020, 0.020, 210),   # rows 210..419
    ])
    close = 100.0 * np.cumprod(1.0 + rets)
    idx = pd.bdate_range("2020-01-01", periods=n, tz="America/New_York")
    return pd.DataFrame({
        "Open": close * 0.995, "High": close * 1.01, "Low": close * 0.99,
        "Close": close, "Volume": np.linspace(1e6, 2e6, n),
    }, index=idx)


def _fake_history(ticker, adjusted):
    if ticker == "BAD":
        return pd.DataFrame()
    return _sample_frame()


@pytest.fixture(autouse=True)
def _mock(monkeypatch):
    # ratios calls stock.yfinance_stock_dataframes -> stock._fetch_history.
    monkeypatch.setattr(ratios.stock, "_fetch_history", _fake_history)


# --- build_daily ---

def test_build_daily_keys_and_lengths():
    df = _sample_frame()
    ind = ratios.build_daily(df)
    n = len(df)
    assert set(ind) == {
        ratios.VOLATILITY, ratios.PARKINSON_VOLATILITY, ratios.BODY_RATIO,
        ratios.OVERNIGHT_RETURN, ratios.INTRADAY_RETURN, ratios.VOL_20W_BREAKOUT,
        ratios.DATE,
    }
    for k in (ratios.VOLATILITY, ratios.PARKINSON_VOLATILITY, ratios.BODY_RATIO,
              ratios.INTRADAY_RETURN, ratios.DATE):
        assert len(ind[k]) == n
    assert len(ind[ratios.OVERNIGHT_RETURN]) == n - 1
    assert len(ind[ratios.VOL_20W_BREAKOUT]) == n - 20


def test_build_daily_values_and_dates():
    df = _sample_frame()
    ind = ratios.build_daily(df)
    r = df.iloc[5]
    assert ind[ratios.VOLATILITY][5] == pytest.approx((r["High"] - r["Low"]) / r["Close"])
    assert ind[ratios.PARKINSON_VOLATILITY][5] == pytest.approx(math.log(r["High"] / r["Low"]))
    assert ind[ratios.BODY_RATIO][5] == pytest.approx(abs(r["Close"] - r["Open"]) / (r["High"] - r["Low"]))
    assert ind[ratios.INTRADAY_RETURN][5] == pytest.approx(r["Close"] / r["Open"] - 1)
    # overnight list skips row 0, so index 4 corresponds to row 5
    assert ind[ratios.OVERNIGHT_RETURN][4] == pytest.approx(df.iloc[5]["Open"] / df.iloc[4]["Close"] - 1)
    d = ind[ratios.DATE][5]
    assert d == df.index[5].to_pydatetime().replace(tzinfo=None)
    assert d.tzinfo is None


# --- find_week_data ---

def test_find_week_data():
    week = [
        {"high": 10, "low": 5, "open": 6, "close": 9, "volume": 100},
        {"high": 12, "low": 4, "open": 7, "close": 8, "volume": 200},
    ]
    w = ratios.find_week_data(week)
    assert w["hw_max"] == 12 and w["hw_min"] == 10
    assert w["lw_max"] == 5 and w["lw_min"] == 4
    assert w["ow_max"] == 7 and w["ow_min"] == 6
    assert w["cw_max"] == 9 and w["cw_min"] == 8
    assert w["vw_max"] == 200 and w["vw_min"] == 100


# --- _validate_period / _block_size ---

def test_validate_period_positive_and_negative():
    n = 420
    assert ratios._validate_period([10, 20], n) == (10, 20)
    assert ratios._validate_period([-1, -1], n) == (n - 1, n - 1)
    assert ratios._validate_period([-420, -250], n) == (0, 170)
    assert ratios._validate_period([10, -1], n) == (10, n - 1)


@pytest.mark.parametrize("bad", [[0, 420], [5, 2], [-421, -1], [-5, -10], [0, 10, 20], [0, "x"]])
def test_validate_period_invalid(bad):
    with pytest.raises(ValueError):
        ratios._validate_period(bad, 420)


def test_block_size():
    assert ratios._block_size(None, 1000) == 10          # round(1000^(1/3))
    assert ratios._block_size(None, 8) == 2
    assert ratios._block_size(5, 100) == 5
    assert ratios._block_size(50, 10) == 10              # clamped to n
    assert ratios._block_size(0, 10) == 1                # floored at 1


# --- compare_return_means ---

def test_compare_exact_mean_difference_and_hac():
    df = _sample_frame()
    r = df["Close"].pct_change()
    s1 = r.iloc[0:200].dropna().to_numpy()
    s2 = r.iloc[210:420].dropna().to_numpy()
    res = ratios.compare_return_means("TEST", [0, 199], [210, 419], bootstrap_reps=0)
    assert res["mean_diff"] == pytest.approx(s2.mean() - s1.mean(), rel=1e-10)
    assert res["mean1"] == pytest.approx(s1.mean())
    assert res["mean2"] == pytest.approx(s2.mean())
    assert res["n1"] == len(s1) and res["n2"] == len(s2)
    assert res["hac_se"] > 0
    assert np.isfinite(res["t_stat"]) and np.isfinite(res["p_value"])
    assert res["ci_hac"][0] < res["mean_diff"] < res["ci_hac"][1]
    assert res["maxlags"] == int(np.floor(4 * ((len(s1) + len(s2)) / 100) ** (2 / 9)))
    assert res["std2"] > res["std1"]                     # period 2 is riskier
    assert res["sharpe1"] is not None and res["sharpe2"] is not None
    assert res["return_type"] == "arithmetic"
    assert res["bootstrap"] is None                      # skipped
    assert res["significant"] == (res["p_value"] < 0.05)
    assert res["significant"] == (not (res["ci_hac"][0] <= 0 <= res["ci_hac"][1]))
    assert res["significant_bootstrap"] is None          # bootstrap skipped
    assert isinstance(res["summary"], str) and "TEST" in res["summary"]
    if res["significant"]:
        assert "is statistically significant" in res["summary"]
    else:
        assert "is not statistically significant" in res["summary"]


def test_compare_bootstrap_ci():
    res = ratios.compare_return_means("TEST", [0, 199], [210, 419],
                                      bootstrap_reps=200, seed=42)
    boot = res["bootstrap"]
    assert boot["reps"] == 200
    assert len(boot["block_size"]) == 2 and all(b >= 1 for b in boot["block_size"])
    lo, hi = boot["ci"]
    assert np.isfinite(lo) and np.isfinite(hi) and lo < hi
    assert isinstance(res["significant_bootstrap"], bool)
    assert res["significant_bootstrap"] == (not (lo <= 0 <= hi))
    assert isinstance(res["summary"], str) and res["summary"]


def test_compare_significant_flag_and_summary(monkeypatch):
    # Large, clear mean shift -> a significant difference on both HAC and bootstrap.
    n = 600
    rng = np.random.default_rng(1)
    rets = np.concatenate([rng.normal(0.0, 0.005, 300), rng.normal(0.01, 0.005, 300)])
    close = 100.0 * np.cumprod(1.0 + rets)
    idx = pd.bdate_range("2020-01-01", periods=n, tz="America/New_York")
    df = pd.DataFrame({"Open": close, "High": close * 1.01, "Low": close * 0.99,
                       "Close": close, "Volume": np.full(n, 1e6)}, index=idx)
    monkeypatch.setattr(ratios.stock, "_fetch_history", lambda t, a: df)
    res = ratios.compare_return_means("TEST", [0, 299], [300, 599], bootstrap_reps=100, seed=3)
    assert res["significant"] is True
    assert res["p_value"] < 0.05
    assert res["ci_hac"][0] > 0
    assert res["significant_bootstrap"] is True
    assert "is statistically significant" in res["summary"]


def test_compare_log_returns():
    df = _sample_frame()
    r = np.log(df["Close"]).diff()
    s1 = r.iloc[0:200].dropna().to_numpy()
    s2 = r.iloc[210:420].dropna().to_numpy()
    res = ratios.compare_return_means("TEST", [0, 199], [210, 419], log=True, bootstrap_reps=0)
    assert res["return_type"] == "log"
    assert res["mean_diff"] == pytest.approx(s2.mean() - s1.mean(), rel=1e-9)


def test_compare_negative_indices_match_positive():
    pos = ratios.compare_return_means("TEST", [0, 169], [180, 419], bootstrap_reps=0)
    neg = ratios.compare_return_means("TEST", [-420, -251], [-240, -1], bootstrap_reps=0)
    assert neg["period1"] == [0, 169] and neg["period2"] == [180, 419]
    for k in ("mean1", "mean2", "mean_diff", "p_value", "n1", "n2"):
        assert pos[k] == pytest.approx(neg[k])


@pytest.mark.parametrize("p1,p2", [
    ([0, 250], [200, 419]),     # positive overlap
    ([0, 210], [210, 419]),     # touching (inclusive) overlap
    ([-300, -1], [-200, -1]),   # negative overlap
])
def test_compare_overlap_errors(p1, p2):
    with pytest.raises(ValueError):
        ratios.compare_return_means("TEST", p1, p2, bootstrap_reps=0)


@pytest.mark.parametrize("p1,p2", [
    ([0, 10000], [210, 419]),   # out of bounds
    ([5, 2], [210, 419]),       # reversed
    ([0, 199], [210]),          # malformed
    ([0, 1], [210, 419]),       # too few returns in period 1
])
def test_compare_invalid_input_errors(p1, p2):
    with pytest.raises(ValueError):
        ratios.compare_return_means("TEST", p1, p2, bootstrap_reps=0)


def test_compare_empty_history_errors():
    with pytest.raises(RuntimeError):
        ratios.compare_return_means("BAD", [0, 50], [60, 100], bootstrap_reps=0)
