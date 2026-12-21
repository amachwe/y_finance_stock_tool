"""Tests for compare_return_means (called through the MCP server) and build_daily.

Yahoo Finance is mocked, so these run offline. The compare_return_means tests
need statsmodels and arch and are skipped where those aren't installed.

Run from the y_finance_stock_tool directory:
    python -m pytest tests -q
"""

import asyncio
import importlib.util
import json
import math
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))

import mcp_stock_tool as m  # noqa: E402

needs_stats = pytest.mark.skipif(
    importlib.util.find_spec("statsmodels") is None or importlib.util.find_spec("arch") is None,
    reason="compare_return_means needs statsmodels and arch (pip install statsmodels arch)",
)

N = 420


def _shift_frame(seed=7):
    """Rows 0-199 calm, 200-209 a gap, 210-419 a higher mean and higher volatility."""
    rng = np.random.default_rng(seed)
    rets = np.concatenate([
        rng.normal(0.0005, 0.010, 200),
        rng.normal(0.0000, 0.010, 10),
        rng.normal(0.0020, 0.020, 210),
    ])
    close = 100.0 * np.cumprod(1.0 + rets)
    idx = pd.bdate_range("2020-01-01", periods=N, tz="America/New_York")
    return pd.DataFrame({"Open": close * 0.995, "High": close * 1.01, "Low": close * 0.99,
                         "Close": close, "Volume": np.linspace(1e6, 2e6, N)}, index=idx)


FRAMES = {"TEST": _shift_frame}


@pytest.fixture(autouse=True)
def _mock(monkeypatch):
    monkeypatch.setattr(m, "_fetch_history",
                        lambda t, a: FRAMES[t]() if t in FRAMES else pd.DataFrame())


def call(**args) -> dict:
    """Call compare_return_means through the MCP server and decode its JSON result."""
    result = asyncio.run(m.mcp.call_tool("compare_return_means", args))
    return json.loads(result.content[0].text)


def _samples(p1, p2, log=False):
    close = _shift_frame()["Close"]
    r = np.log(close).diff() if log else close.pct_change()
    return (r.iloc[p1[0]:p1[1] + 1].dropna().to_numpy(),
            r.iloc[p2[0]:p2[1] + 1].dropna().to_numpy())


# --- compare_return_means: results ---

@needs_stats
def test_mean_difference_is_exact_and_reported_with_dates():
    s1, s2 = _samples([0, 199], [210, 419])
    out = call(symbol="TEST", period1=[0, 199], period2=[210, 419], bootstrap_reps=0)
    assert out["mean_diff"] == pytest.approx(s2.mean() - s1.mean(), rel=1e-10)
    assert (out["n1"], out["n2"]) == (len(s1), len(s2))
    assert out["period1_dates"] == ["2020-01-01", "2020-10-06"]   # rows 0 and 199
    assert out["period2_dates"] == ["2020-10-21", "2021-08-10"]   # rows 210 and 419
    assert out["ci_hac"][0] < out["mean_diff"] < out["ci_hac"][1]
    assert out["std2"] > out["std1"]
    assert out["annualization_periods"] == 261  # business-day calendar
    assert "2020-01-01" in out["summary"]


@needs_stats
def test_log_returns():
    s1, s2 = _samples([0, 199], [210, 419], log=True)
    out = call(symbol="TEST", period1=[0, 199], period2=[210, 419], log=True, bootstrap_reps=0)
    assert out["return_type"] == "log"
    assert out["mean_diff"] == pytest.approx(s2.mean() - s1.mean(), rel=1e-9)


@needs_stats
@pytest.mark.parametrize("p1, p2", [
    ([0, 199], [210, 419]),                                  # row indices
    ([-420, -221], [-210, -1]),                              # negative indices
    ("0,199", "-210,-1"),                                    # strings, as a model may send them
    (["2020-01-01", "2020-10-06"], ["2020-10-21", "2021-08-10"]),  # dates
    # A start before the data snaps forward to row 0; an end after it snaps back
    # to the last row; dates and indices can be mixed.
    (["2019-12-25", "2020-10-08"], [210, "2021-08-15"]),
])
def test_period_formats_resolve_to_same_rows(p1, p2):
    out = call(symbol="TEST", period1=p1, period2=p2, bootstrap_reps=0)
    assert "error" not in out, out
    assert out["period1"][0] == 0 and out["period2"] == [210, 419]


@needs_stats
@pytest.mark.parametrize("alpha, confidence, level", [
    (0.05, "95% CI", "5% level"), (0.025, "97.5% CI", "2.5% level"), (0.1, "90% CI", "10% level"),
])
def test_summary_states_alpha_exactly(alpha, confidence, level):
    out = call(symbol="TEST", period1=[0, 199], period2=[210, 419], alpha=alpha, bootstrap_reps=0)
    assert confidence in out["summary"] and level in out["summary"]


@needs_stats
def test_swapping_periods_flips_the_difference():
    a = call(symbol="TEST", period1=[0, 199], period2=[210, 419], bootstrap_reps=0)
    b = call(symbol="TEST", period1=[210, 419], period2=[0, 199], bootstrap_reps=0)
    assert a["mean_diff"] == pytest.approx(-b["mean_diff"])
    # Stacking the periods into one series makes the SE depend slightly on order.
    assert a["se"] == pytest.approx(b["se"], rel=0.02)


@needs_stats
def test_lowercase_symbol():
    # Regression: 'test' used to raise KeyError because the lookup used the raw symbol.
    out = call(symbol="test", period1=[0, 199], period2=[210, 419], bootstrap_reps=0)
    assert out["symbol"] == "TEST"


# --- compare_return_means: verdict ---

def test_fixed_b_critical_value():
    assert m._fixed_b_cv(0.0) == pytest.approx(1.96)
    assert m._fixed_b_cv(0.1) == pytest.approx(1.96 + 0.29694 + 0.00416 - 0.0005324)
    assert m._fixed_b_cv(5.0) == m._fixed_b_cv(1.0)          # clamped to the fitted range
    assert m._fixed_b_cv(0.02) < m._fixed_b_cv(0.1) < m._fixed_b_cv(0.5)


@needs_stats
@pytest.mark.parametrize("p1, p2", [([0, 199], [210, 419]), ([-60, -31], [-30, -1])])
def test_fixed_b_adjustment_is_consistent(p1, p2):
    out = call(symbol="TEST", period1=p1, period2=p2, bootstrap_reps=200, seed=1)
    b = (out["maxlags"] + 1) / min(out["n1"], out["n2"])
    assert out["fixed_b"] == pytest.approx(b)
    assert out["fixed_b_factor"] == pytest.approx(m._fixed_b_cv(b) / 1.96, rel=1e-4)
    assert out["se"] == pytest.approx(out["hac_se_unadjusted"] * out["fixed_b_factor"])
    assert out["p_value"] >= out["p_value_unadjusted"]        # the adjustment only widens
    assert out["t_stat"] == pytest.approx(out["mean_diff"] / out["se"])
    assert out["significant"] == (out["p_value"] < 0.05)
    # 95% CI excludes zero exactly when p < 0.05
    assert out["significant"] == (not out["ci_hac"][0] <= 0 <= out["ci_hac"][1])
    lo, hi = out["bootstrap"]["ci"]
    assert out["significant_bootstrap"] == (not lo <= 0 <= hi)
    assert out["tests_agree"] == (out["significant"] == out["significant_bootstrap"])


@needs_stats
def test_short_window_adjustment_is_bigger():
    long = call(symbol="TEST", period1=[0, 199], period2=[210, 419], bootstrap_reps=0)
    short = call(symbol="TEST", period1=[-60, -31], period2=[-30, -1], bootstrap_reps=0)
    assert 1.0 < long["fixed_b_factor"] < short["fixed_b_factor"]
    assert short["significant_bootstrap"] is None and short["tests_agree"] is None
    assert "fixed-b adjusted" in short["summary"] and "skipped" in short["summary"]


@needs_stats
def test_bootstrap_is_reproducible_with_seed():
    a = call(symbol="TEST", period1=[0, 199], period2=[210, 419], bootstrap_reps=100, seed=5)
    b = call(symbol="TEST", period1=[0, 199], period2=[210, 419], bootstrap_reps=100, seed=5)
    assert a["bootstrap"]["ci"] == b["bootstrap"]["ci"]


# --- compare_return_means: errors come back as JSON ---

@needs_stats
@pytest.mark.parametrize("args, message", [
    ({"symbol": "TEST", "period1": [0, 250], "period2": [200, 419]}, "overlap"),
    ({"symbol": "TEST", "period1": [0, 210], "period2": [210, 419]}, "overlap"),
    ({"symbol": "TEST", "period1": [0, 10000], "period2": [210, 419]}, "out of range"),
    ({"symbol": "TEST", "period1": [5, 2], "period2": [210, 419]}, "out of range"),
    ({"symbol": "TEST", "period1": [0], "period2": [210, 419]}, "[start, end]"),
    ({"symbol": "TEST", "period1": ["soon", 5], "period2": [210, 419]}, "neither a row index nor a date"),
    ({"symbol": "TEST", "period1": ["2031-01-01", "2031-02-01"], "period2": [210, 419]}, "no trading session"),
    ({"symbol": "TEST", "period1": ["", "2020-03-01"], "period2": [210, 419]}, "neither a row index nor a date"),
    ({"symbol": "TEST", "period1": ["2020", "2020-03-01"], "period2": [210, 419]}, "ambiguous"),
    ({"symbol": "TEST", "period1": ["2020-01-04", "2020-01-05"], "period2": [210, 419]},
     "no trading sessions between"),                                      # a weekend
    ({"symbol": "TEST", "period1": ["2020-06-01", "2020-01-10"], "period2": [210, 419]}, "out of range"),
    ({"symbol": "TEST", "period1": [-60, -31], "period2": [-30, -1], "maxlags": 30}, "maxlags must be less"),
    ({"symbol": "TEST", "period1": [0, 1], "period2": [210, 419]}, "at least 2 returns"),
    ({"symbol": "TEST", "period1": [0, 199], "period2": [210, 419], "alpha": 5}, "alpha"),
    ({"symbol": "TEST", "period1": [0, 199], "period2": [210, 419], "alpha": 0}, "alpha"),
    ({"symbol": "TEST", "period1": [0, 199], "period2": [210, 419], "bootstrap_reps": 10**6}, "bootstrap_reps"),
    ({"symbol": "TEST", "period1": [0, 199], "period2": [210, 419], "block_size": 0}, "block_size"),
    ({"symbol": "AAPL, MSFT", "period1": [0, 199], "period2": [210, 419]}, "exactly one ticker"),
    ({"symbol": "NOPE", "period1": [0, 50], "period2": [60, 100]}, "no price data"),
])
def test_errors_are_json(args, message):
    out = call(**args)
    assert set(out) == {"error"}
    assert message in out["error"]


@needs_stats
def test_flat_prices_give_error_not_nan():
    flat = _shift_frame()
    flat[["Open", "High", "Low", "Close"]] = 50.0
    FRAMES["FLAT"] = lambda: flat
    try:
        out = call(symbol="FLAT", period1=[0, 199], period2=[210, 419])
    finally:
        del FRAMES["FLAT"]
    assert "did not move" in out["error"]


def test_missing_stats_packages_give_json_error(monkeypatch):
    import builtins
    real_import = builtins.__import__

    def fake_import(name, *a, **kw):
        if name.startswith("statsmodels"):
            raise ImportError("No module named 'statsmodels'", name="statsmodels")
        return real_import(name, *a, **kw)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    out = call(symbol="TEST", period1=[0, 199], period2=[210, 419])
    assert "pip install statsmodels arch" in out["error"]


# --- build_daily ---

def _candles():
    idx = pd.bdate_range("2024-01-01", periods=30, tz="America/New_York")
    df = pd.DataFrame({"Open": 100.0, "High": 104.0, "Low": 96.0, "Close": 102.0,
                       "Volume": 1000.0}, index=idx)
    df.iloc[25, df.columns.get_loc("Volume")] = 3000.0          # a volume spike
    df.iloc[10, :4] = 101.0                                      # high == low: no range
    return df


def test_build_daily_lists_align_with_dates():
    out = m.build_daily(_candles())
    assert {len(v) for v in out.values()} == {30}
    assert out[m.DATE][0].tzinfo is None
    assert math.isnan(out[m.OVERNIGHT_RETURN][0])
    assert out[m.OVERNIGHT_RETURN][1] == pytest.approx(100 / 102 - 1)
    assert all(math.isnan(x) for x in out[m.VOL_20W_BREAKOUT][:20])


def test_build_daily_values():
    out = m.build_daily(_candles())
    assert out[m.VOLATILITY][0] == pytest.approx(8 / 102)
    assert out[m.BODY_RATIO][0] == pytest.approx(2 / 8)
    assert out[m.INTRADAY_RETURN][0] == pytest.approx(0.02)
    assert out[m.PARKINSON_VOLATILITY][0] == pytest.approx(math.log(104 / 96) / math.sqrt(4 * math.log(2)))


def test_build_daily_flat_session_is_nan_not_inf():
    out = m.build_daily(_candles())
    assert math.isnan(out[m.BODY_RATIO][10])
    assert out[m.PARKINSON_VOLATILITY][10] == 0.0


def test_build_daily_volume_breakout_excludes_today():
    out = m.build_daily(_candles())
    assert out[m.VOL_20W_BREAKOUT][20] == pytest.approx(1.0)
    # Baseline is the previous 20 sessions (all 1000), so a 3x spike reads as 3.0, not 2.5.
    assert out[m.VOL_20W_BREAKOUT][25] == pytest.approx(3.0)
