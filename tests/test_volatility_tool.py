"""Offline tests for calculate_volatility_tool in the MCP server (network calls are mocked).

Run from the y_finance_stock_tool directory:
    python -m pytest tests -q
"""

import json
import math
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))

import mcp_stock_tool as m  # noqa: E402

DAILY_VOL = 0.01  # 1% daily -> about 15.9% annualised over 252 sessions


def _fake_history(ticker, adjusted):
    if ticker == "BAD":
        return pd.DataFrame()
    seed = sum(map(ord, ticker))
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2019-01-01", periods=1500, tz="America/New_York")
    scale = 2.0 if ticker == "WILD" else 1.0
    close = 100 * np.exp(np.cumsum(rng.normal(0, DAILY_VOL * scale, len(idx))))
    close = pd.Series(close, index=idx)
    return pd.DataFrame({
        "Open": close, "High": close * 1.01, "Low": close * 0.99,
        "Close": close, "Volume": 1_000_000.0,
    }, index=idx)


@pytest.fixture(autouse=True)
def _mock(monkeypatch):
    monkeypatch.setattr(m, "_fetch_history", _fake_history)


def _call(**kw):
    return json.loads(m.calculate_volatility_tool(**kw))


def test_volatility_matches_simulated_level():
    out = _call(tickers="CALM, WILD")
    calm = out["results"]["CALM"]["windows"]["1y"]["annualized_volatility_pct"]
    wild = out["results"]["WILD"]["windows"]["1y"]["annualized_volatility_pct"]
    expected = DAILY_VOL * math.sqrt(252) * 100
    assert abs(calm - expected) < 3
    assert 1.6 < wild / calm < 2.4
    assert out["periods"] == m.DEFAULT_VOL_WINDOWS
    assert out["results"]["CALM"]["current"]["regime"] in {"low", "normal", "high"}
    assert "beta" in out["results"]["CALM"]["windows"]["30d"]


def test_portfolio_and_weights():
    out = _call(tickers=["CALM", "WILD"], weights={"CALM": 3, "WILD": 1}, periods="90d")
    p = out["results"] and out["portfolio"]
    assert p["window"] == "90d"
    assert p["weights"] == {"CALM": 0.75, "WILD": 0.25}
    assert p["correlation_matrix"]["CALM"]["CALM"] == 1.0
    assert p["portfolio_volatility_pct"] <= p["weighted_avg_volatility_pct"] + 1e-9


def test_errors_are_json():
    assert "error" in _call(tickers="")
    assert "error" in _call(tickers=["A", "B"], weights=[1])
    assert "error" in _call(tickers="A", periods="7w")
    assert "error" in _call(tickers="BAD")
    one_day = _call(tickers="CALM", periods="1d", benchmark="")
    assert "error" in one_day["results"]["CALM"]["windows"]["1d"]
    assert one_day["benchmark"] is None
    mixed = _call(tickers="CALM, BAD")
    assert "error" in mixed["results"]["BAD"] and "error" not in mixed
