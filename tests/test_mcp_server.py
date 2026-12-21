"""Tests that go through the FastMCP server, the way Hermes calls the tools.

Calling through ``mcp.call_tool`` runs FastMCP's argument validation, which is
where type mismatches (e.g. ``periods="5d"`` vs a list) are rejected. Yahoo
Finance is mocked, so these run offline.

Run from the y_finance_stock_tool directory:
    python -m pytest tests -q
"""

import asyncio
import json
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))

import mcp_stock_tool as m  # noqa: E402

TZ = "America/New_York"


def _frame(close: pd.Series) -> pd.DataFrame:
    return pd.DataFrame({
        "Open": close, "High": close * 1.01, "Low": close * 0.99,
        "Close": close, "Volume": 1_000_000.0,
    }, index=close.index)


def _linear():
    """Weekday closes 100, 101, 102, ... so window changes are easy to predict."""
    idx = pd.bdate_range("2021-01-04", periods=600, tz=TZ)
    return _frame(pd.Series(100.0 + np.arange(len(idx)), index=idx))


def _bench():
    """Weekday random walk used as the benchmark."""
    idx = pd.bdate_range("2021-01-04", periods=600, tz=TZ)
    rng = np.random.default_rng(1)
    return _frame(pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.01, len(idx)))), index=idx))


def _weekend_copy():
    """Trades every day, but only moves on weekdays: it is the benchmark with
    weekend closes carried forward. Correctly aligned, its beta is exactly 1."""
    b = _bench()["Close"]
    daily = pd.date_range(b.index[0], b.index[-1], freq="D", tz=TZ)
    return _frame(b.reindex(daily).ffill())


def _drawdown():
    """Rises to 200, falls to 100 (a 50% drawdown), then recovers to 150."""
    idx = pd.bdate_range("2023-01-02", periods=300, tz=TZ)
    path = np.concatenate([np.linspace(100, 200, 100), np.linspace(200, 100, 100), np.linspace(100, 150, 100)])
    return _frame(pd.Series(path, index=idx))


FAKES = {"LIN": _linear, "^GSPC": _bench, "SAME": _bench, "WKND": _weekend_copy, "DD": _drawdown}


def _fake_history(ticker, adjusted):
    return FAKES[ticker]() if ticker in FAKES else pd.DataFrame()


@pytest.fixture(autouse=True)
def _mock(monkeypatch):
    monkeypatch.setattr(m, "_fetch_history", _fake_history)
    monkeypatch.setattr(m, "_fetch_info", lambda t: {"shortName": "Fake Co", "trailingPE": 20.0, "beta": None})


def call(tool: str, **args) -> dict:
    """Call a tool through the MCP server and decode its JSON text result."""
    result = asyncio.run(m.mcp.call_tool(tool, args))
    return json.loads(result.content[0].text)


# --- Server and schema ---

def test_server_lists_tools_with_described_params():
    tools = {t.name: t for t in asyncio.run(m.mcp.list_tools())}
    # DataFrame helpers (yfinance_stock_dataframes, build_daily) must not be MCP tools:
    # MCP carries JSON, so every call to them would fail.
    assert set(tools) == {"yfinance_stock_tool", "calculate_volatility_tool", "compare_return_means"}
    required = {
        "yfinance_stock_tool": ["tickers"],
        "calculate_volatility_tool": ["tickers"],
        "compare_return_means": ["symbol", "period1", "period2"],
    }
    for name, t in tools.items():
        assert t.description and len(t.description) > 100
        props = t.parameters["properties"]
        assert all(p.get("description") for p in props.values()), "every parameter needs a description"
        assert all(p.get("type") or p.get("anyOf") for p in props.values()), "every parameter needs a type"
        assert t.parameters["required"] == required[name]


@pytest.mark.parametrize("tool", ["yfinance_stock_tool", "calculate_volatility_tool"])
@pytest.mark.parametrize("periods, expected", [
    ("5d", ["5d"]),                 # regression: Hermes sent a bare string and it was rejected
    ("5d, 1y", ["5d", "1y"]),
    (["5d"], ["5d"]),
    (["1yr", "3mo"], ["1y", "90d"]),  # aliases
])
def test_periods_accept_string_or_list(tool, periods, expected):
    assert call(tool, tickers="LIN", periods=periods)["periods"] == expected


@pytest.mark.parametrize("tool", ["yfinance_stock_tool", "calculate_volatility_tool"])
@pytest.mark.parametrize("tickers", ["LIN", "lin, dd", ["LIN"], ["LIN", "DD"]])
def test_tickers_accept_string_or_list(tool, tickers):
    out = call(tool, tickers=tickers)
    assert "error" not in out
    assert set(out["results"]) <= {"LIN", "DD"}


@pytest.mark.parametrize("tool", ["yfinance_stock_tool", "calculate_volatility_tool"])
@pytest.mark.parametrize("args, message", [
    ({"tickers": ""}, "ticker"),
    ({"tickers": ",".join(f"T{i}" for i in range(26))}, "maximum is 25"),
    ({"tickers": "LIN", "periods": "7w"}, "Unknown period"),
    ({"tickers": "NOPE"}, "No data retrieved"),
])
def test_errors_come_back_as_json(tool, args, message):
    out = call(tool, **args)
    assert message in out["error"]


@pytest.mark.parametrize("tool", ["yfinance_stock_tool", "calculate_volatility_tool"])
def test_one_bad_ticker_does_not_fail_the_rest(tool):
    out = call(tool, tickers="LIN, NOPE")
    assert "error" in out["results"]["NOPE"]
    assert "error" not in out["results"]["LIN"]
    assert "error" not in out


# --- yfinance_stock_tool ---

def test_stock_windows_have_expected_values():
    r = call("yfinance_stock_tool", tickers="LIN")["results"]["LIN"]
    last = 100.0 + 599
    assert r["latest"]["close"] == last
    assert r["latest"]["change"] == 1.0
    w1, w5 = r["windows"]["1d"], r["windows"]["5d"]
    assert (w1["sessions"], w1["start_close"], w1["end_close"]) == (1, last - 1, last)
    assert (w5["sessions"], w5["start_close"], w5["change"]) == (5, last - 5, 5.0)
    assert r["windows"]["max"]["start_close"] == 100.0
    assert r["windows"]["max"]["max_drawdown_pct"] == 0.0
    assert set(r["windows"]) == set(m.ALL_WINDOWS)


def test_stock_indicators_on_steady_uptrend():
    ind = call("yfinance_stock_tool", tickers="LIN")["results"]["LIN"]["indicators"]
    assert ind["sma_20"] == pytest.approx(599 + 100 - 9.5)  # mean of the last 20 closes
    assert ind["rsi_14"] == pytest.approx(100.0)              # only up days
    assert ind["rsi_signal"] == "overbought"
    assert ind["trend_sma50_vs_sma200"] == "golden_cross_regime"
    assert ind["bollinger_lower"] < ind["bollinger_middle"] < ind["bollinger_upper"]


def test_stock_optional_sections():
    r = call("yfinance_stock_tool", tickers="LIN", periods="30d", include_indicators=False,
             include_fundamentals=True, include_rows=True, max_rows=3)["results"]["LIN"]
    assert "indicators" not in r
    assert r["fundamentals"] == {"shortName": "Fake Co", "trailingPE": 20.0}  # None fields dropped
    rows = r["rows"]["30d"]
    assert len(rows) == 3 and rows[-1]["close"] == 699.0
    assert isinstance(rows[-1]["volume"], int)


def test_stock_drawdown():
    r = call("yfinance_stock_tool", tickers="DD", periods="max")["results"]["DD"]
    assert r["windows"]["max"]["max_drawdown_pct"] == pytest.approx(-50.0)


# --- calculate_volatility_tool ---

def test_volatility_beta_against_itself_is_one():
    w = call("calculate_volatility_tool", tickers="SAME", periods="1y")["results"]["SAME"]["windows"]["1y"]
    assert w["beta"] == pytest.approx(1.0)
    assert w["correlation_to_benchmark"] == pytest.approx(1.0)


def test_volatility_aligns_weekend_trading_with_benchmark():
    # Regression: taking returns before aligning dates made Monday's return
    # Sunday->Monday (flat) for WKND but Friday->Monday for the benchmark,
    # pulling beta well below 1.
    out = call("calculate_volatility_tool", tickers="WKND, ^GSPC", periods="1y")
    w = out["results"]["WKND"]["windows"]["1y"]
    assert w["beta"] == pytest.approx(1.0)
    assert out["portfolio"]["correlation_matrix"]["WKND"]["^GSPC"] == pytest.approx(1.0)


def test_volatility_annualises_by_sessions_per_year():
    out = call("calculate_volatility_tool", tickers="WKND, LIN")
    assert out["results"]["WKND"]["current"]["annualization_periods"] == 365
    assert out["results"]["LIN"]["current"]["annualization_periods"] == 261


def test_volatility_weights_list_and_map():
    as_list = call("calculate_volatility_tool", tickers=["SAME", "LIN"], weights=[3, 1], periods="90d")
    as_map = call("calculate_volatility_tool", tickers=["SAME", "LIN"], weights={"LIN": 1, "SAME": 3}, periods="90d")
    assert as_list["portfolio"]["weights"] == {"SAME": 0.75, "LIN": 0.25}
    assert as_list["portfolio"] == as_map["portfolio"]
    assert "weighting" not in as_list["portfolio"]
    p = as_list["portfolio"]
    assert p["portfolio_volatility_pct"] <= p["weighted_avg_volatility_pct"] + 1e-9
    equal = call("calculate_volatility_tool", tickers=["SAME", "LIN"], periods="90d")["portfolio"]
    assert equal["weighting"].startswith("equal")


def test_volatility_portfolio_without_overlapping_dates():
    # SAME's data ends in 2023 and DD's 90-day window is in 2024: nothing to correlate.
    p = call("calculate_volatility_tool", tickers=["SAME", "DD"], periods="90d")["portfolio"]
    assert "overlapping" in p["error"]


@pytest.mark.parametrize("weights, message", [
    ([1], "1 values but there are 2 tickers"),
    ({"XYZ": 1}, "not requested"),
    ([1, -1], "sum to zero"),
])
def test_volatility_bad_weights(weights, message):
    assert message in call("calculate_volatility_tool", tickers="SAME, DD", weights=weights)["error"]


def test_volatility_skips_benchmark_when_blank_or_missing():
    blank = call("calculate_volatility_tool", tickers="SAME", benchmark="")
    assert blank["benchmark"] is None and "beta" not in blank["results"]["SAME"]["windows"]["1y"]
    missing = call("calculate_volatility_tool", tickers="SAME", benchmark="NOPE")
    assert "no data" in missing["benchmark_note"]


def test_volatility_one_day_window_reports_error():
    w = call("calculate_volatility_tool", tickers="SAME", periods="1d")["results"]["SAME"]["windows"]["1d"]
    assert "at least 2" in w["error"]
