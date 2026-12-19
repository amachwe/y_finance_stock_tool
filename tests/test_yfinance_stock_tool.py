"""Offline tests for the yfinance_stock tool (network calls are mocked).

Run from the y_finance_stock_tool directory:
    python -m pytest tests -q
"""

import json
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from tools import yfinance_stock_tool as yt  # noqa: E402


def _fake_history(ticker, adjusted):
    if ticker == "BAD":
        return pd.DataFrame()
    idx = pd.bdate_range("2020-01-01", periods=800, tz="America/New_York")
    close = pd.Series(np.linspace(100, 200, len(idx)) + np.sin(np.arange(len(idx))) * 3, index=idx)
    return pd.DataFrame({
        "Open": close - 1, "High": close + 2, "Low": close - 2,
        "Close": close, "Volume": np.full(len(idx), 1_000_000.0),
    }, index=idx)


@pytest.fixture(autouse=True)
def _mock(monkeypatch):
    monkeypatch.setattr(yt, "_fetch_history", _fake_history)
    monkeypatch.setattr(yt, "_fetch_info", lambda t: {"shortName": "Fake Co", "trailingPE": 25.5})


def test_single_ticker_all_windows():
    out = json.loads(yt._handle_yfinance_stock({"tickers": ["aapl"]}))
    r = out["results"]["AAPL"]
    assert set(r["windows"]) == set(yt.ALL_WINDOWS)
    assert r["windows"]["1d"]["sessions"] == 1
    assert r["windows"]["5d"]["sessions"] == 5
    assert "cagr_pct" in r["windows"]["max"]
    assert r["indicators"]["sma_200"] is not None
    assert 0 <= r["indicators"]["rsi_14"] <= 100


def test_list_string_and_errors():
    out = json.loads(yt._handle_yfinance_stock({
        "tickers": "AAPL, BAD", "periods": ["30d", "1yr"],
        "include_fundamentals": True, "include_rows": True, "max_rows": 3,
    }))
    assert out["periods"] == ["30d", "1y"]
    assert "error" in out["results"]["BAD"]
    assert out["results"]["AAPL"]["fundamentals"]["shortName"] == "Fake Co"
    assert len(out["results"]["AAPL"]["rows"]["30d"]) == 3
    assert "error" not in out  # only partial failure


def test_validation_errors_returned_as_json():
    assert "error" in json.loads(yt._handle_yfinance_stock({}))
    assert "error" in json.loads(yt._handle_yfinance_stock({"tickers": ["A"], "periods": ["7w"]}))
    assert "error" in json.loads(yt._handle_yfinance_stock({"tickers": ["BAD"]}))
