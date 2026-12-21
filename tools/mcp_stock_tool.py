"""MCP server: Yahoo Finance stock prices, performance and technical indicators.

Exposes three MCP tools through FastMCP. They use the free Yahoo Finance data
behind the ``yfinance`` library, so no API key is needed. Yahoo's data is
unofficial and may be delayed by around 15 minutes.

* ``yfinance_stock_tool``       -- prices, performance and indicators (below)
* ``calculate_volatility_tool`` -- historical volatility, downside and Parkinson
  volatility, beta, the current volatility regime, and portfolio volatility with
  a correlation matrix
* ``compare_return_means``      -- tests whether a ticker's mean daily return differs
  between two periods (Newey-West HAC regression plus a block bootstrap).
  Needs ``statsmodels`` and ``arch``.

``yfinance_stock_dataframes`` and ``build_daily`` are Python helpers for analysis
code. They work with DataFrames, so they are not exposed over MCP.

For each ticker ``yfinance_stock_tool`` downloads the full daily price history once and works out:

* ``latest``       -- the most recent trading session: OHLCV and change vs the previous close
* ``windows``      -- performance stats for 1d / 5d / 30d / 60d / 90d / 1y / max
* ``indicators``   -- technical indicators as of the latest session
                      (SMA, EMA, MACD, RSI, Bollinger Bands, ATR, 52-week and all-time range)
* ``fundamentals`` -- optional company and valuation data (market cap, P/E, dividend yield, ...)
* ``rows``         -- optional raw daily OHLCV rows for each requested window

Run it as an HTTP MCP server on port 8000 (endpoint ``/mcp``) with::

    python mcp_stock_tool.py
"""

import json
import logging
import math
import re
import numpy as np
from datetime import timedelta
from typing import Annotated

from fastmcp import FastMCP
from pydantic import Field

mcp = FastMCP("stock_price")

logger = logging.getLogger(__name__)

VOLATILITY = "volatility"
PARKINSON_VOLATILITY = "parkinson_volatility"
BODY_RATIO = "body_ratio"
OVERNIGHT_RETURN = "overnight_return"
INTRADAY_RETURN = "intraday_return"
VOL_20W_BREAKOUT = "vol_20w_breakout"
DATE = "date"


TOOL_NAME = "yfinance_stock"
MAX_TICKERS = 25         # most tickers one call accepts, to keep calls fast and responses small
DEFAULT_MAX_ROWS = 100   # daily rows returned per window when include_rows is true
HARD_MAX_ROWS = 5000     # upper limit on max_rows, whatever the caller asks for

# Lookback windows: key -> (how to count, how many).
#   "sessions": count trading sessions, like Yahoo's 1D / 5D charts. A calendar
#               day would be empty on weekends and holidays.
#   "days":     count calendar days back from the latest session's date.
#   "all":      the entire available history.
WINDOWS = {
    "1d": ("sessions", 1),
    "5d": ("sessions", 5),
    "30d": ("days", 30),
    "60d": ("days", 60),
    "90d": ("days", 90),
    "1y": ("days", 365),
    "max": ("all", None),
}
ALL_WINDOWS = list(WINDOWS.keys())

# Keys copied from yfinance's ``Ticker.info`` when include_fundamentals is true.
# Fields Yahoo doesn't report for a ticker (for example P/E for an ETF) are left out.
FUNDAMENTAL_FIELDS = [
    "shortName", "longName", "quoteType", "exchange", "currency", "sector", "industry",
    "marketCap", "enterpriseValue", "trailingPE", "forwardPE", "pegRatio",
    "priceToBook", "priceToSalesTrailing12Months", "trailingEps", "forwardEps",
    "dividendYield", "dividendRate", "payoutRatio", "beta",
    "fiftyTwoWeekHigh", "fiftyTwoWeekLow", "fiftyDayAverage", "twoHundredDayAverage",
    "averageVolume", "averageVolume10days", "sharesOutstanding", "floatShares",
    "profitMargins", "returnOnEquity", "revenueGrowth", "earningsGrowth",
    "totalRevenue", "debtToEquity", "recommendationKey", "targetMeanPrice",
    "numberOfAnalystOpinions",
]


# --- Availability check ---

def check_yfinance_requirements() -> bool:
    """Return True if yfinance and pandas can be imported."""
    try:
        import yfinance  # noqa: F401
        import pandas  # noqa: F401
        return True
    except ImportError:
        return False


# --- Helpers ---

def yfinance_stock_dataframes(symbols, periods=None, adjusted: bool = True) -> dict:
    """Return raw daily OHLCV data as pandas DataFrames for a list of symbols and periods.

    A Python helper, deliberately *not* registered as an MCP tool: DataFrames
    cannot be sent over MCP, which only carries JSON.

    Companion to ``yfinance_stock_tool`` for downstream analysis: instead of a JSON
    string it returns native pandas objects. The result is keyed by ticker symbol,
    then by period, so ``data["AAPL"]["30d"]`` is a DataFrame with a DatetimeIndex and
    Open/High/Low/Close/Volume columns sliced to that window. ``periods`` accepts the
    same values as the tool (1d/5d/30d/60d/90d/1y/max and aliases); None means all.

    Raises ValueError for empty/invalid input and RuntimeError if yfinance/pandas are
    unavailable or a ticker's history cannot be fetched.
    """
    if not check_yfinance_requirements():
        raise RuntimeError("yfinance/pandas not installed. Run: pip install yfinance pandas")
    parsed = _parse_tickers(symbols)
    if not parsed:
        raise ValueError("At least one ticker symbol is required (e.g. 'AAPL' or ['AAPL','MSFT'])")
    if len(parsed) > MAX_TICKERS:
        raise ValueError(f"Too many tickers ({len(parsed)}); maximum is {MAX_TICKERS}")
    windows = _parse_windows(periods)

    data = {}
    for sym in parsed:
        try:
            df = _fetch_history(sym, bool(adjusted))
        except Exception as e:  # network / Yahoo errors
            raise RuntimeError(f"failed to fetch history for {sym}: {e}") from e
        if df is None or df.empty:
            raise RuntimeError(f"no price data found for {sym} (invalid or delisted ticker?)")
        df = df.dropna(subset=["Close"]).sort_index()
        if df.empty:
            raise RuntimeError(f"no valid closing prices found for {sym}")
        data[sym] = {w: _slice_window(df, w) for w in windows}
    return data


def _clean(value, ndigits: int = 4):
    """Convert a numpy/pandas scalar to a JSON-safe Python value.

    NaN and infinity become None, floats are rounded to ``ndigits`` places
    (``ndigits=0`` returns an int, which suits volumes), and dates and
    timestamps become ISO strings.
    """
    if value is None:
        return None
    try:
        if hasattr(value, "item"):
            value = value.item()
    except (ValueError, AttributeError):
        pass
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return None
        return int(round(value)) if ndigits == 0 else round(value, ndigits)
    if hasattr(value, "isoformat"):
        return value.isoformat()
    return value


def _date(ts) -> str:
    """Format a timestamp as 'YYYY-MM-DD', dropping the time and timezone."""
    return ts.date().isoformat() if hasattr(ts, "date") else str(ts)


def _parse_tickers(raw) -> list:
    """Normalise ticker input into a de-duplicated list of upper-case symbols.

    Accepts a single string ("AAPL"), a delimited string ("AAPL, MSFT;GOOG")
    or a list, whose items may themselves be delimited. Order is preserved.
    """
    if raw is None:
        return []
    if isinstance(raw, str):
        parts = raw.replace(";", ",").replace(" ", ",").split(",")
    elif isinstance(raw, (list, tuple)):
        parts = []
        for item in raw:
            parts.extend(str(item).replace(";", ",").replace(" ", ",").split(","))
    else:
        parts = [str(raw)]
    seen, out = set(), []
    for p in parts:
        t = p.strip().upper()
        if t and t not in seen:
            seen.add(t)
            out.append(t)
    return out


def _parse_windows(raw) -> list:
    """Normalise requested periods into keys of ``WINDOWS``.

    Empty input means every window. Common spellings ("1yr", "3mo", "all", ...)
    are mapped to the canonical keys. Raises ValueError on an unknown period;
    the handler turns that into a JSON error.
    """
    if raw in (None, "", []):
        return list(ALL_WINDOWS)
    if isinstance(raw, str):
        raw = raw.split(",")
    # Spellings a model is likely to use -> canonical window key.
    aliases = {"1yr": "1y", "1year": "1y", "365d": "1y", "all": "max", "1mo": "30d",
               "3mo": "90d", "1m": "30d", "3m": "90d", "2mo": "60d"}
    out = []
    for w in raw:
        key = str(w).strip().lower()
        key = aliases.get(key, key)
        if key not in WINDOWS:
            raise ValueError(f"Unknown period '{w}'. Valid: {', '.join(ALL_WINDOWS)}")
        if key not in out:
            out.append(key)
    return out


def _slice_window(df, window: str):
    """Return the rows of ``df`` covering ``window``, including a base row.

    The first row is the close the window's change is measured from, so a
    5-session window returns 6 rows. ``df`` must be sorted oldest first.
    """
    kind, n = WINDOWS[window]
    if kind == "all":
        return df
    if kind == "sessions":
        # n sessions of movement need n+1 closes (the extra one is the base close).
        return df.iloc[-(n + 1):]
    cutoff = df.index[-1] - timedelta(days=n)
    # include the last close on/before the cutoff as the base price
    before = df[df.index <= cutoff]
    start_idx = df.index.get_loc(before.index[-1]) if len(before) else 0
    return df.iloc[start_idx:]


def _max_drawdown(close) -> float:
    """Largest peak-to-trough fall in ``close``, as a negative percentage (e.g. -35.2)."""
    running_max = close.cummax()
    dd = close / running_max - 1.0
    return float(dd.min()) * 100.0


def _window_stats(win, window: str) -> dict:
    """Performance statistics for one window slice from ``_slice_window``.

    Change is measured from the base (first) row's close. High, low, averages
    and volume use only the sessions after the base row. Volatility is the
    annualised standard deviation of daily returns (x sqrt(252)). The ``max``
    window also gets ``cagr_pct`` (compound annual growth) and ``years``.
    """
    close = win["Close"]
    if len(close) == 0:
        return {"error": "no data in window"}
    start_close = float(close.iloc[0])
    end_close = float(close.iloc[-1])
    # Movement sessions exclude the base row when we have one.
    body = win.iloc[1:] if len(win) > 1 else win
    returns = close.pct_change().dropna()
    stats = {
        "start_date": _date(win.index[0]),
        "end_date": _date(win.index[-1]),
        "sessions": int(len(body)),
        "start_close": _clean(start_close),
        "end_close": _clean(end_close),
        "change": _clean(end_close - start_close),
        "change_pct": _clean((end_close / start_close - 1.0) * 100.0) if start_close else None,
        "high": _clean(body["High"].max()),
        "high_date": _date(body["High"].idxmax()),
        "low": _clean(body["Low"].min()),
        "low_date": _date(body["Low"].idxmin()),
        "avg_close": _clean(body["Close"].mean()),
        "avg_volume": _clean(body["Volume"].mean(), 0),
        "total_volume": _clean(body["Volume"].sum(), 0),
    }
    if len(returns) >= 2:
        stats["volatility_annualized_pct"] = _clean(float(returns.std()) * math.sqrt(252) * 100.0)
        stats["max_drawdown_pct"] = _clean(_max_drawdown(close))
        stats["up_sessions"] = int((returns > 0).sum())
        stats["down_sessions"] = int((returns < 0).sum())
    if window == "max":
        years = (win.index[-1] - win.index[0]).days / 365.25
        if years > 0 and start_close > 0:
            stats["cagr_pct"] = _clean(((end_close / start_close) ** (1 / years) - 1.0) * 100.0)
        stats["years"] = _clean(years, 2)
    return stats


def _rsi(close, period: int = 14):
    """Wilder's Relative Strength Index (0-100) using Wilder's smoothing (alpha = 1/period)."""
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    rs = gain / loss
    return 100 - 100 / (1 + rs)


def _indicators(df) -> dict:
    """Technical indicators as of the latest session, computed over the full history.

    An indicator that needs more history than exists (e.g. SMA 200 for a
    recent listing) comes back as None.
    """
    close, high, low = df["Close"], df["High"], df["Low"]
    last = float(close.iloc[-1])

    def last_of(series):
        """Latest value of an indicator series, JSON-cleaned."""
        return _clean(series.iloc[-1]) if len(series) else None

    # Trend: simple and exponential moving averages.
    sma = {n: close.rolling(n).mean() for n in (20, 50, 200)}
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    # Momentum: MACD (12/26 EMA difference) and its 9-period signal line.
    macd = ema12 - ema26
    signal = macd.ewm(span=9, adjust=False).mean()
    # Volatility bands: Bollinger Bands are the 20-day SMA +/- 2 standard deviations.
    bb_mid = sma[20]
    bb_std = close.rolling(20).std()
    # Average True Range: true range is the largest of high-low, |high-prev close|
    # and |low-prev close|, smoothed over 14 sessions.
    prev_close = close.shift(1)
    tr = (high - low).to_frame("hl")
    tr["hc"] = (high - prev_close).abs()
    tr["lc"] = (low - prev_close).abs()
    atr = tr.max(axis=1).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()

    # Ranges: intraday highs and lows over the last 365 days and over all history.
    one_year = df[df.index >= df.index[-1] - timedelta(days=365)]
    hi52, lo52 = float(one_year["High"].max()), float(one_year["Low"].min())
    ath, atl = float(high.max()), float(low.min())

    out = {
        "sma_20": last_of(sma[20]),
        "sma_50": last_of(sma[50]),
        "sma_200": last_of(sma[200]),
        "ema_12": last_of(ema12),
        "ema_26": last_of(ema26),
        "macd": last_of(macd),
        "macd_signal": last_of(signal),
        "macd_histogram": last_of(macd - signal),
        "rsi_14": last_of(_rsi(close)),
        "bollinger_upper": last_of(bb_mid + 2 * bb_std),
        "bollinger_middle": last_of(bb_mid),
        "bollinger_lower": last_of(bb_mid - 2 * bb_std),
        "atr_14": last_of(atr),
        "week52_high": _clean(hi52),
        "week52_low": _clean(lo52),
        "pct_from_52w_high": _clean((last / hi52 - 1) * 100) if hi52 else None,
        "pct_from_52w_low": _clean((last / lo52 - 1) * 100) if lo52 else None,
        "all_time_high": _clean(ath),
        "all_time_high_date": _date(high.idxmax()),
        "all_time_low": _clean(atl),
        "all_time_low_date": _date(low.idxmin()),
    }
    # Derived signals, so the caller doesn't have to interpret raw numbers.
    for n in (20, 50, 200):
        v = out[f"sma_{n}"]
        out[f"price_vs_sma_{n}_pct"] = _clean((last / v - 1) * 100) if v else None
    if out["sma_50"] is not None and out["sma_200"] is not None:
        out["trend_sma50_vs_sma200"] = "golden_cross_regime" if out["sma_50"] > out["sma_200"] else "death_cross_regime"
    rsi = out["rsi_14"]
    if rsi is not None:
        out["rsi_signal"] = "overbought" if rsi >= 70 else "oversold" if rsi <= 30 else "neutral"
    return out


def _latest(df) -> dict:
    """Latest session's OHLCV plus its change from the previous session's close."""
    row = df.iloc[-1]
    out = {
        "date": _date(df.index[-1]),
        "open": _clean(row["Open"]),
        "high": _clean(row["High"]),
        "low": _clean(row["Low"]),
        "close": _clean(row["Close"]),
        "volume": _clean(row["Volume"], 0),
    }
    if len(df) > 1:
        prev = float(df["Close"].iloc[-2])
        out["previous_close"] = _clean(prev)
        out["change"] = _clean(float(row["Close"]) - prev)
        out["change_pct"] = _clean((float(row["Close"]) / prev - 1) * 100) if prev else None
    return out


def _rows(win, max_rows: int) -> list:
    """The most recent ``max_rows`` daily OHLCV rows of a window, oldest first."""
    tail = win.iloc[-max_rows:]
    return [
        {
            "date": _date(idx),
            "open": _clean(r["Open"]),
            "high": _clean(r["High"]),
            "low": _clean(r["Low"]),
            "close": _clean(r["Close"]),
            "volume": _clean(r["Volume"], 0),
        }
        for idx, r in tail.iterrows()
    ]


def _fetch_history(ticker: str, adjusted: bool):
    """Download the full daily OHLCV history for ``ticker`` from Yahoo.

    With ``adjusted`` true, prices are back-adjusted for splits and dividends.
    Kept separate so tests can replace it without network access.
    """
    import yfinance as yf
    return yf.Ticker(ticker).history(period="max", interval="1d", auto_adjust=adjusted, actions=False)


def _fetch_info(ticker: str) -> dict:
    """Download Yahoo's company and valuation info dict for ``ticker``. This is a slow call."""
    import yfinance as yf
    return yf.Ticker(ticker).info or {}


def _analyze_ticker(ticker, windows, include_indicators, include_fundamentals,
                    include_rows, max_rows, adjusted) -> dict:
    """Build the full result dict for one ticker.

    Never raises. A failure to fetch returns ``{"error": ...}`` for the whole
    ticker. A failure inside one section (a window, indicators, fundamentals)
    sets an error on that section only, so the rest of the data still comes back.
    """
    try:
        df = _fetch_history(ticker, adjusted)
    except Exception as e:  # network / Yahoo errors
        return {"error": f"failed to fetch history: {e}"}
    if df is None or df.empty:
        return {"error": "no price data found (invalid or delisted ticker?)"}
    df = df.dropna(subset=["Close"]).sort_index()
    if df.empty:
        return {"error": "no valid closing prices found"}

    result = {
        "first_date": _date(df.index[0]),
        "last_date": _date(df.index[-1]),
        "total_sessions": int(len(df)),
        "latest": _latest(df),
        "windows": {},
    }
    rows_out = {}
    for w in windows:
        try:
            win = _slice_window(df, w)
            result["windows"][w] = _window_stats(win, w)
            if include_rows:
                rows_out[w] = _rows(win, max_rows)
        except Exception as e:
            result["windows"][w] = {"error": str(e)}
    if include_indicators:
        try:
            result["indicators"] = _indicators(df)
        except Exception as e:
            result["indicators"] = {"error": str(e)}
    if include_fundamentals:
        try:
            info = _fetch_info(ticker)
            result["fundamentals"] = {k: _clean(info.get(k)) for k in FUNDAMENTAL_FIELDS if info.get(k) is not None}
        except Exception as e:
            result["fundamentals"] = {"error": f"failed to fetch fundamentals: {e}"}
    if include_rows:
        result["rows"] = rows_out
    return result


# --- MCP tool ---
# The docstring and the Field descriptions below are what MCP clients show the
# model, so they describe when to use the tool and what each option does.

@mcp.tool
def yfinance_stock_tool(
    tickers: Annotated[
        list[str] | str,
        Field(description=(
            "One or more Yahoo Finance ticker symbols, as a list or a comma-separated "
            "string. Max 25. Examples: 'AAPL', ['AAPL', 'MSFT'], '^GSPC' (S&P 500 index), "
            "'BTC-USD' (crypto), 'VOD.L' (London), 'EURUSD=X' (FX)."
        )),
    ],
    periods: Annotated[
        list[str] | str | None,
        Field(description=(
            "Lookback windows to summarise, as a list or a comma-separated string, e.g. "
            "['5d', '1y'] or '5d' or '5d,1y'. Valid: '1d' (last session), '5d' (last 5 "
            "sessions), '30d', '60d', '90d', '1y' (calendar days), 'max' (all history). "
            "Omit to get all of them."
        )),
    ] = None,
    include_indicators: Annotated[
        bool,
        Field(description=(
            "Include technical indicators: SMA 20/50/200, EMA 12/26, MACD, RSI 14, "
            "Bollinger Bands, ATR 14, 52-week and all-time high/low."
        )),
    ] = True,
    include_fundamentals: Annotated[
        bool,
        Field(description=(
            "Include company and valuation data: name, sector, market cap, P/E, EPS, "
            "dividend yield, beta, margins, analyst target. Adds a slower call per ticker."
        )),
    ] = False,
    include_rows: Annotated[
        bool,
        Field(description=(
            "Include raw daily OHLCV rows for each requested window. Only use this when "
            "individual daily prices are needed, because it makes the response much larger."
        )),
    ] = False,
    max_rows: Annotated[
        int,
        Field(description=(
            f"Most recent daily rows to return per window when include_rows is true "
            f"(1-{HARD_MAX_ROWS})."
        )),
    ] = DEFAULT_MAX_ROWS,
    adjusted: Annotated[
        bool,
        Field(description=(
            "True: prices are adjusted for splits and dividends (best for returns). "
            "False: raw traded prices."
        )),
    ] = True,
) -> str:
    """Get stock, ETF, index, FX or crypto prices and indicators from Yahoo Finance.

    Use this for current prices, recent or long-term performance, comparing
    several tickers, or technical analysis. One call handles up to 25 tickers,
    so pass them together rather than calling once per ticker.

    Returns a JSON string. Each entry in ``results`` is keyed by ticker and holds:
      - latest: last session's open/high/low/close/volume and change % vs the previous close
      - windows: for each period, start and end close, change %, high and low (with dates),
        average close and volume, annualised volatility %, max drawdown %, up/down sessions.
        'max' also has cagr_pct (compound annual growth).
      - indicators: moving averages, MACD, RSI with an overbought/oversold label,
        Bollinger Bands, ATR, 52-week and all-time range, price vs SMA %, SMA 50/200 trend
      - fundamentals and rows, only when requested

    Data is free, unofficial and may be delayed by around 15 minutes. An unknown
    ticker gets {"error": ...} in its own entry, and the other tickers still
    return. The top-level "error" key is set only when every ticker fails.
    """
    try:
        if not check_yfinance_requirements():
            return json.dumps({"error": "yfinance/pandas not installed. Run: pip install yfinance pandas"})
        symbols = _parse_tickers(tickers)
        if not symbols:
            return json.dumps({"error": "At least one ticker symbol is required (e.g. 'AAPL' or ['AAPL','MSFT'])"})
        if len(symbols) > MAX_TICKERS:
            return json.dumps({"error": f"Too many tickers ({len(symbols)}); maximum is {MAX_TICKERS}"})
        try:
            windows = _parse_windows(periods)
        except ValueError as e:
            return json.dumps({"error": str(e)})
        try:
            max_rows = max(1, min(int(max_rows), HARD_MAX_ROWS))
        except (TypeError, ValueError):
            max_rows = DEFAULT_MAX_ROWS

        results = {}
        for sym in symbols:
            results[sym] = _analyze_ticker(sym, windows, bool(include_indicators),
                                           bool(include_fundamentals), bool(include_rows),
                                           max_rows, bool(adjusted))
        payload = {
            "source": "Yahoo Finance via yfinance (free, delayed/unofficial data)",
            "prices": "split/dividend adjusted" if adjusted else "raw (unadjusted)",
            "window_definitions": {
                "1d": "last trading session vs previous close",
                "5d": "last 5 trading sessions",
                "30d/60d/90d/1y": "calendar days back from the latest session",
                "max": "entire available history",
            },
            "periods": windows,
            "results": results,
        }
        errors = [s for s, r in results.items() if "error" in r]
        if errors and len(errors) == len(symbols):
            payload["error"] = f"No data retrieved for: {', '.join(errors)}"
        return json.dumps(payload, default=str)
    except Exception as e:
        # Last-resort guard: MCP clients get a JSON error rather than a crashed call.
        logger.exception("yfinance_stock tool failed")
        return json.dumps({"error": f"Unexpected error: {e}"})


# --- Volatility tool ---

# Volatility needs several returns, so the 1-session window is not offered by default.
DEFAULT_VOL_WINDOWS = ["30d", "90d", "1y"]
EWMA_LAMBDA = 0.94         # RiskMetrics decay factor for the EWMA volatility estimate
ROLLING_VOL_SESSIONS = 21  # about one trading month, for the rolling-volatility percentile
PERCENTILE_LOOKBACK_YEARS = 5


def _periods_per_year(df) -> float:
    """Trading sessions per year observed in the data's last 365 days.

    About 252 for stocks, 365 for crypto and about 260 for FX, so annualisation
    suits each asset without needing a slow info lookup.
    """
    last_year = df[df.index >= df.index[-1] - timedelta(days=365)]
    n = len(last_year) - 1
    return float(min(max(n, 200), 366)) if n > 0 else 252.0


def _log_returns(close):
    """Daily log returns, dropping the first (undefined) value."""
    import numpy as np
    return np.log(close / close.shift(1)).dropna()


def _to_dates(index):
    """Turn exchange timestamps into plain, timezone-free dates.

    Tickers on different exchanges (and the benchmark) can then be lined up by
    date. Wrapping in DatetimeIndex also tells type checkers that
    ``normalize`` and ``tz_localize`` exist.
    """
    import pandas as pd
    idx = pd.DatetimeIndex(index).normalize()
    return idx.tz_localize(None) if idx.tz is not None else idx


def _log_returns_frame(closes):
    """Daily log returns for every column of a DataFrame of aligned closes."""
    import numpy as np
    return np.log(closes / closes.shift(1)).dropna()


def _vol_window_stats(win, ppy: float, bench_close=None) -> dict:
    """Volatility statistics for one window slice from ``_slice_window``.

    ``bench_close`` is the benchmark's daily close series, used for beta and correlation.
    """
    import numpy as np

    rets = _log_returns(win["Close"])
    n = len(rets)
    if n < 2:
        return {"error": f"need at least 2 daily returns, window has {n}"}
    ann = math.sqrt(ppy)
    daily = float(rets.std())
    # Downside deviation: only negative returns count, measured from zero.
    downside = float(np.sqrt((np.minimum(rets, 0) ** 2).mean()))
    # Parkinson: uses each session's high/low range, so it catches intraday swings.
    body = win.iloc[1:]
    hl = np.log(body["High"] / body["Low"]).replace([np.inf, -np.inf], np.nan).dropna()
    parkinson = float(np.sqrt((hl ** 2).mean() / (4 * math.log(2)))) if len(hl) else None

    out = {
        "start_date": _date(win.index[0]),
        "end_date": _date(win.index[-1]),
        "returns": n,
        "daily_volatility_pct": _clean(daily * 100),
        "annualized_volatility_pct": _clean(daily * ann * 100),
        "downside_volatility_pct": _clean(downside * ann * 100),
        "parkinson_volatility_pct": _clean(parkinson * ann * 100) if parkinson else None,
        "mean_daily_return_pct": _clean(float(rets.mean()) * 100),
        "worst_day_pct": _clean((math.exp(float(rets.min())) - 1) * 100),
        "best_day_pct": _clean((math.exp(float(rets.max())) - 1) * 100),
        "max_drawdown_pct": _clean(_max_drawdown(win["Close"])),
    }
    if bench_close is not None:
        # Line up closes on shared dates *before* taking returns, so each return
        # spans the same interval for both (matters when one trades at weekends).
        closes = win["Close"].to_frame("a").join(bench_close.rename("b"), how="inner").dropna()
        joined = _log_returns_frame(closes)
        if len(joined) >= 2 and joined["b"].var() > 0:
            out["beta"] = _clean(float(joined["a"].cov(joined["b"]) / joined["b"].var()))
            out["correlation_to_benchmark"] = _clean(float(joined["a"].corr(joined["b"])))
    return out


def _vol_regime(df, ppy: float) -> dict:
    """Current volatility measures that don't depend on the requested windows.

    * EWMA volatility (RiskMetrics, lambda 0.94) reacts quickly to recent moves.
    * The rolling 21-session volatility is ranked against the last 5 years,
      so 90 means volatility is higher than 90% of that history.
    """
    rets = _log_returns(df["Close"])
    if len(rets) < ROLLING_VOL_SESSIONS + 1:
        return {"error": "not enough history for volatility regime"}
    ann = math.sqrt(ppy)
    ewma_var = (rets ** 2).ewm(alpha=1 - EWMA_LAMBDA, adjust=False).mean()
    rolling = rets.rolling(ROLLING_VOL_SESSIONS).std().dropna()
    cutoff = rets.index[-1] - timedelta(days=365 * PERCENTILE_LOOKBACK_YEARS)
    recent = rolling[rolling.index >= cutoff]
    current = float(rolling.iloc[-1])
    pct = float((recent <= current).mean() * 100) if len(recent) else None
    regime = None
    if pct is not None:
        regime = "high" if pct >= 80 else "low" if pct <= 20 else "normal"
    return {
        "ewma_volatility_pct": _clean(math.sqrt(float(ewma_var.iloc[-1])) * ann * 100),
        "rolling_21d_volatility_pct": _clean(current * ann * 100),
        "rolling_21d_percentile_5y": _clean(pct, 1),
        "regime": regime,
        "annualization_periods": _clean(ppy, 0),
    }


def _parse_weights(raw, symbols) -> dict:
    """Turn weights (a list matching tickers, or a ticker -> weight dict) into normalised weights."""
    if raw is None:
        return {s: 1.0 / len(symbols) for s in symbols}
    if isinstance(raw, dict):
        w = {str(k).strip().upper(): float(v) for k, v in raw.items()}
    else:
        vals = [float(v) for v in raw]
        if len(vals) != len(symbols):
            raise ValueError(f"weights has {len(vals)} values but there are {len(symbols)} tickers")
        w = dict(zip(symbols, vals))
    unknown = [k for k in w if k not in symbols]
    if unknown:
        raise ValueError(f"weights given for tickers not requested: {', '.join(unknown)}")
    total = sum(w.values())
    if total == 0:
        raise ValueError("weights must not sum to zero")
    return {k: v / total for k, v in w.items()}


def _portfolio_stats(frames: dict, window: str, weights: dict, ppy: float) -> dict:
    """Correlation matrix and portfolio volatility over one window, on aligned dates."""
    import numpy as np
    import pandas as pd

    # Keep only dates where every ticker traded, then take returns, so each
    # return covers the same interval for all tickers.
    closes = pd.DataFrame({s: _slice_window(df, window)["Close"] for s, df in frames.items()}).dropna()
    rets = _log_returns_frame(closes)
    if len(rets) < 2:
        return {"error": "not enough overlapping trading days across tickers"}
    syms = list(rets.columns)
    cov = rets.cov() * ppy
    w = np.array([weights.get(s, 0.0) for s in syms])
    w = w / w.sum() if w.sum() else w
    port_vol = float(np.sqrt(w @ cov.values @ w))
    stand_alone = np.sqrt(np.diag(cov.values))
    weighted_avg = float(w @ stand_alone)
    corr = rets.corr()
    return {
        "window": window,
        "overlapping_days": int(len(rets)),
        "weights": {s: _clean(float(x)) for s, x in zip(syms, w)},
        "portfolio_volatility_pct": _clean(port_vol * 100),
        "weighted_avg_volatility_pct": _clean(weighted_avg * 100),
        "diversification_ratio": _clean(weighted_avg / port_vol) if port_vol else None,
        "correlation_matrix": {a: {b: _clean(float(corr.loc[a, b])) for b in syms} for a in syms},
    }


@mcp.tool
def calculate_volatility_tool(
    tickers: Annotated[
        list[str] | str,
        Field(description=(
            "One or more Yahoo Finance ticker symbols, as a list or a comma-separated "
            "string. Max 25. Examples: 'AAPL', ['AAPL', 'MSFT'], '^GSPC' (S&P 500 index), "
            "'BTC-USD' (crypto), 'VOD.L' (London), 'EURUSD=X' (FX)."
        )),
    ],
    periods: Annotated[
        list[str] | str | None,
        Field(description=(
            "Lookback windows to measure volatility over, as a list or a comma-separated "
            "string, e.g. ['30d', '1y'] or '90d'. Valid: '5d' (last 5 sessions), '30d', "
            "'60d', '90d', '1y' (calendar days), 'max' (all history). '1d' has too few "
            "returns to measure. Default: 30d, 90d, 1y."
        )),
    ] = None,
    benchmark: Annotated[
        str | None,
        Field(description=(
            "Ticker to measure beta and correlation against. Default '^GSPC' (S&P 500). "
            "Use e.g. '^FTSE' for UK stocks, or an empty string to skip."
        )),
    ] = "^GSPC",
    weights: Annotated[
        list[float] | dict[str, float] | None,
        Field(description=(
            "Portfolio weights for 2+ tickers: a list in the same order as tickers, or a "
            "{ticker: weight} map. They are rescaled to sum to 1. Omit for equal weights."
        )),
    ] = None,
    adjusted: Annotated[
        bool,
        Field(description=(
            "True: prices are adjusted for splits and dividends (best for returns). "
            "False: raw traded prices."
        )),
    ] = True,
) -> str:
    """Calculate historical volatility and risk for one or more stocks, ETFs, indices, FX or crypto.

    Use this to compare how risky tickers are, check whether volatility is
    unusually high or low right now, or measure a portfolio's volatility and
    diversification. Pass all tickers in one call (max 25).

    Returns a JSON string. Each entry in ``results`` is keyed by ticker and holds:
      - windows: for each period, annualised volatility % (from daily log returns),
        daily volatility %, downside volatility % (falls only), Parkinson volatility %
        (from daily high/low ranges), best/worst day %, max drawdown %, and beta and
        correlation to the benchmark
      - current: EWMA volatility %, rolling 21-session volatility %, its percentile
        against the last 5 years, and a regime label (low / normal / high)
    With 2+ valid tickers, ``portfolio`` gives the correlation matrix and the
    portfolio's volatility over the longest requested window, with weighted
    average volatility and the diversification ratio (above 1 means diversification
    lowers risk).

    Volatility is annualised with the asset's own sessions per year (about 252 for
    stocks, 365 for crypto). Data is free, unofficial Yahoo Finance data. An unknown
    ticker gets {"error": ...} in its own entry and the others still return.
    """
    try:
        if not check_yfinance_requirements():
            return json.dumps({"error": "yfinance/pandas not installed. Run: pip install yfinance pandas"})
        symbols = _parse_tickers(tickers)
        if not symbols:
            return json.dumps({"error": "At least one ticker symbol is required (e.g. 'AAPL' or ['AAPL','MSFT'])"})
        if len(symbols) > MAX_TICKERS:
            return json.dumps({"error": f"Too many tickers ({len(symbols)}); maximum is {MAX_TICKERS}"})
        try:
            windows = _parse_windows(periods) if periods not in (None, "", []) else list(DEFAULT_VOL_WINDOWS)
            w_map = _parse_weights(weights, symbols)
        except (ValueError, TypeError) as e:
            return json.dumps({"error": str(e)})

        # Benchmark returns, fetched once and shared by every ticker.
        bench = (benchmark or "").strip().upper() or None
        bench_close, bench_note = None, None
        if bench:
            try:
                bdf = _fetch_history(bench, bool(adjusted))
                if bdf is None or bdf.empty:
                    bench_note = f"benchmark {bench} returned no data; beta skipped"
                else:
                    bdf = bdf.dropna(subset=["Close"]).sort_index()
                    bdf.index = _to_dates(bdf.index)
                    bdf = bdf[~bdf.index.duplicated(keep="last")]
                    bench_close = bdf["Close"]
            except Exception as e:
                bench_note = f"benchmark {bench} failed: {e}; beta skipped"

        results, frames, ppys = {}, {}, {}
        for sym in symbols:
            try:
                df = _fetch_history(sym, bool(adjusted))
            except Exception as e:
                results[sym] = {"error": f"failed to fetch history: {e}"}
                continue
            if df is None or df.empty:
                results[sym] = {"error": "no price data found (invalid or delisted ticker?)"}
                continue
            df = df.dropna(subset=["Close"]).sort_index()
            # Compare dates, not exchange timestamps, so tickers on different
            # exchanges and time zones line up with each other and the benchmark.
            df.index = _to_dates(df.index)
            df = df[~df.index.duplicated(keep="last")]
            if len(df) < 3:
                results[sym] = {"error": "not enough price history"}
                continue
            frames[sym] = df
            ppys[sym] = _periods_per_year(df)
            entry = {"last_date": _date(df.index[-1]), "windows": {}}
            for w in windows:
                try:
                    entry["windows"][w] = _vol_window_stats(_slice_window(df, w), ppys[sym], bench_close)
                except Exception as e:
                    entry["windows"][w] = {"error": str(e)}
            try:
                entry["current"] = _vol_regime(df, ppys[sym])
            except Exception as e:
                entry["current"] = {"error": str(e)}
            results[sym] = entry

        payload = {
            "source": "Yahoo Finance via yfinance (free, delayed/unofficial data)",
            "prices": "split/dividend adjusted" if adjusted else "raw (unadjusted)",
            "method": "standard deviation of daily log returns, annualised by sqrt(sessions per year)",
            "benchmark": bench if bench_close is not None else None,
            "periods": windows,
            "results": results,
        }
        if bench_note:
            payload["benchmark_note"] = bench_note

        if len(frames) >= 2:
            # Longest requested window gives the most stable correlations.
            order = ["5d", "1d", "30d", "60d", "90d", "1y", "max"]
            longest = max(windows, key=order.index)
            valid_w = {s: w_map.get(s, 0.0) for s in frames}
            if sum(valid_w.values()) == 0:
                payload["portfolio"] = {"error": "all weighted tickers failed to load"}
            else:
                total = sum(valid_w.values())
                valid_w = {s: v / total for s, v in valid_w.items()}
                ppy = min(ppys[s] for s in frames)  # shared calendar: fewest sessions
                try:
                    payload["portfolio"] = _portfolio_stats(frames, longest, valid_w, ppy)
                    if weights is None:
                        payload["portfolio"]["weighting"] = "equal (no weights given)"
                except Exception as e:
                    payload["portfolio"] = {"error": str(e)}

        errors = [s for s, r in results.items() if "error" in r]
        if errors and len(errors) == len(symbols):
            payload["error"] = f"No data retrieved for: {', '.join(errors)}"
        return json.dumps(payload, default=str)
    except Exception as e:
        logger.exception("calculate_volatility tool failed")
        return json.dumps({"error": f"Unexpected error: {e}"})

def build_daily(df) -> dict:
    """Per-session candle and volume measures for a daily OHLCV DataFrame.

    A Python helper for analysis code, not an MCP tool, because it takes a
    DataFrame. Every list is the same length as ``df`` and lines up with
    ``date``. Where a value can't be computed (the first session has no previous
    close, the first 20 have no full volume history, or high == low) it is NaN.

    * ``volatility``           -- high-low range as a fraction of the close, (H - L) / C
    * ``parkinson_volatility`` -- one-session Parkinson estimate, ln(H/L) / sqrt(4 ln 2).
                                  Square, average and take the root to get a period figure
    * ``body_ratio``           -- |C - O| / (H - L): 1 is all body, 0 is a doji
    * ``overnight_return``     -- open vs the previous close, O / C_prev - 1
    * ``intraday_return``      -- close vs open, C / O - 1
    * ``vol_20w_breakout``     -- volume / the average volume of the *previous* 20
                                  sessions (the key name is historical: it is days, not weeks)
    * ``date``                 -- timezone-free session timestamps
    """
    nan = float("nan")
    parkinson_scale = 1.0 / math.sqrt(4.0 * math.log(2.0))
    out = {VOLATILITY: [], PARKINSON_VOLATILITY: [], BODY_RATIO: [],
           OVERNIGHT_RETURN: [], INTRADAY_RETURN: [], VOL_20W_BREAKOUT: [], DATE: []}
    volumes = []
    prev_close = None
    for ts, r in df.iterrows():
        h, l, o, c, v = (float(r["High"]), float(r["Low"]), float(r["Open"]),
                         float(r["Close"]), float(r["Volume"]))
        rng = h - l
        out[DATE].append(ts.to_pydatetime().replace(tzinfo=None))
        out[VOLATILITY].append(rng / c if c else nan)
        out[PARKINSON_VOLATILITY].append(math.log(h / l) * parkinson_scale if h > 0 and l > 0 else nan)
        out[BODY_RATIO].append(abs(c - o) / rng if rng > 0 else nan)
        out[INTRADAY_RETURN].append(c / o - 1 if o else nan)
        out[OVERNIGHT_RETURN].append(o / prev_close - 1 if prev_close else nan)
        # Compare with the 20 sessions *before* today, so today's spike doesn't
        # inflate its own baseline.
        if len(volumes) >= 20:
            base = sum(volumes[-20:]) / 20
            out[VOL_20W_BREAKOUT].append(v / base if base > 0 else nan)
        else:
            out[VOL_20W_BREAKOUT].append(nan)
        volumes.append(v)
        prev_close = c
    return out


# --- Return-mean comparison tool ---

# With the usual normal critical values, the Newey-West HAC test is overconfident
# in short windows: at a nominal 5% it flagged 7-11% of equal-mean pairs in
# simulations of 30-60 sessions, even for iid normal returns. The block bootstrap
# over-rejected by the same amount, so it can't be the fix. The "fixed-b" critical
# values of Kiefer & Vogelsang (2005) correct this: they grow with b = bandwidth /
# window length. In the same simulations (iid, fat-tailed, GARCH, AR(1) returns;
# n = 30, 60, 250) they kept false positives at 3.4-4.7%. They are slightly
# conservative here because the statistic pools two independent variance estimates.
MAX_BOOTSTRAP_REPS = 20000
Z_975 = 1.959963984540054


def _fixed_b_cv(b: float) -> float:
    """Kiefer-Vogelsang (2005) fixed-b 97.5% critical value for the Bartlett kernel.

    Cubic fit in b = (lags + 1) / T, valid for 0 < b <= 1. Equals 1.96 as b -> 0.
    """
    b = min(max(b, 0.0), 1.0)
    return 1.96 + 2.9694 * b + 0.4160 * b ** 2 - 0.5324 * b ** 3


def _validate_period(period, n_rows):
    """Validate a [start_index, end_index] row range; negatives count back from the end."""
    try:
        start, end = period
    except (TypeError, ValueError):
        raise ValueError("period must be [start_index, end_index]")
    if isinstance(start, bool) or isinstance(end, bool) or \
            not isinstance(start, (int, np.integer)) or not isinstance(end, (int, np.integer)):
        raise ValueError("period indices must be integers")
    start, end = int(start), int(end)
    # Negative indices count back from the most recent row (-1 == last row).
    if start < 0:
        start += n_rows
    if end < 0:
        end += n_rows
    if not (0 <= start <= end < n_rows):
        raise ValueError(
            f"period [{start}, {end}] out of range for {n_rows} rows "
            f"(need 0 <= start <= end < {n_rows}; negatives count back from the end)"
        )
    return start, end


def _resolve_period(period, dates, name: str):
    """Turn a period given as row indices and/or dates into a validated (start, end) row range.

    Accepts [start, end] or a "start,end" string. Each end may be a row index
    (int or "-250") or a date ("2026-09-25"). A start date snaps forward to the
    first session on or after it; an end date snaps back to the last session on
    or before it.
    """
    import pandas as pd

    if isinstance(period, str):
        period = [p.strip() for p in period.split(",")]
    if not isinstance(period, (list, tuple)) or len(period) != 2:
        raise ValueError(f"{name} must be [start, end] (row indices or YYYY-MM-DD dates)")
    resolved = []
    used_dates = False
    for pos, item in enumerate(period):
        if isinstance(item, str):
            text = item.strip()
            if re.fullmatch(r"[+-]?\d+", text):
                # A bare 4-digit number like "2021" is ambiguous: year or row index?
                if re.fullmatch(r"(19|20)\d\d", text):
                    raise ValueError(f"{name}: {item!r} is ambiguous. Use a full date such as "
                                     f"'{text}-01-01', or the number {text} (not a string) for a row index")
                item = int(text)
            else:
                try:
                    day = pd.Timestamp(text)
                except (ValueError, TypeError):
                    day = pd.NaT
                if pd.isna(day):  # pd.Timestamp("") gives NaT rather than raising
                    raise ValueError(f"{name}: {item!r} is neither a row index nor a date (YYYY-MM-DD)")
                day = day.normalize()
                if day.tzinfo is not None:
                    day = day.tz_localize(None)
                used_dates = True
                if pos == 0:
                    item = int(dates.searchsorted(day, side="left"))
                else:
                    item = int(dates.searchsorted(day, side="right")) - 1
                if not 0 <= item < len(dates):
                    raise ValueError(f"{name}: no trading session in range for {period[pos]!r} "
                                     f"(data covers {_date(dates[0])} to {_date(dates[-1])})")
        resolved.append(item)
    if used_dates and all(isinstance(x, int) for x in resolved) and resolved[1] >= 0 \
            and resolved[0] == resolved[1] + 1:
        # Both ends snapped into the same gap with no sessions, e.g. a weekend or
        # holiday: the start moved forward past the end, which moved back.
        raise ValueError(f"{name}: there are no trading sessions between {period[0]!r} and {period[1]!r}")
    try:
        return _validate_period(resolved, len(dates))
    except ValueError as e:
        raise ValueError(f"{name}: {e}")


def _block_size(block_size, n):
    """Bootstrap block length: round(n^(1/3)) by default, clamped to [1, n]."""
    if block_size is None:
        block_size = int(round(n ** (1.0 / 3.0)))
    return max(1, min(int(block_size), n))


def _finite(obj):
    """Recursively replace NaN/inf with None so the result is valid JSON."""
    if isinstance(obj, dict):
        return {k: _finite(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_finite(v) for v in obj]
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


def _compare_return_means(symbol, period1, period2, log=False, maxlags=None, alpha=0.05,
                          bootstrap_reps=1000, block_size=None, seed=None) -> dict:
    """Implementation of ``compare_return_means``. Returns a dict; raises ValueError/RuntimeError."""
    try:
        import statsmodels.api as sm
        from arch.bootstrap import MovingBlockBootstrap
        from scipy import stats  # installed with statsmodels
    except ImportError as e:
        raise RuntimeError(f"{e.name or 'statsmodels/arch'} is not installed. "
                           "Run: pip install statsmodels arch") from e

    symbols = _parse_tickers(symbol)
    if len(symbols) != 1:
        raise ValueError("symbol must be exactly one ticker, e.g. 'AAPL'")
    sym = symbols[0]
    try:
        alpha = float(alpha)
    except (TypeError, ValueError):
        raise ValueError("alpha must be a number between 0 and 1, e.g. 0.05")
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between 0 and 1 (exclusive), e.g. 0.05")
    bootstrap_reps = int(bootstrap_reps or 0)
    if not 0 <= bootstrap_reps <= MAX_BOOTSTRAP_REPS:
        raise ValueError(f"bootstrap_reps must be between 0 and {MAX_BOOTSTRAP_REPS}")
    if maxlags is not None and int(maxlags) < 0:
        raise ValueError("maxlags must be 0 or more")
    if block_size is not None and int(block_size) < 1:
        raise ValueError("block_size must be 1 or more")

    df = yfinance_stock_dataframes([sym], periods=["max"], adjusted=True)[sym]["max"]
    dates = _to_dates(df.index)
    close = df["Close"]
    # Row i's return is the move from row i-1's close to row i's close.
    returns = np.log(close).diff() if log else close.pct_change()

    s1, e1 = _resolve_period(period1, dates, "period1")
    s2, e2 = _resolve_period(period2, dates, "period2")
    if s1 <= e2 and s2 <= e1:
        raise ValueError(f"periods overlap: rows [{s1}, {e1}] ({_date(dates[s1])} to {_date(dates[e1])}) "
                         f"and [{s2}, {e2}] ({_date(dates[s2])} to {_date(dates[e2])})")

    sample1 = returns.iloc[s1:e1 + 1].dropna().to_numpy()
    sample2 = returns.iloc[s2:e2 + 1].dropna().to_numpy()
    if len(sample1) < 2 or len(sample2) < 2:
        raise ValueError("each period needs at least 2 returns to compare means")
    if sample1.std() == 0 and sample2.std() == 0:
        raise ValueError("prices did not move in either period, so there is nothing to test")

    r = np.concatenate([sample1, sample2])
    dummy = np.concatenate([np.zeros(len(sample1)), np.ones(len(sample2))])
    n = len(r)
    if maxlags is None:
        maxlags = int(np.floor(4 * (n / 100.0) ** (2.0 / 9.0)))  # Newey-West (1994) plug-in rule
    maxlags = int(maxlags)
    shorter = min(len(sample1), len(sample2))
    if maxlags + 1 > shorter:
        # The fixed-b critical values only cover a lag window up to the period length.
        raise ValueError(f"maxlags must be less than the shorter period's {shorter} returns; "
                         f"got {maxlags}")
    fit = sm.OLS(r, sm.add_constant(dummy)).fit(cov_type="HAC", cov_kwds={"maxlags": maxlags})
    mean_diff = float(fit.params[1])
    hac_se = float(fit.bse[1])
    p_value_unadjusted = float(fit.pvalues[1])

    # Fixed-b adjustment: widen the HAC standard error by cv(b) / 1.96, where b uses
    # the shorter period (the larger, more cautious b). Exact at alpha = 0.05; at
    # other levels the same widening factor is applied to normal critical values.
    fixed_b = (maxlags + 1) / shorter
    fixed_b_factor = _fixed_b_cv(fixed_b) / Z_975
    se = hac_se * fixed_b_factor
    t_stat = mean_diff / se if se > 0 else float("nan")
    p_value = float(2 * stats.norm.sf(abs(t_stat))) if se > 0 else float("nan")
    half_width = stats.norm.ppf(1 - alpha / 2) * se
    ci = (mean_diff - half_width, mean_diff + half_width)

    boot = None
    if bootstrap_reps > 0:
        b1 = _block_size(block_size, len(sample1))
        b2 = _block_size(block_size, len(sample2))
        seed2 = None if seed is None else int(seed) + 1
        m1 = MovingBlockBootstrap(b1, sample1, seed=seed).apply(lambda x: x.mean(), reps=bootstrap_reps)[:, 0]
        m2 = MovingBlockBootstrap(b2, sample2, seed=seed2).apply(lambda x: x.mean(), reps=bootstrap_reps)[:, 0]
        diffs = m2 - m1
        boot = {
            "reps": bootstrap_reps,
            "block_size": [b1, b2],
            "ci": [float(np.percentile(diffs, 100 * alpha / 2)),
                   float(np.percentile(diffs, 100 * (1 - alpha / 2)))],
        }

    ppy = _periods_per_year(df)

    def _sharpe(x):
        sd = x.std(ddof=1)
        return float(x.mean() / sd * np.sqrt(ppy)) if sd > 0 else None

    mean1, mean2 = float(sample1.mean()), float(sample2.mean())
    return_type = "log" if log else "arithmetic"
    significant = bool(p_value < alpha)

    if boot is not None:
        blo, bhi = boot["ci"]
        significant_bootstrap = not (blo <= 0 <= bhi)
        agree = significant_bootstrap == significant
        boot_txt = (f" Block-bootstrap CI [{blo:.4%}, {bhi:.4%}] "
                    f"{'excludes' if significant_bootstrap else 'includes'} zero")
        if agree:
            boot_txt += ", agreeing."
        else:
            boot_txt += ", disagreeing, so treat the result as borderline."
    else:
        significant_bootstrap = None
        agree = None
        boot_txt = " Bootstrap cross-check skipped."

    d1 = [_date(dates[s1]), _date(dates[e1])]
    d2 = [_date(dates[s2]), _date(dates[e2])]
    level = f"{alpha * 100:g}%"            # 0.025 -> "2.5%", not a rounded "2%"
    confidence = f"{(1 - alpha) * 100:g}%"
    summary = (
        f"{sym}: mean daily {return_type} return was {mean1:.4%} in period 1 ({d1[0]} to {d1[1]}, "
        f"{len(sample1)} returns) vs {mean2:.4%} in period 2 ({d2[0]} to {d2[1]}, {len(sample2)} returns). "
        f"Difference (period 2 - period 1) {mean_diff:+.4%}, {confidence} CI "
        f"[{ci[0]:.4%}, {ci[1]:.4%}], p={p_value:.4f} (HAC, fixed-b adjusted). The difference "
        f"{'is' if significant else 'is not'} statistically significant at the {level} level."
        + boot_txt
    )

    result = {
        "symbol": sym,
        "period1": [s1, e1], "period2": [s2, e2],
        "period1_dates": d1, "period2_dates": d2,
        "return_type": return_type,
        "n1": len(sample1), "n2": len(sample2),
        "mean1": mean1, "mean2": mean2,
        "std1": float(sample1.std(ddof=1)), "std2": float(sample2.std(ddof=1)),
        "sharpe1": _sharpe(sample1), "sharpe2": _sharpe(sample2),
        "annualization_periods": int(ppy),
        "mean_diff": mean_diff,
        "se": se,
        "t_stat": t_stat,
        "p_value": p_value,
        "ci_hac": [float(ci[0]), float(ci[1])],
        "hac_se_unadjusted": hac_se,
        "p_value_unadjusted": p_value_unadjusted,
        "fixed_b": fixed_b,
        "fixed_b_factor": fixed_b_factor,
        "maxlags": maxlags,
        "significant": significant,
        "significant_bootstrap": significant_bootstrap,
        "tests_agree": agree,
        "summary": summary,
        "bootstrap": boot,
    }
    # NaN/inf are not valid JSON; report them as null.
    return {k: _finite(v) for k, v in result.items()}


@mcp.tool
def compare_return_means(
    symbol: Annotated[
        str,
        Field(description="One Yahoo Finance ticker, e.g. 'AAPL', 'MSFT', '^GSPC', 'BTC-USD'."),
    ],
    period1: Annotated[
        list[int | str] | str,
        Field(description=(
            "First period as [start, end], both inclusive. Each end is a date 'YYYY-MM-DD' "
            "or a session index into the full daily history, where negatives count back "
            "from the latest session (-1 = latest). Examples: ['2025-01-01', '2025-06-30'], "
            "[-60, -31], '-60,-31'."
        )),
    ],
    period2: Annotated[
        list[int | str] | str,
        Field(description="Second period, same format as period1. Must not overlap period1."),
    ],
    log: Annotated[
        bool,
        Field(description="True: compare log returns. False (default): simple (arithmetic) returns."),
    ] = False,
    maxlags: Annotated[
        int | None,
        Field(description=(
            "Newey-West lags; must be less than the shorter period's length. "
            "Default: the plug-in rule floor(4*(N/100)^(2/9))."
        )),
    ] = None,
    alpha: Annotated[
        float,
        Field(description=(
            "Significance level, between 0 and 1. Default 0.05 (95% confidence). The "
            "small-sample (fixed-b) correction is exact at 0.05 and approximate at other levels."
        )),
    ] = 0.05,
    bootstrap_reps: Annotated[
        int,
        Field(description=(
            f"Block-bootstrap repetitions for the cross-check (0-{MAX_BOOTSTRAP_REPS}). "
            f"Default 1000. 0 skips it, which is faster and doesn't change the verdict."
        )),
    ] = 1000,
    block_size: Annotated[
        int | None,
        Field(description="Bootstrap block length in sessions. Default round(n^(1/3)) per period."),
    ] = None,
    seed: Annotated[
        int | None,
        Field(description="Random seed, for a reproducible bootstrap."),
    ] = None,
) -> str:
    """Test whether a ticker's average daily return differed between two periods.

    Use this to ask, for example, "did AAPL do better after the earnings call
    than before?" or "were returns higher this quarter than last?". Prices are
    adjusted for dividends and splits, so returns are total returns.

    Method, chosen to cope with volatility clustering, fat tails and autocorrelation:
      * Regress returns on a period dummy with Newey-West HAC standard errors.
        The coefficient is exactly mean2 - mean1.
      * Widen the standard error with Kiefer-Vogelsang "fixed-b" critical values.
        Without this the test reports too many false differences on short
        windows (about 8% instead of 5% at 30 sessions). ``significant`` and
        ``p_value`` use the adjusted test; the unadjusted figures are also returned.
      * Cross-check with a moving-block bootstrap within each period.
        ``tests_agree`` says whether it reached the same verdict. It is only a
        cross-check: on short windows it is as overconfident as the unadjusted test.

    A period's returns are the moves *into* each of its sessions, so period
    [start, end] includes the move from the session before ``start``.

    Returns a JSON string with the period dates, n, mean, std and Sharpe ratio
    (annualised, zero risk-free rate) per period, the difference with its HAC
    standard error, t-stat, p-value and confidence interval, the bootstrap CI,
    and a plain-English ``summary``. Errors come back as {"error": "..."}.
    """
    try:
        result = _compare_return_means(symbol, period1, period2, log=log, maxlags=maxlags,
                                       alpha=alpha, bootstrap_reps=bootstrap_reps,
                                       block_size=block_size, seed=seed)
        return json.dumps(result)
    except (ValueError, RuntimeError) as e:
        return json.dumps({"error": str(e)})
    except Exception as e:
        logger.exception("compare_return_means tool failed")
        return json.dumps({"error": f"Unexpected error: {e}"})


if __name__ == "__main__":
    # Serve over streamable HTTP on port 8000 (endpoint http://localhost:8000/mcp).
    # Use mcp.run() instead for stdio, if the client launches this script itself.
    mcp.run(transport="http", port=8000)
