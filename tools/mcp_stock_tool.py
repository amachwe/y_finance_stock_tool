"""MCP server: Yahoo Finance stock prices, performance and technical indicators.

Exposes two MCP tools through FastMCP. They use the free Yahoo Finance data
behind the ``yfinance`` library, so no API key is needed. Yahoo's data is
unofficial and may be delayed by around 15 minutes.

* ``yfinance_stock_tool``       -- prices, performance and indicators (below)
* ``calculate_volatility_tool`` -- historical volatility, downside and Parkinson
  volatility, beta, the current volatility regime, and portfolio volatility with
  a correlation matrix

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
from datetime import timedelta
from typing import Annotated

from fastmcp import FastMCP
from pydantic import Field

mcp = FastMCP("stock_price")

logger = logging.getLogger(__name__)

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


if __name__ == "__main__":
    # Serve over streamable HTTP on port 8000 (endpoint http://localhost:8000/mcp).
    # Use mcp.run() instead for stdio, if the client launches this script itself.
    mcp.run(transport="http", port=8000)
