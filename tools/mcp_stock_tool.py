"""MCP server: Yahoo Finance stock prices, performance and technical indicators.

Exposes one MCP tool, ``yfinance_stock_tool``, through FastMCP. It uses the free
Yahoo Finance data behind the ``yfinance`` library, so it needs no API key.
Yahoo's data is unofficial and may be delayed by around 15 minutes.

For each ticker the tool downloads the full daily price history once and works out:

* ``latest``       -- the most recent trading session: OHLCV and change vs the previous close
* ``windows``      -- performance stats for 1d / 5d / 30d / 60d / 90d / 1y / max
* ``indicators``   -- technical indicators as of the latest session
                      (SMA, EMA, MACD, RSI, Bollinger Bands, ATR, 52-week and all-time range)
* ``fundamentals`` -- optional company and valuation data (market cap, P/E, dividend yield, ...)
* ``rows``         -- optional raw daily OHLCV rows for each requested window

Run it as a stdio MCP server with::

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


if __name__ == "__main__":
    # Default transport is stdio, which is what MCP clients launching this script expect.
    mcp.run()
