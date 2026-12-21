"""Yahoo Finance Stock Tool -- prices, performance and indicators for one or more tickers.

Uses the free Yahoo Finance data exposed by the ``yfinance`` Python library.
No API key is required.

For every ticker the tool fetches the full daily price history once and derives:

* ``latest``      -- most recent session (OHLCV, change vs previous close)
* ``windows``     -- performance stats for 1d / 5d / 30d / 60d / 90d / 1y / max
* ``indicators``  -- technical indicators computed on the latest data
                     (SMA, EMA, MACD, RSI, Bollinger Bands, ATR, 52-week range)
* ``fundamentals``-- optional company / valuation info (market cap, P/E, ...)
* ``rows``        -- optional raw daily OHLCV rows for each requested window
"""

import json
import logging
import math
from datetime import timedelta

logger = logging.getLogger(__name__)

TOOL_NAME = "yfinance_stock"
MAX_TICKERS = 25
DEFAULT_MAX_ROWS = 100
HARD_MAX_ROWS = 5000

# Window definitions.
#   "sessions" windows count trading sessions (like Yahoo's 1D / 5D charts).
#   "days" windows count calendar days back from the latest session.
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
    """Convert numpy/pandas scalars to JSON-safe Python values (NaN/inf -> None)."""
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
    return ts.date().isoformat() if hasattr(ts, "date") else str(ts)


def _parse_tickers(raw) -> list:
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
    if raw in (None, "", []):
        return list(ALL_WINDOWS)
    if isinstance(raw, str):
        raw = raw.split(",")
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
    running_max = close.cummax()
    dd = close / running_max - 1.0
    return float(dd.min()) * 100.0


def _window_stats(win, window: str) -> dict:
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
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    rs = gain / loss
    return 100 - 100 / (1 + rs)


def _indicators(df) -> dict:
    close, high, low = df["Close"], df["High"], df["Low"]
    last = float(close.iloc[-1])

    def last_of(series):
        return _clean(series.iloc[-1]) if len(series) else None

    sma = {n: close.rolling(n).mean() for n in (20, 50, 200)}
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    signal = macd.ewm(span=9, adjust=False).mean()
    bb_mid = sma[20]
    bb_std = close.rolling(20).std()
    prev_close = close.shift(1)
    tr = (high - low).to_frame("hl")
    tr["hc"] = (high - prev_close).abs()
    tr["lc"] = (low - prev_close).abs()
    atr = tr.max(axis=1).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()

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
    """Fetch full daily history for a ticker. Separated for easy mocking in tests."""
    import yfinance as yf
    return yf.Ticker(ticker).history(period="max", interval="1d", auto_adjust=adjusted, actions=False)


def _fetch_info(ticker: str) -> dict:
    import yfinance as yf
    return yf.Ticker(ticker).info or {}


def _analyze_ticker(ticker, windows, include_indicators, include_fundamentals,
                    include_rows, max_rows, adjusted) -> dict:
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


# --- Handler ---

def yfinance_stock_tool(tickers, periods=None, include_indicators: bool = True,
                        include_fundamentals: bool = False, include_rows: bool = False,
                        max_rows: int = DEFAULT_MAX_ROWS, adjusted: bool = True) -> str:
    """Retrieve prices and indicators for one or more tickers. Returns a JSON string."""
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
        logger.exception("yfinance_stock tool failed")
        return json.dumps({"error": f"Unexpected error: {e}"})


# --- Pandas data accessor ---

def yfinance_stock_dataframes(symbols, periods=None, adjusted: bool = True) -> dict:
    """Return raw daily OHLCV data as pandas DataFrames for a list of symbols and periods.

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


# --- Schema ---

YFINANCE_STOCK_SCHEMA = {
    "name": TOOL_NAME,
    "description": (
        "Get stock/ETF/index/crypto prices and indicators from Yahoo Finance (free, no API key) "
        "for one ticker or a list of tickers. Returns the latest quote, performance stats "
        "(change %, high/low, avg volume, volatility, max drawdown) for the last 1 day, 5 days, "
        "30/60/90 days, 1 year and all history, plus technical indicators "
        "(SMA 20/50/200, EMA 12/26, MACD, RSI 14, Bollinger Bands, ATR 14, 52-week and all-time "
        "high/low). Optionally returns fundamentals (market cap, P/E, dividend yield, beta, ...) "
        "and raw daily OHLCV rows."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "tickers": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Ticker symbols, e.g. ['AAPL'] or ['AAPL','MSFT','^GSPC','BTC-USD','VOD.L']. Max 25.",
            },
            "periods": {
                "type": "array",
                "items": {"type": "string", "enum": ALL_WINDOWS},
                "description": "Windows to summarise. Default: all of 1d, 5d, 30d, 60d, 90d, 1y, max.",
            },
            "include_indicators": {
                "type": "boolean",
                "description": "Include technical indicators (default: true).",
                "default": True,
            },
            "include_fundamentals": {
                "type": "boolean",
                "description": "Include company/valuation fundamentals such as market cap, P/E, dividend yield (default: false; slower).",
                "default": False,
            },
            "include_rows": {
                "type": "boolean",
                "description": "Include raw daily OHLCV rows per requested window, capped at max_rows most-recent rows (default: false).",
                "default": False,
            },
            "max_rows": {
                "type": "integer",
                "description": f"Max daily rows per window when include_rows is true (default {DEFAULT_MAX_ROWS}, max {HARD_MAX_ROWS}).",
                "default": DEFAULT_MAX_ROWS,
            },
            "adjusted": {
                "type": "boolean",
                "description": "Use split/dividend-adjusted prices (default: true).",
                "default": True,
            },
        },
        "required": ["tickers"],
    },
}


# --- Registration ---

def _handle_yfinance_stock(args: dict, **kw) -> str:
    args = args or {}
    return yfinance_stock_tool(
        tickers=args.get("tickers", args.get("ticker")),
        periods=args.get("periods"),
        include_indicators=args.get("include_indicators", True),
        include_fundamentals=args.get("include_fundamentals", False),
        include_rows=args.get("include_rows", False),
        max_rows=args.get("max_rows", DEFAULT_MAX_ROWS),
        adjusted=args.get("adjusted", True),
    )


try:
    from tools.registry import registry
except ImportError:  # running standalone (outside the Hermes repo)
    registry = None

if registry is not None:
    registry.register(
        name=TOOL_NAME,
        toolset="finance",
        schema=YFINANCE_STOCK_SCHEMA,
        handler=_handle_yfinance_stock,
        check_fn=check_yfinance_requirements,
        requires_env=[],
    )
