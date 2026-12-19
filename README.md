# yfinance_stock — Hermes tool

Gets prices, performance stats and technical indicators for one or more tickers from Yahoo Finance. It uses the free `yfinance` Python library, so you don't need an API key.

## Layout

```
y_finance_stock_tool/
├── tools/yfinance_stock_tool.py        # handler, schema, check_fn, registry.register()
├── tests/test_yfinance_stock_tool.py   # offline tests (network mocked)
├── requirements.txt
└── README.md
```

## What it returns (per ticker)

| Section        | Contents |
|----------------|----------|
| `latest`       | Last session's OHLCV, previous close, change and change % |
| `windows`      | For `1d`, `5d`, `30d`, `60d`, `90d`, `1y`, `max`: start/end close, change %, high/low (with dates), average close, average and total volume, annualized volatility, max drawdown, up/down sessions. `max` also has CAGR |
| `indicators`   | SMA 20/50/200, EMA 12/26, MACD/signal/histogram, RSI 14 with a signal, Bollinger Bands (20, 2σ), ATR 14, 52-week high/low, all-time high/low, price vs SMA %, SMA50/200 regime |
| `fundamentals` | Optional (`include_fundamentals`): market cap, P/E, EPS, dividend yield, beta, margins, analyst target, and similar fields |
| `rows`         | Optional (`include_rows`): daily OHLCV rows for each window, capped at `max_rows` |

How the windows are measured: `1d` and `5d` count trading sessions, like Yahoo's 1D/5D charts. `30d`, `60d`, `90d` and `1y` count calendar days back from the latest session. Prices are split- and dividend-adjusted by default; set `adjusted: false` for raw prices.

One bad ticker returns `{"error": ...}` for that ticker only. The top-level `error` is set only when every ticker fails.

## Installing into the Hermes repo

1. `pip install -r requirements.txt`
2. Copy `tools/yfinance_stock_tool.py` to `<hermes>/tools/yfinance_stock_tool.py`.
3. In `tools/registry.py`, add the module to `_TOOL_MODULES`:
   ```python
   _TOOL_MODULES: tuple[str, ...] = (
       ...
       "tools.yfinance_stock_tool",
   )
   ```
4. In `tools/toolsets.py`, add a toolset (or add `"yfinance_stock"` to `_HERMES_CORE_TOOLS`):
   ```python
   "finance": {
       "description": "Stock prices and market indicators (Yahoo Finance)",
       "tools": ["yfinance_stock"],
       "includes": []
   },
   ```
5. Run `just check`, then `hermes chat -q "Use the yfinance_stock tool for AAPL and MSFT"`.

You don't need to add anything to `OPTIONAL_ENV_VARS` because the tool has no API key.

## Example call

```json
{"tickers": ["AAPL", "MSFT", "^GSPC"], "periods": ["1d", "30d", "1y", "max"], "include_fundamentals": true}
```

## Tests

```
cd y_finance_stock_tool
python -m pytest tests -q
```
