import sys
sys.path.insert(0,"../tools")
import math
import numpy as np
import pandas as pd
import fastmcp as mcp
import yfinance_stock_tool as stock

VOLATILITY = "volatility"
PARKINSON_VOLATILITY = "parkinson_volatility"
BODY_RATIO = "body_ratio"
OVERNIGHT_RETURN = "overnight_return"
INTRADAY_RETURN = "intraday_return"
VOL_20W_BREAKOUT = "vol_20w_breakout"
DATE = "date"

def find_week_data(week:list)->dict:
    hw = []
    lw = []
    ow = []
    cw = []
    vw = []
    for d in week:
        hw.append(d["high"])
        lw.append(d["low"])
        ow.append(d["open"])
        cw.append(d["close"])
        vw.append(d["volume"])

    
    return {
        "hw_max":max(hw),
        "hw_min": min(hw),
        "lw_max":max(lw),
        "lw_min": min(lw),
        "ow_max":max(ow),
        "ow_min": min(ow),
        "cw_max": max(cw),
        "cw_min": min(cw),
        "vw_max": max(vw),
        "vw_min": min(vw)

    }



def build_daily(df)->dict:
    d_volatility = []
    d_parkinson_v = []
    d_body_ratio = []
    d_overnight_ret = []
    d_intraday = []
    d_vol_20w_breakout = []

    vol = []
    date = []
    prev_close = 0
    prev_open = 0
    idx = 1
    for ts, r in df.iterrows():
        h = r["High"]
        l = r["Low"]
        o = r["Open"]
        c = r["Close"]
        v = r["Volume"]
        vol.append(v)
        date.append(ts.to_pydatetime().replace(tzinfo=None))

        # Daily Volatility
        d_volatility.append((h-l)/c)

        # Daily Parkinsons Volatility
        d_parkinson_v.append(math.log(h/l))

        #Body Ratio
        d_body_ratio.append(abs(c-o)/(h-l))

        #Intraday Returns
        d_intraday.append((c/o)-1)

        #Overnight Returns
        if prev_close > 0:
            d_overnight_ret.append((o/prev_close-1))

        prev_close = c
        prev_open = o

        
        #20 day volume breakout
        if idx > 20:
           d_vol_20w_breakout.append(v/np.average(vol[-20:]))

        idx +=1

    return {
        VOLATILITY: d_volatility,
        PARKINSON_VOLATILITY: d_parkinson_v,
        BODY_RATIO: d_body_ratio,
        OVERNIGHT_RETURN: d_overnight_ret,
        INTRADAY_RETURN: d_intraday,
        VOL_20W_BREAKOUT: d_vol_20w_breakout,
        DATE: date
    }


def _validate_period(period, n_rows):
    try:
        start, end = period
    except (TypeError, ValueError):
        raise ValueError("period must be [start_index, end_index]")
    if not isinstance(start, (int, np.integer)) or not isinstance(end, (int, np.integer)):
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


def _block_size(block_size, n):
    if block_size is None:
        block_size = int(round(n ** (1.0 / 3.0)))
    return max(1, min(int(block_size), n))

@mcp.tool
def compare_return_means(symbol, period1, period2, *, log=False, maxlags=None,
                         alpha=0.05, bootstrap_reps=1000, block_size=None, seed=None):
    """Compare the mean total return of two non-overlapping windows of ``symbol``.

    Robust to volatility clustering, fat tails and serial correlation:
      * Dividend/split-adjusted close (total return). Arithmetic returns by default,
        log returns with ``log=True``; the two are never mixed.
      * Stack both windows and fit ``r_t = a + b*D_t`` (D=0 in period1, D=1 in
        period2) with Newey-West HAC standard errors (statsmodels). ``b`` is the
        exact difference in means; its HAC t-stat, p-value and CI are reported.
      * Cross-check with a moving-block bootstrap (arch) resampled within each
        period to preserve short-run dependence; reports a CI for the difference.
      * Per-period std and annualized Sharpe (sqrt(252), daily) for risk context.

    period1/period2 are [start_index, end_index] row indices (inclusive) into the
    full daily history. Negative indices count back from the most recent row
    (-1 == last row), e.g. [-500, -250] is the window 500-to-250 sessions back.
    Raises ValueError if a range is invalid or the periods overlap.
    ``maxlags`` defaults to the plug-in rule floor(4*(N/100)^(2/9)); ``block_size``
    defaults to round(n^(1/3)) per period. Set ``bootstrap_reps=0`` to skip the bootstrap.

    Also returns ``significant`` (HAC p-value < alpha), ``significant_bootstrap``
    (bootstrap CI excludes 0; None if skipped) and a human-readable ``summary``.
    """
    import statsmodels.api as sm
    from arch.bootstrap import MovingBlockBootstrap

    df = stock.yfinance_stock_dataframes([symbol], periods=["max"], adjusted=True)[symbol]["max"]
    close = df["Close"]
    returns = np.log(close).diff() if log else close.pct_change()

    s1, e1 = _validate_period(period1, len(df))
    s2, e2 = _validate_period(period2, len(df))
    if s1 <= e2 and s2 <= e1:
        raise ValueError(f"periods overlap: [{s1}, {e1}] and [{s2}, {e2}]")

    sample1 = returns.iloc[s1:e1 + 1].dropna().to_numpy()
    sample2 = returns.iloc[s2:e2 + 1].dropna().to_numpy()
    if len(sample1) < 2 or len(sample2) < 2:
        raise ValueError("each period needs at least 2 returns to compare means")

    r = np.concatenate([sample1, sample2])
    dummy = np.concatenate([np.zeros(len(sample1)), np.ones(len(sample2))])
    n = len(r)
    if maxlags is None:
        maxlags = int(np.floor(4 * (n / 100.0) ** (2.0 / 9.0)))
    fit = sm.OLS(r, sm.add_constant(dummy)).fit(cov_type="HAC", cov_kwds={"maxlags": maxlags})
    ci = np.asarray(fit.conf_int(alpha=alpha))[1]

    boot = None
    if bootstrap_reps > 0:
        b1 = _block_size(block_size, len(sample1))
        b2 = _block_size(block_size, len(sample2))
        seed2 = None if seed is None else seed + 1
        m1 = MovingBlockBootstrap(b1, sample1, seed=seed).apply(lambda x: x.mean(), reps=bootstrap_reps)[:, 0]
        m2 = MovingBlockBootstrap(b2, sample2, seed=seed2).apply(lambda x: x.mean(), reps=bootstrap_reps)[:, 0]
        diffs = m2 - m1
        boot = {
            "reps": bootstrap_reps,
            "block_size": [b1, b2],
            "ci": [float(np.percentile(diffs, 100 * alpha / 2)),
                   float(np.percentile(diffs, 100 * (1 - alpha / 2)))],
        }

    def _sharpe(x):
        sd = x.std(ddof=1)
        return float(x.mean() / sd * np.sqrt(252)) if sd > 0 else None

    mean1 = float(sample1.mean())
    mean2 = float(sample2.mean())
    mean_diff = float(fit.params[1])
    p_value = float(fit.pvalues[1])
    return_type = "log" if log else "arithmetic"
    significant = bool(p_value < alpha)

    if boot is not None:
        blo, bhi = boot["ci"]
        significant_bootstrap = not (blo <= 0 <= bhi)
        if significant_bootstrap == significant:
            boot_txt = (
                f" The block-bootstrap CI [{blo:.4%}, {bhi:.4%}] "
                f"{'also excludes' if significant else 'also includes'} zero, "
                f"{'corroborating' if significant else 'consistent with'} the HAC result."
            )
        else:
            boot_txt = (
                f" However, the block-bootstrap CI [{blo:.4%}, {bhi:.4%}] "
                f"{'excludes' if significant_bootstrap else 'includes'} zero, conflicting with "
                f"the HAC verdict; treat the result as fragile."
            )
    else:
        significant_bootstrap = None
        boot_txt = " Bootstrap cross-check skipped."

    summary = (
        f"{symbol}: mean daily {return_type} return was {mean1:.4%} in period 1 [{s1}, {e1}] "
        f"vs {mean2:.4%} in period 2 [{s2}, {e2}]. Difference (period2 - period1) "
        f"{mean_diff:+.4%}, HAC {1 - alpha:.0%} CI [{ci[0]:.4%}, {ci[1]:.4%}], p={p_value:.4f}. "
        f"The difference {'is' if significant else 'is not'} statistically significant at the "
        f"{alpha:.0%} level." + boot_txt
    )

    return {
        "symbol": symbol,
        "period1": [s1, e1],
        "period2": [s2, e2],
        "return_type": return_type,
        "n1": len(sample1), "n2": len(sample2),
        "mean1": mean1, "mean2": mean2,
        "std1": float(sample1.std(ddof=1)), "std2": float(sample2.std(ddof=1)),
        "sharpe1": _sharpe(sample1), "sharpe2": _sharpe(sample2),
        "mean_diff": mean_diff,
        "hac_se": float(fit.bse[1]),
        "t_stat": float(fit.tvalues[1]),
        "p_value": p_value,
        "ci_hac": [float(ci[0]), float(ci[1])],
        "maxlags": maxlags,
        "significant": significant,
        "significant_bootstrap": significant_bootstrap,
        "summary": summary,
        "bootstrap": boot,
    }


if __name__ == "__main__":
    from matplotlib import pyplot as plt
    symbol = "MSFT"
    period = "max"
    # data = stock.yfinance_stock_dataframes([symbol], periods=[period])[symbol][period]
    # _data = data.iloc[-500:]
    # ind = build_daily(_data)
    # dates = ind[DATE]
    # plt.hist(ind[INTRADAY_RETURN], bins=30)
    # plt.hist(ind[OVERNIGHT_RETURN], bins=30)
    # #plt.plot(dates[-len(ind[VOL_20W_BREAKOUT]):], ind[VOL_20W_BREAKOUT])
    # plt.show()


    print(compare_return_means(symbol, [-60, -30], [-29, -1]))
