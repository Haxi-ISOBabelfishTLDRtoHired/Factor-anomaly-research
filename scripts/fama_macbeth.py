#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Fama-MacBeth regressions of next-month returns on fundamental value factors.

Reads the panel produced by scripts/fetch_data.py:

  data/prices_monthly.csv        monthly OHLCV (adj_close drives returns)
  data/fundamentals_monthly.csv  month-end value metrics

For every month with cross-sectional data it regresses the next-month return on
the factor value across stocks, then summarises the resulting slope series: mean
slope, Newey-West standard error and a two-sided t-test. Writes:

  output/fama_macbeth_results.csv   one row per factor
  output/fama_macbeth_slopes.csv    monthly slopes, ready for plotting

Usage:
    python3 scripts/fama_macbeth.py
    python3 scripts/fama_macbeth.py --min-stocks 10 --winsorize 0.01
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUTPUT = ROOT / "output"

FACTORS = {
    "book_to_market": "BM",
    "earnings_yield": "EY",
    "fcf_yield": "FCF",
}


def load_prices() -> pd.DataFrame:
    path = DATA / "prices_monthly.csv"
    if not path.exists():
        raise SystemExit(f"missing {path}; run scripts/fetch_data.py first")
    px = pd.read_csv(path, parse_dates=["date"])
    px = px.dropna(subset=["adj_close"])
    px["month"] = px["date"].dt.to_period("M")
    return px.sort_values(["ticker", "date"])


def add_forward_returns(px: pd.DataFrame) -> pd.DataFrame:
    """Return in month t+1, attached to the signal month t."""
    out = []
    for ticker, group in px.groupby("ticker", sort=False):
        g = group.sort_values("date").copy()
        g["ret_next"] = g["adj_close"].shift(-1) / g["adj_close"] - 1.0
        out.append(g)
    panel = pd.concat(out, ignore_index=True)
    return panel[["ticker", "month", "date", "ret_next"]]


def load_fundamentals() -> pd.DataFrame:
    path = DATA / "fundamentals_monthly.csv"
    if not path.exists():
        raise SystemExit(f"missing {path}; run scripts/fetch_data.py first")
    fund = pd.read_csv(path, parse_dates=["date"])
    fund["month"] = fund["date"].dt.to_period("M")
    cols = ["ticker", "month"] + list(FACTORS)
    return fund[cols]


def build_sample(min_stocks: int) -> pd.DataFrame:
    prices = load_prices()
    returns = add_forward_returns(prices)
    fund = load_fundamentals()
    panel = fund.merge(returns, on=["ticker", "month"], how="inner")
    # keep only months where at least one value factor is populated
    panel = panel.dropna(subset=list(FACTORS), how="all")
    panel = panel.dropna(subset=["ret_next"])
    counts = panel.groupby("month")["ticker"].transform("size")
    panel = panel[counts >= min_stocks]
    return panel.sort_values(["month", "ticker"]).reset_index(drop=True)


def cross_section(y: np.ndarray, x: np.ndarray):
    """OLS of y on a constant and x; returns slope, intercept, r2."""
    if len(y) < 3 or np.nanstd(x) == 0:
        return None
    design = np.column_stack([np.ones_like(x), x])
    coef, *_ = np.linalg.lstsq(design, y, rcond=None)
    fitted = design @ coef
    ss_res = float(np.sum((y - fitted) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    return float(coef[1]), float(coef[0]), r2


def newey_west_se(series: np.ndarray, lag: int) -> float:
    """Standard error of the mean with Bartlett-kernel HAC correction."""
    x = np.asarray(series, dtype=float)
    t = len(x)
    if t < 2:
        return float("nan")
    e = x - x.mean()
    var = float(np.dot(e, e) / t)
    for j in range(1, min(lag, t - 1) + 1):
        gamma = float(np.dot(e[j:], e[:-j]) / t)
        var += 2.0 * (1.0 - j / (lag + 1.0)) * gamma
    var = max(var, 0.0)
    return math.sqrt(var / t)


def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction for the incomplete beta function (Lentz method)."""
    tiny = 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    d = tiny if abs(d) < tiny else d
    d = 1.0 / d
    h = d
    for m in range(1, 300):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = tiny if abs(d) < tiny else d
        c = 1.0 + aa / c
        c = tiny if abs(c) < tiny else c
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = tiny if abs(d) < tiny else d
        c = 1.0 + aa / c
        c = tiny if abs(c) < tiny else c
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-12:
            break
    return h


def _betai(a: float, b: float, x: float) -> float:
    """Regularised incomplete beta function I_x(a, b)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    log_front = (math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
                 + a * math.log(x) + b * math.log(1.0 - x))
    front = math.exp(log_front)
    if x < (a + 1.0) / (a + b + 2.0):
        return front * _betacf(a, b, x) / a
    return 1.0 - front * _betacf(b, a, 1.0 - x) / b


def t_pvalue(t_stat: float, df: int) -> float:
    """Two-sided p-value of a t statistic without scipy."""
    if df <= 0 or not math.isfinite(t_stat):
        return float("nan")
    x = df / (df + t_stat * t_stat)
    return _betai(df / 2.0, 0.5, x)


def default_lag(t: int) -> int:
    if t <= 0:
        return 0
    return max(0, int(math.floor(4.0 * (t / 100.0) ** (2.0 / 9.0))))


def winsorize(series: pd.Series, level: float) -> pd.Series:
    if level <= 0 or series.notna().sum() < 10:
        return series
    lo, hi = series.quantile([level, 1.0 - level])
    return series.clip(lo, hi)


def run_factor(panel: pd.DataFrame, column: str, min_stocks: int,
               winsor_level: float, lag: int | None) -> tuple[dict, pd.DataFrame]:
    data = panel.dropna(subset=[column, "ret_next"])
    rows = []
    for month, group in data.groupby("month", sort=True):
        g = group.copy()
        g[column] = winsorize(g[column], winsor_level)
        if len(g) < min_stocks or g[column].std(ddof=0) == 0:
            continue
        fit = cross_section(g["ret_next"].to_numpy(float), g[column].to_numpy(float))
        if fit is None:
            continue
        slope, intercept, r2 = fit
        rows.append({
            "month": str(month),
            "slope": slope,
            "intercept": intercept,
            "r2": r2,
            "n_stocks": len(g),
        })

    slopes = pd.DataFrame(rows)
    if slopes.empty:
        return {"factor": FACTORS[column], "n_months": 0}, slopes

    values = slopes["slope"].to_numpy(float)
    t = len(values)
    used_lag = default_lag(t) if lag is None else lag
    mean_slope = float(values.mean())
    se = newey_west_se(values, used_lag)
    t_stat = mean_slope / se if se and math.isfinite(se) and se > 0 else float("nan")
    p_value = t_pvalue(t_stat, t - 1)

    summary = {
        "factor": FACTORS[column],
        "column": column,
        "n_months": t,
        "avg_slope": mean_slope,
        "nw_se": se,
        "t_stat": t_stat,
        "p_value": p_value,
        "nw_lag": used_lag,
        "avg_r2": float(slopes["r2"].mean()),
        "share_positive": float((values > 0).mean()),
        "avg_stocks": float(slopes["n_stocks"].mean()),
        "avg_monthly_return_of_slope": mean_slope,
    }
    slopes["factor"] = FACTORS[column]
    return summary, slopes


def main() -> int:
    parser = argparse.ArgumentParser(description="Fama-MacBeth value factor regressions")
    parser.add_argument("--min-stocks", type=int, default=10,
                        help="minimum cross-section size for a monthly regression")
    parser.add_argument("--winsorize", type=float, default=0.0,
                        help="two-sided winsorisation level, e.g. 0.01 (default off)")
    parser.add_argument("--lag", type=int, default=None,
                        help="Newey-West lag; default floor(4*(T/100)^(2/9))")
    args = parser.parse_args()

    panel = build_sample(args.min_stocks)
    if panel.empty:
        raise SystemExit("no overlapping months between prices and fundamentals")

    months = sorted(panel["month"].unique())
    print(f"sample: {len(panel)} stock-months, {len(months)} months "
          f"({months[0]} .. {months[-1]}), {panel['ticker'].nunique()} tickers")

    summaries, slope_frames = [], []
    for column in FACTORS:
        summary, slopes = run_factor(panel, column, args.min_stocks,
                                     args.winsorize, args.lag)
        summaries.append(summary)
        if not slopes.empty:
            slope_frames.append(slopes)
        if summary["n_months"]:
            print(f"  {summary['factor']:>4}: months={summary['n_months']:>2} "
                  f"slope={summary['avg_slope']:+.5f} "
                  f"t={summary['t_stat']:+.2f} p={summary['p_value']:.4f}")
        else:
            print(f"  {summary['factor']:>4}: no usable months")

    OUTPUT.mkdir(parents=True, exist_ok=True)
    results = pd.DataFrame(summaries)
    results_path = OUTPUT / "fama_macbeth_results.csv"
    results.to_csv(results_path, index=False, float_format="%.6g")
    print(f"wrote {results_path}")

    if slope_frames:
        slopes_all = pd.concat(slope_frames, ignore_index=True)
        slopes_all = slopes_all[["month", "factor", "slope", "intercept",
                                 "r2", "n_stocks"]]
        slopes_path = OUTPUT / "fama_macbeth_slopes.csv"
        slopes_all.to_csv(slopes_path, index=False, float_format="%.6g")
        print(f"wrote {slopes_path} ({len(slopes_all)} rows)")

    return 0


if __name__ == "__main__":
    sys.exit(main())
