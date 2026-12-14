#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Fetch monthly prices and fundamental value metrics for US equities.

Downloads monthly OHLCV plus financial statements via yfinance, derives
book-to-market and value yields, and writes tidy CSVs into data/:

  prices_monthly.csv        date, ticker, open, high, low, close, adj_close, volume
  fundamentals_monthly.csv  month-end market cap and value metrics
  fundamentals_raw.csv      the underlying statement points actually used

Value metrics are computed from statements instead of the quote snapshot,
because yfinance only exposes *current* ratios and this project needs history:

  book_to_market  = book equity / market cap          (pb is its inverse)
  earnings_yield  = TTM net income / market cap
  fcf_yield       = TTM free cash flow / enterprise value

Coverage caveat: Yahoo caps fundamentals history at ~4 annual or ~5 quarterly
periods per ticker, no matter what start date is requested. The script therefore
splices annual statements (for older fiscal years) with quarterly ones (for the
most recent), and reports the resulting start date per ticker in the metadata.
Prices cover the full requested window regardless.

Usage:
    python3 scripts/fetch_data.py
    python3 scripts/fetch_data.py --start 2020-01-01 --end 2024-12-31
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"

TICKERS = [
    # mega-cap technology / communication
    "AAPL", "MSFT", "GOOGL", "AMZN", "META", "NVDA", "NFLX", "ORCL", "CRM", "ADBE",
    # financials
    "JPM", "BAC", "V", "MA", "GS",
    # health care
    "JNJ", "UNH", "PFE", "MRK", "ABT",
    # consumer
    "PG", "KO", "PEP", "WMT", "HD", "COST", "MCD", "DIS",
    # energy
    "XOM", "CVX",
]

START = "2020-01-01"
END = "2024-12-31"          # inclusive; the download end is bumped one day
QUARTERLY_LAG_DAYS = 45     # conservative filing lag for 10-Qs
ANNUAL_LAG_DAYS = 90        # conservative filing lag for 10-Ks
SLEEP_BETWEEN_TICKERS = 0.8
MAX_RETRIES = 3

# Candidate row labels in priority order; yfinance renames rows between releases.
FIELD_CANDIDATES = {
    "shares": ["Ordinary Shares Number", "Share Issued", "Diluted Average Shares"],
    "book_equity": ["Stockholders Equity", "Total Equity Gross Minority Interest",
                    "Common Stock Equity"],
    "total_debt": ["Total Debt", "Long Term Debt And Capital Lease Obligation"],
    "cash": ["Cash And Cash Equivalents", "Cash Cash Equivalents And Short Term Investments",
             "Cash Financial"],
    "net_income": ["Net Income Common Stockholders", "Net Income",
                   "Net Income Including Noncontrolling Interests"],
    "operating_cash_flow": ["Operating Cash Flow",
                            "Cash Flow From Continuing Operating Activities"],
    "capex": ["Capital Expenditure", "Capital Expenditures"],
    "free_cash_flow": ["Free Cash Flow"],
}


def log(msg: str) -> None:
    print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)


def pick_row(df: pd.DataFrame, names: list) -> pd.Series | None:
    """First matching row as a numeric Series indexed by period dates."""
    if df is None or df.empty:
        return None
    for name in names:
        if name in df.index:
            row = pd.to_numeric(df.loc[name], errors="coerce")
            if row.notna().any():
                return row
    return None


def retry(fn, label: str, attempts: int = MAX_RETRIES):
    """Call fn with exponential backoff; return None instead of raising."""
    for i in range(attempts):
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001 - upstream raises many types
            wait = 2 ** i
            log(f"  ! {label} failed ({exc.__class__.__name__}: {exc}); retry in {wait}s")
            time.sleep(wait)
    log(f"  ! {label} gave up after {attempts} attempts")
    return None


def fetch_statement(ticker, attribute: str) -> pd.DataFrame:
    """Return one statement DataFrame, or an empty frame if unavailable."""
    frame = retry(lambda: getattr(ticker, attribute), f"{ticker.ticker}.{attribute}")
    return frame if frame is not None else pd.DataFrame()


def metrics_frame(income: pd.DataFrame, balance: pd.DataFrame, cashflow: pd.DataFrame,
                  symbol: str, lag_days: int, ttm_window: int) -> pd.DataFrame:
    """Derive one row per fiscal period from a matching statement vintage."""
    if income.empty or balance.empty:
        return pd.DataFrame()

    periods = pd.DatetimeIndex(sorted(
        pd.to_datetime(list(income.columns)).normalize().tz_localize(None).unique()
    ))

    def series_for(source: pd.DataFrame, field: str) -> pd.Series:
        row = pick_row(source, FIELD_CANDIDATES[field])
        if row is None:
            return pd.Series(np.nan, index=periods, dtype="float64")
        row.index = pd.to_datetime(row.index).normalize().tz_localize(None)
        row = row[~row.index.duplicated(keep="last")]
        return row.reindex(periods)

    frame = pd.DataFrame(index=periods)
    frame.index.name = "period_end"
    frame["book_equity"] = series_for(balance, "book_equity")
    frame["shares"] = series_for(balance, "shares")
    if frame["shares"].isna().all():
        frame["shares"] = series_for(income, "shares")
    frame["total_debt"] = series_for(balance, "total_debt")
    frame["cash"] = series_for(balance, "cash")
    frame["net_income"] = series_for(income, "net_income")

    fcf = series_for(cashflow, "free_cash_flow")
    if fcf.isna().all():
        fcf = series_for(cashflow, "operating_cash_flow") + series_for(cashflow, "capex")
    frame["free_cash_flow"] = fcf

    frame["net_income_ttm"] = frame["net_income"].rolling(
        ttm_window, min_periods=ttm_window).sum()
    frame["fcf_ttm"] = frame["free_cash_flow"].rolling(
        ttm_window, min_periods=ttm_window).sum()

    frame = frame.dropna(subset=["book_equity", "net_income_ttm"], how="all")
    if frame.empty:
        return pd.DataFrame()
    frame["available_date"] = frame.index + pd.Timedelta(days=lag_days)
    frame = frame.reset_index()
    frame["ticker"] = symbol
    frame["vintage"] = "quarterly" if ttm_window == 4 else "annual"
    return frame


def build_fundamentals(symbol: str) -> pd.DataFrame:
    """Quarterly TTM for recent periods, annual statements for older ones."""
    tk = yf.Ticker(symbol)
    q_income = fetch_statement(tk, "quarterly_income_stmt")
    q_balance = fetch_statement(tk, "quarterly_balance_sheet")
    q_cashflow = fetch_statement(tk, "quarterly_cashflow")
    a_income = fetch_statement(tk, "income_stmt")
    a_balance = fetch_statement(tk, "balance_sheet")
    a_cashflow = fetch_statement(tk, "cashflow")

    parts = []
    quarterly = metrics_frame(q_income, q_balance, q_cashflow, symbol,
                              QUARTERLY_LAG_DAYS, ttm_window=4)
    if not quarterly.empty:
        parts.append(quarterly)

    annual = metrics_frame(a_income, a_balance, a_cashflow, symbol,
                           ANNUAL_LAG_DAYS, ttm_window=1)
    if not annual.empty:
        if parts:
            # keep annual rows only where quarterly history has not started yet
            cutoff = parts[0]["available_date"].min()
            annual = annual[annual["available_date"] < cutoff]
        if not annual.empty:
            parts.append(annual)

    if not parts:
        log(f"  ! {symbol}: no usable statements")
        return pd.DataFrame()

    out = pd.concat(parts, ignore_index=True)
    out = out.sort_values("available_date").drop_duplicates(
        subset=["available_date"], keep="last")
    return out.reset_index(drop=True)


def fetch_prices(tickers: list, start: str, end_inclusive: str) -> pd.DataFrame:
    log(f"downloading monthly prices for {len(tickers)} tickers")
    end_exclusive = (pd.Timestamp(end_inclusive) + pd.Timedelta(days=1)).date().isoformat()
    raw = retry(
        lambda: yf.download(
            tickers=tickers, start=start, end=end_exclusive, interval="1mo",
            auto_adjust=False, actions=False, group_by="ticker",
            threads=True, progress=False,
        ),
        "prices download",
    )
    if raw is None or raw.empty:
        raise SystemExit("price download failed")

    frames = []
    for symbol in tickers:
        if isinstance(raw.columns, pd.MultiIndex):
            if symbol not in raw.columns.get_level_values(0):
                continue
            sub = raw[symbol].copy()
        else:
            sub = raw.copy()
        sub = sub.dropna(how="all")
        if sub.empty:
            continue
        sub = sub.reset_index()
        # yfinance returns capitalised column names; normalise before selecting.
        sub.columns = [str(c).strip().lower().replace(" ", "_") for c in sub.columns]
        if "date" not in sub.columns:
            sub = sub.rename(columns={sub.columns[0]: "date"})
        sub["ticker"] = symbol
        keep = ["date", "ticker", "open", "high", "low", "close", "adj_close", "volume"]
        for col in keep:
            if col not in sub.columns:
                sub[col] = np.nan
        frames.append(sub[keep])

    if not frames:
        raise SystemExit("no price data parsed")
    prices = pd.concat(frames, ignore_index=True)
    prices["date"] = pd.to_datetime(prices["date"]).dt.tz_localize(None).dt.normalize()
    prices = prices.drop_duplicates(subset=["ticker", "date"])
    return prices.sort_values(["ticker", "date"]).reset_index(drop=True)


def attach_metrics(prices: pd.DataFrame, fundamentals: pd.DataFrame) -> pd.DataFrame:
    """As-of merge month-end prices with the latest published fundamentals."""
    px = prices.dropna(subset=["close"]).copy()
    px["month_end"] = px["date"] + pd.offsets.MonthEnd(0)
    left = px[["month_end", "ticker", "close"]].sort_values(["month_end", "ticker"])
    right = fundamentals.rename(columns={"available_date": "month_end"})
    right = right.drop(columns=["period_end"]).sort_values(["month_end", "ticker"])

    merged = pd.merge_asof(left, right, on="month_end", by="ticker", direction="backward")

    merged["market_cap"] = merged["shares"] * merged["close"]
    merged["enterprise_value"] = (
        merged["market_cap"].fillna(0)
        + merged["total_debt"].fillna(0)
        - merged["cash"].fillna(0)
    ).replace(0, np.nan)

    def safe_div(num: pd.Series, den: pd.Series) -> pd.Series:
        return (num / den.where(den > 0)).replace([np.inf, -np.inf], np.nan)

    merged["book_to_market"] = safe_div(merged["book_equity"], merged["market_cap"])
    merged["pb"] = safe_div(merged["market_cap"], merged["book_equity"])
    merged["earnings_yield"] = safe_div(merged["net_income_ttm"], merged["market_cap"])
    merged["fcf_yield"] = safe_div(merged["fcf_ttm"], merged["enterprise_value"])

    cols = ["month_end", "ticker", "close", "shares", "market_cap", "book_equity",
            "net_income_ttm", "fcf_ttm", "total_debt", "cash", "enterprise_value",
            "book_to_market", "pb", "earnings_yield", "fcf_yield", "vintage"]
    out = merged[cols].rename(columns={"month_end": "date"})
    return out.sort_values(["ticker", "date"]).reset_index(drop=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Fetch monthly prices and value metrics")
    parser.add_argument("--start", default=START)
    parser.add_argument("--end", default=END, help="inclusive end date")
    parser.add_argument("--tickers", nargs="*", default=None)
    args = parser.parse_args()

    tickers = [t.upper() for t in (args.tickers or TICKERS)]
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    prices = fetch_prices(tickers, args.start, args.end)
    prices_path = DATA_DIR / "prices_monthly.csv"
    prices.to_csv(prices_path, index=False, float_format="%.6f")
    log(f"wrote {prices_path} ({len(prices)} rows, {prices['ticker'].nunique()} tickers)")

    blocks, failures = [], []
    for i, symbol in enumerate(tickers, start=1):
        log(f"[{i}/{len(tickers)}] fundamentals {symbol}")
        try:
            frame = build_fundamentals(symbol)
        except Exception as exc:  # noqa: BLE001
            log(f"  ! {symbol}: {exc.__class__.__name__}: {exc}")
            frame = pd.DataFrame()
        if frame.empty:
            failures.append(symbol)
        else:
            blocks.append(frame)
        time.sleep(SLEEP_BETWEEN_TICKERS)

    if not blocks:
        log("no fundamentals collected")
        return 1

    fundamentals = pd.concat(blocks, ignore_index=True)
    fundamentals.to_csv(DATA_DIR / "fundamentals_raw.csv", index=False,
                        float_format="%.6f")

    metrics = attach_metrics(prices, fundamentals)
    metrics_path = DATA_DIR / "fundamentals_monthly.csv"
    metrics.to_csv(metrics_path, index=False, float_format="%.6f")
    log(f"wrote {metrics_path} ({len(metrics)} rows)")

    coverage = (metrics.groupby("ticker")[["book_to_market", "earnings_yield", "fcf_yield"]]
                .apply(lambda g: g.notna().mean()).round(3))
    starts = (metrics.dropna(subset=["book_to_market"])
              .groupby("ticker")["date"].min().dt.strftime("%Y-%m-%d").to_dict())
    meta = {
        "fetched_at": datetime.now().isoformat(timespec="seconds"),
        "start": args.start,
        "end": args.end,
        "publication_lag_days": {"quarterly": QUARTERLY_LAG_DAYS, "annual": ANNUAL_LAG_DAYS},
        "tickers_requested": tickers,
        "tickers_with_fundamentals": sorted(fundamentals["ticker"].unique().tolist()),
        "tickers_failed": failures,
        "price_rows": int(len(prices)),
        "metric_rows": int(len(metrics)),
        "coverage_share": coverage.to_dict(orient="index"),
        "first_month_with_value_metrics": starts,
        "source": "yfinance / Yahoo Finance",
        "caveats": [
            "Yahoo caps statement history at ~4 annual / ~5 quarterly periods.",
            "Earlier fiscal years fall back to annual statements and are forward-filled.",
            "2020-2021 fundamentals are generally unavailable from this source.",
        ],
    }
    meta_path = DATA_DIR / "fetch_metadata.json"
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    log(f"wrote {meta_path}")
    log(f"done: {len(tickers) - len(failures)}/{len(tickers)} tickers with fundamentals")
    return 0


if __name__ == "__main__":
    sys.exit(main())
