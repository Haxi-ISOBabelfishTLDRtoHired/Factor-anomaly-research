#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Plot the monthly Fama-MacBeth slope series produced by fama_macbeth.py.

Reads output/fama_macbeth_slopes.csv and writes output/fama_macbeth_slopes.png:
one line per factor (BM, EY, FCF) with a dashed zero line.

Usage:
    python3 scripts/plot_slopes.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SLOPES = ROOT / "output" / "fama_macbeth_slopes.csv"
PNG = ROOT / "output" / "fama_macbeth_slopes.png"

STYLE = {
    "BM": {"color": "#1f6f8b", "marker": "o"},
    "EY": {"color": "#c0392b", "marker": "s"},
    "FCF": {"color": "#2e8b57", "marker": "^"},
}


def main() -> int:
    if not SLOPES.exists():
        raise SystemExit(f"missing {SLOPES}; run scripts/fama_macbeth.py first")

    data = pd.read_csv(SLOPES)
    data["month"] = pd.to_datetime(data["month"])
    data = data.sort_values(["factor", "month"])

    plt.rcParams["font.sans-serif"] = ["Arial Unicode MS", "Helvetica Neue", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    fig, ax = plt.subplots(figsize=(12, 5.6), dpi=160)
    for factor, group in data.groupby("factor"):
        style = STYLE.get(factor, {"color": "grey", "marker": "o"})
        ax.plot(group["month"], group["slope"], label=factor,
                color=style["color"], marker=style["marker"], markersize=4,
                linewidth=1.6, alpha=0.9)

    ax.axhline(0.0, color="#444444", linestyle="--", linewidth=1.0,
               label="zero", zorder=1)
    ax.set_title("Fama-MacBeth monthly cross-sectional slopes (US mega-caps)",
                 fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Signal month (return is realised in the following month)")
    ax.set_ylabel("Monthly slope")
    ax.grid(True, linestyle=":", alpha=0.45)
    ax.legend(frameon=True, fontsize=9, ncol=4)
    ax.margins(x=0.02, y=0.12)

    months = sorted(data["month"].unique())
    ax.set_xticks(months[::2])
    fig.autofmt_xdate(rotation=45, ha="right")

    fig.text(0.01, 0.01,
             "Source: output/fama_macbeth_slopes.csv; BM slopes are roughly one order "
             "of magnitude smaller than EY and FCF.",
             fontsize=7.5, color="#666666")
    fig.tight_layout(rect=[0, 0.03, 1, 1])

    PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(PNG, bbox_inches="tight")
    print(f"wrote {PNG} ({PNG.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
