"""Matplotlib figures for the report. Returns Figure objects (no pyplot) so the UI can embed them
and tests can save them. Colours: neutral grey = before, blue = after (one hue pair, no rainbow)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.patches import Wedge

BEFORE = "#9c9c9c"
AFTER = "#257de0"
INK = "#1e293b"
MUTED = "#64748b"
GRID = "#e2e8f0"
GOOD, WARN, BAD = "#2f9e44", "#e67700", "#e03131"


def _fig(w=6.4, h=3.4) -> Figure:
    f = Figure(figsize=(w, h), dpi=100)
    f.patch.set_alpha(0.0)
    return f


def _style(ax):
    ax.set_facecolor("none")
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=8, length=0)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _band(v):
    return GOOD if v >= 80 else (WARN if v >= 60 else BAD)


def score_gauges(before: dict, after: dict) -> Figure:
    f = _fig(6.4, 3.0)
    for i, (title, sc, col) in enumerate([("Before", before["overall"], BEFORE), ("After", after["overall"], AFTER)]):
        ax = f.add_subplot(1, 2, i + 1)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.add_patch(Wedge((0, 0), 1.0, 0, 180, width=0.24, facecolor=GRID, edgecolor="none"))
        ax.add_patch(Wedge((0, 0), 1.0, 180 - 1.8 * sc, 180, width=0.24, facecolor=col, edgecolor="none"))
        ax.text(0, 0.18, f"{sc:.0f}", ha="center", va="center", fontsize=28, color=INK, fontweight="bold")
        ax.text(0, -0.12, "out of 100", ha="center", va="center", fontsize=8, color=MUTED)
        ax.set_title(title, color=MUTED, fontsize=10, pad=2)
        ax.set_xlim(-1.15, 1.15)
        ax.set_ylim(-0.25, 1.1)
    f.subplots_adjust(left=0.02, right=0.98, top=0.9, bottom=0.02, wspace=0.05)
    return f


def component_bars(before: dict, after: dict) -> Figure:
    f = _fig(6.4, 3.6)
    ax = f.add_subplot(111)
    names = list(before["components"])[::-1]
    y = np.arange(len(names))
    h = 0.36
    ax.barh(y + h / 2, [before["components"][n] for n in names], h - 0.04, color=BEFORE, label="Before")
    ax.barh(y - h / 2, [after["components"][n] for n in names], h - 0.04, color=AFTER, label="After")
    for yi, n in zip(y, names):
        ax.text(after["components"][n] + 1.2, yi - h / 2, f"{after['components'][n]:.0f}", va="center", fontsize=8, color=INK)
        ax.text(before["components"][n] + 1.2, yi + h / 2, f"{before['components'][n]:.0f}", va="center", fontsize=8, color=MUTED)
    ax.set_yticks(y)
    ax.set_yticklabels(names, color=INK, fontsize=9)
    ax.set_xlim(0, 110)
    _style(ax)
    ax.legend(frameon=False, fontsize=8, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, labelcolor=MUTED)
    f.subplots_adjust(left=0.2, right=0.97, top=0.9, bottom=0.08)
    return f


def missing_chart(raw: pd.DataFrame, final: pd.DataFrame, top: int = 10) -> Figure:
    f = _fig(6.4, 3.4)
    ax = f.add_subplot(111)
    pct = (raw.isna().mean() * 100).sort_values(ascending=False).head(top)
    pct = pct[pct > 0]
    if pct.empty:
        ax.text(0.5, 0.5, "No missing values in the original data", ha="center", va="center", color=MUTED)
        ax.axis("off")
        return f
    names = list(pct.index)[::-1]
    after = [float(final[c].isna().mean() * 100) if c in final.columns else np.nan for c in names]
    y = np.arange(len(names))
    ax.barh(y + 0.18, [pct[n] for n in names], 0.32, color=BEFORE, label="Before")
    ax.barh(y - 0.18, [0 if np.isnan(a) else a for a in after], 0.32, color=AFTER, label="After")
    for yi, n, a in zip(y, names, after):
        if np.isnan(a):
            ax.text(0.15, yi - 0.18, "dropped or converted", va="center", fontsize=7, color=MUTED)
    ax.set_yticks(y)
    ax.set_yticklabels([n[:22] for n in names], fontsize=8, color=INK)
    ax.set_xlabel("% of rows empty", color=MUTED, fontsize=8)
    _style(ax)
    ax.legend(frameon=False, fontsize=8, loc="lower right", labelcolor=MUTED)
    f.subplots_adjust(left=0.27, right=0.97, top=0.96, bottom=0.15)
    return f


def distributions(raw: pd.DataFrame, final: pd.DataFrame, target=None, max_cols: int = 4) -> Figure:
    """Before/after histograms for the numeric columns that changed most."""
    common = [c for c in raw.columns if c in final.columns and pd.api.types.is_numeric_dtype(raw[c])
              and pd.api.types.is_numeric_dtype(final[c]) and raw[c].nunique() > 10]
    if target and target in common:
        common = [target] + [c for c in common if c != target]
    else:
        common = sorted(common, key=lambda c: -abs(float(raw[c].skew() or 0)))
    cols = common[:max_cols]
    f = _fig(6.4, 3.4)
    if not cols:
        ax = f.add_subplot(111)
        ax.text(0.5, 0.5, "No comparable numeric columns", ha="center", va="center", color=MUTED)
        ax.axis("off")
        return f
    r = 2 if len(cols) > 2 else 1
    for i, c in enumerate(cols):
        ax = f.add_subplot(r, 2 if len(cols) > 1 else 1, i + 1)
        a, b = raw[c].dropna().astype(float), final[c].dropna().astype(float)
        lo, hi = np.nanpercentile(np.r_[a, b], [0.5, 99.5])
        if lo == hi:
            lo, hi = lo - 1, hi + 1
        bins = np.linspace(lo, hi, 30)
        ax.hist(a.clip(lo, hi), bins=bins, density=True, color=BEFORE, alpha=0.55, label="Before")
        ax.hist(b.clip(lo, hi), bins=bins, density=True, color=AFTER, alpha=0.65, label="After")
        ax.set_title(c[:28], fontsize=9, color=INK, loc="left")
        ax.set_yticks([])
        _style(ax)
        ax.grid(False)
        if i == 0:
            ax.legend(frameon=False, fontsize=7, labelcolor=MUTED)
    f.subplots_adjust(left=0.04, right=0.98, top=0.92, bottom=0.08, hspace=0.55, wspace=0.12)
    return f


def changes_chart(logs: list[dict]) -> Figure:
    """Rows removed and net column change for each step that did something."""
    f = _fig(6.4, 3.4)
    ax = f.add_subplot(111)
    rows = [(l.get("short", l["title"]), l["rows_before"] - l["rows_after"], l["cols_after"] - l["cols_before"])
            for l in logs]
    rows = [r for r in rows if r[1] or r[2]]
    if not rows:
        ax.text(0.5, 0.5, "No rows or columns were changed", ha="center", va="center", color=MUTED)
        ax.axis("off")
        return f
    rows = rows[::-1]
    y = np.arange(len(rows))
    ax.barh(y + 0.18, [r[1] for r in rows], 0.32, color=AFTER, label="Rows removed")
    ax.barh(y - 0.18, [r[2] for r in rows], 0.32, color=BEFORE, label="Column change (+ added, - removed)")
    ax.axvline(0, color=GRID, linewidth=1)
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows], fontsize=8, color=INK)
    _style(ax)
    ax.legend(frameon=False, fontsize=8, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, labelcolor=MUTED)
    f.subplots_adjust(left=0.34, right=0.97, top=0.9, bottom=0.08)
    return f


def benchmark_chart(results: list[dict]) -> Figure:
    f = _fig(6.4, 2.8)
    ax = f.add_subplot(111)
    res = [r for r in results if np.isfinite(r["score"])]
    if not res:
        ax.text(0.5, 0.5, "No numeric benchmark for this task", ha="center", va="center", color=MUTED)
        ax.axis("off")
        return f
    res = res[::-1]
    y = np.arange(len(res))
    best = max(r["score"] for r in res)
    ax.barh(y, [max(r["score"], 0) for r in res], 0.5, color=[AFTER if r["score"] == best else BEFORE for r in res])
    for yi, r in zip(y, res):
        ax.text(max(r["score"], 0) + 0.01, yi, f"{r['score']:.3f}", va="center", fontsize=8, color=INK)
    ax.set_yticks(y)
    ax.set_yticklabels([r["name"][:30] for r in res], fontsize=8, color=INK)
    ax.set_xlim(0, max(1.0, best + 0.12))
    ax.set_xlabel(res[0]["metric"], color=MUTED, fontsize=8)
    _style(ax)
    f.subplots_adjust(left=0.36, right=0.96, top=0.96, bottom=0.2)
    return f
