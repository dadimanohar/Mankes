"""Data quality score (0-100) and post-step verification.

The same function scores the raw and the final dataset, so the before/after numbers are comparable.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .detect import (continuous_numeric_columns, duplicate_columns, id_like_columns, leakage_suspects,
                     outlier_mask)
from .profiling import _numeric_like_ratio, column_kind, is_text

WEIGHTS = {"Completeness": 0.20, "Uniqueness": 0.10, "Outliers": 0.15, "Consistency": 0.10,
           "Leakage": 0.15, "Readiness": 0.20, "Structure": 0.10}

FORMULAS = {
    "Completeness": "100 minus 2 points for every 1% of cells that are empty.",
    "Uniqueness": "100 minus 3 points for every 1% of rows that are exact duplicates.",
    "Outliers": "100 minus 2 points for every 1% of rows with an extreme value (beyond 3 IQR) in a continuous column.",
    "Consistency": "Share of columns stored in the right type: numbers or dates kept as text, and category spellings that differ only by case, count against it.",
    "Leakage": "100 minus 40 per column that predicts the target almost perfectly, 15 per ID-like column, 10 per duplicated column.",
    "Readiness": "Share of feature columns the chosen algorithm can use directly (numeric where required, no empty cells).",
    "Structure": "Constant columns, near-constant columns, strong class imbalance and a heavily skewed target reduce it.",
}


def _clamp(x: float) -> float:
    return float(max(0.0, min(100.0, x)))


def score_dataset(df: pd.DataFrame, ctx: dict, sample_rows: int = 50000) -> dict:
    target, kind, algo = ctx.get("target"), ctx.get("kind", "none"), ctx["algo"]
    n, p = df.shape
    if n == 0 or p == 0:
        return {"overall": 0.0, "components": {k: 0.0 for k in WEIGHTS}, "notes": {}, "rows": n, "cols": p}
    d = df.sample(sample_rows, random_state=0) if n > sample_rows else df
    feats = [c for c in d.columns if c != target]
    comp: dict[str, float] = {}
    notes: dict[str, str] = {}

    miss = float(d.isna().sum().sum()) / max(1, d.size)
    comp["Completeness"] = _clamp(100 - 200 * miss)
    notes["Completeness"] = f"{100 * miss:.2f}% of cells are empty"

    dup = float(d.duplicated().mean())
    comp["Uniqueness"] = _clamp(100 - 300 * dup)
    notes["Uniqueness"] = f"{100 * dup:.2f}% duplicate rows"

    ocols = continuous_numeric_columns(d, exclude=[target] if kind == "classification" else [])
    mask, _ = outlier_mask(d, ocols, "iqr", 3.0, 1.0)
    frac = float(mask.mean()) if len(ocols) else 0.0
    comp["Outliers"] = _clamp(100 - 200 * frac)
    notes["Outliers"] = f"{100 * frac:.2f}% of rows have an extreme value"

    bad = []
    for c in d.columns:
        s = d[c]
        if not is_text(s):
            continue
        k = column_kind(s)
        if k in ("numeric_text", "datetime_text"):
            bad.append(c)
        elif k == "categorical":
            norm = s.dropna().astype(str).str.strip().str.lower()
            if norm.nunique() < s.nunique():
                bad.append(c)
            elif 0.5 <= _numeric_like_ratio(s) < 0.95:
                bad.append(c)
    comp["Consistency"] = _clamp(100 * (1 - len(bad) / max(1, d.shape[1])))
    notes["Consistency"] = f"{len(bad)} column(s) with the wrong type or inconsistent spelling"

    pen, found = 0.0, []
    if kind in ("regression", "classification") and target in d.columns:
        sus = leakage_suspects(d, target, kind, max_rows=20000)
        hi = [r for r in sus if r["risk"] == "high"]
        rv = [r for r in sus if r["risk"] == "review"]
        pen += 40 * len(hi) + 15 * len(rv) * 0  # 'review' columns are flagged, not penalised
        found += [r["column"] for r in hi]
    ids = id_like_columns(d, exclude=[target] if target else [])
    dups = duplicate_columns(d)
    pen += 15 * len(ids) + 10 * len(dups)
    found += ids + [a for a, _ in dups]
    comp["Leakage"] = _clamp(100 - pen)
    notes["Leakage"] = (f"{len(found)} risky column(s): " + ", ".join(found[:5])) if found else "none found"

    def ready(c):
        s = d[c]
        if algo.nan_ok is False and s.isna().any():
            return False
        if not algo.numeric_only:
            return True
        return pd.api.types.is_numeric_dtype(s) or pd.api.types.is_bool_dtype(s)
    ok = sum(1 for c in feats if ready(c))
    comp["Readiness"] = _clamp(100 * ok / len(feats)) if feats else 0.0
    notes["Readiness"] = f"{ok} of {len(feats)} feature columns usable as they are"

    st, why = 100.0, []
    const = [c for c in feats if d[c].nunique(dropna=True) <= 1]
    st -= min(45, 15 * len(const))
    if const:
        why.append(f"{len(const)} constant")
    near = [c for c in feats if c not in const and d[c].notna().any()
            and d[c].value_counts(normalize=True, dropna=True).iloc[0] > 0.99]
    st -= min(20, 5 * len(near))
    if near:
        why.append(f"{len(near)} near-constant")
    if target in d.columns:
        y = d[target].dropna()
        if kind == "classification" and y.nunique() >= 2:
            share = float(y.value_counts(normalize=True).iloc[-1])
            if share < 0.10:
                st -= min(30, (0.10 - share) * 300)
                why.append(f"smallest class is {100 * share:.1f}%")
        elif kind == "regression" and pd.api.types.is_numeric_dtype(y) and y.nunique() > 2:
            sk = abs(float(y.skew()))
            if sk > 2:
                st -= 10
                why.append(f"target skew {sk:.1f}")
    comp["Structure"] = _clamp(st)
    notes["Structure"] = ", ".join(why) if why else "no structural problems"

    overall = sum(WEIGHTS[k] * comp[k] for k in WEIGHTS)
    return {"overall": round(overall, 1), "components": {k: round(v, 1) for k, v in comp.items()},
            "notes": notes, "rows": n, "cols": p}


def verify(df: pd.DataFrame, ctx: dict, stage: str) -> list[dict]:
    """Local re-check after a stage. 'error' items stop the data being usable; 'warn' items are advice."""
    target, kind, algo = ctx.get("target"), ctx.get("kind", "none"), ctx["algo"]
    issues = []

    def add(level, msg, cols=None):
        issues.append({"level": level, "message": msg, "columns": list(cols or [])})

    if len(df) == 0:
        add("error", "No rows are left.")
        return issues
    if target and target in df.columns and kind in ("regression", "classification") and df[target].isna().any():
        add("error", "The target column still has empty values.", [target])
    feats = [c for c in df.columns if c != target]
    if stage == "clean":
        nulls = [c for c in feats if df[c].isna().any()]
        if nulls:
            add("error", f"{len(nulls)} column(s) still contain empty cells.", nulls)
        if df.duplicated().any():
            add("error", f"{int(df.duplicated().sum())} duplicate rows remain.")
        if kind in ("regression", "classification") and target in df.columns:
            hi = [r["column"] for r in leakage_suspects(df, target, kind) if r["risk"] == "high"]
            if hi:
                add("error", "Possible target leakage remains.", hi)
        ids = id_like_columns(df, exclude=[target] if target else [])
        if ids:
            add("warn", "ID-like columns remain.", ids)
        return issues
    # prepare stage
    if not algo.nan_ok:
        nulls = [c for c in feats if df[c].isna().any()]
        if nulls:
            add("error", f"{len(nulls)} column(s) contain empty cells.", nulls)
    if algo.numeric_only:
        non = [c for c in feats if not (pd.api.types.is_numeric_dtype(df[c]) or pd.api.types.is_bool_dtype(df[c]))]
        if non:
            add("error", f"{len(non)} column(s) are still not numeric.", non)
    num = df[feats].select_dtypes(include=[np.number])
    if len(num) and np.isinf(num.to_numpy(dtype="float64", na_value=np.nan)).any():
        add("error", "Infinite values found.")
    const = [c for c in feats if df[c].nunique(dropna=True) <= 1]
    if const:
        add("warn", "Constant columns carry no information.", const)
    if kind == "classification" and target in df.columns and not pd.api.types.is_numeric_dtype(df[target]):
        add("error", "Class labels are not encoded.", [target])
    return issues
