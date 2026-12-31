"""Column profiling: kinds, statistics and a compact summary that is safe to send to an AI."""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

BOOL_TOKENS = {"true", "false", "yes", "no", "y", "n", "t", "f", "0", "1"}


def is_text(s: pd.Series) -> bool:
    """True for object columns and pandas' dedicated string dtype (default in pandas 3)."""
    return s.dtype == object or pd.api.types.is_string_dtype(s)


def to_numeric_clean(s: pd.Series) -> pd.Series:
    """'$1,200', '45%', ' 3 000 ' -> numbers. Unparseable cells become NaN."""
    if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
        return s
    t = s.astype("string").str.replace(r"[,\s$€£¥₹%]", "", regex=True)
    return pd.to_numeric(t, errors="coerce").astype("float64")


def to_datetime_safe(s: pd.Series) -> pd.Series:
    if pd.api.types.is_datetime64_any_dtype(s):
        return s
    try:
        out = pd.to_datetime(s, errors="coerce", format="mixed")
    except (TypeError, ValueError):
        out = pd.to_datetime(s, errors="coerce")
    if getattr(out.dt, "tz", None) is not None:
        out = out.dt.tz_localize(None)
    return out


def _numeric_like_ratio(s: pd.Series) -> float:
    nn = s.dropna()
    if nn.empty:
        return 0.0
    sample = nn.sample(min(len(nn), 2000), random_state=0)
    return float(to_numeric_clean(sample).notna().mean())


def _datetime_like_ratio(s: pd.Series) -> float:
    nn = s.dropna().astype(str)
    if nn.empty:
        return 0.0
    sample = nn.sample(min(len(nn), 500), random_state=0)
    shaped = sample.str.contains(r"\d") & sample.str.contains(r"[-/:.\s]")
    if shaped.mean() < 0.8:
        return 0.0
    return float(to_datetime_safe(sample).notna().mean())


def column_kind(s: pd.Series) -> str:
    """numeric | bool | datetime | numeric_text | datetime_text | categorical | text | empty"""
    if s.notna().sum() == 0:
        return "empty"
    if pd.api.types.is_bool_dtype(s):
        return "bool"
    if pd.api.types.is_datetime64_any_dtype(s):
        return "datetime"
    if pd.api.types.is_numeric_dtype(s):
        return "numeric"
    nn = s.dropna().astype(str)
    vals = set(nn.str.lower().unique())
    if len(vals) <= 2 and vals <= BOOL_TOKENS:
        return "bool"
    if _numeric_like_ratio(s) >= 0.95:
        return "numeric_text"
    if _datetime_like_ratio(s) >= 0.9:
        return "datetime_text"
    sample = nn.sample(min(len(nn), 2000), random_state=0)
    if sample.str.len().mean() > 30 and nn.nunique() / max(1, len(nn)) > 0.5:
        return "text"
    return "categorical"


def profile_df(df: pd.DataFrame, target: str | None = None) -> dict:
    n = len(df)
    cols = []
    for c in df.columns:
        s = df[c]
        kind = column_kind(s)
        nun = int(s.nunique(dropna=True))
        info = {
            "name": c, "dtype": str(s.dtype), "kind": kind,
            "missing": int(s.isna().sum()), "missing_pct": round(100 * s.isna().mean(), 2) if n else 0.0,
            "nunique": nun, "unique_ratio": round(nun / max(1, s.notna().sum()), 4),
            "is_target": c == target,
        }
        if kind == "numeric":
            x = s.astype("float64")
            info.update(min=_f(x.min()), max=_f(x.max()), mean=_f(x.mean()), std=_f(x.std()),
                        skew=_f(x.skew()) if nun > 2 else 0.0)
        elif kind in ("categorical", "bool"):
            info["top"] = [str(k) for k in s.value_counts().head(5).index]
        info["samples"] = [str(v)[:40] for v in s.dropna().head(3).tolist()]
        cols.append(info)
    return {
        "rows": n, "cols": df.shape[1], "columns": cols,
        "duplicate_rows": int(df.duplicated().sum()) if n else 0,
        "missing_cells_pct": round(100 * float(df.isna().sum().sum()) / max(1, n * df.shape[1]), 3),
        "memory_mb": round(df.memory_usage(deep=True).sum() / 1e6, 1),
    }


def _f(v) -> float:
    try:
        v = float(v)
        return round(v, 4) if np.isfinite(v) else 0.0
    except (TypeError, ValueError):
        return 0.0


def ai_summary(profile: dict, share_samples: bool, max_cols: int = 150) -> dict:
    """What the AI is allowed to see: statistics, plus sample values only if the user opted in."""
    cols = []
    for c in profile["columns"][:max_cols]:
        d = {k: c[k] for k in ("name", "kind", "dtype", "missing_pct", "nunique", "unique_ratio")}
        if c["is_target"]:
            d["is_target"] = True
        for k in ("min", "max", "mean", "std", "skew"):
            if k in c:
                d[k] = c[k]
        if share_samples:
            d["samples"] = c["samples"]
            if "top" in c:
                d["top"] = c["top"]
        cols.append(d)
    out = {"rows": profile["rows"], "cols": profile["cols"], "duplicate_rows": profile["duplicate_rows"],
           "missing_cells_pct": profile["missing_cells_pct"], "columns": cols}
    if profile["cols"] > max_cols:
        out["note"] = f"Only the first {max_cols} of {profile['cols']} columns are listed."
    return out


def name_tokens(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())
