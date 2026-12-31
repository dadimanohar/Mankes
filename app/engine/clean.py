"""Executes cleaning actions on a DataFrame. Pure pandas; no AI involved."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .detect import outlier_mask
from .profiling import to_datetime_safe, to_numeric_clean

TRUE_TOKENS = {"true", "yes", "y", "t", "1"}
FALSE_TOKENS = {"false", "no", "n", "f", "0"}


def _to_bool(s: pd.Series) -> pd.Series:
    low = s.astype(object).map(lambda v: str(v).strip().lower() if pd.notna(v) else None)
    out = low.map(lambda v: True if v in TRUE_TOKENS else (False if v in FALSE_TOKENS else None))
    return out.astype("object")


def normalize_categories(s: pd.Series) -> pd.Series:
    """'Good', 'good ' and 'GOOD' become one value: the most frequent spelling."""
    t = s.where(s.isna(), s.astype(str).str.replace(r"\s+", " ", regex=True).str.strip())
    key = t.str.lower()
    canon = t.groupby(key).agg(lambda x: x.value_counts().index[0])
    return key.map(canon)


def apply_clean_action(df: pd.DataFrame, a: dict, ctx: dict) -> tuple[pd.DataFrame, dict]:
    op, p = a["op"], a["params"]
    r0, c0 = len(df), df.shape[1]
    detail = ""
    df = df.copy()

    if op == "fix_dtype":
        for c in p["columns"]:
            to = p["to"]
            if to == "numeric":
                df[c] = to_numeric_clean(df[c])
            elif to == "datetime":
                df[c] = to_datetime_safe(df[c])
            elif to == "boolean":
                df[c] = _to_bool(df[c])
            else:
                df[c] = df[c].where(df[c].isna(), df[c].astype(str))
        detail = f"{len(p['columns'])} column(s) converted to {p['to']}"

    elif op == "drop_duplicates":
        df = df.drop_duplicates().reset_index(drop=True)
        detail = f"{r0 - len(df):,} duplicate rows removed"

    elif op == "normalize_categories":
        before = sum(int(df[c].nunique()) for c in p["columns"])
        for c in p["columns"]:
            df[c] = normalize_categories(df[c])
        detail = f"{before - sum(int(df[c].nunique()) for c in p['columns'])} spelling variants merged"

    elif op == "drop_columns":
        cols = [c for c in p["columns"] if c in df.columns and c != ctx.get("target")]
        df = df.drop(columns=cols)
        detail = f"{len(cols)} column(s) dropped ({p.get('kind', 'other')})"

    elif op == "drop_rows_missing":
        cols = [c for c in p["columns"] if c in df.columns]
        df = df.dropna(subset=cols).reset_index(drop=True)
        detail = f"{r0 - len(df):,} rows dropped"

    elif op == "remove_outliers":
        mask, info = outlier_mask(df, p["columns"], p.get("method", "iqr"), p.get("factor", 3.0),
                                  p.get("max_fraction", 0.05))
        df = df[~mask].reset_index(drop=True)
        detail = f"{info['total']:,} outlier rows removed" + (" (capped at the safety limit)" if info["capped"] else "")

    elif op == "clip_outliers":
        for c in p["columns"]:
            if pd.api.types.is_numeric_dtype(df[c]):
                lo, hi = df[c].quantile(p["lower_q"]), df[c].quantile(p["upper_q"])
                df[c] = df[c].clip(lo, hi)
        detail = f"{len(p['columns'])} column(s) clipped"

    elif op == "impute":
        n_filled = 0
        for c in p["columns"]:
            s = df[c]
            miss = int(s.isna().sum())
            if miss == 0:
                continue
            strat = p.get("strategy", "median")
            is_num = pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)
            is_dt = pd.api.types.is_datetime64_any_dtype(s)
            if strat in ("median", "mean") and (is_num or is_dt):
                fill = s.median() if strat == "median" else s.mean()
            elif strat == "constant" and p.get("value") is not None:
                fill = p["value"]
            elif strat == "missing_label" and not (is_num or is_dt):
                fill = "Missing"
            else:
                mode = s.mode(dropna=True)
                fill = mode.iloc[0] if len(mode) else ("Missing" if not is_num else 0)
            df[c] = s.fillna(fill)
            n_filled += miss
        detail = f"{n_filled:,} missing cells filled"

    else:
        raise ValueError(f"Unknown clean operation: {op}")

    log = {"op": op, "title": a.get("title", op), "detail": detail, "source": a.get("source", "local"),
           "rows_before": r0, "rows_after": len(df), "cols_before": c0, "cols_after": df.shape[1]}
    return df, log
