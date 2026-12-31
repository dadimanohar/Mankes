"""Detectors: outliers, ID-like columns, duplicate columns and target leakage."""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
from sklearn.model_selection import cross_val_score
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from .profiling import is_text, name_tokens


# ----------------------------------------------------------------- outliers
def continuous_numeric_columns(df: pd.DataFrame, exclude=()) -> list[str]:
    out = []
    for c in df.columns:
        if c in exclude:
            continue
        s = df[c]
        if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s) and s.nunique() > 20:
            out.append(c)
    return out


def outlier_mask(df: pd.DataFrame, columns: list[str], method: str = "iqr", factor: float = 3.0,
                 max_fraction: float = 0.05) -> tuple[pd.Series, dict]:
    """Rows flagged as outliers. Never flags more than `max_fraction` of the rows:
    if the rule would, the threshold is raised so only the most extreme rows go."""
    columns = [c for c in columns if c in df.columns and pd.api.types.is_numeric_dtype(df[c])]
    flagged = pd.Series(False, index=df.index)
    info = {"method": method, "per_column": {}, "total": 0, "capped": False}
    if not columns or len(df) < 20:
        return flagged, info

    if method == "isolation_forest":
        from sklearn.ensemble import IsolationForest
        x = df[columns].astype("float64")
        x = x.fillna(x.median()).replace([np.inf, -np.inf], 0.0)
        iso = IsolationForest(n_estimators=100, contamination=min(max_fraction, 0.03), random_state=0, n_jobs=-1)
        flagged = pd.Series(iso.fit_predict(x) == -1, index=df.index)
        info["total"] = int(flagged.sum())
        return flagged, info

    severity = pd.Series(0.0, index=df.index)
    for c in columns:
        x = df[c].astype("float64")
        if method == "zscore":
            sd = x.std()
            if not sd or np.isnan(sd):
                continue
            d = (x - x.mean()).abs() / sd
        else:
            q1, q3 = x.quantile(0.25), x.quantile(0.75)
            iqr = q3 - q1
            if iqr <= 0:
                continue
            d = np.maximum((q1 - x) / iqr, (x - q3) / iqr).clip(lower=0)
        d = d.fillna(0.0)
        info["per_column"][c] = int((d > factor).sum())
        severity = np.maximum(severity, d)

    eff = factor
    cap = float(np.quantile(severity, 1 - max_fraction))
    if cap > factor:
        eff, info["capped"] = cap, True
    flagged = severity > eff
    info["total"] = int(flagged.sum())
    info["threshold_used"] = round(float(eff), 3)
    return flagged, info


# ---------------------------------------------------------------- id-like
def id_like_columns(df: pd.DataFrame, exclude=()) -> list[str]:
    out = []
    n = len(df)
    if n < 30:
        return out
    for c in df.columns:
        if c in exclude:
            continue
        s = df[c].dropna()
        if s.empty:
            continue
        ratio = s.nunique() / len(s)
        name_hit = re.search(r"(^|[^a-z])(id|uuid|guid|idx|index|key)([^a-z]|$)", c.lower()) is not None
        if name_hit and ratio >= 0.9:
            out.append(c)
        elif pd.api.types.is_integer_dtype(s) and ratio == 1.0:
            sv = s.sort_values().to_numpy()
            if len(sv) > 1 and np.all(np.diff(sv) == 1):
                out.append(c)  # 0..n-1 or 1..n counter
        elif is_text(s) and ratio >= 0.98 and s.astype(str).str.len().mean() < 40:
            out.append(c)  # unique short strings: names, codes, hashes
    return out


def duplicate_columns(df: pd.DataFrame) -> list[tuple[str, str]]:
    """(duplicate, original) pairs of columns holding identical values."""
    seen: dict[tuple, str] = {}
    pairs = []
    for c in df.columns:
        try:
            h = int(pd.util.hash_pandas_object(df[c], index=False).sum())
        except TypeError:
            continue
        key = (h, str(df[c].dtype))
        if key in seen and df[c].equals(df[seen[key]]):
            pairs.append((c, seen[key]))
        else:
            seen.setdefault(key, c)
    return pairs


# ---------------------------------------------------------------- leakage
def _encode_feature(s: pd.Series) -> np.ndarray | None:
    if pd.api.types.is_bool_dtype(s):
        return s.astype(float).to_numpy()
    if pd.api.types.is_numeric_dtype(s):
        x = s.astype("float64")
        return x.fillna(x.median()).replace([np.inf, -np.inf], 0.0).to_numpy()
    if pd.api.types.is_datetime64_any_dtype(s):
        return s.astype("int64").astype("float64").to_numpy()
    return pd.factorize(s.astype(object))[0].astype("float64")


def leakage_suspects(df: pd.DataFrame, target: str, kind: str, max_rows: int = 20000,
                     max_cols: int = 300) -> list[dict]:
    """Features that predict the target almost perfectly on their own, or that look like copies of it.

    risk 'high'   : single-feature score >= 0.98, or rank correlation >= 0.98 (a copy or monotone transform)
    risk 'review' : strong score together with a similar name, or score >= 0.95
    """
    if target not in df.columns or kind not in ("regression", "classification"):
        return []
    d = df.sample(min(len(df), max_rows), random_state=0) if len(df) > max_rows else df
    y = d[target]
    keep = y.notna()
    d, y = d[keep], y[keep]
    if len(d) < 30 or y.nunique() < 2:
        return []
    if kind == "regression":
        if not pd.api.types.is_numeric_dtype(y):
            return []
        y64 = y.astype("float64")
        yv = y64.clip(y64.quantile(0.01), y64.quantile(0.99)).to_numpy()  # robust to extreme target values
        model, scoring = DecisionTreeRegressor(max_depth=6, random_state=0), "r2"
    else:
        yv = pd.factorize(y)[0]
        model, scoring = DecisionTreeClassifier(max_depth=6, random_state=0,
                                                class_weight="balanced"), "balanced_accuracy"
    tn = name_tokens(target)
    out = []
    for c in [c for c in d.columns if c != target][:max_cols]:
        s = d[c]
        if s.nunique() < 2:
            continue
        if is_text(s) and s.astype(str).str.len().mean() > 30:
            continue  # free text
        x = _encode_feature(s)
        if x is None:
            continue
        try:
            sc = float(np.mean(cross_val_score(model, x.reshape(-1, 1), yv, cv=3, scoring=scoring)))
        except ValueError:
            continue
        if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
            rho = abs(float(pd.Series(x).rank().corr(pd.Series(yv).rank())))
            if rho == rho:
                sc = max(sc, rho)
        cn = name_tokens(c)
        name_hit = len(tn) >= 3 and len(cn) >= 3 and (tn in cn or cn in tn)
        risk = None
        if sc >= 0.98:
            risk = "high"
        elif sc >= 0.95 or (name_hit and sc >= 0.85):
            risk = "review"
        if risk:
            out.append({"column": c, "score": round(sc, 4), "name_match": name_hit, "risk": risk})
    return sorted(out, key=lambda r: -r["score"])
