"""Preparation steps with fit/transform, chained into a reusable pipeline.

Every step learns its parameters from the training data (`fit`) and can then be replayed on new
rows (`transform`). Target encoding uses out-of-fold values while fitting so the target does not
leak into the features it is meant to predict.
"""
from __future__ import annotations

import pickle

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler

from .clean import _to_bool
from .profiling import to_datetime_safe

MISSING = "__missing__"


class Step:
    op = ""

    def fit(self, X: pd.DataFrame, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        raise NotImplementedError

    def fit_transform(self, X: pd.DataFrame, y=None) -> pd.DataFrame:
        return self.fit(X, y).transform(X)


class DropColumns(Step):
    op = "drop_columns"

    def __init__(self, columns):
        self.columns = list(columns)

    def transform(self, X):
        return X.drop(columns=[c for c in self.columns if c in X.columns])


class BoolToInt(Step):
    op = "bool_to_int"

    def __init__(self, columns):
        self.columns = list(columns)

    def transform(self, X):
        X = X.copy()
        for c in self.columns:
            if c in X.columns:
                X[c] = pd.to_numeric(_to_bool(X[c]).map({True: 1.0, False: 0.0}), errors="coerce")
        return X


class DatetimeExpand(Step):
    op = "datetime_expand"

    def __init__(self, columns, parts, drop_original=True):
        self.columns, self.parts, self.drop_original = list(columns), list(parts), drop_original
        self.start = {}

    def fit(self, X, y=None):
        for c in self.columns:
            if c in X.columns:
                self.start[c] = to_datetime_safe(X[c]).min()
        return self

    def transform(self, X):
        X = X.copy()
        for c in self.columns:
            if c not in X.columns:
                continue
            s = to_datetime_safe(X[c])
            for part in self.parts:
                name = f"{c}_{part}"
                if part == "is_weekend":
                    X[name] = (s.dt.dayofweek >= 5).astype("float64").where(s.notna())
                elif part == "days_since_start":
                    X[name] = (s - self.start.get(c, s.min())).dt.total_seconds() / 86400.0
                elif part == "quarter":
                    X[name] = s.dt.quarter.astype("float64")
                else:
                    X[name] = getattr(s.dt, part).astype("float64")
            if self.drop_original:
                X = X.drop(columns=[c])
        return X


class EncodeCategorical(Step):
    op = "encode_categorical"

    def __init__(self, columns, method, max_levels=30, smoothing=20.0):
        self.columns, self.method = list(columns), method
        self.max_levels, self.smoothing = max_levels, smoothing
        self.maps: dict = {}
        self.prior = 0.0

    @staticmethod
    def _s(col):
        return col.astype(object).where(col.notna(), MISSING).astype(str)

    def _target_map(self, s, y):
        df = pd.DataFrame({"k": s.to_numpy(), "y": np.asarray(y, dtype="float64")})
        g = df.groupby("k")["y"].agg(["sum", "count"])
        enc = (g["sum"] + self.smoothing * self.prior) / (g["count"] + self.smoothing)
        return enc.to_dict()

    def fit(self, X, y=None):
        self.method_used = {}
        if y is not None:
            self.prior = float(np.nanmean(np.asarray(y, dtype="float64")))
        for c in self.columns:
            if c not in X.columns:
                continue
            s = self._s(X[c])
            method = self.method
            if method == "target" and y is None:
                method = "frequency"
            self.method_used[c] = method
            if method == "onehot":
                self.maps[c] = list(s.value_counts().head(self.max_levels).index)
            elif method == "ordinal":
                self.maps[c] = {k: i for i, k in enumerate(s.value_counts().index)}
            elif method == "frequency":
                self.maps[c] = (s.value_counts() / len(s)).to_dict()
            elif method == "target":
                self.maps[c] = self._target_map(s, y)
        return self

    def transform(self, X):
        X = X.copy()
        for c in self.columns:
            if c not in X.columns:
                continue
            method = self.method_used.get(c, self.method)
            if method == "drop":
                X = X.drop(columns=[c])
                continue
            s = self._s(X[c])
            if method == "onehot":
                for lvl in self.maps[c]:
                    X[f"{c}={lvl}"] = (s == lvl).astype("int8")
                X = X.drop(columns=[c])
            elif method == "ordinal":
                X[c] = s.map(self.maps[c]).fillna(-1).astype("float64")
            elif method == "frequency":
                X[c] = s.map(self.maps[c]).fillna(0.0).astype("float64")
            elif method == "target":
                X[c] = s.map(self.maps[c]).fillna(self.prior).astype("float64")
        return X

    def fit_transform(self, X, y=None):
        """Out-of-fold target encoding so training rows never see their own label."""
        self.fit(X, y)
        out = self.transform(X)
        if y is None:
            return out
        yv = np.asarray(y, dtype="float64")
        for c in self.columns:
            if self.method_used.get(c) != "target" or len(X) < 20:
                continue
            s = self._s(X[c])
            enc = np.full(len(X), self.prior)
            for tr, te in KFold(5, shuffle=True, random_state=0).split(s):
                m = self._target_map(s.iloc[tr], yv[tr])
                enc[te] = s.iloc[te].map(m).fillna(self.prior).to_numpy()
            out[c] = enc
        return out


class TextFeatures(Step):
    op = "text_features"

    def __init__(self, columns, method="tfidf_svd", n_components=20):
        self.columns, self.method, self.n = list(columns), method, n_components
        self.models: dict = {}

    @staticmethod
    def _txt(s):
        return s.fillna("").astype(str)

    def fit(self, X, y=None):
        if self.method != "tfidf_svd":
            return self
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer
        for c in self.columns:
            if c not in X.columns:
                continue
            vec = TfidfVectorizer(max_features=5000, min_df=2 if len(X) > 50 else 1, sublinear_tf=True)
            try:
                m = vec.fit_transform(self._txt(X[c]))
            except ValueError:
                continue
            k = min(self.n, m.shape[1] - 1, m.shape[0] - 1)
            if k >= 1:
                svd = TruncatedSVD(n_components=k, random_state=0).fit(m)
                self.models[c] = (vec, svd)
        return self

    def transform(self, X):
        X = X.copy()
        for c in self.columns:
            if c not in X.columns:
                continue
            if self.method == "keep":
                continue
            if self.method == "drop":
                X = X.drop(columns=[c])
                continue
            t = self._txt(X[c])
            X[f"{c}_chars"] = t.str.len().astype("float64")
            X[f"{c}_words"] = t.str.split().str.len().astype("float64")
            if self.method == "tfidf_svd" and c in self.models:
                vec, svd = self.models[c]
                z = svd.transform(vec.transform(t))
                for i in range(z.shape[1]):
                    X[f"{c}_svd{i + 1}"] = z[:, i]
            X = X.drop(columns=[c])
        return X


class LogTransform(Step):
    op = "log_transform"

    def __init__(self, columns):
        self.columns, self.shift = list(columns), {}

    def fit(self, X, y=None):
        for c in self.columns:
            if c in X.columns:
                self.shift[c] = max(0.0, -float(X[c].min()))
        return self

    def transform(self, X):
        X = X.copy()
        for c in self.columns:
            if c in X.columns:
                X[c] = np.log1p((X[c].astype("float64") + self.shift.get(c, 0.0)).clip(lower=0))
        return X


class DropCorrelated(Step):
    op = "drop_correlated"

    def __init__(self, threshold=0.95):
        self.threshold, self.drop = threshold, []

    def fit(self, X, y=None):
        num = X.select_dtypes(include=[np.number])
        if num.shape[1] < 2 or num.shape[1] > 1500:
            return self
        corr = num.corr().abs()
        upper = corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1))
        self.drop = [c for c in upper.columns if (upper[c] > self.threshold).any()]
        return self

    def transform(self, X):
        return X.drop(columns=[c for c in self.drop if c in X.columns])


class Scale(Step):
    op = "scale"

    def __init__(self, columns="all_numeric", method="standard"):
        self.columns, self.method = columns, method
        self.cols, self.scaler = [], None

    def fit(self, X, y=None):
        if self.columns == "all_numeric":
            cand = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c]) and X[c].nunique() > 2]
        else:
            cand = [c for c in self.columns if c in X.columns]
        self.cols = cand
        if cand:
            cls = {"standard": StandardScaler, "minmax": MinMaxScaler, "robust": RobustScaler}[self.method]
            self.scaler = cls().fit(X[cand].astype("float64"))
        return self

    def transform(self, X):
        X = X.copy()
        if self.cols and self.scaler is not None:
            X[self.cols] = self.scaler.transform(X[self.cols].astype("float64"))
        return X


class EncodeTarget:
    """Not a feature step: maps class labels to 0..k-1."""
    op = "encode_target"

    def __init__(self):
        self.classes: list = []

    def fit(self, y: pd.Series):
        self.classes = sorted(y.dropna().unique().tolist(), key=str)
        return self

    def transform(self, y: pd.Series) -> pd.Series:
        m = {k: i for i, k in enumerate(self.classes)}
        return y.map(m).astype("float64")


STEP_CLASSES = {"drop_columns": DropColumns, "bool_to_int": BoolToInt, "datetime_expand": DatetimeExpand,
                "encode_categorical": EncodeCategorical, "text_features": TextFeatures,
                "log_transform": LogTransform, "drop_correlated": DropCorrelated, "scale": Scale}


def build_step(a: dict):
    op, p = a["op"], a["params"]
    if op == "encode_target":
        return EncodeTarget()
    if op == "drop_columns":
        return DropColumns(p["columns"])
    if op == "bool_to_int":
        return BoolToInt(p["columns"])
    if op == "datetime_expand":
        return DatetimeExpand(p["columns"], p["parts"], p.get("drop_original", True))
    if op == "encode_categorical":
        return EncodeCategorical(p["columns"], p["method"])
    if op == "text_features":
        return TextFeatures(p["columns"], p["method"], p.get("n_components", 20))
    if op == "log_transform":
        return LogTransform(p["columns"])
    if op == "drop_correlated":
        return DropCorrelated(p.get("threshold", 0.95))
    if op == "scale":
        return Scale(p.get("columns", "all_numeric"), p.get("method", "standard"))
    raise ValueError(f"Unknown prepare operation: {op}")


class PreparePipeline:
    """Ordered, fitted steps. `apply` fits a step on the current data and records it."""

    def __init__(self, target: str | None = None):
        self.target = target
        self.steps: list = []

    def apply(self, df: pd.DataFrame, a: dict) -> tuple[pd.DataFrame, dict]:
        r0, c0 = len(df), df.shape[1]
        step = build_step(a)
        t = self.target if self.target in df.columns else None
        y = df[t] if t else None
        X = df.drop(columns=[t]) if t else df
        if isinstance(step, EncodeTarget):
            step.fit(y)
            out = df.copy()
            out[t] = step.transform(y)
            detail = f"{len(step.classes)} classes -> 0..{len(step.classes) - 1}"
        else:
            yn = None
            if y is not None:
                yn = y if pd.api.types.is_numeric_dtype(y) else None
                if yn is not None and yn.nunique() > 2 and not _is_regression_like(yn):
                    yn = None  # multiclass codes are not a meaningful mean
            X2 = step.fit_transform(X, yn)
            out = pd.concat([X2, y], axis=1) if t else X2
            detail = f"{X.shape[1]} -> {X2.shape[1]} feature columns"
        self.steps.append(step)
        log = {"op": a["op"], "title": a.get("title", a["op"]), "detail": detail,
               "source": a.get("source", "local"), "rows_before": r0, "rows_after": len(out),
               "cols_before": c0, "cols_after": out.shape[1]}
        return out, log

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Replay on new rows that already went through cleaning."""
        t = self.target if self.target in df.columns else None
        y = df[t] if t else None
        X = df.drop(columns=[t]) if t else df
        for s in self.steps:
            if isinstance(s, EncodeTarget):
                if y is not None:
                    y = s.transform(y)
            else:
                X = s.transform(X)
        return pd.concat([X, y], axis=1) if y is not None else X

    def save(self, path: str):
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path: str) -> "PreparePipeline":
        with open(path, "rb") as f:
            return pickle.load(f)


def _is_regression_like(y: pd.Series) -> bool:
    return y.nunique() > 15
