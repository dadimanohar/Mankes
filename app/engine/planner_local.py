"""Rule-based planner. Works offline and is also the safety net when the AI is unavailable.

The AI planner receives the facts found here (leakage suspects, ID columns, ...) so it reasons
from measured evidence rather than guessing.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .catalog import Algo
from .clean import apply_clean_action
from .detect import (continuous_numeric_columns, duplicate_columns, id_like_columns, leakage_suspects,
                     outlier_mask)
from .plan import make, number
from .profiling import is_text, profile_df


def typed_preview(df: pd.DataFrame, kinds: dict, target, max_rows=50000) -> tuple[pd.DataFrame, list[dict]]:
    """Apply the obvious type fixes to a sample so detectors see real numbers and dates."""
    d = df.sample(max_rows, random_state=0) if len(df) > max_rows else df.copy()
    acts = []
    num = [c for c, k in kinds.items() if k == "numeric_text"]
    dt = [c for c, k in kinds.items() if k == "datetime_text"]
    if num:
        acts.append(make("fix_dtype", {"columns": num, "to": "numeric"},
                         "Numbers stored as text (currency signs, thousands separators)."))
    if dt:
        acts.append(make("fix_dtype", {"columns": dt, "to": "datetime"}, "Dates stored as text."))
    for a in acts:
        d, _ = apply_clean_action(d, a, {"target": target})
    return d, acts


def gather_facts(df: pd.DataFrame, ctx: dict, max_missing: float = 0.6) -> dict:
    """Measured findings used by both planners."""
    target, kind = ctx.get("target"), ctx["kind"]
    prof = profile_df(df, target)
    kinds = {c["name"]: c["kind"] for c in prof["columns"]}
    typed, fixes = typed_preview(df, kinds, target)
    n = len(typed)
    facts = {"profile": prof, "kinds": kinds, "fixes": fixes, "typed": typed}
    facts["duplicate_rows"] = int(typed.duplicated().sum())
    facts["high_missing"] = [c for c in typed.columns if c != target and typed[c].isna().mean() > max_missing]
    facts["constant"] = [c for c in typed.columns if c != target and typed[c].nunique(dropna=True) <= 1]
    facts["id_like"] = id_like_columns(typed, exclude=[target] if target else [])
    facts["case_variants"] = []
    for c in typed.columns:
        if kinds.get(c) == "categorical" and is_text(typed[c]):
            v = typed[c].dropna().astype(str)
            if v.str.strip().str.lower().nunique() < v.nunique():
                facts["case_variants"].append(c)
    facts["dup_columns"] = [a for a, _ in duplicate_columns(typed) if a != target]
    facts["leakage"] = leakage_suspects(typed, target, kind) if target and ctx["task"] != "Reinforcement Learning" else []
    return facts


def plan_clean(df: pd.DataFrame, ctx: dict, facts: dict | None = None, max_missing: float = 0.6) -> list[dict]:
    target, kind = ctx.get("target"), ctx["kind"]
    facts = facts or gather_facts(df, ctx, max_missing)
    kinds, typed = facts["kinds"], facts["typed"]
    acts: list[dict] = list(facts["fixes"])

    if facts["case_variants"]:
        acts.append(make("normalize_categories", {"columns": facts["case_variants"]},
                         "The same category is spelled in different ways (capital letters, extra spaces)."))
    if facts["duplicate_rows"]:
        acts.append(make("drop_duplicates", {}, f"{facts['duplicate_rows']:,} rows are exact copies of another row "
                         "(counted on a sample if the file is large)."))

    drops = {"missing": facts["high_missing"], "constant": facts["constant"], "id": facts["id_like"],
             "duplicate": facts["dup_columns"]}
    why = {"missing": f"More than {int(max_missing * 100)}% of the values are empty.",
           "constant": "Every row has the same value, so it carries no information.",
           "id": "Looks like an identifier (unique per row); it cannot generalise to new data.",
           "duplicate": "Holds exactly the same values as another column."}
    dropped: set[str] = set()
    for k, cols in drops.items():
        cols = [c for c in cols if c not in dropped and c != target]
        if cols:
            acts.append(make("drop_columns", {"columns": cols, "kind": k}, why[k]))
            dropped.update(cols)
    for r in facts["leakage"]:
        c = r["column"]
        if c in dropped:
            continue
        if r["risk"] == "high":
            acts.append(make("drop_columns", {"columns": [c], "kind": "leakage"},
                             f"Predicts the target on its own with score {r['score']:.3f}; almost certainly derived "
                             "from it. Keeping it would make results look better than they are.", risk="medium"))
        else:
            acts.append(make("drop_columns", {"columns": [c], "kind": "leakage"},
                             f"Possible leakage (single-column score {r['score']:.3f}"
                             + (", similar name to the target" if r["name_match"] else "")
                             + "). Review before applying.", risk="review", selected=False))
            continue
        dropped.add(c)

    work = typed.drop(columns=[c for c in dropped if c in typed.columns])
    if target and target in work.columns and kind in ("regression", "classification") and work[target].isna().any():
        acts.append(make("drop_rows_missing", {"columns": [target]},
                         "Rows without a target value cannot be used for training."))
    small = [c for c in work.columns if c != target and 0 < work[c].isna().mean() <= 0.005]
    if small:
        acts.append(make("drop_rows_missing", {"columns": small},
                         "Only a handful of rows (under 0.5%) are missing these values; dropping them is safer "
                         "than inventing values."))
    cols_o = continuous_numeric_columns(work, exclude=[target] if kind == "classification" else [])
    if cols_o and ctx["task"] != "Reinforcement Learning":
        mask, info = outlier_mask(work, cols_o, "iqr", 3.0, 0.05)
        if info["total"]:
            acts.append(make("remove_outliers", {"columns": cols_o, "method": "iqr", "factor": 3.0,
                                                 "max_fraction": 0.05},
                             f"About {info['total']:,} rows ({100 * info['total'] / max(1, len(work)):.1f}%) have a "
                             "value more than 3 IQR beyond the quartiles. Removal is capped at 5% of rows.",
                             risk="medium"))
    # impute what is left (small-missing columns are handled by row drops)
    skip = set(small)
    num_c, dt_c, cat_c, lab_c = [], [], [], []
    for c in work.columns:
        if c == target or c in skip or not work[c].isna().any():
            continue
        s, k = work[c], kinds.get(c, "categorical")
        if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
            num_c.append(c)
        elif pd.api.types.is_datetime64_any_dtype(s):
            dt_c.append(c)
        elif s.isna().mean() > 0.2:
            lab_c.append(c)
        else:
            cat_c.append(c)
    if num_c:
        acts.append(make("impute", {"columns": num_c, "strategy": "median"},
                         "Median is robust to the skew typical of numeric data."))
    if dt_c:
        acts.append(make("impute", {"columns": dt_c, "strategy": "median"}, "Median date keeps the time range intact."))
    if cat_c:
        acts.append(make("impute", {"columns": cat_c, "strategy": "mode"}, "Most frequent value."))
    if lab_c:
        acts.append(make("impute", {"columns": lab_c, "strategy": "missing_label"},
                         "Over 20% missing: keep 'Missing' as its own category instead of guessing."))
    return number(acts, "clean")


def plan_prepare(df: pd.DataFrame, ctx: dict) -> list[dict]:
    target, kind, algo = ctx.get("target"), ctx["kind"], ctx["algo"]
    prof = profile_df(df, target)
    kinds = {c["name"]: c for c in prof["columns"]}
    acts: list[dict] = []
    feats = [c for c in df.columns if c != target]
    done = set(ctx.get("done_ops", ()))

    if kind == "classification" and target in df.columns and not pd.api.types.is_numeric_dtype(df[target]):
        acts.append(make("encode_target", {}, "Class labels become integers 0..k-1; the mapping is saved."))

    bools = [c for c in feats if kinds[c]["kind"] == "bool"]
    if bools:
        acts.append(make("bool_to_int", {"columns": bools}, "Yes/No style columns become 0/1."))

    dts = [c for c in feats if kinds[c]["kind"] == "datetime"]
    for c in dts:
        parts = ["year", "month", "day", "dayofweek"]
        if (df[c].dt.hour != 0).any():
            parts.append("hour")
        acts.append(make("datetime_expand", {"columns": [c], "parts": parts, "drop_original": True},
                         f"'{c}' is a date; {algo.name if algo.name != 'Let the app decide' else 'models'} need numbers, "
                         "so it is split into year, month, day and weekday."))

    texts = [c for c in feats if kinds[c]["kind"] == "text"]
    if texts and not (ctx["task"] == "NLP" and algo.text_mode == "keep"):
        n = 50 if ctx["task"] == "NLP" else 20
        acts.append(make("text_features", {"columns": texts, "method": "tfidf_svd", "n_components": n},
                         "Free text is turned into length features plus TF-IDF topics (SVD)."))

    if algo.numeric_only or algo.name == "Let the app decide":
        cats = [c for c in feats if kinds[c]["kind"] == "categorical"]
        low = 10 if (algo.linear or algo.scale != "none") else 8
        multiclass = kind == "classification" and target in df.columns and df[target].nunique() > 2
        groups: dict[str, list[str]] = {"ordinal": [], "onehot": [], "target": [], "frequency": []}
        for c in cats:
            nu = kinds[c]["nunique"]
            if nu <= 2:
                groups["ordinal"].append(c)
            elif nu <= low and algo.onehot_ok:
                groups["onehot"].append(c)
            elif kind in ("regression", "classification") and not multiclass:
                groups["target"].append(c)
            else:
                groups["frequency"].append(c)
        why = {"ordinal": "Only two values: becomes 0/1.",
               "onehot": f"Few categories (up to {low}): one 0/1 column per value, no false ordering.",
               "target": "Many categories (such as city names): replaced by the average target for that "
                         "category, computed out-of-fold so the target does not leak.",
               "frequency": "Many categories: replaced by how often each appears."}
        for m, cols in groups.items():
            if cols:
                acts.append(make("encode_categorical", {"columns": cols, "method": m}, why[m]))

    if algo.linear and "log_transform" not in done:
        sk = [c for c in feats if kinds[c]["kind"] == "numeric" and kinds[c]["nunique"] > 20
              and kinds[c].get("skew", 0) > 1.0 and kinds[c].get("min", -1) >= 0]
        if sk:
            acts.append(make("log_transform", {"columns": sk},
                             "Right-skewed positive columns; log makes linear/neural models fit better."))
    if algo.linear and "drop_correlated" not in done:
        acts.append(make("drop_correlated", {"threshold": 0.95},
                         "Near-duplicate numeric features destabilise linear models."))
    if algo.scale != "none" and "scale" not in done:
        acts.append(make("scale", {"columns": "all_numeric", "method": algo.scale},
                         f"{algo.name} is sensitive to feature scale."))
    return number(acts, "prepare")
