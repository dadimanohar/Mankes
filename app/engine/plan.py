"""The action plan: a whitelist of operations the AI (or local rules) may propose.

Nothing in a plan is executable code. Each action is {op, params} and is validated here
before the local Python engine runs it, so the AI can only choose from known operations.
"""
from __future__ import annotations

import copy

CLEAN_OPS = {
    "fix_dtype": {"columns": "list", "to": ["numeric", "datetime", "boolean", "string"]},
    "drop_duplicates": {},
    "normalize_categories": {"columns": "list"},
    "drop_columns": {"columns": "list", "kind": ["id", "constant", "missing", "duplicate", "leakage", "other"]},
    "drop_rows_missing": {"columns": "list"},
    "remove_outliers": {"columns": "list", "method": ["iqr", "zscore", "isolation_forest"],
                        "factor": "float", "max_fraction": "float"},
    "clip_outliers": {"columns": "list", "lower_q": "float", "upper_q": "float"},
    "impute": {"columns": "list", "strategy": ["median", "mean", "mode", "constant", "missing_label"],
               "value": "any"},
}
PREPARE_OPS = {
    "encode_target": {},
    "bool_to_int": {"columns": "list"},
    "datetime_expand": {"columns": "list", "parts": "strlist", "drop_original": "bool"},
    "text_features": {"columns": "list", "method": ["tfidf_svd", "length_stats", "keep", "drop"],
                      "n_components": "int"},
    "encode_categorical": {"columns": "list", "method": ["onehot", "ordinal", "frequency", "target", "drop"]},
    "log_transform": {"columns": "list"},
    "drop_correlated": {"threshold": "float"},
    "scale": {"columns": "list_or_all", "method": ["standard", "minmax", "robust"]},
    "drop_columns": {"columns": "list", "kind": ["id", "constant", "missing", "duplicate", "leakage", "other"]},
}
DATETIME_PARTS = ["year", "month", "day", "dayofweek", "hour", "quarter", "dayofyear", "is_weekend",
                  "days_since_start"]
OPS = {"clean": CLEAN_OPS, "prepare": PREPARE_OPS}

TARGET_PROTECTED = {"drop_columns", "scale", "log_transform", "encode_categorical", "bool_to_int",
                    "datetime_expand", "text_features", "drop_correlated"}


def make(op: str, params: dict, reason: str, source: str = "local", risk: str = "low",
         selected: bool = True) -> dict:
    return {"id": "", "op": op, "params": params, "reason": reason, "source": source, "risk": risk,
            "selected": selected}


def describe(a: dict) -> str:
    p, op = a["params"], a["op"]

    def cols(k="columns"):
        v = p.get(k) or []
        if v == "all_numeric":
            return "all numeric columns"
        v = list(v)
        return ", ".join(v[:6]) + (f" and {len(v) - 6} more" if len(v) > 6 else "")

    if op == "fix_dtype":
        return f"Convert to {p.get('to')}: {cols()}"
    if op == "drop_duplicates":
        return "Remove duplicate rows"
    if op == "normalize_categories":
        return f"Unify category spelling (case and spaces): {cols()}"
    if op == "drop_columns":
        return f"Drop columns: {cols()}"
    if op == "drop_rows_missing":
        return f"Drop rows with missing values in: {cols()}"
    if op == "remove_outliers":
        return f"Remove outlier rows ({p.get('method')}) using: {cols()}"
    if op == "clip_outliers":
        return f"Clip extreme values (percentile cap) in: {cols()}"
    if op == "impute":
        return f"Fill missing values ({p.get('strategy')}): {cols()}"
    if op == "encode_target":
        return "Encode target labels as integers"
    if op == "bool_to_int":
        return f"Convert yes/no columns to 0/1: {cols()}"
    if op == "datetime_expand":
        return f"Split date/time into numeric parts ({', '.join(p.get('parts', []))}): {cols()}"
    if op == "text_features":
        return f"Text columns ({p.get('method')}): {cols()}"
    if op == "encode_categorical":
        return f"Encode categories ({p.get('method')}): {cols()}"
    if op == "log_transform":
        return f"Log-transform skewed columns: {cols()}"
    if op == "drop_correlated":
        return f"Drop highly correlated features (|r| > {p.get('threshold', 0.95)})"
    if op == "scale":
        return f"Scale features ({p.get('method')}): {cols()}"
    return op


def validate_plan(actions: list[dict], columns: list[str], stage: str, target: str | None,
                  source: str = "ai") -> tuple[list[dict], list[str]]:
    """Keep only well-formed actions on existing columns. Returns (valid actions, warnings)."""
    spec_all = OPS[stage]
    lower = {c.lower(): c for c in columns}
    colset = set(columns)
    out, warns = [], []
    for i, raw in enumerate(actions or []):
        if not isinstance(raw, dict):
            warns.append(f"Ignored step {i + 1}: not an object")
            continue
        op, params = raw.get("op"), copy.deepcopy(raw.get("params") or {})
        if op not in spec_all:
            warns.append(f"Ignored unknown operation '{op}'")
            continue
        spec = spec_all[op]
        ok = True
        for key, rule in spec.items():
            val = params.get(key)
            if rule in ("list", "list_or_all"):
                if rule == "list_or_all" and val in ("all_numeric", None):
                    params[key] = "all_numeric"
                    continue
                if isinstance(val, str):
                    val = [val]
                val = [lower.get(str(v).lower(), v) for v in (val or [])]
                missing = [v for v in val if v not in colset]
                if missing:
                    warns.append(f"{op}: ignored unknown columns {missing[:4]}")
                val = [v for v in val if v in colset]
                if target and op in TARGET_PROTECTED and target in val:
                    val = [v for v in val if v != target]
                    warns.append(f"{op}: target column '{target}' is protected and was left out")
                params[key] = val
                if not val:
                    ok = False
            elif rule == "strlist":
                params[key] = [str(v) for v in val] if isinstance(val, (list, tuple)) else []
            elif isinstance(rule, list):
                if val not in rule:
                    if val is None and rule:
                        params[key] = rule[0] if key != "kind" else "other"
                    else:
                        warns.append(f"{op}: invalid {key} '{val}'")
                        ok = False
            elif rule == "float":
                try:
                    params[key] = float(val) if val is not None else None
                except (TypeError, ValueError):
                    params[key] = None
            elif rule == "int":
                try:
                    params[key] = int(val) if val is not None else None
                except (TypeError, ValueError):
                    params[key] = None
        if not ok:
            continue
        # sane defaults and clamps
        if op == "remove_outliers":
            params["factor"] = min(max(params.get("factor") or 3.0, 1.5), 10.0)
            params["max_fraction"] = min(max(params.get("max_fraction") or 0.05, 0.001), 0.10)
        if op == "clip_outliers":
            params["lower_q"] = min(max(params.get("lower_q") or 0.01, 0.0), 0.2)
            params["upper_q"] = min(max(params.get("upper_q") or 0.99, 0.8), 1.0)
        if op == "datetime_expand":
            parts = [p for p in (params.get("parts") or []) if p in DATETIME_PARTS]
            params["parts"] = parts or ["year", "month", "day", "dayofweek"]
            params["drop_original"] = bool(params.get("drop_original", True))
        if op == "text_features":
            params["n_components"] = min(max(params.get("n_components") or 20, 2), 100)
        if op == "drop_correlated":
            params["threshold"] = min(max(params.get("threshold") or 0.95, 0.8), 0.999)
        risk = raw.get("risk") if raw.get("risk") in ("low", "medium", "review") else "low"
        out.append({"id": f"{stage[0]}{len(out) + 1}", "op": op, "params": params,
                    "reason": str(raw.get("reason") or "")[:300], "source": source, "risk": risk,
                    "selected": bool(raw.get("selected", risk != "review"))})
    return out, warns


def number(actions: list[dict], stage: str) -> list[dict]:
    for i, a in enumerate(actions, 1):
        a["id"] = f"{stage[0]}{i}"
    return actions


SHORT = {"fix_dtype": "Types corrected", "drop_duplicates": "Duplicate rows removed",
         "normalize_categories": "Spellings unified", "drop_rows_missing": "Rows with gaps dropped",
         "remove_outliers": "Outlier rows removed", "clip_outliers": "Extremes clipped",
         "impute": "Missing values filled", "encode_target": "Target encoded", "bool_to_int": "Yes/No to 0/1",
         "datetime_expand": "Dates split into parts", "text_features": "Text vectorised",
         "encode_categorical": "Categories encoded", "log_transform": "Log transform",
         "drop_correlated": "Correlated features dropped", "scale": "Features scaled"}


def short_label(a: dict) -> str:
    if a["op"] == "drop_columns":
        k = a["params"].get("kind", "other")
        return {"id": "ID columns dropped", "constant": "Constant columns dropped", "missing": "Mostly-empty columns dropped",
                "duplicate": "Duplicate columns dropped", "leakage": "Leaky columns dropped"}.get(k, "Columns dropped")
    return SHORT.get(a["op"], a["op"])
