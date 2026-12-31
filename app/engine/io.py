"""Reading datasets (CSV/TSV/TXT, Excel, Parquet, JSON) up to 1 GB."""
from __future__ import annotations

import csv
import os
from typing import Callable, Optional

import numpy as np
import pandas as pd

MAX_BYTES = 1_073_741_824  # 1 GB
MISSING_TOKENS = {"", "na", "n/a", "nan", "null", "none", "nil", "-", "--", "?", "#n/a", "#na", "missing"}
Progress = Optional[Callable[[float, str], None]]


class DatasetTooLarge(Exception):
    pass


def normalize_missing(df: pd.DataFrame) -> pd.DataFrame:
    """Trim whitespace in text cells and turn placeholder tokens ('N/A', '?', ...) into NaN."""
    for c in df.columns:
        s = df[c]
        if s.dtype == object or pd.api.types.is_string_dtype(s):
            s = s.astype(object)
            stripped = s.map(lambda v: v.strip() if isinstance(v, str) else v)
            low = stripped.map(lambda v: v.lower() if isinstance(v, str) else v)
            df[c] = stripped.mask(low.isin(MISSING_TOKENS))
    return df


def _downcast(df: pd.DataFrame) -> pd.DataFrame:
    for c in df.select_dtypes(include=["int64"]).columns:
        df[c] = pd.to_numeric(df[c], downcast="integer")
    for c in df.select_dtypes(include=["float64"]).columns:
        df[c] = pd.to_numeric(df[c], downcast="float")
    return df


def _sniff_sep(path: str, enc: str) -> str:
    ext = os.path.splitext(path)[1].lower()
    if ext == ".tsv":
        return "\t"
    with open(path, "r", encoding=enc, errors="replace") as f:
        head = f.read(65536)
    try:
        return csv.Sniffer().sniff(head, delimiters=",;\t|").delimiter
    except csv.Error:
        return ","


def _estimate_rows(path: str, size: int) -> int:
    with open(path, "rb") as f:
        chunk = f.read(2_000_000)
    lines = max(1, chunk.count(b"\n"))
    return max(1, int(size / (len(chunk) / lines)))


def load_dataset(path: str, progress: Progress = None) -> tuple[pd.DataFrame, dict]:
    size = os.path.getsize(path)
    if size > MAX_BYTES:
        raise DatasetTooLarge(f"File is {size / 1e9:.2f} GB; the limit is 1 GB.")
    ext = os.path.splitext(path)[1].lower()
    big = size > 200_000_000
    info = {"path": path, "size_mb": round(size / 1e6, 2), "format": ext.lstrip(".")}
    if progress:
        progress(0.02, "Reading file")

    if ext in (".csv", ".tsv", ".txt"):
        enc = "utf-8"
        try:
            with open(path, "r", encoding="utf-8") as f:
                f.read(1_000_000)
        except UnicodeDecodeError:
            enc = "latin-1"
        sep = _sniff_sep(path, enc)
        est = _estimate_rows(path, size)
        parts, n = [], 0
        for chunk in pd.read_csv(path, sep=sep, encoding=enc, chunksize=200_000, low_memory=False):
            chunk = normalize_missing(chunk)
            if big:
                chunk = _downcast(chunk)
            parts.append(chunk)
            n += len(chunk)
            if progress:
                progress(min(0.9, 0.05 + 0.85 * n / est), f"Read {n:,} rows")
        df = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
        info.update(encoding=enc, separator=sep)
    elif ext in (".xlsx", ".xlsm", ".xls"):
        df = normalize_missing(pd.read_excel(path))
    elif ext == ".parquet":
        df = normalize_missing(pd.read_parquet(path))
    elif ext == ".json":
        try:
            df = pd.read_json(path, lines=True)
        except ValueError:
            df = pd.read_json(path)
        df = normalize_missing(df)
    else:
        raise ValueError(f"Unsupported file type '{ext}'. Use CSV, TSV, Excel, Parquet or JSON.")

    # Unique, string column names
    cols, seen = [], {}
    for c in df.columns:
        c = str(c).strip() or "column"
        seen[c] = seen.get(c, 0) + 1
        cols.append(c if seen[c] == 1 else f"{c}_{seen[c]}")
    df.columns = cols
    df = df.reset_index(drop=True)
    info.update(rows=len(df), cols=df.shape[1])
    if progress:
        progress(1.0, "Loaded")
    return df, info
