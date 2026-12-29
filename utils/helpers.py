"""Utility helpers for formatting, hashing, and safe file operations."""

from __future__ import annotations

import hashlib
import re
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def sanitize_filename(filename: str) -> str:
    """Return a filesystem-safe filename preserving the original extension."""
    path = Path(filename)
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", path.stem).strip("._") or "dataset"
    ext = path.suffix.lower()
    return f"{stem}{ext}"


def sha256_bytes(data: bytes) -> str:
    """Compute SHA-256 hex digest for raw file bytes."""
    return hashlib.sha256(data).hexdigest()


def format_bytes(num_bytes: int | float) -> str:
    """Human-readable byte size formatting."""
    size = float(max(0, num_bytes))
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024.0 or unit == "GB":
            return f"{size:.2f} {unit}" if unit != "B" else f"{int(size)} B"
        size /= 1024.0
    return f"{size:.2f} GB"


def format_number(value: Any, decimals: int = 2) -> str:
    """Safely format numeric values for UI display."""
    if value is None or (isinstance(value, float) and (np.isnan(value) or np.isinf(value))):
        return "N/A"
    if isinstance(value, (int, np.integer)):
        return f"{int(value):,}"
    if isinstance(value, (float, np.floating)):
        return f"{float(value):,.{decimals}f}"
    return str(value)


def format_pvalue(p: float | None) -> str:
    """Format statistical p-values clearly."""
    if p is None or (isinstance(p, float) and np.isnan(p)):
        return "N/A"
    if p < 0.0001:
        return "< 0.0001"
    return f"{p:.4f}"


def timestamp_slug() -> str:
    """UTC timestamp suitable for filenames."""
    return datetime.utcnow().strftime("%Y%m%d_%H%M%S")


def hash_password(password: str, salt: str) -> str:
    """Deterministic salted PBKDF2 password hash (standard library)."""
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), 120_000)
    return dk.hex()


def safe_json_value(val: Any) -> Any:
    """Convert numpy/pandas scalars into JSON-serializable Python types."""
    if isinstance(val, (np.integer,)):
        return int(val)
    if isinstance(val, (np.floating,)):
        f = float(val)
        return None if (np.isnan(f) or np.isinf(f)) else f
    if isinstance(val, (np.bool_,)):
        return bool(val)
    if isinstance(val, (pd.Timestamp, datetime)):
        return val.isoformat()
    if pd.isna(val):
        return None
    return val
