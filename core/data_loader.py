"""Dataset loading with chunked CSV support, Excel support, and safe persistence."""

from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd

from config import settings
from utils.helpers import format_bytes, sanitize_filename, sha256_bytes, timestamp_slug
from utils.validators import validate_uploaded_file


@dataclass
class LoadedDatasetMeta:
    """Metadata captured when a dataset is loaded."""

    original_filename: str
    stored_filename: str
    stored_path: str
    file_extension: str
    file_size_bytes: int
    file_size_human: str
    content_hash: str
    row_count: int
    column_count: int
    sheet_name: Optional[str] = None
    chunked_load: bool = False


def save_uploaded_bytes(filename: str, raw_bytes: bytes) -> tuple[Path, str]:
    """Validate and persist uploaded file bytes safely under uploads_dir."""
    ok, msg = validate_uploaded_file(filename, len(raw_bytes))
    if not ok:
        raise ValueError(msg)

    settings.ensure_directories()
    safe_name = sanitize_filename(filename)
    file_hash = sha256_bytes(raw_bytes)
    stored_name = f"{timestamp_slug()}_{file_hash[:8]}_{safe_name}"
    dest_path = settings.uploads_dir / stored_name
    dest_path.write_bytes(raw_bytes)
    return dest_path, file_hash


def load_dataframe_from_path(
    file_path: str | Path,
    sheet_name: Optional[str | int] = None,
    chunk_size: Optional[int] = None,
    max_rows: Optional[int] = None,
) -> tuple[pd.DataFrame, bool]:
    """Load CSV or Excel dataset safely. Uses chunked reading for large CSV files."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")

    ext = path.suffix.lower()
    chunk_size = chunk_size or settings.chunk_size_rows
    chunked_used = False

    if ext == ".csv":
        file_size = path.stat().st_size
        use_chunks = file_size >= 15 * 1024 * 1024  # >= 15 MB
        encoding = _detect_csv_encoding(path)
        if use_chunks:
            chunked_used = True
            chunks: list[pd.DataFrame] = []
            loaded_rows = 0
            for chunk in pd.read_csv(path, encoding=encoding, chunksize=chunk_size, low_memory=False):
                if max_rows is not None:
                    remaining = max_rows - loaded_rows
                    if remaining <= 0:
                        break
                    chunk = chunk.iloc[:remaining]
                chunks.append(chunk)
                loaded_rows += len(chunk)
            df = pd.concat(chunks, ignore_index=True) if chunks else pd.DataFrame()
        else:
            df = pd.read_csv(path, encoding=encoding, nrows=max_rows, low_memory=False)
    elif ext in (".xlsx", ".xls"):
        df = pd.read_excel(path, sheet_name=sheet_name if sheet_name is not None else 0, nrows=max_rows)
        if isinstance(df, dict):
            first_key = next(iter(df))
            df = df[first_key]
    else:
        raise ValueError(f"Unsupported file format: {ext}")

    # Normalize column whitespace while preserving names
    df.columns = [str(c).strip() for c in df.columns]
    return df, chunked_used


def list_excel_sheets(raw_bytes: bytes) -> list[str]:
    """Return available sheet names for an uploaded Excel workbook."""
    with pd.ExcelFile(io.BytesIO(raw_bytes)) as xls:
        return list(xls.sheet_names)


def load_uploaded_dataset(
    filename: str,
    raw_bytes: bytes,
    sheet_name: Optional[str | int] = None,
) -> tuple[pd.DataFrame, LoadedDatasetMeta]:
    """Validate, persist, and load an uploaded CSV/Excel file into a DataFrame."""
    stored_path, file_hash = save_uploaded_bytes(filename, raw_bytes)
    df, chunked = load_dataframe_from_path(stored_path, sheet_name=sheet_name)

    meta = LoadedDatasetMeta(
        original_filename=filename,
        stored_filename=stored_path.name,
        stored_path=str(stored_path),
        file_extension=stored_path.suffix.lower(),
        file_size_bytes=len(raw_bytes),
        file_size_human=format_bytes(len(raw_bytes)),
        content_hash=file_hash,
        row_count=int(len(df)),
        column_count=int(len(df.columns)),
        sheet_name=str(sheet_name) if sheet_name is not None else None,
        chunked_load=chunked,
    )
    return df, meta


def load_sample_dataset() -> tuple[pd.DataFrame, LoadedDatasetMeta]:
    """Load the bundled synthetic survey dataset."""
    path = settings.sample_data_path
    if not path.exists():
        from utils.sample_data_generator import generate_sample_survey_csv

        generate_sample_survey_csv(path)

    raw_bytes = path.read_bytes()
    df, chunked = load_dataframe_from_path(path)
    meta = LoadedDatasetMeta(
        original_filename=path.name,
        stored_filename=path.name,
        stored_path=str(path),
        file_extension=".csv",
        file_size_bytes=len(raw_bytes),
        file_size_human=format_bytes(len(raw_bytes)),
        content_hash=sha256_bytes(raw_bytes),
        row_count=int(len(df)),
        column_count=int(len(df.columns)),
        sheet_name=None,
        chunked_load=chunked,
    )
    return df, meta


def _detect_csv_encoding(path: Path) -> str:
    """Attempt common encodings without failing on BOM or Latin-1 CSVs."""
    for enc in ("utf-8-sig", "utf-8", "latin-1", "cp1252"):
        try:
            with open(path, "r", encoding=enc) as fh:
                fh.read(8192)
            return enc
        except UnicodeDecodeError:
            continue
    return "latin-1"


def dataframe_to_csv_bytes(df: pd.DataFrame) -> bytes:
    """Serialize DataFrame to UTF-8 CSV bytes for download."""
    return df.to_csv(index=False).encode("utf-8")
