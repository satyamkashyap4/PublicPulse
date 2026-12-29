"""Input and file upload validation helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

from config import settings
from utils.helpers import format_bytes


def validate_uploaded_file(filename: str, size_bytes: int) -> Tuple[bool, str]:
    """Validate uploaded file extension, filename safety, and size limits."""
    if not filename or not filename.strip():
        return False, "Filename is empty."

    ext = Path(filename).suffix.lower()
    if ext not in settings.allowed_extensions:
        allowed = ", ".join(settings.allowed_extensions)
        return False, f"Unsupported file type '{ext}'. Allowed formats: {allowed}."

    if size_bytes <= 0:
        return False, "Uploaded file is empty (0 bytes)."

    max_bytes = settings.max_upload_size_mb * 1024 * 1024
    if size_bytes > max_bytes:
        return (
            False,
            f"File size ({format_bytes(size_bytes)}) exceeds the configured limit "
            f"of {settings.max_upload_size_mb} MB.",
        )

    return True, "OK"


def is_likely_pii_column(column_name: str) -> bool:
    """Heuristic check to flag columns that may contain personally identifiable info."""
    lowered = column_name.strip().lower()
    pii_tokens = (
        "email",
        "phone",
        "mobile",
        "ssn",
        "aadhaar",
        "passport",
        "address",
        "street",
        "full_name",
        "first_name",
        "last_name",
        "dob",
        "birth",
        "ip_address",
        "credit_card",
        "bank",
    )
    return any(tok in lowered for tok in pii_tokens)
