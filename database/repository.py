"""Parameterized CRUD repository for PublicPulse database persistence."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from sqlalchemy import desc, select

from config import settings
from database.connection import get_session
from database.models import (
    AnalysisHistory,
    CleaningOperation,
    Dataset,
    DatasetMetadata,
    GeneratedReport,
    User,
    UserPreference,
)
from utils.helpers import hash_password, safe_json_value


def _sanitize_dict(d: Dict[str, Any]) -> Dict[str, Any]:
    return {str(k): safe_json_value(v) if not isinstance(v, (dict, list)) else v for k, v in d.items()}


def register_dataset(
    name: str,
    original_filename: str,
    stored_path: str,
    file_extension: str,
    file_size_bytes: int,
    content_hash: str,
    row_count: int,
    column_count: int,
    completeness_pct: float = 0.0,
    duplicate_row_count: int = 0,
    column_schema: Optional[Dict[str, Any]] = None,
    survey_role_mapping: Optional[Dict[str, Any]] = None,
    is_synthetic: bool = False,
    owner_id: Optional[int] = None,
) -> Dataset:
    """Persist a newly uploaded or loaded dataset and its metadata."""
    with get_session() as session:
        ds = Dataset(
            owner_id=owner_id,
            name=name,
            original_filename=original_filename,
            stored_path=stored_path,
            file_extension=file_extension,
            file_size_bytes=file_size_bytes,
            content_hash=content_hash,
            row_count=row_count,
            column_count=column_count,
            is_synthetic=is_synthetic,
        )
        session.add(ds)
        session.flush()

        meta = DatasetMetadata(
            dataset_id=ds.id,
            completeness_pct=completeness_pct,
            duplicate_row_count=duplicate_row_count,
            column_schema_json=column_schema or {},
            survey_role_mapping_json=survey_role_mapping or {},
        )
        session.add(meta)
        session.flush()
        session.refresh(ds)
        return ds


def list_datasets(limit: int = 50) -> List[Dataset]:
    """Return uploaded datasets ordered by most recent first."""
    with get_session() as session:
        stmt = select(Dataset).order_by(desc(Dataset.uploaded_at)).limit(limit)
        return list(session.scalars(stmt).all())


def get_dataset_by_id(dataset_id: int) -> Optional[Dataset]:
    """Fetch a dataset by primary key."""
    with get_session() as session:
        return session.get(Dataset, dataset_id)


def delete_dataset(dataset_id: int) -> bool:
    """Delete a dataset record and cascaded metadata/history."""
    with get_session() as session:
        ds = session.get(Dataset, dataset_id)
        if not ds:
            return False
        session.delete(ds)
        return True


def log_cleaning_operation(
    dataset_id: int,
    config_dict: Dict[str, Any],
    summary_dict: Dict[str, Any],
    rows_before: int,
    rows_after: int,
    completeness_before: float,
    completeness_after: float,
) -> CleaningOperation:
    """Record a cleaning run audit entry."""
    with get_session() as session:
        entry = CleaningOperation(
            dataset_id=dataset_id,
            config_json=_sanitize_dict(config_dict),
            summary_json=_sanitize_dict(summary_dict),
            rows_before=rows_before,
            rows_after=rows_after,
            completeness_before=completeness_before,
            completeness_after=completeness_after,
        )
        session.add(entry)
        session.flush()
        session.refresh(entry)
        return entry


def list_cleaning_operations(dataset_id: int, limit: int = 20) -> List[CleaningOperation]:
    with get_session() as session:
        stmt = (
            select(CleaningOperation)
            .where(CleaningOperation.dataset_id == dataset_id)
            .order_by(desc(CleaningOperation.created_at))
            .limit(limit)
        )
        return list(session.scalars(stmt).all())


def log_analysis(
    dataset_id: int,
    analysis_type: str,
    parameters: Dict[str, Any],
    results_summary: Dict[str, Any],
) -> AnalysisHistory:
    """Persist an executed analytical test or model summary."""
    with get_session() as session:
        entry = AnalysisHistory(
            dataset_id=dataset_id,
            analysis_type=analysis_type,
            parameters_json=_sanitize_dict(parameters),
            results_summary_json=_sanitize_dict(results_summary),
        )
        session.add(entry)
        session.flush()
        session.refresh(entry)
        return entry


def list_analyses(dataset_id: Optional[int] = None, limit: int = 50) -> List[AnalysisHistory]:
    with get_session() as session:
        stmt = select(AnalysisHistory).order_by(desc(AnalysisHistory.created_at)).limit(limit)
        if dataset_id is not None:
            stmt = stmt.where(AnalysisHistory.dataset_id == dataset_id)
        return list(session.scalars(stmt).all())


def record_generated_report(
    dataset_id: int,
    report_title: str,
    file_path: str,
    file_size_bytes: int,
    sections_included: List[str],
) -> GeneratedReport:
    """Persist metadata for a generated PDF report."""
    with get_session() as session:
        rec = GeneratedReport(
            dataset_id=dataset_id,
            report_title=report_title,
            file_path=file_path,
            file_size_bytes=file_size_bytes,
            sections_included_json=sections_included,
        )
        session.add(rec)
        session.flush()
        session.refresh(rec)
        return rec


def list_generated_reports(dataset_id: Optional[int] = None, limit: int = 30) -> List[GeneratedReport]:
    with get_session() as session:
        stmt = select(GeneratedReport).order_by(desc(GeneratedReport.created_at)).limit(limit)
        if dataset_id is not None:
            stmt = stmt.where(GeneratedReport.dataset_id == dataset_id)
        return list(session.scalars(stmt).all())


def create_user(username: str, password: str, email: Optional[str] = None, role: str = "analyst") -> User:
    """Create a user with salted PBKDF2 password hash."""
    with get_session() as session:
        user = User(
            username=username.strip(),
            email=email.strip() if email else None,
            password_hash=hash_password(password, settings.secret_key),
            role=role,
        )
        session.add(user)
        session.flush()
        pref = UserPreference(user_id=user.id)
        session.add(pref)
        session.flush()
        session.refresh(user)
        return user


def authenticate_user(username: str, password: str) -> Optional[User]:
    """Verify credentials using salted hash comparison."""
    expected = hash_password(password, settings.secret_key)
    with get_session() as session:
        stmt = select(User).where(User.username == username.strip(), User.is_active.is_(True))
        user = session.scalars(stmt).first()
        if user and user.password_hash == expected:
            return user
        return None
