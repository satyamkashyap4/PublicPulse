"""Database engine management with PostgreSQL primary and SQLite fallback."""

from __future__ import annotations

import logging
from contextlib import contextmanager
from typing import Generator, Optional

from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from config import settings
from database.models import Base

logger = logging.getLogger(__name__)

_engine: Optional[Engine] = None
_SessionLocal: Optional[sessionmaker] = None
_active_backend: str = "uninitialized"
_fallback_reason: Optional[str] = None


def _build_engine(url: str) -> Engine:
    kwargs = {"future": True, "pool_pre_ping": True}
    if url.startswith("sqlite"):
        kwargs["connect_args"] = {"check_same_thread": False}
    return create_engine(url, **kwargs)


def init_database(custom_url: Optional[str] = None) -> tuple[str, Optional[str]]:
    """Initialize SQLAlchemy engine, create tables, and fall back to SQLite if Postgres is unavailable."""
    global _engine, _SessionLocal, _active_backend, _fallback_reason

    target_url = custom_url or settings.database_url
    try:
        eng = _build_engine(target_url)
        with eng.connect() as conn:
            conn.execute(text("SELECT 1"))
        Base.metadata.create_all(bind=eng)
        _engine = eng
        _SessionLocal = sessionmaker(bind=eng, autoflush=False, autocommit=False, expire_on_commit=False)
        _active_backend = "postgresql" if "postgres" in target_url.lower() else "sqlite"
        _fallback_reason = None
    except Exception as exc:
        logger.warning("Primary database connection failed (%s). Falling back to SQLite.", exc)
        settings.ensure_directories()
        fallback_url = settings.fallback_sqlite_url
        eng = _build_engine(fallback_url)
        Base.metadata.create_all(bind=eng)
        _engine = eng
        _SessionLocal = sessionmaker(bind=eng, autoflush=False, autocommit=False, expire_on_commit=False)
        _active_backend = "sqlite"
        _fallback_reason = str(exc)

    return _active_backend, _fallback_reason


def get_engine() -> Engine:
    """Return initialized SQLAlchemy engine."""
    if _engine is None:
        init_database()
    assert _engine is not None
    return _engine


def get_db_status() -> dict:
    """Return safe database connectivity metadata (never exposes passwords)."""
    if _engine is None:
        init_database()
    return {
        "backend": _active_backend,
        "fallback_active": _fallback_reason is not None,
        "fallback_reason": _fallback_reason,
    }


@contextmanager
def get_session() -> Generator[Session, None, None]:
    """Provide a transactional SQLAlchemy session scope."""
    if _SessionLocal is None:
        init_database()
    assert _SessionLocal is not None
    session = _SessionLocal()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()
