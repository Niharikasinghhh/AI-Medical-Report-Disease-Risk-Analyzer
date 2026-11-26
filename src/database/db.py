"""
src/database/db.py

Engine/session management. This is the ONLY module that should ever call
`create_engine` — everything else imports `get_session()` from here.

Because the URL comes from config.yaml (or the DATABASE_URL env var), the
same code targets SQLite locally and MySQL in production without changes.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker, Session

from src.database.models import Base
from src.utils.config import get_config, PROJECT_ROOT

_engine = None
_SessionLocal = None


def _build_engine():
    config = get_config()
    url = config["database"]["url"]

    # For a relative sqlite:/// URL, make sure the parent directory exists
    # and the path resolves relative to the project root, not the CWD the
    # app happens to be launched from.
    connect_args = {}
    if url.startswith("sqlite:///") and not url.startswith("sqlite:////"):
        relative_path = url.replace("sqlite:///", "", 1)
        abs_path = PROJECT_ROOT / relative_path
        abs_path.parent.mkdir(parents=True, exist_ok=True)
        url = f"sqlite:///{abs_path}"
        connect_args = {"check_same_thread": False}  # needed for Streamlit's threading model

    return create_engine(url, connect_args=connect_args)


def init_db() -> None:
    """Create all tables if they don't already exist. Safe to call on
    every app startup."""
    global _engine, _SessionLocal
    _engine = _build_engine()
    Base.metadata.create_all(bind=_engine)
    _SessionLocal = sessionmaker(bind=_engine, autoflush=False, autocommit=False)


def _ensure_initialized() -> None:
    if _SessionLocal is None:
        init_db()


@contextmanager
def get_session() -> Iterator[Session]:
    """Usage:
        with get_session() as session:
            session.add(obj)
            session.commit()
    Rolls back automatically on exception so a failed write never leaves
    a half-committed row behind.
    """
    _ensure_initialized()
    session = _SessionLocal()
    try:
        yield session
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()
