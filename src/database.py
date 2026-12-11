"""SQLite + SQLAlchemy persistence, CSV sync, and resilient audit/GenAI logging."""

from __future__ import annotations

import csv
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import pandas as pd
from sqlalchemy import (
    Boolean,
    Column,
    Float,
    Integer,
    String,
    Text,
    create_engine,
    text,
)
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import declarative_base, sessionmaker

from src.config import DATA_DIR, DATABASE_URL, LOGS_DIR

Base = declarative_base()

_ENGINE = None
_SESSION_LOCAL = None


def get_engine():
    """Return singleton SQLAlchemy engine configured for SQLite concurrency."""
    global _ENGINE
    if _ENGINE is None:
        connect_args = {"check_same_thread": False, "timeout": 30} if DATABASE_URL.startswith("sqlite") else {}
        _ENGINE = create_engine(DATABASE_URL, connect_args=connect_args, future=True)
    return _ENGINE


def get_session():
    """Return a new SQLAlchemy session."""
    global _SESSION_LOCAL
    if _SESSION_LOCAL is None:
        _SESSION_LOCAL = sessionmaker(bind=get_engine(), autoflush=False, autocommit=False, future=True)
    return _SESSION_LOCAL()


def execute_with_db_retry(fn: Callable[[], Any], max_retries: int = 4, base_delay: float = 0.2) -> Any:
    """Execute a DB operation with exponential backoff if SQLite is temporarily locked."""
    last_err: Exception | None = None
    for attempt in range(max_retries):
        try:
            return fn()
        except OperationalError as exc:
            last_err = exc
            if "locked" in str(exc).lower() and attempt < max_retries - 1:
                time.sleep(base_delay * (2**attempt))
                continue
            raise
    if last_err:
        raise last_err


class AreaRecord(Base):
    __tablename__ = "areas"
    area_id = Column(String(32), primary_key=True)
    site_id = Column(String(32))
    site_name = Column(String(64))
    building = Column(String(64))
    name = Column(String(128))
    zone = Column(String(64))
    workstation = Column(String(64))
    type = Column(String(32))
    risk_tier = Column(String(16))
    workers_count = Column(Integer)
    hazards_typical = Column(Text)


class IncidentRecord(Base):
    __tablename__ = "incidents"
    incident_id = Column(String(32), primary_key=True)
    type = Column(String(32))
    reported_at = Column(String(32))
    reported_by = Column(String(32))
    area_id = Column(String(32))
    employee_id = Column(String(32), nullable=True)
    shift_id = Column(String(16))
    description = Column(Text)
    severity = Column(String(32))
    body_part = Column(String(64), nullable=True)
    immediate_actions = Column(Text)
    witnesses = Column(Text, nullable=True)
    photos_stub = Column(String(256), nullable=True)
    status = Column(String(32))
    root_cause_category = Column(String(32), nullable=True)


class AuditLogEntry(Base):
    __tablename__ = "audit_logs"
    id = Column(Integer, primary_key=True, autoincrement=True)
    timestamp = Column(String(32))
    actor_role = Column(String(32))
    actor_id = Column(String(64))
    action = Column(String(64))
    entity_type = Column(String(32))
    entity_id = Column(String(64))
    status = Column(String(32))
    details = Column(Text)


class GenAILogEntry(Base):
    __tablename__ = "genai_logs"
    id = Column(Integer, primary_key=True, autoincrement=True)
    timestamp = Column(String(32))
    task_type = Column(String(64))
    entity_id = Column(String(64))
    provider = Column(String(32))
    latency_ms = Column(Float)
    status = Column(String(32))
    prompt_preview = Column(Text)
    output_preview = Column(Text)


def init_db() -> None:
    """Create database tables if they do not exist."""
    engine = get_engine()
    Base.metadata.create_all(bind=engine)


def sync_csvs_to_sqlite(force: bool = False) -> dict[str, int]:
    """Load generated CSV tables into SQLite for fast SQL queries and state persistence."""
    init_db()
    engine = get_engine()
    counts: dict[str, int] = {}
    csv_tables = [
        ("areas", "areas.csv"),
        ("shifts", "shifts.csv"),
        ("supervisors", "supervisors.csv"),
        ("employees", "employees.csv"),
        ("incidents", "incidents.csv"),
        ("near_misses", "near_misses.csv"),
        ("hazards", "hazards.csv"),
        ("investigations", "investigations.csv"),
        ("corrective_actions", "corrective_actions.csv"),
        ("safety_standards", "safety_standards.csv"),
        ("training_records", "training_records.csv"),
        ("ppe_issues", "ppe_issues.csv"),
        ("audits", "audits.csv"),
        ("worker_feedback", "worker_feedback.csv"),
    ]

    def _sync():
        with engine.begin() as conn:
            for table_name, filename in csv_tables:
                csv_path = DATA_DIR / filename
                if not csv_path.exists():
                    continue
                if not force:
                    exists = conn.execute(
                        text("SELECT name FROM sqlite_master WHERE type='table' AND name=:n"),
                        {"n": table_name},
                    ).fetchone()
                    if exists:
                        row_count = conn.execute(text(f"SELECT COUNT(*) FROM {table_name}")).scalar() or 0
                        if row_count > 0:
                            counts[table_name] = int(row_count)
                            continue
                df = pd.read_csv(csv_path)
                df.to_sql(table_name, conn, if_exists="replace", index=False)
                counts[table_name] = len(df)

    execute_with_db_retry(_sync)
    return counts


def _append_csv_row(csv_path: Path, fieldnames: list[str], row: dict[str, Any]) -> None:
    """Append a single dictionary row to a CSV log file safely."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    file_exists = csv_path.exists() and csv_path.stat().st_size > 0
    with csv_path.open("a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        writer.writerow({k: row.get(k, "") for k in fieldnames})


def log_audit_event(
    actor_role: str,
    actor_id: str,
    action: str,
    entity_type: str,
    entity_id: str,
    status: str = "SUCCESS",
    details: str = "",
) -> None:
    """Persist an audit event to logs/audit_log.csv and SQLite."""
    ts = datetime.now(timezone.utc).isoformat(timespec="seconds")
    row = {
        "timestamp": ts,
        "actor_role": actor_role,
        "actor_id": actor_id,
        "action": action,
        "entity_type": entity_type,
        "entity_id": entity_id,
        "status": status,
        "details": details[:500],
    }
    _append_csv_row(
        LOGS_DIR / "audit_log.csv",
        ["timestamp", "actor_role", "actor_id", "action", "entity_type", "entity_id", "status", "details"],
        row,
    )

    def _insert():
        init_db()
        with get_session() as sess:
            sess.add(AuditLogEntry(**row))
            sess.commit()

    try:
        execute_with_db_retry(_insert)
    except Exception:
        # CSV log already persisted even if DB is locked
        pass


def log_genai_event(
    task_type: str,
    entity_id: str,
    provider: str,
    latency_ms: float,
    status: str,
    prompt_preview: str,
    output_preview: str,
) -> None:
    """Persist a GenAI generation event to logs/genai_log.csv and SQLite."""
    ts = datetime.now(timezone.utc).isoformat(timespec="seconds")
    row = {
        "timestamp": ts,
        "task_type": task_type,
        "entity_id": entity_id,
        "provider": provider,
        "latency_ms": round(float(latency_ms), 2),
        "status": status,
        "prompt_preview": prompt_preview.replace("\n", " ")[:250],
        "output_preview": output_preview.replace("\n", " ")[:300],
    }
    _append_csv_row(
        LOGS_DIR / "genai_log.csv",
        ["timestamp", "task_type", "entity_id", "provider", "latency_ms", "status", "prompt_preview", "output_preview"],
        row,
    )

    def _insert():
        init_db()
        with get_session() as sess:
            sess.add(GenAILogEntry(**row))
            sess.commit()

    try:
        execute_with_db_retry(_insert)
    except Exception:
        pass

