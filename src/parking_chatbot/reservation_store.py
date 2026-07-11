"""Persistent store for reservation requests and their approval status.

A reservation moves through a small lifecycle:

    pending  ──approve──▶  approved
             ──refuse───▶  refused

The chatbot creates a *pending* record when the user confirms their details; the
administrator (stage 2) sets it to *approved* or *refused*; the MCP server (stage 3)
records approved ones to a file. We keep this in the same SQLite file as the dynamic
data, in its own table.
"""
from __future__ import annotations

import uuid
from datetime import datetime, timezone
from pathlib import Path

from sqlalchemy import String, create_engine, select
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column

from .config import PROJECT_ROOT, get_settings
from .reservation import Reservation

PENDING = "pending"
APPROVED = "approved"
REFUSED = "refused"


class Base(DeclarativeBase):
    pass


class ReservationRecord(Base):
    __tablename__ = "reservations"

    id: Mapped[int] = mapped_column(primary_key=True)
    ref: Mapped[str] = mapped_column(String(20), unique=True, index=True)
    first_name: Mapped[str] = mapped_column(String(50))
    last_name: Mapped[str] = mapped_column(String(50))
    car_number: Mapped[str] = mapped_column(String(15))
    period: Mapped[str] = mapped_column(String(100))
    status: Mapped[str] = mapped_column(String(10), default=PENDING)
    created_at: Mapped[str] = mapped_column(String(30))
    decided_at: Mapped[str | None] = mapped_column(String(30), nullable=True)
    decided_by: Mapped[str | None] = mapped_column(String(50), nullable=True)
    reason: Mapped[str | None] = mapped_column(String(255), nullable=True)

    def as_dict(self) -> dict:
        return {
            "ref": self.ref,
            "first_name": self.first_name,
            "last_name": self.last_name,
            "car_number": self.car_number,
            "period": self.period,
            "status": self.status,
            "created_at": self.created_at,
            "decided_at": self.decided_at,
            "decided_by": self.decided_by,
            "reason": self.reason,
        }


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _resolve_db_url(db_url: str | None) -> str:
    settings = get_settings()
    url = db_url or settings.dynamic_db_url
    prefix = "sqlite:///"
    if url.startswith(prefix) and not url.startswith("sqlite:////"):
        rel = url[len(prefix):]
        return prefix + str((PROJECT_ROOT / rel).resolve())
    return url


def get_engine(db_url: str | None = None):
    url = _resolve_db_url(db_url)
    # Ensure the sqlite parent directory exists (e.g. on a fresh clone or in CI).
    if url.startswith("sqlite:///"):
        db_path = url[len("sqlite:///"):]
        if db_path and ":memory:" not in db_path:
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    return create_engine(url, future=True)


def init_store(db_url: str | None = None) -> None:
    Base.metadata.create_all(get_engine(db_url))


def _new_ref() -> str:
    return "SP-" + uuid.uuid4().hex[:6].upper()


def create_reservation(reservation: Reservation, db_url: str | None = None) -> dict:
    """Persist a validated reservation as a new pending record and return it."""
    init_store(db_url)
    record = ReservationRecord(
        ref=_new_ref(),
        first_name=reservation.first_name,
        last_name=reservation.last_name,
        car_number=reservation.car_number,
        period=reservation.period,
        status=PENDING,
        created_at=_now(),
    )
    with Session(get_engine(db_url)) as session:
        session.add(record)
        session.commit()
        return record.as_dict()


def get_reservation(ref: str, db_url: str | None = None) -> dict | None:
    with Session(get_engine(db_url)) as session:
        record = session.scalar(select(ReservationRecord).where(ReservationRecord.ref == ref))
        return record.as_dict() if record else None


def list_pending(db_url: str | None = None) -> list[dict]:
    with Session(get_engine(db_url)) as session:
        rows = session.scalars(
            select(ReservationRecord).where(ReservationRecord.status == PENDING)
        )
        return [r.as_dict() for r in rows]


def set_decision(
    ref: str,
    decision: str,
    admin: str = "administrator",
    reason: str | None = None,
    db_url: str | None = None,
) -> dict | None:
    """Set a reservation to approved/refused. Returns the updated record or None."""
    if decision not in (APPROVED, REFUSED):
        raise ValueError(f"decision must be '{APPROVED}' or '{REFUSED}', got '{decision}'")
    with Session(get_engine(db_url)) as session:
        record = session.scalar(select(ReservationRecord).where(ReservationRecord.ref == ref))
        if record is None:
            return None
        record.status = decision
        record.decided_at = _now()
        record.decided_by = admin
        record.reason = reason
        session.commit()
        return record.as_dict()
