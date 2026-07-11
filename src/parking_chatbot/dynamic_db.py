"""Dynamic data store (SQLite via SQLAlchemy).

The project brief suggests splitting the knowledge into two kinds of data:

* **Static** data (general info, location, rules, booking process) -> vector DB.
* **Dynamic** data (prices, working hours, live availability) -> a relational DB.

Dynamic data changes often and needs exact, structured answers ("how many EV bays
are free right now?"). Embeddings are the wrong tool for that — a SQL table is exact,
cheap to update, and never hallucinated. This module defines the schema, a seeding
routine, and small query helpers that the LangChain tools call.
"""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from sqlalchemy import String, create_engine, select
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column

from .config import PROJECT_ROOT, get_settings


class Base(DeclarativeBase):
    pass


class Pricing(Base):
    __tablename__ = "pricing"

    id: Mapped[int] = mapped_column(primary_key=True)
    category: Mapped[str] = mapped_column(String(50))  # Standard car, EV, Oversized...
    unit: Mapped[str] = mapped_column(String(20))  # hour, day, month
    price: Mapped[float]
    currency: Mapped[str] = mapped_column(String(3), default="USD")


class WorkingHours(Base):
    __tablename__ = "working_hours"

    id: Mapped[int] = mapped_column(primary_key=True)
    day_of_week: Mapped[str] = mapped_column(String(10))
    opens: Mapped[str] = mapped_column(String(5))  # "HH:MM" or "00:00" if 24h
    closes: Mapped[str] = mapped_column(String(5))
    is_24h: Mapped[bool] = mapped_column(default=False)


class Availability(Base):
    __tablename__ = "availability"

    id: Mapped[int] = mapped_column(primary_key=True)
    vehicle_type: Mapped[str] = mapped_column(String(30))
    level: Mapped[str] = mapped_column(String(10))
    total_spaces: Mapped[int]
    available_spaces: Mapped[int]
    updated_at: Mapped[str] = mapped_column(String(30))


# --------------------------------------------------------------------- engine
def _resolve_db_url(db_url: str | None) -> str:
    """Turn a relative sqlite path into an absolute one rooted at the project."""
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


# ------------------------------------------------------------------- seeding
def _seed_rows() -> dict[str, list]:
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    pricing = [
        Pricing(category="Standard car", unit="hour", price=3.5),
        Pricing(category="Standard car", unit="day", price=24.0),
        Pricing(category="Standard car", unit="month", price=220.0),
        Pricing(category="Oversized (SUV/van)", unit="day", price=30.0),
        Pricing(category="Motorcycle", unit="day", price=10.0),
        Pricing(category="Electric vehicle", unit="day", price=24.0),
    ]
    working = [
        WorkingHours(day_of_week=d, opens="00:00", closes="00:00", is_24h=True)
        for d in ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
    ]
    availability = [
        Availability(vehicle_type="Standard car", level="2-5", total_spaces=320,
                     available_spaces=87, updated_at=now),
        Availability(vehicle_type="Oversized (SUV/van)", level="1", total_spaces=40,
                     available_spaces=12, updated_at=now),
        Availability(vehicle_type="Motorcycle", level="1", total_spaces=36,
                     available_spaces=20, updated_at=now),
        Availability(vehicle_type="Electric vehicle", level="3", total_spaces=24,
                     available_spaces=5, updated_at=now),
    ]
    return {"pricing": pricing, "working": working, "availability": availability}


def init_db(db_url: str | None = None, seed: bool = True, reset: bool = False) -> None:
    """Create the schema and (optionally) load the demo data."""
    engine = get_engine(db_url)
    if reset:
        Base.metadata.drop_all(engine)
    Base.metadata.create_all(engine)
    if not seed:
        return
    with Session(engine) as session:
        if session.scalar(select(Pricing).limit(1)) is not None:
            return  # already seeded
        rows = _seed_rows()
        session.add_all(rows["pricing"] + rows["working"] + rows["availability"])
        session.commit()


# ------------------------------------------------------------------- queries
def get_pricing(db_url: str | None = None) -> list[dict]:
    with Session(get_engine(db_url)) as session:
        return [
            {"category": p.category, "unit": p.unit, "price": p.price, "currency": p.currency}
            for p in session.scalars(select(Pricing).order_by(Pricing.category, Pricing.unit))
        ]


def get_working_hours(db_url: str | None = None) -> list[dict]:
    with Session(get_engine(db_url)) as session:
        return [
            {
                "day_of_week": w.day_of_week,
                "opens": w.opens,
                "closes": w.closes,
                "is_24h": w.is_24h,
            }
            for w in session.scalars(select(WorkingHours))
        ]


def get_availability(vehicle_type: str | None = None, db_url: str | None = None) -> list[dict]:
    with Session(get_engine(db_url)) as session:
        stmt = select(Availability)
        if vehicle_type:
            # Case-insensitive partial match so "EV" or "electric" both work.
            stmt = stmt.where(Availability.vehicle_type.ilike(f"%{vehicle_type}%"))
        return [
            {
                "vehicle_type": a.vehicle_type,
                "level": a.level,
                "total_spaces": a.total_spaces,
                "available_spaces": a.available_spaces,
                "updated_at": a.updated_at,
            }
            for a in session.scalars(stmt)
        ]
