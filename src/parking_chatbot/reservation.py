"""Interactive reservation data collection.

The brief requires collecting the user's name, surname, car number and reservation
period. We model a reservation as a validated Pydantic object and expose a small
slot-filling collector that asks for one missing field at a time. This gives a
deterministic, unit-testable flow that does not depend on the LLM guessing the
fields correctly.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from pydantic import BaseModel, field_validator

NAME_RE = re.compile(r"^[A-Za-z][A-Za-z' \-]{0,49}$")
PLATE_CLEAN_RE = re.compile(r"[\s\-]")
PLATE_RE = re.compile(r"^[A-Za-z0-9]{2,10}$")

# The four fields we collect, in the order we ask for them.
FIELDS = ("first_name", "last_name", "car_number", "period")
PROMPTS = {
    "first_name": "What is your first name?",
    "last_name": "What is your last name (surname)?",
    "car_number": "What is your car number (licence plate)?",
    "period": "For which period do you need the parking space "
    "(e.g. 2026-07-15 09:00 to 18:00)?",
}


# --- Plain validation/cleaning functions (reused by the model and the collector) ---
def clean_name(value: str) -> str:
    value = value.strip()
    if not NAME_RE.match(value):
        raise ValueError("Name must be 1-50 letters (spaces, hyphens and apostrophes allowed).")
    return value


def clean_plate(value: str) -> str:
    cleaned = PLATE_CLEAN_RE.sub("", value).upper()
    if not PLATE_RE.match(cleaned):
        raise ValueError("Car number must be 2-10 letters or digits.")
    return cleaned


def clean_period(value: str) -> str:
    value = value.strip()
    if len(value) < 3:
        raise ValueError("Please provide a reservation period.")
    return value


_CLEANERS = {
    "first_name": clean_name,
    "last_name": clean_name,
    "car_number": clean_plate,
    "period": clean_period,
}


class Reservation(BaseModel):
    """A validated reservation request."""

    first_name: str
    last_name: str
    car_number: str
    period: str

    @field_validator("first_name", "last_name")
    @classmethod
    def _validate_name(cls, v: str) -> str:
        return clean_name(v)

    @field_validator("car_number")
    @classmethod
    def _validate_plate(cls, v: str) -> str:
        return clean_plate(v)

    @field_validator("period")
    @classmethod
    def _validate_period(cls, v: str) -> str:
        return clean_period(v)

    def summary(self) -> str:
        return (
            f"Name: {self.first_name} {self.last_name}\n"
            f"Car number: {self.car_number}\n"
            f"Period: {self.period}"
        )


def validate_field(name: str, value: str) -> tuple[bool, str]:
    """Validate a single field in isolation. Returns (is_valid, cleaned_or_error)."""
    cleaner = _CLEANERS.get(name)
    if cleaner is None:
        return False, f"Unknown field '{name}'."
    try:
        return True, cleaner(value)
    except ValueError as exc:
        return False, str(exc)


@dataclass
class ReservationCollector:
    """A tiny slot-filling state machine for collecting reservation details.

    Feed each user message to ``submit``; it validates the current slot, stores it,
    and returns the prompt for the next missing slot. When all four fields are
    collected, ``is_complete`` is True and ``build()`` returns a Reservation.
    """

    data: dict[str, str] = field(default_factory=dict)

    @property
    def next_field(self) -> str | None:
        for f in FIELDS:
            if f not in self.data:
                return f
        return None

    @property
    def is_complete(self) -> bool:
        return self.next_field is None

    def current_prompt(self) -> str:
        nxt = self.next_field
        return PROMPTS[nxt] if nxt else "All details collected."

    def submit(self, value: str) -> str:
        """Validate ``value`` for the current field and advance. Returns a message."""
        target = self.next_field
        if target is None:
            return "All details are already collected."
        ok, result = validate_field(target, value)
        if not ok:
            return f"{result} {PROMPTS[target]}"
        self.data[target] = result
        if self.is_complete:
            return "Thank you. Here is your reservation summary:\n" + self.build().summary()
        return self.current_prompt()

    def build(self) -> Reservation:
        if not self.is_complete:
            raise ValueError("Reservation is not complete yet.")
        return Reservation(**self.data)

    def reset(self) -> None:
        self.data.clear()
