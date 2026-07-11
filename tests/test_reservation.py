"""Tests for reservation validation and the slot-filling collector."""
from __future__ import annotations

import pytest

from parking_chatbot.reservation import (
    Reservation,
    ReservationCollector,
    validate_field,
)


def test_valid_reservation_normalises_plate():
    r = Reservation(
        first_name="Anna", last_name="Smith", car_number="nx18 7yt", period="2026-07-15 9-18"
    )
    assert r.car_number == "NX187YT"  # spaces removed, upper-cased
    assert "Anna Smith" in r.summary()


def test_invalid_plate_is_rejected():
    with pytest.raises(ValueError):
        Reservation(first_name="Anna", last_name="Smith", car_number="!", period="tomorrow")


def test_invalid_name_is_rejected():
    with pytest.raises(ValueError):
        Reservation(first_name="123", last_name="Smith", car_number="AB12", period="tomorrow")


def test_validate_field_helper():
    ok, value = validate_field("car_number", "ab-12 cd")
    assert ok and value == "AB12CD"
    ok, err = validate_field("first_name", "")
    assert not ok and isinstance(err, str)


def test_collector_full_flow():
    c = ReservationCollector()
    assert c.next_field == "first_name"
    c.submit("Anna")
    c.submit("Smith")
    c.submit("AB12CD")
    assert not c.is_complete
    msg = c.submit("2026-07-15 09:00 to 18:00")
    assert c.is_complete
    assert "Anna" in msg
    res = c.build()
    assert res.car_number == "AB12CD"


def test_collector_reprompts_on_invalid_input():
    c = ReservationCollector()
    msg = c.submit("123")  # invalid first name
    assert c.next_field == "first_name"  # did not advance
    assert "name" in msg.lower()
