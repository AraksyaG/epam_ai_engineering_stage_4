"""Tests for the PII guardrails (regex backend, deterministic without spaCy)."""
from __future__ import annotations

from parking_chatbot.guardrails import Guardrails


def make_guard() -> Guardrails:
    return Guardrails(use_presidio=False)


def test_redacts_email_and_phone():
    guard = make_guard()
    text = "Contact Robert at robert.callahan@smartpark.example or +1-555-0142."
    redacted = guard.redact(text)
    assert "robert.callahan@smartpark.example" not in redacted
    assert "555-0142" not in redacted
    assert "<EMAIL>" in redacted
    assert "<PHONE>" in redacted


def test_redacts_license_plate_and_credit_card():
    guard = make_guard()
    text = "Plate NX18 7YT parked. Card 4111 1111 1111 1111 used."
    redacted = guard.redact(text)
    assert "NX18" not in redacted
    assert "4111 1111 1111 1111" not in redacted
    assert "<PLATE>" in redacted or "<CREDIT_CARD>" in redacted


def test_clean_text_is_unchanged():
    guard = make_guard()
    text = "The garage has 420 parking spaces across six levels."
    assert guard.redact(text) == text
    assert guard.contains_pii(text) is False


def test_scan_reports_findings():
    guard = make_guard()
    findings = guard.scan("Email me at jane@example.com please")
    assert any(f.entity_type == "EMAIL_ADDRESS" for f in findings)
    assert guard.backend == "regex"
