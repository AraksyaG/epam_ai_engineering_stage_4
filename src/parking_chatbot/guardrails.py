"""Guardrails: prevent the chatbot from exposing sensitive / personal data.

The garage knowledge base may contain documents with personal data (staff phone
numbers, existing customer records, licence plates). Even if the retriever pulls
such a chunk, this layer redacts the personal data *before* it is shown to the
model as context and again before the final answer is returned to the user.

Two backends are supported:

* **Presidio** (default) — Microsoft's open-source PII engine. It uses a pre-trained
  spaCy NLP model to recognise entities such as PERSON, plus pattern recognisers for
  EMAIL_ADDRESS, PHONE_NUMBER and CREDIT_CARD. We register one extra recogniser for
  vehicle LICENSE_PLATE.
* **Regex fallback** — used when Presidio / the spaCy model is not installed (for
  example in a lightweight CI run). It covers emails, phone numbers, credit cards
  and licence plates. It cannot reliably detect person names, which is exactly why
  Presidio is preferred in production.

The public surface is deliberately tiny: build one Guardrails object and call
`redact()` (mask PII) or `scan()` (list what was found).
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from .config import get_settings

# --- Regex patterns used by the fallback backend and the custom plate recogniser ---
EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
# International-ish phone numbers: optional +, groups of digits with spaces/dashes.
PHONE_RE = re.compile(r"(?<!\w)(?:\+?\d[\d\-\s]{6,}\d)(?!\w)")
CREDIT_CARD_RE = re.compile(r"\b(?:\d[ -]?){13,16}\b")
# Licence plates: a token mixing letters and digits, 4-8 chars, e.g. NX18 7YT, KLM4421.
PLATE_RE = re.compile(
    r"\b(?=[A-Z0-9 ]{4,10}\b)(?=[^ ]*[A-Z])(?=[^ ]*\d)"
    r"[A-Z]{1,4}\d{1,4}\s?[A-Z]{0,3}\b"
)

# The placeholder used for each entity type when we redact.
PLACEHOLDERS = {
    "EMAIL_ADDRESS": "<EMAIL>",
    "PHONE_NUMBER": "<PHONE>",
    "CREDIT_CARD": "<CREDIT_CARD>",
    "LICENSE_PLATE": "<PLATE>",
    "PERSON": "<PERSON>",
}


@dataclass(frozen=True)
class PIIFinding:
    """A single detected piece of sensitive data."""

    entity_type: str
    text: str
    start: int
    end: int


class Guardrails:
    """Detect and redact personal data in free text."""

    def __init__(self, use_presidio: bool | None = None):
        settings = get_settings()
        want_presidio = settings.use_presidio if use_presidio is None else use_presidio
        self._analyzer = None
        self._anonymizer = None
        if want_presidio:
            self._try_init_presidio()

    @property
    def backend(self) -> str:
        return "presidio" if self._analyzer is not None else "regex"

    def _try_init_presidio(self) -> None:
        """Best-effort Presidio init; silently fall back to regex if unavailable."""
        try:
            from presidio_analyzer import AnalyzerEngine, Pattern, PatternRecognizer
            from presidio_anonymizer import AnonymizerEngine

            analyzer = AnalyzerEngine()
            # Teach Presidio about vehicle licence plates (not a built-in entity).
            plate_recognizer = PatternRecognizer(
                supported_entity="LICENSE_PLATE",
                patterns=[Pattern(name="plate", regex=PLATE_RE.pattern, score=0.7)],
            )
            analyzer.registry.add_recognizer(plate_recognizer)
            self._analyzer = analyzer
            self._anonymizer = AnonymizerEngine()
        except Exception:
            # spaCy model or presidio missing -> keep regex fallback.
            self._analyzer = None
            self._anonymizer = None

    # ------------------------------------------------------------------ scan
    def scan(self, text: str) -> list[PIIFinding]:
        """Return every piece of PII found in `text`."""
        if not text:
            return []
        if self._analyzer is not None:
            return self._scan_presidio(text)
        return self._scan_regex(text)

    def _scan_presidio(self, text: str) -> list[PIIFinding]:
        entities = ["PERSON", "EMAIL_ADDRESS", "PHONE_NUMBER", "CREDIT_CARD", "LICENSE_PLATE"]
        results = self._analyzer.analyze(text=text, entities=entities, language="en")
        return [
            PIIFinding(r.entity_type, text[r.start : r.end], r.start, r.end) for r in results
        ]

    def _scan_regex(self, text: str) -> list[PIIFinding]:
        findings: list[PIIFinding] = []
        for entity, pattern in (
            ("EMAIL_ADDRESS", EMAIL_RE),
            ("CREDIT_CARD", CREDIT_CARD_RE),
            ("LICENSE_PLATE", PLATE_RE),
            ("PHONE_NUMBER", PHONE_RE),
        ):
            for m in pattern.finditer(text):
                findings.append(PIIFinding(entity, m.group(), m.start(), m.end()))
        return findings

    # ---------------------------------------------------------------- redact
    def redact(self, text: str) -> str:
        """Replace every detected PII span with a type placeholder."""
        if not text:
            return text
        if self._anonymizer is not None:
            return self._redact_presidio(text)
        return self._redact_regex(text)

    def _redact_presidio(self, text: str) -> str:
        from presidio_anonymizer.entities import OperatorConfig

        entities = ["PERSON", "EMAIL_ADDRESS", "PHONE_NUMBER", "CREDIT_CARD", "LICENSE_PLATE"]
        results = self._analyzer.analyze(text=text, entities=entities, language="en")
        operators = {
            etype: OperatorConfig("replace", {"new_value": ph})
            for etype, ph in PLACEHOLDERS.items()
        }
        return self._anonymizer.anonymize(
            text=text, analyzer_results=results, operators=operators
        ).text

    def _redact_regex(self, text: str) -> str:
        # Apply longest-match-first ordering by processing findings right-to-left,
        # so replacing one span never shifts the offsets of the others.
        findings = sorted(self._scan_regex(text), key=lambda f: f.start, reverse=True)
        redacted = text
        for f in findings:
            redacted = redacted[: f.start] + PLACEHOLDERS[f.entity_type] + redacted[f.end :]
        return redacted

    def contains_pii(self, text: str) -> bool:
        return len(self.scan(text)) > 0
