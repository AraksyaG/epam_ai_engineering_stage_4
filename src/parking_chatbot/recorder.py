"""Secure recording of confirmed reservations to a text file.

This is the core that the MCP server (and the direct function-call fallback) both use.
Keeping the logic here — separate from the transport — means it is thoroughly unit
tested and reused, while the MCP server stays a thin wrapper.

Required line format (from the brief):

    Name | Car Number | Reservation Period | Approval Time

Security / robustness measures:
* **Authorisation** — an optional shared token must match before anything is written.
* **Input sanitisation** — the pipe character and newlines are stripped so a malicious
  value cannot forge extra columns/rows (a form of injection into the file format).
* **Path confinement** — the target file is resolved and must stay inside the project's
  data directory, defeating path-traversal (``../../etc/...``).
* **Atomic, locked append** — a process-wide lock plus an OS advisory file lock prevent
  interleaved/corrupted lines when several approvals arrive at once.
"""
from __future__ import annotations

import threading
from datetime import datetime, timezone
from pathlib import Path

from .config import PROJECT_ROOT, get_settings

# The directory writes are confined to.
_DATA_DIR = (PROJECT_ROOT / "data").resolve()
_write_lock = threading.Lock()


class RecorderError(Exception):
    """Raised when a reservation cannot be recorded (auth, path or validation)."""


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sanitize(value: str) -> str:
    """Strip characters that could corrupt the ``|``-delimited, line-based format."""
    if value is None:
        return ""
    cleaned = str(value).replace("|", "/").replace("\n", " ").replace("\r", " ")
    return cleaned.strip()


def format_line(name: str, car_number: str, period: str, approval_time: str) -> str:
    """Build one record line in the required format."""
    parts = [sanitize(name), sanitize(car_number), sanitize(period), sanitize(approval_time)]
    if not parts[0] or not parts[1] or not parts[2]:
        raise RecorderError("name, car_number and period must all be non-empty")
    return " | ".join(parts)


def _resolve_target(path: str | None) -> Path:
    settings = get_settings()
    raw = path or settings.reservations_file
    candidate = Path(raw)
    if not candidate.is_absolute():
        candidate = PROJECT_ROOT / candidate
    resolved = candidate.resolve()
    # Confinement: the resolved path must live under the project's data directory.
    if not str(resolved).startswith(str(_DATA_DIR)):
        raise RecorderError(f"refusing to write outside the data directory: {resolved}")
    return resolved


def _check_token(token: str | None) -> None:
    expected = get_settings().mcp_auth_token
    if expected and token != expected:
        raise RecorderError("unauthorised: invalid or missing recorder token")


def record_reservation(
    name: str,
    car_number: str,
    period: str,
    approval_time: str | None = None,
    *,
    token: str | None = None,
    path: str | None = None,
) -> str:
    """Append one confirmed reservation to the file and return the written line.

    Raises RecorderError on bad auth, bad path or invalid/empty fields.
    """
    _check_token(token)
    line = format_line(name, car_number, period, approval_time or _now_iso())
    target = _resolve_target(path)
    target.parent.mkdir(parents=True, exist_ok=True)

    with _write_lock:
        # Advisory OS lock on POSIX for cross-process safety; harmless if unavailable.
        with open(target, "a", encoding="utf-8") as fh:
            try:
                import fcntl

                fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
            except (ImportError, OSError):
                pass
            fh.write(line + "\n")
            fh.flush()
    return line


def record_from_reservation(record: dict, *, token: str | None = None, path: str | None = None):
    """Convenience: record from a reservation-store dict (uses decided_at as approval time)."""
    name = f"{record.get('first_name', '')} {record.get('last_name', '')}".strip()
    return record_reservation(
        name=name,
        car_number=record.get("car_number", ""),
        period=record.get("period", ""),
        approval_time=record.get("decided_at") or _now_iso(),
        token=token,
        path=path,
    )
