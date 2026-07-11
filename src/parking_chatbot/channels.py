"""Channels for notifying the administrator about a pending reservation.

The brief allows the request to reach the admin "via email server, messenger, rest
api". We define one small interface and three implementations so the channel can be
swapped from configuration without touching the rest of the code:

* ``InMemoryChannel`` — records messages in a list (default; used by tests/demo).
* ``EmailChannel``    — sends an email over SMTP.
* ``RestChannel``     — POSTs the request to the admin REST API.

Choosing a channel is a single setting (``NOTIFICATION_CHANNEL``).
"""
from __future__ import annotations

import smtplib
from abc import ABC, abstractmethod
from email.message import EmailMessage

from .config import get_settings


class ApprovalChannel(ABC):
    """Sends an approval request to the administrator."""

    @abstractmethod
    def send_request(self, record: dict, message: str) -> None:  # pragma: no cover - interface
        ...


class InMemoryChannel(ApprovalChannel):
    """Keeps sent messages in memory. Handy for tests and local demos."""

    def __init__(self):
        self.sent: list[dict] = []

    def send_request(self, record: dict, message: str) -> None:
        self.sent.append({"ref": record["ref"], "message": message})


class EmailChannel(ApprovalChannel):
    """Sends the request by email over SMTP."""

    def __init__(self, host=None, port=None, user=None, password=None, sender=None, to=None):
        s = get_settings()
        self.host = host or s.smtp_host
        self.port = port or s.smtp_port
        self.user = user or s.smtp_user
        self.password = password or s.smtp_password
        self.sender = sender or s.smtp_from
        self.to = to or s.admin_email

    def send_request(self, record: dict, message: str) -> None:
        if not self.host:
            raise RuntimeError("SMTP host is not configured (set SMTP_HOST).")
        msg = EmailMessage()
        msg["Subject"] = f"[SmartPark] Reservation approval needed: {record['ref']}"
        msg["From"] = self.sender
        msg["To"] = self.to
        msg.set_content(message)
        with smtplib.SMTP(self.host, self.port) as server:
            server.starttls()
            if self.user:
                server.login(self.user, self.password)
            server.send_message(msg)


class RestChannel(ApprovalChannel):
    """Notifies the admin service via its REST API."""

    def __init__(self, base_url=None, token=None):
        s = get_settings()
        self.base_url = (base_url or s.admin_api_url).rstrip("/")
        self.token = token or s.admin_api_token

    def send_request(self, record: dict, message: str) -> None:
        import httpx

        httpx.post(
            f"{self.base_url}/notify",
            json={"ref": record["ref"], "message": message},
            headers={"Authorization": f"Bearer {self.token}"},
            timeout=10,
        ).raise_for_status()


def get_channel(name: str | None = None) -> ApprovalChannel:
    """Return the channel selected by configuration (default: in-memory)."""
    name = (name or get_settings().notification_channel).lower()
    if name == "email":
        return EmailChannel()
    if name == "rest":
        return RestChannel()
    return InMemoryChannel()
