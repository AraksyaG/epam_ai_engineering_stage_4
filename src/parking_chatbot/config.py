"""Central configuration.

All settings are read from environment variables (or a local .env file) using
pydantic-settings, so nothing sensitive is ever hard-coded in the source.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

# Project root = two levels up from this file (src/parking_chatbot/config.py).
PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Typed application settings loaded from the environment."""

    # Azure OpenAI
    azure_openai_api_key: str = ""
    azure_openai_endpoint: str = ""
    openai_api_version: str = "2024-02-15-preview"
    azure_chat_deployment: str = "gpt-4o-mini"
    azure_embedding_deployment: str = "text-embedding-3-small-1"
    # Reasoning models (e.g. gpt-5-mini) only accept temperature=1. Standard chat
    # models accept 0 for determinism. Default to 1 so the shipped config just works.
    chat_temperature: float = 1.0

    # Vector store (Milvus). A local file path -> embedded Milvus Lite.
    vector_store_uri: str = "./milvus_lite.db"
    milvus_collection: str = "parking_static_kb"

    # Dynamic data store (SQLite by default).
    dynamic_db_url: str = "sqlite:///data/dynamic/parking.db"

    # Guardrails
    use_presidio: bool = True

    # --- Stage 2: human-in-the-loop admin approval ---
    # Which channel notifies the administrator of a new request:
    # "memory" (in-process, default/tests), "email" (SMTP) or "rest" (POST to admin API).
    notification_channel: str = "memory"
    admin_email: str = "admin@smartpark-central.example"
    admin_api_url: str = "http://localhost:8001"
    # Simple bearer token protecting the admin REST API.
    admin_api_token: str = "change-me-admin-token"
    # SMTP settings (only needed when notification_channel == "email").
    smtp_host: str = ""
    smtp_port: int = 587
    smtp_user: str = ""
    smtp_password: str = ""
    smtp_from: str = "noreply@smartpark-central.example"

    # --- Stage 3: MCP server / confirmed-reservation recording ---
    # File where approved reservations are recorded.
    reservations_file: str = "data/confirmed_reservations.txt"
    # Shared secret the MCP tool requires before it will write (defence against
    # unauthorised callers). Empty string disables the check (dev only).
    mcp_auth_token: str = "change-me-mcp-token"
    # If true, approvals are recorded by calling the MCP server; if false, by a direct
    # in-process function call (the brief's allowed fallback). Both use the same core.
    use_mcp: bool = False

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @property
    def is_azure_configured(self) -> bool:
        """True only when both the key and endpoint are present."""
        return bool(self.azure_openai_api_key and self.azure_openai_endpoint)


@lru_cache
def get_settings() -> Settings:
    """Return a cached Settings instance (read the environment only once)."""
    return Settings()
