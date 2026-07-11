"""Shared test fixtures.

The whole suite runs offline: no Azure calls, no VPN, no Milvus server. We point the
dynamic DB at a temporary SQLite file, force the regex guardrail backend (so no spaCy
model is needed), and set dummy Azure values so importing modules never fails.
"""
from __future__ import annotations

import os

import pytest


@pytest.fixture(scope="session", autouse=True)
def _test_env(tmp_path_factory):
    db_path = tmp_path_factory.mktemp("data") / "parking_test.db"
    os.environ["DYNAMIC_DB_URL"] = f"sqlite:///{db_path}"
    os.environ["USE_PRESIDIO"] = "false"
    os.environ["AZURE_OPENAI_API_KEY"] = "test-key"
    os.environ["AZURE_OPENAI_ENDPOINT"] = "https://test.openai.azure.com/"
    os.environ["VECTOR_STORE_URI"] = str(tmp_path_factory.mktemp("milvus") / "test.db")
    # Recorder writes must stay inside the project data dir (path confinement), so we
    # use a dedicated test file there rather than the system temp dir.
    os.environ["RESERVATIONS_FILE"] = "data/_test_confirmed.txt"
    os.environ["MCP_AUTH_TOKEN"] = "test-mcp-token"

    # Settings are cached, so clear the cache after tweaking the environment.
    from parking_chatbot.config import PROJECT_ROOT, get_settings

    get_settings.cache_clear()

    # Start from a clean recorder file each session.
    for name in (
        "data/_test_confirmed.txt",
        "data/_test_recorder.txt",
        "data/_test_load.txt",
        "data/_loadtest_output.txt",
    ):
        f = PROJECT_ROOT / name
        if f.exists():
            f.unlink()

    # Create and seed the dynamic DB once for the whole session.
    from parking_chatbot.dynamic_db import init_db
    from parking_chatbot.reservation_store import init_store

    init_db(seed=True, reset=True)
    init_store()  # create the reservations table for stage-2 tests
    yield
