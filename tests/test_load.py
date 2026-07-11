"""Load / concurrency tests for the recording and orchestration components.

These verify correctness *under concurrency* (the recorder's locking must keep every
line intact) and that the workflow processes a batch without loss.
"""
from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor

from langgraph.types import Command

from parking_chatbot import recorder
from parking_chatbot.config import PROJECT_ROOT
from parking_chatbot.orchestrator import build_orchestrator

TOKEN = "test-mcp-token"
LOAD_PATH = "data/_test_load.txt"


def _clean_load_file():
    f = PROJECT_ROOT / LOAD_PATH
    if f.exists():
        f.unlink()
    return f


def test_concurrent_recorder_writes_are_not_corrupted():
    f = _clean_load_file()
    n = 60

    def write(i: int) -> None:
        recorder.record_reservation(
            f"User{i}", f"CAR{i:04d}", f"period {i}", "2026-07-11T10:00:00",
            token=TOKEN, path=LOAD_PATH,
        )

    with ThreadPoolExecutor(max_workers=16) as pool:
        list(pool.map(write, range(n)))

    lines = f.read_text(encoding="utf-8").splitlines()
    assert len(lines) == n  # no lost writes
    # Every line is intact: exactly 3 delimiters, 4 non-empty columns.
    for line in lines:
        assert line.count("|") == 3
        assert all(part.strip() for part in line.split("|"))


def test_workflow_batch_processes_all():
    recorded: list[dict] = []
    graph = build_orchestrator(recorder_fn=lambda r: recorded.append(r) or "ok")

    start = time.perf_counter()
    n = 15
    for i in range(n):
        config = {"configurable": {"thread_id": f"load-{i}"}}
        reservation = {
            "first_name": "User",
            "last_name": "Test",
            "car_number": f"CAR{i:03d}",
            "period": f"slot {i}",
        }
        graph.invoke({"reservation": reservation}, config)
        result = graph.invoke(Command(resume={"decision": "approved"}), config)
        assert "APPROVED" in result["message"]
    elapsed = time.perf_counter() - start

    assert len(recorded) == n
    # Sanity performance guard (very loose; offline, no LLM).
    assert elapsed < 30.0
