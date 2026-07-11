"""Simple load-testing utility for the SmartPark components.

Measures throughput and latency percentiles for either the recorder (the MCP write
path) or the full orchestration workflow, under a configurable number of concurrent
workers.

Examples:
    python scripts/load_test.py --target recorder --count 500 --workers 20
    python scripts/load_test.py --target workflow --count 100 --workers 8
"""
from __future__ import annotations

import argparse
import statistics
import time
from concurrent.futures import ThreadPoolExecutor

from parking_chatbot import recorder
from parking_chatbot.config import PROJECT_ROOT, get_settings
from parking_chatbot.orchestrator import build_orchestrator

try:
    from langgraph.types import Command
except Exception:  # pragma: no cover
    Command = None

LOAD_PATH = "data/_loadtest_output.txt"


def _time_one(fn) -> float:
    start = time.perf_counter()
    fn()
    return time.perf_counter() - start


def run_recorder(count: int, workers: int) -> list[float]:
    token = get_settings().mcp_auth_token
    f = PROJECT_ROOT / LOAD_PATH
    if f.exists():
        f.unlink()

    def one(i: int) -> float:
        return _time_one(
            lambda: recorder.record_reservation(
                f"User{i}", f"CAR{i:05d}", f"period {i}", token=token, path=LOAD_PATH
            )
        )

    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(one, range(count)))


def run_workflow(count: int, workers: int) -> list[float]:
    recorded: list = []
    graph = build_orchestrator(recorder_fn=lambda r: recorded.append(r) or "ok")

    def one(i: int) -> float:
        config = {"configurable": {"thread_id": f"lt-{i}"}}
        reservation = {
            "first_name": "User",
            "last_name": "Load",
            "car_number": f"CAR{i:04d}",
            "period": f"slot {i}",
        }

        def do():
            graph.invoke({"reservation": reservation}, config)
            graph.invoke(Command(resume={"decision": "approved"}), config)

        return _time_one(do)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(one, range(count)))


def report(name: str, latencies: list[float], wall: float) -> None:
    n = len(latencies)
    s = sorted(latencies)
    p95 = s[min(int(0.95 * n), n - 1)]
    p99 = s[min(int(0.99 * n), n - 1)]
    print(f"\n=== Load test: {name} ===")
    print(f"requests      : {n}")
    print(f"wall time     : {wall:.2f} s")
    print(f"throughput    : {n / wall:.1f} req/s")
    print(f"latency mean  : {statistics.mean(latencies) * 1000:.1f} ms")
    print(f"latency p95   : {p95 * 1000:.1f} ms")
    print(f"latency p99   : {p99 * 1000:.1f} ms")


def main() -> None:
    parser = argparse.ArgumentParser(description="Load test SmartPark components.")
    parser.add_argument("--target", choices=["recorder", "workflow"], default="recorder")
    parser.add_argument("--count", type=int, default=200)
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()

    start = time.perf_counter()
    if args.target == "recorder":
        latencies = run_recorder(args.count, args.workers)
    else:
        latencies = run_workflow(args.count, args.workers)
    report(args.target, latencies, time.perf_counter() - start)


if __name__ == "__main__":
    main()
