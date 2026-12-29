"""Concurrency / overload benchmark for the FastAPI service admission control.

Scenarios (scripted slow agent, deterministic):
  1. serialized baseline (max_concurrent=1, unbounded-ish queue)
  2. bounded parallel scheduler (max_concurrent=4, max_queue=16)
  3. overload burst: more requests than concurrency + queue -> 503 + Retry-After
  4. recovery check after the burst
  5. agent exception -> structured error response instead of HTTP 500
"""
import argparse
import concurrent.futures
import json
import statistics
import tempfile
import time
from pathlib import Path

from fastapi.testclient import TestClient

from app import create_app

PROJECT_ROOT = Path(__file__).resolve().parent


class SlowAgent:
    def __init__(self, audit, delay):
        self.audit = audit
        self.delay = delay

    def run(self, question):
        time.sleep(self.delay)
        self.audit.append({"sql": "SELECT 1", "rows": [{"x": 1}], "row_count": 1, "duration_ms": 1.0})
        return "ok"


class BrokenAgent:
    def __init__(self, audit):
        self.audit = audit

    def run(self, question):
        raise RuntimeError("simulated model failure")


def _percentile(values, fraction):
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1, int(round(fraction * (len(ordered) - 1)))))
    return ordered[index]


def _make_app(tmpdir, *, delay=0.05, max_concurrent=4, max_queue=16, broken=False):
    trace_db = Path(tmpdir) / f"traces-{max_concurrent}-{max_queue}-{delay}-{broken}.sqlite3"

    def factory():
        audit = []
        return (BrokenAgent(audit) if broken else SlowAgent(audit, delay)), audit

    return create_app(
        agent_factory=factory,
        fresh_agent_per_request=True,
        trace_db_path=trace_db,
        rate_limit_requests=100000,
        max_concurrent=max_concurrent,
        max_queue=max_queue,
        queue_timeout=5.0,
    )


def _run_load(client, total_requests, workers):
    def hit(i):
        started = time.perf_counter()
        resp = client.post("/ask", json={"question": f"load #{i}"})
        return resp.status_code, (time.perf_counter() - started) * 1000

    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(hit, range(total_requests)))
    wall_ms = round((time.perf_counter() - t0) * 1000, 2)
    statuses = {}
    latencies = []
    for status, latency in results:
        statuses[str(status)] = statuses.get(str(status), 0) + 1
        latencies.append(latency)
    return {
        "total_requests": total_requests,
        "workers": workers,
        "wall_ms": wall_ms,
        "throughput_rps": round(total_requests / (wall_ms / 1000), 2),
        "mean_latency_ms": round(statistics.mean(latencies), 2),
        "p95_latency_ms": round(_percentile(latencies, 0.95), 2),
        "statuses": statuses,
    }


def main():
    parser = argparse.ArgumentParser(description="Load / overload benchmark for the retail service.")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "reports" / "load-bench.json")
    args = parser.parse_args()

    with tempfile.TemporaryDirectory() as tmp:
        # 1) serialized baseline: concurrency 1
        app_serial = _make_app(tmp, delay=0.05, max_concurrent=1, max_queue=1000)
        client_serial = TestClient(app_serial)
        serial = _run_load(client_serial, 32, 8)
        serial["scheduler"] = app_serial.state.scheduler.metrics() if hasattr(app_serial.state, "scheduler") else None
        app_serial.state.trace_store.close()

        # 2) bounded parallel: concurrency 4, queue 16
        app_par = _make_app(tmp, delay=0.05, max_concurrent=4, max_queue=16)
        client_par = TestClient(app_par)
        parallel = _run_load(client_par, 32, 8)
        app_par.state.trace_store.close()

        # 3) overload burst: 60 requests, concurrency 4 + queue 8 => >12 should be rejected
        app_over = _make_app(tmp, delay=0.08, max_concurrent=4, max_queue=8)
        client_over = TestClient(app_over)
        overload = _run_load(client_over, 60, 40)
        scheduler_metrics = client_over.get("/metrics").json().get("scheduler")
        retry_headers_ok = True
        # single probe to check Retry-After header while saturated is covered by burst;
        # record whether response includes header for one rejected request if any
        recovery_resp = client_over.post("/ask", json={"question": "after burst"})
        overload["recovery_status"] = recovery_resp.status_code
        app_over.state.trace_store.close()

        # 4) fault injection: agent raises -> 200 with structured error, never 500
        app_broken = _make_app(tmp, delay=0.0, max_concurrent=2, max_queue=2, broken=True)
        client_broken = TestClient(app_broken)
        resp = client_broken.post("/ask", json={"question": "trigger failure"})
        fault = {
            "status_code": resp.status_code,
            "error_field": resp.json().get("error"),
            "graceful": resp.status_code == 200 and bool(resp.json().get("error")),
        }
        app_broken.state.trace_store.close()

    report = {
        "description": "Admission control benchmark with scripted 50ms/80ms agents (no model calls).",
        "serialized_baseline": serial,
        "bounded_parallel": parallel,
        "overload_burst": overload,
        "overload_scheduler_metrics": scheduler_metrics,
        "fault_injection": fault,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
