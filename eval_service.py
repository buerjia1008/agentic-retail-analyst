"""Concurrent service benchmark validating R3 hardening and cold-start safety.

Measures:
1. Cold-start concurrent init race (8 threads hitting /ask simultaneously):
   - Unsynchronized pattern (before fix) vs double-checked lock (after fix).
2. Real 541,909-row SQLite throughput/latency via FastAPI TestClient across 40
   concurrent requests (verifying QueryCache hit rate, P50/P95 latency).
3. Restart durability of TraceStore (metrics survive creating a new app instance).
4. Rate limiting enforcement (429 + Retry-After).
"""
import argparse
import concurrent.futures
import json
import tempfile
import threading
import time
from pathlib import Path

from fastapi.testclient import TestClient

from app import create_app
from retail_agent.database import QueryCache, execute_readonly_query

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_DB = PROJECT_ROOT / "data" / "retail.sqlite3"
SAMPLE_SQLS = [
    "SELECT country, ROUND(SUM(quantity * unit_price), 2) AS rev FROM retail_transactions WHERE invoice_no NOT LIKE 'C%' AND quantity > 0 GROUP BY country ORDER BY rev DESC LIMIT 5",
    "SELECT ROUND(AVG(t), 2) AS aov FROM (SELECT invoice_no, SUM(quantity * unit_price) AS t FROM retail_transactions WHERE invoice_no NOT LIKE 'C%' AND quantity > 0 GROUP BY invoice_no)",
    "SELECT COUNT(DISTINCT customer_id) AS n FROM retail_transactions WHERE customer_id IS NOT NULL",
    "SELECT COUNT(*) AS n FROM retail_transactions WHERE quantity < 0",
]


def _simulate_unsync_cold_start(concurrency=8):
    state = {"agent": None}
    calls = 0
    counter_lock = threading.Lock()
    barrier = threading.Barrier(concurrency)

    def ensure_old():
        nonlocal calls
        if state["agent"] is None:
            time.sleep(0.05)  # simulates model load window
            with counter_lock:
                calls += 1
            state["agent"] = object()
        return state["agent"]

    def worker(_):
        barrier.wait()
        ensure_old()

    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
        list(pool.map(worker, range(concurrency)))
    return calls


def main():
    parser = argparse.ArgumentParser(description="Benchmark FastAPI service hardening.")
    parser.add_argument("--database", type=Path, default=DEFAULT_DB)
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "reports" / "service-bench.json")
    args = parser.parse_args()

    # 1) Cold-start race comparison
    before_init_calls = _simulate_unsync_cold_start(concurrency=8)

    with tempfile.TemporaryDirectory() as tmp:
        trace_db = Path(tmp) / "traces.sqlite3"
        init_calls = 0
        init_counter_lock = threading.Lock()
        shared_cache = QueryCache(maxsize=32, ttl_seconds=300)

        class RealSqlScriptedAgent:
            def __init__(self, audit):
                self.audit = audit

            def run(self, question):
                idx = int(question.split("#")[-1]) % len(SAMPLE_SQLS)
                res = execute_readonly_query(args.database, SAMPLE_SQLS[idx], cache=shared_cache)
                self.audit.append(res)
                return f"Query completed with {res['row_count']} row(s)."

        def factory():
            nonlocal init_calls
            time.sleep(0.05)
            with init_counter_lock:
                init_calls += 1
            audit = []
            return RealSqlScriptedAgent(audit), audit

        app1 = create_app(agent_factory=factory, trace_db_path=trace_db, rate_limit_requests=1000)
        client1 = TestClient(app1)
        barrier = threading.Barrier(8)

        def hit_cold(_):
            barrier.wait()
            return client1.post("/ask", json={"question": "cold #0"}).status_code

        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            cold_statuses = list(pool.map(hit_cold, range(8)))
        cold_init_calls_after = init_calls

        # 2) 40 concurrent requests hitting the 4 SQL queries on 541,909 rows
        def hit_load(i):
            resp = client1.post("/ask", json={"question": f"bench #{i}"})
            return resp.status_code

        t0 = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            load_statuses = list(pool.map(hit_load, range(40)))
        wall_ms = round((time.perf_counter() - t0) * 1000, 2)

        metrics1 = client1.get("/metrics").json()
        app1.state.trace_store.close()

        # 3) Simulate restart: new app pointing at same trace_db
        app2 = create_app(agent_factory=factory, trace_db_path=trace_db, rate_limit_requests=2)
        client2 = TestClient(app2)
        metrics_after_restart = client2.get("/metrics").json()

        # 4) Rate limiter check
        rl_codes = [
            client2.post("/ask", json={"question": f"rl #{i}"}).status_code
            for i in range(4)
        ]
        app2.state.trace_store.close()

    total_reqs = metrics1["service"]["request_count"]
    report = {
        "cold_start_race_8_threads": {
            "before_unsynchronized_init_calls": before_init_calls,
            "after_double_checked_lock_init_calls": cold_init_calls_after,
            "cold_statuses_ok": cold_statuses.count(200),
        },
        "concurrent_load_test": {
            "total_requests": total_reqs,
            "load_batch_requests": 40,
            "load_batch_ok": load_statuses.count(200),
            "load_batch_wall_ms": wall_ms,
            "load_batch_rps": round(40 / (wall_ms / 1000), 2),
            "service_metrics": metrics1["service"],
            "query_cache": {
                "hits": shared_cache.stats()["hits"],
                "misses": shared_cache.stats()["misses"],
                "hit_rate": shared_cache.stats()["hit_rate"],
            },
        },
        "restart_persistence": {
            "before_restart_count": metrics1["service"]["request_count"],
            "after_restart_count": metrics_after_restart["service"]["request_count"],
            "persisted": metrics1["service"]["request_count"] == metrics_after_restart["service"]["request_count"],
        },
        "rate_limiter_check": {
            "limit_rpm": 2,
            "statuses": rl_codes,
            "enforced_429": 429 in rl_codes,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        f"Cold-start init calls (8 threads): before={before_init_calls} -> after={cold_init_calls_after}"
    )
    print(
        f"Load (40 reqs, 8 threads, 541,909 rows): wall={wall_ms}ms "
        f"({report['concurrent_load_test']['load_batch_rps']} req/s), "
        f"mean={metrics1['service']['mean_latency_ms']}ms "
        f"p95={metrics1['service']['p95_latency_ms']}ms, "
        f"cache_hit_rate={shared_cache.stats()['hit_rate']:.1%}"
    )
    print(
        f"Restart persisted={report['restart_persistence']['persisted']} "
        f"({report['restart_persistence']['after_restart_count']} traces), "
        f"rate_limit_statuses={rl_codes}"
    )
    print(f"Report: {args.output}")


if __name__ == "__main__":
    main()
