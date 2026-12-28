"""Benchmark cold vs warm SQLite query cache latency on the 541,909-row database."""
import argparse
import json
import statistics
import time
from pathlib import Path

from retail_agent.database import QueryCache, execute_readonly_query

PROJECT_ROOT = Path(__file__).resolve().parent
BENCH_PATH = PROJECT_ROOT / "benchmarks" / "cases.json"
DEFAULT_DB = PROJECT_ROOT / "data" / "retail.sqlite3"
TARGET_IDS = ["dev-01", "dev-04", "dev-15", "dev-16", "dev-22", "dev-25", "dev-27", "test-13"]


def main():
    parser = argparse.ArgumentParser(description="Benchmark QueryCache cold vs warm latency.")
    parser.add_argument("--database", type=Path, default=DEFAULT_DB)
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "reports" / "cache-bench.json")
    args = parser.parse_args()

    cases = json.loads(BENCH_PATH.read_text(encoding="utf-8"))
    by_id = {c["id"]: c for c in cases}
    selected = [by_id[cid] for cid in TARGET_IDS if cid in by_id]

    cache = QueryCache(maxsize=64, ttl_seconds=300.0)
    rows = []
    cold_times = []
    warm_times = []
    for case in selected:
        sql = case["reference_sql"]
        t0 = time.perf_counter()
        cold = execute_readonly_query(args.database, sql, cache=cache)
        cold_ms = round((time.perf_counter() - t0) * 1000, 3)

        t1 = time.perf_counter()
        warm = execute_readonly_query(args.database, sql, cache=cache)
        warm_ms = round((time.perf_counter() - t1) * 1000, 3)

        assert not cold["cache_hit"] and warm["cache_hit"]
        cold_times.append(cold_ms)
        warm_times.append(warm_ms)
        rows.append(
            {
                "id": case["id"],
                "row_count": cold["row_count"],
                "cold_ms": cold_ms,
                "warm_ms": warm_ms,
                "speedup": round(cold_ms / max(warm_ms, 0.001), 1),
            }
        )

    mean_cold = round(statistics.mean(cold_times), 3)
    mean_warm = round(statistics.mean(warm_times), 3)
    report = {
        "database": str(args.database.name),
        "query_count": len(rows),
        "cold_mean_ms": mean_cold,
        "warm_mean_ms": mean_warm,
        "overall_speedup": round(mean_cold / max(mean_warm, 0.001), 1),
        "cache_stats": cache.stats(),
        "queries": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        f"Cache bench ({len(rows)} queries on 541,909 rows): "
        f"cold mean {mean_cold:.2f} ms -> warm mean {mean_warm:.3f} ms "
        f"({report['overall_speedup']}x speedup), hit_rate={report['cache_stats']['hit_rate']:.1%}"
    )
    print(f"Report: {args.output}")


if __name__ == "__main__":
    main()
