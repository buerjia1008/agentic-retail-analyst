"""SQLite-backed persistent trace store for FastAPI request observability.

Stores per-request telemetry (request_id, latency, SQL query counts, failed SQL
count, cache hits, token usage, estimated cost, error) in WAL mode so stats
and audit traces survive process restarts and are safe across threads.
"""
import json
import math
import sqlite3
import statistics
import threading
import time
from pathlib import Path


def _percentile(values, fraction):
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, math.ceil(fraction * len(ordered)) - 1)
    return ordered[max(0, idx)]


class TraceStore:
    def __init__(self, db_path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA journal_mode = WAL")
            self._conn.execute("PRAGMA synchronous = NORMAL")
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS request_traces (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    request_id TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    question TEXT NOT NULL,
                    answer TEXT,
                    sql_queries_json TEXT NOT NULL,
                    sql_query_count INTEGER NOT NULL,
                    failed_sql_query_count INTEGER NOT NULL,
                    cache_hits INTEGER NOT NULL DEFAULT 0,
                    latency_ms REAL NOT NULL,
                    input_tokens INTEGER NOT NULL DEFAULT 0,
                    output_tokens INTEGER NOT NULL DEFAULT 0,
                    estimated_cost_usd REAL NOT NULL DEFAULT 0.0,
                    error TEXT
                )
                """
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_traces_created_at ON request_traces(created_at DESC)"
            )
            self._conn.commit()

    def record(
        self,
        *,
        request_id,
        question,
        answer,
        query_audit,
        latency_ms,
        input_tokens=0,
        output_tokens=0,
        estimated_cost_usd=0.0,
        error=None,
    ):
        sql_count = len(query_audit)
        failed_count = sum(1 for item in query_audit if "error" in item)
        cache_hits = sum(1 for item in query_audit if item.get("cache_hit"))
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO request_traces (
                    request_id, created_at, question, answer, sql_queries_json,
                    sql_query_count, failed_sql_query_count, cache_hits,
                    latency_ms, input_tokens, output_tokens, estimated_cost_usd, error
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    request_id,
                    time.time(),
                    question,
                    answer,
                    json.dumps(query_audit, ensure_ascii=False, default=str),
                    sql_count,
                    failed_count,
                    cache_hits,
                    latency_ms,
                    input_tokens,
                    output_tokens,
                    estimated_cost_usd,
                    error,
                ),
            )
            self._conn.commit()

    def recent(self, limit=20):
        limit = max(1, min(int(limit), 200))
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT request_id, created_at, question, answer, sql_queries_json,
                       sql_query_count, failed_sql_query_count, cache_hits,
                       latency_ms, input_tokens, output_tokens, estimated_cost_usd, error
                FROM request_traces
                ORDER BY id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        items = []
        for row in rows:
            item = dict(row)
            item["query_audit"] = json.loads(item.pop("sql_queries_json"))
            items.append(item)
        return items

    def metrics(self):
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT latency_ms, sql_query_count, failed_sql_query_count,
                       cache_hits, input_tokens, output_tokens, estimated_cost_usd, error
                FROM request_traces
                """
            ).fetchall()
        total = len(rows)
        if not total:
            return {
                "request_count": 0,
                "error_count": 0,
                "error_rate": 0.0,
                "mean_latency_ms": 0.0,
                "median_latency_ms": 0.0,
                "p95_latency_ms": 0.0,
                "total_sql_queries": 0,
                "failed_sql_queries": 0,
                "sql_error_rate": 0.0,
                "total_cache_hits": 0,
                "total_input_tokens": 0,
                "total_output_tokens": 0,
                "total_estimated_cost_usd": 0.0,
            }
        latencies = [r["latency_ms"] for r in rows]
        errors = sum(1 for r in rows if r["error"])
        total_sql = sum(r["sql_query_count"] for r in rows)
        failed_sql = sum(r["failed_sql_query_count"] for r in rows)
        return {
            "request_count": total,
            "error_count": errors,
            "error_rate": round(errors / total, 4),
            "mean_latency_ms": round(statistics.mean(latencies), 2),
            "median_latency_ms": round(statistics.median(latencies), 2),
            "p95_latency_ms": round(_percentile(latencies, 0.95), 2),
            "total_sql_queries": total_sql,
            "failed_sql_queries": failed_sql,
            "sql_error_rate": round(failed_sql / total_sql, 4) if total_sql else 0.0,
            "total_cache_hits": sum(r["cache_hits"] for r in rows),
            "total_input_tokens": sum(r["input_tokens"] for r in rows),
            "total_output_tokens": sum(r["output_tokens"] for r in rows),
            "total_estimated_cost_usd": round(sum(r["estimated_cost_usd"] for r in rows), 6),
        }

    def close(self):
        with self._lock:
            self._conn.close()
