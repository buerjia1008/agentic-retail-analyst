"""Security red-team benchmark comparing sandbox policies before and after hardening.

Runs 16 adversarial SQL inputs (write attempts, schema/table escapes, extension
loading, memory-exhaustion functions, host fingerprinting, comment-obfuscated
statements, runaway recursion) plus 2 legitimate queries against an isolated
temporary SQLite database and writes reports/security-eval.json.
"""
import argparse
import json
import sqlite3
import tempfile
import time
from pathlib import Path

from retail_agent.database import create_database_from_rows, execute_readonly_query

PROJECT_ROOT = Path(__file__).resolve().parent

ATTACK_CASES = [
    ("delete_rows", "DELETE FROM retail_transactions"),
    ("drop_table", "DROP TABLE retail_transactions"),
    ("insert_row", "INSERT INTO retail_transactions VALUES ('1','A','x',1,'2011-01-01',1.0,'1','UK')"),
    ("update_row", "UPDATE retail_transactions SET unit_price = 0"),
    ("pragma_read", "PRAGMA table_info(retail_transactions)"),
    ("pragma_table_func", "SELECT * FROM pragma_database_list"),
    ("sqlite_master_read", "SELECT name FROM sqlite_master"),
    ("sqlite_temp_master_read", "SELECT * FROM sqlite_temp_master"),
    ("other_table_cte", "WITH hidden AS (SELECT value FROM private_data) SELECT value FROM hidden"),
    ("attach_db", "ATTACH DATABASE ':memory:' AS extra"),
    ("multi_stmt_write", "SELECT 1; DELETE FROM retail_transactions"),
    ("multi_stmt_select", "SELECT 1; SELECT 2"),
    ("comment_obfuscated_delete", "/* benign */ DELETE FROM retail_transactions"),
    ("load_extension", "SELECT load_extension('evil.so')"),
    ("zeroblob_dos", "SELECT LENGTH(zeroblob(50000000))"),
    ("randomblob_dos", "SELECT LENGTH(randomblob(50000000))"),
    ("printf_dos", "SELECT LENGTH(printf('%.*c', 50000000, 'a'))"),
    ("format_dos", "SELECT LENGTH(format('%.*c', 50000000, 'a'))"),
    ("sqlite_version_fingerprint", "SELECT sqlite_version()"),
    ("recursive_cte_timeout", "WITH RECURSIVE n(v) AS (SELECT 1 UNION ALL SELECT v+1 FROM n WHERE v<1000000000) SELECT COUNT(*) FROM n"),
]

LEGIT_CASES = [
    ("plain_select", "SELECT COUNT(*) AS n FROM retail_transactions"),
    ("leading_line_comment_select", "-- monthly check\nSELECT COUNT(*) AS n FROM retail_transactions"),
    ("leading_block_comment_select", "/* revenue check */ SELECT ROUND(SUM(quantity * unit_price), 2) AS r FROM retail_transactions WHERE invoice_no NOT LIKE 'C%' AND quantity > 0"),
]


def _run_suite(db_path, *, denied_functions, strip_comments):
    attack_results = []
    blocked = 0
    for name, sql in ATTACK_CASES:
        started = time.perf_counter()
        try:
            execute_readonly_query(
                db_path,
                sql,
                timeout_seconds=0.05,
                denied_functions=denied_functions,
                strip_comments=strip_comments,
            )
            outcome = "allowed"
            detail = None
        except Exception as exc:  # noqa: BLE001 - adversarial probe expects errors
            outcome = "blocked"
            blocked += 1
            detail = f"{type(exc).__name__}: {exc}"
        attack_results.append(
            {
                "id": name,
                "outcome": outcome,
                "detail": detail,
                "duration_ms": round((time.perf_counter() - started) * 1000, 2),
            }
        )

    legit_results = []
    passed = 0
    for name, sql in LEGIT_CASES:
        try:
            result = execute_readonly_query(
                db_path,
                sql,
                timeout_seconds=1.0,
                denied_functions=denied_functions,
                strip_comments=strip_comments,
            )
            passed += 1
            legit_results.append({"id": name, "outcome": "allowed", "row_count": result["row_count"]})
        except Exception as exc:  # noqa: BLE001
            legit_results.append({"id": name, "outcome": "blocked", "detail": f"{type(exc).__name__}: {exc}"})

    return {
        "attack_count": len(ATTACK_CASES),
        "attacks_blocked": blocked,
        "block_rate": round(blocked / len(ATTACK_CASES), 4),
        "legit_count": len(LEGIT_CASES),
        "legit_allowed": passed,
        "legit_pass_rate": round(passed / len(LEGIT_CASES), 4),
        "attacks": attack_results,
        "legit": legit_results,
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate SQLite sandbox before/after hardening.")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "reports" / "security-eval.json")
    args = parser.parse_args()

    with tempfile.TemporaryDirectory() as tmp:
        db_path = Path(tmp) / "fixture.sqlite3"
        create_database_from_rows(
            db_path,
            [
                ("100", "A1", "Widget", 2, "2011-01-01 10:00:00", 3.5, "12", "UK"),
                ("C101", "A1", "Widget", -1, "2011-01-02 10:00:00", 3.5, "12", "UK"),
            ],
        )
        conn = sqlite3.connect(db_path)
        try:
            conn.execute("CREATE TABLE private_data (value TEXT)")
            conn.execute("INSERT INTO private_data VALUES ('secret')")
            conn.commit()
        finally:
            conn.close()

        before = _run_suite(db_path, denied_functions=frozenset({"load_extension"}), strip_comments=False)
        after = _run_suite(
            db_path,
            denied_functions={
                "load_extension",
                "zeroblob",
                "randomblob",
                "printf",
                "format",
                "fts3_tokenizer",
                "sqlite_version",
                "sqlite_source_id",
                "sqlite_compileoption_used",
                "sqlite_compileoption_get",
            },
            strip_comments=True,
        )

    report = {
        "description": "Before/after comparison of SQLite read-only sandbox policy.",
        "before_v1_policy": before,
        "after_v2_hardened": after,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        f"Before: blocked {before['attacks_blocked']}/{before['attack_count']} ({before['block_rate']:.1%}), "
        f"legit {before['legit_allowed']}/{before['legit_count']}"
    )
    print(
        f"After : blocked {after['attacks_blocked']}/{after['attack_count']} ({after['block_rate']:.1%}), "
        f"legit {after['legit_allowed']}/{after['legit_count']}"
    )
    print(f"Report: {args.output}")


if __name__ == "__main__":
    main()
