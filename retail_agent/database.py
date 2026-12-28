import hashlib
import json
import os
import re
import sqlite3
import tempfile
import threading
import time
from collections import OrderedDict
from datetime import datetime
from pathlib import Path


DATASET_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/00352/Online%20Retail.xlsx"
DATASET_LICENSE = "CC BY 4.0"
TABLE_NAME = "retail_transactions"
MAX_RESULT_ROWS = 100
QUERY_TIMEOUT_SECONDS = 8.0

# SQLite functions denied inside the read-only sandbox to prevent memory DoS
# (e.g. zeroblob(1e9), printf('%.*c', 1e9, 'a')), extension loading, and host fingerprinting.
DENIED_SQL_FUNCTIONS = frozenset(
    {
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
    }
)

_LEADING_COMMENT_RE = re.compile(
    r"^(?:\s+|--[^\r\n]*(?:\r?\n|$)|/\*.*?\*/)+",
    flags=re.DOTALL,
)


def strip_leading_sql_comments(sql):
    """Strip leading whitespace and SQL comments without modifying string literals."""
    return _LEADING_COMMENT_RE.sub("", sql)


def normalize_sql_key(sql):
    """Canonical cache key for SQL text (whitespace-collapsed, trailing semicolon trimmed)."""
    cleaned = strip_leading_sql_comments(sql).strip().rstrip(";").strip()
    return re.sub(r"\s+", " ", cleaned)


class QueryCache:
    """Thread-safe LRU + TTL cache for read-only SQL query results."""

    def __init__(self, maxsize=128, ttl_seconds=300.0):
        if maxsize < 1:
            raise ValueError("maxsize must be >= 1")
        if ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be > 0")
        self.maxsize = maxsize
        self.ttl_seconds = ttl_seconds
        self._entries = OrderedDict()
        self._lock = threading.Lock()
        self.hits = 0
        self.misses = 0

    def get(self, database_path, sql, max_rows=MAX_RESULT_ROWS):
        key = (str(Path(database_path).resolve()), normalize_sql_key(sql), max_rows)
        now = time.monotonic()
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                self.misses += 1
                return None
            expires_at, value = entry
            if now >= expires_at:
                del self._entries[key]
                self.misses += 1
                return None
            self._entries.move_to_end(key)
            self.hits += 1
            return json.loads(value)

    def put(self, database_path, sql, result, max_rows=MAX_RESULT_ROWS):
        key = (str(Path(database_path).resolve()), normalize_sql_key(sql), max_rows)
        serialized = json.dumps(result, ensure_ascii=False, default=str)
        expires_at = time.monotonic() + self.ttl_seconds
        with self._lock:
            self._entries[key] = (expires_at, serialized)
            self._entries.move_to_end(key)
            while len(self._entries) > self.maxsize:
                self._entries.popitem(last=False)

    def stats(self):
        with self._lock:
            total = self.hits + self.misses
            return {
                "size": len(self._entries),
                "maxsize": self.maxsize,
                "ttl_seconds": self.ttl_seconds,
                "hits": self.hits,
                "misses": self.misses,
                "hit_rate": round(self.hits / total, 4) if total else 0.0,
            }

    def clear(self):
        with self._lock:
            self._entries.clear()
            self.hits = 0
            self.misses = 0


def _normalize_header(value):
    return re.sub(r"[^a-z]", "", str(value).casefold())


def _normalize_customer_id(value):
    if value is None:
        return None
    if isinstance(value, (int, float)) and float(value).is_integer():
        return str(int(value))
    return str(value).strip() or None


def _normalize_date(value):
    if isinstance(value, datetime):
        return value.isoformat(sep=" ", timespec="seconds")
    return str(value).strip()


def create_database_from_rows(database_path, rows):
    database_path = Path(database_path)
    database_path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(database_path)
    try:
        connection.executescript(
            """
            CREATE TABLE retail_transactions (
                invoice_no TEXT NOT NULL,
                stock_code TEXT NOT NULL,
                description TEXT,
                quantity INTEGER NOT NULL,
                invoice_date TEXT NOT NULL,
                unit_price REAL NOT NULL,
                customer_id TEXT,
                country TEXT NOT NULL
            );
            CREATE INDEX idx_transactions_country ON retail_transactions(country);
            CREATE INDEX idx_transactions_invoice_date ON retail_transactions(invoice_date);
            CREATE INDEX idx_transactions_invoice_no ON retail_transactions(invoice_no);
            """
        )
        with connection:
            connection.executemany(
                """
                INSERT INTO retail_transactions (
                    invoice_no, stock_code, description, quantity, invoice_date,
                    unit_price, customer_id, country
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )
    finally:
        connection.close()


def import_uci_xlsx(source_path, database_path):
    try:
        from openpyxl import load_workbook
    except ModuleNotFoundError as error:
        raise ModuleNotFoundError(
            "Install the project dependencies first: python -m pip install -r requirements.txt"
        ) from error

    source_path = Path(source_path)
    database_path = Path(database_path)
    if not source_path.is_file():
        raise FileNotFoundError(f"Dataset file not found: {source_path}")

    workbook = load_workbook(source_path, read_only=True, data_only=True)
    try:
        sheet = workbook.active
        header_values = next(sheet.iter_rows(min_row=1, max_row=1, values_only=True))
        headers = {_normalize_header(value): index for index, value in enumerate(header_values)}
        required = {
            "invoiceno",
            "stockcode",
            "description",
            "quantity",
            "invoicedate",
            "unitprice",
            "customerid",
            "country",
        }
        missing = sorted(required - headers.keys())
        if missing:
            raise ValueError(f"Unexpected UCI dataset columns; missing: {', '.join(missing)}")

        def normalized_rows():
            for values in sheet.iter_rows(min_row=2, values_only=True):
                invoice_no = values[headers["invoiceno"]]
                if invoice_no is None:
                    continue
                description = values[headers["description"]]
                yield (
                    str(invoice_no).strip(),
                    str(values[headers["stockcode"]]).strip(),
                    None if description is None else str(description).strip(),
                    int(values[headers["quantity"]]),
                    _normalize_date(values[headers["invoicedate"]]),
                    float(values[headers["unitprice"]]),
                    _normalize_customer_id(values[headers["customerid"]]),
                    str(values[headers["country"]]).strip(),
                )

        database_path.parent.mkdir(parents=True, exist_ok=True)
        handle, temporary_name = tempfile.mkstemp(
            prefix=database_path.stem + "-",
            suffix=".sqlite3",
            dir=database_path.parent,
        )
        os.close(handle)
        temporary_path = Path(temporary_name)
        try:
            create_database_from_rows(temporary_path, normalized_rows())
            os.replace(temporary_path, database_path)
        finally:
            if temporary_path.exists():
                temporary_path.unlink()
    finally:
        workbook.close()

    source_hash = hashlib.sha256(source_path.read_bytes()).hexdigest()
    connection = sqlite3.connect(database_path)
    try:
        row_count = connection.execute(
            f"SELECT COUNT(*) FROM {TABLE_NAME}"
        ).fetchone()[0]
    finally:
        connection.close()
    manifest = {
        "dataset": "UCI Online Retail",
        "source_url": DATASET_URL,
        "license": DATASET_LICENSE,
        "source_sha256": source_hash,
        "imported_rows": row_count,
    }
    manifest_path = database_path.parent / "dataset-manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return manifest


def _readonly_connection(database_path):
    database_path = Path(database_path).resolve()
    if not database_path.is_file():
        raise FileNotFoundError(f"SQLite database not found: {database_path}")
    connection = sqlite3.connect(
        database_path.as_uri() + "?mode=ro",
        uri=True,
        timeout=1.0,
    )
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA temp_store = MEMORY")
    connection.execute("PRAGMA query_only = ON")
    return connection


def inspect_schema(database_path):
    connection = _readonly_connection(database_path)
    try:
        columns = connection.execute(
            f"PRAGMA table_info({TABLE_NAME})"
        ).fetchall()
    finally:
        connection.close()
    if not columns:
        raise ValueError(f"Required table '{TABLE_NAME}' is missing.")
    return [
        {"name": column["name"], "type": column["type"]}
        for column in columns
    ]


def execute_readonly_query(
    database_path,
    sql,
    max_rows=MAX_RESULT_ROWS,
    timeout_seconds=QUERY_TIMEOUT_SECONDS,
    denied_functions=DENIED_SQL_FUNCTIONS,
    strip_comments=True,
    cache=None,
):
    if not isinstance(sql, str) or not sql.strip():
        raise ValueError("SQL query must be a non-empty string.")
    if len(sql) > 4000:
        raise ValueError("SQL query exceeds the 4000-character limit.")
    candidate = strip_leading_sql_comments(sql) if strip_comments else sql
    if not re.match(r"^\s*(SELECT|WITH)\b", candidate, flags=re.IGNORECASE):
        raise ValueError("Only SELECT or WITH queries are allowed.")
    if not isinstance(max_rows, int) or max_rows < 1:
        raise ValueError("max_rows must be a positive integer.")
    if timeout_seconds <= 0:
        raise ValueError("timeout_seconds must be positive.")

    if cache is not None:
        cached = cache.get(database_path, sql, max_rows=max_rows)
        if cached is not None:
            cached["cache_hit"] = True
            return cached

    connection = _readonly_connection(database_path)
    allowed_actions = {
        sqlite3.SQLITE_SELECT,
        sqlite3.SQLITE_READ,
        sqlite3.SQLITE_FUNCTION,
        sqlite3.SQLITE_RECURSIVE,
    }
    denied = frozenset(name.casefold() for name in (denied_functions or ()))

    def authorize(action, first_arg, second_arg, database_name, source):
        if action == sqlite3.SQLITE_READ:
            # SQLite reports reads from CTEs without a database name.
            return (
                sqlite3.SQLITE_OK
                if first_arg == TABLE_NAME or database_name is None
                else sqlite3.SQLITE_DENY
            )
        if action == sqlite3.SQLITE_FUNCTION and (
            second_arg or ""
        ).casefold() in denied:
            return sqlite3.SQLITE_DENY
        return sqlite3.SQLITE_OK if action in allowed_actions else sqlite3.SQLITE_DENY

    started = time.monotonic()
    connection.set_authorizer(authorize)
    connection.set_progress_handler(
        lambda: int(time.monotonic() - started > timeout_seconds),
        1000,
    )
    try:
        try:
            cursor = connection.execute(sql)
        except sqlite3.Warning as error:
            raise ValueError("Only one SQL statement is allowed.") from error
        rows = cursor.fetchmany(max_rows + 1)
        truncated = len(rows) > max_rows
        rows = rows[:max_rows]
        result = {
            "sql": sql,
            "columns": [column[0] for column in cursor.description or []],
            "rows": [dict(row) for row in rows],
            "row_count": len(rows),
            "truncated": truncated,
            "duration_ms": round((time.monotonic() - started) * 1000, 2),
        }
        if cache is not None:
            cache.put(database_path, sql, result, max_rows=max_rows)
            result["cache_hit"] = False
        return result
    finally:
        connection.close()


def profile_retail_data(database_path):
    """Return planning hints (shape, date range, sample values), not answer lookup."""
    connection = _readonly_connection(database_path)
    try:
        date_range = connection.execute(
            f"SELECT MIN(invoice_date), MAX(invoice_date) FROM {TABLE_NAME}"
        ).fetchone()
        examples = [
            row[0]
            for row in connection.execute(
                f"SELECT DISTINCT country FROM {TABLE_NAME} ORDER BY country LIMIT 6"
            ).fetchall()
        ]
        row_count = connection.execute(
            f"SELECT COUNT(*) FROM {TABLE_NAME}"
        ).fetchone()[0]
        return {
            "table_row_count": row_count,
            "date_range": [date_range[0], date_range[1]],
            "example_country_values": examples,
            "notes": [
                "invoice_no values starting with 'C' are cancellation invoices",
                "customer_id is NULL for guest checkouts",
                "negative quantity rows are returns or cancellations",
                "invoice_date is stored as TEXT 'YYYY-MM-DD HH:MM:SS'",
            ],
        }
    finally:
        connection.close()
