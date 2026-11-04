"""Read-only SQL over the loaded spreadsheets: DuckDB (default) or SQLite (fallback).

Two independent defences, because the SQL is written by an LLM:
1. guard_sql(): a strict allow-list check BEFORE anything runs (SELECT/WITH only,
   one statement, no file/network/admin functions).
2. The engine itself is locked down (DuckDB: external access off and config
   locked; SQLite: an authorizer that denies everything except reading).
"""
from __future__ import annotations

import re
import sqlite3
import threading
from abc import ABC, abstractmethod

import pandas as pd

MAX_SQL_CHARS = 4000


class SqlRejected(Exception):
    """The SQL is not allowed. The message is safe to show and to feed back to the model."""


# Statements and functions that must never appear outside a string literal or a
# quoted identifier. Matched as whole words on the *scrubbed* text.
_FORBIDDEN = (
    "attach detach copy install load pragma set reset call export import create drop alter "
    "insert update delete truncate merge vacuum checkpoint begin commit rollback grant revoke "
    "execute explain describe show summarize use unpivot_into getenv current_setting "
    "glob sniff_csv httpfs"
).split()
_FORBIDDEN_RE = re.compile(r"\b(" + "|".join(_FORBIDDEN) + r")\b")
# read_csv, read_parquet, read_text, ... and parquet_scan, sqlite_scan, ...
_FILE_FN_RE = re.compile(r"\b(read_\w+|\w+_scan|\w+_query)\s*\(")
# FROM 'file.csv' / JOIN "dir/file.csv": a path used as a table.
_PATH_TABLE_RE = re.compile(r"""\b(from|join)\s*(\(\s*)?(['"])[^'"]*[./\\:][^'"]*\3""", re.IGNORECASE)


def _strip_comments(sql: str) -> str:
    sql = re.sub(r"/\*.*?\*/", " ", sql, flags=re.DOTALL)
    return re.sub(r"--[^\n]*", " ", sql)


def _scrub(sql: str) -> str:
    """Blank out 'string literals' and "quoted identifiers" so their content is not scanned."""
    sql = re.sub(r"'(?:[^']|'')*'", "''", sql)
    return re.sub(r'"(?:[^"]|"")*"', '""', sql)


def guard_sql(sql: str) -> str:
    """Return the cleaned query, or raise SqlRejected."""
    if not isinstance(sql, str) or not sql.strip():
        raise SqlRejected("The query is empty.")
    sql = _strip_comments(sql).strip().rstrip(";").strip()
    if not sql:
        raise SqlRejected("The query is empty.")
    if len(sql) > MAX_SQL_CHARS:
        raise SqlRejected("The query is too long.")
    if _PATH_TABLE_RE.search(sql):
        raise SqlRejected("Reading files is not allowed. Query the listed tables only.")

    scrubbed = _scrub(sql).lower()
    if ";" in scrubbed:
        raise SqlRejected("Only one statement is allowed.")
    if not re.match(r"\s*\(*\s*(select|with)\b", scrubbed):
        raise SqlRejected("Only SELECT queries are allowed.")
    hit = _FORBIDDEN_RE.search(scrubbed)
    if hit:
        raise SqlRejected(f'"{hit.group(1)}" is not allowed. Only read-only SELECT queries can run.')
    fn = _FILE_FN_RE.search(scrubbed)
    if fn:
        raise SqlRejected(f'The function "{fn.group(1)}" is not allowed.')
    return sql


class SqlEngine(ABC):
    name = "sql"

    @abstractmethod
    def execute(self, sql: str, max_rows: int) -> tuple[list[str], list[tuple], bool]:
        """Run a guarded query. Returns (columns, rows, truncated)."""


class SqliteEngine(SqlEngine):
    """Standard-library fallback. Also what the tests run against."""

    name = "SQLite"

    def __init__(self, tables: dict[str, pd.DataFrame]) -> None:
        self._conn = sqlite3.connect(":memory:", check_same_thread=False)
        self._lock = threading.Lock()
        for name, df in tables.items():
            df.to_sql(name, self._conn, index=False)
        # SQLite quirk: an unknown "quoted name" silently becomes a text literal, so a
        # wrong column name would return the name itself instead of an error. Turn that
        # off (Python 3.12+); otherwise a typo would produce a confident wrong answer.
        if not hasattr(self._conn, "setconfig"):
            raise RuntimeError("The SQLite fallback needs Python 3.12+ (or install duckdb).")
        self._conn.setconfig(sqlite3.SQLITE_DBCONFIG_DQS_DML, False)
        self._conn.setconfig(sqlite3.SQLITE_DBCONFIG_DQS_DDL, False)
        # Deny everything except reading. 20=READ 21=SELECT 31=FUNCTION 33=RECURSIVE
        allowed = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION, 33}
        self._conn.set_authorizer(
            lambda action, *_: sqlite3.SQLITE_OK if action in allowed else sqlite3.SQLITE_DENY
        )

    def execute(self, sql: str, max_rows: int):
        with self._lock:
            try:
                cur = self._conn.execute(sql)
            except sqlite3.Error as exc:
                raise SqlRejected(f"SQL error: {exc}") from None
            cols = [d[0] for d in cur.description or []]
            rows = cur.fetchmany(max_rows + 1)
        return cols, [tuple(r) for r in rows[:max_rows]], len(rows) > max_rows


class DuckDBEngine(SqlEngine):
    """DuckDB in memory. Data is copied into native tables, then access is locked."""

    name = "DuckDB"

    def __init__(self, tables: dict[str, pd.DataFrame]) -> None:
        import duckdb

        self._duckdb = duckdb
        self._con = duckdb.connect(database=":memory:")
        for name, df in tables.items():
            self._con.register("_incoming", df)
            self._con.execute(f'CREATE TABLE "{name}" AS SELECT * FROM _incoming')
            self._con.unregister("_incoming")
        # Defence in depth behind guard_sql(): no file or network access, and the
        # setting cannot be turned back on by a query.
        for setting in ("SET enable_external_access=false", "SET lock_configuration=true"):
            try:
                self._con.execute(setting)
            except Exception as exc:
                print(f"[sql_engine] could not apply '{setting}': {exc}")

    def execute(self, sql: str, max_rows: int):
        cur = self._con.cursor()  # a cursor per call keeps concurrent requests apart
        try:
            try:
                cur.execute(sql)
            except self._duckdb.Error as exc:
                raise SqlRejected(f"SQL error: {exc}") from None
            cols = [d[0] for d in cur.description or []]
            rows = cur.fetchmany(max_rows + 1)
        finally:
            cur.close()
        return cols, [tuple(r) for r in rows[:max_rows]], len(rows) > max_rows


def make_engine(tables: dict[str, pd.DataFrame], prefer: str = "auto") -> SqlEngine:
    """DuckDB when installed (or requested), otherwise SQLite."""
    if prefer in ("auto", "duckdb"):
        try:
            return DuckDBEngine(tables)
        except ImportError:
            if prefer == "duckdb":
                raise
            print("[sql_engine] duckdb is not installed - using SQLite instead.")
    return SqliteEngine(tables)
