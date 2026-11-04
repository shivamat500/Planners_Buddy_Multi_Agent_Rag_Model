"""The SQL safety guard and the engines. The SQL is written by an LLM, so these
are the tests that matter most. SQLite always runs; DuckDB runs when installed."""
import os

import pandas as pd

from sql_engine import SqlRejected, SqliteEngine, guard_sql, make_engine
from tabular import TableStore

METRIC = "Sales_offtake_eaches/offtake_forecast_eaches"
DATA = os.path.join(os.path.dirname(__file__), "data")


def _rejected(sql, text=""):
    try:
        guard_sql(sql)
    except SqlRejected as exc:
        assert text.lower() in str(exc).lower(), str(exc)
        return
    raise AssertionError(f"should have been rejected: {sql}")


# --- guard: what must pass --------------------------------------------------
def test_normal_selects_pass():
    ok = [
        f'SELECT SUM("{METRIC}") AS total FROM sample_forecast WHERE "BM" = 202506',
        "select count(*) from sample_forecast;",
        'WITH x AS (SELECT "BRAND", SUM("BM") s FROM sample_forecast GROUP BY 1) SELECT * FROM x',
        "SELECT 1 -- trailing comment",
        "SELECT * FROM sample_forecast WHERE \"BRAND\" = 'UPDATE ME; DROP TABLE x'",   # words inside a literal
        'SELECT "read_me" FROM sample_forecast',                                       # quoted identifier
        "SELECT REPLACE(\"BRAND\", 'RED', 'X') FROM sample_forecast",                  # REPLACE() is a function
    ]
    for sql in ok:
        guard_sql(sql)


# --- guard: what must be refused ---------------------------------------------
def test_writes_and_admin_statements_are_refused():
    for sql in [
        "DROP TABLE sample_forecast", "DELETE FROM sample_forecast", "UPDATE sample_forecast SET x=1",
        "INSERT INTO sample_forecast VALUES (1)", "CREATE TABLE t AS SELECT 1", "ALTER TABLE a ADD b int",
        "ATTACH 'x.db'", "COPY sample_forecast TO 'out.csv'", "PRAGMA table_info(x)", "SET enable_external_access=true",
        "INSTALL httpfs", "LOAD httpfs", "EXPLAIN SELECT 1", "CALL x()",
    ]:
        _rejected(sql)


def test_stacked_statements_are_refused():
    _rejected("SELECT 1; DROP TABLE sample_forecast", "one statement")
    _rejected("SELECT 1; SELECT 2", "one statement")


def test_file_and_network_access_is_refused():
    _rejected("SELECT * FROM read_csv('/etc/passwd')", "read_csv")
    _rejected("SELECT * FROM read_parquet('x.parquet')")
    _rejected("SELECT * FROM '/etc/passwd'", "files")
    _rejected("SELECT * FROM 'data/sample_forecast.csv'", "files")
    _rejected('SELECT * FROM "data/sample_forecast.csv"', "files")
    _rejected("SELECT * FROM sqlite_scan('a.db', 't')")
    _rejected("SELECT getenv('GEMINI_API_KEY')", "getenv")
    _rejected("SELECT * FROM glob('/*')", "glob")


def test_comment_tricks_do_not_hide_statements():
    _rejected("SELECT 1 /* ok */; DROP TABLE x")
    _rejected("DR/**/OP TABLE x")          # not a SELECT once comments are stripped
    _rejected("SELECT 1 --\n; DELETE FROM x")


def test_empty_and_non_select_input_is_refused():
    _rejected("", "empty")
    _rejected("   ;  ", "empty")
    _rejected("show tables")
    _rejected("hello world")


# --- engine: real queries -----------------------------------------------------
def _engine():
    return SqliteEngine(TableStore(DATA).tables)


def test_planner_query_matches_independent_pandas_sum():
    df = pd.read_csv(os.path.join(DATA, "sample_forecast.csv"))
    expected = df[(df.Channel == "AMAZON") & (df.BM == 202506) & (df.BRAND == "RED LABEL")][METRIC].sum()
    sql = guard_sql(
        f'SELECT SUM("{METRIC}") AS total FROM sample_forecast WHERE LOWER("Channel") = LOWER(\'amazon\') '
        'AND "BM" = 202506 AND LOWER("BRAND") = LOWER(\'red label\')'
    )
    cols, rows, truncated = _engine().execute(sql, 50)
    assert cols == ["total"] and rows[0][0] == expected and not truncated


def test_row_limit_is_enforced_and_flagged():
    cols, rows, truncated = _engine().execute("SELECT * FROM sample_forecast", 10)
    assert len(rows) == 10 and truncated


def test_sql_errors_become_rejections_the_model_can_read():
    try:
        _engine().execute('SELECT "no_such_col" FROM sample_forecast', 10)
    except SqlRejected as exc:
        assert "no_such_col" in str(exc)
    else:
        raise AssertionError("expected SqlRejected")


def test_sqlite_engine_is_read_only_even_if_the_guard_were_bypassed():
    eng = _engine()
    for sql in ["DROP TABLE sample_forecast", "DELETE FROM sample_forecast", "CREATE TABLE x(a)", "ATTACH ':memory:' AS z"]:
        try:
            eng.execute(sql, 10)
        except SqlRejected:
            pass
        else:
            raise AssertionError(f"engine ran: {sql}")
    assert eng.execute("SELECT COUNT(*) FROM sample_forecast", 5)[1][0][0] == 720


def test_make_engine_falls_back_to_sqlite_without_duckdb():
    try:
        import duckdb  # noqa: F401
        return                      # DuckDB present: covered by the test below
    except ImportError:
        pass
    assert make_engine(TableStore(DATA).tables).name == "SQLite"


def test_duckdb_engine_when_installed():
    try:
        import duckdb  # noqa: F401
    except ImportError:
        print("  (duckdb not installed here - skipped; runs on your machine)")
        return
    eng = make_engine(TableStore(DATA).tables, "duckdb")
    assert eng.name == "DuckDB"
    cols, rows, _ = eng.execute(guard_sql('SELECT COUNT(*) AS n FROM sample_forecast'), 5)
    assert rows[0][0] == 720
    # locked down: queries cannot reach files even if the guard were skipped
    for sql in ["SELECT * FROM read_csv('data/sample_forecast.csv')", "COPY sample_forecast TO 'x.csv'"]:
        try:
            eng.execute(sql, 5)
        except SqlRejected:
            continue
        raise AssertionError(f"duckdb ran: {sql}")
