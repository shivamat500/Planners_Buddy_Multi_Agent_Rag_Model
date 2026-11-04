"""Supervisor and data agent, with the model replaced by a scripted fake. What is
verified: routing, the write -> run -> read the error -> fix loop, honest
failure, and exact numbers. No API key, network or LangChain needed."""
import os

import pandas as pd

from multi_agent import DataAgent, Supervisor, parse_json
from sql_engine import SqliteEngine
from tabular import TableStore

METRIC = "Sales_offtake_eaches/offtake_forecast_eaches"
DATA = os.path.join(os.path.dirname(__file__), "data")
GOOD_SQL = (
    f'SELECT SUM("{METRIC}") AS total_eaches FROM sample_forecast '
    "WHERE LOWER(\"Channel\") = LOWER('amazon') AND \"BM\" = 202506 AND LOWER(\"BRAND\") = LOWER('red label')"
)


def _store():
    return TableStore(DATA)


def _agent(replies, retries=2):
    """A DataAgent whose 'model' returns the scripted replies in order."""
    store, prompts, it = _store(), [], iter(replies)

    def llm(prompt):
        prompts.append(prompt)
        return next(it)

    return DataAgent(store, SqliteEngine(store.tables), llm, max_retries=retries), prompts


def _sql(q):
    return '{"sql": "%s"}' % q.replace("\\", "\\\\").replace('"', '\\"')


# --- supervisor -----------------------------------------------------------------
def test_supervisor_routes_numeric_questions_to_data_and_others_to_docs():
    store = _store()
    assert Supervisor(store, lambda p: '{"agent": "data", "reason": "totals"}').decide("total eaches amazon") == "data"
    assert Supervisor(store, lambda p: '{"agent": "docs", "reason": "report"}').decide("what is in the T001 report") == "docs"


def test_supervisor_sees_column_names_but_no_values_or_rows():
    seen = []
    Supervisor(_store(), lambda p: seen.append(p) or '{"agent": "docs"}').decide("hello there friend")
    assert METRIC in seen[0] and "AMAZON" not in seen[0]


def test_supervisor_defaults_to_documents_when_unsure_or_broken():
    store = _store()
    assert Supervisor(store, lambda p: "no idea").decide("x y z") == "docs"
    assert Supervisor(store, lambda p: '{"agent": "banana"}').decide("x y z") == "docs"

    def boom(p):
        raise RuntimeError("503 UNAVAILABLE")
    assert Supervisor(store, boom).decide("x y z") == "docs"


def test_supervisor_without_tables_never_calls_the_model():
    def boom(p):
        raise AssertionError("should not be called")
    assert Supervisor(TableStore("/nowhere"), boom).decide("total eaches") == "docs"


# --- data agent: the happy path ----------------------------------------------------
def test_planner_question_gets_the_exact_number_and_the_sql_used():
    df = pd.read_csv(os.path.join(DATA, "sample_forecast.csv"))
    expected = int(df[(df.Channel == "AMAZON") & (df.BM == 202506) & (df.BRAND == "RED LABEL")][METRIC].sum())
    agent, prompts = _agent([_sql(GOOD_SQL)])
    result = agent.run("AMAZON 202506 total eaches for Red label")
    assert result.ok and result.attempts == 1
    assert f"total_eaches = {expected:,}" in result.answer
    assert "SQL used (SQLite):" in result.answer and "LOWER(\"BRAND\")" in result.answer
    assert "AMAZON" in prompts[0] and "73.78" not in prompts[0]      # values yes, rows no


def test_group_by_gives_a_table():
    sql = f'SELECT "BRAND", SUM("{METRIC}") AS total FROM sample_forecast WHERE "BM" = 202506 GROUP BY "BRAND" ORDER BY total DESC'
    result = _agent([_sql(sql)])[0].run("total by brand for 202506")
    assert result.ok and result.answer.startswith("BRAND | total") and result.answer.count("\n") > 4


# --- data agent: agentic retry loop ------------------------------------------------
def test_agent_reads_its_own_error_and_fixes_the_query():
    bad = 'SELECT SUM("Sales_offtake_eaches") FROM sample_forecast'            # wrong column name
    agent, prompts = _agent([_sql(bad), _sql(GOOD_SQL)])
    result = agent.run("AMAZON 202506 total eaches for Red label")
    assert result.ok and result.attempts == 2
    assert "Sales_offtake_eaches" in prompts[1] and "Problem:" in prompts[1]   # the error was fed back


def test_guard_rejections_are_fed_back_too():
    agent, prompts = _agent([_sql("DROP TABLE sample_forecast"), _sql(GOOD_SQL)])
    result = agent.run("AMAZON 202506 total eaches for Red label")
    assert result.ok and result.attempts == 2 and "only select queries" in prompts[1].lower()
    assert len(_store().tables["sample_forecast"]) == 720                      # nothing was dropped


def test_invalid_json_from_the_model_is_retried():
    result = _agent(["sorry, here is some prose", _sql(GOOD_SQL)])[0].run("AMAZON 202506 total eaches")
    assert result.ok and result.attempts == 2


def test_gives_up_honestly_after_the_retries_are_used():
    bad = _sql('SELECT "nope" FROM sample_forecast')
    result = _agent([bad, bad, bad], retries=2)[0].run("something unanswerable now")
    assert not result.ok and result.attempts == 3
    assert "could not work out a valid query" in result.answer and "nope" in result.answer


def test_no_matching_rows_is_reported_not_shown_as_zero():
    sql = f'SELECT SUM("{METRIC}") AS t FROM sample_forecast WHERE "BRAND" = \'NOT A BRAND\''
    result = _agent([_sql(sql)])[0].run("total for not a brand please")
    assert result.ok and result.answer.startswith("No rows matched") and "t = 0" not in result.answer


# --- data agent: hands over / fails safe ---------------------------------------------
def test_cannot_answer_hands_the_question_back_for_documents():
    result = _agent(['{"cannot": "needs the report, not the tables"}'])[0].run("what does T001 conclude")
    assert result.answer is None


def test_model_outage_hands_back_instead_of_crashing():
    store = _store()

    def boom(p):
        raise RuntimeError("503 UNAVAILABLE")
    assert DataAgent(store, SqliteEngine(store.tables), boom).run("total eaches please").answer is None


def test_model_reply_as_content_blocks_is_understood():
    result = _agent([[{"type": "text", "text": _sql(GOOD_SQL)}]])[0].run("AMAZON 202506 total eaches")
    assert result.ok


def test_parse_json_tolerates_fences_and_chatter():
    assert parse_json('Here:\n```json\n{"sql": "SELECT 1"}\n```') == {"sql": "SELECT 1"}
    assert parse_json("no json") is None and parse_json("{broken") is None
