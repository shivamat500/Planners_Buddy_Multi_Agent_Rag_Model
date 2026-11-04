"""The specialist agents that sit next to the document pipeline.

- Supervisor: reads the question and decides which specialist should handle it.
- DataAgent: writes SQL for the spreadsheets, runs it through the guard and the
  engine (DuckDB), reads any error and fixes its own query (a tool-use loop).

Both talk to the model through a plain function `llm_call(prompt) -> str`, so
they need no LangChain and can be tested with a fake.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Callable

from sql_engine import SqlEngine, SqlRejected, guard_sql
from tabular import TableStore, _fmt

ROUTE_DATA, ROUTE_DOCS = "data", "docs"


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def to_text(content) -> str:
    """Gemini via LangChain may return a string or a list of content blocks."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(p if isinstance(p, str) else str(p.get("text", "")) for p in content)
    return str(content)


def parse_json(raw: str) -> dict | None:
    """Pull the first JSON object out of a model reply (tolerates ``` fences)."""
    cleaned = re.sub(r"```(?:json|sql)?", "", raw).strip()
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start == -1 or end <= start:
        return None
    try:
        obj = json.loads(cleaned[start : end + 1])
    except json.JSONDecodeError:
        return None
    return obj if isinstance(obj, dict) else None


def _escape(text: str) -> str:
    """Keep user text from being read as a format field."""
    return text.replace("{", "(").replace("}", ")")


# ---------------------------------------------------------------------------
# Supervisor agent
# ---------------------------------------------------------------------------
_SUPERVISOR_PROMPT = """You are the supervisor of a team of two specialist agents.

DATA AGENT: answers questions that need numbers computed from these spreadsheet
tables (totals, averages, counts, rankings, comparisons, filters by month,
channel, brand and so on):
{tables}

DOCUMENT AGENT: answers everything else from the uploaded documents (PDF and text
files: reports, policies, procedures, notes).

Pick exactly one agent for the question below. If the question names a column,
a month, a channel, a brand, or asks "how much / how many / total / average" over
the tables, choose "data". Otherwise choose "docs".

Reply with ONLY this JSON (no markdown): {{"agent": "data" or "docs", "reason": "<few words>"}}

Question: {question}"""


class Supervisor:
    def __init__(self, store: TableStore, llm_call: Callable[[str], object]) -> None:
        self.store = store
        self.llm_call = llm_call

    def decide(self, question: str) -> str:
        if not self.store.available:
            return ROUTE_DOCS
        prompt = _SUPERVISOR_PROMPT.format(
            tables=self.store.column_overview(), question=_escape(question)
        )
        try:
            reply = parse_json(to_text(self.llm_call(prompt)))
        except Exception as exc:  # model/network failure: documents is the safe default
            print(f"[supervisor] routing call failed, using documents: {exc}")
            return ROUTE_DOCS
        route = str((reply or {}).get("agent", "")).strip().lower()
        print(f"[supervisor] -> {route or 'docs'} ({(reply or {}).get('reason', '')})")
        return ROUTE_DATA if route == ROUTE_DATA else ROUTE_DOCS


# ---------------------------------------------------------------------------
# Data agent
# ---------------------------------------------------------------------------
_SQL_PROMPT = """You are a data analyst agent. Write ONE read-only SQL query that answers
the question. Engine: {engine}.

{schema}

Rules:
- Use ONLY the tables and columns above. Always wrap column names in double quotes,
  exactly as written (they can contain "/" and capitals).
- Text values: compare case-insensitively with LOWER("col") = LOWER('value'), and use
  the exact spelling shown in the list of values (a user's "amazon" is AMAZON).
- Numeric month-like columns (e.g. "BM" = 202506) are compared as numbers: "BM" = 202506.
- Every condition in the question (channel, brand, month, ...) must appear in WHERE.
- "total" -> SUM, "average" -> AVG, "how many rows" -> COUNT(*). Give result columns
  readable aliases. Use GROUP BY only when a breakdown is asked for.
- SELECT or WITH only. One statement. No comments.
{history}
Reply with ONLY JSON (no markdown): {{"sql": "<the query>"}}
If the data cannot answer the question, reply {{"cannot": "<why>"}}

Question: {question}"""


@dataclass
class DataResult:
    answer: str | None  # None = not answerable from the tables (hand over to documents)
    sql: str | None = None
    attempts: int = 0
    ok: bool = False


class DataAgent:
    def __init__(
        self,
        store: TableStore,
        engine: SqlEngine,
        llm_call: Callable[[str], object],
        max_retries: int = 2,
        max_rows: int = 50,
    ) -> None:
        self.store = store
        self.engine = engine
        self.llm_call = llm_call
        self.max_retries = max_retries
        self.max_rows = max_rows
        self._schema = store.schema_text()

    def run(self, question: str) -> DataResult:
        history = ""  # earlier failed attempts, shown to the model so it can fix them
        last_error, last_sql = "", None
        total = self.max_retries + 1

        for attempt in range(1, total + 1):
            prompt = _SQL_PROMPT.format(
                engine=self.engine.name, schema=self._schema, history=history,
                question=_escape(question),
            )
            try:
                reply = parse_json(to_text(self.llm_call(prompt)))
            except Exception as exc:
                print(f"[data_agent] model call failed: {exc}")
                return DataResult(answer=None, attempts=attempt)

            if not reply:
                last_error = "the reply was not valid JSON"
            elif reply.get("cannot"):
                print(f"[data_agent] cannot answer: {reply['cannot']}")
                return DataResult(answer=None, attempts=attempt)
            else:
                raw_sql = str(reply.get("sql", ""))
                last_sql = raw_sql.strip() or last_sql
                try:
                    sql = guard_sql(raw_sql)
                    columns, rows, truncated = self.engine.execute(sql, self.max_rows)
                except SqlRejected as exc:
                    last_error = str(exc)[:300]
                else:
                    print(f"[data_agent] attempt {attempt}: ok ({len(rows)} rows)")
                    return DataResult(
                        answer=self._format(sql, columns, rows, truncated),
                        sql=sql, attempts=attempt, ok=True,
                    )

            print(f"[data_agent] attempt {attempt}/{total} failed: {last_error}")
            history += (
                f"\nYour previous query was rejected or failed.\n"
                f"Query: {last_sql or '(none)'}\nProblem: {last_error}\n"
                "Write a corrected query.\n"
            )

        return DataResult(
            answer=(
                f"I could not work out a valid query for that after {total} tries. "
                f"Last problem: {last_error}. Try naming the columns or values as they "
                "appear in the data."
            ),
            sql=last_sql, attempts=total, ok=False,
        )

    # -- turning the result into text the planner can check -----------------
    def _format(self, sql: str, columns: list[str], rows: list[tuple], truncated: bool) -> str:
        no_match = not rows or (len(rows) == 1 and all(v is None for v in rows[0]))
        if no_match:
            body = "No rows matched those conditions. Check the spelling of the names, or the month."
        elif len(rows) == 1 and len(columns) == 1:
            body = f"{columns[0]} = {_fmt(rows[0][0])}"
        elif len(rows) == 1:
            body = "\n".join(f"{c} = {_fmt(v)}" for c, v in zip(columns, rows[0]))
        else:
            header = " | ".join(columns)
            lines = [" | ".join(_fmt(v) if v is not None else "n/a" for v in r) for r in rows]
            body = header + "\n" + "\n".join(lines)
            if truncated:
                body += f"\n(showing the first {self.max_rows} rows)"
        return f"{body}\n\nSQL used ({self.engine.name}):\n{sql}"


# ---------------------------------------------------------------------------
# One place to build the pair (used by app.py and main.py)
# ---------------------------------------------------------------------------
def build_data_team(settings, providers):
    """Returns (supervisor, data_agent), or (None, None) when there is nothing to do."""
    if settings.offline_mode or not settings.enable_data_agent:
        return None, None
    store = TableStore(settings.data_dir)
    if not store.available:
        return None, None

    def llm_call(prompt: str):
        return providers.llm.invoke(prompt, config={"callbacks": providers.callbacks()}).content

    engine = make_engine_for(store, settings.sql_engine)
    print(f"[multi_agent] data agent ready: {', '.join(store.tables)} on {engine.name}")
    return (
        Supervisor(store, llm_call),
        DataAgent(store, engine, llm_call, settings.max_sql_retries, settings.max_result_rows),
    )


def make_engine_for(store: TableStore, prefer: str) -> SqlEngine:
    from sql_engine import make_engine

    return make_engine(store.tables, prefer)
