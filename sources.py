"""Where an answer came from, and how the page labels it.

Kept free of heavy imports so it can be tested on its own.
"""
from __future__ import annotations

SPREADSHEET = "spreadsheet"
WEB = "web"
DOCUMENTS = "documents"

_LABELS = {
    SPREADSHEET: "Data agent (SQL)",
    WEB: "Web search (Tavily)",
    DOCUMENTS: "Document agent",
}

WEB_NOTE = "Source: web search. This did not come from your company data or documents."


def answer_source(result: dict) -> str:
    """Classify a finished graph run. Spreadsheet wins, then web, else documents."""
    if result.get("data_answer"):
        return SPREADSHEET
    if result.get("used_web"):
        return WEB
    return DOCUMENTS


def agent_label(source: str) -> str:
    return _LABELS.get(source, _LABELS[DOCUMENTS])


def with_source_note(answer: str, source: str) -> str:
    """Add a one-line note to web answers so copied text still says where it came from."""
    if source == WEB and answer.strip():
        return f"{answer}\n\n{WEB_NOTE}"
    return answer
