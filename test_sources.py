from sources import (DOCUMENTS, SPREADSHEET, WEB, WEB_NOTE, agent_label, answer_source,
                     with_source_note)


def test_spreadsheet_wins_over_web():
    assert answer_source({"data_answer": "10,383", "used_web": True}) == SPREADSHEET


def test_web_when_search_was_used():
    assert answer_source({"data_answer": "", "used_web": True}) == WEB


def test_documents_by_default():
    assert answer_source({}) == DOCUMENTS
    assert answer_source({"used_web": False}) == DOCUMENTS


def test_labels():
    assert agent_label(SPREADSHEET) == "Data agent (SQL)"
    assert agent_label(WEB) == "Web search (Tavily)"
    assert agent_label(DOCUMENTS) == "Document agent"
    assert agent_label("anything-else") == "Document agent"


def test_note_only_on_web_answers():
    assert with_source_note("HUL sells tea.", WEB).endswith(WEB_NOTE)
    assert with_source_note("HUL sells tea.", DOCUMENTS) == "HUL sells tea."
    assert with_source_note("   ", WEB) == "   "
