"""Feedback tests: pure Python + sqlite, no API key, no network, no web server."""
import csv
import io
import tempfile

from feedback import FeedbackService

A, B = "a" * 32, "b" * 32


def _svc():
    return FeedbackService(tempfile.mkdtemp(), max_turns=5, max_comment_chars=50)


def _turn(svc, session=A, source="spreadsheet"):
    return svc.record_turn(session, "total eaches for amazon", "Total = 10,383", source)


def test_thumbs_up_is_stored_with_the_question_and_answer_the_server_remembers():
    svc = _svc()
    mid = _turn(svc)
    status, body = svc.submit(A, mid, "up")
    assert status == 200 and body["ok"]
    row = list(csv.DictReader(io.StringIO(svc.store.export_csv())))[0]
    assert row["question"] == "total eaches for amazon" and row["answer"] == "Total = 10,383"
    assert row["rating"] == "up" and row["source"] == "spreadsheet"


def test_another_visitor_cannot_rate_my_answer():
    svc = _svc()
    mid = _turn(svc, session=A)
    assert svc.submit(B, mid, "down")[0] == 404
    assert svc.store.summary()["total"] == 0


def test_unknown_message_id_and_bad_rating_are_rejected():
    svc = _svc()
    assert svc.submit(A, "f" * 32, "up")[0] == 404
    assert svc.submit(A, _turn(svc), "maybe")[0] == 422
    assert svc.store.summary()["total"] == 0


def test_rating_again_replaces_instead_of_double_counting():
    svc = _svc()
    mid = _turn(svc)
    svc.submit(A, mid, "up")
    svc.submit(A, mid, "down", "actually the number is wrong")
    s = svc.store.summary()
    assert s["total"] == 1 and s["down"] == 1 and s["up"] == 0


def test_comments_are_redacted_and_truncated():
    svc = _svc()
    mid = _turn(svc)
    svc.submit(A, mid, "down", "call me on 9876543210 or mail x@y.com " + "z" * 100)
    comment = list(csv.DictReader(io.StringIO(svc.store.export_csv())))[0]["comment"]
    assert "9876543210" not in comment and "x@y.com" not in comment
    assert len(comment) <= 60


def test_summary_counts_by_source_and_approval_rate():
    svc = _svc()
    svc.submit(A, _turn(svc, source="spreadsheet"), "up")
    svc.submit(A, _turn(svc, source="spreadsheet"), "down")
    svc.submit(A, _turn(svc, source="documents"), "up")
    s = svc.store.summary()
    assert s["total"] == 3 and s["approval_rate"] == 0.667
    assert s["by_source"]["spreadsheet"] == {"up": 1, "down": 1}
    assert svc.store.summary()["by_source"]["documents"]["up"] == 1


def test_empty_summary_has_no_rate():
    assert _svc().store.summary()["approval_rate"] is None


def test_export_neutralises_spreadsheet_formulas():
    svc = _svc()
    mid = _turn(svc)
    svc.submit(A, mid, "down", "=HYPERLINK(\"http://evil\")")
    row = list(csv.DictReader(io.StringIO(svc.store.export_csv())))[0]
    assert row["comment"].startswith("'=")


def test_old_turns_are_forgotten_so_memory_stays_bounded():
    svc = _svc()                               # max_turns = 5
    first = _turn(svc)
    for _ in range(6):
        _turn(svc)
    assert svc.submit(A, first, "up")[0] == 404
