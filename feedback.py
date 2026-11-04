"""Human feedback (thumbs up/down + optional comment) on each answer.

Design points:
- The server, not the browser, remembers what was asked and answered. The page
  sends back only {message_id, rating, comment}, so nobody can attach a rating to
  a question or answer they invent, or to another visitor's turn.
- Comments are PII-redacted before they are stored.
- Storage is SQLite (standard library). On Render's free plan the disk is wiped
  on every deploy, so download the export before redeploying (see README).
"""
from __future__ import annotations

import csv
import io
import sqlite3
import threading
import time
import uuid
from collections import OrderedDict
from pathlib import Path

from guardrails import PIIRedactionValidator

RATINGS = ("up", "down")
_PII = PIIRedactionValidator()

_SCHEMA = """
CREATE TABLE IF NOT EXISTS feedback (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at  TEXT NOT NULL,
    message_id  TEXT NOT NULL UNIQUE,
    session_id  TEXT NOT NULL,
    source      TEXT NOT NULL,
    rating      TEXT NOT NULL CHECK (rating IN ('up', 'down')),
    question    TEXT NOT NULL,
    answer      TEXT NOT NULL,
    comment     TEXT NOT NULL DEFAULT ''
)
"""


class FeedbackStore:
    """Append-only table of ratings. One rating per answer (re-rating replaces it)."""

    def __init__(self, folder: str) -> None:
        Path(folder).mkdir(parents=True, exist_ok=True)
        self._path = str(Path(folder) / "feedback.db")
        self._lock = threading.Lock()
        with self._connect() as db:
            db.execute(_SCHEMA)

    def _connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self._path, timeout=10)
        db.row_factory = sqlite3.Row
        return db

    def save(self, *, message_id, session_id, source, rating, question, answer, comment) -> None:
        stamp = time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime())
        with self._lock, self._connect() as db:
            db.execute(
                "INSERT INTO feedback (created_at, message_id, session_id, source, rating,"
                " question, answer, comment) VALUES (?,?,?,?,?,?,?,?)"
                " ON CONFLICT(message_id) DO UPDATE SET rating=excluded.rating,"
                " comment=excluded.comment, created_at=excluded.created_at",
                (stamp, message_id, session_id, source, rating, question, answer, comment),
            )

    def summary(self) -> dict:
        with self._connect() as db:
            rows = db.execute(
                "SELECT source, rating, COUNT(*) AS n FROM feedback GROUP BY source, rating"
            ).fetchall()
        out: dict = {"total": 0, "up": 0, "down": 0, "by_source": {}}
        for r in rows:
            out["total"] += r["n"]
            out[r["rating"]] += r["n"]
            out["by_source"].setdefault(r["source"], {"up": 0, "down": 0})[r["rating"]] = r["n"]
        out["approval_rate"] = round(out["up"] / out["total"], 3) if out["total"] else None
        return out

    def export_csv(self) -> str:
        """All feedback as CSV, newest first. Cells are neutralised for Excel."""
        with self._connect() as db:
            rows = db.execute(
                "SELECT created_at, source, rating, question, answer, comment, message_id"
                " FROM feedback ORDER BY id DESC"
            ).fetchall()
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(["created_at_utc", "source", "rating", "question", "answer", "comment", "message_id"])
        for r in rows:
            writer.writerow([_safe_cell(v) for v in tuple(r)])
        return buf.getvalue()


def _safe_cell(value) -> str:
    """Stop a comment like '=HYPERLINK(...)' running as a formula when opened in Excel."""
    text = str(value)
    return "'" + text if text[:1] in ("=", "+", "-", "@", "\t", "\r") else text


class FeedbackService:
    """Remembers recent answers, and validates and stores ratings of them."""

    def __init__(self, folder: str, max_turns: int = 2000, max_comment_chars: int = 500) -> None:
        self.store = FeedbackStore(folder)
        self.max_comment_chars = max_comment_chars
        self._max_turns = max_turns
        self._turns: OrderedDict[str, dict] = OrderedDict()
        self._lock = threading.Lock()

    def record_turn(self, session_id: str, question: str, answer: str, source: str) -> str:
        """Call after each answered turn. Returns the id the page uses to rate it."""
        message_id = uuid.uuid4().hex
        with self._lock:
            self._turns[message_id] = {
                "session_id": session_id, "question": question, "answer": answer, "source": source,
            }
            while len(self._turns) > self._max_turns:
                self._turns.popitem(last=False)
        return message_id

    def submit(self, session_id: str, message_id: str, rating: str, comment: str = "") -> tuple[int, dict]:
        """Validate and store. Returns (http_status, json_body)."""
        if rating not in RATINGS:
            return 422, {"ok": False, "message": "Rating must be 'up' or 'down'."}
        with self._lock:
            turn = self._turns.get(message_id)
        # Same answer for "unknown" and "someone else's": do not reveal which ids exist.
        if turn is None or turn["session_id"] != session_id:
            return 404, {"ok": False, "message": "That answer is no longer available to rate."}

        # Redact BEFORE truncating, or the cut could split an email/phone number
        # and leave an unredacted fragment. The pre-cap only bounds the regex work.
        comment = comment.strip()[: self.max_comment_chars * 4]
        comment = _PII.check(comment).text[: self.max_comment_chars]
        self.store.save(
            message_id=message_id, session_id=session_id, source=turn["source"], rating=rating,
            question=turn["question"], answer=turn["answer"], comment=comment,
        )
        return 200, {"ok": True, "message": "Thanks for the feedback."}
