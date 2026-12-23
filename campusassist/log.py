"""The anonymous log: which topic we chose, how sure we were and how long the reply took."""

import logging
import re
import sqlite3
from contextlib import closing
from datetime import datetime
from pathlib import Path

from .chatbot import URGENT, Reply

_EMAIL = re.compile(r"\S+@\S+")
# Anything with a digit in it, so that student IDs, phone and passport numbers are all hidden
_NUMBER = re.compile(r"\+?\w*\d\w*(?:[\s()./+-]+\w*\d\w*)*")

_CREATE_TABLE = """
    CREATE TABLE IF NOT EXISTS replies (
        id INTEGER PRIMARY KEY,
        hour TEXT NOT NULL,
        kind TEXT NOT NULL,
        topic TEXT,
        confidence REAL,
        reply_ms REAL NOT NULL,
        unanswered_question TEXT
    )
"""


def hide_personal_details(text: str) -> str:
    return _NUMBER.sub("[number]", _EMAIL.sub("[email]", text))


class ChatLog:
    """Saves one row for each reply in an SQLite file."""

    def __init__(self, path: Path):
        self.path = path

    def run(self, query: str, values: tuple = ()) -> list[tuple]:
        with closing(sqlite3.connect(self.path)) as database, database:
            # Done every time, so the file can be deleted while the chatbot is running.
            database.execute(_CREATE_TABLE)
            return database.execute(query, values).fetchall()

    def save(self, reply: Reply, reply_ms: float, question: str = "") -> None:
        # We promise that messages from someone in a crisis or in danger are never logged.
        if reply.kind in URGENT:
            return
        unanswered = reply.kind in ("fallback", "outside", "unwritten") and question
        row = (
            # Only the hour, so that a row can't be matched to the student who was typing then
            datetime.now().strftime("%Y-%m-%d %H:00"),
            reply.kind,
            reply.topic.id if reply.topic else None,
            reply.confidence,
            reply_ms,
            hide_personal_details(question) if unanswered else None,
        )
        try:
            self.run(
                "INSERT INTO replies (hour, kind, topic, confidence, reply_ms, unanswered_question)"
                " VALUES (?, ?, ?, ?, ?, ?)",
                row,
            )
        except sqlite3.Error:
            # A student should still get the reply when the log can't be written.
            logging.exception("Could not write to the log %s", self.path)
