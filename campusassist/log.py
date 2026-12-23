import logging
import re
import sqlite3
from contextlib import closing
from datetime import datetime
from pathlib import Path

from .chatbot import URGENT, Reply

_EMAIL = re.compile(r"\S+@\S+")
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
    def __init__(self, path: Path):
        self.path = path

    def run(self, query: str, values: tuple = ()) -> list[tuple]:
        with closing(sqlite3.connect(self.path)) as database, database:
            database.execute(_CREATE_TABLE)
            return database.execute(query, values).fetchall()

    def save(self, reply: Reply, reply_ms: float, question: str = "") -> None:
        if reply.kind in URGENT:
            return
        unanswered = reply.kind in ("fallback", "outside", "unwritten") and question
        row = (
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
            logging.exception("Could not write to the log %s", self.path)
