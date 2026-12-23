"""Reads the practice and student questions and finds mistakes in them."""

import hashlib
import re
from pathlib import Path

import pandas as pd

from .answers import Answer
from .csvfiles import read_table
from .topics import OFF_TOPIC, find_label

COLUMNS = ["question", "topic", "fact", "author"]

_SMALL_WORDS = frozenset(
    "a an the i we you my our your me us am is are do does did can could would should will "
    "to for of in on at and how hi hello hey excuse sorry please thanks".split()
)


def _simplify(question: str) -> str:
    """Two questions are copies if they only differ in capitals, spaces or punctuation."""
    return re.sub(r"\W+", " ", question.casefold()).strip()


def read_questions(path: Path, skip_copies: bool = True) -> tuple[pd.DataFrame, list[str]]:
    """Return the usable questions and a list of the rows that somebody has to fix.

    The table has the columns question, topic (as an id), fact (the label of the fact that answers
    the question) and author. The last two may be empty.
    """
    table = read_table(path, ("question", "topic")).reindex(columns=COLUMNS, fill_value="")
    usable = []
    problems = []
    seen: dict[str, tuple[int, str]] = {}
    for row, question, label, fact, author in table.itertuples():
        topic = find_label(label)
        key = _simplify(question)
        if not key:
            problems.append(f"row {row}: the question is empty")
            continue
        if topic is None:
            problems.append(f'row {row}: "{label}" is not one of our topics')
            continue
        if skip_copies and key in seen:
            first_row, first_topic = seen[key]
            note = "" if topic == first_topic else f", but marked {topic} instead of {first_topic}"
            problems.append(f"row {row}: copy of row {first_row}{note}")
            continue
        seen[key] = (row, topic)
        usable.append((question, topic, fact, author))
    return pd.DataFrame(usable, columns=COLUMNS), problems


def near_copies(questions: list[str]) -> list[list[str]]:
    """Return groups of questions that only differ in small words, like "Hi" or "please".

    In cross-validation the model learns from one and is tested on the other, so groups like
    these make our scores look better than they are.
    """
    groups: dict[frozenset[str], list[str]] = {}
    for question in questions:
        main_words = frozenset(_simplify(question).split()) - _SMALL_WORDS
        groups.setdefault(main_words, []).append(question)
    return [group for main_words, group in groups.items() if main_words and len(group) > 1]


def unknown_facts(table: pd.DataFrame, answers: dict[str, Answer]) -> pd.Series:
    """Which questions name a fact that we don't have, for example because someone renamed it."""
    known = {(topic, fact.label) for topic, answer in answers.items() for fact in answer.all_facts}
    named = zip(table["topic"], table["fact"])
    return pd.Series([fact != "" and (topic, fact) not in known for topic, fact in named], index=table.index, dtype=bool)


def fact_problems(table: pd.DataFrame, answers: dict[str, Answer]) -> list[str]:
    """The questions that somebody has to fix because they name a fact that we don't have."""
    unknown = table[unknown_facts(table, answers)]
    return [
        f'"{question}": {topic} has no fact called "{fact}"'
        for question, topic, fact in zip(unknown["question"], unknown["topic"], unknown["fact"])
    ]


def split_off_topic(table: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Split the off-topic questions: half to set the threshold, half for the final test.

    We take every second question, so both halves have all kinds of questions.
    """
    questions = table.loc[table["topic"] == OFF_TOPIC, "question"].tolist()
    return questions[::2], questions[1::2]


def fingerprint(table: pd.DataFrame) -> str:
    """A short code that changes whenever a question, its topic or its fact changes."""
    rows = zip(table["question"], table["topic"], table["fact"])
    text = "\n".join("\t".join(row) for row in rows)
    return hashlib.sha256(text.encode()).hexdigest()[:16]
