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
    return re.sub(r"\W+", " ", question.casefold()).strip()


def read_questions(path: Path, skip_copies: bool = True) -> tuple[pd.DataFrame, list[str]]:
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
    groups: dict[frozenset[str], list[str]] = {}
    for question in questions:
        main_words = frozenset(_simplify(question).split()) - _SMALL_WORDS
        groups.setdefault(main_words, []).append(question)
    return [group for main_words, group in groups.items() if main_words and len(group) > 1]


def unknown_facts(table: pd.DataFrame, answers: dict[str, Answer]) -> pd.Series:
    known = {(topic, fact.label) for topic, answer in answers.items() for fact in answer.all_facts}
    named = zip(table["topic"], table["fact"])
    return pd.Series([fact != "" and (topic, fact) not in known for topic, fact in named], index=table.index, dtype=bool)


def fact_problems(table: pd.DataFrame, answers: dict[str, Answer]) -> list[str]:
    unknown = table[unknown_facts(table, answers)]
    return [
        f'"{question}": {topic} has no fact called "{fact}"'
        for question, topic, fact in zip(unknown["question"], unknown["topic"], unknown["fact"])
    ]


def split_off_topic(table: pd.DataFrame) -> tuple[list[str], list[str]]:
    questions = table.loc[table["topic"] == OFF_TOPIC, "question"].tolist()
    return questions[::2], questions[1::2]


def fingerprint(table: pd.DataFrame) -> str:
    rows = zip(table["question"], table["topic"], table["fact"])
    text = "\n".join("\t".join(row) for row in rows)
    return hashlib.sha256(text.encode()).hexdigest()[:16]
