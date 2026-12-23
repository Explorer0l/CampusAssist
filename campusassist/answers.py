"""Reads the answers and the contacts that the chatbot shows."""

import re
from dataclasses import dataclass, replace
from pathlib import Path

from .csvfiles import DataError, read_table
from .topics import TOPIC_BY_ID, TOPICS, find_label

FACT_COLUMNS = ("fact_1", "fact_2", "fact_3", "fact_4", "fact_5")
CONTACT_USES = ("emergency", "crisis", "staff")


@dataclass(frozen=True)
class Fact:
    """The answer to one kind of question, for example about the opening hours."""

    label: str  # what it is about. The practice questions name the fact that answers them by its label.
    text: str  # full sentences, because the chatbot also says them without the label
    checked: bool = False  # by someone other than its author


@dataclass(frozen=True)
class Answer:
    """What we can tell a student about one topic, written from official pages."""

    facts: tuple[Fact, ...] = ()  # the 3 to 5 facts that everyone sees who picks the topic
    contact: str = ""
    link: str = ""
    written_by: str = ""
    checked_by: str = ""
    details: tuple[Fact, ...] = ()  # more facts, for those who ask about them

    @property
    def all_facts(self) -> tuple[Fact, ...]:
        return self.facts + self.details

    def problems(self) -> list[str]:
        """What is still missing before this counts as a checked answer."""
        if not self.facts:
            return ["not written yet"]
        problems = []
        if len(self.facts) < 3:
            problems.append(f"has {len(self.facts)} of at least 3 facts")
        if not self.contact:
            problems.append("has no contact")
        if not self.link:
            problems.append("has no official link")
        if not self.checked_by:
            problems.append("not checked yet")
        elif not _is_checked(self.written_by, self.checked_by):
            problems.append("has to be checked by someone other than its author")
        return problems


@dataclass(frozen=True)
class Contact:
    name: str
    phone: str
    details: str
    link: str

    @property
    def call_link(self) -> str:
        """The link that calls the number: "03-8800 6800" becomes "tel:0388006800"."""
        return "tel:" + re.sub(r"[^\d+]", "", self.phone)


def _is_checked(written_by: str, checked_by: str) -> bool:
    return checked_by != "" and checked_by.casefold() != written_by.casefold()


def _read_topic(label: str, place: str) -> str:
    topic = find_label(label)
    if topic not in TOPIC_BY_ID:
        raise DataError(f'{place}: "{label}" is not one of our topics.')
    return topic


def _read_fact(cell: str, checked: bool, place: str) -> Fact:
    label, _, text = cell.partition(": ")
    if not text:
        raise DataError(f'{place}: begin the fact with a label, like "Cost: It is free." It is now "{cell}".')
    return Fact(label, text, checked)


def _check_link(link: str, place: str) -> None:
    if link and not link.startswith("https://"):
        raise DataError(f'{place}: the link must start with https://, but it is "{link}".')


def _load_details(path: Path) -> dict[str, list[Fact]]:
    table = read_table(path, ("topic", "fact", "written_by", "checked_by"))
    details: dict[str, list[Fact]] = {}
    for row, cells in table.iterrows():
        place = f"{path.name}, row {row}"
        checked = _is_checked(cells["written_by"], cells["checked_by"])
        fact = _read_fact(cells["fact"], checked, place)
        details.setdefault(_read_topic(cells["topic"], place), []).append(fact)
    return details


def load_answers(path: Path, details_path: Path | None = None) -> dict[str, Answer]:
    """Return an answer for each of the 15 topics. A topic without a row counts as not written."""
    table = read_table(path, ("topic", *FACT_COLUMNS, "contact", "link", "written_by", "checked_by"))
    written = {}
    for row, cells in table.iterrows():
        place = f"{path.name}, row {row}"
        topic = _read_topic(cells["topic"], place)
        if topic in written:
            raise DataError(f"{place}: there are two answers for {topic}.")
        _check_link(cells["link"], place)
        checked = _is_checked(cells["written_by"], cells["checked_by"])
        written[topic] = Answer(
            facts=tuple(_read_fact(cells[column], checked, place) for column in FACT_COLUMNS if cells[column]),
            contact=cells["contact"],
            link=cells["link"],
            written_by=cells["written_by"],
            checked_by=cells["checked_by"],
        )

    details = _load_details(details_path) if details_path else {}
    answers = {}
    for topic in TOPICS:
        answer = replace(written.get(topic.id, Answer()), details=tuple(details.get(topic.id, ())))
        labels = [fact.label for fact in answer.all_facts]
        if twice := {label for label in labels if labels.count(label) > 1}:
            raise DataError(f"{topic.name} has two facts with the same label: {', '.join(sorted(twice))}.")
        answers[topic.id] = answer
    return answers


def load_contacts(path: Path) -> dict[str, tuple[Contact, ...]]:
    """Return the contacts for each use, in the order of the file.

    The chatbot must not run without the numbers for an emergency or a crisis, so a mistake here stops it.
    """
    table = read_table(path, ("used_for", "name", "phone", "details", "link"))
    contacts: dict[str, list[Contact]] = {use: [] for use in CONTACT_USES}
    for row, cells in table.iterrows():
        place = f"{path.name}, row {row}"
        if cells["used_for"] not in contacts:
            raise DataError(f"{place}: used_for must be one of these: {', '.join(CONTACT_USES)}.")
        if not cells["name"] or not (cells["phone"] or cells["link"]):
            raise DataError(f"{place}: a contact needs a name and a phone number or link.")
        _check_link(cells["link"], place)
        contacts[cells["used_for"]].append(
            Contact(cells["name"], cells["phone"], cells["details"], cells["link"])
        )
    if not contacts["staff"]:
        raise DataError(f"{path.name} has no staff contact.")
    for use in ("emergency", "crisis"):
        if not any(contact.phone for contact in contacts[use]):
            raise DataError(f"{path.name} has no {use} contact with a phone number.")
    return {use: tuple(found) for use, found in contacts.items()}
