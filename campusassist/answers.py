"""Reads the checked answers and the contacts that the chatbot shows."""

import re
from dataclasses import dataclass
from pathlib import Path

from .csvfiles import DataError, read_table
from .topics import TOPIC_BY_ID, TOPICS, find_label

FACT_COLUMNS = ("fact_1", "fact_2", "fact_3", "fact_4", "fact_5")
CONTACT_USES = ("crisis", "staff")


@dataclass(frozen=True)
class Answer:
    """What we tell a student about one topic, written from an official page."""

    facts: tuple[str, ...] = ()
    contact: str = ""
    link: str = ""
    written_by: str = ""
    checked_by: str = ""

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
        elif self.checked_by.casefold() == self.written_by.casefold():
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


def _check_link(link: str, place: str) -> None:
    if link and not link.startswith("https://"):
        raise DataError(f'{place}: the link must start with https://, but it is "{link}".')


def load_answers(path: Path) -> dict[str, Answer]:
    """Return an answer for each of the 15 topics. A topic without a row counts as not written."""
    table = read_table(path, ("topic", *FACT_COLUMNS, "contact", "link", "written_by", "checked_by"))
    answers = {}
    for row, cells in table.iterrows():
        topic = find_label(cells["topic"])
        if topic not in TOPIC_BY_ID:
            raise DataError(f'{path.name}, row {row}: "{cells["topic"]}" is not one of our topics.')
        if topic in answers:
            raise DataError(f"{path.name}, row {row}: there are two answers for {topic}.")
        _check_link(cells["link"], f"{path.name}, row {row}")
        answers[topic] = Answer(
            facts=tuple(cells[column] for column in FACT_COLUMNS if cells[column]),
            contact=cells["contact"],
            link=cells["link"],
            written_by=cells["written_by"],
            checked_by=cells["checked_by"],
        )
    return {topic.id: answers.get(topic.id, Answer()) for topic in TOPICS}


def load_contacts(path: Path) -> dict[str, tuple[Contact, ...]]:
    """Return the contacts for each use, in the order of the file.

    The chatbot must not run without its crisis contacts, so a mistake here stops it.
    """
    table = read_table(path, ("used_for", "name", "phone", "details", "link"))
    contacts: dict[str, list[Contact]] = {use: [] for use in CONTACT_USES}
    for row, cells in table.iterrows():
        place = f"{path.name}, row {row}"
        if cells["used_for"] not in contacts:
            raise DataError(f"{place}: used_for must be {' or '.join(CONTACT_USES)}.")
        if not cells["name"] or not (cells["phone"] or cells["link"]):
            raise DataError(f"{place}: a contact needs a name and a phone number or link.")
        _check_link(cells["link"], place)
        contacts[cells["used_for"]].append(
            Contact(cells["name"], cells["phone"], cells["details"], cells["link"])
        )
    if not contacts["staff"]:
        raise DataError(f"{path.name} has no staff contact.")
    if not any(contact.phone for contact in contacts["crisis"]):
        raise DataError(f"{path.name} has no crisis contact with a phone number.")
    return {use: tuple(found) for use, found in contacts.items()}
