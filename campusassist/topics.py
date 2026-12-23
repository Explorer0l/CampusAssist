"""The 15 topics CampusAssist can answer, in the four groups from our project plan."""

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Topic:
    id: str  # used in the code and the CSV files
    name: str  # shown to students
    group: str


TOPICS = (
    Topic("add_drop_courses", "Add or drop courses", "Studies"),
    Topic("academic_calendar", "Academic calendar", "Studies"),
    Topic("final_exams", "Final exams", "Studies"),
    Topic("result_review", "Result review", "Studies"),
    Topic("attendance_leave", "Attendance and leave", "Studies"),
    Topic("fees", "Fees", "Money and status"),
    Topic("scholarships", "Scholarships", "Money and status"),
    Topic("student_pass", "Student pass", "Money and status"),
    Topic("accommodation", "Accommodation", "Campus services"),
    Topic("library", "Library", "Campus services"),
    Topic("it_wifi", "IT and Wi-Fi", "Campus services"),
    Topic("student_card", "Student card", "Campus services"),
    Topic("parcels", "Parcels", "Campus services"),
    Topic("clinic", "Clinic", "Health and wellbeing"),
    Topic("counselling", "Counselling", "Health and wellbeing"),
)

TOPIC_BY_ID = {topic.id: topic for topic in TOPICS}

# Two labels for questions that fit none of the 15 topics. The model learns from the first kind, so
# that it doesn't look for a topic in every question. It never sees the second kind: these questions
# show us whether the chatbot knows when not to answer.
OTHER = "other"
OFF_TOPIC = "off_topic"


def topics_by_group() -> dict[str, list[Topic]]:
    groups: dict[str, list[Topic]] = {}
    for topic in TOPICS:
        groups.setdefault(topic.group, []).append(topic)
    return groups


def _simplify(label: str) -> str:
    return re.sub(r"[^a-z]", "", label.lower().replace("&", "and"))


_LABELS = {_simplify(OTHER): OTHER, _simplify(OFF_TOPIC): OFF_TOPIC}
for _topic in TOPICS:
    _LABELS[_simplify(_topic.id)] = _topic.id
    _LABELS[_simplify(_topic.name)] = _topic.id


def find_label(label: str) -> str | None:
    """Turn a topic as someone typed it ("IT & Wi-Fi", "it_wifi") into its id, or None."""
    return _LABELS.get(_simplify(label))
