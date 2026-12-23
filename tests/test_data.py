"""Tests for reading our CSV files, including the mistakes that Excel and people make."""

import pytest

from campusassist import config
from campusassist.answers import load_answers, load_contacts
from campusassist.csvfiles import DataError
from campusassist.questions import fingerprint, near_copies, read_questions, split_off_topic
from campusassist.topics import OFF_TOPIC, TOPICS, find_label

ANSWER_COLUMNS = "topic,fact_1,fact_2,fact_3,fact_4,fact_5,contact,link,written_by,checked_by\n"
CONTACT_COLUMNS = "used_for,name,phone,details,link\n"
STAFF = "staff,Helpdesk,03-1234,,\n"
CRISIS = "crisis,Helpline,999,,\n"


@pytest.fixture
def csv_file(tmp_path):
    def write(text, encoding="utf-8"):
        path = tmp_path / "file.csv"
        path.write_bytes(text.encode(encoding))
        return path

    return write


def test_there_are_15_topics_in_4_groups():
    assert len({topic.id for topic in TOPICS}) == 15
    assert len({topic.group for topic in TOPICS}) == 4


@pytest.mark.parametrize(
    ("typed", "topic"),
    [
        ("it_wifi", "it_wifi"),
        ("IT and Wi-Fi", "it_wifi"),
        (" it & wifi ", "it_wifi"),
        ("Add or drop courses", "add_drop_courses"),
        ("Off-topic", OFF_TOPIC),
        ("sports", None),
        ("", None),
    ],
)
def test_topics_can_be_typed_in_different_ways(typed, topic):
    assert find_label(typed) == topic


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig"])
@pytest.mark.parametrize("separator", [",", ";", "\t"])
def test_reads_files_from_sheets_and_excel(csv_file, encoding, separator):
    rows = [["Question", "Topic", "Author"], ["Où est la clinique?", "Clinic", "Ali"]]
    path = csv_file("\r\n".join(separator.join(row) for row in rows), encoding)
    table, problems = read_questions(path)
    assert table.to_dict("records") == [{"question": "Où est la clinique?", "topic": "clinic", "author": "Ali"}]
    assert problems == []


def test_lists_every_row_that_needs_fixing(csv_file):
    path = csv_file(
        "question,topic\n"
        "How do I pay?,fees\n"
        "how do I PAY,fees\n"  # row 3: a copy
        "\n"
        "How do I pay ?,parcels\n"  # row 5: a copy with another topic
        ",fees\n"  # row 6: no question
        "Where can I swim?,sports\n"  # row 7: no such topic
        "Is N/A a grade?,result_review\n"
    )
    table, problems = read_questions(path)
    assert table["question"].tolist() == ["How do I pay?", "Is N/A a grade?"]
    assert problems == [
        "row 3: copy of row 2",
        "row 5: copy of row 2, but marked parcels instead of fees",
        "row 6: the question is empty",
        'row 7: "sports" is not one of our topics',
    ]


def test_student_questions_may_be_copies(csv_file):
    table, problems = read_questions(csv_file("question,topic\nPay?,fees\nPay?,fees\n"), skip_copies=False)
    assert len(table) == 2
    assert problems == []


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("", "is empty"),
        ("question,label\nPay?,fees\n", "no column called topic"),
        ("question,topic\nHi, can I pay?,fees\n", "too many columns"),
        ("question,topic\nPay?,fees\nHi, can I pay?,fees\n", "too many columns"),
    ],
)
def test_explains_what_is_wrong_with_a_file(csv_file, text, message):
    with pytest.raises(DataError, match=message):
        read_questions(csv_file(text))


def test_explains_a_missing_file_and_a_wrong_encoding(tmp_path, csv_file):
    with pytest.raises(DataError, match="is missing"):
        read_questions(tmp_path / "nothing.csv")
    with pytest.raises(DataError, match="CSV UTF-8"):
        read_questions(csv_file("question,topic\nCan’t I pay?,fees\n", "cp1252"))


def test_finds_questions_that_are_almost_the_same():
    copies = ["How do I pay my tuition fees?", "Hi, how can I pay my tuition fees please?"]
    different = ["When does the library open?", "When does the library close?", "How do I renew my student pass?"]
    assert near_copies(copies + different) == [copies]
    assert near_copies(["How do I?", "Can I?"]) == []


def test_off_topic_halves_share_no_questions():
    table, _ = read_questions(config.SAMPLE_QUESTIONS)
    tuning, testing = split_off_topic(table)
    assert len(tuning) == len(testing) == 8
    assert not set(tuning) & set(testing)


def test_fingerprint_notices_a_changed_topic():
    table, _ = read_questions(config.SAMPLE_QUESTIONS)
    changed = table.copy()
    changed.loc[0, "topic"] = "fees"
    assert fingerprint(table) == fingerprint(table.copy())
    assert fingerprint(table) != fingerprint(changed)


def test_an_answer_counts_once_someone_else_checked_it(csv_file):
    path = csv_file(
        ANSWER_COLUMNS
        + "fees,One,Two,Three,,,Finance Office,https://example.edu,Adinka,Meiirzhan\n"
        + "library,One,Two,Three,,,Desk,https://example.edu,Adinka,adinka\n"
        + "parcels,One,,,,,,,Adinka,\n"
    )
    answers = load_answers(path)
    assert len(answers) == 15
    assert answers["fees"].problems() == []
    assert answers["library"].problems() == ["has to be checked by someone other than its author"]
    assert answers["parcels"].problems() == [
        "has 1 of at least 3 facts",
        "has no contact",
        "has no official link",
        "not checked yet",
    ]
    assert answers["clinic"].problems() == ["not written yet"]


@pytest.mark.parametrize(
    ("rows", "message"),
    [
        ("sports,,,,,,,,,\n", "not one of our topics"),
        ("off_topic,,,,,,,,,\n", "not one of our topics"),
        ("fees,,,,,,,,,\nFees,,,,,,,,,\n", "two answers for fees"),
        ("fees,One,,,,,,javascript:alert(1),,\n", "must start with https://"),
    ],
)
def test_wrong_answers_are_refused(csv_file, rows, message):
    with pytest.raises(DataError, match=message):
        load_answers(csv_file(ANSWER_COLUMNS + rows))


@pytest.mark.parametrize(
    ("rows", "message"),
    [
        (STAFF, "no crisis contact with a phone number"),
        (STAFF + "crisis,Counselling,,,https://example.edu\n", "no crisis contact with a phone number"),
        (CRISIS, "no staff contact"),
        (STAFF + CRISIS + "crisis,Nobody,,,\n", "needs a name and a phone number or link"),
        (STAFF + CRISIS + "other,Someone,1,,\n", "used_for must be"),
    ],
)
def test_the_chatbot_does_not_start_without_its_contacts(csv_file, rows, message):
    with pytest.raises(DataError, match=message):
        load_contacts(csv_file(CONTACT_COLUMNS + rows))


def test_our_own_files_can_be_read():
    assert len(load_answers(config.ANSWERS)) == 15
    names = [contact.name for contact in load_contacts(config.CONTACTS)["crisis"]]
    assert "XMUM Counselling Centre" in names
    assert "Befrienders KL" in names
    read_questions(config.PRACTICE_QUESTIONS)
