"""Tests for reading our CSV files, including the mistakes that Excel and people make."""

import pytest

from campusassist import config
from campusassist.answers import Fact, load_answers, load_contacts
from campusassist.csvfiles import DataError
from campusassist.questions import fingerprint, near_copies, read_questions, split_off_topic, unknown_facts
from campusassist.topics import OFF_TOPIC, TOPICS, find_label
from evaluate import read_student_questions

ANSWER_COLUMNS = "topic,fact_1,fact_2,fact_3,fact_4,fact_5,contact,link,written_by,checked_by\n"
DETAIL_COLUMNS = "topic,fact,source,written_by,checked_by\n"
CONTACT_COLUMNS = "used_for,name,phone,details,link\n"
STAFF = "staff,Helpdesk,03-1234,,\n"
EMERGENCY = "emergency,Ambulance,999,,\n"
CRISIS = "crisis,Helpline,999,,\n"


@pytest.fixture
def csv_file(tmp_path):
    def write(text, encoding="utf-8", name="file.csv"):
        path = tmp_path / name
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
    assert table.to_dict("records") == [
        {"question": "Où est la clinique?", "topic": "clinic", "fact": "", "author": "Ali"}
    ]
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


@pytest.mark.parametrize(("column", "value"), [("topic", "fees"), ("fact", "Deadline")])
def test_fingerprint_notices_a_change(column, value):
    table, _ = read_questions(config.SAMPLE_QUESTIONS)
    changed = table.copy()
    changed.loc[0, column] = value
    assert fingerprint(table) == fingerprint(table.copy())
    assert fingerprint(table) != fingerprint(changed)


def test_an_answer_counts_once_someone_else_checked_it(csv_file):
    path = csv_file(
        ANSWER_COLUMNS
        + "fees,One: A.,Two: B.,Three: C.,,,Finance Office,https://example.edu,Adinka,Meiirzhan\n"
        + "library,One: A.,Two: B.,Three: C.,,,Desk,https://example.edu,Adinka,adinka\n"
        + "parcels,One: A.,,,,,,,Adinka,\n"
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


ONE_ANSWER = ANSWER_COLUMNS + "fees,Cost: It is free.,,,,,,,Adinka,\n"


def test_details_are_more_facts_about_a_topic(csv_file):
    rows = "Fees,Cards: Use Visa: it works.,,Adinka,Meiirzhan\nclinic,Dentist: Go to town.,,Adinka,Adinka\n"
    answers = load_answers(csv_file(ONE_ANSWER), csv_file(DETAIL_COLUMNS + rows, name="details.csv"))
    assert answers["fees"].all_facts == (
        Fact("Cost", "It is free.", checked=False),
        Fact("Cards", "Use Visa: it works.", checked=True),
    )
    assert answers["clinic"].details == (Fact("Dentist", "Go to town.", checked=False),)


@pytest.mark.parametrize(
    ("row", "message"),
    [
        ("sports,Cards: Use Visa.,,,\n", 'details.csv, row 2: "sports" is not one of our topics'),
        ("fees,Use Visa.,,,\n", "details.csv, row 2: begin the fact with a label"),
        ("fees,,a page,,\n", "details.csv, row 2: begin the fact with a label"),
        ("fees,Cost: It is expensive.,,,\n", "Fees has two facts with the same label: Cost"),
    ],
)
def test_wrong_details_are_refused(csv_file, row, message):
    with pytest.raises(DataError, match=message):
        load_answers(csv_file(ONE_ANSWER), csv_file(DETAIL_COLUMNS + row, name="details.csv"))


def test_finds_questions_that_name_an_unknown_fact(csv_file):
    answers = load_answers(csv_file(ONE_ANSWER))
    rows = "How much?,fees,Cost\nHow long?,fees,\nBy card?,fees,Cards\nIs it free?,clinic,Cost\n"
    table, _ = read_questions(csv_file("question,topic,fact\n" + rows, name="questions.csv"))
    assert unknown_facts(table, answers).tolist() == [False, False, True, True]


def test_the_final_test_does_not_start_with_an_unknown_fact(csv_file):
    answers = load_answers(csv_file(ONE_ANSWER))
    path = csv_file("question,topic,fact\nHow much?,fees,Cost\nHow long?,fees,\n", name="student_questions.csv")
    assert len(read_student_questions(path, answers)) == 2
    path = csv_file("question,topic,fact\nHow much?,fees,Costs\n", name="student_questions.csv")
    with pytest.raises(DataError, match='"How much[?]": fees has no fact called "Costs"'):
        read_student_questions(path, answers)


@pytest.mark.parametrize(
    ("rows", "message"),
    [
        ("sports,,,,,,,,,\n", "not one of our topics"),
        ("off_topic,,,,,,,,,\n", "not one of our topics"),
        ("fees,,,,,,,,,\nFees,,,,,,,,,\n", "two answers for fees"),
        ("fees,One: A.,,,,,,javascript:alert(1),,\n", "must start with https://"),
        ("fees,It is free.,,,,,,,,\n", "begin the fact with a label"),
    ],
)
def test_wrong_answers_are_refused(csv_file, rows, message):
    with pytest.raises(DataError, match=message):
        load_answers(csv_file(ANSWER_COLUMNS + rows))


@pytest.mark.parametrize(
    ("rows", "message"),
    [
        (STAFF + CRISIS, "no emergency contact with a phone number"),
        (STAFF + EMERGENCY, "no crisis contact with a phone number"),
        (STAFF + EMERGENCY + "crisis,Counselling,,,https://example.edu\n", "no crisis contact with a phone number"),
        (EMERGENCY + CRISIS, "no staff contact"),
        (STAFF + EMERGENCY + CRISIS + "crisis,Nobody,,,\n", "needs a name and a phone number or link"),
        (STAFF + EMERGENCY + CRISIS + "other,Someone,1,,\n", "used_for must be"),
    ],
)
def test_the_chatbot_does_not_start_without_its_contacts(csv_file, rows, message):
    with pytest.raises(DataError, match=message):
        load_contacts(csv_file(CONTACT_COLUMNS + rows))


def test_our_own_files_can_be_read():
    answers = load_answers(config.ANSWERS, config.DETAILS)
    assert [topic for topic, answer in answers.items() if len(answer.facts) < 3] == []
    contacts = load_contacts(config.CONTACTS)
    # The page makes the first number stand out.
    assert contacts["emergency"][0].phone == contacts["crisis"][0].phone == "999"
    names = [contact.name for contact in contacts["crisis"]]
    assert "XMUM Counselling Centre" in names
    assert "Befrienders KL" in names
    questions, _ = read_questions(config.PRACTICE_QUESTIONS)
    assert questions.loc[unknown_facts(questions, answers), "question"].tolist() == []
