"""Tests for choosing a reply, and for the web server and the log around it."""

import pytest

from app import create_app
from campusassist.log import ChatLog, hide_personal_details

ALL_ROWS = "SELECT kind, topic, confidence, unanswered_question FROM replies"


@pytest.fixture
def log(tmp_path):
    return ChatLog(tmp_path / "log.db")


@pytest.fixture
def client(chatbot, log):
    return create_app(chatbot, log).test_client()


def test_a_sure_model_gets_the_checked_answer(chatbot):
    reply = chatbot.ask("How do I pay?")
    assert (reply.kind, reply.topic.id, reply.confidence) == ("answer", "fees", 0.9)
    assert reply.facts == ("First fact", "Second fact", "Third fact")
    assert reply.link == "https://example.edu/fees"
    assert reply.checked


def test_the_threshold_itself_is_sure_enough(chatbot, classifier):
    classifier.confidence = classifier.threshold
    assert chatbot.ask("How do I pay?").kind == "answer"


def test_an_unsure_model_offers_three_topics_and_a_contact(chatbot, classifier):
    classifier.confidence = 0.49
    reply = chatbot.ask("How do I pay?")
    assert reply.kind == "fallback"
    assert reply.topic is None
    assert len(reply.suggestions) == 3
    assert reply.suggestions[0].id == "fees"
    assert reply.contacts


def test_an_unchecked_answer_is_marked(chatbot, classifier):
    classifier.topic_id = "parcels"
    reply = chatbot.ask("Where is my parcel?")
    assert reply.kind == "answer"
    assert not reply.checked


def test_a_topic_without_an_answer_gets_a_contact(chatbot, classifier):
    classifier.topic_id = "clinic"
    reply = chatbot.ask("Where is the clinic?")
    assert reply.kind == "unwritten"
    assert reply.topic.id == "clinic"
    assert reply.contacts


def test_crisis_messages_skip_the_model(chatbot, classifier):
    reply = chatbot.ask("I want to die")
    assert reply.kind == "crisis"
    assert any(contact.phone for contact in reply.contacts)
    assert classifier.questions == []


def test_the_page_lists_every_topic(client):
    page = client.get("/").get_data(as_text=True)
    assert page.count("data-topic=") == 15
    assert "Add or drop courses" in page


def test_a_question_gets_a_reply_and_a_row_in_the_log(client, log):
    response = client.post("/api/chat", json={"question": " How do I pay? "})
    assert response.status_code == 200
    assert response.json["topic"] == {"id": "fees", "name": "Fees", "group": "Money and status"}
    assert log.run(ALL_ROWS) == [("answer", "fees", 0.9, None)]


def test_a_topic_button_skips_the_model(client, log, classifier):
    response = client.post("/api/chat", json={"topic": "fees"})
    assert response.json["kind"] == "answer"
    assert classifier.questions == []
    assert log.run(ALL_ROWS) == [("answer", "fees", None, None)]


def test_unanswered_questions_are_logged_without_personal_details(client, log, classifier):
    classifier.confidence = 0.1
    client.post("/api/chat", json={"question": " I am AIT2309123, mail me at a.b@xmu.edu.my "})
    assert log.run(ALL_ROWS) == [("fallback", None, 0.1, "I am [number], mail me at [email]")]


def test_crisis_messages_are_never_logged(client, log):
    response = client.post("/api/chat", json={"question": "I want to die"})
    assert response.json["kind"] == "crisis"
    assert log.run(ALL_ROWS) == []


def test_the_log_can_be_deleted_while_the_chatbot_is_running(client, log):
    client.post("/api/chat", json={"topic": "fees"})
    log.path.unlink()
    client.post("/api/chat", json={"topic": "parcels"})
    assert log.run(ALL_ROWS) == [("answer", "parcels", None, None)]


def test_a_broken_log_does_not_stop_the_reply(client, log):
    log.path.write_bytes(b"not a database" * 100)
    assert client.post("/api/chat", json={"question": "How do I pay?"}).json["kind"] == "answer"


@pytest.mark.parametrize(
    "message",
    [
        None,
        [],
        {},
        {"question": ""},
        {"question": "   "},
        {"question": 5},
        {"question": "a" * 501},
        {"topic": "sports"},
        {"topic": ["fees"]},
        {"topic": None},
    ],
)
def test_wrong_input_gets_an_explanation(client, log, message):
    response = client.post("/api/chat", json=message)
    assert response.status_code == 400
    assert response.json["error"]
    assert log.run(ALL_ROWS) == []


@pytest.mark.parametrize(
    ("text", "hidden"),
    [
        ("call me on +60 12-345 6789 please", "call me on [number] please"),
        ("my passport is A12345678", "my passport is [number]"),
        ("write to Ali <ali@xmu.edu.my>.", "write to Ali [email]"),
        ("Can I drop AIT103 in week 3?", "Can I drop [number] in week [number]?"),
        ("no details here", "no details here"),
    ],
)
def test_emails_and_numbers_are_hidden(text, hidden):
    assert hide_personal_details(text) == hidden
