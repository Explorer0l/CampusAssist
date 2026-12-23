"""Tests for choosing a reply, and for the web server and the log around it."""

from dataclasses import replace

import pytest

from app import create_app
from campusassist.answers import Fact
from campusassist.chatbot import UNSURE
from campusassist.classifier import Guess
from campusassist.log import ChatLog, hide_personal_details

ALL_ROWS = "SELECT kind, topic, confidence, unanswered_question FROM replies"
URGENT_MESSAGES = [("I want to die", "crisis"), ("My roommate is not breathing", "emergency")]


@pytest.fixture
def log(tmp_path):
    return ChatLog(tmp_path / "log.db")


@pytest.fixture
def client(chatbot, log):
    return create_app(chatbot, log).test_client()


def labels(reply):
    return [fact.label for fact in reply.facts]


def test_a_question_gets_the_fact_that_answers_it(chatbot):
    reply = chatbot.ask("How do I pay?")
    assert (reply.kind, reply.topic.id, reply.confidence) == ("answer", "fees", 0.9)
    assert reply.text == "The second fact."
    assert labels(reply) == ["Extra", "First", "Third"]
    assert reply.link == "https://example.edu/fees"
    assert reply.checked


def test_if_no_fact_stands_out_the_reply_shows_the_best_ones(chatbot, classifier):
    classifier.facts[0] = Guess("Second", 0.59)
    reply = chatbot.ask("How do I pay?")
    assert reply.text == UNSURE
    assert labels(reply) == ["Second", "Extra", "First", "Third"]


def test_a_fact_that_was_renamed_after_the_training_is_left_out(chatbot, classifier):
    classifier.facts = [Guess("Old name", 0.9), Guess("Third", 0.05), Guess("First", 0.05)]
    reply = chatbot.ask("How do I pay?")
    assert reply.text == UNSURE
    assert labels(reply) == ["Third", "First"]


def test_a_topic_button_shows_the_main_facts(chatbot):
    reply = chatbot.answer("fees")
    assert reply.text == ""
    assert labels(reply) == ["First", "Second", "Third"]


def test_without_a_model_for_the_facts_the_reply_shows_the_main_ones(chatbot, classifier):
    classifier.facts = []
    assert labels(chatbot.ask("How do I pay?")) == ["First", "Second", "Third"]


def test_a_question_that_fits_any_topic_belongs_to_the_last_reply(chatbot, classifier):
    classifier.special = {"How much is it?": ("clinic", 0.95), "Fees: How much is it?": ("fees", 0.8)}
    assert chatbot.ask("How much is it?", "fees").topic.id == "fees"
    assert chatbot.ask("How much is it?").topic.id == "clinic"


def test_a_question_that_points_back_can_still_change_the_topic(chatbot, classifier):
    classifier.special = {
        "And for sick people?": ("clinic", 0.3),
        "Fees: And for sick people?": ("fees", 0.98),
        "And where is the clinic?": ("clinic", 0.9),
        "Fees: And where is the clinic?": ("fees", 0.6),
    }
    same_topic = chatbot.ask("And for sick people?", "fees")
    assert (same_topic.topic.id, same_topic.confidence) == ("fees", 0.98)
    new_topic = chatbot.ask("And where is the clinic?", "fees")
    assert (new_topic.topic.id, new_topic.confidence) == ("clinic", 0.9)


def test_a_complete_question_does_not_depend_on_the_last_reply(chatbot, classifier):
    classifier.special = {"Where can I see a doctor?": ("clinic", 0.9)}
    assert chatbot.ask("Where can I see a doctor?", "fees").topic.id == "clinic"


def test_questions_about_other_things_are_turned_away(chatbot, classifier):
    classifier.confidence = 0.2
    for last_topic in (None, "fees"):
        reply = chatbot.ask("Tell me a joke", last_topic)
        assert (reply.kind, reply.topic, reply.facts) == ("outside", None, ())
        assert reply.contacts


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


def test_only_a_checked_answer_says_so(chatbot, classifier):
    classifier.topic_id = "parcels"
    reply = chatbot.ask("Where is my parcel?")
    assert reply.kind == "answer"
    assert not reply.checked


def test_one_unchecked_fact_is_enough_to_leave_the_tick_out(chatbot, answers):
    answers["fees"] = replace(answers["fees"], details=(Fact("Extra", "The extra fact."),))
    assert not chatbot.ask("How do I pay?").checked
    assert chatbot.answer("fees").checked  # the main facts are all checked


def test_a_topic_without_an_answer_gets_a_contact(chatbot, classifier):
    classifier.topic_id = "clinic"
    reply = chatbot.ask("Where is the clinic?")
    assert reply.kind == "unwritten"
    assert reply.topic.id == "clinic"
    assert reply.contacts


@pytest.mark.parametrize(("message", "kind"), URGENT_MESSAGES)
def test_urgent_messages_skip_the_model(chatbot, classifier, message, kind):
    reply = chatbot.ask(message, "accommodation")
    assert reply.kind == kind
    assert "999" in reply.title + reply.text
    assert reply.contacts[0].phone == "999"
    assert classifier.questions == []


def test_the_chatbot_says_that_it_is_not_a_person(chatbot):
    reply = chatbot.ask("Are you a real person?")
    assert reply.kind == "about"
    assert "not a person" in reply.text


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


@pytest.mark.parametrize(("confidence", "kind"), [(0.48, "fallback"), (0.1, "outside")])
def test_unanswered_questions_are_logged_without_personal_details(client, log, classifier, confidence, kind):
    classifier.confidence = confidence
    client.post("/api/chat", json={"question": " I am AIT2309123, mail me at a.b@xmu.edu.my "})
    assert log.run(ALL_ROWS) == [(kind, None, confidence, "I am [number], mail me at [email]")]


def test_the_page_can_say_what_the_last_reply_was_about(client, classifier):
    response = client.post("/api/chat", json={"question": "How much is it?", "last_topic": "parcels"})
    assert response.status_code == 200
    assert classifier.questions == ["How much is it?", "Parcels: How much is it?"]
    assert client.post("/api/chat", json={"question": "How much is it?", "last_topic": None}).status_code == 200


@pytest.mark.parametrize(("message", "kind"), URGENT_MESSAGES)
def test_urgent_messages_are_never_logged(client, log, message, kind):
    response = client.post("/api/chat", json={"question": message})
    assert response.json["kind"] == kind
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
        {"question": "How much is it?", "last_topic": "sports"},
        {"question": "How much is it?", "last_topic": ["fees"]},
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
