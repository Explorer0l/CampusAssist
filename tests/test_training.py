"""Tests that train real models on the sample questions. They take a few seconds."""

import json

import numpy as np
import pandas as pd
import pytest

from campusassist import config
from campusassist.answers import Answer, Fact
from campusassist.chatbot import Chatbot
from campusassist.classifier import Classifier, ModelError
from campusassist.csvfiles import DataError
from campusassist.questions import read_questions, split_off_topic
from campusassist.topics import OTHER, TOPICS
from evaluate import final_test
from train import THRESHOLDS, choose_fact_threshold, choose_threshold, train


@pytest.fixture(scope="module")
def sample():
    """The sample questions, four of them with a fact, and some about other things."""
    table, problems = read_questions(config.SAMPLE_QUESTIONS)
    assert problems == []
    table.loc[table["question"].str.contains("library open"), "fact"] = "Opening hours"
    table.loc[table["question"] == "How many books can I borrow?", "fact"] = "Borrowing"
    table.loc[table["question"] == "What is the fine for returning a book late?", "fact"] = "Late books"
    assert (table["fact"] != "").sum() == 4
    others = [
        "How do I bake bread?",
        "Where can I buy a guitar?",
        "Who painted the Mona Lisa?",
        "Play some music",
        "What is the tallest mountain?",
        "Sing a song for me",
        "When does the train to the airport leave?",
        "I'm hungry",
    ]
    rows = pd.DataFrame({"question": others, "topic": OTHER, "fact": "", "author": "sample"})
    return pd.concat([table, rows], ignore_index=True)


@pytest.fixture(scope="module")
def library():
    """Only the library has facts here, and one of them has no practice question."""
    facts = (
        Fact("Opening hours", "We are open from 9 am to 10 pm. At weekends we close at 5 pm."),
        Fact("Borrowing", "You can borrow 15 books for 30 days."),
        Fact("Late books", "A late book costs RM0.20 a day."),
    )
    printing = Fact("Printing", "The printers are on the first floor.")
    return {topic.id: Answer() for topic in TOPICS} | {"library": Answer(facts, details=(printing,))}


@pytest.fixture(scope="module")
def reports(tmp_path_factory):
    return tmp_path_factory.mktemp("reports")


@pytest.fixture(scope="module")
def trained(sample, library, reports):
    return train(sample, library, is_sample=True, reports=reports)


def test_training_writes_the_scores_and_charts(trained, reports):
    scores = json.loads((reports / "cross_validation.json").read_text(encoding="utf-8"))
    assert (scores["practice_questions"], scores["questions_about_other_things"]) == (120, 8)
    assert set(scores["models"]) == {"Logistic regression", "Neural network"}
    assert scores["better_model"] == trained.model_name
    # Guessing would be right 1 time in 15. The sample is far too small to reach our target.
    assert all(model["accuracy"] > 0.4 for model in scores["models"].values())
    assert scores["facts"]["facts"] == 4
    assert scores["facts"]["threshold"] == trained.fact_threshold
    for name in (
        "model_comparison.png",
        "threshold.png",
        "cross_validation_mistakes.csv",
        "cross_validation_fact_mistakes.csv",
    ):
        assert (reports / name).stat().st_size > 0


def test_a_saved_model_gives_the_same_guesses(trained, tmp_path):
    trained.save(tmp_path / "model.joblib")
    loaded = Classifier.load(tmp_path / "model.joblib")
    question = "How do I renew a library book?"
    assert (loaded.threshold, loaded.fact_threshold) == (trained.threshold, trained.fact_threshold)
    assert loaded.rank(question) == trained.rank(question)
    assert loaded.rank_facts("library", question) == trained.rank_facts("library", question)


def test_guesses_are_our_topics_with_the_best_one_first(trained):
    guesses = trained.rank("When does the library open?")
    confidences = [guess.confidence for guess in guesses]
    assert guesses[0].name == "library"
    assert {guess.name for guess in guesses} == {topic.id for topic in TOPICS}
    assert confidences == sorted(confidences, reverse=True)


def test_the_confidences_leave_room_for_other_things(trained):
    about_us = sum(guess.confidence for guess in trained.rank("When does the library open?"))
    about_music = sum(guess.confidence for guess in trained.rank("Can you sing a song?"))
    assert about_music < 0.5 < about_us <= 1.000001


def test_spelling_mistakes_do_little_harm(trained):
    assert trained.rank("how do i pay my tution feees")[0].name == "fees"
    assert trained.rank("shcolarship aplication")[0].name == "scholarships"


def test_nonsense_goes_to_the_fallback(trained):
    assert trained.rank("qwzx vbnk")[0].confidence < trained.threshold


@pytest.mark.parametrize(
    ("question", "fact"),
    [
        ("Until when can I study there on Saturday?", "Opening hours"),
        ("What is the limit for loans?", "Borrowing"),
        ("I forgot to bring it back in time", "Late books"),
        ("Is there a printer?", "Printing"),
    ],
)
def test_facts_are_found_by_their_meaning(trained, question, fact):
    guesses = trained.rank_facts("library", question)
    assert guesses[0].name == fact
    assert sum(guess.confidence for guess in guesses) == pytest.approx(1)


def test_a_topic_without_facts_has_no_model_for_them(trained):
    assert trained.rank_facts("fees", "How do I pay?") == []


def test_the_final_test_writes_its_scores(trained, sample, answers, contacts, reports):
    _, off_topic = split_off_topic(sample)
    # The model has seen these questions, so it must get nearly all of them right.
    summary = final_test(Chatbot(trained, answers, contacts), sample, off_topic, reports)
    assert summary["student_questions"] == 120
    assert summary["accuracy"] > 0.95
    assert summary["off_topic_questions"] == 8 + 16 + 8
    shares = summary["answered_correctly"] + summary["answered_wrongly"] + summary["sent_to_fallback"]
    assert shares == pytest.approx(1, abs=0.002)
    assert summary["questions_with_a_fact"] == 4
    assert summary["correct_direct_answers"] <= summary["direct_answers"] <= 4
    assert summary["reply_ms_slowest"] < config.TARGET_REPLY_SECONDS * 1000
    for name in ("final_test.json", "final_test_topics.png", "final_test_confusion.png", "final_test_mistakes.csv"):
        assert (reports / name).stat().st_size > 0


def test_the_threshold_balances_both_jobs():
    # Answers stay correct up to 0.60, and off-topic questions are turned away from 0.40 on.
    position = choose_threshold((THRESHOLDS <= 0.6).astype(float), (THRESHOLDS >= 0.4).astype(float))
    assert THRESHOLDS[position] == pytest.approx(0.5)


def test_enough_of_the_direct_answers_have_to_be_right():
    confidence = np.array([0.9, 0.8, 0.3])
    assert choose_fact_threshold(confidence, np.array([True, True, True])) == 0
    assert choose_fact_threshold(confidence, np.array([True, True, False])) == 0.31
    assert choose_fact_threshold(confidence, np.array([False, False, False])) == 1


def test_training_needs_enough_questions(sample, library):
    with pytest.raises(DataError, match="Too few for: Fees"):
        train(sample[sample["topic"] != "fees"], library, is_sample=True, reports=None)
    with pytest.raises(DataError, match="off_topic"):
        train(sample[sample["topic"] != "off_topic"], library, is_sample=True, reports=None)


def test_a_missing_or_broken_model_is_explained(tmp_path):
    with pytest.raises(ModelError, match="python train.py"):
        Classifier.load(tmp_path / "model.joblib")
    (tmp_path / "model.joblib").write_bytes(b"not a model")
    with pytest.raises(ModelError, match="can't be used"):
        Classifier.load(tmp_path / "model.joblib")


def test_a_model_made_with_another_ready_made_model_is_explained(trained, tmp_path, monkeypatch):
    trained.save(tmp_path / "model.joblib")
    # Our first ready-made model gave 384 numbers for each text.
    monkeypatch.setattr("campusassist.meaning.embed", lambda texts: np.zeros((len(texts), 384)))
    with pytest.raises(ModelError, match="another ready-made model. Run: python train.py"):
        Classifier.load(tmp_path / "model.joblib")


def test_the_final_threshold_is_one_we_tried(trained):
    assert np.isclose(THRESHOLDS, trained.threshold).any()
