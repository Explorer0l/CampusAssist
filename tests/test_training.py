"""Tests that train real models on the sample questions. They take a few seconds."""

import json

import numpy as np
import pytest

from campusassist import config
from campusassist.chatbot import Chatbot
from campusassist.classifier import ModelError, TopicClassifier
from campusassist.csvfiles import DataError
from campusassist.questions import read_questions, split_off_topic
from evaluate import final_test
from train import THRESHOLDS, choose_threshold, train


@pytest.fixture(scope="module")
def sample():
    table, problems = read_questions(config.SAMPLE_QUESTIONS)
    assert problems == []
    return table


@pytest.fixture(scope="module")
def reports(tmp_path_factory):
    return tmp_path_factory.mktemp("reports")


@pytest.fixture(scope="module")
def trained(sample, reports):
    return train(sample, is_sample=True, reports=reports)


def test_training_writes_the_scores_and_charts(trained, reports):
    scores = json.loads((reports / "cross_validation.json").read_text(encoding="utf-8"))
    assert set(scores["models"]) == {"Logistic regression", "Neural network"}
    assert scores["better_model"] == trained.model_name
    # Guessing would be right 1 time in 15. The sample is far too small to reach our target.
    assert all(model["accuracy"] > 0.4 for model in scores["models"].values())
    for name in ("model_comparison.png", "threshold.png", "cross_validation_mistakes.csv"):
        assert (reports / name).stat().st_size > 0


def test_a_saved_model_gives_the_same_guesses(trained, tmp_path):
    trained.save(tmp_path / "model.joblib")
    loaded = TopicClassifier.load(tmp_path / "model.joblib")
    question = "How do I renew my student pass?"
    assert loaded.threshold == trained.threshold
    assert loaded.rank(question) == trained.rank(question)


def test_guesses_are_sorted_and_add_up_to_one(trained):
    guesses = trained.rank("When does the library open?")
    confidences = [guess.confidence for guess in guesses]
    assert guesses[0].topic_id == "library"
    assert len(guesses) == 15
    assert confidences == sorted(confidences, reverse=True)
    assert sum(confidences) == pytest.approx(1)


def test_spelling_mistakes_do_little_harm(trained):
    assert trained.rank("how do i pay my tution feees")[0].topic_id == "fees"
    assert trained.rank("shcolarship aplication")[0].topic_id == "scholarships"


def test_nonsense_goes_to_the_fallback(trained):
    assert trained.rank("qwzx vbnk")[0].confidence < trained.threshold


def test_the_final_test_writes_its_scores(trained, sample, answers, contacts, reports):
    _, off_topic = split_off_topic(sample)
    # The model has seen these questions, so it must get nearly all of them right.
    summary = final_test(Chatbot(trained, answers, contacts), sample, off_topic, reports)
    assert summary["student_questions"] == 120
    assert summary["accuracy"] > 0.95
    assert summary["off_topic_questions"] == 8 + 16
    shares = summary["answered_correctly"] + summary["answered_wrongly"] + summary["sent_to_fallback"]
    assert shares == pytest.approx(1, abs=0.002)
    assert summary["reply_ms_slowest"] < config.TARGET_REPLY_SECONDS * 1000
    for name in ("final_test.json", "final_test_topics.png", "final_test_confusion.png", "final_test_mistakes.csv"):
        assert (reports / name).stat().st_size > 0


def test_the_threshold_balances_both_jobs():
    # Answers stay correct up to 0.60, and off-topic questions are turned away from 0.40 on.
    position = choose_threshold((THRESHOLDS <= 0.6).astype(float), (THRESHOLDS >= 0.4).astype(float))
    assert THRESHOLDS[position] == pytest.approx(0.5)


def test_training_needs_enough_questions(sample):
    with pytest.raises(DataError, match="Too few for: Fees"):
        train(sample[sample["topic"] != "fees"], is_sample=True, reports=None)
    with pytest.raises(DataError, match="off_topic"):
        train(sample[sample["topic"] != "off_topic"], is_sample=True, reports=None)


def test_a_missing_or_broken_model_is_explained(tmp_path):
    with pytest.raises(ModelError, match="python train.py"):
        TopicClassifier.load(tmp_path / "model.joblib")
    (tmp_path / "model.joblib").write_bytes(b"not a model")
    with pytest.raises(ModelError, match="can't be loaded"):
        TopicClassifier.load(tmp_path / "model.joblib")


def test_the_final_threshold_is_one_we_tried(trained):
    assert np.isclose(THRESHOLDS, trained.threshold).any()
