"""Tests for the ready-made model that turns a text into its meaning."""

import numpy as np
import pytest

from campusassist import config, meaning
from campusassist.meaning import ModelError, embed


def test_every_text_becomes_1024_numbers():
    numbers = embed(["Can I keep a cat?", "", "我想死", "x" * 5000, "word " * 1000])
    assert numbers.shape == (5, 1024)
    assert np.linalg.norm(numbers, axis=1) == pytest.approx(1)


def test_the_numbers_are_the_same_as_when_we_added_the_model():
    # Another file, or another way to cut the words into pieces, would change these.
    texts = ["The weather is lovely today.", "It's so sunny outside!", "He drove to the stadium."]
    weather, sunny, stadium = embed(texts)
    assert weather @ sunny == pytest.approx(0.803, abs=0.01)
    assert weather @ stadium == pytest.approx(0.462, abs=0.01)
    assert sunny @ stadium == pytest.approx(0.435, abs=0.01)


def test_questions_that_share_no_words_can_mean_the_same():
    cat, pets, fees = embed(["Can I keep a cat in my room?", "Are pets allowed?", "How do I pay my fees?"])
    assert cat @ pets > 0.5 > cat @ fees


def test_capitals_accents_and_spaces_make_no_difference():
    plain, other = embed(["where is the cafe", "  WHERE is\tthe Café\n"])
    assert plain @ other == pytest.approx(1)


def test_missing_files_are_explained(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "ROOT", tmp_path)
    monkeypatch.setattr(config, "SENTENCE_MODEL", tmp_path / "models" / "nothing")
    meaning._load.cache_clear()
    with pytest.raises(ModelError, match="models/nothing/ is missing or damaged.*README.md"):
        embed(["A text that is not in the memory of embed yet"])
