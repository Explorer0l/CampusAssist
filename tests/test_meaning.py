"""Tests for the ready-made model that turns a text into its meaning."""

import numpy as np
import pytest

from campusassist import config, meaning
from campusassist.meaning import ModelError, embed


def test_every_text_becomes_384_numbers():
    numbers = embed(["Can I keep a cat?", "", "我想死", "x" * 5000, "word " * 1000])
    assert numbers.shape == (5, 384)
    assert np.linalg.norm(numbers, axis=1) == pytest.approx(1)


def test_the_numbers_are_those_that_the_makers_of_the_model_publish():
    # From the page of all-MiniLM-L6-v2 on huggingface.co. Our file has rounded weights, so it differs a little.
    texts = ["The weather is lovely today.", "It's so sunny outside!", "He drove to the stadium."]
    weather, sunny, stadium = embed(texts)
    assert weather @ sunny == pytest.approx(0.666, abs=0.03)
    assert weather @ stadium == pytest.approx(0.105, abs=0.03)
    assert sunny @ stadium == pytest.approx(0.141, abs=0.03)


def test_questions_that_share_no_words_can_mean_the_same():
    cat, pets, fees = embed(["Can I keep a cat in my room?", "Are pets allowed?", "How do I pay my fees?"])
    assert cat @ pets > 0.4 > cat @ fees


def test_capitals_accents_and_spaces_make_no_difference():
    plain, other = embed(["where is the cafe", "  WHERE is\tthe Café\n"])
    assert plain @ other == pytest.approx(1)


def test_missing_files_are_explained(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "ROOT", tmp_path)
    monkeypatch.setattr(config, "SENTENCE_MODEL", tmp_path / "models" / "nothing")
    meaning._load.cache_clear()
    with pytest.raises(ModelError, match="models/nothing/ are missing or damaged"):
        embed(["A text that is not in the memory of embed yet"])
