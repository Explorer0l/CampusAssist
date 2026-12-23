"""Turns a text into numbers that stand for its meaning, with the ready-made model all-MiniLM-L6-v2.

This small neural network has already learned English from a billion pairs of sentences. Texts that mean
nearly the same get similar numbers, even if they share no words, like "Can I keep a cat?" and "Are pets
allowed?". It runs on our own laptop without the internet, and it can't write any text itself.
"""

import json
import unicodedata
from functools import lru_cache

import numpy as np
import onnxruntime

from . import config

MAX_PIECES = 128  # the model reads the beginning of a longer text


class ModelError(Exception):
    """There is no model that we can use. The message says how to get one."""


@lru_cache(maxsize=1)
def _load() -> tuple[onnxruntime.InferenceSession, dict[str, int]]:
    """The network and its vocabulary: about 30,000 words and parts of words, each with a number."""
    folder = config.SENTENCE_MODEL
    try:
        vocabulary = json.loads((folder / "tokenizer.json").read_text(encoding="utf-8"))["model"]["vocab"]
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = 1  # fast enough for one question, and train.py uses the other cores
        network = onnxruntime.InferenceSession(
            str(folder / "model_quint8_avx2.onnx"), options, providers=["CPUExecutionProvider"]
        )
    except Exception as error:  # a missing or damaged file can fail in many ways
        raise ModelError(
            f"The files in {folder.relative_to(config.ROOT).as_posix()}/ are missing or damaged. "
            "Get them again from our Git repository."
        ) from error
    return network, vocabulary


def _stands_alone(char: str) -> bool:
    """Punctuation marks and Chinese characters count as words of their own."""
    return unicodedata.category(char).startswith("P") or char in "$+<=>^`|~" or "\u4e00" <= char <= "\u9fff"


def _words(text: str) -> list[str]:
    """Lower-case words without accents, as the model learned them."""
    letters = unicodedata.normalize("NFD", text.lower())
    kept = [char for char in letters if char.isspace() or unicodedata.category(char) not in ("Mn", "Cc", "Cf")]
    return "".join(f" {char} " if _stands_alone(char) else char for char in kept).split()


def _pieces(word: str, vocabulary: dict[str, int]) -> list[int]:
    """Cut a word that the model doesn't know into the longest parts that it does know."""
    pieces = []
    start = 0
    while start < len(word):
        prefix = "##" if start else ""
        for end in range(len(word), start, -1):
            if (piece := prefix + word[start:end]) in vocabulary:
                break
        else:
            return [vocabulary["[UNK]"]]
        pieces.append(vocabulary[piece])
        start = end
    return pieces


@lru_cache(maxsize=5000)  # only in memory: training needs the same questions many times
def _numbers(text: str) -> np.ndarray:
    network, vocabulary = _load()
    pieces = [piece for word in _words(text) for piece in _pieces(word, vocabulary)]
    pieces = [vocabulary["[CLS]"], *pieces[: MAX_PIECES - 2], vocabulary["[SEP]"]]
    ids = np.array([pieces], dtype=np.int64)
    inputs = {"input_ids": ids, "attention_mask": np.ones_like(ids), "token_type_ids": np.zeros_like(ids)}
    [states] = network.run(["last_hidden_state"], inputs)
    average = states[0].mean(axis=0)
    return average / np.linalg.norm(average)


def embed(texts) -> np.ndarray:
    """One row of 384 numbers for each text. The product of two rows says how similar the texts are."""
    return np.array([_numbers(text) for text in texts])
