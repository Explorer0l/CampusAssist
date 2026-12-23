import json
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

import numpy as np
import onnxruntime

from . import config

MAX_PIECES = 128
TEXTS_AT_ONCE = 8


class ModelError(Exception):
    pass


@lru_cache(maxsize=1)
def _load() -> tuple[onnxruntime.InferenceSession, dict[str, int]]:
    folder = config.SENTENCE_MODEL
    try:
        vocabulary = json.loads((folder / "tokenizer.json").read_text(encoding="utf-8"))["model"]["vocab"]
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = 1
        network = onnxruntime.InferenceSession(
            str(folder / "model_quantized.onnx"), options, providers=["CPUExecutionProvider"]
        )
    except Exception as error:
        raise ModelError(
            f"The ready-made model in {folder.relative_to(config.ROOT).as_posix()}/ is missing or damaged. "
            "It is too big for our Git repository, and the README.md there says where to get it."
        ) from error
    return network, vocabulary


def _stands_alone(char: str) -> bool:
    return unicodedata.category(char).startswith("P") or char in "$+<=>^`|~" or "\u4e00" <= char <= "\u9fff"


def _words(text: str) -> list[str]:
    letters = unicodedata.normalize("NFD", text.lower())
    kept = [char for char in letters if char.isspace() or unicodedata.category(char) not in ("Mn", "Cc", "Cf")]
    return "".join(f" {char} " if _stands_alone(char) else char for char in kept).split()


def _pieces(word: str, vocabulary: dict[str, int]) -> list[int]:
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


@lru_cache(maxsize=5000)
def _numbers(text: str) -> np.ndarray:
    network, vocabulary = _load()
    pieces = [piece for word in _words(text) for piece in _pieces(word, vocabulary)]
    pieces = [vocabulary["[CLS]"], *pieces[: MAX_PIECES - 2], vocabulary["[SEP]"]]
    ids = np.array([pieces], dtype=np.int64)
    inputs = {"input_ids": ids, "attention_mask": np.ones_like(ids), "token_type_ids": np.zeros_like(ids)}
    [states] = network.run(["last_hidden_state"], inputs)
    whole_text = states[0][0]
    return whole_text / np.linalg.norm(whole_text)


def embed(texts) -> np.ndarray:
    _load()
    with ThreadPoolExecutor(TEXTS_AT_ONCE) as pool:
        return np.array(list(pool.map(_numbers, texts)))
