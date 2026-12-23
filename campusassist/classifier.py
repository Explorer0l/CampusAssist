"""The two models we compare, and the trained classifier that the chatbot uses."""

import warnings
from dataclasses import dataclass
from pathlib import Path

import joblib
from sklearn.exceptions import InconsistentVersionWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import FeatureUnion, Pipeline, make_pipeline


def _text_features() -> FeatureUnion:
    """TF-IDF on whole words and on groups of 3 to 5 letters, so spelling mistakes do less harm.

    Without the stop word list, common pairs like "how do" and "can I" drown out the topic.
    """
    return FeatureUnion(
        [
            ("words", TfidfVectorizer(ngram_range=(1, 2), stop_words="english", sublinear_tf=True)),
            ("letters", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)),
        ]
    )


def _logistic_regression() -> Pipeline:
    return make_pipeline(_text_features(), LogisticRegression(C=10, max_iter=1000))


def _neural_network() -> Pipeline:
    # The lbfgs solver suits small data sets like ours better than the default one.
    network = MLPClassifier(hidden_layer_sizes=(64,), solver="lbfgs", alpha=0.1, max_iter=1000, random_state=42)
    return make_pipeline(_text_features(), network)


# If both score the same, train.py picks the first one because it is simpler.
MODELS = {
    "Logistic regression": _logistic_regression,
    "Neural network": _neural_network,
}


class ModelError(Exception):
    """There is no model that we can use. The message says how to get one."""


@dataclass(frozen=True)
class Guess:
    topic_id: str
    confidence: float  # the model's own estimate, from 0 to 1, that the topic is right


@dataclass
class TopicClassifier:
    """A trained model together with the confidence threshold that was set for it."""

    model: Pipeline
    model_name: str
    threshold: float  # the lowest confidence at which we show an answer
    question_count: int
    questions_fingerprint: str
    is_sample: bool = False  # trained on the sample questions instead of ours

    def rank(self, question: str) -> list[Guess]:
        """All topics, the most likely one first."""
        probabilities = self.model.predict_proba([question])[0]
        guesses = [Guess(str(topic), float(p)) for topic, p in zip(self.model.classes_, probabilities)]
        return sorted(guesses, key=lambda guess: guess.confidence, reverse=True)

    def save(self, path: Path) -> None:
        path.parent.mkdir(exist_ok=True)
        joblib.dump(vars(self), path)

    @classmethod
    def load(cls, path: Path) -> "TopicClassifier":
        """Load a saved model. Only open model files you made yourself: they can run code."""
        if not path.exists():
            raise ModelError("There is no trained model yet. Run: python train.py")
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", InconsistentVersionWarning)
                return cls(**joblib.load(path))
        except Exception as error:  # a model from other library versions can fail in many ways
            raise ModelError(
                f"{path.name} can't be loaded, probably because it was saved with other library versions. "
                "Run: python train.py"
            ) from error
