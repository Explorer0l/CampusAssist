"""The two models we compare, and the trained models that the chatbot uses."""

import warnings
from dataclasses import dataclass, field
from pathlib import Path

import joblib
from sklearn.exceptions import InconsistentVersionWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import FeatureUnion, Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer

from .meaning import ModelError, embed
from .topics import OTHER


def _question_features() -> FeatureUnion:
    """The words of a question, groups of 3 to 5 letters, and its meaning.

    The letters make spelling mistakes do less harm. Without the stop word list, common pairs like
    "how do" and "can I" drown out the topic. The meaning counts double: that way fewer questions about
    other things got an answer in our cross-validation.
    """
    return FeatureUnion(
        [
            ("words", TfidfVectorizer(ngram_range=(1, 2), stop_words="english", sublinear_tf=True)),
            ("letters", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)),
            ("meaning", FunctionTransformer(embed)),
        ],
        transformer_weights={"meaning": 2},
    )


def _logistic_regression() -> Pipeline:
    return make_pipeline(_question_features(), LogisticRegression(C=10, max_iter=1000))


def _neural_network() -> Pipeline:
    # The lbfgs solver suits small data sets like ours better than the default one.
    network = MLPClassifier(hidden_layer_sizes=(64,), solver="lbfgs", alpha=0.1, max_iter=2000, random_state=42)
    return make_pipeline(_question_features(), network)


# These choose the topic. If both score the same, train.py picks the first one because it is simpler.
MODELS = {
    "Logistic regression": _logistic_regression,
    "Neural network": _neural_network,
}


def fact_model() -> Pipeline:
    """Chooses the fact that answers a question. Every topic has a model of its own.

    A fact has only a few practice questions, too few to learn words from, so this looks at the meaning alone.
    """
    chooser = LogisticRegression(C=30, max_iter=1000, class_weight="balanced")
    return make_pipeline(FunctionTransformer(embed), chooser)


@dataclass(frozen=True)
class Guess:
    name: str  # the id of a topic or the label of a fact
    confidence: float  # the model's own estimate, from 0 to 1, that it is the right one


def _rank(model: Pipeline, question: str) -> list[Guess]:
    """Everything that a model can choose, the most likely one first."""
    probabilities = model.predict_proba([question])[0]
    guesses = [Guess(str(name), float(p)) for name, p in zip(model.classes_, probabilities)]
    return sorted(guesses, key=lambda guess: guess.confidence, reverse=True)


@dataclass
class Classifier:
    """The trained models, and how sure they have to be before we rely on them."""

    model: Pipeline  # chooses the topic
    model_name: str
    threshold: float  # the lowest confidence at which we show a topic
    question_count: int
    questions_fingerprint: str
    is_sample: bool = False  # trained on the sample questions instead of ours
    fact_models: dict[str, Pipeline] = field(default_factory=dict)  # one for each topic
    fact_threshold: float = 1.0  # the lowest confidence at which we answer with one fact

    def rank(self, question: str) -> list[Guess]:
        """Our 15 topics, the most likely one first.

        The model also learned what questions outside our topics look like. The more a question looks
        like one of those, the further the confidences of our topics are from adding up to 1.
        """
        return [guess for guess in _rank(self.model, question) if guess.name != OTHER]

    def rank_facts(self, topic_id: str, question: str) -> list[Guess]:
        """The facts of one topic, the best answer first. Empty if no model was trained for the topic."""
        model = self.fact_models.get(topic_id)
        return _rank(model, question) if model else []

    def save(self, path: Path) -> None:
        path.parent.mkdir(exist_ok=True)
        joblib.dump(vars(self), path)

    @classmethod
    def load(cls, path: Path) -> "Classifier":
        """Load a saved model. Only open model files you made yourself: they can run code."""
        if not path.exists():
            raise ModelError("There is no trained model yet. Run: python train.py")
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", InconsistentVersionWarning)
                classifier = cls(**joblib.load(path))
            classifier.rank("Hello")  # finds problems now, and makes the first real question faster
        except ModelError:  # the ready-made model is missing, and training would not help
            raise
        except Exception as error:  # a model that doesn't fit can fail in many ways
            raise ModelError(
                f"{path.name} can't be used, probably because it was made with other library versions "
                "or another ready-made model. Run: python train.py"
            ) from error
        return classifier
