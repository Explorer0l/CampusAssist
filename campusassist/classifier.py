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
    network = MLPClassifier(hidden_layer_sizes=(64,), solver="lbfgs", alpha=0.1, max_iter=2000, random_state=42)
    return make_pipeline(_question_features(), network)


MODELS = {
    "Logistic regression": _logistic_regression,
    "Neural network": _neural_network,
}


def fact_model() -> Pipeline:
    chooser = LogisticRegression(C=30, max_iter=1000, class_weight="balanced")
    return make_pipeline(FunctionTransformer(embed), chooser)


@dataclass(frozen=True)
class Guess:
    name: str
    confidence: float


def _rank(model: Pipeline, question: str) -> list[Guess]:
    probabilities = model.predict_proba([question])[0]
    guesses = [Guess(str(name), float(p)) for name, p in zip(model.classes_, probabilities)]
    return sorted(guesses, key=lambda guess: guess.confidence, reverse=True)


@dataclass
class Classifier:
    model: Pipeline
    model_name: str
    threshold: float
    question_count: int
    questions_fingerprint: str
    is_sample: bool = False
    fact_models: dict[str, Pipeline] = field(default_factory=dict)
    fact_threshold: float = 1.0

    def rank(self, question: str) -> list[Guess]:
        return [guess for guess in _rank(self.model, question) if guess.name != OTHER]

    def rank_facts(self, topic_id: str, question: str) -> list[Guess]:
        model = self.fact_models.get(topic_id)
        return _rank(model, question) if model else []

    def save(self, path: Path) -> None:
        path.parent.mkdir(exist_ok=True)
        joblib.dump(vars(self), path)

    @classmethod
    def load(cls, path: Path) -> "Classifier":
        if not path.exists():
            raise ModelError("There is no trained model yet. Run: python train.py")
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", InconsistentVersionWarning)
                classifier = cls(**joblib.load(path))
            classifier.rank("Hello")
        except ModelError:
            raise
        except Exception as error:
            raise ModelError(
                f"{path.name} can't be used, probably because it was made with other library versions "
                "or another ready-made model. Run: python train.py"
            ) from error
        return classifier
