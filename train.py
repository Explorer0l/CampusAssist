"""Compare our two models, set the confidence threshold and save the better model.

    python train.py            train on data/practice_questions.csv and write to reports/
    python train.py --sample   train on the sample questions, to try the chatbot before ours are ready
"""

import argparse
import json
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

from campusassist import charts, config
from campusassist.classifier import MODELS, TopicClassifier
from campusassist.csvfiles import DataError
from campusassist.questions import fingerprint, near_copies, read_questions, split_off_topic
from campusassist.topics import OFF_TOPIC, TOPICS

FOLDS = 5
THRESHOLDS = np.linspace(0, 1, 101)


@dataclass
class CrossValidation:
    """How one model did on practice questions that it had not seen."""

    accuracy: np.ndarray  # one score for each fold
    macro_f1: np.ndarray  # one score for each fold
    predicted: np.ndarray  # the topic it chose for each question
    confidence: np.ndarray  # how sure it was about each question
    off_topic_confidence: np.ndarray  # how sure it was about questions that it should turn away


def check_enough(table: pd.DataFrame) -> None:
    counts = table["topic"].value_counts()
    short = [topic.name for topic in TOPICS if counts.get(topic.id, 0) < FOLDS]
    if short:
        raise DataError(f"Every topic needs at least {FOLDS} practice questions. Too few for: {', '.join(short)}.")
    if counts.get(OFF_TOPIC, 0) < 2:
        raise DataError(f"The threshold is set with off-topic questions. Add some with the topic {OFF_TOPIC}.")


def cross_validate(
    build_model: Callable[[], Pipeline], questions: np.ndarray, topics: np.ndarray, off_topic: list[str]
) -> CrossValidation:
    """Train on four fifths of the questions, test on the rest, and repeat for every fifth."""
    accuracy, macro_f1, off_topic_confidence = [], [], []
    predicted = np.empty(len(questions), dtype=object)
    confidence = np.empty(len(questions))
    folds = StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=42)
    for train_rows, test_rows in folds.split(questions, topics):
        model = build_model().fit(questions[train_rows], topics[train_rows])
        probabilities = model.predict_proba(questions[test_rows])
        predicted[test_rows] = model.classes_[probabilities.argmax(axis=1)]
        confidence[test_rows] = probabilities.max(axis=1)
        accuracy.append(accuracy_score(topics[test_rows], predicted[test_rows]))
        macro_f1.append(f1_score(topics[test_rows], predicted[test_rows], average="macro", zero_division=0))
        off_topic_confidence.extend(model.predict_proba(off_topic).max(axis=1))
    return CrossValidation(
        np.array(accuracy), np.array(macro_f1), predicted, confidence, np.array(off_topic_confidence)
    )


def threshold_shares(result: CrossValidation, topics: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For every threshold: how many topic questions we answer correctly, and how many others we turn away."""
    correct = result.predicted == topics
    answered_correctly = np.array([np.mean(correct & (result.confidence >= t)) for t in THRESHOLDS])
    turned_away = np.array([np.mean(result.off_topic_confidence < t) for t in THRESHOLDS])
    return answered_correctly, turned_away


def choose_threshold(answered_correctly: np.ndarray, turned_away: np.ndarray) -> int:
    """Return the position of the best threshold. Both jobs count equally."""
    score = (answered_correctly + turned_away) / 2
    best = np.flatnonzero(np.isclose(score, score.max()))
    return int(best[len(best) // 2])


def train(table: pd.DataFrame, is_sample: bool, reports: Path | None) -> TopicClassifier:
    """Do every step of figure 2 in our plan, up to the saved model."""
    check_enough(table)
    ours = table[table["topic"] != OFF_TOPIC]
    questions, topics = ours["question"].to_numpy(object), ours["topic"].to_numpy(object)
    off_topic, _ = split_off_topic(table)
    print(f"{len(questions)} practice questions, and {len(off_topic)} off-topic ones to set the threshold")
    if copies := near_copies(list(questions)):
        print(
            f"WARNING: {len(copies)} groups of questions are almost the same, so these scores are too good. "
            "To see them, run: python check_data.py"
        )

    print(f"\n{FOLDS}-fold cross-validation    accuracy         macro-F1")
    results, scores = {}, {}
    for name, build_model in MODELS.items():
        result = results[name] = cross_validate(build_model, questions, topics, off_topic)
        score = scores[name] = {
            "accuracy": round(result.accuracy.mean(), 3),
            "accuracy_spread": round(result.accuracy.std(), 3),
            "macro_f1": round(result.macro_f1.mean(), 3),
            "macro_f1_spread": round(result.macro_f1.std(), 3),
        }
        accuracy = f"{score['accuracy']:.1%} +/- {score['accuracy_spread']:.1%}"
        print(f"  {name:25}{accuracy:17}{score['macro_f1']:.1%} +/- {score['macro_f1_spread']:.1%}")

    best_name = max(scores, key=lambda name: scores[name]["accuracy"])
    best = results[best_name]
    answered_correctly, turned_away = threshold_shares(best, topics)
    position = choose_threshold(answered_correctly, turned_away)
    threshold = round(float(THRESHOLDS[position]), 2)
    print(f"\nBetter model: {best_name}")
    print(
        f"Threshold: {threshold:.2f}. It answers {answered_correctly[position]:.0%} of our topic questions "
        f"correctly and turns away {turned_away[position]:.0%} of the off-topic ones."
    )

    if reports:
        summary = {
            "practice_questions": len(questions),
            "off_topic_questions_for_threshold": len(off_topic),
            "models": scores,
            "better_model": best_name,
            "threshold": threshold,
            "answered_correctly_at_threshold": round(answered_correctly[position], 3),
            "off_topic_turned_away_at_threshold": round(turned_away[position], 3),
        }
        (reports / "cross_validation.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        charts.compare_models(scores, reports / "model_comparison.png")
        charts.threshold_curve(THRESHOLDS, answered_correctly, turned_away, threshold, reports / "threshold.png")
        mistakes = ours.assign(model_chose=best.predicted, confidence=best.confidence.round(2))
        mistakes = mistakes[best.predicted != topics].sort_values("confidence", ascending=False)
        # The first rows are worth a look: the model was sure, so our own topic may be wrong.
        mistakes.to_csv(reports / "cross_validation_mistakes.csv", index=False, encoding="utf-8-sig")
        print(f"Scores, charts and {len(mistakes)} mistakes are in {reports.name}/")

    model = MODELS[best_name]().fit(questions, topics)
    return TopicClassifier(model, best_name, threshold, len(questions), fingerprint(table), is_sample)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare our two models and save the better one.")
    parser.add_argument("--sample", action="store_true", help="train on tests/sample_questions.csv instead of ours")
    use_sample = parser.parse_args().sample
    path = config.SAMPLE_QUESTIONS if use_sample else config.PRACTICE_QUESTIONS
    try:
        table, problems = read_questions(path)
        if problems:
            print(f"Skipped {len(problems)} rows of {path.name} that need fixing:")
            print("\n".join(f"  {problem}" for problem in problems) + "\n")
        classifier = train(table, use_sample, reports=None if use_sample else config.REPORTS)
    except DataError as error:
        sys.exit(f"{error}\nTo see everything that is missing, run: python check_data.py")
    classifier.save(config.MODEL)
    print(f"\nSaved the model, trained on all {classifier.question_count} questions. Start the chatbot: python app.py")
    if use_sample:
        print("These are sample questions, so nothing was written to reports/. Don't use these scores in the report.")


if __name__ == "__main__":
    main()
