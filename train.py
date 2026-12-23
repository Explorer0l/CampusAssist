"""Compare our two models, set the confidence thresholds and save the better model.

    python train.py            train on data/practice_questions.csv and write to reports/
    python train.py --sample   train on the sample questions, to try the chatbot before ours are ready

The model for the meaning of a text, bge-large-en-v1.5, is ready-made and stays as it is. What we train
here uses its numbers to choose first the topic of a question and then the fact that answers it.
"""

import argparse
import json
import re
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

from campusassist import charts, config
from campusassist.answers import Answer, load_answers
from campusassist.chatbot import FACT_COUNT
from campusassist.classifier import MODELS, Classifier, ModelError, fact_model
from campusassist.csvfiles import DataError
from campusassist.meaning import embed
from campusassist.questions import fingerprint, near_copies, read_questions, split_off_topic, unknown_facts
from campusassist.topics import OFF_TOPIC, OTHER, TOPICS

FOLDS = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
THRESHOLDS = np.linspace(0, 1, 101)


@dataclass
class TopicChoices:
    """How one model did on practice questions that it had not seen."""

    accuracy: np.ndarray  # one score for each fold
    macro_f1: np.ndarray  # one score for each fold
    predicted: np.ndarray  # the topic it chose for each question
    confidence: np.ndarray  # how sure it was about each question
    off_topic_confidence: np.ndarray  # how sure it was about questions that it should turn away


@dataclass
class FactChoices:
    """The facts that our models chose for practice questions that they had not seen."""

    predicted: np.ndarray  # the best fact for each question
    confidence: np.ndarray  # how sure the model was that it is the best
    is_shown: np.ndarray  # whether the right fact is one of those in the reply


def check_enough(table: pd.DataFrame) -> None:
    counts = table["topic"].value_counts()
    short = [topic.name for topic in TOPICS if counts.get(topic.id, 0) < FOLDS.n_splits]
    if short:
        raise DataError(
            f"Every topic needs at least {FOLDS.n_splits} practice questions. Too few for: {', '.join(short)}."
        )
    if counts.get(OFF_TOPIC, 0) < 2:
        raise DataError(f"The threshold is set with off-topic questions. Add some with the topic {OFF_TOPIC}.")


# --- Choosing the topic ---


def choose_topics(model: Pipeline, questions: np.ndarray | list[str]) -> tuple[np.ndarray, np.ndarray]:
    """The most likely of our 15 topics for each question, and how sure the model is."""
    ours = model.classes_ != OTHER
    probabilities = model.predict_proba(questions)[:, ours]
    return model.classes_[ours][probabilities.argmax(axis=1)], probabilities.max(axis=1)


def cross_validate(
    build_model: Callable[[], Pipeline], questions: np.ndarray, topics: np.ndarray, off_topic: list[str]
) -> TopicChoices:
    """Train on four fifths of the questions, test on the rest, and repeat for every fifth."""
    folds = list(FOLDS.split(questions, topics))
    models = Parallel(n_jobs=len(folds), prefer="threads")(  # all at the same time, to save half a minute
        delayed(build_model().fit)(questions[train_rows], topics[train_rows]) for train_rows, _ in folds
    )
    accuracy, macro_f1, off_topic_confidence = [], [], []
    predicted = np.empty(len(questions), dtype=object)
    confidence = np.empty(len(questions))
    for model, (_, test_rows) in zip(models, folds):
        predicted[test_rows], confidence[test_rows] = choose_topics(model, questions[test_rows])
        ours = test_rows[topics[test_rows] != OTHER]
        accuracy.append(accuracy_score(topics[ours], predicted[ours]))
        macro_f1.append(f1_score(topics[ours], predicted[ours], average="macro", zero_division=0))
        off_topic_confidence.extend(choose_topics(model, off_topic)[1])
    return TopicChoices(
        np.array(accuracy), np.array(macro_f1), predicted, confidence, np.array(off_topic_confidence)
    )


def threshold_shares(
    is_correct: np.ndarray, confidence: np.ndarray, off_topic_confidence: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """For every threshold: how many topic questions we answer correctly, and how many others we turn away."""
    answered_correctly = np.array([np.mean(is_correct & (confidence >= t)) for t in THRESHOLDS])
    turned_away = np.array([np.mean(off_topic_confidence < t) for t in THRESHOLDS])
    return answered_correctly, turned_away


def choose_threshold(answered_correctly: np.ndarray, turned_away: np.ndarray) -> int:
    """Return the position of the best threshold. Both jobs count equally."""
    score = (answered_correctly + turned_away) / 2
    best = np.flatnonzero(np.isclose(score, score.max()))
    return int(best[len(best) // 2])


# --- Choosing the fact ---


def fit_fact_models(table: pd.DataFrame, answers: dict[str, Answer]) -> dict[str, Pipeline]:
    """Train a model for each topic that has practice questions with a fact."""
    models = {}
    for topic_id, answer in answers.items():
        rows = table[(table["topic"] == topic_id) & (table["fact"] != "")]
        if rows.empty:
            continue
        examples = list(zip(rows["question"], rows["fact"]))
        # Every fact is an example of itself, so that we can also choose those without practice questions.
        for fact in answer.all_facts:
            sentences = re.split(r"(?<=[.?!]) (?=[A-Z])", fact.text)
            examples += [(text, fact.label) for text in (fact.label, *sentences)]
        texts, labels = zip(*examples)
        models[topic_id] = fact_model().fit(texts, labels)
    return models


def cross_validate_facts(table: pd.DataFrame, answers: dict[str, Answer], predicted: np.ndarray) -> FactChoices:
    """Choose a fact for every question, from the topic that the topic model chose for it."""
    questions, topics, facts = (table[column].to_numpy(object) for column in ("question", "topic", "fact"))
    choices = FactChoices(
        np.full(len(table), "", dtype=object), np.zeros(len(table)), np.zeros(len(table), dtype=bool)
    )
    for train_rows, test_rows in FOLDS.split(questions, topics):
        for topic_id, model in fit_fact_models(table.iloc[train_rows], answers).items():
            rows = test_rows[predicted[test_rows] == topic_id]
            if not len(rows):
                continue
            probabilities = model.predict_proba(questions[rows])
            best_first = probabilities.argsort(axis=1)[:, ::-1]
            shown = model.classes_[best_first[:, :FACT_COUNT]]
            choices.predicted[rows] = shown[:, 0]
            choices.confidence[rows] = probabilities.max(axis=1)
            choices.is_shown[rows] = (shown == facts[rows, None]).any(axis=1)
    return choices


def choose_fact_threshold(confidence: np.ndarray, is_correct: np.ndarray) -> float:
    """The lowest threshold at which as many direct answers are right as our target asks for."""
    for threshold in THRESHOLDS:
        answered = confidence >= threshold
        if answered.any() and is_correct[answered].mean() >= config.TARGET_ACCURACY:
            return round(float(threshold), 2)
    return 1.0


# --- All steps together ---


def train(table: pd.DataFrame, answers: dict[str, Answer], is_sample: bool, reports: Path | None) -> Classifier:
    """Do every step of figure 2 in our plan, up to the saved model."""
    check_enough(table)
    questions_fingerprint = fingerprint(table)
    renamed = unknown_facts(table, answers)
    if renamed.any():
        print(f"WARNING: {renamed.sum()} questions name a fact that we don't have. To see them, run: python check_data.py")
        table = table.assign(fact=table["fact"].mask(renamed, ""))

    practice = table[table["topic"] != OFF_TOPIC]
    questions, topics, facts = (practice[column].to_numpy(object) for column in ("question", "topic", "fact"))
    is_ours = topics != OTHER
    off_topic, _ = split_off_topic(table)
    print(
        f"{is_ours.sum()} practice questions about our topics and {(~is_ours).sum()} about other things, "
        f"and {len(off_topic)} off-topic ones to set the threshold"
    )
    if copies := near_copies(list(questions)):
        print(
            f"WARNING: {len(copies)} groups of questions are almost the same, so these scores are too good. "
            "To see them, run: python check_data.py"
        )
    print("The ready-made model reads them first. This takes a moment.", flush=True)
    embed(table["question"])  # all at once, and then the numbers are in memory for every step below

    print(f"\n{FOLDS.n_splits}-fold cross-validation    accuracy         macro-F1")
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
    is_correct = best.predicted == topics
    answered_correctly, turned_away = threshold_shares(
        is_correct[is_ours], best.confidence[is_ours], best.off_topic_confidence
    )
    position = choose_threshold(answered_correctly, turned_away)
    threshold = round(float(THRESHOLDS[position]), 2)
    is_answered = is_ours & (best.confidence >= threshold)
    answered_wrongly = np.mean((is_answered & ~is_correct)[is_ours])
    print(f"\nBetter model: {best_name}")
    print(
        f"Threshold for the topic: {threshold:.2f}. It answers {answered_correctly[position]:.0%} of our topic "
        f"questions correctly and {answered_wrongly:.0%} wrongly, and turns away {turned_away[position]:.0%} "
        "of the off-topic ones."
    )

    chosen = cross_validate_facts(practice, answers, best.predicted)
    is_right_fact = is_correct & (chosen.predicted == facts) & (facts != "")
    fact_threshold = choose_fact_threshold(chosen.confidence[is_answered], is_right_fact[is_answered])
    is_direct = is_answered & (chosen.confidence >= fact_threshold)
    has_fact = is_correct & (facts != "")  # we can only choose the right fact if the topic is right
    fact_scores = {}
    if has_fact.any():
        fact_scores = {
            "facts": sum(len(answer.all_facts) for answer in answers.values()),
            "correct_if_topic_is_correct": round(is_right_fact[has_fact].mean(), 3),
            f"in_best_{FACT_COUNT}_if_topic_is_correct": round(chosen.is_shown[has_fact].mean(), 3),
            "threshold": fact_threshold,
            "topic_questions_with_a_direct_answer": round(is_direct[is_ours].mean(), 3),
            "correct_direct_answers": round(is_right_fact[is_direct].mean(), 3) if is_direct.any() else None,
        }
        print(
            f"Threshold for the fact: {fact_threshold:.2f}. {is_direct[is_ours].mean():.0%} of our topic questions "
            f"get one fact as a direct answer, and {is_right_fact[is_direct].mean():.0%} of these are right."
        )

    if reports:
        summary = {
            "practice_questions": int(is_ours.sum()),
            "questions_about_other_things": int((~is_ours).sum()),
            "off_topic_questions_for_threshold": len(off_topic),
            "models": scores,
            "better_model": best_name,
            "threshold": threshold,
            "answered_correctly_at_threshold": round(answered_correctly[position], 3),
            "answered_wrongly_at_threshold": round(answered_wrongly, 3),
            "off_topic_turned_away_at_threshold": round(turned_away[position], 3),
            "facts": fact_scores,
        }
        (reports / "cross_validation.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        charts.compare_models(scores, reports / "model_comparison.png")
        charts.threshold_curve(THRESHOLDS, answered_correctly, turned_away, threshold, reports / "threshold.png")
        # The first rows of both lists are worth a look: the model was sure, so we may be wrong ourselves.
        choices = practice.assign(model_chose=best.predicted, confidence=best.confidence.round(2))
        save_mistakes(choices[is_ours & ~is_correct], reports / "cross_validation_mistakes.csv")
        choices = practice.assign(model_chose=chosen.predicted, confidence=chosen.confidence.round(2))
        save_mistakes(choices[has_fact & ~is_right_fact], reports / "cross_validation_fact_mistakes.csv")
        print(f"Scores, charts and mistakes are in {reports.name}/")

    model = MODELS[best_name]().fit(questions, topics)
    return Classifier(
        model,
        best_name,
        threshold,
        len(questions),
        questions_fingerprint,
        is_sample,
        fit_fact_models(practice, answers),
        fact_threshold,
    )


def save_mistakes(rows: pd.DataFrame, path: Path) -> None:
    rows.sort_values("confidence", ascending=False).to_csv(path, index=False, encoding="utf-8-sig")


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
        answers = load_answers(config.ANSWERS, config.DETAILS)
        classifier = train(table, answers, use_sample, reports=None if use_sample else config.REPORTS)
    except DataError as error:
        sys.exit(f"{error}\nTo see everything that is missing, run: python check_data.py")
    except ModelError as error:
        sys.exit(str(error))
    classifier.save(config.MODEL)
    print(f"\nSaved the model, trained on all {classifier.question_count} questions. Start the chatbot: python app.py")
    if use_sample:
        print("These are sample questions, so nothing was written to reports/. Don't use these scores in the report.")


if __name__ == "__main__":
    main()
