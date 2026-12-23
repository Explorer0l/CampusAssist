"""The final test, on questions from students outside our group.

    python evaluate.py

Run it once, when the model is final. If we changed the model after seeing these results and
tested again, the scores would no longer show how it does on questions it has never seen.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from campusassist import charts, config
from campusassist.answers import Answer, load_answers, load_contacts
from campusassist.chatbot import SUGGESTION_COUNT, Chatbot
from campusassist.classifier import Classifier, Guess, ModelError
from campusassist.csvfiles import DataError
from campusassist.questions import fact_problems, fingerprint, read_questions, split_off_topic
from campusassist.topics import OFF_TOPIC, OTHER, TOPICS


def read_student_questions(path: Path, answers: dict[str, Answer]) -> pd.DataFrame:
    # Two students may ask the same thing, so copies are fine here.
    table, problems = read_questions(path, skip_copies=False)
    # A typing mistake in the name of a fact would make a right answer count as wrong.
    problems += fact_problems(table, answers)
    if problems:
        raise DataError(f"Fix these rows of {path.name} first:\n  " + "\n  ".join(problems))
    if table.empty:
        raise DataError(f"{path.name} has no questions yet.")
    return table


def final_test(chatbot: Chatbot, student: pd.DataFrame, off_topic: list[str], reports: Path) -> dict:
    """Test the classifier and the threshold, and save the scores and charts."""
    classifier = chatbot.classifier
    # A tester may have asked about something outside our topics. That is one more off-topic question.
    is_off_topic = student["topic"].isin([OFF_TOPIC, OTHER])
    off_topic = off_topic + student.loc[is_off_topic, "question"].tolist()
    student = student[~is_off_topic]
    correct_topic = student["topic"].to_numpy(object)

    rankings = [classifier.rank(question) for question in student["question"]]
    chosen = np.array([guesses[0].name for guesses in rankings], dtype=object)
    confidence = np.array([guesses[0].confidence for guesses in rankings])
    in_first_three = [
        topic in [guess.name for guess in guesses[:SUGGESTION_COUNT]]
        for topic, guesses in zip(correct_topic, rankings)
    ]
    is_correct = chosen == correct_topic
    is_answered = confidence >= classifier.threshold
    turned_away = [classifier.rank(question)[0].confidence < classifier.threshold for question in off_topic]

    # The column with the fact that answers a question may stay empty. Then we can't score the direct answers.
    correct_fact = student["fact"].to_numpy(object)
    has_fact = correct_fact != ""
    facts = [
        (classifier.rank_facts(topic, question) or [Guess("", 0)])[0]
        for topic, question in zip(chosen, student["question"])
    ]
    is_direct = is_answered & np.array([fact.confidence >= classifier.fact_threshold for fact in facts])
    is_correct_fact = is_correct & (np.array([fact.name for fact in facts], dtype=object) == correct_fact)

    reply_ms = []
    for question in [*student["question"], *off_topic]:
        started = time.perf_counter()
        chatbot.ask(question)
        reply_ms.append((time.perf_counter() - started) * 1000)

    summary = {
        "model": classifier.model_name,
        "threshold": classifier.threshold,
        "student_questions": len(student),
        "accuracy": round(accuracy_score(correct_topic, chosen), 3),
        "macro_f1": round(f1_score(correct_topic, chosen, average="macro", zero_division=0), 3),
        "correct_topic_in_first_three": round(float(np.mean(in_first_three)), 3),
        "answered_correctly": round(float(np.mean(is_answered & is_correct)), 3),
        "answered_wrongly": round(float(np.mean(is_answered & ~is_correct)), 3),
        "sent_to_fallback": round(float(np.mean(~is_answered)), 3),
        "questions_with_a_fact": int(has_fact.sum()),
        "direct_answers": int((has_fact & is_direct).sum()),
        "correct_direct_answers": int((has_fact & is_direct & is_correct_fact).sum()),
        "off_topic_questions": len(off_topic),
        "off_topic_turned_away": round(float(np.mean(turned_away)), 3),
        "reply_ms_median": round(float(np.median(reply_ms)), 1),
        "reply_ms_slowest": round(max(reply_ms), 1),
    }
    (reports / "final_test.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    tested = [topic for topic in TOPICS if topic.id in correct_topic]
    charts.topic_scores(
        {topic.name: float(is_correct[correct_topic == topic.id].mean()) for topic in tested},
        reports / "final_test_topics.png",
    )
    charts.confusion(
        confusion_matrix(correct_topic, chosen, labels=[topic.id for topic in TOPICS]),
        [topic.name for topic in TOPICS],
        reports / "final_test_confusion.png",
    )
    mistakes = student.assign(model_chose=chosen, confidence=confidence.round(2), was_answered=is_answered)
    mistakes[~is_correct].drop(columns="author").to_csv(
        reports / "final_test_mistakes.csv", index=False, encoding="utf-8-sig"
    )
    return summary


def main() -> None:
    finished = config.REPORTS / "final_test.json"
    if finished.exists():
        sys.exit(
            f"The final test has already been run, and our plan is to run it once. The results are in {finished}.\n"
            "If that was only a trial, delete the file and run this again."
        )
    try:
        classifier = Classifier.load(config.MODEL)
        practice, _ = read_questions(config.PRACTICE_QUESTIONS)
        if classifier.questions_fingerprint != fingerprint(practice):
            raise ModelError("The model was not trained on the current practice questions. Run: python train.py")
        answers = load_answers(config.ANSWERS, config.DETAILS)
        chatbot = Chatbot(classifier, answers, load_contacts(config.CONTACTS))
        student = read_student_questions(config.STUDENT_QUESTIONS, answers)
        _, off_topic = split_off_topic(practice)
        summary = final_test(chatbot, student, off_topic, config.REPORTS)
    except (DataError, ModelError) as error:
        sys.exit(str(error))

    reached = "reached" if summary["accuracy"] >= config.TARGET_ACCURACY else "not reached"
    print(f"{summary['student_questions']} student questions, {summary['model']}")
    print(f"  Correct topic               {summary['accuracy']:.1%}  (target {config.TARGET_ACCURACY:.0%}: {reached})")
    print(f"  Macro-F1                    {summary['macro_f1']:.1%}")
    print(f"  Correct topic in first 3    {summary['correct_topic_in_first_three']:.1%}")
    print(f"With the threshold of {summary['threshold']:.2f}")
    print(f"  Answered correctly          {summary['answered_correctly']:.1%}")
    print(f"  Answered wrongly            {summary['answered_wrongly']:.1%}")
    print(f"  Sent to the fallback        {summary['sent_to_fallback']:.1%}")
    if direct := summary["direct_answers"]:
        print(f"  Answered with one fact      {direct / summary['questions_with_a_fact']:.1%}")
        print(f"  Of these, the right fact    {summary['correct_direct_answers'] / direct:.1%}")
    print(f"  Off-topic turned away       {summary['off_topic_turned_away']:.1%} of {summary['off_topic_questions']}")
    print(f"Reply time without the browser: {summary['reply_ms_median']} ms, slowest {summary['reply_ms_slowest']} ms")
    print("Scores, charts and mistakes are in reports/")


if __name__ == "__main__":
    main()
