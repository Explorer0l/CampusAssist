"""Show what is still missing or wrong in our data files.

    python check_data.py
"""

import sys

from campusassist import config
from campusassist.answers import load_answers, load_contacts
from campusassist.csvfiles import DataError, read_table
from campusassist.questions import fact_problems, near_copies, read_questions
from campusassist.topics import OFF_TOPIC, OTHER, TOPICS, find_label

# The fewest that we need: five people, each with 5 questions for every topic and 12 off-topic ones
QUESTIONS_PER_TOPIC = 25
OFF_TOPIC_QUESTIONS = 60
STUDENT_QUESTIONS = 150


def check_practice_questions() -> None:
    table, problems = read_questions(config.PRACTICE_QUESTIONS)
    planned = {topic.id: QUESTIONS_PER_TOPIC for topic in TOPICS} | {OFF_TOPIC: OFF_TOPIC_QUESTIONS}
    print(f"{len(table)} questions are usable")
    counts = table["topic"].value_counts()
    short = [f"{topic} {counts.get(topic, 0)}/{goal}" for topic, goal in planned.items() if counts.get(topic, 0) < goal]
    if short and len(table):
        print("  Not enough yet: " + ", ".join(short))
    if len(table):
        authors = table["author"].replace("", "no author").value_counts()
        print("  By author: " + ", ".join(f"{author} {count}" for author, count in authors.items()))
    for problem in problems:
        print(f"  Fix {problem}")
    for group in near_copies(table["question"].tolist()):
        print("  Almost the same, keep one: " + " | ".join(group))

    answers = load_answers(config.ANSWERS, config.DETAILS)
    print(f"  {(table['fact'] != '').sum()} name the fact that answers them, {counts.get(OTHER, 0)} are about other things")
    for problem in fact_problems(table, answers):
        print(f"  Fix {problem}")
    asked = set(zip(table["topic"], table["fact"]))
    for topic, answer in answers.items():
        if missing := [fact.label for fact in answer.all_facts if (topic, fact.label) not in asked]:
            print(f"  No question yet about {topic}: {', '.join(missing)}")


def check_answers() -> None:
    answers = load_answers(config.ANSWERS)
    table = read_table(config.ANSWERS, ("topic", "source"))
    sources = {find_label(topic): source for topic, source in zip(table["topic"], table["source"])}
    unfinished = {topic: answer.problems() for topic, answer in answers.items() if answer.problems()}
    print(f"{len(answers) - len(unfinished)} of {len(answers)} answers are written and checked")
    for topic, problems in unfinished.items():
        print(f"  {topic}: {', '.join(problems)}")
        if sources.get(topic):
            print(f"    Compare it with {sources[topic]}")


def check_details() -> None:
    answers = load_answers(config.ANSWERS, config.DETAILS)
    details = [fact for answer in answers.values() for fact in answer.details]
    print(f"{sum(fact.checked for fact in details)} of {len(details)} details are checked. Each row names its source")
    for topic, answer in answers.items():
        if unchecked := [fact.label for fact in answer.details if not fact.checked]:
            print(f"  {topic}: {', '.join(unchecked)}")


def check_contacts() -> None:
    load_contacts(config.CONTACTS)
    table = read_table(config.CONTACTS, ("name", "source", "checked_by"))
    unchecked = table[table["checked_by"] == ""]
    print(f"{len(table) - len(unchecked)} of {len(table)} contacts are checked")
    for name, source in zip(unchecked["name"], unchecked["source"]):
        print(f"  {name}: compare it with {source}")


def check_student_questions() -> None:
    if not config.STUDENT_QUESTIONS.exists():
        print("Not there yet. Add them just before the final test")
        return
    table, problems = read_questions(config.STUDENT_QUESTIONS, skip_copies=False)
    print(f"{len(table)} of {STUDENT_QUESTIONS} questions are usable")
    for problem in problems + fact_problems(table, load_answers(config.ANSWERS, config.DETAILS)):
        print(f"  Fix {problem}")


def main() -> None:
    # Questions can hold any character, also when the output goes to a file.
    sys.stdout.reconfigure(encoding="utf-8")
    checks = {
        config.PRACTICE_QUESTIONS: check_practice_questions,
        config.ANSWERS: check_answers,
        config.DETAILS: check_details,
        config.CONTACTS: check_contacts,
        config.STUDENT_QUESTIONS: check_student_questions,
    }
    for path, check in checks.items():
        print(f"\n{path.relative_to(config.ROOT).as_posix()}")
        try:
            check()
        except DataError as error:
            print(f"  Fix this first: {error}")


if __name__ == "__main__":
    main()
