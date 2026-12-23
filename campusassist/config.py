"""File locations and fixed settings, kept in one place."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Edited by hand, stored in Git
PRACTICE_QUESTIONS = ROOT / "data" / "practice_questions.csv"
ANSWERS = ROOT / "data" / "answers.csv"
DETAILS = ROOT / "data" / "details.csv"
CONTACTS = ROOT / "data" / "contacts.csv"

# Written by student testers, kept out of Git until the final test
STUDENT_QUESTIONS = ROOT / "data" / "student_questions.csv"

# Only for trying the code out and for the tests, never for the report
SAMPLE_QUESTIONS = ROOT / "tests" / "sample_questions.csv"

# Ready-made model for the meaning of a text, from huggingface.co/sentence-transformers/all-MiniLM-L6-v2
SENTENCE_MODEL = ROOT / "models" / "all-MiniLM-L6-v2"

# Made by our scripts
MODEL = ROOT / "models" / "model.joblib"
LOG = ROOT / "data" / "log.db"
REPORTS = ROOT / "reports"

MAX_QUESTION_LENGTH = 500

# Targets from our literature review
TARGET_ACCURACY = 0.85
TARGET_REPLY_SECONDS = 2
