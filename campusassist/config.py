from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

PRACTICE_QUESTIONS = ROOT / "data" / "practice_questions.csv"
ANSWERS = ROOT / "data" / "answers.csv"
DETAILS = ROOT / "data" / "details.csv"
CONTACTS = ROOT / "data" / "contacts.csv"

STUDENT_QUESTIONS = ROOT / "data" / "student_questions.csv"

SAMPLE_QUESTIONS = ROOT / "tests" / "sample_questions.csv"

SENTENCE_MODEL = ROOT / "models" / "bge-large-en-v1.5"

MODEL = ROOT / "models" / "model.joblib"
LOG = ROOT / "data" / "log.db"
REPORTS = ROOT / "reports"

MAX_QUESTION_LENGTH = 500

TARGET_ACCURACY = 0.85
TARGET_REPLY_SECONDS = 2
