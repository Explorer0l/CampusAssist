# CampusAssist

CampusAssist is a web chatbot that answers new students' questions about university administration at Xiamen University Malaysia. It is our group project for AIT103.

## How it works

1. **Fixed rules** handle greetings, requests to talk to a person and crisis messages.
2. **A classifier** turns the question into TF-IDF features and picks one of 15 topics, with a confidence score from 0 to 1.
3. **A confidence check** chooses the reply. Above the threshold, the student gets the checked answer for that topic with its official link. Below it, the student gets the three most likely topics and a staff contact.

We train two classifiers, logistic regression and a small neural network, compare them with cross-validation and use the better one.

## Run the chatbot

Do the [setup](#setup) once. The model is not stored in Git, so train it before the first start:

```
python train.py
python app.py
```

Then open http://127.0.0.1:8000. Press Ctrl+C to stop the chatbot.

Until our own questions are in `data/practice_questions.csv`, use `python train.py --sample`. It trains on sample questions from `tests/`, so you can try the chatbot. Never use its scores in the report.

To let testers open the chatbot on their phones, start it with `python app.py --host 0.0.0.0` and open `http://<IP address of the laptop>:8000` on the same Wi-Fi.

## From questions to results

| Step | Command | What it does |
| --- | --- | --- |
| 1. Check the data | `python check_data.py` | Lists everything that is missing or wrong in the CSV files |
| 2. Train | `python train.py` | Compares the two models, sets the threshold, saves the better model and writes scores and charts to `reports/` |
| 3. Test with students | `python app.py` | Before you start, delete `data/log.db` so that the log only has the student tests |
| 4. Read the log | `python read_log.py` | Shows reply times, topics and the questions we could not answer |
| 5. Final test | `python evaluate.py` | Tests the model on the student questions. Run it once, when the model is final |

After a change in `practice_questions.csv`, train again. After a change in `answers.csv` or `contacts.csv`, restart `app.py`.

## Data files

Edit these in Google Sheets or Excel and save them as CSV. In Excel, choose "CSV UTF-8 (Comma delimited)". Write a topic as it appears on the chat page, such as `IT and Wi-Fi`, or as its short name, such as `it_wifi`.

| File in `data/` | Columns | Notes |
| --- | --- | --- |
| `practice_questions.csv` | `question`, `topic`, `author` | The questions the model learns from, 50 for each topic. Another 60 fit none of our topics and have the topic `off_topic` |
| `answers.csv` | `topic`, `fact_1` to `fact_5`, `contact`, `link`, `source`, `written_by`, `checked_by` | One row for each topic, with 3 to 5 facts. Compare them with the pages in `source`. The chat page calls an answer a draft until someone other than its author is in `checked_by` |
| `contacts.csv` | `used_for`, `name`, `phone`, `details`, `link`, `source`, `checked_by` | Shown for crisis messages and behind the "Urgent help" button (`crisis`), and when we are not sure (`staff`). Compare each one with its source |
| `student_questions.csv` | `question`, `topic` | The 150 questions from testers. Git ignores this file, so that nobody trains on it before the final test |

Two things make an answer quicker to read on the chat page:

- **A label in a fact.** The page shows the words before a colon in bold, for example `In the semester: Monday to Friday 9 am to 10 pm`.
- **Commas in `contact`.** Put them between the place, the phone number and the email address, for example `Office A1, 03-1234 5678, office@example.edu`. The page turns the number and the address into links.

## Folders

| Folder | What goes there | Owner |
| --- | --- | --- |
| `campusassist/` | The chatbot's logic: rules, classifier, answers and log | Shahzod and Ali |
| `data/` | Practice questions and checked answers, as CSV files | Kailas and Adinka |
| `models/` | Saved models, made by `train.py` (not stored in Git) | Shahzod |
| `reports/` | Scores and charts for the report | Shahzod |
| `templates/` and `static/` | The chat page: HTML, CSS, JavaScript, pictures, icons and the font Sofia Sans, which is free to use under the license beside it. A new topic needs an icon with its short name in `static/icons.svg` | Ali |
| `tests/` | Tests, run with pytest | Everyone |

## Setup

Use Python 3.12 or 3.13: we checked that every library installs on them. Check your version with `python --version`.

Everyone installs the same library versions from `requirements.txt`. A model saved with one version of scikit-learn may not load with another.

Windows (PowerShell):

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

If PowerShell refuses to run `Activate.ps1`, skip that line and use `.venv\Scripts\python` instead of `python` in every command, for example `.venv\Scripts\python -m pip install -r requirements.txt`.

## Tests

Run all tests after a change. They take about 10 seconds.

```
python -m pytest
```
