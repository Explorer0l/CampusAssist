# CampusAssist

CampusAssist is a web chatbot that answers new students' questions about university administration at Xiamen University Malaysia. It is our group project for AIT103.

## How it works

1. **Fixed rules** handle greetings, requests to talk to a person and crisis messages.
2. **A classifier** turns the question into TF-IDF features and picks one of 15 topics, with a confidence score from 0 to 1.
3. **A confidence check** chooses the reply. Above the threshold, the student gets the checked answer for that topic with its official link. Below it, the student gets the three most likely topics and a staff contact.

We train two classifiers, logistic regression and a small neural network, compare them with cross-validation and use the better one.

## Folders

| Folder | What goes there | Owner |
| --- | --- | --- |
| `campusassist/` | The chatbot's logic: rules, classifier, answers and log | Shahzod and Ali |
| `data/` | Practice questions and checked answers, as CSV files | Kailas and Adinka |
| `models/` | Saved models, made by `train.py` (not stored in Git) | Shahzod |
| `reports/` | Scores and charts for the report | Shahzod |
| `templates/` and `static/` | The chat page: HTML, CSS and JavaScript | Ali |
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

If PowerShell refuses to run `Activate.ps1`, skip that line and start each command with `.venv\Scripts\python -m`, for example `.venv\Scripts\python -m pip install -r requirements.txt`.
