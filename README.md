# CampusAssist

CampusAssist is a web chatbot that answers new students' questions about university administration at Xiamen University Malaysia. It is our group project for AIT103.

## How it works

1. **Fixed rules** handle greetings, questions about the chatbot, requests to talk to a person and urgent messages. Someone who is in danger or in a crisis gets phone numbers at once, and these messages are never logged.
2. **A ready-made language model**, [bge-large-en-v1.5](models/bge-large-en-v1.5/README.md), turns the question into 1024 numbers that stand for its meaning. "Can I keep a cat in my room?" and "Are pets allowed?" share no words, but they get similar numbers. The model is free and runs on our laptop, without the internet.
3. **A topic model**, trained on our practice questions, picks one of 15 topics or sees that the question is about something else. It learns from the meaning, the words and groups of letters (TF-IDF), so spelling mistakes do little harm.
4. **A fact model** for that topic, also trained on our questions, picks the fact that answers the question.
5. **Two confidence checks** choose the reply:
   - Both models are sure: the student gets the fact as a direct answer, with related facts, a contact and the official link.
   - Only the topic is clear: the student gets the five facts that fit best.
   - The topic is not clear: the student gets the three most likely topics and a staff contact.
   - The question is not about our topics: the chatbot says that it can't help.

For the topic we compare two models, logistic regression and a small neural network, with cross-validation and use the better one.

The chatbot never writes its own sentences. Every answer is a fact from our CSV files. A question like "And how much is it?" is read together with the topic of the last reply.

## Run the chatbot

Do the [setup](#setup) once. The models that we train are not stored in Git. If you don't have `models/model.joblib` from the zip file of our project, train them before the first start. This takes about a minute and a half:

```
python train.py
```

Start the chatbot, then open http://127.0.0.1:8000. Press Ctrl+C to stop it.

```
python app.py
```

To let testers open the chatbot on their phones, start it with `python app.py --host 0.0.0.0` and open `http://<IP address of the laptop>:8000` on the same Wi-Fi.

## From questions to results

| Step | Command | What it does |
| --- | --- | --- |
| 1. Check the data | `python check_data.py` | Lists everything that is missing or wrong in the CSV files |
| 2. Train | `python train.py` | Compares the two topic models, trains the fact models, sets both thresholds, saves the models and writes scores and charts to `reports/` |
| 3. Test with students | `python app.py` | Before you start, delete `data/log.db` so that the log only has the student tests |
| 4. Read the log | `python read_log.py` | Shows reply times, topics and the questions we could not answer |
| 5. Final test | `python evaluate.py` | Tests the model on the student questions. Run it once, when the model is final |

After a change in `practice_questions.csv`, `answers.csv` or `details.csv`, train again and restart `app.py`. After a change in `contacts.csv`, restarting is enough.

## Data files

Edit these in Google Sheets or Excel and save them as CSV. In Excel, choose "CSV UTF-8 (Comma delimited)". Write a topic as it appears on the chat page, such as `IT and Wi-Fi`, or as its short name, such as `it_wifi`.

| File in `data/` | Columns | Notes |
| --- | --- | --- |
| `practice_questions.csv` | `question`, `topic`, `fact`, `author` | The questions that our models learn from, about 100 for each topic. `fact` is the label of the fact that answers the question. It is empty if none does |
| `answers.csv` | `topic`, `fact_1` to `fact_5`, `contact`, `link`, `source`, `written_by`, `checked_by` | One row for each topic, with its 3 to 5 main facts |
| `details.csv` | `topic`, `fact`, `source`, `written_by`, `checked_by` | More facts, one in each row. The chatbot picks its answers from the facts in both files |
| `contacts.csv` | `used_for`, `name`, `phone`, `details`, `link`, `source`, `checked_by` | Shown when someone is in danger (`emergency`), for crisis messages and behind the "Urgent help" button (`crisis`), and when we are not sure (`staff`). Compare each one with its source |
| `student_questions.csv` | `question`, `topic`, `fact` | The 150 questions from testers. Without `fact`, the final test can only score the topics. Git ignores this file, so that nobody trains on it before the final test |

Questions that are not about our 15 topics have one of two special topics:

- **`other`**: the topic model learns from these to turn such questions away.
- **`off_topic`**: no model ever learns from these 60. Half of them set the threshold, and the other half is for the final test.

How to write a fact:

- **Begin with a label**, for example `Late payment: RM30 is added for every week that you are late.` No two facts of a topic can have the same label. If you change a label, change it in `practice_questions.csv` too.
- **Write sentences that make sense without the label**, because the chatbot says them without it.
- **Compare it with its `source`.** Once someone other than its author has done that, write their name in `checked_by`. The page shows "Checked against" with the name of the website only if every fact in the reply is checked. `python check_data.py` lists the facts that nobody has checked yet.

In `contact`, put commas between the place, the phone number and the email address, for example `Office A1, 03-1234 5678, office@example.edu`. The page turns the number and the address into links.

## Folders

| Folder | What goes there | Owner |
| --- | --- | --- |
| `campusassist/` | The chatbot's logic: rules, models, answers and log | Shahzod and Ali |
| `data/` | Practice questions, facts and contacts, as CSV files | Kailas and Adinka |
| `models/` | The ready-made language model with its license, and our own models, made by `train.py`. Git ignores both model files, `model_quantized.onnx` and `model.joblib` | Shahzod |
| `reports/` | Scores and charts for the report | Shahzod |
| `templates/` and `static/` | The chat page: HTML, CSS, JavaScript, pictures, icons and the font Sofia Sans, which is free to use under the license beside it. A new topic needs an icon with its short name in `static/icons.svg` | Ali |
| `tests/` | Tests, run with pytest | Everyone |

## Setup

Use Python 3.12 or 3.13: we checked that every library installs on them. Check your version with `python --version`. A Mac needs an Apple chip (M1 or newer) and macOS 14 or newer, because ONNX Runtime has no version for older ones.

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

Then get the ready-made language model. Its file, `model_quantized.onnx` (337 MB), is too big for GitHub. Take it from the zip file of our project or [download it](models/bge-large-en-v1.5/README.md), and put it into `models/bge-large-en-v1.5/`.

## Tests

Run all tests after a change. They take about 15 seconds.

```
python -m pytest
```

## Zip file of the project

To pass the project on with both model files, commit your changes, run `python train.py` if the questions or facts have changed, and then make a zip file beside the project folder:

```
git archive -o ../CampusAssist.zip --prefix=CampusAssist/models/bge-large-en-v1.5/ --add-file=models/bge-large-en-v1.5/model_quantized.onnx --prefix=CampusAssist/models/ --add-file=models/model.joblib --prefix=CampusAssist/ HEAD
```

It has everything from the last commit and the two model files, but no chat log and no files that only you have.
