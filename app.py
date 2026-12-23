"""The web server: shows the chat page and answers its requests.

    python app.py                   then open http://127.0.0.1:8000
    python app.py --host 0.0.0.0    also lets phones on the same Wi-Fi open the page
"""

import argparse
import sys
import time
from dataclasses import asdict

from flask import Flask, jsonify, render_template, request

from campusassist import config
from campusassist.answers import load_answers, load_contacts
from campusassist.chatbot import URGENT, Chatbot
from campusassist.classifier import Classifier, ModelError
from campusassist.csvfiles import DataError
from campusassist.log import ChatLog
from campusassist.topics import TOPIC_BY_ID, topics_by_group


def is_topic(topic_id: object) -> bool:
    return isinstance(topic_id, str) and topic_id in TOPIC_BY_ID


def create_app(chatbot: Chatbot, log: ChatLog) -> Flask:
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 10_000  # bytes, far more than one question needs
    app.config["TEMPLATES_AUTO_RELOAD"] = True

    @app.get("/")
    def chat_page():
        return render_template(
            "index.html",
            groups=topics_by_group(),
            staff=chatbot.contacts["staff"],
            urgent=[chatbot.urgent_help(kind) for kind in URGENT],
            max_length=config.MAX_QUESTION_LENGTH,
        )

    @app.post("/api/chat")
    def chat():
        """Reply to {"question": "How do I pay my fees?"} or, for a topic button, {"topic": "fees"}.

        With a question, the page can also send {"last_topic": "fees"}: what the reply before was about.
        """
        started = time.perf_counter()
        message = request.get_json(silent=True)
        if not isinstance(message, dict):
            return jsonify(error="Send a question as JSON."), 400

        question = ""
        if "topic" in message:
            topic_id = message["topic"]
            if not is_topic(topic_id):
                return jsonify(error="That topic doesn't exist."), 400
            reply = chatbot.answer(topic_id)
        else:
            question = message.get("question")
            if not isinstance(question, str) or not question.strip():
                return jsonify(error="Type a question first."), 400
            if len(question) > config.MAX_QUESTION_LENGTH:
                return jsonify(error=f"Keep your question under {config.MAX_QUESTION_LENGTH} characters."), 400
            last_topic = message.get("last_topic")
            if last_topic is not None and not is_topic(last_topic):
                return jsonify(error="The topic of the last reply doesn't exist."), 400
            question = question.strip()
            reply = chatbot.ask(question, last_topic)

        log.save(reply, (time.perf_counter() - started) * 1000, question)
        return jsonify(asdict(reply))

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the CampusAssist chatbot.")
    parser.add_argument("--host", default="127.0.0.1", help="0.0.0.0 also lets phones on the same Wi-Fi connect")
    parser.add_argument("--port", type=int, default=8000)
    options = parser.parse_args()
    try:
        classifier = Classifier.load(config.MODEL)
        answers = load_answers(config.ANSWERS, config.DETAILS)
        contacts = load_contacts(config.CONTACTS)
    except (DataError, ModelError) as error:
        sys.exit(f"CampusAssist can't start. {error}")

    print(f"Model: {classifier.model_name}, trained on {classifier.question_count} questions")
    if classifier.is_sample:
        print("WARNING: these are sample questions. When ours are ready, run: python train.py")
    facts = [fact for answer in answers.values() for fact in answer.all_facts]
    if unchecked := sum(not fact.checked for fact in facts):
        print(f"WARNING: nobody has checked {unchecked} of our {len(facts)} facts yet. Run: python check_data.py")
    app = create_app(Chatbot(classifier, answers, contacts), ChatLog(config.LOG))
    app.run(host=options.host, port=options.port)


if __name__ == "__main__":
    main()
