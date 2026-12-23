"""Sum up the anonymous log: what students asked about and how fast the replies were.

    python read_log.py

To start with an empty log, for example before the student tests, delete data/log.db.
"""

import statistics
import sys

from campusassist import config
from campusassist.log import ChatLog


def main() -> None:
    # Questions can hold any character, also when the output goes to a file.
    sys.stdout.reconfigure(encoding="utf-8")
    if not config.LOG.exists():
        sys.exit("There is no log yet. It appears when somebody uses the chatbot.")
    log = ChatLog(config.LOG)

    [(replies,)] = log.run("SELECT COUNT(*) FROM replies")
    print(f"{replies} replies (messages from someone in a crisis or in danger are never logged)")
    # Only the questions that went through the model: buttons and greetings are faster.
    times = [milliseconds for (milliseconds,) in log.run("SELECT reply_ms FROM replies WHERE confidence IS NOT NULL")]
    if times:
        print(f"Reply time on the server: {statistics.median(times):.1f} ms, slowest {max(times):.1f} ms")

    print("\nKind of reply")
    for kind, count in log.run("SELECT kind, COUNT(*) FROM replies GROUP BY kind ORDER BY COUNT(*) DESC"):
        print(f"  {kind:12} {count}")

    print("\nTopics we answered: typed questions, average confidence, button presses")
    for topic, typed, confidence, pressed in log.run(
        "SELECT topic, COUNT(confidence), AVG(confidence), COUNT(*) - COUNT(confidence)"
        " FROM replies WHERE topic IS NOT NULL GROUP BY topic ORDER BY COUNT(*) DESC"
    ):
        average = "   -" if confidence is None else f"{confidence:.2f}"
        print(f"  {topic:20} {typed:4} {average} {pressed:4}")

    unanswered = log.run("SELECT unanswered_question FROM replies WHERE unanswered_question IS NOT NULL")
    print(f"\n{len(unanswered)} questions we could not answer")
    for (question,) in unanswered:
        print(f"  {question}")


if __name__ == "__main__":
    main()
