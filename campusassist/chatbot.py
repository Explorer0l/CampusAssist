"""Chooses the reply: the fixed rules first, then the classifier and the confidence check."""

from dataclasses import dataclass

from .answers import Answer, Contact
from .classifier import TopicClassifier
from .rules import match_rule
from .topics import TOPIC_BY_ID, Topic

SUGGESTION_COUNT = 3

# Each reply is a title and a text. When we know the topic, its name is the title.
GREETING = (
    "Hi!",
    "Ask me about studying or living at Xiamen University Malaysia, "
    "for example fees, final exams, your student pass or the library.",
)
THANKS = ("Glad to help", "You can ask me something else any time.")
PERSON = (
    "Here is how to reach a member of staff",
    "If you would like to talk about how you are feeling, the Counselling Centre can help.",
)
CRISIS = (
    "You don't have to face this alone.",
    "I'm only a chatbot, but the people below can help. "
    "If anyone is in danger right now, call 999 first. I never save messages like this one.",
)
FALLBACK = ("I'm not sure which topic this is about", "Choose one of these, or ask a member of staff.")
UNWRITTEN = "We don't have a checked answer for this topic yet. Please ask a member of staff."


@dataclass(frozen=True)
class Reply:
    """Everything the chat page needs to show one reply."""

    kind: str  # crisis, person, greeting, thanks, answer, unwritten or fallback
    title: str = ""
    text: str = ""
    topic: Topic | None = None
    confidence: float | None = None  # None when the classifier was not used
    facts: tuple[str, ...] = ()
    contact: str = ""
    link: str = ""
    checked: bool = False  # someone other than the author checked the answer
    suggestions: tuple[Topic, ...] = ()
    contacts: tuple[Contact, ...] = ()


class Chatbot:
    def __init__(
        self,
        classifier: TopicClassifier,
        answers: dict[str, Answer],
        contacts: dict[str, tuple[Contact, ...]],
    ):
        self.classifier = classifier
        self.answers = answers
        self.contacts = contacts

    def ask(self, question: str) -> Reply:
        """Reply to a question that a student typed."""
        rule = match_rule(question)
        if rule == "crisis":
            return self.urgent_help()
        if rule == "person":
            counselling = TOPIC_BY_ID["counselling"]
            return Reply("person", *PERSON, suggestions=(counselling,), contacts=self.contacts["staff"])
        if rule == "greeting":
            return Reply("greeting", *GREETING)
        if rule == "thanks":
            return Reply("thanks", *THANKS)

        guesses = self.classifier.rank(question)
        best = guesses[0]
        if best.confidence >= self.classifier.threshold:
            return self.answer(best.topic_id, best.confidence)
        return Reply(
            "fallback",
            *FALLBACK,
            confidence=best.confidence,
            suggestions=tuple(TOPIC_BY_ID[guess.topic_id] for guess in guesses[:SUGGESTION_COUNT]),
            contacts=self.contacts["staff"],
        )

    def urgent_help(self) -> Reply:
        """The numbers for someone in a crisis. The chat page also has them ready behind a button."""
        return Reply("crisis", *CRISIS, contacts=self.contacts["crisis"])

    def answer(self, topic_id: str, confidence: float | None = None) -> Reply:
        """Reply with the answer for one topic, for example when a student presses its button."""
        topic = TOPIC_BY_ID[topic_id]
        answer = self.answers[topic_id]
        if not answer.facts:
            return Reply(
                "unwritten",
                text=UNWRITTEN,
                topic=topic,
                confidence=confidence,
                contacts=self.contacts["staff"],
            )
        return Reply(
            "answer",
            topic=topic,
            confidence=confidence,
            facts=answer.facts,
            contact=answer.contact,
            link=answer.link,
            checked=not answer.problems(),
        )
