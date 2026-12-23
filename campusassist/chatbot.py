"""Chooses the reply: the fixed rules first, then the trained models and the confidence checks."""

from dataclasses import dataclass

from .answers import Answer, Contact, Fact
from .classifier import Classifier, Guess
from .rules import fits_any_topic, match_rule, points_back
from .topics import TOPIC_BY_ID, Topic

SUGGESTION_COUNT = 3
FACT_COUNT = 5  # the most facts in one reply
SURELY_OUTSIDE = 0.95  # from here on, not even the last reply makes a question one of ours

# Each reply is a title and a text. When we know the topic, its name is the title.
GREETING = (
    "Hi!",
    "Ask me about studying or living at Xiamen University Malaysia, "
    "for example fees, final exams, your student pass or the library.",
)
ABOUT = (
    "I'm CampusAssist, a chatbot",
    "I'm a trained computer model, not a person. I don't write my own answers: I pick the fact that fits your "
    "question best from what our group collected in the official handbooks and web pages. "
    "I can pick the wrong one, so check important things on the official page.",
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
OUTSIDE = (
    "I can't help with that",
    "I only know about studying and living at Xiamen University Malaysia. "
    "Pick one of my topics, or ask a member of staff.",
)
UNWRITTEN = "We don't have a checked answer for this topic yet. Please ask a member of staff."
UNSURE = "I'm not sure which part you mean. These facts fit your question best."


@dataclass(frozen=True)
class Reply:
    """Everything the chat page needs to show one reply."""

    kind: str  # crisis, person, about, greeting, thanks, answer, unwritten, outside or fallback
    title: str = ""
    text: str = ""  # for the kind "answer": the fact that answers the question
    topic: Topic | None = None
    confidence: float | None = None  # in the topic. None when the classifier was not used
    facts: tuple[Fact, ...] = ()  # more facts about the topic
    contact: str = ""
    link: str = ""
    checked: bool = False  # someone other than the author checked everything in the reply
    suggestions: tuple[Topic, ...] = ()
    contacts: tuple[Contact, ...] = ()


def _outside(guesses: list[Guess]) -> float:
    """How sure the model is that a question is about none of our topics."""
    return 1 - sum(guess.confidence for guess in guesses)


class Chatbot:
    def __init__(
        self,
        classifier: Classifier,
        answers: dict[str, Answer],
        contacts: dict[str, tuple[Contact, ...]],
    ):
        self.classifier = classifier
        self.answers = answers
        self.contacts = contacts

    def ask(self, question: str, last_topic: str | None = None) -> Reply:
        """Reply to a question that a student typed. The last topic is what the reply before was about."""
        rule = match_rule(question)
        if rule == "crisis":
            return self.urgent_help()
        if rule == "person":
            counselling = TOPIC_BY_ID["counselling"]
            return Reply("person", *PERSON, suggestions=(counselling,), contacts=self.contacts["staff"])
        if rule == "about":
            return Reply("about", *ABOUT)
        if rule == "greeting":
            return Reply("greeting", *GREETING)
        if rule == "thanks":
            return Reply("thanks", *THANKS)

        guesses = self._rank_topics(question, last_topic)
        best = guesses[0]
        if best.confidence >= self.classifier.threshold:
            return self.answer(best.name, best.confidence, question)
        if _outside(guesses) > best.confidence:
            return Reply("outside", *OUTSIDE, confidence=best.confidence, contacts=self.contacts["staff"])
        return Reply(
            "fallback",
            *FALLBACK,
            confidence=best.confidence,
            suggestions=tuple(TOPIC_BY_ID[guess.name] for guess in guesses[:SUGGESTION_COUNT]),
            contacts=self.contacts["staff"],
        )

    def _rank_topics(self, question: str, last_topic: str | None) -> list[Guess]:
        """Our topics, the most likely one first. "And at night?" is read together with the last topic."""
        alone = self.classifier.rank(question)
        if not last_topic:
            return alone
        together = self.classifier.rank(f"{TOPIC_BY_ID[last_topic].name}: {question}")
        if fits_any_topic(question):
            return together
        if points_back(question) and _outside(alone) < SURELY_OUTSIDE:
            # Both count the same, so "And when does the library open?" can still lead to another topic.
            confidence = {guess.name: guess.confidence for guess in together}
            both = [Guess(guess.name, (guess.confidence + confidence[guess.name]) / 2) for guess in alone]
            return sorted(both, key=lambda guess: guess.confidence, reverse=True)
        return alone

    def urgent_help(self) -> Reply:
        """The numbers for someone in a crisis. The chat page also has them ready behind a button."""
        return Reply("crisis", *CRISIS, contacts=self.contacts["crisis"])

    def answer(self, topic_id: str, confidence: float | None = None, question: str = "") -> Reply:
        """Reply with what we know about one topic.

        The fact that answers the question comes first, and the ones that fit it next best follow.
        Without a question, when a student presses the button of a topic, we show its main facts.
        """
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

        text, facts = "", answer.facts
        by_label = {fact.label: fact for fact in answer.all_facts}
        guesses = self.classifier.rank_facts(topic_id, question) if question else []
        # Someone may have renamed a fact after the training.
        if guesses := [guess for guess in guesses if guess.name in by_label]:
            facts = tuple(by_label[guess.name] for guess in guesses[:FACT_COUNT])
            is_sure = guesses[0].confidence >= self.classifier.fact_threshold
            text = facts[0].text if is_sure else UNSURE
        return Reply(
            "answer",
            text=text,
            topic=topic,
            confidence=confidence,
            facts=tuple(fact for fact in facts if fact.text != text),  # the answer doesn't have to be there twice
            contact=answer.contact,
            link=answer.link,
            checked=not answer.problems() and all(fact.checked for fact in facts),
        )
