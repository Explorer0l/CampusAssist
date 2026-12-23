import pytest

from campusassist import config
from campusassist.answers import Answer, Fact, load_contacts
from campusassist.chatbot import Chatbot
from campusassist.classifier import Guess
from campusassist.topics import TOPICS


class FakeClassifier:
    threshold = 0.5
    fact_threshold = 0.6

    def __init__(self):
        self.topic_id, self.confidence = "fees", 0.9
        self.special = {}
        self.facts = [Guess("Second", 0.8), Guess("Extra", 0.1), Guess("First", 0.06), Guess("Third", 0.04)]
        self.questions = []

    def rank(self, question):
        self.questions.append(question)
        best, confidence = self.special.get(question, (self.topic_id, self.confidence))
        others = [Guess(topic.id, 0.005) for topic in TOPICS if topic.id != best]
        return [Guess(best, confidence), *others]

    def rank_facts(self, topic_id, question):
        return self.facts


@pytest.fixture
def classifier():
    return FakeClassifier()


@pytest.fixture
def answers():
    def facts(*labels, checked):
        return tuple(Fact(label, f"The {label.lower()} fact.", checked) for label in labels)

    found = {topic.id: Answer() for topic in TOPICS}
    found["fees"] = Answer(
        facts("First", "Second", "Third", checked=True),
        "Finance Office",
        "https://example.edu/fees",
        "Adinka",
        "Meiirzhan",
        facts("Extra", checked=True),
    )
    found["parcels"] = Answer(
        facts("First", "Second", "Third", checked=False), "Parcel counter", "https://example.edu/parcels", "Adinka"
    )
    return found


@pytest.fixture
def contacts():
    return load_contacts(config.CONTACTS)


@pytest.fixture
def chatbot(classifier, answers, contacts):
    return Chatbot(classifier, answers, contacts)
