"""Things that several test files share."""

import pytest

from campusassist import config
from campusassist.answers import Answer, load_contacts
from campusassist.chatbot import Chatbot
from campusassist.classifier import Guess
from campusassist.topics import TOPICS


class FakeClassifier:
    """Always gives the same guess, so the tests don't depend on a trained model."""

    threshold = 0.5

    def __init__(self, topic_id="fees", confidence=0.9):
        self.topic_id = topic_id
        self.confidence = confidence
        self.questions = []

    def rank(self, question):
        self.questions.append(question)
        others = [topic.id for topic in TOPICS if topic.id != self.topic_id]
        return [Guess(self.topic_id, self.confidence)] + [Guess(topic_id, 0.01) for topic_id in others]


@pytest.fixture
def classifier():
    return FakeClassifier()


@pytest.fixture
def answers():
    """Fees has a checked answer, parcels has a draft, and the other topics have none."""
    facts = ("First fact", "Second fact", "Third fact")
    found = {topic.id: Answer() for topic in TOPICS}
    found["fees"] = Answer(facts, "Finance Office", "https://example.edu/fees", "Adinka", "Meiirzhan")
    found["parcels"] = Answer(facts, "Parcel counter", "https://example.edu/parcels", "Adinka")
    return found


@pytest.fixture
def contacts():
    return load_contacts(config.CONTACTS)


@pytest.fixture
def chatbot(classifier, answers, contacts):
    return Chatbot(classifier, answers, contacts)
