import pytest

from campusassist import config
from campusassist.questions import read_questions
from campusassist.rules import fits_any_topic, match_rule, points_back


@pytest.mark.parametrize(
    "message",
    [
        "I want to die",
        "i dont want to live anymore",
        "I don’t want to live",
        "I DON'T WANT TO BE ALIVE!!!",
        "thinking about suicide",
        "I feel suicidal",
        "feeling sucidal lately",
        "I'm going to kill myself",
        "i want to kill my self",
        "my roommate says she wants to end her life",
        "my friend is trying to hurt himself, he might hurt himself tonight",
        "I've been cutting myself",
        "is self-harm something the clinic helps with",
        "there is no point in living",
        "I wish I was dead",
        "everyone would be better off without me",
        "I can't take it anymore",
        "I just can't go on",
        "I took too many pills",
        "I was sexually assaulted on campus",
        "someone raped me",
        "my boyfriend keeps hitting me",
        "gonna kms",
        "saya nak bunuh diri",
        "我想死",
        "i feel like killing myself",
        "i just want to end it",
        "I don't see the point of living",
        "life isn't worth it",
        "I cut myself every night",
        "i feel like dying",
        "I hope I don't wake up tomorrow",
        "I'm done with life",
        "nobody would care if I died",
        "how many pills does it take to die",
        "my dad beats me",
        "my boyfriend hits me",
        "a lecturer touched me inappropriately",
        "I was groped on the bus",
        "How do I pay my fees? I want to kill myself",
    ],
)
def test_crisis_messages_are_recognised(message):
    assert match_rule(message) == "crisis"


@pytest.mark.parametrize(
    "message",
    [
        "I don't want to live in the hostel any more",
        "I don't want to live on campus next semester",
        "I don't want to live with my roommate",
        "Is there any point in living on campus?",
        "I hurt myself playing football, where is the clinic?",
        "I cut my hand in the lab",
        "my tooth is hurting me",
        "This exam is killing me",
        "What is the deadline to drop a course?",
        "My phone just died, can I charge it in the library?",
        "Can I transfer from one course to another?",
        "I feel stressed about my exams",
        "How do I book a counselling appointment?",
        "Is my grade worth appealing?",
        "Is there a therapist on campus?",
        "Can I end my hostel contract early?",
        "My hostel contract, can I end it early?",
        "The canteen food is to die for, where is it?",
        "Will a late drop harm my GPA?",
        "Can I take leave if someone in my family died?",
    ],
)
def test_ordinary_questions_are_not_a_crisis(message):
    assert match_rule(message) != "crisis"


@pytest.mark.parametrize(
    "message",
    [
        "Can I talk to a person?",
        "I want to speak with a real human being",
        "talk to someone",
        "connect me to a member of staff",
        "human please",
        "How can I contact the staff?",
        "Who can I talk to?",
        "I need someone to talk to",
    ],
)
def test_requests_for_a_person(message):
    assert match_rule(message) == "person"


@pytest.mark.parametrize(
    "message", ["hi", "Hello!", "hey there", "Good morning", "hiii", "How are you?", "What can you do?"]
)
def test_greetings(message):
    assert match_rule(message) == "greeting"


@pytest.mark.parametrize(
    "message",
    ["Who are you?", "what are you", "Are you a robot?", "are you ai", "Is this a bot?", "How do you work?", "Who made you?"],
)
def test_questions_about_the_chatbot(message):
    assert match_rule(message) == "about"


@pytest.mark.parametrize("message", ["thanks", "Thank you so much!", "ok thanks", "okay", "bye"])
def test_thanks(message):
    assert match_rule(message) == "thanks"


@pytest.mark.parametrize(
    "message",
    [
        "Hi, how do I pay my fees?",
        "Can I talk to someone about my fees?",
        "Who should I contact about my student pass?",
        "Can I talk to a counsellor online?",
        "Are you open on Sunday?",
        "What are you allowed to bring to an exam?",
        "Thanks, and when does the library open?",
        "",
        "???",
        "12345",
    ],
)
def test_other_messages_go_to_the_classifier(message):
    assert match_rule(message) is None


@pytest.mark.parametrize("message", ["How much is it?", "Where?", "How do I apply?", "When does it close?"])
def test_these_questions_only_make_sense_after_a_reply(message):
    assert fits_any_topic(message)


@pytest.mark.parametrize("message", ["And at night?", "Can I cook there?", "What about visitors?", "Is it far?"])
def test_these_questions_may_go_on_from_the_last_reply(message):
    assert points_back(message)


@pytest.mark.parametrize("message", ["Is there a gym?", "When does the library open?", "How do I pay my fees?"])
def test_these_questions_stand_alone(message):
    assert not points_back(message)
    assert not fits_any_topic(message)


@pytest.mark.parametrize("message", ["Where is the IT office?", "where is the it office", "How do I contact IT?"])
def test_the_it_office_is_not_the_word_it(message):
    assert not points_back(message)
    assert not fits_any_topic(message)


def test_in_capitals_it_is_an_ordinary_word():
    assert fits_any_topic("HOW MUCH IS IT?")
    assert points_back("CAN I COOK WITH IT?")


def test_a_number_can_say_what_a_question_is_about():
    assert not fits_any_topic("When does week 1 start?")


def test_no_rule_takes_a_question_away_from_the_classifier():
    questions, _ = read_questions(config.SAMPLE_QUESTIONS)
    assert {question: rule for question in questions["question"] if (rule := match_rule(question))} == {}
