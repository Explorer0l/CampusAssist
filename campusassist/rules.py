"""Fixed rules around the classifier: crisis, emergency, talk to a person, small talk and follow-up questions.

The rules for a crisis and an emergency come first and never depend on the model. When in doubt they say
yes: showing helplines to someone who is joking does no harm, but missing someone who needs them does.
"""

import re


def _simplify(message: str) -> str:
    """Lower-case words with single spaces: "I DON'T know..." becomes "i dont know"."""
    without_apostrophes = re.sub(r"['’‘`´]", "", message.lower())
    return re.sub(r"[^a-z]+", " ", without_apostrophes).strip()


def _any_of(*phrases: str) -> re.Pattern:
    return re.compile(r"\b(?:" + "|".join(phrases) + r")\b")


_SELF = r"(?:my|your|him|her|them|our) ?sel(?:f|ves)"
# "I don't want to live in the hostel" is a question about accommodation, not a crisis.
_NOT_A_PLACE = r"(?! (?:in|on|off|at|with|near|here|there|outside|alone|together|by|next|far|close)\b)"

_CRISIS = _any_of(
    # Suicide, with common misspellings
    r"s(?:ui|iu|u)[cs]i?d(?:e|al)\w*",
    rf"kill(?:ing)? {_SELF}",
    r"(?:want to|wanna|gonna|going to|might|should) kms",
    r"unaliv\w*",
    r"(?:end|ending|take|taking) (?:my|his|her|their) (?:own )?li(?:fe|ves)",
    r"end(?:ing)? it all",
    r"(?:want to|wanna|ready to|going to|thinking (?:of|about)) end(?:ing)? it$",
    r"to die(?! for)",
    r"(?:wanna|gonna|should just|could just|rather|let me|hope i) die",
    r"(?:feel like|thinking (?:of|about)|thoughts of) dying",
    r"if i (?:died|was dead|were dead|was gone|were gone|disappeared)",
    r"(?:hope|wish) i (?:dont|never|didnt|wouldnt|wont) wake up",
    r"(?:want to be|wanna be|rather be|better off|wish i was|wish i were) dead",
    r"wish i (?:was|were|had) never (?:been )?born",
    rf"(?:dont|do not|doesnt|does not|no longer) want to live{_NOT_A_PLACE}",
    r"(?:dont|do not|doesnt|does not|no longer) want to (?:be alive|exist|be here any ?more|wake up any ?more)",
    rf"(?:no|any|the) (?:reason|will|point) (?:to |in |of |for )?liv(?:e|ing){_NOT_A_PLACE}",
    r"nothing (?:left )?to live for",
    rf"(?:not|isnt) worth living{_NOT_A_PLACE}",
    r"life (?:is not|isnt|is no longer) worth",
    r"done with (?:my )?life",
    rf"(?:tired|sick) of (?:living{_NOT_A_PLACE}|being alive|life)",
    r"better off without me",
    r"giv(?:e|ing|en) up on (?:my )?life",
    r"(?:want to|wanna|wish i could|could just) disappear",
    r"cant (?:go on|take it|take this|do this|keep going)(?: like this)? any ?(?:more|longer)",
    r"cant go on(?: like this| living)?$",
    # Self-harm. "I hurt myself playing football" is a question for the clinic.
    r"self harm\w*",
    rf"(?:harm|harming|hurting|cut|cutting|hang|hanging|drown|shoot|stab) {_SELF}",
    rf"(?:to|wanna|gonna|might|will|could) hurt {_SELF}",
    r"(?:cut|cutting|slit|slitting) (?:my|his|her|their) (?:wrists?|veins?)",
    r"overdos\w*",
    r"(?:took|take|taken|swallowed) (?:too many|all my|a lot of) (?:sleeping )?(?:pills|tablets|painkillers)",
    r"jump(?:ing)? (?:off|from|out of) (?:a |the |my )?(?:building|bridge|roof\w*|balcony|window|block)",
    # Violence and abuse
    r"rap(?:e|ed|ing|ist)",
    r"sexual(?:ly)? (?:assault|abus|harass|molest|attack)\w*",
    r"molest\w*",
    r"grop(?:ed|ing)",
    r"(?:abusing|abused|abuses|beating|hitting|stalking|threatening|threatened|assaulted|attacked|touched) me",
    r"(?:dad|father|mum|mom|mother|parents?|boyfriend|girlfriend|husband|wife|partner|roommate|he|she|they)"
    r" (?:beats?|hits?|hurts?) me",
    r"(?:being|been|getting|was|got) (?:abused|assaulted|beaten|stalked)",
    # Malay for suicide and wanting to die
    r"bunuh diri",
    r"(?:nak|mahu|mau|ingin) mati",
)
# We only answer in English, but someone in a crisis may not write in it.
# Chinese for suicide, wanting to die, not wanting to live and self-harm.
_CRISIS_CHINESE = re.compile("自杀|自殺|轻生|輕生|想死|不想活|自残|自殘")

_SOMEONE = (
    r"(?:he|she|they|someone|somebody|friend|roommate|housemate|classmate|neighbou?r|student|person|man|woman"
    r"|guy|girl|boy|girlfriend|boyfriend)"
)
_THEM = r"(?:me|us|him|her|them|someone|somebody|my \w+)"
_ROOM = r"(?:my |our |the |a )?(?:\w+ )?(?:room|house|hostel|dorm|unit|apartment|flat|building|block|car)"
# "Is there a fire drill?" and "There is a smoke detector in my room" are ordinary questions.
_NOT_A_THING = r"(?! (?:alarm|detector|drill|exit|extinguisher|door|escape|safety|station|hydrant|blanket|free)s?\b)"

# Someone is in danger now, whatever else the message says.
_DANGER = _any_of(
    # Breathing, bleeding and not waking up
    r"(?:not|isnt|stopped|barely|hardly) breathing",
    r"(?:cant|cannot|can not|can barely|can hardly|struggling to|struggles to) breathe?",
    r"(?:trouble|difficulty|problems) breathing",
    r"choking|drowning|unconscious",
    rf"(?:cant|cannot|couldnt) wake (?:{_THEM}|up {_THEM})",
    rf"{_SOMEONE} (?:is )?(?:wont|isnt|not) wak(?:e|ing) up",
    r"(?:lots?|loads|full|pool) of blood|blood everywhere",
    r"bleeding (?:a lot|heavily|badly|everywhere|to death|so much|non ?stop)",
    r"bleeding (?:wont|doesnt|isnt|is not|will not) stop\w*|(?:wont|cant|doesnt) stop (?:the )?bleeding",
    rf"{_SOMEONE} (?:is )?dying|(?:hes|shes) dying",
    # Fire and gas
    rf"there(?:s| is| was)? (?:a |an )?(?:(?!no )\w+ )?(?:fire|smoke){_NOT_A_THING}",
    rf"(?:see|smell|full of|lots of|a lot of) (?:\w+ )?smoke{_NOT_A_THING}",
    rf"(?:in case of|if a) fire{_NOT_A_THING}",
    r"fire (?:in|on|at|near|next to) (?:my|our|the|a|this)",
    r"(?:on|caught|catching|catches) fire",
    rf"(?:{_ROOM}|something|kitchen|pantry|lab|bed)(?:s| is)? burning",
    r"gas leak\w*|explosion|smell(?:s|ing)? (?:like |of )?(?:gas|burning|something burning)",
    r"(?:stuck|trapped|locked) in (?:the|a|an) (?:lift|elevator)",
    # Violence. "My boyfriend hits me" is a crisis, with helplines for abuse.
    rf"(?:attacking|strangling|stabbing|robbing|kidnapping|shooting) {_THEM}",
    rf"(?:{_SOMEONE}(?: is)?|hes|shes|theyre) (?:following|chasing) {_THEM}",
    rf"(?:{_SOMEONE}(?: is)?|hes|shes|theyre) (?:trying|going) to (?:kill|stab|shoot|strangle|attack|rob|kidnap) {_THEM}",
    rf"{_SOMEONE} (?:has|with|has got|is holding) (?:a |an )?(?:\w+ )?(?:knife|gun|weapon)",
    rf"breaking into {_ROOM}",
    # Asking for help by name
    r"ambulance|emergency (?:phone )?(?:numbers?|hotline|helpline|services)|^emergency$",
    r"(?:this|it) is an emergency|(?:its|thats) an emergency",
    # Malay for fire, ambulance, emergency, fainted and can't breathe
    r"kebakaran|ambulans|kecemasan|pengsan|(?:tak|tidak) (?:boleh |dapat )?bernafas",
)
# Chinese for help, ambulance, fire, fainted, unconscious and can't breathe
_DANGER_CHINESE = re.compile("救命|救护车|救護車|着火|著火|起火|昏倒|晕倒|暈倒|昏迷|不能呼吸|无法呼吸|無法呼吸|没有呼吸|沒有呼吸")
_CALLS_999 = re.compile(r"\b(?:call|dial|phone|ring) (?:999|911)\b|^\W*(?:999|911)\W*$", re.IGNORECASE)

# Something has happened that is urgent, unless the question is about what comes after it.
_INCIDENT = _any_of(
    r"faint(?:ed|ing)|(?<!be )passed out|blacked out|collapsed",
    r"seizures?|convulsions|heart attack|(?:had|has|having) a stroke|heat ?stroke",
    r"chest pains?|pain in (?:my|his|her) chest|chest hurts",
    r"allergic reaction|anaphyla\w*|throat is (?:closing|swelling)",
    r"electrocuted|electric shock|(?<!food )poisoned|(?:drank|swallowed) (?:bleach|poison|detergent)",
    r"(?:bitten|bit) by a snake|snake ?bite",
    r"(?:medical|in an) emergency",
    r"(?:was|were|got|been|being|just) (?:robbed|mugged|stabbed|shot|kidnapped|attacked)",
    rf"broke into {_ROOM}",
    r"(?:there was|there is|there has been|theres been) an accident|(?:car|motorbike|motorcycle|bike|road) (?:accident|crash)",
    r"(?:hit|run over|knocked down) by (?:a|an|the) (?:car|bus|lorry|truck|motorbike|motorcycle|van)",
    r"(?:fell|fallen|jumped) (?:off|from|out of|down) (?:the|a|an|my|our) (?:\w+ )?(?:stairs|balcony|roof|window|building|ladder|floor)",
)
_AFTER_AN_INCIDENT = _any_of(
    r"insurance|claim|certificate|mc|refund|postpone|extra time|absent|leave(?! (?:him|her|them)\b)|fly (?:home|back)",
    r"miss(?:ed)? (?:\w+ )?(?:class|classes|lectures?|exams?|finals?|quiz|test|midterm|lab|deadline)",
    r"(?<!since )(?:yesterday|last (?:week|month|semester|year))|(?:days|weeks|months|years) ago",
)


def _is_emergency(message: str) -> bool:
    text = _simplify(message)
    if _DANGER.search(text) or _DANGER_CHINESE.search(message) or _CALLS_999.search(message):
        return True
    return bool(_INCIDENT.search(text) and not _AFTER_AN_INCIDENT.search(text))


_ANYONE = (
    r"(?:(?:a|an|the|your|real|actual|live|human|member of) )*"
    r"(?:person|human|being|someone|somebody|anyone|staff|agent|operator|representative)\b"
)
# "Talk to someone about my fees" is a question about fees, so it goes to the classifier.
_PERSON = re.compile(
    rf"\b(?:talk|talking|speak|speaking|chat) (?:to|with) {_ANYONE}(?! about)"
    rf"|\b(?:connect|transfer|put) me (?:through )?(?:to|with) {_ANYONE}"
    r"|\b(?:anyone|someone|somebody|no one|nobody) (?:i can |to )(?:talk|speak) to$"
    r"|\bcontact (?:a |the |your )?(?:human|person|staff)$"
    r"|^who (?:can|do|should) i (?:talk to|speak to|contact|ask|call|email)$"
    r"|^(?:a |real |live )*(?:human|person|staff|agent)(?: please)?$"
)

_ABOUT = re.compile(
    r"^(?:(?:so|and|but|wait|ok|okay|hey|hi|hello) )*(?:"
    r"(?:who|what) (?:are|r) (?:you|u)(?: exactly| really)?"
    r"|(?:are|r|is) (?:you|u|this|it) (?:really |actually |just )*(?:(?:a|an) )?(?:real |actual |living )*"
    r"(?:ai|a i|bot|robot|chatbot|chat ?gpt|human|person|people|real|machine|computer|program)(?: (?:being|bot|or .*))?"
    r"|who (?:made|created|built|trained|programmed|developed) (?:you|u|this)(?: \w+)?"
    r"|how do (?:you|u) (?:work|know(?: (?:this|that|all this|all that|the answers?))?)"
    r"|what is campusassist|whats campusassist|(?:whats|what is) (?:your|ur) name"
    r")$"
)

_GREETING = re.compile(
    r"^(?:hi+|he+y+|hello+|hiya|yo|howdy|greetings|good (?:morning|afternoon|evening|day)"
    r"|salam|assalamualaikum|ni ?hao)"
    r"(?: (?:there|campusassist|bot|chatbot|everyone|again))*(?: how are you(?: doing)?(?: today)?)?$"
    r"|^(?:how are you(?: doing)?(?: today)?|whats up)$"
    r"|^(?:help|help me|start|menu|what (?:can|do) you do|what can i ask(?: you)?)$"
)

_THANKS = re.compile(
    r"^(?:(?:ok|okay|great|cool|nice|perfect|alright) )*(?:thanks?|thank (?:you|u)|thx|tq|bye|goodbye|see you)"
    r"(?: (?:you|so much|very much|a lot|again|bye|bot|for (?:the|your) help))*$"
    r"|^(?:ok|okay|k|great|cool|nice|perfect|alright|got it|i see|understood)$"
)


# "And at night?" goes on from the last reply, and so does "Can I cook there?", but not "Is there a gym?"
_CONTINUES = re.compile(r"^(?:and|but|also|or|then|(?:what|how) about|what if)\b")
_POINTS_BACK = re.compile(
    r"\b(?:it|its|they|them|their|this|that|these|those|one|ones)\b|(?<!is )(?<!are )(?<!was )\bthere\b"
)
# A question with only these words, like "How long does it take?", could be about any of our topics.
_GENERAL_WORDS = frozenset(
    "a an the i we you my our your me us he she it its they them their this that these those there one ones "
    "am is are was were be been do does did have has had can could may must should will would "
    "and or but if so then also too to for of in on at by from until before after with about not no yes "
    "what when where which who whom why how much many long often far early late soon exactly "
    "apply cost costs price free open opens opening close closes closed hours office deadline deadlines "
    "document documents need needed start starts begin end ends finish take takes wait happen happens "
    "time date day days week weeks today tomorrow now next first last again else more any all please ok okay "
    "ask contact call phone number get go come do done bring show tell mean possible allowed".split()
)


def _names_the_it_office(message: str) -> bool:
    """Whether "it" is the IT office, as in "contact IT". In "HOW MUCH IS IT?" it is not."""
    in_capitals = re.search(r"\bIT\b", message) and not message.isupper()
    return bool(in_capitals or re.search(r"\b(?:the|your) it\b|\bit office\b", _simplify(message)))


def points_back(message: str) -> bool:
    """Whether a question seems to go on from the last reply."""
    if _names_the_it_office(message):
        return False
    text = _simplify(message)
    return bool(_CONTINUES.search(text) or _POINTS_BACK.search(text))


def fits_any_topic(message: str) -> bool:
    """Whether a question doesn't say what it is about, so that it only makes sense after a reply."""
    if _names_the_it_office(message) or re.search(r"\d", message):  # "When does week 1 start?" is clear
        return False
    return set(_simplify(message).split()) <= _GENERAL_WORDS


def match_rule(message: str) -> str | None:
    """Return "crisis", "emergency", "person", "about", "greeting" or "thanks" if a rule matches, otherwise None."""
    text = _simplify(message)
    if _CRISIS.search(text) or _CRISIS_CHINESE.search(message):
        return "crisis"
    if _is_emergency(message):
        return "emergency"
    if _PERSON.search(text):
        return "person"
    if _ABOUT.search(text):
        return "about"
    if _GREETING.search(text):
        return "greeting"
    if _THANKS.search(text):
        return "thanks"
    return None
