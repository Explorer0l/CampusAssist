"""Fixed rules around the classifier: crisis, talk to a person, small talk and follow-up questions.

The crisis rule comes first and never depends on the model. When in doubt it says yes: showing
helplines to someone who is joking does no harm, but missing someone who needs them does.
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
    """Return "crisis", "person", "about", "greeting" or "thanks" if a rule matches, otherwise None."""
    text = _simplify(message)
    if _CRISIS.search(text) or _CRISIS_CHINESE.search(message):
        return "crisis"
    if _PERSON.search(text):
        return "person"
    if _ABOUT.search(text):
        return "about"
    if _GREETING.search(text):
        return "greeting"
    if _THANKS.search(text):
        return "thanks"
    return None
