"""Intent detection for caller utterances.

This is a small keyword router rather than a trained model.  That keeps
the demo dependency free and makes every routing decision easy to explain
and to test: given an utterance, :func:`detect_intent` always returns the
same intent, the order id it found (if any) and the words that matched.
"""

import re
from dataclasses import dataclass, field


ORDER_ID_PATTERN = re.compile(r"\bORD\d+\b", re.IGNORECASE)

# Checked in order, so a request that mentions several topics is routed to
# the most specific one.  Asking for a person wins over everything else:
# a caller who wants a human should not be kept in a menu.
INTENT_KEYWORDS = (
    (
        "human_handoff",
        (
            "human",
            "agent",
            "representative",
            "real person",
            "talk to someone",
            "customer care",
            "escalate",
            "supervisor",
        ),
    ),
    (
        "address_change",
        (
            "change address",
            "change my address",
            "change the address",
            "update address",
            "update the address",
            "update my address",
            "new address",
            "deliver to a different",
            "wrong address",
            "address change",
        ),
    ),
    (
        "refund",
        (
            "refund",
            "money back",
            "return my money",
            "cancel and refund",
            "reimburse",
        ),
    ),
    (
        "order_status",
        (
            "where is",
            "order status",
            "track",
            "tracking",
            "when will",
            "delivery date",
            "eta",
            "arrive",
            "shipped",
            "status of",
        ),
    ),
    (
        "help",
        (
            "help",
            "what can you do",
            "options",
            "menu",
        ),
    ),
    (
        "goodbye",
        (
            "bye",
            "goodbye",
            "that is all",
            "that's all",
            "thank you",
            "thanks",
        ),
    ),
    (
        "greeting",
        (
            "hi",
            "hello",
            "hey",
            "good morning",
            "good afternoon",
            "good evening",
            "namaste",
        ),
    ),
)


@dataclass
class Intent:
    """The result of reading one utterance."""

    name: str
    order_id: str = None
    matched: list = field(default_factory=list)

    @property
    def needs_order_id(self):
        """True for intents that act on one specific order."""
        return self.name in ("order_status", "refund", "address_change")


def extract_order_id(text):
    """Return the first order id in ``text`` in upper case, or None."""
    if not text:
        return None
    match = ORDER_ID_PATTERN.search(str(text))
    if match is None:
        return None
    return match.group().upper()


def _keyword_matches(lowered, keyword):
    """Match a keyword on word boundaries where it is a single word.

    Plain substring matching would treat the "hi" inside "this" as a
    greeting, so single words need boundaries.  Phrases are distinctive
    enough to match as substrings.
    """
    if " " in keyword:
        return keyword in lowered
    return re.search(r"\b{}\b".format(re.escape(keyword)), lowered) is not None


def detect_intent(text):
    """Classify ``text`` and pull out any order id it mentions.

    An utterance that names an order but uses no known keyword, such as
    "ORD100 please", is treated as an order status question, because that
    is overwhelmingly what a caller means by it.
    """
    cleaned = (text or "").strip()
    if not cleaned:
        return Intent(name="empty")
    lowered = cleaned.lower()
    order_id = extract_order_id(cleaned)
    for name, keywords in INTENT_KEYWORDS:
        matched = [word for word in keywords if _keyword_matches(lowered, word)]
        if matched:
            return Intent(name=name, order_id=order_id, matched=matched)
    if order_id is not None:
        return Intent(name="order_status", order_id=order_id, matched=["order id"])
    return Intent(name="unknown", order_id=order_id)
