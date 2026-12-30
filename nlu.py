"""Intent detection for caller utterances.

Routing is two-layered.  Deterministic keyword rules run first, so the
phrasings they already cover keep behaving exactly as before.  When no
rule matches, the local Naive Bayes classifier in ``ml_classifier.py``
(trained on bundled English, Marathi and Hindi examples) gets a chance:
its intent is used only when its confidence clears
:data:`ML_CONFIDENCE_THRESHOLD`, otherwise the utterance stays
``unknown``.  Either way the classifier's prediction, confidence,
per-intent probabilities and language guess ride along on the result.
"""

import re
from dataclasses import dataclass, field

import ml_classifier


ORDER_ID_PATTERN = re.compile(r"\bORD\d+\b", re.IGNORECASE)

# Below this posterior probability the classifier is treated as unsure
# and the utterance falls back to "unknown" instead of being misrouted.
ML_CONFIDENCE_THRESHOLD = 0.30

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
    # Classifier output for the same utterance, whichever layer routed it.
    # ``ml_intent`` is the classifier's own pick, which may differ from
    # ``name`` when a keyword rule routed the utterance.
    ml_intent: str = "unknown"
    confidence: float = 0.0
    probabilities: dict = field(default_factory=dict)
    language: str = "unknown"
    language_confidence: float = 0.0
    source: str = "rules"  # "rules", "ml" or "fallback"

    @property
    def needs_order_id(self):
        """True for intents that act on one specific order."""
        return self.name in ("order_status", "refund", "address_change", "cancel")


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
    is overwhelmingly what a caller means by it.  Other unmatched
    utterances go to the classifier (see the module docstring), which is
    how Marathi and Hindi phrasings such as "maza order kuthe ahe" route.
    """
    cleaned = (text or "").strip()
    if not cleaned:
        return Intent(name="empty", source="fallback")
    lowered = cleaned.lower()
    order_id = extract_order_id(cleaned)
    prediction = ml_classifier.classify_intent(cleaned)
    common = {
        "order_id": order_id,
        "ml_intent": prediction.intent,
        "confidence": prediction.confidence,
        "probabilities": prediction.probabilities,
        "language": prediction.language,
        "language_confidence": prediction.language_confidence,
    }
    for name, keywords in INTENT_KEYWORDS:
        matched = [word for word in keywords if _keyword_matches(lowered, word)]
        if matched:
            return Intent(name=name, matched=matched, source="rules", **common)
    # The classifier runs before the bare-order-id fallback so that
    # "cancel ORD200" routes to cancel, not order status.  A bare
    # "ORD100 please" scores well under the threshold, so it still
    # falls through to the order-status reading below.
    if prediction.intent != "unknown" and (
        prediction.confidence >= ML_CONFIDENCE_THRESHOLD
    ):
        return Intent(name=prediction.intent, matched=[], source="ml", **common)
    if order_id is not None:
        return Intent(
            name="order_status", matched=["order id"], source="rules", **common
        )
    return Intent(name="unknown", source="fallback", **common)
