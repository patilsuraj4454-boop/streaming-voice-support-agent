"""Local multinomial Naive Bayes intent classifier, built from scratch.

Only the Python standard library is used.  A small labelled training set
is bundled below, covering English, Marathi (Roman and Devanagari
script) and Hindi (Roman and Devanagari script).  Two models are trained
from the same examples: one predicts the caller's intent, the other
guesses the language.  Both are plain multinomial Naive Bayes over word
unigrams and bigrams with Laplace (add-alpha) smoothing, computed in
log space so long utterances do not underflow.

The classifier is deliberately small and inspectable: every count it
learned can be read back from the model, and retraining is just a matter
of adding labelled examples to ``TRAINING_EXAMPLES``.
"""

import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field

__all__ = [
    "INTENTS",
    "LANGUAGES",
    "TRAINING_EXAMPLES",
    "MultinomialNaiveBayes",
    "IntentClassifier",
    "Prediction",
    "classify_intent",
    "tokenize",
]

# Intent names match the routing names already used by nlu.py/agent.py,
# plus "cancel" and "complaint" for requests the keyword rules did not
# cover.
INTENTS = (
    "greeting",
    "goodbye",
    "help",
    "order_status",
    "refund",
    "address_change",
    "cancel",
    "complaint",
    "human_handoff",
)

LANGUAGES = {"en": "English", "mr": "Marathi", "hi": "Hindi"}

# Each row is (text, intent, language).  Every intent has examples in
# English, Marathi Roman, Marathi Devanagari, Hindi Roman and Hindi
# Devanagari, in roughly equal numbers so no intent wins on prior alone.
# These are hand-written sample utterances for a support line, not data
# collected from real callers.
TRAINING_EXAMPLES = (
    # greeting
    ("hello there", "greeting", "en"),
    ("hi good morning", "greeting", "en"),
    ("good evening hello", "greeting", "en"),
    ("namaskar tumhi kase aahat", "greeting", "mr"),
    ("namaskar shubh sakal", "greeting", "mr"),
    ("नमस्कार तुम्ही कसे आहात", "greeting", "mr"),
    ("नमस्कार शुभ सकाळ", "greeting", "mr"),
    ("namaste aap kaise hain", "greeting", "hi"),
    ("namaste shubh prabhat", "greeting", "hi"),
    ("नमस्ते आप कैसे हैं", "greeting", "hi"),
    ("नमस्ते शुभ प्रभात", "greeting", "hi"),
    # goodbye
    ("thank you goodbye", "goodbye", "en"),
    ("thanks bye that is all", "goodbye", "en"),
    ("goodbye see you later", "goodbye", "en"),
    ("dhanyavad nirop gheto", "goodbye", "mr"),
    ("khup dhanyavad punha bhetu", "goodbye", "mr"),
    ("धन्यवाद निरोप घेतो", "goodbye", "mr"),
    ("खूप धन्यवाद पुन्हा भेटू", "goodbye", "mr"),
    ("dhanyavad alvida", "goodbye", "hi"),
    ("bahut dhanyavad phir milenge", "goodbye", "hi"),
    ("धन्यवाद अलविदा", "goodbye", "hi"),
    ("बहुत धन्यवाद फिर मिलेंगे", "goodbye", "hi"),
    # help
    ("help me please", "help", "en"),
    ("what can you do for me", "help", "en"),
    ("show me the options menu", "help", "en"),
    ("mala tumchi madat pahije", "help", "mr"),
    ("tumhi kay madat karu shakta", "help", "mr"),
    ("मला तुमची मदत पाहिजे", "help", "mr"),
    ("तुम्ही काय मदत करू शकता", "help", "mr"),
    ("mujhe aapki madad chahiye", "help", "hi"),
    ("aap kya madad kar sakte hain", "help", "hi"),
    ("मुझे आपकी मदद चाहिए", "help", "hi"),
    ("आप क्या मदद कर सकते हैं", "help", "hi"),
    # order_status
    ("where is my order", "order_status", "en"),
    ("track my order delivery status", "order_status", "en"),
    ("when will my parcel arrive", "order_status", "en"),
    ("maza order kuthe ahe", "order_status", "mr"),
    ("maze parcel kadhi yenar ahe", "order_status", "mr"),
    ("माझा ऑर्डर कुठे आहे", "order_status", "mr"),
    ("माझे पार्सल कधी येणार आहे", "order_status", "mr"),
    ("mera order kahan hai", "order_status", "hi"),
    ("mera parcel kab aayega", "order_status", "hi"),
    ("मेरा ऑर्डर कहाँ है", "order_status", "hi"),
    ("मेरा पार्सल कब आएगा", "order_status", "hi"),
    # refund
    ("I want a refund for my order", "refund", "en"),
    ("please return my money", "refund", "en"),
    ("refund the payment to my account", "refund", "en"),
    ("mala refund hava ahe", "refund", "mr"),
    ("maze paise parat dya", "refund", "mr"),
    ("मला रिफंड हवा आहे", "refund", "mr"),
    ("माझे पैसे परत द्या", "refund", "mr"),
    ("mujhe refund chahiye", "refund", "hi"),
    ("mere paise wapas karo", "refund", "hi"),
    ("मुझे रिफंड चाहिए", "refund", "hi"),
    ("मेरे पैसे वापस करो", "refund", "hi"),
    # address_change
    ("change my delivery address", "address_change", "en"),
    ("update the address for my order", "address_change", "en"),
    ("deliver to a new address please", "address_change", "en"),
    ("maza patta badla", "address_change", "mr"),
    ("delivery cha patta badlun dya", "address_change", "mr"),
    ("माझा पत्ता बदला", "address_change", "mr"),
    ("डिलिव्हरीचा पत्ता बदलून द्या", "address_change", "mr"),
    ("mera pata badal dijiye", "address_change", "hi"),
    ("delivery ka pata badlo", "address_change", "hi"),
    ("मेरा पता बदल दीजिए", "address_change", "hi"),
    ("डिलीवरी का पता बदलो", "address_change", "hi"),
    # cancel
    ("cancel my order please", "cancel", "en"),
    ("I want to cancel this order", "cancel", "en"),
    ("stop and cancel my order", "cancel", "en"),
    ("maza order cancel kara", "cancel", "mr"),
    ("hi order radda kara", "cancel", "mr"),
    ("माझा ऑर्डर रद्द करा", "cancel", "mr"),
    ("ही ऑर्डर रद्द करा", "cancel", "mr"),
    ("mera order cancel karo", "cancel", "hi"),
    ("yeh order radd karo", "cancel", "hi"),
    ("मेरा ऑर्डर रद्द करो", "cancel", "hi"),
    ("यह ऑर्डर रद्द करो", "cancel", "hi"),
    # complaint
    ("this service is terrible", "complaint", "en"),
    ("I am very unhappy with the quality", "complaint", "en"),
    ("worst experience very bad service", "complaint", "en"),
    ("hi seva khup vait ahe", "complaint", "mr"),
    ("mala khup tras zala takrar ahe", "complaint", "mr"),
    ("ही सेवा खूप वाईट आहे", "complaint", "mr"),
    ("मला खूप त्रास झाला तक्रार आहे", "complaint", "mr"),
    ("yeh seva bahut kharab hai", "complaint", "hi"),
    ("mujhe bahut pareshani hui shikayat hai", "complaint", "hi"),
    ("यह सेवा बहुत खराब है", "complaint", "hi"),
    ("मुझे बहुत परेशानी हुई शिकायत है", "complaint", "hi"),
    # human_handoff
    ("talk to a human agent", "human_handoff", "en"),
    ("connect me to customer care representative", "human_handoff", "en"),
    ("I want a real person supervisor", "human_handoff", "en"),
    ("mala manasashi bolaycha ahe", "human_handoff", "mr"),
    ("adhikaryashi bolaycha ahe mala", "human_handoff", "mr"),
    ("मला माणसाशी बोलायचं आहे", "human_handoff", "mr"),
    ("अधिकाऱ्याशी बोलायचं आहे", "human_handoff", "mr"),
    ("mujhe insaan se baat karni hai", "human_handoff", "hi"),
    ("adhikari se baat karao", "human_handoff", "hi"),
    ("मुझे इंसान से बात करनी है", "human_handoff", "hi"),
    ("अधिकारी से बात कराओ", "human_handoff", "hi"),
)

# Letters plus the Devanagari block, so combining vowel signs stay
# attached to their base letter instead of splitting a word apart.
_TOKEN_RE = re.compile(r"(?:[^\W\d_]|[ऀ-ॿ])+", re.UNICODE)
_ORDER_ID_RE = re.compile(r"\bord\d+\b", re.IGNORECASE)


def tokenize(text):
    """Split ``text`` into lower-case word tokens.

    Order ids collapse to the single token ``ord`` so a specific id
    never becomes a memorised feature, and digits/punctuation drop out.
    """
    cleaned = _ORDER_ID_RE.sub(" ord ", str(text or "").lower())
    return _TOKEN_RE.findall(cleaned)


def _features(tokens):
    """Word unigrams plus adjacent bigrams, as a multiset."""
    features = list(tokens)
    features.extend(
        "{} {}".format(first, second)
        for first, second in zip(tokens, tokens[1:])
    )
    return features


class MultinomialNaiveBayes:
    """Multinomial Naive Bayes over word counts, from scratch.

    ``alpha`` is the Laplace smoothing strength.  ``uniform_prior``
    gives every label the same prior instead of the training frequency,
    which suits the language model where script variants would
    otherwise skew the counts.
    """

    def __init__(self, alpha=1.0, uniform_prior=False):
        if alpha <= 0:
            raise ValueError("alpha must be positive")
        self.alpha = float(alpha)
        self.uniform_prior = uniform_prior
        self.labels = []
        self.vocabulary = set()
        self._doc_counts = Counter()
        self._feature_counts = defaultdict(Counter)
        self._feature_totals = Counter()

    def fit(self, texts, labels):
        """Learn feature counts from parallel ``texts``/``labels``."""
        texts = list(texts)
        labels = list(labels)
        if len(texts) != len(labels) or not texts:
            raise ValueError("texts and labels must be non-empty and equal length")
        self.labels = sorted(set(labels))
        self.vocabulary = set()
        self._doc_counts = Counter()
        self._feature_counts = defaultdict(Counter)
        self._feature_totals = Counter()
        for text, label in zip(texts, labels):
            self._doc_counts[label] += 1
            for feature in _features(tokenize(text)):
                self.vocabulary.add(feature)
                self._feature_counts[label][feature] += 1
                self._feature_totals[label] += 1
        return self

    def known_feature_count(self, text):
        """How many features of ``text`` appeared during training."""
        return sum(
            1 for feature in _features(tokenize(text)) if feature in self.vocabulary
        )

    def predict_proba(self, text):
        """Return ``{label: probability}`` for ``text``, best first.

        Probabilities are the normalised posterior over labels; they
        always sum to 1.  Unseen words are handled by smoothing rather
        than zeroing a label out.
        """
        if not self.labels:
            raise ValueError("model has not been fitted yet")
        features = Counter(_features(tokenize(text)))
        total_docs = sum(self._doc_counts.values())
        vocab_size = len(self.vocabulary)
        log_scores = {}
        for label in self.labels:
            if self.uniform_prior:
                score = -math.log(len(self.labels))
            else:
                score = math.log(self._doc_counts[label] / total_docs)
            denominator = self._feature_totals[label] + self.alpha * vocab_size
            counts = self._feature_counts[label]
            for feature, count in features.items():
                likelihood = (counts.get(feature, 0) + self.alpha) / denominator
                score += count * math.log(likelihood)
            log_scores[label] = score
        # Softmax over log scores, shifted for numerical stability.
        peak = max(log_scores.values())
        weights = {
            label: math.exp(score - peak) for label, score in log_scores.items()
        }
        total = sum(weights.values())
        probabilities = {label: weight / total for label, weight in weights.items()}
        return dict(
            sorted(probabilities.items(), key=lambda item: item[1], reverse=True)
        )

    def predict(self, text):
        """Return ``(best_label, its_probability)`` for ``text``."""
        probabilities = self.predict_proba(text)
        label = next(iter(probabilities))
        return label, probabilities[label]


@dataclass
class Prediction:
    """One classification result, ready to serialise."""

    intent: str
    confidence: float
    probabilities: dict = field(default_factory=dict)
    language: str = "unknown"
    language_confidence: float = 0.0

    def to_dict(self):
        return {
            "intent": self.intent,
            "confidence": round(self.confidence, 6),
            "probabilities": {
                label: round(probability, 6)
                for label, probability in self.probabilities.items()
            },
            "language": self.language,
            "language_name": LANGUAGES.get(self.language, "unknown"),
            "language_confidence": round(self.language_confidence, 6),
        }


class IntentClassifier:
    """Intent plus language prediction trained on labelled examples."""

    def __init__(self, examples=TRAINING_EXAMPLES, alpha=1.0):
        examples = list(examples)
        texts = [row[0] for row in examples]
        self.intent_model = MultinomialNaiveBayes(alpha=alpha).fit(
            texts, [row[1] for row in examples]
        )
        self.language_model = MultinomialNaiveBayes(
            alpha=alpha, uniform_prior=True
        ).fit(texts, [row[2] for row in examples])
        self.training_size = len(examples)

    def classify(self, text):
        """Classify ``text`` into a :class:`Prediction`.

        Text with no word the model has ever seen returns intent and
        language ``unknown`` with zero confidence, rather than a
        confident-sounding guess built only on priors and smoothing.
        """
        if not tokenize(text) or self.intent_model.known_feature_count(text) == 0:
            return Prediction(intent="unknown", confidence=0.0, probabilities={})
        probabilities = self.intent_model.predict_proba(text)
        intent = next(iter(probabilities))
        language, language_confidence = self.language_model.predict(text)
        return Prediction(
            intent=intent,
            confidence=probabilities[intent],
            probabilities=probabilities,
            language=language,
            language_confidence=language_confidence,
        )


_DEFAULT_CLASSIFIER = None


def classify_intent(text):
    """Classify ``text`` with the bundled model, training it once."""
    global _DEFAULT_CLASSIFIER
    if _DEFAULT_CLASSIFIER is None:
        _DEFAULT_CLASSIFIER = IntentClassifier()
    return _DEFAULT_CLASSIFIER.classify(text)
