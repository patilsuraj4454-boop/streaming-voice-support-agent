"""Tests for the local Naive Bayes classifier and its wiring.

The phrase table below is deliberately not copied from the training
examples: each row is a fresh phrasing, so the tests measure whether
the model generalises across English, Marathi and Hindi (Roman and
Devanagari script) rather than memorising its own training set.
"""

import json
import threading
import unittest
import urllib.error
import urllib.request
from collections import Counter

import nlu
from agent import VoiceAgent
from app import create_server
from ml_classifier import (
    INTENTS,
    TRAINING_EXAMPLES,
    IntentClassifier,
    MultinomialNaiveBayes,
    classify_intent,
    tokenize,
)

# (text, expected intent, expected language)
PHRASES = (
    # greeting
    ("hello good afternoon", "greeting", "en"),
    ("namaskar kase aahat", "greeting", "mr"),
    ("नमस्कार कसे आहात", "greeting", "mr"),
    ("namaste kaise hain", "greeting", "hi"),
    ("नमस्ते कैसे हैं", "greeting", "hi"),
    # goodbye
    ("thanks goodbye", "goodbye", "en"),
    ("dhanyavad punha bhetu", "goodbye", "mr"),
    ("धन्यवाद पुन्हा भेटू", "goodbye", "mr"),
    ("dhanyavad phir milenge", "goodbye", "hi"),
    ("धन्यवाद फिर मिलेंगे", "goodbye", "hi"),
    # help
    ("please help me", "help", "en"),
    ("mala madat pahije", "help", "mr"),
    ("मला मदत पाहिजे", "help", "mr"),
    ("mujhe madad chahiye", "help", "hi"),
    ("मुझे मदद चाहिए", "help", "hi"),
    # order_status
    ("where is my parcel", "order_status", "en"),
    ("maza parcel kuthe ahe", "order_status", "mr"),
    ("माझा ऑर्डर कधी येणार आहे", "order_status", "mr"),
    ("mera order kab aayega", "order_status", "hi"),
    ("मेरा पार्सल कहाँ है", "order_status", "hi"),
    # refund
    ("refund my money please", "refund", "en"),
    ("maze paise parat pahijet", "refund", "mr"),
    ("माझे पैसे परत पाहिजेत", "refund", "mr"),
    ("mere paise wapas chahiye", "refund", "hi"),
    ("मेरा रिफंड वापस करो", "refund", "hi"),
    # address_change
    ("change the delivery address", "address_change", "en"),
    ("patta badla please", "address_change", "mr"),
    ("पत्ता बदलून द्या", "address_change", "mr"),
    ("pata badal do", "address_change", "hi"),
    ("पता बदल दीजिए", "address_change", "hi"),
    # cancel
    ("cancel this order", "cancel", "en"),
    ("order radda kara", "cancel", "mr"),
    ("ऑर्डर रद्द करा", "cancel", "mr"),
    ("order radd karo", "cancel", "hi"),
    ("ऑर्डर रद्द करो", "cancel", "hi"),
    # complaint
    ("very bad service complaint", "complaint", "en"),
    ("seva khup vait takrar", "complaint", "mr"),
    ("सेवा खूप वाईट तक्रार आहे", "complaint", "mr"),
    ("seva bahut kharab shikayat", "complaint", "hi"),
    ("सेवा बहुत खराब शिकायत है", "complaint", "hi"),
    # human_handoff
    ("connect me to a human", "human_handoff", "en"),
    ("manasashi bolaycha ahe", "human_handoff", "mr"),
    ("माणसाशी बोलायचं आहे", "human_handoff", "mr"),
    ("insaan se baat karni hai", "human_handoff", "hi"),
    ("इंसान से बात करनी है", "human_handoff", "hi"),
)


class ClassifierPhraseTests(unittest.TestCase):
    def test_every_intent_in_marathi_hindi_and_english(self):
        covered = {(intent, language) for _, intent, language in PHRASES}
        for intent in INTENTS:
            for language in ("en", "mr", "hi"):
                self.assertIn((intent, language), covered)
        for text, intent, language in PHRASES:
            with self.subTest(text=text):
                prediction = classify_intent(text)
                self.assertEqual(prediction.intent, intent)
                self.assertEqual(prediction.language, language)

    def test_confidence_and_probabilities(self):
        for text, intent, _ in PHRASES:
            with self.subTest(text=text):
                prediction = classify_intent(text)
                self.assertEqual(set(prediction.probabilities), set(INTENTS))
                self.assertAlmostEqual(
                    sum(prediction.probabilities.values()), 1.0, places=6
                )
                self.assertEqual(
                    prediction.confidence, prediction.probabilities[intent]
                )
                self.assertEqual(
                    prediction.confidence, max(prediction.probabilities.values())
                )
                # Better than guessing uniformly among the intents.
                self.assertGreater(prediction.confidence, 1.0 / len(INTENTS))
                self.assertLessEqual(prediction.confidence, 1.0)
                self.assertGreater(prediction.language_confidence, 0.5)

    def test_strong_phrase_is_confident(self):
        prediction = classify_intent("maza order kuthe ahe")
        self.assertEqual(prediction.intent, "order_status")
        self.assertGreater(prediction.confidence, 0.8)

    def test_unknown_and_empty_text(self):
        for text in ("", "   ", "purple monkey", "12345"):
            with self.subTest(text=text):
                prediction = classify_intent(text)
                self.assertEqual(prediction.intent, "unknown")
                self.assertEqual(prediction.confidence, 0.0)
                self.assertEqual(prediction.language, "unknown")

    def test_prediction_dict_shape(self):
        body = classify_intent("mera parcel kahan hai").to_dict()
        self.assertEqual(body["intent"], "order_status")
        self.assertEqual(body["language"], "hi")
        self.assertEqual(body["language_name"], "Hindi")
        self.assertIn("refund", body["probabilities"])


class TrainingDataTests(unittest.TestCase):
    def test_training_set_is_balanced_and_trilingual(self):
        by_intent = Counter(intent for _, intent, _ in TRAINING_EXAMPLES)
        self.assertEqual(set(by_intent), set(INTENTS))
        self.assertEqual(len(set(by_intent.values())), 1)  # equal per intent
        pairs = {(intent, language) for _, intent, language in TRAINING_EXAMPLES}
        for intent in INTENTS:
            for language in ("en", "mr", "hi"):
                self.assertIn((intent, language), pairs)
        # Both scripts are present for Marathi and Hindi.
        devanagari = [
            text
            for text, _, language in TRAINING_EXAMPLES
            if language in ("mr", "hi")
            and any("ऀ" <= char <= "ॿ" for char in text)
        ]
        roman = [
            text
            for text, _, language in TRAINING_EXAMPLES
            if language in ("mr", "hi") and text.isascii()
        ]
        self.assertTrue(devanagari)
        self.assertTrue(roman)

    def test_tokenize_keeps_devanagari_words_whole(self):
        self.assertEqual(
            tokenize("माझा ऑर्डर कुठे आहे? ORD100"),
            ["माझा", "ऑर्डर", "कुठे", "आहे", "ord"],
        )


class NaiveBayesUnitTests(unittest.TestCase):
    def test_fit_and_predict_on_tiny_corpus(self):
        model = MultinomialNaiveBayes().fit(
            ["red apple sweet", "red cherry sweet", "blue ocean deep"],
            ["fruit", "fruit", "sea"],
        )
        label, probability = model.predict("sweet red apple")
        self.assertEqual(label, "fruit")
        self.assertGreater(probability, 0.5)
        self.assertAlmostEqual(sum(model.predict_proba("blue").values()), 1.0)

    def test_unfitted_and_bad_input_raise(self):
        with self.assertRaises(ValueError):
            MultinomialNaiveBayes().predict("hello")
        with self.assertRaises(ValueError):
            MultinomialNaiveBayes(alpha=0)
        with self.assertRaises(ValueError):
            MultinomialNaiveBayes().fit(["one"], ["a", "b"])

    def test_custom_classifier_training(self):
        classifier = IntentClassifier(
            examples=[
                ("hello friend", "greeting", "en"),
                ("namaskar mitra", "greeting", "mr"),
                ("where parcel", "order_status", "en"),
                ("parcel kuthe", "order_status", "mr"),
            ]
        )
        self.assertEqual(classifier.training_size, 4)
        self.assertEqual(classifier.classify("namaskar").language, "mr")


class NluWiringTests(unittest.TestCase):
    def test_marathi_and_hindi_route_through_classifier(self):
        intent = nlu.detect_intent("maza order kuthe ahe ORD100")
        self.assertEqual(intent.name, "order_status")
        self.assertEqual(intent.source, "ml")
        self.assertEqual(intent.order_id, "ORD100")
        self.assertEqual(intent.language, "mr")
        self.assertGreater(intent.confidence, nlu.ML_CONFIDENCE_THRESHOLD)

        intent = nlu.detect_intent("मेरे पैसे वापस करो")
        self.assertEqual(intent.name, "refund")
        self.assertEqual(intent.language, "hi")

    def test_keyword_rules_still_win(self):
        intent = nlu.detect_intent("refund for ORD100, let me talk to a human")
        self.assertEqual(intent.name, "human_handoff")
        self.assertEqual(intent.source, "rules")
        # The classifier output still rides along for inspection.
        self.assertIn(intent.ml_intent, INTENTS)
        self.assertTrue(intent.probabilities)

    def test_bare_order_id_and_low_confidence_fall_back(self):
        self.assertEqual(nlu.detect_intent("ORD100 please").name, "order_status")
        self.assertEqual(nlu.detect_intent("this is broken").name, "unknown")
        self.assertEqual(nlu.detect_intent("purple monkey").name, "unknown")
        self.assertEqual(nlu.detect_intent("").name, "empty")

    def test_cancel_with_order_id_is_not_order_status(self):
        intent = nlu.detect_intent("cancel ORD200")
        self.assertEqual(intent.name, "cancel")
        self.assertTrue(intent.needs_order_id)


class AgentWiringTests(unittest.TestCase):
    def test_chat_result_carries_ml_intent(self):
        result = VoiceAgent().handle("maza order kuthe ahe ORD100")
        self.assertEqual(result["intent"], "order_status")
        self.assertEqual(result["tool"], "tool:order_status")
        ml = result["ml_intent"]
        self.assertEqual(ml["intent"], "order_status")
        self.assertEqual(ml["language"], "mr")
        self.assertEqual(ml["source"], "ml")
        self.assertAlmostEqual(sum(ml["probabilities"].values()), 1.0, places=5)

    def test_cancel_and_complaint_turns(self):
        agent = VoiceAgent()
        result = agent.handle("cancel ORD200")
        self.assertEqual(result["tool"], "tool:cancel")
        self.assertEqual(agent.store.get("ORD200").status, "cancelled")
        result = agent.handle("this service is terrible")
        self.assertEqual(result["intent"], "complaint")
        self.assertEqual(result["tool"], "tool:complaint")
        self.assertIn("sorry", result["reply"].lower())


class IntentApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = create_server("127.0.0.1", 0)
        cls.base = "http://127.0.0.1:{}".format(cls.server.server_address[1])
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def request(self, path, payload=None):
        data = None
        headers = {}
        if payload is not None:
            data = json.dumps(payload).encode("utf-8")
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(self.base + path, data=data, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=5) as response:
                return response.status, json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as error:
            return error.code, json.loads(error.read().decode("utf-8"))

    def test_intent_endpoint_marathi_hindi_english(self):
        cases = (
            ("where is my order", "order_status", "en"),
            ("maze paise parat dya", "refund", "mr"),
            ("मेरा पता बदल दीजिए", "address_change", "hi"),
        )
        for text, intent, language in cases:
            with self.subTest(text=text):
                status, body = self.request("/api/intent", {"text": text})
                self.assertEqual(status, 200)
                self.assertEqual(body["intent"], intent)
                self.assertEqual(body["language"], language)
                self.assertGreater(body["confidence"], 0.3)
                self.assertAlmostEqual(
                    sum(body["probabilities"].values()), 1.0, places=5
                )
                self.assertIn("routed_intent", body)
                self.assertIn("source", body)

    def test_intent_endpoint_validation_and_unknown(self):
        status, _ = self.request("/api/intent", {"text": "  "})
        self.assertEqual(status, 400)
        status, body = self.request("/api/intent", {"text": "purple monkey"})
        self.assertEqual(status, 200)
        self.assertEqual(body["intent"], "unknown")
        self.assertEqual(body["confidence"], 0.0)

    def test_chat_response_includes_ml_intent(self):
        status, body = self.request(
            "/api/chat",
            {"message": "mera order kahan hai ORD100", "session_id": "ml-test"},
        )
        self.assertEqual(status, 200)
        self.assertEqual(body["intent"], "order_status")
        self.assertEqual(body["ml_intent"]["language"], "hi")
        self.assertIn("probabilities", body["ml_intent"])


if __name__ == "__main__":
    unittest.main()
