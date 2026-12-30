"""Tests for the voice support agent and its modules.

Run from this directory with::

    python3 -m unittest -v
"""

import unittest

import nlu
import pii
import tools
import tts
from agent import VoiceAgent, mask_pii
from latency import LatencyProfiler
from orders import Order, OrderStore


class PiiMaskingTests(unittest.TestCase):
    def test_masks_phone_email_and_pan(self):
        masked = mask_pii("call 9876543210 mail a@b.com pan ABCDE1234F")
        self.assertNotIn("9876543210", masked)
        self.assertIn("[PHONE]", masked)
        self.assertIn("[EMAIL]", masked)
        self.assertIn("[PAN]", masked)

    def test_masks_aadhaar_with_spaces(self):
        masked = mask_pii("my aadhaar is 1234 5678 9012")
        self.assertEqual(masked, "my aadhaar is [AADHAAR]")

    def test_masks_card_before_shorter_patterns(self):
        masked = mask_pii("card 4111 1111 1111 1111 please")
        self.assertIn("[CARD]", masked)
        self.assertNotIn("4111", masked)

    def test_masks_upi_and_ifsc(self):
        masked = mask_pii("pay suraj@okhdfcbank ifsc HDFC0001234")
        self.assertIn("[UPI]", masked)
        self.assertIn("[IFSC]", masked)

    def test_masks_phone_with_country_code(self):
        self.assertEqual(mask_pii("call +91 9876543210"), "call [PHONE]")

    def test_leaves_order_ids_alone(self):
        self.assertEqual(mask_pii("where is ORD100?"), "where is ORD100?")

    def test_empty_input(self):
        self.assertEqual(mask_pii(""), "")
        self.assertEqual(mask_pii(None), "")

    def test_find_pii_types_reports_kinds_only(self):
        kinds = pii.find_pii_types("call 9876543210 or mail a@b.com")
        self.assertEqual(kinds, ["[EMAIL]", "[PHONE]"])
        self.assertTrue(pii.contains_pii("call 9876543210"))
        self.assertFalse(pii.contains_pii("where is ORD100?"))


class IntentTests(unittest.TestCase):
    def test_extracts_order_id_case_insensitively(self):
        self.assertEqual(nlu.extract_order_id("about ord200 please"), "ORD200")
        self.assertIsNone(nlu.extract_order_id("hello there"))

    def test_order_id_alone_means_status(self):
        intent = nlu.detect_intent("ORD100 please")
        self.assertEqual(intent.name, "order_status")
        self.assertEqual(intent.order_id, "ORD100")

    def test_human_request_wins_over_other_topics(self):
        intent = nlu.detect_intent("refund for ORD100, let me talk to a human")
        self.assertEqual(intent.name, "human_handoff")

    def test_greeting_word_boundaries(self):
        self.assertEqual(nlu.detect_intent("hi there").name, "greeting")
        self.assertEqual(nlu.detect_intent("this is broken").name, "unknown")

    def test_empty_and_unknown(self):
        self.assertEqual(nlu.detect_intent("   ").name, "empty")
        self.assertEqual(nlu.detect_intent("purple monkey").name, "unknown")


class OrderToolTests(unittest.TestCase):
    def setUp(self):
        self.store = OrderStore()

    def test_sample_orders(self):
        self.assertEqual(self.store.get("ORD100").status, "shipped")
        self.assertEqual(self.store.get("ORD100").eta, "tomorrow")
        self.assertEqual(self.store.get("ord200").status, "processing")
        self.assertEqual(self.store.get("ORD200").eta, "2 days")

    def test_unknown_order(self):
        result = tools.order_status(self.store, "ORD999")
        self.assertFalse(result.success)
        self.assertIn("could not find", result.reply)

    def test_refund_processing_order(self):
        result = tools.request_refund(self.store, "ORD200")
        self.assertEqual(result.tool, "tool:refund")
        self.assertIn("started a refund", result.reply)
        self.assertTrue(self.store.get("ORD200").refund_requested)

    def test_refund_is_not_started_twice(self):
        tools.request_refund(self.store, "ORD200")
        result = tools.request_refund(self.store, "ORD200")
        self.assertIn("already being processed", result.reply)

    def test_refund_shipped_order_waits_for_delivery(self):
        result = tools.request_refund(self.store, "ORD100")
        self.assertIn("already shipped", result.reply)
        self.assertFalse(self.store.get("ORD100").refund_requested)

    def test_address_change_processing_order(self):
        result = tools.change_address(self.store, "ORD200", "Pune")
        self.assertIn("delivered to Pune", result.reply)
        self.assertEqual(self.store.get("ORD200").address_city, "Pune")

    def test_address_change_shipped_order_is_refused(self):
        result = tools.change_address(self.store, "ORD100", "Pune")
        self.assertFalse(result.success)
        self.assertIn("can no longer be changed", result.reply)

    def test_custom_store(self):
        store = OrderStore([Order(order_id="ORD1", status="packed", eta="today")])
        self.assertEqual(len(store), 1)
        self.assertIn("ORD1", store)
        self.assertEqual(store.all_ids(), ["ORD1"])


class ChunkingTests(unittest.TestCase):
    def test_chunks_by_sentence(self):
        chunks = tts.chunk_reply("First sentence. Second one! Third?")
        self.assertEqual(chunks, ["First sentence.", "Second one!", "Third?"])

    def test_long_sentence_is_split(self):
        reply = "word " * 60
        chunks = tts.chunk_reply(reply.strip(), max_length=50)
        self.assertGreater(len(chunks), 1)
        for chunk in chunks:
            self.assertLessEqual(len(chunk), 50)

    def test_empty_reply_has_no_chunks(self):
        self.assertEqual(tts.chunk_reply(""), [])

    def test_barge_in_stops_speech(self):
        result = tts.speak("One. Two. Three.", barge_in_after_chunks=1)
        self.assertTrue(result.interrupted)
        self.assertEqual(result.spoken_chunks, ["One."])
        self.assertEqual(result.unspoken_chunks, ["Two.", "Three."])
        self.assertEqual(result.spoken_text, "One.")

    def test_barge_in_at_zero_speaks_nothing(self):
        result = tts.speak("One. Two.", barge_in_after_chunks=0)
        self.assertTrue(result.interrupted)
        self.assertEqual(result.spoken_chunks, [])


class LatencyTests(unittest.TestCase):
    def test_measure_records_stage(self):
        profiler = LatencyProfiler()
        value = profiler.measure("stage", lambda: 42)
        self.assertEqual(value, 42)
        self.assertEqual(profiler.as_tuples()[0][0], "stage")

    def test_statistics_across_turns(self):
        profiler = LatencyProfiler()
        profiler.record("nlu_tool", 2.0)
        profiler.reset_turn()
        profiler.record("nlu_tool", 4.0)
        stats = profiler.statistics()["nlu_tool"]
        self.assertEqual(stats["count"], 2)
        self.assertEqual(stats["average_ms"], 3.0)
        self.assertEqual(stats["max_ms"], 4.0)

    def test_waterfall_has_total(self):
        profiler = LatencyProfiler()
        profiler.record("pii_mask", 1.5)
        waterfall = profiler.waterfall()
        self.assertIn("pii_mask", waterfall)
        self.assertIn("total", waterfall)


class VoiceAgentTests(unittest.TestCase):
    def test_order_status_tool(self):
        result = VoiceAgent().handle("where is ORD100?")
        self.assertEqual(result["tool"], "tool:order_status")
        self.assertIn("shipped", result["reply"])
        self.assertIn("tomorrow", result["reply"])
        self.assertEqual(result["state"], "idle")

    def test_result_shape(self):
        result = VoiceAgent().handle("where is ORD200?")
        expected = {
            "masked_input",
            "intent",
            "ml_intent",
            "tool",
            "reply",
            "spoken_chunks",
            "state",
            "latency_ms",
        }
        self.assertEqual(set(result), expected)
        stage_names = [name for name, _ in result["latency_ms"]]
        self.assertEqual(stage_names, ["pii_mask", "nlu_tool", "tts_chunk"])

    def test_tool_order_status_method(self):
        agent = VoiceAgent()
        self.assertEqual(
            agent.tool_order_status("ord100"),
            "Order ORD100 is shipped, ETA tomorrow.",
        )
        self.assertIn("could not find", agent.tool_order_status("ORD999"))

    def test_masked_input_and_transcript(self):
        agent = VoiceAgent()
        result = agent.handle("my phone is 9876543210, where is ORD100?")
        self.assertIn("[PHONE]", result["masked_input"])
        self.assertNotIn("9876543210", agent.transcript[0])

    def test_barge_in(self):
        agent = VoiceAgent()
        result = agent.handle("what can you do?", barge_in_after_chunks=1)
        self.assertEqual(result["state"], "interrupted")
        self.assertEqual(len(result["spoken_chunks"]), 1)
        self.assertEqual(agent.session.interruption_count, 1)

    def test_refund_without_order_id_asks_for_one(self):
        result = VoiceAgent().handle("I want a refund")
        self.assertEqual(result["tool"], "tool:none")
        self.assertIn("order ID", result["reply"])

    def test_follow_up_uses_last_order(self):
        agent = VoiceAgent()
        agent.handle("where is ORD200?")
        result = agent.handle("can I get a refund for it?")
        self.assertEqual(result["tool"], "tool:refund")
        self.assertIn("ORD200", result["reply"])

    def test_address_change_through_agent(self):
        agent = VoiceAgent()
        result = agent.handle("change the address to Pune for ORD200")
        self.assertEqual(result["tool"], "tool:address_change")
        self.assertIn("Pune", result["reply"])

    def test_human_handoff_escalates_session(self):
        agent = VoiceAgent()
        result = agent.handle("connect me to a human please")
        self.assertEqual(result["tool"], "tool:human_handoff")
        self.assertTrue(agent.session.escalated)

    def test_greeting_help_unknown_and_empty(self):
        agent = VoiceAgent()
        self.assertIn("Hello", agent.handle("hi")["reply"])
        self.assertIn("refund", agent.handle("help")["reply"])
        self.assertIn("did not understand", agent.handle("purple monkey")["reply"])
        self.assertIn("did not catch", agent.handle("")["reply"])

    def test_history_and_reset(self):
        agent = VoiceAgent()
        agent.handle("where is ORD100?")
        agent.handle("thanks, bye")
        self.assertEqual(len(agent.history), 2)
        self.assertEqual(agent.history[0].intent, "order_status")
        agent.reset()
        self.assertEqual(agent.history, [])
        self.assertEqual(agent.state, "idle")
        self.assertIsNone(agent.session.last_order_id)

    def test_waterfall_and_stats(self):
        agent = VoiceAgent()
        agent.handle("hi")
        self.assertIn("total", agent.waterfall())
        stats = agent.latency_stats()
        self.assertEqual(stats["pii_mask"]["count"], 1)

    def test_agents_do_not_share_orders(self):
        first = VoiceAgent()
        first.handle("refund ORD200")
        second = VoiceAgent()
        self.assertFalse(second.store.get("ORD200").refund_requested)


if __name__ == "__main__":
    unittest.main()
