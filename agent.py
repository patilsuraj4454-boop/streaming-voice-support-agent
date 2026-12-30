"""Streaming voice support agent, simulated in text.

The pipeline for one caller utterance is:

1. Mask personal data so nothing sensitive is stored or logged.
2. Detect the caller's intent and call the matching tool.
3. Split the reply into sentence chunks for streaming speech, honouring
   barge-in if the caller interrupts.
4. Record how long each stage took, for the latency waterfall.

No audio hardware is involved.  Speech in and speech out are represented
by plain text, which keeps the whole flow testable in a terminal while
preserving the shape a real telephony integration would have.

Run the demo with::

    python3 agent.py
"""

import re

import nlu
import tools
import tts
from latency import LatencyProfiler
from orders import OrderStore
from pii import mask_pii
from session import ConversationSession, Turn

__all__ = ["VoiceAgent", "mask_pii", "main"]


GREETING_REPLY = "Hello! Ask me about your order status."
HELP_REPLY = (
    "I can check your order status, start a refund, "
    "update a delivery address, or connect you to a support specialist. "
    "Just tell me your order ID to begin."
)
UNKNOWN_REPLY = (
    "Sorry, I did not understand that. "
    "You can ask about an order status, a refund, or a delivery address."
)
EMPTY_REPLY = "Sorry, I did not catch that. Could you please repeat?"
GOODBYE_REPLY = "Thank you for calling. Have a good day!"
COMPLAINT_REPLY = (
    "I am sorry about that experience. I have noted your complaint; "
    "say \"talk to a human\" if you would like a specialist to take it up."
)


class VoiceAgent:
    """Text-simulated streaming voice pipeline.

    One agent instance serves one conversation.  The order store and the
    session can be injected, which is how the tests give the agent known
    data and how a server would give each caller their own session.
    """

    def __init__(self, store=None, session=None):
        self.store = store if store is not None else OrderStore()
        self.session = session if session is not None else ConversationSession()
        self.profiler = LatencyProfiler()

    @property
    def state(self):
        """Current conversation state, such as idle or interrupted."""
        return self.session.state

    @state.setter
    def state(self, value):
        self.session.state = value

    @property
    def latency(self):
        """Stage timings for the most recent turn, as tuples."""
        return self.profiler.as_tuples()

    @latency.setter
    def latency(self, value):
        self.profiler.current = list(value)

    @property
    def transcript(self):
        """Masked caller utterances for this conversation."""
        return self.session.transcript

    @property
    def history(self):
        """Full turn history, including replies and interruptions."""
        return self.session.history

    def reset(self):
        """Start a fresh conversation with the same order store."""
        self.session.reset()
        self.profiler.reset_turn()

    def tool_order_status(self, order_id):
        """Return the spoken order status sentence for ``order_id``."""
        return tools.order_status(self.store, order_id).reply

    def waterfall(self):
        """Return the latency waterfall for the most recent turn."""
        return self.profiler.waterfall()

    def latency_stats(self):
        """Return per-stage latency statistics across all turns."""
        return self.profiler.statistics()

    def _extract_city(self, text):
        """Pull a destination city out of an address-change request.

        Only a capitalised word after "to" counts, so phrases such as
        "deliver to a different address" do not invent a city.
        """
        match = re.search(r"\bto ([A-Z][a-z]+)\b", text or "")
        if match is None:
            return None
        return match.group(1)

    def _route(self, masked_input):
        """Detect the intent and produce a tool result for it."""
        intent = nlu.detect_intent(masked_input)
        order_id = intent.order_id
        if order_id is None and intent.needs_order_id:
            # Follow-ups such as "refund it please" refer to the order
            # the caller mentioned earlier in the conversation.
            order_id = self.session.last_order_id
        if intent.order_id is not None and self.store.exists(intent.order_id):
            self.session.remember_order(intent.order_id)

        if intent.name == "human_handoff":
            return intent, tools.human_handoff(self.session)
        if intent.name == "order_status":
            if order_id is None:
                return intent, tools.ask_for_order_id("order_status")
            return intent, tools.order_status(self.store, order_id)
        if intent.name == "refund":
            if order_id is None:
                return intent, tools.ask_for_order_id("refund")
            return intent, tools.request_refund(self.store, order_id)
        if intent.name == "address_change":
            if order_id is None:
                return intent, tools.ask_for_order_id("address_change")
            city = self._extract_city(masked_input)
            return intent, tools.change_address(self.store, order_id, city)
        if intent.name == "cancel":
            if order_id is None:
                return intent, tools.ask_for_order_id("cancel")
            return intent, tools.cancel_order(self.store, order_id)
        if intent.name == "complaint":
            return intent, tools.ToolResult(tool="tool:complaint", reply=COMPLAINT_REPLY)
        if intent.name == "help":
            return intent, tools.ToolResult(tool="tool:none", reply=HELP_REPLY)
        if intent.name == "goodbye":
            return intent, tools.ToolResult(tool="tool:none", reply=GOODBYE_REPLY)
        if intent.name == "empty":
            return intent, tools.ToolResult(tool="tool:none", reply=EMPTY_REPLY)
        if intent.name == "greeting":
            return intent, tools.ToolResult(tool="tool:none", reply=GREETING_REPLY)
        return intent, tools.ToolResult(tool="tool:none", reply=UNKNOWN_REPLY)

    def handle(self, utterance, barge_in_after_chunks=None):
        """Handle one caller utterance and return the turn result.

        The returned dictionary contains the masked input, the routed
        intent with the classifier's confidence, probabilities and
        language guess under ``ml_intent``, the tool that
        ran, the full reply, the chunks actually spoken before any
        barge-in, the resulting conversation state and the per-stage
        latency in milliseconds.
        """
        self.profiler.reset_turn()
        self.state = "listening"
        masked_input = self.profiler.measure("pii_mask", mask_pii, utterance or "")
        intent, result = self.profiler.measure("nlu_tool", self._route, masked_input)
        speech = self.profiler.measure(
            "tts_chunk",
            tts.speak,
            result.reply,
            barge_in_after_chunks,
        )
        self.state = "speaking"
        if speech.interrupted:
            self.state = "interrupted"
        else:
            self.state = "idle"
        turn = Turn(
            masked_input=masked_input,
            intent=intent.name,
            tool=result.tool,
            reply=result.reply,
            spoken_chunks=list(speech.spoken_chunks),
            interrupted=speech.interrupted,
        )
        self.session.record_turn(turn)
        return {
            "masked_input": masked_input,
            "intent": intent.name,
            "ml_intent": {
                "intent": intent.ml_intent,
                "confidence": round(intent.confidence, 6),
                "probabilities": {
                    label: round(probability, 6)
                    for label, probability in intent.probabilities.items()
                },
                "language": intent.language,
                "language_confidence": round(intent.language_confidence, 6),
                "source": intent.source,
            },
            "tool": result.tool,
            "reply": result.reply,
            "spoken_chunks": speech.spoken_chunks,
            "state": self.state,
            "latency_ms": self.profiler.as_tuples(),
        }


def main():
    """Run a short scripted conversation and print the waterfall."""
    agent = VoiceAgent()
    script = [
        "Hi, my phone is 9876543210, where is ORD100?",
        "Email me at a@b.com about ORD200",
        "Can I get a refund for it?",
        "Please change the address to Pune for ORD200",
        "I want to talk to a human",
    ]
    for utterance in script:
        result = agent.handle(utterance)
        print("User:  {}".format(result["masked_input"]))
        print("Agent: {}".format(result["reply"]))
        print("Tool:  {}  State: {}".format(result["tool"], result["state"]))
        print()
    print("Latency waterfall for the last turn:")
    print(agent.waterfall())
    print()
    interrupted = agent.handle("What can you do?", barge_in_after_chunks=1)
    print("Barge-in demo:")
    print("  spoken chunks: {}".format(interrupted["spoken_chunks"]))
    print("  state: {}".format(interrupted["state"]))
    print("  session: {}".format(agent.session.summary()))


if __name__ == "__main__":
    main()
