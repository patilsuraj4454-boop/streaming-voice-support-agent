"""Conversation state and history for one caller.

The agent itself is stateless routing logic.  Everything that must be
remembered between turns -- what was said, which order the caller last
mentioned, whether they asked for a person -- lives in a session object.
That separation makes it possible to serve several callers with one agent
by giving each caller their own session.
"""

from dataclasses import dataclass, field


# The states a conversation can be in while a turn is being handled.
STATE_IDLE = "idle"
STATE_LISTENING = "listening"
STATE_SPEAKING = "speaking"
STATE_INTERRUPTED = "interrupted"


@dataclass
class Turn:
    """One exchange: what the caller said and what the agent replied.

    The caller's words are stored only after PII masking, so the history
    is safe to log or to show in a support console.
    """

    masked_input: str
    intent: str
    tool: str
    reply: str
    spoken_chunks: list = field(default_factory=list)
    interrupted: bool = False


@dataclass
class ConversationSession:
    """State carried across the turns of one conversation."""

    state: str = STATE_IDLE
    history: list = field(default_factory=list)
    last_order_id: str = None
    escalated: bool = False
    interruption_count: int = 0

    @property
    def turn_count(self):
        return len(self.history)

    @property
    def transcript(self):
        """The masked caller utterances, oldest first."""
        return [turn.masked_input for turn in self.history]

    def remember_order(self, order_id):
        """Note the order the caller is currently talking about.

        This lets a follow-up such as "can I get a refund for it?" work
        without the caller repeating the order id.
        """
        if order_id:
            self.last_order_id = order_id.upper()

    def record_turn(self, turn):
        """Append a finished turn and update the running counters."""
        self.history.append(turn)
        if turn.interrupted:
            self.interruption_count += 1
        return turn

    def last_turn(self):
        """Return the most recent turn, or None before the first one."""
        if not self.history:
            return None
        return self.history[-1]

    def summary(self):
        """Return a compact dictionary describing the conversation."""
        return {
            "state": self.state,
            "turns": self.turn_count,
            "last_order_id": self.last_order_id,
            "escalated": self.escalated,
            "interruptions": self.interruption_count,
        }

    def reset(self):
        """Clear the conversation back to a fresh call."""
        self.state = STATE_IDLE
        self.history = []
        self.last_order_id = None
        self.escalated = False
        self.interruption_count = 0
