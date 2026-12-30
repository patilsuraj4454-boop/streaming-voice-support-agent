# Streaming Voice Support Agent with Tool-Calling and Latency Profiler

A text-simulated streaming voice pipeline for customer support calls. No
audio hardware is needed: speech in and speech out are represented by plain
text, which keeps the whole flow runnable and testable in a terminal while
preserving the shape a real telephony integration would have.

## Quickstart

Clone, then run the web app (Python 3.10+, no packages to install):

```bash
python3 app.py
# open http://127.0.0.1:8000
```

The page serves the dashboard with a live text-chat panel. The same
pipeline is available as JSON:

```bash
curl http://127.0.0.1:8000/api/health
curl -X POST http://127.0.0.1:8000/api/chat \
  -H 'Content-Type: application/json' \
  -d '{"message": "Where is ORD100?", "session_id": "demo"}'
curl 'http://127.0.0.1:8000/api/orders?session_id=demo'
curl -X POST http://127.0.0.1:8000/api/reset \
  -H 'Content-Type: application/json' -d '{"session_id": "demo"}'
```

Chat replies include the tool that ran, the masked input, spoken chunks,
per-stage latency, a latency waterfall, and the session's order store.
Sessions are kept in memory, so restarting the server resets them.

No API key is required. Optional `SPEECH_TO_TEXT_API_KEY` and
`TEXT_TO_SPEECH_API_KEY` environment variables are recognised for a
future telephony integration; the health endpoint reports only whether
they are set, never their values.

With Docker:

```bash
docker build -t streaming-voice-support-agent .
docker run --rm -p 8000:8000 streaming-voice-support-agent
```

Set `HOST` or `PORT` to change the bind address. Run the tests with
`python3 -m unittest -v`.

Each caller utterance passes through four stages:

1. **PII masking** — phone numbers, emails, card numbers and identity
   numbers are masked before anything is stored or logged.
2. **Intent detection and tool-calling** — the utterance is routed to a
   tool (order status, refund, address change, human handoff) that runs
   against a sample order store.
3. **Chunked speech output** — the reply is split into sentence chunks for
   streaming text-to-speech, with barge-in support when the caller
   interrupts.
4. **Latency profiling** — every stage is timed, and the turn can be
   rendered as a text waterfall or aggregated into per-stage statistics.

## Run

```bash
python3 agent.py            # scripted demo conversation
python3 main.py             # same demo through the CLI entry point
python3 main.py --interactive   # type utterances yourself
python3 -m unittest -v      # test suite
```

In interactive mode, type `waterfall` to see the latency breakdown of the
previous turn and `quit` to end the session.

Python 3.8 or newer is enough. Only the standard library is used.

## Dashboard

Open `dashboard.html` in any browser — it is a single self-contained
file with inline styles and script, no network access or build step
needed. It replays the sample call as a live console:

- **Live transcript simulation** — play/pause (with 1×–2.5× speed)
  streams caller and agent turns in one at a time, with a waveform,
  call timer, state pill (listening / thinking / speaking /
  interrupted) and progress bar. Agent replies arrive sentence chunk
  by sentence chunk, exactly like the streaming speech output.
- **Barge-in button** — armed while the agent is speaking; pressing it
  (or the `B` key) cuts playback mid-reply, marks the turn interrupted
  and drops the unspoken chunks. `P` toggles play/pause, `R` resets.
- **Latency waterfall** — each turn animates its `speech_in`,
  `pii_mask`, `nlu_tool` and `tts_chunk` stages as offset bars with
  millisecond and percentage labels, a total checked against a 300 ms
  budget, and a history strip of turn totals.
- **Tool calls panel** — every routed tool appears with its arguments,
  running/done status, stage duration and result; the sample order
  table below updates live when a refund starts or an address changes.
- **PII masking toggle** — switches the transcript between the masked
  text that is actually stored (`[PHONE]`, `[EMAIL]`, `[CARD]`,
  `[UPI]`) and the invented raw sample values, so the effect of
  masking first in the pipeline is visible.
- **Try a phrase** — standalone turns (order status, refund of a
  cancelled order, a UPI handle, the help intent) run through the same
  simulated pipeline without replaying the whole call.

Header stats track turns completed, average turn latency, tool calls,
masked values and barge-ins as the call progresses. All names, numbers
and orders on the page are sample data.

## Example

```python
from agent import VoiceAgent, mask_pii

agent = VoiceAgent()
result = agent.handle("Hi, my phone is 9876543210, where is ORD100?")
print(result["masked_input"])   # Hi, my phone is [PHONE], where is ORD100?
print(result["tool"])           # tool:order_status
print(result["reply"])          # Order ORD100 is shipped, ETA tomorrow.
print(result["spoken_chunks"])  # ['Order ORD100 is shipped, ETA tomorrow.']
print(result["state"])          # idle
print(agent.waterfall())
```

`handle()` returns a dictionary with `masked_input`, `tool`, `reply`,
`spoken_chunks`, `state` and `latency_ms`. Passing
`barge_in_after_chunks=1` simulates the caller interrupting after the
first spoken chunk, which stops playback and leaves the state as
`interrupted`.

See `sample_conversation.txt` for a full worked conversation.

## What the agent can do

| Caller says | Intent | Tool | Behaviour |
| --- | --- | --- | --- |
| "Where is ORD100?" | order_status | `tool:order_status` | Reports status and ETA |
| "Refund ORD200" | refund | `tool:refund` | Starts a refund, or explains why it must wait |
| "Change the address to Pune for ORD200" | address_change | `tool:address_change` | Updates the delivery city while the order is still processing |
| "Talk to a human" | human_handoff | `tool:human_handoff` | Escalates and flags the session |
| "Help" / "What can you do?" | help | `tool:none` | Lists the available actions |
| "Hi" / "Thanks, bye" | greeting / goodbye | `tool:none` | Opens or closes the call politely |

Follow-ups work without repeating the order id. After asking about
ORD200, "can I get a refund for it?" acts on ORD200, because the session
remembers the order under discussion. If no order has been mentioned yet,
the agent asks for the order id instead of guessing.

Refund and address rules follow a typical store policy: a processing
order can be refunded or re-addressed straight away, a shipped order has
to arrive before a return and refund can start, a delivered order can be
refunded with a pickup, and a cancelled order has nothing left to refund.
Requesting the same refund twice reports that it is already in progress.

## Sample orders

| Order | Status | ETA |
| --- | --- | --- |
| ORD100 | shipped | tomorrow |
| ORD200 | processing | 2 days |
| ORD300 | delivered | yesterday |
| ORD400 | cancelled | not applicable |

Every `VoiceAgent` gets a fresh copy of the sample data, so one
conversation mutating an order cannot leak into the next. A custom
`OrderStore` can be injected through the constructor.

## PII masking

`mask_pii()` recognises and replaces:

- email addresses — `[EMAIL]`
- UPI payment handles — `[UPI]`
- payment card numbers — `[CARD]`
- Aadhaar numbers — `[AADHAAR]`
- PAN numbers — `[PAN]`
- bank IFSC codes — `[IFSC]`
- Indian mobile numbers, with or without the `+91` prefix — `[PHONE]`

Patterns run from the most specific shape to the least, so a sixteen
digit card number is never partly consumed by a shorter pattern. Order
ids are left untouched. `pii.find_pii_types()` reports which kinds of
sensitive value appeared, without returning the values themselves.

Masking happens first in the pipeline, so intent detection, tool calls,
the transcript and the turn history only ever see masked text.

## Conversation state and history

`ConversationSession` carries everything remembered between turns: the
state (`idle`, `listening`, `speaking`, `interrupted`), the full turn
history with intents and interruptions, the last order mentioned, whether
the caller asked for a human, and how many times they barged in.
`agent.history`, `agent.transcript`, `agent.session.summary()` and
`agent.reset()` expose it.

## Latency profiler

Each turn times three stages: `pii_mask`, `nlu_tool` and `tts_chunk`.
`agent.waterfall()` renders the latest turn with bars proportional to
each stage's share of the total:

```text
pii_mask        0.009 ms #########
nlu_tool        0.021 ms #######################
tts_chunk       0.006 ms ######
total           0.036 ms
```

`agent.latency_stats()` aggregates count, total, average, minimum and
maximum per stage across every turn of the conversation, which is more
meaningful than a single turn when hunting for a slow stage.

## Project layout

| File | Responsibility |
| --- | --- |
| `agent.py` | `VoiceAgent` orchestration, public API and demo |
| `main.py` | Command line entry point, demo and interactive modes |
| `pii.py` | Sensitive-data patterns and masking |
| `nlu.py` | Intent detection and order id extraction |
| `tools.py` | Order status, refund, address change and handoff tools |
| `orders.py` | `Order` records, sample data and the order store |
| `tts.py` | Sentence chunking and barge-in speech simulation |
| `session.py` | Conversation state, turn history and context |
| `latency.py` | Stage timing, waterfall rendering and statistics |
| `test_agent.py` | Unit tests for every module |
| `sample_conversation.txt` | A worked example conversation |
| `dashboard.html` | Self-contained live call console (transcript, waterfall, tools) |

Modules use flat imports, so run everything from inside this directory.

## Design notes

- **Keyword routing, not a trained model.** Every routing decision is
  deterministic and explainable, and the tests pin the behaviour down.
  The `nlu.detect_intent` interface is the seam where a model could be
  swapped in later.
- **Tools never raise for a bad order id.** On a phone call there is no
  error page, so every outcome becomes a sentence the agent can say.
- **Sentence chunking.** Streaming one sentence at a time keeps the
  first audio fast and gives the caller natural places to interrupt.
  Very long sentences are split further at clause boundaries.
- **State lives in the session, not the agent.** One routing object can
  serve many callers by giving each caller their own session and store.
