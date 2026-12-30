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
curl -X POST http://127.0.0.1:8000/api/intent \
  -H 'Content-Type: application/json' \
  -d '{"text": "maza order kuthe ahe"}'
curl 'http://127.0.0.1:8000/api/orders?session_id=demo'
curl -X POST http://127.0.0.1:8000/api/reset \
  -H 'Content-Type: application/json' -d '{"session_id": "demo"}'
```

Chat replies include the routed intent, the local classifier's pick with
its confidence, per-intent probabilities and language guess under
`ml_intent`, the tool that ran, the masked input, spoken chunks,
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
2. **Intent detection and tool-calling** — keyword rules route the
   phrasings they cover; anything else goes to a local Naive Bayes
   classifier (English, Marathi and Hindi), and the routed intent calls
   a tool (order status, refund, address change, cancel, human handoff)
   that runs against a sample order store.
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

`handle()` returns a dictionary with `masked_input`, `intent`,
`ml_intent`, `tool`, `reply`, `spoken_chunks`, `state` and `latency_ms`. Passing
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
| "Cancel ORD200" / "order radda kara" | cancel | `tool:cancel` | Cancels an order that has not shipped |
| "This service is terrible" | complaint | `tool:complaint` | Apologises, notes the complaint, offers a specialist |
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

## Local ML intent classifier

`ml_classifier.py` is a multinomial Naive Bayes classifier written from
scratch on the standard library only — no packages, no network calls, no
keys. Word unigrams and bigrams are counted per intent with Laplace
smoothing, scores are computed in log space, and the result is a
normalised probability for every intent. A second model trained on the
same examples guesses the language (`en`, `mr` or `hi`).

It recognises nine intents: `greeting`, `goodbye`, `help`,
`order_status`, `refund`, `address_change`, `cancel`, `complaint` and
`human_handoff`. The bundled training set holds 99 hand-written labelled
examples — 11 per intent, spread across English, Marathi in Roman and
Devanagari script, and Hindi in Roman and Devanagari script — so
phrasings like "maza order kuthe ahe", "माझा ऑर्डर कुठे आहे",
"mere paise wapas karo" and "मुझे रिफंड चाहिए" route without any keyword
rule naming them. The examples are invented sample utterances, not data
collected from real callers; adding rows to `TRAINING_EXAMPLES` and
restarting is all retraining takes.

Routing stays conservative. Keyword rules in `nlu.py` run first, so
phrasings they already cover behave exactly as before. Only unmatched
utterances reach the classifier, and its pick is used only when the
confidence is at least 0.30; below that, or when no word was ever seen
in training, the utterance stays `unknown` and the agent asks again
instead of guessing. Every result still carries the classifier's pick,
confidence, probabilities, language guess and which layer routed it
(`source`: `rules`, `ml` or `fallback`).

Try it directly:

```bash
curl -X POST http://127.0.0.1:8000/api/intent \
  -H 'Content-Type: application/json' \
  -d '{"text": "maze paise parat dya"}'
```

```json
{
  "intent": "refund",
  "confidence": 0.95,
  "probabilities": {"refund": 0.95, "address_change": 0.01, "...": "..."},
  "language": "mr",
  "language_name": "Marathi",
  "language_confidence": 0.99,
  "routed_intent": "refund",
  "source": "ml",
  "order_id": null
}
```

(Numbers above are illustrative and rounded.) `POST /api/chat` responses
carry the same block as `ml_intent`, next to the routed `intent`. In
Python: `from ml_classifier import classify_intent`.

Limitations, honestly: 99 examples is a teaching-sized dataset, so
unseen vocabulary, heavy code-mixing, sarcasm and multi-request
utterances ("refund this and also change my address") can land on the
wrong intent or fall back to `unknown`. Confidence is a posterior over
these nine intents, not a calibrated measure of correctness, and the
language guess is weakest on very short or script-shared phrases.
Marathi and Hindi share the Devanagari script, so the guess leans on
word choice rather than script. Treat the classifier as a local,
inspectable baseline: real call transcripts, held-out evaluation and a
bigger labelled set are what would make it production-grade.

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
| `nlu.py` | Keyword rules, classifier fallback and order id extraction |
| `ml_classifier.py` | Naive Bayes intent/language classifier and training examples |
| `tools.py` | Order status, refund, address change and handoff tools |
| `orders.py` | `Order` records, sample data and the order store |
| `tts.py` | Sentence chunking and barge-in speech simulation |
| `session.py` | Conversation state, turn history and context |
| `latency.py` | Stage timing, waterfall rendering and statistics |
| `test_agent.py` | Unit tests for every module |
| `test_ml_classifier.py` | Classifier, routing and intent-endpoint tests |
| `test_app.py` | HTTP endpoint tests |
| `app.py` | Web server, dashboard and JSON API |
| `sample_conversation.txt` | A worked example conversation |
| `dashboard.html` | Self-contained live call console (transcript, waterfall, tools) |

Modules use flat imports, so run everything from inside this directory.

## Design notes

- **Rules first, local model second.** Keyword routing stays
  deterministic for the phrasings it covers; the Naive Bayes classifier
  only sees what the rules miss, must clear a confidence threshold, and
  exposes its probabilities so every decision stays inspectable. The
  `nlu.detect_intent` interface is the seam where either layer could be
  swapped later.
- **Tools never raise for a bad order id.** On a phone call there is no
  error page, so every outcome becomes a sentence the agent can say.
- **Sentence chunking.** Streaming one sentence at a time keeps the
  first audio fast and gives the caller natural places to interrupt.
  Very long sentences are split further at clause boundaries.
- **State lives in the session, not the agent.** One routing object can
  serve many callers by giving each caller their own session and store.

## Production readiness

Live-wired MVP: `python3 app.py` serves the dashboard, `GET /health` returns `{"status": "ok"}`, and the dashboard calls the real local `/api/*` endpoints. Configuration uses `HOST` and `PORT` (see `.env.example`). Requests have size limits, errors are returned as JSON without tracebacks, and HTTP logs are structured JSON.

Enterprise production blockers: Real telephony, speech-to-text and text-to-speech providers, a production order database/CRM, authentication/SSO, call recording consent and retention policies are external setup.
