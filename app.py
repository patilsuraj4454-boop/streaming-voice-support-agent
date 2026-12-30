"""Clone-and-run web server for the voice support agent.

Serves ``dashboard.html`` plus a text-chat JSON API using only the
Python standard library:

    python3 app.py                 # http://127.0.0.1:8000
    PORT=8080 python3 app.py

No keys are required: speech is simulated in text.  Optional
``SPEECH_TO_TEXT_API_KEY`` and ``TEXT_TO_SPEECH_API_KEY`` environment
variables are recognised for a future telephony integration; the health
endpoint reports only whether they are set, never their values.
"""

import json
import logging
import os
import re
import threading
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import ml_classifier
import nlu
from agent import VoiceAgent

BASE_DIR = Path(__file__).resolve().parent
DASHBOARD = BASE_DIR / "dashboard.html"
LOGGER = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(message)s")
MAX_BODY_BYTES = 64 * 1024
MAX_SESSIONS = 100
SESSION_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
OPTIONAL_ENV_KEYS = ("SPEECH_TO_TEXT_API_KEY", "TEXT_TO_SPEECH_API_KEY")

LIVE_PANEL = """
<section id="live-api-panel" style="max-width:1100px;margin:24px auto;padding:20px;
  border:1px solid #115e59;border-radius:14px;background:#042f2e;color:#f0fdfa;
  font-family:system-ui,sans-serif">
  <h2 style="margin:0 0 8px">Live text chat</h2>
  <p style="margin:0 0 14px;color:#ccfbf1">Type what a caller would say. Try
  “Where is ORD100?”, “Refund ORD200”, or “Change the address to Pune for ORD200”.</p>
  <div style="display:flex;gap:10px;flex-wrap:wrap">
    <input id="live-message" type="text" value="Where is ORD100?"
      style="flex:1;min-width:240px;padding:11px;border-radius:8px;border:1px solid #2dd4bf">
    <button id="live-send" type="button" style="padding:11px 18px;border:0;
      border-radius:8px;background:#0d9488;color:white;cursor:pointer">Send</button>
  </div>
  <pre id="live-output" style="white-space:pre-wrap;margin:16px 0 0;padding:14px;
    border-radius:8px;background:#022c22;color:#99f6e4;min-height:54px">No message sent yet.</pre>
</section>
<script>
async function sendLiveMessage() {
  const input = document.getElementById("live-message");
  const output = document.getElementById("live-output");
  output.textContent = "Thinking...";
  try {
    const response = await fetch("/api/chat", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({message: input.value, session_id: "dashboard"})
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || response.statusText);
    const latency = data.latency_ms
      .map((item) => item.stage + " " + item.ms.toFixed(3) + " ms").join(" · ");
    output.textContent = "Agent: " + data.reply + "\\nTool: " + data.tool +
      "\\nMasked input: " + data.masked_input + "\\nLatency: " + latency;
  } catch (error) {
    output.textContent = "Error: " + error.message;
  }
}
document.getElementById("live-send").addEventListener("click", sendLiveMessage);
document.getElementById("live-message").addEventListener("keydown", (event) => {
  if (event.key === "Enter") sendLiveMessage();
});
</script>
"""


class SessionStore:
    """Thread-safe collection of per-caller agent sessions."""

    def __init__(self):
        self._sessions = {}
        self._lock = threading.Lock()

    def get(self, session_id):
        with self._lock:
            agent = self._sessions.get(session_id)
            if agent is None:
                if len(self._sessions) >= MAX_SESSIONS:
                    self._sessions.pop(next(iter(self._sessions)))
                agent = VoiceAgent()
                self._sessions[session_id] = agent
            return agent

    def reset(self, session_id):
        with self._lock:
            self._sessions[session_id] = VoiceAgent()
            return self._sessions[session_id]


def orders_snapshot(agent):
    """Return JSON-ready order rows for one session."""
    return [asdict(agent.store.get(order_id)) for order_id in agent.store.all_ids()]


class Handler(BaseHTTPRequestHandler):
    server_version = "VoiceSupportAgent/1.0"

    def log_message(self, format, *args):  # noqa: A002
        LOGGER.info(json.dumps({"event": "http", "client": self.client_address[0], "message": format % args}))

    def _send(self, status, body, content_type):
        if isinstance(body, str):
            body = body.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, status, payload):
        self._send(status, json.dumps(payload), "application/json; charset=utf-8")

    def _send_dashboard(self):
        try:
            html = DASHBOARD.read_text(encoding="utf-8")
        except OSError:
            self._send_json(500, {"error": "dashboard.html is missing"})
            return
        if "</body>" in html:
            html = html.replace("</body>", LIVE_PANEL + "</body>", 1)
        else:
            html += LIVE_PANEL
        self._send(200, html, "text/html; charset=utf-8")

    def _read_json(self):
        length = int(self.headers.get("Content-Length") or 0)
        if length < 0 or length > MAX_BODY_BYTES:
            raise ValueError("request body is too large")
        raw = self.rfile.read(length) if length else b"{}"
        if not raw.strip():
            return {}
        payload = json.loads(raw.decode("utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("JSON body must be an object")
        return payload

    @staticmethod
    def _session_id(value):
        session_id = str(value or "default")
        if not SESSION_ID_RE.match(session_id):
            raise ValueError(
                "session_id must be 1-64 letters, digits, hyphens, or underscores"
            )
        return session_id

    def handle_one_request(self):
        try:
            super().handle_one_request()
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception:
            LOGGER.exception(json.dumps({"event": "unhandled_error"}))
            try:
                self._send_json(500, {"error": "internal server error"})
            except Exception:
                pass

    def do_GET(self):
        parsed = urlparse(self.path)
        if parsed.path in ("/", "/dashboard.html"):
            self._send_dashboard()
        elif parsed.path in ("/health", "/api/health"):
            self._send_json(
                200,
                {
                    "status": "ok",
                    "service": "streaming-voice-support-agent",
                    "mode": "text",
                    "optional_integrations_configured": {
                        key: bool(os.environ.get(key)) for key in OPTIONAL_ENV_KEYS
                    },
                },
            )
        elif parsed.path == "/api/orders":
            try:
                session_id = self._session_id(
                    parse_qs(parsed.query).get("session_id", ["default"])[0]
                )
            except ValueError as error:
                self._send_json(400, {"error": str(error)})
                return
            agent = self.server.sessions.get(session_id)
            self._send_json(
                200, {"session_id": session_id, "orders": orders_snapshot(agent)}
            )
        else:
            self._send_json(404, {"error": "not found"})

    def do_POST(self):
        path = urlparse(self.path).path
        if path not in ("/api/chat", "/api/reset", "/api/intent"):
            self._send_json(404, {"error": "not found"})
            return
        try:
            payload = self._read_json()
            session_id = self._session_id(payload.get("session_id", "default"))
        except (ValueError, UnicodeDecodeError, json.JSONDecodeError) as error:
            self._send_json(400, {"error": str(error)})
            return

        if path == "/api/intent":
            text = payload.get("text", payload.get("message", ""))
            if not isinstance(text, str) or not text.strip():
                self._send_json(400, {"error": "text must be a non-empty string"})
                return
            prediction = ml_classifier.classify_intent(text)
            routed = nlu.detect_intent(text)
            body = prediction.to_dict()
            body["routed_intent"] = routed.name
            body["source"] = routed.source
            body["order_id"] = routed.order_id
            self._send_json(200, body)
            return

        if path == "/api/reset":
            agent = self.server.sessions.reset(session_id)
            self._send_json(
                200,
                {
                    "session_id": session_id,
                    "reset": True,
                    "orders": orders_snapshot(agent),
                },
            )
            return

        message = payload.get("message", payload.get("utterance", ""))
        if not isinstance(message, str) or not message.strip():
            self._send_json(400, {"error": "message must be a non-empty string"})
            return
        barge_in = payload.get("barge_in_after_chunks")
        if barge_in is not None and (
            not isinstance(barge_in, int) or isinstance(barge_in, bool)
            or not 0 <= barge_in <= 20
        ):
            self._send_json(
                400, {"error": "barge_in_after_chunks must be an integer from 0 to 20"}
            )
            return

        agent = self.server.sessions.get(session_id)
        result = agent.handle(message, barge_in_after_chunks=barge_in)
        result["latency_ms"] = [
            {"stage": stage, "ms": ms} for stage, ms in result["latency_ms"]
        ]
        result["session_id"] = session_id
        result["waterfall"] = agent.waterfall()
        result["latency_stats"] = agent.latency_stats()
        result["orders"] = orders_snapshot(agent)
        self._send_json(200, result)


def create_server(host="127.0.0.1", port=8000):
    """Create the HTTP server without starting it (used by tests)."""
    server = ThreadingHTTPServer((host, port), Handler)
    server.sessions = SessionStore()
    return server


def main():
    host = os.environ.get("HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", "8000"))
    server = create_server(host, port)
    print(f"Serving http://{host}:{port} (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
