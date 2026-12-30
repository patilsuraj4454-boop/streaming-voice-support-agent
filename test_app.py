"""Endpoint tests for app.py, using a real local HTTP server."""

import json
import threading
import unittest
import urllib.error
import urllib.request

from app import create_server


class AppTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = create_server("127.0.0.1", 0)
        cls.base = f"http://127.0.0.1:{cls.server.server_address[1]}"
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
                return response.status, response.read().decode("utf-8")
        except urllib.error.HTTPError as error:
            return error.code, error.read().decode("utf-8")

    def test_dashboard_and_health(self):
        status, body = self.request("/")
        self.assertEqual(status, 200)
        self.assertIn("Live text chat", body)
        status, body = self.request("/api/health")
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body)["mode"], "text")

    def test_chat_tool_latency_and_masking(self):
        status, body = self.request(
            "/api/chat",
            {
                "message": "My phone is 9876543210, where is ORD100?",
                "session_id": "test-session",
            },
        )
        data = json.loads(body)
        self.assertEqual(status, 200)
        self.assertEqual(data["tool"], "tool:order_status")
        self.assertIn("[PHONE]", data["masked_input"])
        self.assertTrue(data["latency_ms"])
        self.assertIn("waterfall", data)
        self.assertTrue(data["orders"])

    def test_orders_reset_and_validation(self):
        status, body = self.request("/api/orders?session_id=test-session")
        self.assertEqual(status, 200)
        self.assertTrue(json.loads(body)["orders"])
        status, _ = self.request("/api/reset", {"session_id": "test-session"})
        self.assertEqual(status, 200)
        status, _ = self.request("/api/chat", {"message": "  "})
        self.assertEqual(status, 400)


if __name__ == "__main__":
    unittest.main()
