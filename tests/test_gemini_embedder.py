"""Check the requests sent to Gemini, using a local stand-in server."""

import json
import sys
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from google.genai import errors

from rag import embeddings
from rag.config import EMBEDDING_MODEL

NO_WAIT = embeddings.RETRY.model_copy(
    update={"initial_delay": 0.0, "max_delay": 0.0, "jitter": 0.0})


class GeminiEmbedderTest(unittest.TestCase):
    def setUp(self):
        self.failures = 0
        self.requests = []
        test = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                test.requests.append((self.path, body))
                if len(test.requests) <= test.failures:
                    status, reply = 429, {"error": {"code": 429, "status": "RESOURCE_EXHAUSTED"}}
                else:
                    size = EMBEDDING_MODEL.dimension
                    status, reply = 200, {
                        "embeddings": [{"values": [i + 1.0] * size}
                                       for i in range(len(body.get("requests", [1])))]}
                data = json.dumps(reply).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *args):
                pass

        server = HTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        with patch.object(embeddings, "RETRY", NO_WAIT):
            self.embedder = embeddings.GeminiEmbedder(
                api_key="fake", base_url=f"http://127.0.0.1:{server.server_port}")

    def test_each_text_is_a_separate_request_with_the_dimension(self):
        vectors = self.embedder.embed(["one", "two"])
        self.assertEqual([v[0] for v in vectors], [1.0, 2.0])
        path, body = self.requests[0]
        self.assertTrue(path.endswith("models/gemini-embedding-2:batchEmbedContents"), path)
        self.assertEqual([r["content"]["parts"] for r in body["requests"]],
                         [[{"text": "one"}], [{"text": "two"}]])
        for request in body["requests"]:
            self.assertIn(str(EMBEDDING_MODEL.dimension), json.dumps(request))
            self.assertNotIn("taskType", json.dumps(request))

    def test_rate_limit_is_retried(self):
        self.failures = 2
        self.assertEqual(len(self.embedder.embed(["one"])), 1)
        self.assertEqual(len(self.requests), 3)

    def test_retries_stop_eventually(self):
        self.failures = 1000
        with self.assertRaises(errors.ClientError):
            self.embedder.embed(["one"])
        self.assertEqual(len(self.requests), embeddings.RETRY.attempts)


if __name__ == "__main__":
    unittest.main()
