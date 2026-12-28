"""Small web UI: draw a digit, mnist.py and the CNN guess it.

    python server.py      # then open http://localhost:8000
"""
import json
import pathlib
from http.server import BaseHTTPRequestHandler, HTTPServer

import numpy as np

import classify
import cnn
import compare

PAGE = (pathlib.Path(__file__).parent / "draw.html").read_bytes()
STATS = b"{}"


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/stats":
            self._send(200, "application/json", STATS)
        else:
            self._send(200, "text/html; charset=utf-8", PAGE)

    def do_POST(self):
        pixels = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        image = np.array(pixels, dtype=float).reshape(28, 28)
        body = json.dumps({"golf": classify.predict(image), "cnn": cnn.predict(image)}).encode()
        self._send(200, "application/json", body)

    def _send(self, code, kind, body):
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    print("évaluation des deux modèles sur le jeu de test…")
    STATS = json.dumps(compare.stats()).encode()
    print("http://localhost:8000")
    HTTPServer(("127.0.0.1", 8000), Handler).serve_forever()
