"""Live, read-only dashboard for the DGP+ runs.

    .venv/bin/python tools/dashboard/server.py [port]        # default 18790, binds 127.0.0.1 only

state.py reads the queue status, run results and nvidia-smi and writes to none of them.
The plan list comes from plan.json, edited by hand; paper and FLAG numbers come from references.json.
"""
import json
import os
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import state

HERE = os.path.dirname(os.path.abspath(__file__))


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/api/state":
            body, kind = json.dumps(state.snapshot()).encode(), "application/json"
        elif self.path == "/":
            body, kind = state.read(os.path.join(HERE, "index.html")).encode(), "text/html; charset=utf-8"
        else:
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 18790
    state.start_sampler()
    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()
