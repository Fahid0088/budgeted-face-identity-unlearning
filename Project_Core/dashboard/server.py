"""Local HTTP server for the demo dashboard (standard library only; binds to 127.0.0.1)."""

import json
import math
import mimetypes
import re
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from . import data, results, retrieval, verify

STATIC = Path(__file__).parent / "static"
# Names and roll numbers stay out of git (student IDs are kept local); the sidebar reads them at run time.
TEAM_FILE = Path(__file__).parent / "team.local.json"
FIGURES = {"d4_method_architecture.png", "d5_repair_mechanism.png", "d1_conceptual_model.png",
           "d3_case_study.png"}

ROUTES = {
    "/api/overview": results.overview,
    "/api/hypotheses": results.hypotheses,
    "/api/saturation": results.saturation,
    "/api/paired": results.paired,
    "/api/views": results.views,
    "/api/robustness": results.robustness,
    "/api/attacks": results.attacks,
    "/api/mechanism": results.mechanism,
    "/api/compute": results.compute,
    "/api/cells": results.cell_list,
}


def _clean(value):
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {k: _clean(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_clean(v) for v in value]
    return value


class Handler(BaseHTTPRequestHandler):
    server_version = "RepairBudgetDemo/1.0"
    allow_faces = True

    def log_message(self, fmt, *args):  # quieter console: one line per API call
        if self.path.startswith("/api/"):
            print(f"{time.strftime('%H:%M:%S')}  {self.command} {self.path}", flush=True)

    def _send(self, status, body, content_type, extra=None):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def _json(self, payload, status=HTTPStatus.OK):
        self._send(status, json.dumps(_clean(payload)).encode("utf-8"), "application/json; charset=utf-8")

    def _file(self, path):
        content_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        if content_type.startswith("text/") or content_type in ("application/javascript",):
            content_type += "; charset=utf-8"
        self._send(HTTPStatus.OK, path.read_bytes(), content_type)

    def do_GET(self):  # noqa: N802 (http.server API)
        url = urlparse(self.path)
        query = {k: v[0] for k, v in parse_qs(url.query).items()}
        try:
            if url.path in ("/", "/index.html"):
                return self._file(STATIC / "index.html")
            if url.path.startswith("/static/"):
                name = url.path.removeprefix("/static/")
                if not re.fullmatch(r"[a-z]+\.(css|js|svg)", name):
                    return self._json({"error": "not found"}, HTTPStatus.NOT_FOUND)
                return self._file(STATIC / name)
            if url.path.startswith("/figures/"):
                name = url.path.removeprefix("/figures/")
                if name not in FIGURES:
                    return self._json({"error": "not found"}, HTTPStatus.NOT_FOUND)
                return self._file(data.PAPER_FIGURES / name)
            if url.path.startswith("/face/"):
                if not self.allow_faces or query.get("show") != "1":
                    return self._json({"error": "face thumbnails are off"}, HTTPStatus.FORBIDDEN)
                return self._file(data.image_path(url.path.removeprefix("/face/")))
            if url.path in ROUTES:
                return self._json(ROUTES[url.path]())
            if url.path == "/api/queries":
                return self._json(retrieval.query_options(query["cell"]))
            if url.path == "/api/retrieval":
                return self._json(retrieval.compare(query["cell"], query["query"], query.get("view", "raw"),
                                                    int(query.get("k", 10))))
            if url.path == "/api/cellcheck":
                return self._json(retrieval.cell_check(query["cell"]))
            if url.path == "/api/verify":
                return self._json(verify.run_all(query.get("cell")))
            if url.path == "/api/config":
                team = TEAM_FILE.exists() and json.loads(TEAM_FILE.read_text(encoding="utf-8")) or None
                return self._json({"faces_allowed": self.allow_faces, "team": team})
            return self._json({"error": "not found"}, HTTPStatus.NOT_FOUND)
        except (KeyError, ValueError, FileNotFoundError) as error:
            return self._json({"error": str(error)}, HTTPStatus.BAD_REQUEST)


def warm():
    """Load the cell index and the project's evaluation code in the background so the first click is fast."""
    data.cells()
    from face_unlearning import robust_eval  # noqa: F401  (imports torch once)


def serve(port=8765, allow_faces=True):
    Handler.allow_faces = allow_faces
    httpd = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    threading.Thread(target=warm, daemon=True).start()
    return httpd
