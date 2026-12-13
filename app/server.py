"""
Zero-extra-dependency multi-threaded full-stack HTTP + JSON API server for
The Generative Quartet (Section 2.7 / F.1).

Works out-of-the-box with the exact Appendix A.1 Python environment
(torch, transformers, datasets, diffusers, rouge-score, matplotlib, pillow)
without requiring FastAPI, Flask, or Uvicorn to be installed.

Run from repository root:
    python -m app.server
"""

from __future__ import annotations

import json
import mimetypes
import os
import traceback
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

from app.backend.service import SERVICE

APP_DIR = Path(__file__).resolve().parent
DIST_DIR = APP_DIR / "dist"

mimetypes.add_type("application/javascript", ".js")
mimetypes.add_type("text/css", ".css")
mimetypes.add_type("image/svg+xml", ".svg")


class QuartetRequestHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt: str, *args):
        # Keep console output crisp
        print(f"[Quartet HTTP] {self.address_string()} - {fmt % args}")

    def _send_json(self, status: int, payload: dict):
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.end_headers()
        self.wfile.write(raw)

    def _read_json_body(self) -> dict:
        length = int(self.headers.get("Content-Length", "0") or "0")
        if length <= 0:
            return {}
        raw = self.rfile.read(length)
        return json.loads(raw.decode("utf-8")) if raw else {}

    def do_OPTIONS(self):
        self.send_response(HTTPStatus.NO_CONTENT)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self):
        parsed = urlparse(self.path)
        route = parsed.path

        if route == "/api/bootstrap":
            try:
                self._send_json(HTTPStatus.OK, SERVICE.get_bootstrap())
            except Exception as exc:
                traceback.print_exc()
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"detail": str(exc)})
            return

        if route.startswith("/api/"):
            self._send_json(HTTPStatus.NOT_FOUND, {"detail": f"Unknown GET endpoint {route}"})
            return

        # Serve compiled SPA static assets from app/dist
        rel = route.lstrip("/")
        candidate = (DIST_DIR / rel).resolve() if rel else (DIST_DIR / "index.html").resolve()
        if not str(candidate).startswith(str(DIST_DIR.resolve())) or not candidate.is_file():
            candidate = DIST_DIR / "index.html"

        if candidate.is_file():
            data = candidate.read_bytes()
            ctype, _ = mimetypes.guess_type(str(candidate))
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", ctype or "application/octet-stream")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return

        self._send_json(
            HTTPStatus.OK,
            {
                "status": "Quartet API online",
                "hint": "Build frontend via `cd app && npm install && npm run build`.",
            },
        )

    def do_POST(self):
        parsed = urlparse(self.path)
        route = parsed.path
        try:
            body = self._read_json_body()

            if route == "/api/checkpoints/refresh":
                SERVICE.refresh_checkpoints()
                self._send_json(HTTPStatus.OK, SERVICE.get_bootstrap())
                return

            if route == "/api/mae/reconstruct":
                res = SERVICE.run_mae(
                    tile_id=body.get("tile_id"),
                    class_filter=body.get("class_filter"),
                    mask_indices=body.get("mask_indices"),
                    mask_ratio=float(body.get("mask_ratio", 0.75)),
                    seed=body.get("seed"),
                )
                self._send_json(HTTPStatus.OK, res)
                return

            if route == "/api/vae/sample":
                res = SERVICE.vae_sample_random(
                    count=int(body.get("count", 16)),
                    temperature=float(body.get("temperature", 0.9)),
                    seed=body.get("seed"),
                )
                self._send_json(HTTPStatus.OK, res)
                return

            if route == "/api/vae/interpolate":
                res = SERVICE.vae_interpolate(
                    char_a=int(body.get("char_a", 0)),
                    char_b=int(body.get("char_b", 29)),
                    sample_a=int(body.get("sample_a", 0)),
                    sample_b=int(body.get("sample_b", 0)),
                    steps=int(body.get("steps", 10)),
                    t_focus=float(body.get("t_focus", 0.5)),
                )
                self._send_json(HTTPStatus.OK, res)
                return

            if route == "/api/vae/decode":
                res = SERVICE.vae_decode_custom(body.get("z", []))
                self._send_json(HTTPStatus.OK, res)
                return

            if route == "/api/ddpm/generate":
                res = SERVICE.ddpm_generate(
                    char_index=int(body.get("char_index", 29)),
                    count=int(body.get("count", 8)),
                    seed=body.get("seed"),
                )
                self._send_json(HTTPStatus.OK, res)
                return

            if route == "/api/rag/ask":
                question = str(body.get("question", "")).strip()
                if not question:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"detail": "Question cannot be empty."})
                    return
                res = SERVICE.rag_ask(
                    question=question,
                    top_k=int(body.get("top_k", 5)),
                    use_qwen=bool(body.get("use_qwen", False)),
                )
                self._send_json(HTTPStatus.OK, res)
                return

            if route == "/api/rag/load-qwen":
                self._send_json(HTTPStatus.OK, SERVICE.load_qwen_generator())
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"detail": f"Unknown POST endpoint {route}"})
        except ValueError as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"detail": str(exc)})
        except Exception as exc:
            traceback.print_exc()
            self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"detail": str(exc)})


def main():
    host = os.environ.get("QUARTET_HOST", "127.0.0.1")
    port = int(os.environ.get("QUARTET_PORT", "8000"))
    server = ThreadingHTTPServer((host, port), QuartetRequestHandler)
    print(f"\n============================================================")
    print(f"  THE GENERATIVE QUARTET — Interactive Scientific Instrument")
    print(f"  Live at: http://{host}:{port}")
    print(f"============================================================\n")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down Quartet server...")
        server.server_close()


if __name__ == "__main__":
    main()
