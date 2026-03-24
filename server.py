#!/usr/bin/env python3
"""Spark server — proxies music generation via Replicate API."""

import io
import json
import os
import ssl
import sys
import time
import urllib.error
import urllib.request
from http.server import HTTPServer, SimpleHTTPRequestHandler

# ── SSL (disable verification on macOS dev; Linux/Render uses real certs) ────
_SSL = ssl.create_default_context()
if sys.platform == "darwin":
    _SSL.check_hostname = False
    _SSL.verify_mode    = ssl.CERT_NONE

# Load .env file if present (for local development)
_env_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")
if os.path.exists(_env_path):
    with open(_env_path) as _f:
        for _line in _f:
            _line = _line.strip()
            if _line and not _line.startswith("#") and "=" in _line:
                _k, _v = _line.split("=", 1)
                os.environ.setdefault(_k.strip(), _v.strip())

REPLICATE_API  = "https://api.replicate.com/v1"
MODEL          = "meta/musicgen"
_model_version = None   # fetched once on first request
PORT           = int(os.environ.get("PORT", 8000))

_HEADERS = {
    "Authorization": f"Bearer {os.environ.get('REPLICATE_API_TOKEN', '')}",
    "Content-Type":  "application/json",
    "User-Agent":    "Mozilla/5.0",
}


def _get_model_version(token):
    """Look up the latest deployed version of the model."""
    global _model_version
    if _model_version:
        return _model_version
    req = urllib.request.Request(
        f"{REPLICATE_API}/models/{MODEL}",
        headers={"Authorization": f"Bearer {token}", "User-Agent": "Mozilla/5.0"},
    )
    try:
        with urllib.request.urlopen(req, context=_SSL, timeout=30) as r:
            data = json.loads(r.read())
    except urllib.error.HTTPError as e:
        body = e.read().decode(errors="replace")
        print(f"  Model lookup {e.code}: {body[:500]}")
        raise Exception(f"Model lookup failed ({e.code}): {body[:200]}")
    _model_version = data["latest_version"]["id"]
    print(f"  ℹ  Using model version: {_model_version[:16]}…")
    return _model_version


class SparkHandler(SimpleHTTPRequestHandler):

    def log_message(self, fmt, *args):
        if len(args) >= 2 and str(args[1]).startswith("2"):
            return
        super().log_message(fmt, *args)

    # ── POST /api/generate ───────────────────────────────────────────────────
    def do_POST(self):
        if self.path != "/api/generate":
            self.send_error(404)
            return
        try:
            length = int(self.headers.get("Content-Length", 0))
            body   = json.loads(self.rfile.read(length))
            prompt = body.get("prompt", "").strip()
            if not prompt:
                return self._json_error(400, "Missing prompt.")

            print(f"  ✦  {prompt[:70]}")
            audio = _generate(prompt)

            self.send_response(200)
            self.send_header("Content-Type", "audio/wav")
            self.send_header("Content-Length", len(audio))
            self.end_headers()
            self.wfile.write(audio)
            print("  ✓  Done.")

        except Exception as exc:
            print(f"  ✗  {exc}")
            self._json_error(500, str(exc))

    def _json_error(self, code, message):
        body = json.dumps({"error": message}).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", len(body))
        self.end_headers()
        self.wfile.write(body)


# ── Replicate music generation ───────────────────────────────────────────────
def _generate(prompt):
    token   = os.environ.get("REPLICATE_API_TOKEN", "").strip()
    if not token:
        raise Exception(
            "REPLICATE_API_TOKEN is not set. "
            "Add it as an environment variable (see README)."
        )

    version = _get_model_version(token)

    # Create prediction using the specific version hash
    payload = json.dumps({
        "version": version,
        "input": {
            "prompt":        prompt,
            "duration":      5,
            "model_version": "stereo-large",
            "output_format": "wav",
        }
    }).encode()

    req = urllib.request.Request(
        f"{REPLICATE_API}/predictions",
        data=payload,
        headers={
            "Authorization": f"Bearer {token}",
            "Content-Type":  "application/json",
            "User-Agent":    "Mozilla/5.0",
            "Prefer":        "wait=60",
        },
    )

    try:
        with urllib.request.urlopen(req, context=_SSL, timeout=120) as r:
            prediction = json.loads(r.read())
    except urllib.error.HTTPError as e:
        body = e.read().decode(errors="replace")
        print(f"  Replicate {e.code} response: {body[:500]}")
        raise Exception(f"Replicate {e.code}: {body[:300]}")

    # If Prefer:wait worked we already have the result
    if prediction.get("status") == "succeeded":
        return _download_audio(prediction["output"], token)

    # Otherwise poll until done
    poll_url = prediction["urls"]["get"]
    for _ in range(90):   # up to ~3 min
        time.sleep(2)
        req = urllib.request.Request(
            poll_url,
            headers={"Authorization": f"Bearer {token}", "User-Agent": "Mozilla/5.0"},
        )
        with urllib.request.urlopen(req, context=_SSL, timeout=30) as r:
            result = json.loads(r.read())

        status = result["status"]
        if status == "succeeded":
            return _download_audio(result["output"], token)
        if status in ("failed", "canceled"):
            raise Exception(result.get("error") or f"Generation {status}.")

    raise Exception("Timed out waiting for Replicate.")


def _download_audio(output, token):
    url = output[0] if isinstance(output, list) else output
    req = urllib.request.Request(
        url,
        headers={"Authorization": f"Bearer {token}"},
    )
    with urllib.request.urlopen(req, context=_SSL, timeout=60) as r:
        return r.read()


# ── Entry point ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    host = "0.0.0.0"   # must bind to 0.0.0.0 for Render / any hosting
    os.chdir(os.path.dirname(os.path.abspath(__file__)) or ".")
    server = HTTPServer((host, PORT), SparkHandler)
    print(f"\n  ⚡  Spark → http://localhost:{PORT}\n"
          f"     Press Ctrl+C to stop.\n")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n  Stopped.")
