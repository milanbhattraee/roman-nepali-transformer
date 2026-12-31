"""Runs the Django backend on this computer and talks to it."""
from __future__ import annotations

import http.client
import json
import os
import sys
import threading
from pathlib import Path

ROOT = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parents[1]))
HOST = "127.0.0.1"
PORT = 8765


def start_server() -> int:
    """Start Django in background threads; returns the port it listens on."""
    for path in (ROOT / "api", ROOT):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
    os.environ.setdefault("DJANGO_SETTINGS_MODULE", "roman_nepali_api.settings")

    import django
    from django.core.management import call_command
    from django.core.wsgi import get_wsgi_application
    from waitress import create_server

    django.setup()
    call_command("migrate", verbosity=0, interactive=False)
    application = get_wsgi_application()
    try:
        server = create_server(application, host=HOST, port=PORT, threads=4)
    except OSError:  # port taken by another program
        server = create_server(application, host=HOST, port=0, threads=4)
    threading.Thread(target=server.run, name="django", daemon=True).start()
    return int(server.effective_port)


class Client:
    """Small keep-alive client. Each thread gets its own connection."""

    def __init__(self, port: int) -> None:
        self.port = port
        self._local = threading.local()

    def _request(self, method: str, path: str, payload: dict | None, timeout: float) -> dict:
        connection = getattr(self._local, "connection", None)
        if connection is None:
            connection = http.client.HTTPConnection(HOST, self.port, timeout=timeout)
            self._local.connection = connection
        connection.timeout = timeout
        if connection.sock is not None:
            connection.sock.settimeout(timeout)
        body = None if payload is None else json.dumps(payload).encode()
        try:
            connection.request(method, path, body, {"Content-Type": "application/json"})
            response = connection.getresponse()
            data = json.loads(response.read())
        except (OSError, http.client.HTTPException, ValueError):
            connection.close()
            self._local.connection = None
            raise
        if response.status != 200:
            raise ValueError(data.get("error", f"HTTP {response.status}"))
        return data

    def suggest(self, word: str, previous: str, limit: int = 5, timeout: float = 2.0) -> list[str]:
        payload = {"word": word, "previous": previous, "limit": limit}
        return self._request("POST", "/api/suggest/", payload, timeout)["suggestions"]

    def learn(self, roman: str, devanagari: str) -> None:
        self._request("POST", "/api/words/", {"roman": roman, "devanagari": devanagari}, 2.0)

    def wait_until_ready(self) -> None:
        self._request("GET", "/api/health/", None, 60.0)
