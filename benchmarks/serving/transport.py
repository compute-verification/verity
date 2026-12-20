"""Local completions over HTTP/1.1. One pool belongs to one server process."""
from __future__ import annotations

import json
import select
from collections.abc import Mapping
from http.client import HTTPConnection
from queue import Empty, LifoQueue
from typing import Any

from benchmarks.serving import streaming
from benchmarks.serving.protocol import Window


class Loopback:
    """Lease one connection per in-flight request. Never retry a submitted completion."""

    def __init__(self, port: int) -> None:
        self.port = port
        self._idle: LifoQueue[HTTPConnection] = LifoQueue()

    def _acquire(self) -> HTTPConnection:
        while True:
            try:
                connection = self._idle.get_nowait()
            except Empty:
                return HTTPConnection("127.0.0.1", self.port, timeout=3600)
            # At a response boundary a readable idle socket signals EOF or unexpected data.
            sock = connection.sock
            if sock is not None:
                ready = select.poll()
                ready.register(sock, select.POLLIN)
                if not ready.poll(0):
                    return connection
            connection.close()

    def post(self, body: Mapping[str, Any], *, window: Window | None = None) -> dict:
        payload = json.dumps(body).encode()
        connection = self._acquire()
        try:
            connection.request("POST", "/v1/completions", payload, {"Content-Type": "application/json"})
            with connection.getresponse() as response:
                if response.status != 200:
                    raise OSError(f"completion HTTP status {response.status}")
                if body.get("stream"):
                    result = streaming.completion(response, window=window)
                    # Consume the final SSE separator and HTTP chunk terminator before reuse.
                    if response.read().strip():
                        raise ValueError("unexpected data after [DONE]")
                else:
                    result = json.loads(response.read())
        except BaseException:
            connection.close()
            raise
        if connection.sock is not None:
            self._idle.put(connection)
        return result

    def close(self) -> None:
        """Drain after the caller joins its request threads."""
        while True:
            try:
                self._idle.get_nowait().close()
            except Empty:
                return
