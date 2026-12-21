"""Subprocess socket handoff using the real launcher and a CPU HTTP worker."""
from __future__ import annotations

import socket
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from http.client import HTTPConnection
from pathlib import Path

import pytest

from benchmarks.serving import benchmark

WORKER = """
import os, sys
from http.server import BaseHTTPRequestHandler, HTTPServer
from benchmarks.serving import api_server


def serve(sock, host, port):
    assert not os.get_inheritable(sock.fileno())
    assert sys.argv[1:5] == ["--host", host, "--port", str(port)]
    label = sys.argv[sys.argv.index("--model") + 1].encode()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.end_headers()
            self.wfile.write(label)

    with HTTPServer((host, port), Handler, bind_and_activate=False) as server:
        server.socket.close()
        server.socket = sock
        server.server_activate()
        server.serve_forever()


api_server.serve = serve
api_server.main()
"""


def test_eight_workers_use_distinct_inherited_listeners(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    popen = subprocess.Popen

    def spawn(argv, **kwargs):
        assert argv[:3] == [sys.executable, "-m", "benchmarks.serving.api_server"]
        assert kwargs["pass_fds"] == (int(argv[3]),)
        # The port is already exclusively held, even before the child exists.
        with socket.socket() as other, pytest.raises(OSError):
            other.bind(("127.0.0.1", int(argv[7])))
        return popen([sys.executable, "-c", WORKER, *argv[3:]], **kwargs)

    monkeypatch.setattr(subprocess, "Popen", spawn)
    env = {"PYTHONPATH": str(Path(__file__).resolve().parents[3])}
    with ExitStack() as cleanup:
        def start(i):
            worker = benchmark.launch({"model": str(i)}, env, 0, tmp_path / f"{i}.log", 12)
            cleanup.callback(worker.stop)
            return worker

        with ThreadPoolExecutor(max_workers=8) as pool:
            servers = list(pool.map(start, range(8)))
        assert len({s.port for s in servers}) == 8
        for i, server in enumerate(servers):
            assert server.alive()
            connection = HTTPConnection("127.0.0.1", server.port, timeout=2)
            try:
                connection.request("GET", "/identity")
                with connection.getresponse() as response:
                    assert response.read() == str(i).encode()
            finally:
                connection.close()
        with pytest.raises(OSError):
            benchmark.launch({"model": "conflict"}, env, servers[0].port, tmp_path / "bad.log", 2)
    assert all(s.process.poll() is not None for s in servers)
