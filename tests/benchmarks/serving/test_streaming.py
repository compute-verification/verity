"""Deterministic client timing and a real HTTP exchange with a local SSE fixture."""
import io
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from benchmarks.serving import client, streaming
from benchmarks.serving.emissions import token_digest
from benchmarks.serving.transport import Loopback


def event(ids, reason=None):
    choice = {"index": 0, "token_ids": ids, "finish_reason": reason, "prompt_token_ids": [90]}
    return b"data: " + json.dumps({"choices": [choice]}).encode() + b"\n\n"


USAGE = b'data: {"choices":[],"usage":{"completion_tokens":3}}\n\n'
DONE = b"data: [DONE]\n\n"
WIRE = b": heartbeat\n\n" + event([]) + event([7]) + event([8, 9], "length") + USAGE + DONE


def test_only_generated_ids_advance_the_clock() -> None:
    response = streaming.completion(io.BytesIO(WIRE), iter([10., 13.]).__next__)
    assert response["stream_timing"] == streaming.Timing(10, 13, 3, 2)
    sample = client.Sample(sent=8, end=20, lag=1, response=response)
    assert client.fingerprint(sample) == token_digest([[7, 8, 9]])
    assert client.stream_metrics([sample]) == {
        "ttft_p95_s": 3, "tpot_p95_s": 1.5, "tpot_requests": 1, "max_chunk_gap_s": 3, "token_chunks": 2}


def test_one_token_and_one_burst_have_distinct_decode_denominators() -> None:
    for n in (1, 3):
        wire = event([7] * n, "stop") + USAGE.replace(b"3", str(n).encode()) + DONE
        response = streaming.completion(io.BytesIO(wire), lambda: 2.)
        metrics = client.stream_metrics([client.Sample(1., 3., 0., response)])
        assert metrics["tpot_requests"] == int(n > 1)
        assert metrics.get("tpot_p95_s") == (0 if n > 1 else None)


@pytest.mark.parametrize("wire", [
    WIRE.replace(DONE, b""), WIRE.replace(USAGE, b""), WIRE.replace(b"length", b"error"),
    WIRE.replace(b"length", b"stop").replace(b"token_ids", b"missing_ids"),
    WIRE.replace(USAGE, USAGE + USAGE), WIRE.replace(b"3", b"2"),
    event([7, 8, 9]) + USAGE + DONE, event([7], "stop") + WIRE, b'data: {"error":"failed"}\n\n' + DONE,
])
def test_invalid_stream_fails_closed(wire: bytes) -> None:
    with pytest.raises(ValueError):
        streaming.completion(io.BytesIO(wire))


def test_local_http_stream_and_full_response_have_identical_ids() -> None:
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            assert self.path == "/v1/completions"
            if body.get("stream"):
                assert body["stream_options"]["include_usage"]
                data = WIRE
            else:
                data = b'{"choices":[{"token_ids":[7,8,9]}],"usage":{"completion_tokens":3}}'
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    with HTTPServer(("127.0.0.1", 0), Handler) as http:
        endpoint = Loopback(http.server_port)

        worker = threading.Thread(target=http.serve_forever, kwargs={"poll_interval": .01})
        worker.start()
        try:
            body = {"prompt": [90], "return_token_ids": True}
            streamed = body | {"stream": True, "stream_options": {"include_usage": True}}
            baseline, expected = client.drive(endpoint, [body], 1)
            metrics, actual = client.drive(endpoint, [streamed], 1, [0])
            assert actual == expected and "ttft_p95_s" not in baseline
            assert 0 < metrics["ttft_p95_s"] <= metrics["wall_s"]
            assert metrics["token_chunks"] == 2 and metrics["tpot_requests"] == 1
        finally:
            endpoint.close()
            http.shutdown()
            worker.join()


def test_reuse_consumes_chunk_terminator_and_never_retries_failed_posts():
    from http.client import RemoteDisconnected
    from http.server import ThreadingHTTPServer

    calls = []

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        disable_nagle_algorithm = True

        def do_POST(self):
            action = json.loads(self.rfile.read(int(self.headers["Content-Length"])))["action"]
            calls.append((action, self.client_address))
            if action == "drop":
                self.close_connection = True
                return
            self.send_response(307 if action == "redirect" else 200)
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            wire = WIRE + (b"data: {}\n\n" if action == "trailing" else b"")
            for chunk in (wire[:13], wire[13:]):
                self.wfile.write(b"%x\r\n" % len(chunk) + chunk + b"\r\n")
            self.wfile.write(b"0\r\n\r\n")

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as http:
        endpoint = Loopback(http.server_port)
        worker = threading.Thread(target=http.serve_forever, kwargs={"poll_interval": .01})
        worker.start()

        def send(action):
            return endpoint.post({"action": action, "stream": True})

        try:
            assert send("first")["choices"] == send("second")["choices"] == [{"token_ids": [7, 8, 9]}]
            with pytest.raises(RemoteDisconnected):
                send("drop")
            with pytest.raises(ValueError, match="after"):
                send("trailing")
            with pytest.raises(OSError, match="307"):
                send("redirect")
            assert send("last")["usage"]["completion_tokens"] == 3
            assert [action for action, _ in calls] == ["first", "second", "drop", "trailing", "redirect", "last"]
            assert len({addr for _, addr in calls[:3]}) == 1
            assert len({addr for _, addr in calls[2:]}) == 4
        finally:
            endpoint.close()
            http.shutdown()
            worker.join()
