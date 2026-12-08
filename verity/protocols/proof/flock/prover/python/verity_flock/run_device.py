"""The prover's device for Flock's run as a spec (`VStar.FlockRun`): its two programs, over the statement's files and one
`flock-circuit prove` process that speaks its wire to the device as to its verifier; under SPOT (`VStar.SpotFlockRun`),
the level's commitment; for Flock's plain run (`VStar.FlockPlainRun`), `PlainDevice`."""
from __future__ import annotations

import hashlib
import os
import select
import socket
import struct
import subprocess
from typing import IO

FILE, NEXT, COMMIT, ROW = "file", "next", "commit", "row"
PUBLIC = 1
PING = 9
OK = b"\x01"
HELLO, OPEN, REGISTER = 1, 3, 10


class Device:
    """`files` are the statement's files in its order; `prove` is the prover's command line but its `--verifier`, which
    the device adds as its own address. The process starts at the first `NEXT`."""

    def __init__(self, files: list[bytes], prove: list[str], log: IO[bytes] | None = None):
        self.bundle = b"".join(files)
        self._public = files[PUBLIC]
        self._listener = socket.create_server(("127.0.0.1", 0))
        host, port = self._listener.getsockname()[:2]
        self._command = [*prove, "--verifier", f"{host}:{port}"]
        self._log = log
        self._process: subprocess.Popen | None = None
        self._conn: socket.socket | None = None

    def file(self, handed: bytes) -> bytes:
        """The statement's bytes at the offset and length `handed` names (`be64 ‖ be64`)."""
        offset, length = struct.unpack(">QQ", handed)
        return self.bundle[offset:offset + length]

    def next(self, answer: bytes) -> bytes:
        """Write the verifier's `answer` to the prover, nothing before its first request, and give its next request; the
        device answers its `Ping`s itself."""
        return self._next(answer, {PING: OK})

    def _next(self, answer: bytes, own: dict[int, bytes], env: dict[str, str] | None = None) -> bytes:
        if self._conn is None:
            if answer:
                raise ValueError("an answer before the prover's first request")
            self._process = subprocess.Popen(self._command, stdin=subprocess.DEVNULL, stdout=self._log,
                                             stderr=self._log, env=env)
            self._conn = self._accept()
        else:
            self._send(answer)
        while True:
            frame = self._recv()
            if not frame or frame[0] not in own:
                return frame
            self._send(own[frame[0]])

    def commit(self, asked: bytes) -> bytes:
        """The level's commitment: SHA-512 of the public file, the registered population's instances, as the prover
        registers it before any coin."""
        return hashlib.sha512(self._public).digest()

    def programs(self) -> dict:
        return {FILE: self.file, NEXT: self.next}

    def close(self) -> int | None:
        """End the prover's process, which waits for the verdict that the run's last round keeps; its exit status."""
        if self._conn is not None:
            self._conn.close()
        self._listener.close()
        if self._process is None:
            return None
        if self._process.poll() is None:
            self._process.kill()
        return self._process.wait()

    def _accept(self) -> socket.socket:
        while True:
            ready, _, _ = select.select([self._listener], [], [], 1.0)
            if ready:
                conn, _ = self._listener.accept()
                return conn
            if self._process is not None and self._process.poll() is not None:
                raise ConnectionError(f"the prover exited {self._process.returncode} before it connected")

    def _send(self, frame: bytes) -> None:
        assert self._conn is not None
        self._conn.sendall(struct.pack("<I", len(frame)) + frame)

    def _exact(self, n: int) -> bytes:
        assert self._conn is not None
        out = bytearray()
        while len(out) < n:
            b = self._conn.recv(min(n - len(out), 1 << 20))
            if not b:
                status = None if self._process is None else self._process.poll()
                raise ConnectionError(f"the prover closed its connection (exit {status})")
            out += b
        return bytes(out)

    def _recv(self) -> bytes:
        (n,) = struct.unpack("<I", self._exact(4))
        return self._exact(n)


class PlainDevice(Device):
    """The device of Flock's plain run: its prover runs on fresh coins (`FC_COINS=fresh`), the device answers the
    requests that are no message of the run's itself (`Register` with the sample's frame it is handed, `Hello`, `Open`
    and `Ping` with `Ok`), and it cuts each of the prover's requests into its rows."""

    _rows: list[bytes]

    def row(self, handed: bytes) -> bytes:
        """Write each answer `handed` holds to the prover, reading its next request after each, and give row `index` of
        the last request read (`FlockPlainRun.ROW`)."""
        answers, register, index, first, copies = _unframe(handed, 5)
        own = {PING: OK, HELLO: OK, OPEN: OK, REGISTER: register}
        env = {**os.environ, "FC_COINS": "fresh"}
        if answers:
            for answer in _unframe(answers):
                request = self._next(answer, own, env)
            self._rows = _rows(request, _u64(first) == 1, _u64(copies))
        return self._rows[_u64(index)]

    def programs(self) -> dict:
        return {FILE: self.file, ROW: self.row}


def _rows(request: bytes, first: bool, copies: int) -> list[bytes]:
    """A request's rows (`FlockPlainFrames`): `root_B`'s nodes' of a `Commit`, a `Round`'s free elements' and its tops'
    after its first `copies`, which are `root_B`'s, none of a `Link`, and a proof's whole frame."""
    from . import rec_live as RL

    tag, *fields = RL.decode_req(request)
    if tag == RL.REQ_COMMIT:
        (_, root_b), = fields[1]
        words = RL.top_rows(root_b)
    elif tag == RL.REQ_ROUND:
        s = RL.split_round(fields[1], first)
        words = RL.message_rows(s.free) + [r for top in s.caps[copies:] for r in RL.top_rows(top)]
    elif tag == RL.REQ_LINK:
        words = []
    else:
        return [request]
    return [struct.pack(f"<{len(r)}H", *r) for r in words]


def _u64(b: bytes) -> int:
    return struct.unpack(">Q", b)[0]


def _unframe(handed: bytes, count: int | None = None) -> list[bytes]:
    """The parts of `Core.Protocol.frame`'s bytes, each after its big-endian 8-byte length, `count` of them if given."""
    parts, at = [], 0
    while at < len(handed):
        (n,) = struct.unpack_from(">Q", handed, at)
        parts.append(handed[at + 8:at + 8 + n])
        at += 8 + n
    if at != len(handed) or count is not None and len(parts) != count:
        raise ValueError(f"the row program is handed {count} framed parts")
    return parts
