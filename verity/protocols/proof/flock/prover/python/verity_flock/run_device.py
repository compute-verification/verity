"""The prover's device for Flock's run as a spec (`VStar.FlockRun`): its two programs, over the statement's files and one
`flock-circuit prove` process that speaks its wire to the device as to its verifier; under SPOT (`VStar.SpotFlockRun`),
the level's commitment; for Flock's plain run (`VStar.FlockPlainRun`), `PlainDevice`."""
from __future__ import annotations

import hashlib
import json
import os
import select
import socket
import struct
import subprocess
from collections.abc import Callable
from pathlib import Path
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


#: the inner statement's files in the plain run's order, as the outer device writes them
INNER_FILES = ("circuit.txt", "pub.bin", "partition.json", "program.json")
#: a V* part's files in Flock's run's order
PART_FILES = ("circuit.txt", "pub.bin", "partition.json", "program.json")
#: the statement a V* part's run proves (`Recursive.STATEMENT`)
PART_TAGS = "verity/flock-circuit"
#: the outer spec's programs (`VStar.RecOuter`)
STAGE, INNER_FILE, ROWS, PART, REGISTERED = "rec-stage", "rec-inner-file", "rec-rows", "rec-part", "rec-registered"


class OuterDevice(PlainDevice):
    """The prover's device for the plain run on the device's coin tree under recursion (`FlockPlainRun.deviceSpec`
    under `Core.Rec`) and for the outer spec after it. It keeps each of the run's requests with what the device was
    handed for it and the coins answering it, stages V*'s parts over the inner run from the openings of the run's
    commitments (`stage`), and then answers each part's run (Flock's run, `VStar.FlockRun`) in V*'s order, one `Device`
    a part, a part's run starting at its first file. `flock_run` is the `flock-run` executable, `statement` the plain
    run's statement, `work` where the inner run and the parts are staged, and `part_prove(d)` a part's prover command
    line over its staged directory `d`."""

    def __init__(self, files: list[bytes], prove: list[str], log: IO[bytes] | None = None, *, flock_run: Path,
                 statement: dict, tags: str, chunk: int, work: Path, part_prove: Callable[[Path], list[str]]):
        super().__init__(files, prove, log)
        self.inner = files
        self.flock_run, self.statement, self.tags, self.chunk = Path(flock_run), statement, tags, chunk
        self.work, self.part_prove, self._log = Path(work), part_prove, log
        #: each request read: its bytes, whether it is its rep's first round, its copies of level 0's top, its coins and
        #: the rows the device cut it into; a request of no rows is handed none of the first two, and keeps neither
        self.kept: list[list] = []
        self.parts: list[tuple[str, Path]] = []
        self._part: Device | None = None
        self._at = -1

    def _next(self, answer: bytes, own: dict[int, bytes], env: dict[str, str] | None = None) -> bytes:
        from . import rec_live as RL

        if answer and self.kept:
            self.kept[-1][3] = answer[5:] if answer[0] == RL.RESP_COINS else b""
        request = super()._next(answer, own, env)
        self.kept.append([request, False, 0, b"", []])
        return request

    def row(self, handed: bytes) -> bytes:
        answers, _, _, first, copies = _unframe(handed, 5)
        out = super().row(handed)
        if answers:
            self.kept[-1][1:] = [_u64(first) == 1, _u64(copies), self.kept[-1][3], self._rows]
        return out

    def file(self, handed: bytes) -> bytes:
        """Before `stage`, the inner statement's bytes; after it, the part's, the next part's run starting at offset 0."""
        if not self.parts:
            return super().file(handed)
        if struct.unpack(">QQ", handed)[0] == 0:
            if self._part is not None:
                self._part.close()
            self._at += 1
            name, d = self.parts[self._at]
            self._part = Device([(d / f).read_bytes() for f in PART_FILES], self.part_prove(d), self._log)
        assert self._part is not None
        return self._part.file(handed)

    def next(self, answer: bytes) -> bytes:
        assert self._part is not None, "a part's request before its run's first file"
        return self._part.next(answer)

    def close(self) -> int | None:
        if self._part is not None:
            self._part.close()
        return super().close()

    def outer_programs(self) -> dict:
        """The outer spec's programs (`VStar.RecOuter`): `STAGE` of the openings it is handed (each message and salt
        `u32le`-framed), the inner statement's bytes, the shared rows, and part `j`'s statement (`be64 j`), Flock's
        run's of its staged files (`flock-run statement`), and its registered reads (nothing for a part with none)."""
        return {STAGE: self._stage, INNER_FILE: lambda handed: Device.file(self, handed),
                ROWS: lambda _: (self.work / "rows.json").read_bytes(), PART: self._statement,
                REGISTERED: self._registered}

    def _stage(self, handed: bytes) -> bytes:
        parts, at = [], 0
        while at < len(handed):
            (n,) = struct.unpack_from("<I", handed, at)
            parts.append(handed[at + 4:at + 4 + n])
            at += 4 + n
        self.stage(list(zip(parts[::2], parts[1::2], strict=True)))
        return b""

    def _registered(self, handed: bytes) -> bytes:
        f = self.parts[_u64(handed)][1] / "registered.json"
        return f.read_bytes() if f.is_file() else b""

    def _statement(self, handed: bytes) -> bytes:
        _, d = self.parts[_u64(handed)]
        return self._lean("statement", PART_TAGS, *(d / f for f in PART_FILES)).strip().encode()

    def stage(self, openings: list[tuple[bytes, bytes]]) -> list[tuple[str, Path]]:
        """V*'s parts over the inner run, from `openings`, the openings of the run's commitments in its order (the files'
        chunks', then each request's rows', a withheld message's under an empty salt): the inner run's directory under
        `work/inner` as `rec_vstage` reads it (the challenger's record, `flock-run plain-transcript`; the prover's
        record of its tops, rows and salts, `private.json`; the proofs), the fold at its points (`flock-run
        inner-fold`), each part staged under `work/v` (`rec_vstage.stage`) with the shared rows (`work/rows.json`), and
        the parts by name in V*'s order (`flock-run statements`)."""
        from . import rec_live as RL
        from . import rec_vstage as VS

        w, inner = self.work, self.work / "inner"
        (inner / "session").mkdir(parents=True, exist_ok=True)
        files = [w / n for n in INNER_FILES]
        for p, b in zip(files, self.inner, strict=True):
            p.write_bytes(b)
        (w / "statement.json").write_text(json.dumps(self.statement))
        (w / "opened.bin").write_bytes(b"".join(_framed(x) for m, s in openings for x in (m, s)))
        (w / "coins.bin").write_bytes(b"".join(_framed(k[3]) for k in self.kept))
        public = self._lean("plain-transcript", self.tags, str(self.chunk), w / "statement.json", w / "opened.bin",
                            w / "coins.bin", *files)
        (inner / "public.json").write_text(public)
        salts = [s for _, s in openings][-(-sum(f["bytes"] for f in self.statement["files"]) // self.chunk):]
        roots, rounds, ks, at = {}, [], {}, 0
        for request, _, copies, _, rows in self.kept:
            tag, *fields = RL.decode_req(request)
            ss, at = salts[at:at + len(rows)], at + len(rows)
            if tag == RL.REQ_PROOF:
                table, rep, b = fields
                (inner / "session" / f"{table}.rep{rep}.bin").write_bytes(b)
            elif tag == RL.REQ_COMMIT:
                (table, root_b), = fields[1]
                roots[table] = RL._opening(root_b, ss)
            elif tag == RL.REQ_ROUND:
                stream, content = fields[0], fields[1]
                s = RL.split_round(content, stream not in ks)
                free = RL.message_rows(s.free)
                tops, t = [], len(free)
                for cap in s.caps[copies:] if rows else []:
                    n = len(RL.top_rows(cap))
                    tops.append(RL._opening(cap, ss[t:t + n]))
                    t += n
                ks[stream] = ks.get(stream, -1) + 1
                rounds.append({"stream": stream, "k": ks[stream], "tops": tops,
                               "elements": [RL.f128_hex(v) for v in s.free], "rows": free,
                               "salts": [x.hex() for x in ss[:len(free)]], "nonces": [x.hex() for x in s.nonces]})
        (inner / "private.json").write_text(json.dumps({"kind": RL.KIND + "/private", "tops": RL.TOPS, "roots": roots,
                                                        "rounds": rounds}))
        pts = VS.points(json.loads(public), VS.meta(files[0]), VS.instances(files[1]))
        (w / "points.json").write_text(json.dumps(pts))
        fold = json.loads(self._lean("inner-fold", w / "statement.json", w / "points.json", *files))
        VS.stage(inner, fold, w / "v", pts=pts, salts=w / "salts", part_jobs=1)
        (w / "rows.json").write_text(json.dumps(VS.staged_shared_rows(w / "v")))
        self.parts = [(s["name"], w / "v" / s["dir"]) for s in json.loads(self._lean("statements", *files))]
        return self.parts

    def _lean(self, *args) -> str:
        r = subprocess.run([str(self.flock_run), *map(str, args)], capture_output=True, text=True)
        if r.returncode:
            raise ValueError(f"flock-run {args[0]}: {r.stderr.strip() or r.stdout.strip()}")
        return r.stdout


def _framed(b: bytes) -> bytes:
    return struct.pack("<I", len(b)) + b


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
