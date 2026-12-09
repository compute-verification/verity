"""`wipe_stream`, the streamed wipe's native fill on the memory attester's CPUs: its labels are `streamed_wipe.label`'s
at the gates and past them, its stream is `wipe_party`'s fill frames byte for byte (a short last frame included), a
prover that left raises `ConnectionError` (the session stays unsigned, and `wipe_challenger.serve` says so), a streamer deriving other labels is refused at
its gate, and a wipe filled natively is judged as the Python fill's: accepted."""

from __future__ import annotations

import hashlib
import itertools
import logging
import random
import socket
import stat
import sys
import threading
import types

import pous_test_signer as ts
import pytest
from pous_fakes import Clock

from verity.protocols.accounting.memory.pous.attester import memory_attester as mc
from verity.protocols.accounting.memory.pous.prover import wipe_run
from verity.protocols.accounting.memory.pous.prover import wipe_store as WS
from verity.protocols.accounting.memory.pous.verifier import streamed_wipe as sw
from verity.protocols.accounting.memory.pous.attester import wipe_challenger as WC
from verity.protocols.accounting.memory.pous.verifier import wipe_party as WP
from verity.protocols.accounting.memory.pous.verifier import wipe_period as W
from verity.protocols.accounting.memory.pous.attester import wipe_stream as WN

KEY = hashlib.sha512(b"wipe stream test").digest()[:32]
SMALL = sw.WipeParams(1000, W.READS, 1, 1_000, (("gpu", 1000 * sw.LABEL_BYTES),))


def test_the_streamer_derives_the_labels(wipe_streamer) -> None:
    gate = wipe_streamer.gate()
    assert gate["gates"] == [list(g) for g in WN.GATES] and len(gate["sha256"]) == 64
    assert wipe_streamer.labels(KEY, 0, 300) == sw.labels(KEY, 0, 300)
    assert wipe_streamer.labels(KEY, (1 << 32) - 2, 4) == sw.labels(KEY, (1 << 32) - 2, 4)


def _frames(n: int, chunk: int) -> bytes:
    return b"".join(WP.FILL + s.to_bytes(8, "big") + min(chunk, n - s).to_bytes(4, "big")
                    + sw.labels(KEY, s, min(chunk, n - s)) for s in range(0, n, chunk))


def test_the_stream_is_wipe_partys_fill_frames(wipe_streamer) -> None:
    streamer = WN.Streamer(wipe_streamer.path, 3, 64)
    a, b = socket.socketpair()
    got: dict = {}

    def read() -> None:
        with b, b.makefile("rb") as f:
            got["bytes"] = f.read()

    t = threading.Thread(target=read)
    t.start()
    with a:
        stats = streamer.stream(KEY, 1000, a.fileno())
    t.join()
    assert got["bytes"] == _frames(1000, 64)
    assert stats["labels"] == 1000 and stats["bytes"] == 1000 * sw.LABEL_BYTES and stats["threads"] == 3


def test_a_prover_that_left_raises_connection_error(wipe_streamer) -> None:
    a, b = socket.socketpair()
    b.close()
    with a, pytest.raises(ConnectionError, match="the prover went away during the fill"):
        wipe_streamer.stream(KEY, 1 << 20, a.fileno())


def test_serve_says_that_the_prover_left(monkeypatch, caplog) -> None:
    """`wipe_challenger.serve`, whose `log` is its session log, leaves the session unsigned and says so on the module's
    logger."""
    coins = random.Random(b"wipe stream left").randbytes
    monkeypatch.setattr(WC, "secrets", types.SimpleNamespace(token_bytes=coins))
    monkeypatch.setattr(WC, "os", types.SimpleNamespace(urandom=coins))
    params = sw.WipeParams(256, 64, 1, 10_000, (("host-dram", 256 * sw.LABEL_BYTES),))
    a, b = socket.socketpair()
    got: dict = {}

    def side() -> None:
        with a, a.makefile("rwb") as f:
            got["c"] = WC.serve(f, WP.request_of("n0", params), signer=ts.TestSigner(b"left", 2), log=ts.session_log(),
                                reads=params.k, clock=itertools.count(10 ** 9, 1_000).__next__)

    with caplog.at_level(logging.WARNING, logger=WC.__name__):
        t = threading.Thread(target=side)
        t.start()
        with b, b.makefile("rwb") as f:
            wipe_run.answer(f, WS.Prover(params), 3)
        t.join()
    c = got["c"]
    assert c.ended is None and c.signed is None
    said = [r.getMessage() for r in caplog.records if r.name == WC.__name__]
    assert len(said) == 1 and said[0].startswith("the prover left before the wipe ended, so its session stays unsigned: ")


def test_a_streamer_deriving_other_labels_is_refused(tmp_path) -> None:
    fake = tmp_path / "wipe_stream"
    fake.write_text(f"#!{sys.executable}\nimport sys\nsys.stdin.readline()\nprint('{{}}')\n"
                    "start, count = int(sys.argv[3]), int(sys.argv[5])\n"
                    "print(*['00' * 64] * count, sep='\\n')\n")
    fake.chmod(fake.stat().st_mode | stat.S_IXUSR)
    with pytest.raises(RuntimeError, match=r"derives labels 0\.\.63 unlike streamed_wipe.label"):
        WN.Streamer(fake).gate()


@pytest.mark.parametrize("store", ["python", "host"])
def test_a_native_fill_is_judged_as_the_python_fill(wipe_streamer, store: str) -> None:
    """The challenger's side streams natively over a socket pair to `wipe_store.Prover` or to `wipe_store.StoreProver`
    on host memory, which reads each frame straight into staging; the signed session is accepted."""
    signer = ts.TestSigner(b"native fill " + store.encode(), 1)
    prover = WS.Prover(SMALL) if store == "python" else WS.StoreProver(SMALL, WS.HostMemory(), clock=Clock(10 ** 9, 1))
    a, b = socket.socketpair()
    got: dict = {}

    def native(key: bytes, n: int) -> None:
        got["fill"] = wipe_streamer.stream(key, n, a.fileno())

    def side() -> None:
        with a, a.makefile("rwb") as f:
            got["c"] = WC.serve(f, WP.request_of("n0", SMALL), signer=signer, log=ts.session_log(),
                                clock=Clock(10 ** 9, 1), fill=native)

    t = threading.Thread(target=side)
    t.start()
    with b, b.makefile("rwb") as f:
        answered = wipe_run.answer(f, prover, None)
    t.join()
    c = got["c"]
    a_ = W.answer(b"n0", c.commitment.session, (signer.public_key,), c.commitment, c.signed, ts.SCHEMES,
                  mc.TEST_PREFIX + W.PROTOCOL)
    assert a_["verdict"] == "accept" and c.ended == sw.COMPLETE and answered == W.READS, a_
    assert got["fill"]["labels"] == SMALL.labels and c.filled == SMALL.labels
    if store == "host":
        r = prover.record()
        assert r["fill"]["bytes"] == SMALL.labels * sw.LABEL_BYTES and r["reads"]["n"] == W.READS
