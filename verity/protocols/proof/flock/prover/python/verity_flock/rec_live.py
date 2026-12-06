"""``rec/inner-transcript/v1``: the inner session of a recursive session (hiding model architectures), run by the unmodified
Flock prover against a verifier that never sees the hidden statement or the prover's messages.

    python -m verity_flock.rec_live --listen 127.0.0.1:PORT --out DIR --schedule FILE [--draw FILE] [--sessions 1]
        [--lean BIN] [--coin-tree (--tree-from HOST:PORT [--tree-secret-file F] | --tree-test-os)]
    python -m verity_flock.rec_live --schedule-for STATEMENT         a statement's schedule (flock-circuit statement's output)
    python -m verity_flock.rec_live --schedule-of PUBLIC_JSON        a record's schedule, to compare with the one it was held to

The prover (``flock-circuit prove --verifier ADDR`` under ``FC_COINS=tree``, with ``--coin-tree``) speaks the live protocol (``live/src/lib.rs``) to
:class:`Proxy`, which runs on the prover's side. The proxy is the outer prover of the inner phase (live PROTOCOL.md §10.3): it
answers what the live server would, except that every coin comes from :class:`LiveCoinPart`, the verifier's side, which is shown
only the session's public schedule and salted hashes:

* ``Hello``: the pinned schedule's (profile, reps, flavor, tables, the link's shape), without Σ (a digest of the hidden
  statement), once the prover's, Σ aside, is the same canonical JSON (`canonical`); never the prover's own text or object;
* ``Commit``: each table's level-0 cap (``root_B``) as its salted top (`commit_top`), answered with the link points; root_F
  (Σ) stays with the prover. The tables come in the schedule's order (its ``roots``' names, sorted) and no other, so the
  order carries nothing of the prover's;
* each ``Round``: the salted top of each tree it commits (its ``BYTES`` frames that are caps), and ``c_k``, a hiding
  commitment to the round's free message, answered with the round's ``n`` coins.

**Salted tops.** A tree's top (a Ligerito cap of ``2^c`` nodes, 64 bytes each) is committed node by node, each node as a
registered row is (`top_rows`: its 32 u16 words and 32 zero words, one SHA-512 block; ``hm96-sha512/row/v1`` under its own
fresh 192-byte salt), so the challenger holds one ``b || c`` a node and V*'s openings each read their node as one row of the
registered value the verifier builds from them (`verity_flock.rec_outer`). The nodes and salts are the prover's
(``private.json``). Level 0's cap reaches the outer prover three times (``Commit``, the rep's binding round, Ligerito's first
absorb): it is committed once, at ``Commit``, and the outer prover refuses a binding round whose cap is not ``root_B``; a later
copy is counted (``level0``), never committed again. Copies are by position, never by value: a round's first ``level0``
caps, as the schedule's round names them, must each be its table's level-0 top, and every other cap is a fresh top,
whatever its value. A table with no root in the schedule's ``Commit`` (the
stacked table R) has its level-0 top committed as a salted top of its stream's binding round instead, and its later copies
counted the same way. That top is registered with the private circuit at staging (`register_top`,
`verity_flock.rec_session.stage_stacked`): its nodes are registered rows under salts sampled once, and the staged statement's
circuit registration (``verity/registration/v2``, `verity_flock.inner_registered.bind`; this directory's copy
``REGISTRATION``), whose digest META binds (``bound``), names them as one more ``registered`` entry, named for the table.
The outer prover refuses a registration whose digest is not META's, a table that has neither a root at ``Commit`` nor a
registered top, and a binding round whose cap is not the registered top's or whose statement digest is not the one the
circuit reps' binding rounds absorbed (so META, and the registration it binds, precede the stream's first coin); the
round's salted top is the registered one, ``b || c`` for ``b || c``, so the verifier rebuilds the entry from that round's
top alone (`top_entry`). The inner trees' leaves need no salt of their own (the statement's
``flock-leaf/sha512-unsalted``, `verity_flock.circuit.LEAF_SCHEME_PLAIN`): nothing about a tree but its salted top leaves the
outer prover.

**The schedule.** The proxy holds the session to a pinned schedule (`schedule_of`: the public ``Hello``, each table's root
node count, the number of ``Link``'s ``y`` elements, every stream's parent, position and round count, and per round its
stream, index, coin count, its salted tops' node counts, its copies of a level-0 top and its message-row count).
``--schedule`` gives it and is required: `schedule_for` derives it from the statement's public shape alone (``flock-circuit
statement``), never from a session the prover ran, and `serve` writes it to ``OUT/schedule.json`` before the first session. A
request that leaves the schedule, or a ``Link`` whose ``y`` is not the schedule's number of zero elements (the prover sends
zeros), is refused ``ZK-SERVER-REFUSED`` before the challenger sees it. A refusal, or a session that ends without ``Finish``,
is a **stop**: the challenger's record says so (``end``: ``stop``, not why), and `serve` writes that record and counts the
session.

**The send check.** With ``--lean`` (required) every session's send check is Lean's: each
request goes to ``flock-zk-server live`` (`LeanZkServer`, `Flock.ZkServer.liveWith`) before the proxy handles it, a refusal
there stops the session, and every call on the challenger's live-coin part is one of the messages Lean sent for the request (`deliver`),
with the salts Lean drew. The proxy handles the request too, for the prover's side (the answers, the session record,
``private.json``), and stops the session unless it sends the same messages and samples the same salts. Under the coin tree
Lean is given the tree's spec and holds the prover's ``Hello`` to it (`Flock.ZkServer.treeHello`); the challenger's live-coin part's
messages are the live-coin session's. Lean's outer prover refuses a binding round of a registered top, so
`verity_flock.rec_session.serve`'s sessions keep the Python send check, held to Lean's by ``test_zk_server_agreement``.

**Live coins.** Each round's coins are flipped by the challenger's live-coin part when the round's commitments reach it, never before
(`RecursiveKS`'s game and `RecursiveZK` sample them so, and `Flock.ZkServer.Contract`'s ``coins`` rule lets coins out only
after the commitments the schedule owes); `serve`'s challenger commits to none. A challenger may instead commit to every
coin before the session (`LiveCoinPart.commit_coins`, from the schedule alone: one hm96-sha512 commitment a round, the link
points as round 0 of stream ``link``, each to `coin_message` under a fresh salt of the challenger's). A proxy given those
commitments (``commitments``) stops a session whose coins do not open their commitment or come without an opening, and a
proxy given none stops one whose coins come with an opening, as the contract decides under the public input's ``coins``.

**The coin tree.** Under the challenger's coin tree (``--coin-tree``, `INNER_COIN_SPEC`; the prover under ``FC_COINS=tree``
with ``FC_COIN_STREAMS`` naming the streams after the circuit's reps) the challenger's live-coin part takes each session's tree from its
source (`TreeSource`): the challenger's device (``--tree-from``), which at ``Hello`` samples a nonce of its own, then the tree's
key and every coin of the session (`verity.commitments.coin_tree`), logs the tree and answers with the nonce, the root and
the key, and opens each round only once given what the round answers (`link_after`, `round_after`), logging each opening;
or, in tests alone, this host's generator (``--tree-test-os``, `OsTree`). The proxy answers the prover's ``Hello`` with the
root and the key, checks each round's coins against the root before it hands them on (`coin_tree.check`; a coin that does
not open stops the session), and hands on the coins alone, so the outer prover's contract sees live coins without an opening.
The prover's ``Hello`` must name the tree's spec (its own nonce is not the session's); the session record's ``Hello`` is the
pinned one with Σ and the coins with the challenger's nonce, and its ``coin_tree`` the key, nonce, root and spec
(`Flock.CoinTree.checkHello`, ``checkRecord``).

**The sample.** ``Register`` is answered with the verifier's sample (``--draw``, `full_draw`: the stratified sampling design at K = the
population over the verifier's own program and partition object, so every stratum samples all its units), or ``null``
without one; the session record keeps it as ``unit_draw``. The prover then proves the sampled proof blocks' statement, the
population's in order with the sample in its header, so its Σ is the sampled statement's and its shape (and the schedule) the
population's. ``verify`` holds the sample to its own sampling design (``--stratified N --program --partition``): a session without one
is refused (D12), and the soundness headline at the full sample has no sampling term.

A round's content is the transcript-v2 frames the prover absorbed since its last squeeze (`Flock.Transcript`). `split_round`
sorts them: the domain and labels are public constants and are dropped; a ``BYTES`` frame is a cap (committed as its salted
top), a proof-of-work nonce (8 bytes, `0`, dropped: with live coins grinding buys nothing) or, in a rep's first round, the
statement digest (dropped: it is a function of the hidden statement); the observed field elements are the free message ``F_k``. ``F_k`` is
laid out as one row of whole :data:`ROW_WORDS`-word blocks (each element 8 words, its 16 bytes lo LE then hi LE; the last
block zero-padded) and committed as a registered row is (``verity.protocols.proof.spot.verifier.one_stage.registered``:
``hm96-sha512/row/v1`` under its own fresh 192-byte salt), so ``c_k`` is that row's ``b || c``: one commitment a round, as
one port of V*'s algebra reads it. A round with no free message has an empty ``c_k``. The row and salt are the prover's:
V*'s algebra opens each round's row against the registered value the verifier builds from that round's ``c_k`` of both reps
(`message_row`, `commit_rows`).

At ``Finish`` the proxy writes the session directory (``session.json``, a ``flock-live-session/v1`` record that
``flock-circuit replay`` and the Lean verifier check, and ``<table>.rep<r>.bin``), the challenger's record ``public.json``
(``rec/inner-transcript/v1``: everything the verifier saw and issued, ``tops`` naming how its tops are salted) and the
prover's ``private.json`` (every top's nodes and every round's rows, with their salts), and answers the prover with a verdict
that says nothing was verified: the inner proof is V*'s witness.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import socket
import struct
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from verity.circuits.codec import canonical_json
from verity.commitments import domains as DM
from verity.commitments import coin_tree as CT
from verity.commitments import hm96

from . import lean_child as LC
from .rec_algebra import fast100
from .record_text import session_text

KIND = DM.REC_INNER_TRANSCRIPT
SESSION_KIND = DM.FLOCK_LIVE_SESSION
#: the circuit registration the session was held to (``verity/registration/v2``, written at staging and bound by META:
#: `verity_flock.inner_registered.REGISTRATION`), copied into the session directory: its ``registered`` entries include
#: the top of each table with no root at ``Commit``
REGISTRATION = "circuit-registration.json"
#: how a record's tree tops are salted: each 64-byte node a registered row (``hm96-sha512/row/v1``) under its own salt
#: (`commit_top`)
TOPS = DM.HM96_SHA512_NODE_ROW

OP_DOMAIN, OP_LABEL, OP_OBSERVE, OP_SQUEEZE, OP_BYTES = 1, 2, 3, 4, 5
KIND_SCALAR, KIND_SLICE = 1, 2
LABEL_R1CS = b"flock-r1cs-v0"
NONCE_BYTES = 8
CAP_NODE_BYTES = hm96.SHA512.digest_bytes

REQ_HELLO, REQ_LINK, REQ_OPEN, REQ_ROUND, REQ_PROOF, REQ_FINISH, REQ_COMMIT, REQ_PRIME, REQ_PING, REQ_REGISTER = range(1, 11)
RESP_OK, RESP_COINS, RESP_REFUSED, RESP_VERDICT, RESP_WORDS, RESP_SAMPLE = range(1, 7)

#: u16 words per block of a message row: one SHA-512 block, 8 field elements
ROW_WORDS = 64
#: `Flock.ZkServer.Contract.COINS_TAG`: the coin message's tag
COINS_TAG = DM.ZK_SERVER_COINS.encode() + b"\0"
#: the stream name of the link points' coins (``Commit``'s answer), round 0, in the challenger's commitments and the transcript
LINK_COINS = "link"
COINS_KIND = "rec/inner-coins/v0"
F_WORDS = 8
MASK64 = (1 << 64) - 1

#: a flock-circuit statement's session (`schedule_for`): its one table, fast100's reps, the link's points (one ``y``
#: element each, a table) and each point's free in-block coordinates (``circuit.rs`` ``PT_LOCAL``; ``nbl`` block ones follow)
TABLE, REPS, LINK_POINTS, PT_LOCAL = "circuit", 2, 2, 24
#: the stacked table R (`stacked_rounds`)
STACKED = "stacked"
#: the sparse phase, a stream a rep (`sparse_rounds`), each its rep's child at the rep's end
SPARSE = "sparse"
#: the inner session's coin tree (`RecVStar.innerCoinSpec`): the session's stream, every stream a schedule may open
#: (`schedule_for`), at ``flock-circuit``'s rounds and block; the prover names it with ``FC_COINS=tree`` and
#: ``FC_COIN_STREAMS`` set to the streams after the circuit's reps
INNER_COIN_SPEC = CT.Spec((CT.SESSION, *(f"{TABLE}/rep{r}" for r in range(REPS)), *(f"{SPARSE}/rep{r}" for r in range(REPS)),
                           f"{STACKED}/rep0"), 9, 512)


# --- wire codec (live/src/lib.rs `Req`, `Resp`) -------------------------------------------------------------------------------

class _Cur:
    def __init__(self, b: bytes, at: int = 1):
        self.b, self.at = b, at

    def u32(self) -> int:
        if self.at + 4 > len(self.b):
            raise ValueError("short frame")
        v = struct.unpack_from("<I", self.b, self.at)[0]
        self.at += 4
        return v

    def u64(self) -> int:
        if self.at + 8 > len(self.b):
            raise ValueError("short frame")
        v = struct.unpack_from("<Q", self.b, self.at)[0]
        self.at += 8
        return v

    def bytes(self) -> bytes:
        n = self.u32()
        if self.at + n > len(self.b):
            raise ValueError("short frame")
        v = self.b[self.at:self.at + n]
        self.at += n
        return v

    def str(self) -> str:
        return self.bytes().decode()


def decode_req(b: bytes) -> tuple:
    """``(tag, *fields)`` in ``Req``'s field order."""
    if not b:
        raise ValueError("empty frame")
    c, t = _Cur(b), b[0]
    if t == REQ_HELLO:
        return t, c.str()
    if t in (REQ_LINK, REQ_PING):
        return t, c.bytes()
    if t == REQ_OPEN:
        return t, c.str(), c.str(), c.bytes(), c.u64()
    if t == REQ_ROUND:
        return t, c.str(), c.bytes(), c.u32()
    if t == REQ_PROOF:
        return t, c.str(), c.u32(), c.bytes()
    if t in (REQ_FINISH, REQ_REGISTER):
        return (t,)
    if t == REQ_COMMIT:
        root_f = c.bytes()
        lists = []
        for _ in range(2):
            lists.append([(c.str(), c.bytes()) for _ in range(c.u32())])
        return t, root_f, lists[0], lists[1]
    if t == REQ_PRIME:
        return t, c.bytes(), c.u32()
    raise ValueError(f"unknown request tag {t}")


def _put_bytes(b: bytes) -> bytes:
    return struct.pack("<I", len(b)) + b


def encode_req(t: int, *f) -> bytes:
    """``Req::encode`` (tests drive the proxy with it)."""
    if t == REQ_HELLO:
        return bytes([t]) + _put_bytes(f[0].encode())
    if t in (REQ_LINK, REQ_PING):
        return bytes([t]) + _put_bytes(f[0])
    if t == REQ_OPEN:
        return bytes([t]) + _put_bytes(f[0].encode()) + _put_bytes(f[1].encode()) + _put_bytes(f[2]) + struct.pack("<Q", f[3])
    if t == REQ_ROUND:
        return bytes([t]) + _put_bytes(f[0].encode()) + _put_bytes(f[1]) + struct.pack("<I", f[2])
    if t == REQ_PROOF:
        return bytes([t]) + _put_bytes(f[0].encode()) + struct.pack("<I", f[1]) + _put_bytes(f[2])
    if t in (REQ_FINISH, REQ_REGISTER):
        return bytes([t])
    if t == REQ_COMMIT:
        out = bytes([t]) + _put_bytes(f[0])
        for lst in (f[1], f[2]):
            out += struct.pack("<I", len(lst)) + b"".join(_put_bytes(n.encode()) + _put_bytes(v) for n, v in lst)
        return out
    raise ValueError(f"no encoder for request tag {t}")


def f128_bytes(v: int) -> bytes:
    return struct.pack("<QQ", v & MASK64, v >> 64)


def record_bytes(record: dict) -> str:
    """The challenger's record as ``public.json`` holds it: ``json.dumps(…, indent=1)`` with its rounds first, the
    format Lean's total reader reads (`Flock.RecRecord.readRecord`, which `recordW` writes)."""
    return json.dumps({"rounds": record["rounds"], **{k: v for k, v in record.items() if k != "rounds"}}, indent=1)


def f128_hex(v: int) -> str:
    """The record's form: hi then lo, each 16 hex digits (``f128_hex`` in lib.rs)."""
    return f"{v >> 64:016x}{v & MASK64:016x}"


def resp_ok() -> bytes:
    return bytes([RESP_OK])


def resp_coins(coins: list[int]) -> bytes:
    return bytes([RESP_COINS]) + struct.pack("<I", len(coins)) + b"".join(f128_bytes(c) for c in coins)


def resp_str(tag: int, s: str) -> bytes:
    return bytes([tag]) + _put_bytes(s.encode())


def decode_resp(b: bytes) -> tuple:
    c, t = _Cur(b), b[0]
    if t == RESP_OK:
        return (t,)
    if t == RESP_COINS:
        n = c.u32()
        return t, [c.u64() | (c.u64() << 64) for _ in range(n)]
    if t in (RESP_REFUSED, RESP_VERDICT, RESP_SAMPLE):
        return t, c.str()
    raise ValueError(f"unknown response tag {t}")


def read_frame(f) -> bytes | None:
    """One length-prefixed frame, or None at a clean end of stream."""
    head = f.read(4)
    if not head:
        return None
    if len(head) < 4:
        raise ValueError("truncated frame length")
    n = struct.unpack("<I", head)[0]
    b = f.read(n)
    if len(b) != n:
        raise ValueError("truncated frame")
    return b


def write_frame(f, b: bytes) -> None:
    f.write(struct.pack("<I", len(b)) + b)
    f.flush()


# --- a round's content ----------------------------------------------------------------------------------------------------------

def frames(content: bytes) -> list[tuple[int, int, int, bytes]]:
    """The transcript-v2 frames of a round's content: ``(op, kind, len, payload)``; a squeeze's payload is empty."""
    out, at = [], 0
    while at < len(content):
        if at + 16 > len(content):
            raise ValueError("a truncated frame header")
        op, kind, n = content[at], content[at + 1], struct.unpack_from("<Q", content, at + 8)[0]
        at += 16
        size = 16 * n if op == OP_OBSERVE else 0 if op == OP_SQUEEZE else n
        if op not in (OP_DOMAIN, OP_LABEL, OP_OBSERVE, OP_SQUEEZE, OP_BYTES):
            raise ValueError(f"unknown frame op {op}")
        if at + size > len(content):
            raise ValueError("a frame overruns its round")
        out.append((op, kind, n, content[at:at + size]))
        at += -(-size // 16) * 16
    return out


@dataclass
class Split:
    """A round sorted: its caps (public), its free message (field elements, the prover's), what was dropped, its coin count."""

    caps: list[bytes] = field(default_factory=list)
    free: list[int] = field(default_factory=list)
    nonces: list[bytes] = field(default_factory=list)
    digest: bytes | None = None
    n: int = 0


def split_round(content: bytes, first_of_rep: bool) -> Split:
    """`frames` sorted (the module docstring). ``first_of_rep``: the round binds the statement (a rep stream's first round:
    ``LABEL_R1CS``, the statement digest, then the level-0 cap)."""
    s, binding = Split(), None
    fr = frames(content)
    if not fr or fr[-1][0] != OP_SQUEEZE:
        raise ValueError("a round without its squeeze")
    for op, kind, n, p in fr:
        if op == OP_LABEL:
            if first_of_rep and p == LABEL_R1CS and binding is None:
                binding = 0
        elif op == OP_BYTES:
            if binding == 0:
                s.digest, binding = p, 1
            elif binding == 1:
                if len(p) % CAP_NODE_BYTES or not p:
                    raise ValueError(f"a level-0 cap of {len(p)} bytes")
                s.caps.append(p)
                binding = 2
            elif len(p) == NONCE_BYTES:
                s.nonces.append(p)
            elif p and len(p) % CAP_NODE_BYTES == 0:
                s.caps.append(p)
            else:
                raise ValueError(f"a BYTES frame of {len(p)} bytes is neither a cap nor a nonce")
        elif op == OP_OBSERVE:
            if (kind == KIND_SCALAR and n != 1) or kind not in (KIND_SCALAR, KIND_SLICE):
                raise ValueError(f"an observe of kind {kind} and length {n}")
            s.free += [int.from_bytes(p[16 * i:16 * i + 8], "little") | (int.from_bytes(p[16 * i + 8:16 * i + 16], "little") << 64)
                       for i in range(n)]
    if first_of_rep and binding != 2:
        raise ValueError("a rep's first round binds no statement digest and level-0 cap")
    s.n = fr[-1][2]
    return s


def message_rows(free: list[int]) -> list[list[int]]:
    """``F_k`` as its round's one row (none for an empty message): element ``i`` is words ``8 i ..``, its lo then hi 64 bits
    as little-endian u16 words, zero words up to whole blocks of :data:`ROW_WORDS`."""
    words: list[int] = []
    for v in free:
        words += [(v >> (16 * j)) & 0xFFFF for j in range(F_WORDS)]
    return [words + [0] * (-len(words) % ROW_WORDS)] if words else []


def row_elements(row: list[int]) -> list[int]:
    """`message_rows`' inverse on one row: its ``len(row) / 8`` field elements (the padding's zeros last)."""
    return [sum(row[F_WORDS * i + j] << (16 * j) for j in range(F_WORDS)) for i in range(len(row) // F_WORDS)]


def commit_rows(rows: list[list[int]], salts: list[bytes]) -> list[bytes]:
    """Each row's ``b || c`` as a registered row's (``hm96-sha512/row/v1`` over ``sha512/row/v1``, role x)."""
    from verity.commitments.rowleaf import ROLE_X, sha512_row_digest

    inst = hm96.SHA512
    return [inst.commit_string(inst.default_key, sha512_row_digest(r, 16, ROLE_X), s) for r, s in zip(rows, salts, strict=True)]


def top_nodes(top: bytes) -> list[bytes]:
    if not top or len(top) % CAP_NODE_BYTES:
        raise ValueError(f"a tree top of {len(top)} bytes")
    return [top[i:i + CAP_NODE_BYTES] for i in range(0, len(top), CAP_NODE_BYTES)]


def top_rows(cap: bytes) -> list[list[int]]:
    """A tree's top as registered rows, one a node: its 64 bytes as 32 little-endian u16 words, then 32 zero words."""
    if not cap or len(cap) % CAP_NODE_BYTES:
        raise ValueError(f"a top of {len(cap)} bytes is not whole {CAP_NODE_BYTES}-byte nodes")
    return [[cap[i + j] | (cap[i + j + 1] << 8) for j in range(0, CAP_NODE_BYTES, 2)] + [0] * (ROW_WORDS - CAP_NODE_BYTES // 2)
            for i in range(0, len(cap), CAP_NODE_BYTES)]


def commit_top(cap: bytes, salts: list[bytes]) -> list[bytes]:
    """A top's hiding commitment: each node's ``b || c`` as a registered row's (`top_rows`), one salt a node."""
    return commit_rows(top_rows(cap), salts)


def coin_message(stream: str, k: int, coins: list[int]) -> bytes:
    """What the challenger commits to for round ``k`` of ``stream``'s coins (`Flock.ZkServer.Contract.coinMsg`): the tag,
    the stream's UTF-8 bytes after their length, the round, the coin count (each 4 bytes big-endian), then each coin's 16
    bytes (`f128_bytes`)."""
    s = stream.encode()
    return COINS_TAG + struct.pack(">I", len(s)) + s + struct.pack(">II", k, len(coins)) + b"".join(f128_bytes(c) for c in coins)


def coin_commitment(stream: str, k: int, coins: list[int], salt: bytes) -> bytes:
    """The challenger's commitment to a round's coins: hm96-sha512's ``b || c`` of SHA-512(`coin_message`) under ``salt``
    (`Flock.ZkServer.Contract.commitBC`, the commit items' commitment); ``salt`` is its opening."""
    inst = hm96.SHA512
    return inst.commit_string(inst.default_key, hashlib.sha512(coin_message(stream, k, coins)).digest(), salt)


def refused(what: str) -> str:
    return f"ZK-SERVER-REFUSED: {what}"


def canonical(v) -> str:
    """``v`` as the outer prover compares it with the pinned schedule: JSON with sorted keys and no spaces, so ``2`` and ``2.0``
    (or ``true`` and ``1``) differ."""
    return canonical_json(v).decode()


def rep_rounds(m: int, k_log: int, claims: int) -> list[tuple[int, list[int], int, int]]:
    """One fast100 rep's rounds for a table of ``2^m`` packed elements, ``2^k_log`` a block, with ``claims`` claims (2 and the
    statement's extra ones): each round's coin count, the node counts of the tops it commits, its copies of level 0's top
    (committed once, at ``Commit``) and the number of field elements the prover absorbs before its squeeze (one message row
    when there are any: `message_rows`), in `rec_algebra.run`'s order of samples."""
    sch = fast100(m)
    lv, R = sch.levels, len(sch.levels) - 1
    cap = lambda level: [1 << lv[level].cap]
    # the zerocheck (the binding round, its point, round 1's ab and c, one round a variable), the lincheck, the ring switches
    out = [(6, [], 1, 0), (m - 13, [], 0, 0), (1, [], 0, 128)] + [(1, [], 0, 2)] * (m - 5) + [(1, [], 0, 0)]
    out += [(1, [], 0, 2)] * (k_log - 6) + [(1, [], 0, 64)] + [(7, [], 0, 128)] * claims + [(claims, [], 0, 0)]
    # Ligerito: level 0's cap again and its k0 challenges, then per level its OOD pair, queries and sumcheck challenges

    def level(i: int, split: int) -> list:
        q = lv[i].q
        return [(split, cap(i + 1), 0, 4), (1, [], 0, 5), (split, [], 0, 0), (1, [], 0, 5), (q, [], 0, 0),
                ((q - 1).bit_length(), [], 0, 0), (1, [], 0, 4)]

    split = sch.n - sch.k0 + 1
    out += [(sch.n, [], 1, 1), (1, [], 0, 1)] + [(2, [], 0, 4)] * sch.k0 + level(0, split)
    for i in range(R):
        if split < 4:
            raise ValueError(f"m = {m}: ligerito's split_dim < k")
        out += [(2, [], 0, 0)] + [(2, [], 0, 4)] * 3
        ext = split - 4
        if i + 1 < R:
            split = ext + 1
            out += level(i + 1, split)
        else:
            out += [(lv[R].q, [], 0, 4 + (2 << ext)), ((lv[R].q - 1).bit_length(), [], 0, 0), (1, [], 0, 0)]
    return out


def zp_round(m: int, k_log: int) -> int:
    """The index in `rep_rounds` of the round that absorbs z_partial (64 elements) and squeezes r′."""
    return m + k_log - 7


def holo_rounds(m: int, k_log: int, claims: int) -> list[tuple[int, list[int], int, int]]:
    """`rep_rounds` with hidden unit circuits (`rec_algebra.Shape.holo`): z_partial's round squeezes nothing (its frames end
    in a squeeze of no coins, `verity_flock.rec_session`; `rec_algebra.RoundCoins` skips it), and a round of its own absorbs h (64
    elements) and squeezes r′ (`rec_algebra.h_round`)."""
    out, k = rep_rounds(m, k_log, claims), zp_round(m, k_log)
    if out[k] != (1, [], 0, 64):
        raise AssertionError(f"round {k} is not z_partial's")
    return out[:k] + [(0, [], 0, 64), (1, [], 0, 64)] + out[k + 1:]


def stacked_rounds(m: int) -> list[tuple[int, list[int], int, int]]:
    """The stream of the stacked table R (``2^m`` cells) that the opening-only prover runs (``flock-circuit
    stacked``, its one rep): the binding round, which commits R's level-0 top (R has no root at ``Commit``; the top is the
    registered one, `register_top`) and also absorbs
    the first claim's s_hat_v and squeezes its ring switch's coins, then `rep_rounds`' second ring switch, the gammas and
    Ligerito at fast100(m)."""
    if type(m) is not int or not 22 <= m <= 35:
        raise ValueError(f"the stacked table's m is 22 to 35, not {m}")
    return [(7, [1 << fast100(m).levels[0].cap], 0, 128)] + rep_rounds(m, 6, 2)[m + 1:]


def sparse_rounds(sh) -> list[tuple[int, list[int], int, int]]:
    """A rep's sparse phase at `verity_flock.rec_sparse`'s shape ``sh`` (`rec_sparse.prove`'s samples, each message one row): ζ_c,
    H2's rounds, v2's (no coins), H3's, u's (ζ_p), with T > 1 vt's (ρ_t), and last the registered claim's (no coins), whose
    ``c_k`` fixes ``rec-claim``'s row."""
    from .rec_sparse import PRE_ROUNDS

    out = [(PRE_ROUNDS, [], 0, 0)] + [(1, [], 0, 2)] * PRE_ROUNDS + [(0, [], 0, 1)]
    out += [(1, [], 0, d) for d in sh.degrees] + [(sh.P_LOG, [], 0, sh.PP)]
    return out + ([(sh.T_LOG, [], 0, sh.T)] if sh.stacked else []) + [(0, [], 0, 1)]


def schedule_for(statement: dict, holo: bool = False, stacked: int | None = None, sparse=None) -> dict:
    """The schedule of a flock-circuit statement's inner session (one table, fast100's two reps, live OS coins) from the
    statement's public shape alone: ``dense_m``, ``k_log``, ``nbl`` and ``regions`` of ``flock-circuit statement``'s
    ``STATEMENT`` record (`statement_of`), the four numbers the schedule reveals anyway. Each region adds one extra claim a
    link point. ``holo``: hidden unit circuits' rounds (`holo_rounds`). ``sparse``: the bucket's `rec_sparse.Shape`; each
    rep's sparse stream (`sparse_rounds`), opened at its rep's end, follows both reps'. ``stacked``: the stacked table's
    ``m``; its stream (`stacked_rounds`) comes last, and its binding round commits its registered top (`register_top`):
    Hello and Commit are the circuit table's alone, the statement's own."""
    m, k_log, nbl, regions = (statement.get(k) for k in ("dense_m", "k_log", "nbl", "regions"))
    if not all(type(v) is int and v >= 0 for v in (m, k_log, nbl, regions)):
        raise ValueError("a STATEMENT record names dense_m, k_log, nbl and regions")
    rep = (holo_rounds if holo else rep_rounds)(m, k_log, 2 + LINK_POINTS * regions)
    streams = {f"{TABLE}/rep{r}": rep for r in range(REPS)}
    at = {s: ("", 0) for s in streams}
    roots = {TABLE: 1 << fast100(m).levels[0].cap}
    if sparse is not None:
        for r in range(REPS):
            streams[f"{SPARSE}/rep{r}"], at[f"{SPARSE}/rep{r}"] = sparse_rounds(sparse), (f"{TABLE}/rep{r}", len(rep))
    if stacked is not None:
        streams[f"{STACKED}/rep0"], at[f"{STACKED}/rep0"] = stacked_rounds(stacked), ("", 0)
    return {"kind": KIND + "/schedule",
            "hello": {"digests": "sha512", "flavor": "rs", "link": {"m": PT_LOCAL + nbl, "points": LINK_POINTS}, "profile": "fast100",
                      "reps": REPS, "rounds": "bytes retained", "tables": list(roots)},
            "roots": roots, "link": {"y": LINK_POINTS},
            "streams": {s: {"parent": at[s][0], "at": at[s][1], "rounds": len(rs)} for s, rs in streams.items()},
            "rounds": [{"stream": s, "k": k, "n": n, "tops": tops, "level0": level0, "commits": int(e > 0)}
                       for s, rs in streams.items() for k, (n, tops, level0, e) in enumerate(rs)]}


def full_draw(program, query: dict) -> dict:
    """The verifier's sample for an inner session over its own program and partition query: the stratified sampling design at K = the
    population (`one_stage.draw.derive`), whose every stratum samples all its units (`stratum_k(N, size, N) = size`), so the
    sample is every unit, ascending. ``verify --stratified N --program --partition`` derives the same sampling design."""
    from verity.protocols.proof.spot.verifier.one_stage import draw as D
    from verity.protocols.proof.spot.verifier.one_stage import partition as P

    n = sum(hi - lo for _, rs in P.strata(program, query) for lo, hi in rs)
    sampling_design = D.derive(program, query, {"law": "stratified", "k": n})
    if any(s["k"] != sum(hi - lo for lo, hi in s["units"]) for s in sampling_design["strata"]):
        raise ValueError("the stratified sampling design at K = the population leaves a unit undrawn")
    return {**sampling_design, "population": n, "units": list(range(n))}


#: `RecSetup.noInnerSample`: the verifier's refusal, last in a session's verdict, of a session over an inner session whose
#: record holds no sample
NO_INNER_SAMPLE = ("refused: the inner session's record (--rec-inner-session) holds no draw (unit_draw): the recursion's inner "
                 "session is drawn (the challenger's live-coin part's full draw, rec_live.full_draw), the only inner session the recursion's "
                 "proof covers")


def _not_json(c: str):
    raise ValueError(f"{c} is not JSON")


def inner_draw(record: str):
    """The inner session's sample: its record's ``unit_draw`` (`Proxy.session_record`) as the verifier reads it
    (`RecCoins.recordDraw`: absent or null, or a record that is not a JSON object, is none). The verifier refuses every
    session over an inner session without one (`RecSetup.innerSampled`, last in its verdict), so V*'s statements over it
    would all be refused: ValueError (`NO_INNER_SAMPLE`)."""
    try:
        j = json.loads(record, parse_constant=_not_json)
    except ValueError:
        j = None
    d = j.get("unit_draw") if isinstance(j, dict) else None
    if d is None:
        raise ValueError(NO_INNER_SAMPLE)
    return d


def statement_of(text: str) -> dict:
    """The ``STATEMENT`` record in ``flock-circuit statement``'s output (its other lines ignored), or the text as one JSON
    object."""
    for line in text.splitlines():
        if line.startswith("STATEMENT\t"):
            return json.loads(line.split("\t", 1)[1])
    return json.loads(text)


ROUND_KEYS = {"stream", "k", "n", "tops", "level0", "commits"}


def _plain_str(s: str) -> bool:
    return all(c not in '"\\' and ord(c) >= 0x20 for c in s)


def _plain(v) -> bool:
    """`Flock.ZkServer.plain`: a value whose numbers are naturals and whose strings and keys hold no ``"``, ``\\`` or
    control character."""
    if v is None or type(v) is bool:
        return True
    if type(v) is int:
        return v >= 0
    if isinstance(v, str):
        return _plain_str(v)
    if isinstance(v, list):
        return all(_plain(x) for x in v)
    return isinstance(v, dict) and all(_plain_str(k) and _plain(x) for k, x in v.items())


def check_schedule(s) -> dict:
    """``s``, if it is a schedule a session can be held to (every field of the type `schedule_of` gives it, a plain
    ``Hello`` naming no ``coins``, each round just its six fields, and each stream's rounds, at least one, numbered 0, 1, …
    in the schedule's order, as many as its ``rounds``: `Flock.ZkServer.Schedule.canonical`); else ValueError. Lean's
    outer prover, which holds no registered top, also refuses a schedule with a stream or a copy of level 0's top whose
    table has no root."""
    nat = lambda v: type(v) is int and v >= 0
    try:
        h = s["hello"]
        ok = (s["kind"] == KIND + "/schedule" and isinstance(h, dict) and isinstance(h["link"], dict) and "sigma" not in h["link"]
              and nat(h["link"]["m"]) and nat(h["link"]["points"]) and nat(s["link"]["y"]) and _plain(h) and "coins" not in h
              and all(isinstance(t, str) and nat(v) for t, v in s["roots"].items())
              and all(isinstance(n, str) and isinstance(v["parent"], str) and nat(v["at"]) and nat(v["rounds"]) and v["rounds"] > 0
                      and [r["k"] for r in s["rounds"] if r["stream"] == n] == list(range(v["rounds"])) for n, v in s["streams"].items())
              and all(set(r) == ROUND_KEYS and r["stream"] in s["streams"] and nat(r["k"]) and nat(r["n"]) and all(nat(c) for c in r["tops"])
                      and nat(r["level0"]) and nat(r["commits"]) for r in s["rounds"]))
    except (KeyError, TypeError, AttributeError):
        ok = False
    if not ok:
        raise ValueError(f"not a {KIND}/schedule")
    return s


def schedule_of(record: dict) -> dict:
    """What the pinned schedule fixes of a challenger's record (module docstring), to compare a session with the schedule it
    was held to: a salted top's node count is its number of ``b || c``."""
    return {"kind": KIND + "/schedule", "hello": record["hello"],
            "roots": {t: len(r) for t, r in sorted(record["link"]["roots"].items())}, "link": {"y": len(record["link"]["y"])},
            "streams": {s: {"parent": v["parent"], "at": v["at"], "rounds": v["rounds"]} for s, v in sorted(record["streams"].items())},
            "rounds": [{"stream": r["stream"], "k": r["k"], "n": r["n"], "tops": [len(t) for t in r["tops"]], "level0": r["level0"],
                        "commits": len(r["commits"])} for r in record["rounds"]]}


def on_schedule(record: dict, schedule: dict) -> None:
    """The verifier's `RecVStar.checkSchedule`: the challenger's record ``record`` declares exactly the streams of
    ``schedule`` (`schedule_for` at the verifier's inner shape), each where the schedule opens it and with its round
    count, and holds the schedule's rounds in its order, each with its stream, number, coin count (``n`` and the coins
    flipped), tops' node counts, copies of level 0's top and a ``c_k`` exactly where the schedule's round absorbs a
    message; else ValueError. `Proxy` holds a session to the same schedule, on the prover's side: a session that
    bypasses it reaches the challenger with any rounds, and its record still ends ``finish``."""
    want, got = check_schedule(schedule), schedule_of(record)
    if got["streams"] != want["streams"]:
        raise ValueError(f"the record declares the streams {canonical(got['streams'])}, and the schedule "
                         f"{canonical(want['streams'])}")
    if len(got["rounds"]) != len(want["rounds"]):
        raise ValueError(f"{len(got['rounds'])} rounds, and the schedule's {len(want['rounds'])}")
    for j, (r, g, w) in enumerate(zip(record["rounds"], got["rounds"], want["rounds"])):
        if g != w or len(r["coins"]) != r["n"]:
            raise ValueError(f"round {j} is {canonical(g)} of {len(r['coins'])} coins, and the schedule's "
                             f"{canonical(w)}")


# --- the verifier's side ----------------------------------------------------------------------------------------------------------

class TreeSource(Protocol):
    """Where the challenger's live-coin part takes a session's coin tree from: the challenger's device (``--tree-from``,
    `verity.protocols.proof.spot.verifier.challenger.remote.RemoteChallenger`), or in tests `OsTree`. ``tree`` samples a tree of spec
    ``spec`` (its JSON) under ``nonce`` (None: the source samples it) and returns its nonce, root and key; ``tree_open`` opens
    the first ``n`` coins of round ``rnd`` of stream ``stream`` of the tree under ``root``, once given ``after`` (64 bytes:
    what the round answers), and returns the coins and their opening words. Each stream's rounds open in order, each once.
    ``close`` ends the source's session, which the device then signs."""

    def tree(self, spec: dict, nonce: bytes | None = None) -> tuple[bytes, bytes, bytes]: ...

    def tree_open(self, root: bytes, stream: str, rnd: int, n: int, after: bytes) -> tuple[list[int], list[int]]: ...

    def close(self) -> None: ...


class OsTree:
    """A `TreeSource` that samples on this host from ``rand`` (default the operating system's generator), for tests alone
    (``--tree-test-os``): its coins are this host's, not the challenger's. It refuses what the device refuses: a round out
    of its stream's order or opened twice, more than a block of coins, and an ``after`` other than 64 bytes."""

    def __init__(self, rand: Callable[[int], bytes] = os.urandom):
        self.rand = rand
        self.trees: dict[bytes, CT.CoinTree] = {}
        self.opened: dict[tuple[bytes, str], int] = {}

    def tree(self, spec: dict, nonce: bytes | None = None) -> tuple[bytes, bytes, bytes]:
        t = CT.CoinTree.sample(CT.Spec.of_json(spec), self.rand(CT.NONCE_BYTES) if nonce is None else nonce, self.rand)
        self.trees[t.root()] = t
        return t.nonce, t.root(), t.key

    def tree_open(self, root: bytes, stream: str, rnd: int, n: int, after: bytes) -> tuple[list[int], list[int]]:
        t = self.trees.get(root)
        if t is None or stream not in t.spec.streams:
            raise ValueError(f"no coin tree drawn under that root has a stream {stream!r}")
        if rnd != self.opened.get((root, stream), 0) or not 0 <= n <= t.spec.block or len(after) != 64:
            raise ValueError(f"{stream} round {rnd}: not the stream's next round, more than a block, or not after 64 bytes")
        self.opened[(root, stream)] = rnd + 1
        return t.open(t.spec.streams.index(stream), rnd, n)

    def close(self) -> None:
        pass


def link_after(roots: dict[str, list[bytes]]) -> bytes:
    """What the link points are opened after: the SHA-512 of ``Commit``'s salted tops as the challenger's live-coin part records them
    (``link.roots``, `canonical`)."""
    return hashlib.sha512(canonical({t: [b.hex() for b in bcs] for t, bcs in sorted(roots.items())}).encode()).digest()


def round_after(entry: dict) -> bytes:
    """What a round's coins are opened after: the SHA-512 of the challenger's live-coin part's record of the round (``rounds``' entry,
    `canonical`) without its coins."""
    return hashlib.sha512(canonical({k: v for k, v in entry.items() if k != "coins"}).encode()).digest()


def tree_held_reason(log: list[str], sessions: list[tuple[str, dict, dict]]) -> str | None:
    """Why the inner sessions ``sessions`` (each its name, its ``coin_tree`` and its live-coin part's record, ``public.json``)
    don't show their coins to be the ones the challenger's release log ``log`` shows it sampled and opened; None when they
    do. Each session's tree must be one the log sampled, under its key, nonce, root and spec, and no earlier session's; its
    link points that tree's ``session`` round 0, opened after `link_after` of the record's ``link.roots``; each round of
    its record its stream's round, opened after `round_after` of the round; and the log must show no tree and no opening
    that no session records, and no round read twice. `challenger.sessions_tree_reason` holds a `flock-circuit serve`
    session to the log the same way, after what that server answers. It mirrors `Spot.Challenger.innerTreesReason`,
    the verifier, which the recursive audit reads (this package's `tests/test_challenger_audit.py`
    holds the two together)."""
    from verity.protocols.proof.spot.verifier.challenger import challenger as C

    trees, used = C.coin_trees_of(log), []
    for name, tree, public in sessions:
        why = _tree_held(trees, tree, public)
        if why is None and tree["root"] in used:
            why = C.SHARED_TREE
        if why is not None:
            return f"session {name}'s coins are not the challenger's: {why}"
        used.append(tree["root"])
    if len(used) != len(trees):
        return f"the challenger's release log shows {len(trees)} coin trees and the sessions use {len(used)}: {C.UNUSED_TREE}"
    return None


def _tree_held(trees: dict, tree: dict, public: dict) -> str | None:
    from verity.protocols.proof.spot.verifier.challenger import challenger as C

    root = tree.get("root") if isinstance(tree, dict) else None
    t = trees.get(root) if type(root) is str else None
    if t is None:
        return C.NO_TREE
    if canonical(tree) != canonical(t.record()):
        return "its coin tree is not the one the challenger's release log shows it sampled under that root"
    try:
        got = _inner_reads(public)
    except (KeyError, TypeError, ValueError, AttributeError):
        return "its live-coin part's record is not one rec_live writes (link {points, roots}, rounds [{stream, k, coins, ...}])"
    seen = set()
    for s, k, n, after, coins in got:
        if (s, k) in seen:
            return f"its live-coin part's record reads its {s} round {k} twice"
        seen.add((s, k))
        o = t.opening(s, k)
        if o is None or (o.n, o.after, o.coins) != (n, after, coins):
            return f"its {s} round {k} is not coins the challenger opened under its tree after what the challenger's live-coin part recorded"
    if len(t.opened) != len(got):
        return f"the challenger's release log shows {len(t.opened)} openings of its tree and its record {len(got)}"
    return None


_LOWER_HEX = re.compile("(?:[0-9a-f]{2})*")


def _record_hex(s) -> bytes:
    if type(s) is not str or _LOWER_HEX.fullmatch(s) is None:
        raise ValueError("not lowercase hex")
    return bytes.fromhex(s)


def _integral(v) -> bool:
    """Whether ``v`` holds no float: canonical JSON (`Flock.canon`) has integers alone."""
    if isinstance(v, dict):
        return all(_integral(x) for x in v.values())
    if isinstance(v, list):
        return all(_integral(x) for x in v)
    return type(v) is not float


def _inner_reads(public: dict) -> list[tuple[str, int, int, str, str]]:
    """What the challenger's live-coin part's record ``public`` reads of its tree, in order (`Spot.Challenger.innerReads`): the
    link points as the tree's ``session`` round 0, then each round; each its stream, round, coin count, what it was
    opened after and its coins' SHA-512, in hex. TypeError or ValueError for a record rec_live doesn't write."""
    link, rounds = public["link"], public["rounds"]
    roots = link["roots"]
    if not isinstance(roots, dict) or not all(type(v) is list for v in roots.values()) or type(rounds) is not list:
        raise TypeError("not rec_live's record")
    asked = [(CT.SESSION, 0, link["points"], link_after({k: [_record_hex(b) for b in v] for k, v in roots.items()}))]
    for r in rounds:
        s, k = r["stream"], r["k"]
        if type(s) is not str or type(k) is not int or k < 0 or not _integral(r):
            raise TypeError("not rec_live's round")
        asked.append((s, k, r["coins"], round_after(r)))
    if not all(type(cs) is list for _, _, cs, _ in asked):
        raise TypeError("coins are a list")
    return [(s, k, len(cs), a.hex(), hashlib.sha512(b"".join(_record_hex(c) for c in cs)).hexdigest()) for s, k, cs, a in asked]


class LiveCoinPart:
    """The verifier's live-coin part: public data in, coins out, every exchange recorded (``record``). ``rand(n)`` returns n
    bytes (default the operating system's generator). ``tree``: the session's coin tree (`coin_tree.Spec`), from
    ``source`` (`TreeSource`): at ``Hello`` the source samples the tree under a nonce of its own, and the challenger's live-coin part answers
    with the nonce and ``Hello``'s answer (the root and the key); each round's coins are then the tree's, opened after what
    the round answers (`link_after`, `round_after`) and sent with their opening (``tree_openings``). The nonce is the
    challenger's, not the prover's: the outer prover shows the challenger the schedule's ``Hello`` alone
    (`Flock.ZkServer.Contract`)."""

    def __init__(self, rand: Callable[[int], bytes] = os.urandom, tree: CT.Spec | None = None,
                 source: TreeSource | None = None):
        if tree is not None and source is None:
            raise ValueError("a coin tree is the challenger's: the challenger's live-coin part takes it from a source (--tree-from)")
        self.rand = rand
        self.tree_spec = tree
        self.source = source
        #: the session record's ``coin_tree`` (key, nonce, root and spec) of the tree sampled at Hello
        self.tree_record: dict | None = None
        #: the opening words sent with each round's coins under the coin tree, by (stream, round)
        self.tree_openings: dict[tuple[str, int], list[int]] = {}
        self.hello: dict | None = None
        self.link: dict | None = None
        self.streams: dict[str, dict] = {}
        self.rounds: list[dict] = []
        #: how the session ended: "finish", or "stop" (a refusal, or a session that ended without Finish)
        self.end: str | None = None
        #: the coins `commit_coins` drew before the session, by (stream, round), each with the salt that opens its commitment
        self.committed: dict[tuple[str, int], tuple[list[int], bytes]] | None = None
        #: `commit_coins`'s answer: the commitments in hex, per stream and round
        self.commitments: dict[str, list[str]] | None = None
        #: the opening sent with each round's coins, by (stream, round)
        self.openings: dict[tuple[str, int], bytes] = {}

    def _coins(self, n: int) -> list[int]:
        b = self.rand(16 * n)
        return [int.from_bytes(b[16 * i:16 * i + 8], "little") | (int.from_bytes(b[16 * i + 8:16 * i + 16], "little") << 64)
                for i in range(n)]

    def commit_coins(self, schedule: dict, fresh_salt: Callable[[], bytes] = hm96.SHA512.fresh_salt) -> dict[str, list[str]]:
        """Commit to every coin of the session before it starts (Goldreich–Kahan): flip the coins the pinned schedule needs,
        the link points then each round's in the schedule's order (so ``rand`` is read as the rounds would read it), and
        commit to each round's under a salt of its own (`coin_commitment`). Returns the commitments in hex, per stream and
        round in order: the verifier's public input's ``coins`` (`zk_server_transcript.public`). Each round's coins then go
        out with their salt as the opening (``openings``), and a round whose coins were not committed is refused. A
        schedule's round that is not its stream's next (no session reaches it: the outer prover holds its i-th round to
        the schedule's i-th) gets no commitment."""
        if self.committed is not None or self.hello is not None:
            raise ValueError("the challenger commits to its coins once, before Hello")
        if self.tree_spec is not None:
            raise ValueError("the coin tree commits to the session's coins at Hello")
        link = check_schedule(schedule)["hello"]["link"]
        plan = [(LINK_COINS, 0, link["points"] * link["m"])] + [(r["stream"], r["k"], r["n"]) for r in schedule["rounds"]]
        self.committed, out = {}, {}
        for stream, k, n in plan:
            if len(out.setdefault(stream, [])) != k:
                continue
            coins, salt = self._coins(n), fresh_salt()
            self.committed[(stream, k)] = (coins, salt)
            out[stream].append(coin_commitment(stream, k, coins, salt).hex())
        self.commitments = out
        return out

    def commitment_record(self) -> dict:
        """``coins.json``: the commitments `commit_coins` made (``coins``) and the opening sent with each round's coins
        (``openings``, per stream in round order; a round the session never reached has none)."""
        openings: dict[str, list[str]] = {}
        for (s, _k), y in sorted(self.openings.items()):
            openings.setdefault(s, []).append(y.hex())
        return {"kind": COINS_KIND, "coins": self.commitments, "openings": openings}

    def _draw(self, stream: str, k: int, n: int, after: bytes) -> list[int]:
        """Round ``k`` of ``stream``'s ``n`` coins: the coin tree's, opened after ``after``, or the committed ones, with their
        opening, or live ones if nothing was committed."""
        if self.tree_spec is not None:
            name = CT.SESSION if stream == LINK_COINS else stream
            if self.tree_record is None or name not in self.tree_spec.streams or (stream, k) in self.tree_openings:
                raise ValueError(f"{stream} round {k}: before Hello, outside the coin tree, or opened twice")
            coins, words = self.source.tree_open(bytes.fromhex(self.tree_record["root"]), name, k, n, after)
            self.tree_openings[(stream, k)] = words
            return coins
        if self.committed is None:
            return self._coins(n)
        got = self.committed.get((stream, k))
        if got is None or len(got[0]) != n or (stream, k) in self.openings:
            raise ValueError(f"{stream} round {k}: {n} coins the challenger never committed to")
        self.openings[(stream, k)] = got[1]
        return list(got[0])

    def start(self, hello: dict) -> tuple[bytes, list[int]] | None:
        """``Hello``; under the coin tree, its nonce and ``Hello``'s answer (`coin_tree.CoinTree.answer_words`)."""
        if self.hello is not None:
            raise ValueError("a second Hello")
        if "sigma" in hello.get("link", {}):
            raise ValueError("the challenger is never shown Σ")
        self.hello = hello
        if self.tree_spec is None:
            return None
        nonce, root, key = self.source.tree(self.tree_spec.to_json())
        self.tree_record = {"key": key.hex(), "nonce": nonce.hex(), "root": root.hex(), "spec": self.tree_spec.to_json()}
        return nonce, CT.words(root) + CT.words(key)

    def commit(self, roots: dict[str, list[bytes]]) -> list[int]:
        """Each table's level-0 top as its hiding commitment (`commit_top`: a ``b || c`` a node) in; the link points out
        (``points × m`` coins)."""
        if self.hello is None or self.link is not None:
            raise ValueError("the link points are drawn once, after Hello")
        spec = self.hello["link"]
        pts = self._draw(LINK_COINS, 0, spec["points"] * spec["m"], link_after(roots))
        self.link = {"roots": {t: [b.hex() for b in bcs] for t, bcs in sorted(roots.items())}, "points": [f128_hex(c) for c in pts],
                     "y": None}
        return pts

    def y(self, y: list[int]) -> None:
        if self.link is None or self.link["y"] is not None:
            raise ValueError("y follows the link points, once")
        self.link["y"] = [f128_hex(v) for v in y]

    def open(self, stream: str, parent: str, at: int) -> None:
        if stream in self.streams:
            raise ValueError(f"stream {stream} opened twice")
        self.streams[stream] = {"parent": parent, "at": at, "rounds": 0}

    def round(self, stream: str, tops: list[list[bytes]], commits: list[bytes], n: int, level0: int = 0) -> list[int]:
        """A round's salted tops (each a ``b || c`` a node) and ``c_k`` in, ``n`` coins out. ``level0``: how many copies of
        a level-0 top the round absorbed (committed at ``Commit``, not again)."""
        if self.link is None or self.link["y"] is None:
            raise ValueError("a coin before the link exchange")
        st = self.streams.get(stream)
        if st is None:
            raise ValueError(f"a round on stream {stream}, never opened")
        entry = {"stream": stream, "k": st["rounds"], "tops": [[b.hex() for b in t] for t in tops], "level0": level0,
                 "commits": [c.hex() for c in commits], "n": n}
        coins = self._draw(stream, st["rounds"], n, round_after(entry))
        self.rounds.append({**entry, "coins": [f128_hex(c) for c in coins]})
        st["rounds"] += 1
        return coins

    def record(self) -> dict:
        """Everything the challenger saw and issued; its streams by name, as a schedule lists them, whatever order the
        prover opened them in. A stream is listed once it has a round; the outer prover opens it here only at that round, so
        neither the record nor the challenger's calls show whether or when the prover sent its Open."""
        return {"kind": KIND, "tops": TOPS, "hello": self.hello, "link": self.link,
                "streams": {s: self.streams[s] for s in sorted(self.streams) if self.streams[s]["rounds"]},
                "rounds": self.rounds,
                "message_rows": sum(len(r["commits"]) for r in self.rounds), "row_words": ROW_WORDS, "end": self.end}


# --- the prover's side ------------------------------------------------------------------------------------------------------------

def _dg(b: bytes) -> str:
    return hashlib.sha512(b).hexdigest()


def _opening(cap: bytes, salts: list[bytes]) -> dict:
    """A salted top's opening as ``private.json`` keeps it: its nodes and their salts."""
    return {"nodes": [cap[i:i + CAP_NODE_BYTES].hex() for i in range(0, len(cap), CAP_NODE_BYTES)], "salts": [s.hex() for s in salts]}


def register_top(program: str, table: str, cap: bytes, fresh_salt: Callable[[], bytes] = hm96.SHA512.fresh_salt) -> dict:
    """A table's level-0 top registered with the private circuit (``program``, the registration's) at staging: the
    registered value ``table`` whose rows are the top's nodes (`top_rows`), each under its own salt, sampled here, once
    (one-stage ``registered_value.Registered``, whose ``b || c`` are `commit_top`'s). Its opening (``nodes``, ``salts``) and
    ``b || c`` a node (``top``) are the prover's; its ``entry`` is what the circuit registration names
    (`verity_flock.inner_registered.bind`)."""
    from verity.commitments import registered_value as RV

    rows = top_rows(cap)
    salts = [fresh_salt() for _ in rows]
    reg = RV.Registered.commit(program, table, rows, salts)
    return {**_opening(cap, salts), "top": [b.hex() for b in reg.bcs], "entry": reg.entry()}


def top_entry(program: str, table: str, top: list[bytes]) -> dict:
    """The registered entry of ``table`` whose rows' ``b || c`` are ``top``: what the verifier rebuilds from a binding round's
    salted top alone (`rec_residuals.commits_entry`, rows of `ROW_WORDS` words)."""
    from .rec_residuals import commits_entry

    return commits_entry(program, table, ROW_WORDS, top)


def registered_entry(registration: dict | None, table: str) -> dict | None:
    """The private circuit's ``verity/registration/v2`` record's one registered entry named ``table``, or None."""

    if not isinstance(registration, dict) or registration.get("format") != DM.REGISTRATION:
        return None
    got = [e for e in registration.get("registered") or () if isinstance(e, dict) and e.get("value") == table]
    return got[0] if len(got) == 1 else None


def deliver(coins: LiveCoinPart, m: dict):
    """One message to the challenger's live-coin part, in `Flock.ZkServer.sentJson`'s form, as the call it names on ``coins``; its answer."""
    (tag, v), = m.items()
    if tag == "hello":
        return coins.start(v)
    if tag == "commit":
        return coins.commit({name: [bytes.fromhex(x) for x in top] for name, top in v})
    if tag == "link":
        return coins.y([0] * v)
    if tag == "open":
        return coins.open(*v)
    if tag == "round":
        return coins.round(v["stream"], [[bytes.fromhex(x) for x in t] for t in v["tops"]], [bytes.fromhex(x) for x in v["commits"]],
                           v["n"], level0=v["level0"])
    if tag == "finish" and v is True:
        coins.end = "finish"
        return None
    raise ValueError(f"{canonical(m)}: not a message to the challenger's live-coin part")


class LeanZkServer:
    """The inner phase's send check, Lean's ``flock-zk-server live`` (`Flock.ZkServer.liveWith`) on one session held to
    ``schedule``: `step` hands it a request before the proxy handles it, and it answers with every message the challenger's live-coin part
    gets for the request (`Flock.ZkServer.sentJson`) and the salts it drew for them, ``{"sent", "salts"}``, or the refusal
    that stops the session, ``{"stop": why}``. An outer prover that exits or answers otherwise stops the session too. Its end
    is a check of its answers: one between requests refuses the next request, and one other than `liveWith`'s 0 at the end
    of its input, or a panic line, raises at `close`, by name (`lean-exit`, `lean-panic`). ``tree``: the session is on the
    challenger's coin tree of that spec (`coin_tree.Spec.to_json`), whose ``Hello`` Lean holds to it."""

    def __init__(self, binary: str | Path, schedule: dict, tree: dict | None = None):
        self.binary = str(binary)
        # its standard error goes to this process's, through a file read after each answer for a panic line
        self._err, self._err_read = tempfile.TemporaryFile(), 0
        self.proc = subprocess.Popen([self.binary, "live"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
                                     encoding="utf-8", stderr=self._err, env=LC.lean_env())
        try:
            got = self._ask(json.dumps({"schedule": schedule, **({} if tree is None else {"coin_tree": tree})}), first=True)
        except ValueError:
            self.discard()
            raise
        if got != {"ok": True}:
            self.discard()
            raise ValueError(f"{self.binary} live: the schedule is refused: {canonical(got)}")

    def _ended(self, input_ended: bool) -> str | None:
        """Why the process, which ended, has no answer to read: a panic line, a signal, or a status other than 0; any
        status where its input had not ended (``input_ended``), which `liveWith` ends only at, but for its 1 after refusing
        its first line. None where it ended at 0 after its input did."""
        self._err.seek(self._err_read)
        err = self._err.read()
        self._err_read += len(err)
        sys.stderr.write(err.decode("utf-8", "replace"))
        self._err.seek(0)
        if (panic := LC.panic_line(self._err.read())) is not None:
            return f"{LC.LEAN_PANIC}: {panic}"
        rc = self.proc.returncode
        return LC.exit_why(rc, LC.OK) if input_ended else LC.exit_why(rc, LC.OK) or f"{LC.LEAN_EXIT}: status {rc}"

    def _ask(self, line: str, first: bool = False) -> dict:
        if self.proc.poll() is not None:
            raise ValueError(f"{self.binary} live ended after its last answer, before this request: {self._ended(False)}")
        try:
            self.proc.stdin.write(line + "\n")
            self.proc.stdin.flush()
            out = self.proc.stdout.readline()
        except OSError as e:
            self.proc.wait()
            raise ValueError(f"{self.binary} live: {e}: {self._ended(False)}") from None
        self._err.seek(self._err_read)
        err = self._err.read()
        self._err_read += len(err)
        sys.stderr.write(err.decode("utf-8", "replace"))
        if (panic := LC.panic_line(err)) is not None:
            raise ValueError(f"{LC.LEAN_PANIC}: {panic}")
        if not out:
            self.proc.wait()
            raise ValueError(f"{self.binary} live: {self._ended(False)}")
        try:
            got = json.loads(out)
        except json.JSONDecodeError:
            raise ValueError(f"{self.binary} live: not JSON: {out[:200]!r}") from None
        if not isinstance(got, dict):
            raise ValueError(f"{self.binary} live: not an object: {out[:200]!r}")
        # `liveWith` answers a first line it refuses with {"error": why} and returns 1, and may have exited by this poll
        if self.proc.poll() is not None and not (first and set(got) == {"error"} and self.proc.returncode == 1):
            raise ValueError(f"{self.binary} live ended with its answer: {self._ended(False)}")
        return got

    def step(self, req: bytes) -> tuple[list[dict], list[bytes]]:
        """``req``'s messages to the challenger's live-coin part and the salts sampled for them, in order; a refusal raises it."""
        got = self._ask(req.hex())
        if set(got) == {"stop"} and isinstance(got["stop"], str):
            raise ValueError(f"the Lean ZK server: {got['stop']}")
        if set(got) != {"sent", "salts"} or not isinstance(got["sent"], list) or not isinstance(got["salts"], list):
            raise ValueError(f"{self.binary} live: {canonical(got)[:200]}: neither sent and salts nor a stop")
        salts = [bytes.fromhex(x) for x in got["salts"]]
        if any(len(y) != hm96.SHA512.salt_bytes for y in salts):
            raise ValueError(f"{self.binary} live: a salt not of {hm96.SHA512.salt_bytes} bytes")
        return got["sent"], salts

    def _end(self) -> str | None:
        """Ends the process, its standard input closed so that `liveWith` returns; `_ended`'s why."""
        if self.proc.poll() is None:
            # every request is flushed as it is written, so the close writes nothing to a pipe that may be broken
            self.proc.stdin.close()
            self.proc.wait()
        self.proc.stdout.close()
        return self._ended(True)

    def close(self) -> None:
        """Ends the session. Raises `ValueError` naming `lean-panic` or `lean-exit` where the process wrote a panic line or
        did not end at 0 once its input ended: the answers it gave were read before its end, and stand on nothing."""
        if (why := self._end()) is not None:
            raise ValueError(f"{self.binary} live did not end as documented at its close: {why}")

    def discard(self) -> None:
        """Ends the process of a session refused before any of its answers is read, which leaves nothing to check."""
        self._end()


class Proxy:
    """The live server's part on the prover's side: answers the unmodified prover, takes every coin from ``coins`` (shown only
    the schedule and salted hashes), holds the session to ``schedule`` (`check_schedule`), and keeps what the session record
    and V*'s witness need. ``commitments``, when the challenger committed to its coins before the session
    (`LiveCoinPart.commit_coins`), are those commitments: every coin answer must then come with the salt that opens its
    round's commitment. Without them the coins are live, and a coin answer that comes with an opening stops the session
    (`Flock.ZkServer.Contract`'s rule). ``registration``: the circuit registration (``verity/registration/v2``) and
    ``bound`` the digest the statement's META binds, which it must have; ``registered``: by table, the prover's opening of the registered top (`register_top`) of each table the schedule gives
    no root at ``Commit``, which the registration names by the table's name and its stream's binding round must bind
    (`register`). ``draw``: the verifier's sample (`full_draw`), answered at ``Register`` and kept as the record's
    ``unit_draw``.

    ``lean``: the send check is Lean's (`LeanZkServer`, on this session's ``schedule``). Each request goes to it first, and
    its refusal stops the session; the challenger's live-coin part gets the messages it sent, in its order, and the salts are the ones it
    drew. The proxy's own handling of the request must send the same messages and sample the same salts, or the session stops:
    it keeps the prover's side (the session record, ``private.json``, the answers) and relays. Lean's outer prover holds
    no registered top."""

    def __init__(self, coins: LiveCoinPart, fresh_salt: Callable[[], bytes] = hm96.SHA512.fresh_salt, *, schedule: dict,
                 commitments: dict[str, list[str]] | None = None, registration: dict | None = None,
                 registered: dict[str, dict] | None = None, bound: str | None = None, draw: dict | None = None,
                 lean: LeanZkServer | None = None):
        if draw is not None and not (isinstance(draw, dict) and isinstance(draw.get("law"), str)
                                     and type(draw.get("population")) is int and isinstance(draw.get("units"), list)):
            raise ValueError("a draw is a unit_draw object: law, population, units")
        if lean is not None and (fresh_salt != hm96.SHA512.fresh_salt or registered):
            raise ValueError("under the Lean ZK server the salts are its own, and it holds no registered top")
        self.coins = coins
        self.draw = draw
        self.lean = lean
        #: under ``lean``: the messages it sent and the salts it drew for the request in hand, not yet relayed or sampled
        self.lean_sent: list[dict] = []
        self.lean_salts: list[bytes] = []
        self.fresh_salt = fresh_salt if lean is None else self._lean_salt
        self.schedule = check_schedule(schedule)
        self.commitments = commitments
        self.hello: str | None = None
        self.hello_v: dict | None = None
        self.commit: tuple | None = None
        self.roots: dict[str, dict] = {}
        self.points: list[list[int]] = []
        self.y: bytes | None = None
        self.streams: dict[str, dict] = {}
        self.proofs: dict[tuple[str, int], bytes] = {}
        self.private: list[dict] = []
        self.stopped: str | None = None
        self.verdict: dict | None = None
        #: under the challenger's coin tree (``coins.tree_spec``): its spec, and from ``Hello``'s answer its rules (the
        #: challenger's nonce, the session key) and root, against which every round's coins are checked (`coin_tree.check`)
        self.tree_spec: CT.Spec | None = coins.tree_spec
        self.tree_rules: CT.Rules | None = None
        self.tree_root: bytes | None = None
        #: the statement digest the circuit reps' binding rounds absorbed, which every other binding round must absorb too
        self.statement_digest: bytes | None = None
        #: the private circuit's registration, the digest META binds (``bound``), and by table the opening of its
        #: registered top (`register_top`)
        self.registration, self.bound = registration, bound
        self.registered: dict[str, dict] = {}
        for t, reg in (registered or {}).items():
            self.register(t, reg)

    def register(self, table: str, reg: dict) -> None:
        """``table``'s registered top (`register_top`'s opening), before Hello and any coin: a table the schedule gives no
        root at ``Commit``, registered once, whose opening opens its ``top`` and whose ``top`` makes the entry named
        ``table`` of the registration whose digest META binds (``bound``, `top_entry`)."""
        from verity.commitments import docket_digest as DD

        if self.hello is not None or self.coins.hello is not None or self.coins.committed is not None:
            raise ValueError(f"{table}: a top is registered before the session, never after Hello or a coin")
        if table in self.schedule["roots"] or table in self.registered:
            raise ValueError(f"{table}: registered twice, or a table whose root is committed at Commit")
        if not isinstance(self.registration, dict) or self.bound is None or DD.digest(self.registration) != self.bound:
            raise ValueError(f"{table}: the registration is not the one the statement's META binds ({self.bound})")
        entry = registered_entry(self.registration, table)
        if entry is None:
            raise ValueError(f"{table}: the private circuit's registration (verity/registration/v2) names no {table}")
        cap = b"".join(bytes.fromhex(x) for x in reg["nodes"])
        if [b.hex() for b in commit_top(cap, [bytes.fromhex(s) for s in reg["salts"]])] != list(reg["top"]):
            raise ValueError(f"{table}: the registered top's opening does not open it")
        if top_entry(self.registration["program"], table, [bytes.fromhex(b) for b in reg["top"]]) != entry:
            raise ValueError(f"{table}: the registered top is not the registration's {table}")
        self.registered[table] = {"nodes": list(reg["nodes"]), "salts": list(reg["salts"]), "top": list(reg["top"])}

    def _lean_salt(self) -> bytes:
        if not self.lean_salts:
            raise ValueError(refused("a salt the Lean ZK server did not draw"))
        return self.lean_salts.pop(0)

    def _send(self, m: dict):
        """A message to the challenger's live-coin part (`Flock.ZkServer.sentJson`'s form), delivered (`deliver`); under ``lean``, the next
        one the Lean outer prover sent, which must be this one."""
        if self.lean is not None:
            tag = next(iter(m))
            if not self.lean_sent:
                raise ValueError(refused(f"{tag}: a message the Lean ZK server did not send"))
            got = self.lean_sent.pop(0)
            if canonical(got) != canonical(m):
                raise ValueError(refused(f"{tag}: not the message the Lean ZK server sent"))
            m = got
        return deliver(self.coins, m)

    def _salted(self, cap: bytes) -> tuple[list[bytes], dict]:
        """A top under fresh salts, one a node: its ``b || c`` a node for the challenger, its opening for ``private.json``."""
        salts = [self.fresh_salt() for _ in top_rows(cap)]
        return commit_top(cap, salts), _opening(cap, salts)

    def _pinned(self, what: str, got, want) -> None:
        if canonical(got) != canonical(want):
            raise ValueError(refused(f"{what}: {canonical(got)} where the pinned schedule has {canonical(want)}"))

    def _opened(self, stream: str, k: int, coins: list[int]) -> None:
        """Round ``k`` of ``stream``'s coins open the challenger's commitment to them: under the coin tree, the opening sent
        with them (`coin_tree.check`), else the salt sent with them; live coins (no commitments) come with no opening."""
        if self.tree_spec is not None:
            w = self.coins.tree_openings.get((stream, k))
            if w is None:
                raise ValueError(refused(f"{stream} round {k}: coins without their opening of the challenger's coin tree"))
            name = CT.SESSION if stream == LINK_COINS else stream
            try:
                got = CT.check(self.tree_spec, self.tree_rules, self.tree_root, self.tree_spec.streams.index(name), k, len(coins), w)
            except ValueError as e:
                raise ValueError(refused(str(e))) from None
            if got != coins:
                raise ValueError(refused(f"{stream} round {k}: coins other than the ones the challenger's coin tree opens"))
            return
        y = self.coins.openings.get((stream, k))
        if not self.commitments:
            if y is not None:
                raise ValueError(refused(f"{stream} round {k}: an opening of coins the challenger never committed to"))
            return
        cs = self.commitments.get(stream, [])
        if k >= len(cs):
            raise ValueError(refused(f"{stream} round {k}: coins the challenger never committed to"))
        if y is None:
            raise ValueError(refused(f"{stream} round {k}: coins without the opening of the challenger's commitment"))
        if len(y) != hm96.SHA512.salt_bytes or coin_commitment(stream, k, coins, y).hex() != cs[k]:
            raise ValueError(refused(f"{stream} round {k}: coins that do not open the challenger's commitment"))

    def stop(self, why: str) -> None:
        """The session stops (its first reason is kept), and the challenger's record says so (``end``: ``stop``)."""
        self.stopped = self.stopped or why
        self.coins.end = "stop"

    def handle(self, req: bytes) -> bytes:
        """One request's answer. A refusal stops the session: every later request is refused for the same reason, and
        ``Finish`` answers a verdict that names it."""
        if self.stopped is not None and self.verdict is None and req[:1] != bytes([REQ_PING]):
            if req[:1] == bytes([REQ_FINISH]):
                self.verdict = {"accepted": False, "why": self.stopped}
                return resp_str(RESP_VERDICT, json.dumps(self.verdict))
            return resp_str(RESP_REFUSED, self.stopped)
        try:
            if self.lean is not None and self.stopped is None:
                self.lean_sent, self.lean_salts = self.lean.step(req)
            out = self._handle(decode_req(req))
            if self.lean_sent or self.lean_salts:
                raise ValueError(refused("the Lean ZK server sent or drew more for the request than the proxy"))
            return out
        except Exception as e:  # noqa: BLE001 - a request the outer prover cannot handle stops its session, never the outer prover
            why = f"rec proxy: {e}" if isinstance(e, ValueError) else \
                f"rec proxy: {refused(f'a request the ZK server cannot read ({type(e).__name__}: {e})')}"
            self.stop(why)
            return resp_str(RESP_REFUSED, why)

    def _handle(self, r: tuple) -> bytes:
        t = r[0]
        if t == REQ_PING:
            return resp_ok()
        if self.verdict is not None:
            raise ValueError("session finished")
        if t == REQ_REGISTER:
            return resp_str(RESP_SAMPLE, "null" if self.draw is None else canonical(self.draw))
        if t == REQ_HELLO:
            if self.hello is not None:
                raise ValueError("a second Hello")
            v = json.loads(r[1])
            if not isinstance(v, dict) or not isinstance(v.get("link"), dict) or not isinstance(v["link"].get("sigma"), str):
                raise ValueError(refused("Hello: not an object whose link names Σ"))
            if self.tree_spec is None and "coins" in v:
                raise ValueError("the inner session runs on the challenger's live coins: no seed, no coin tree")
            if self.tree_spec is not None:
                c = v.get("coins")
                if not isinstance(c, dict) or canonical({k: x for k, x in c.items() if k != "nonce"}) != canonical(self.tree_spec.to_json()):
                    raise ValueError(refused(f"Hello: coins {canonical(c)} where the challenger's coin tree is "
                                             f"{canonical(self.tree_spec.to_json())}"))
            pub = {**{k: x for k, x in v.items() if k != "coins"}, "link": {k: x for k, x in v["link"].items() if k != "sigma"}}
            want = self.schedule["hello"]
            self._pinned("Hello", pub, want)
            # the challenger records the schedule's Hello, never the prover's spelling of it
            self.hello, self.hello_v = r[1], {**json.loads(canonical(want)), "link": {**want["link"], "sigma": v["link"]["sigma"]}}
            ans = self._send({"hello": json.loads(canonical(want))})
            if self.tree_spec is None:
                return resp_ok()
            # the session's Hello of record names the challenger's nonce, which keys its tree: the prover's own is not the
            # session's
            nonce, words = ans
            root, key = CT.answer_of(words)
            self.tree_rules, self.tree_root = CT.Rules(nonce, key), root
            self.hello = canonical({**self.hello_v, "coins": {**self.tree_spec.to_json(), "nonce": nonce.hex()}})
            return resp_coins(words)
        if t == REQ_COMMIT:
            # refused here, never by the challenger: a call it refuses would reach the auditor
            if self.hello is None or self.commit is not None:
                raise ValueError("Commit comes once, after Hello")
            _, root_f, roots, publics = r
            if publics and any(v for _, v in publics):
                raise ValueError("public words in an inner session")
            if len({name for name, _ in roots}) != len(roots):
                raise ValueError(refused("Commit names a table twice"))
            self._pinned("Commit's roots", {name: len(top_nodes(v)) for name, v in sorted(roots)}, self.schedule["roots"])
            if [name for name, _ in roots] != sorted(self.schedule["roots"]):
                raise ValueError(refused("Commit's roots: the tables are not in the pinned schedule's order"))
            self.commit = (root_f, roots, publics)
            bcs = {}
            for t, cap in roots:
                bcs[t], self.roots[t] = self._salted(cap)
            pts = self._send({"commit": [[t, [b.hex() for b in v]] for t, v in bcs.items()]})
            self._opened(LINK_COINS, 0, pts)
            m = self.hello_v["link"]["m"]
            self.points = [pts[i:i + m] for i in range(0, len(pts), m)]
            return resp_coins(pts)
        if t == REQ_LINK:
            if self.commit is None or self.y is not None:
                raise ValueError("Link comes once, after Commit")
            if len(r[1]) != 16 * self.schedule["link"]["y"]:
                raise ValueError(refused(f"Link's y: {len(r[1])} bytes where the pinned schedule has {self.schedule['link']['y']} elements of 16"))
            if any(r[1]):
                raise ValueError(refused("Link's y is not zero"))
            self.y = r[1]
            self._send({"link": len(self.y) // 16})
            return resp_ok()
        if t == REQ_OPEN:
            _, stream, parent, label, at = r
            want = self.schedule["streams"].get(stream)
            self._pinned(f"Open {stream}", {"parent": parent, "at": at}, want and {"parent": want["parent"], "at": want["at"]})
            if stream in self.streams:
                raise ValueError(f"stream {stream} opened twice")
            # held until the stream's first round: where the prover sent its Open must not reach the challenger
            self.streams[stream] = {"parent": parent, "label": label, "at": at, "rounds": [], "cap": None}
            return resp_ok()
        if t == REQ_ROUND:
            _, stream, content, n = r
            st = self.streams.get(stream)
            if st is None:
                raise ValueError(f"a round on stream {stream}, never opened")
            k = len(st["rounds"])
            s = split_round(content, k == 0 and not st["parent"])
            if s.n != n:
                raise ValueError(f"the round squeezes {s.n} coins, the prover asked for {n}")
            table = stream.rsplit("/", 1)[0]
            reg = None
            if k == 0 and not st["parent"]:
                root_b = self.roots.get(table)
                if table in self.schedule["roots"]:
                    if root_b is None or s.caps[0].hex() != "".join(root_b["nodes"]):
                        raise ValueError(f"{stream}: the binding round's cap is not the committed root_B")
                    if self.statement_digest is not None and s.digest != self.statement_digest:
                        raise ValueError(refused(f"{stream}: the binding round's statement digest is not the other reps'"))
                    self.statement_digest = s.digest
                else:
                    reg = self.registered.get(table)
                    if reg is None:
                        raise ValueError(refused(f"{stream}: {table} has no root at Commit and no registered top"))
                    if self.statement_digest is None or s.digest != self.statement_digest:
                        raise ValueError(refused(f"{stream}: the binding round's statement digest is not the circuit reps'"))
                    if not s.caps or s.caps[0].hex() != "".join(reg["nodes"]):
                        raise ValueError(refused(f"{stream}: the binding round's cap is not {table}'s registered top"))
                st["cap"] = s.caps[0]
            i, sched = len(self.coins.rounds), self.schedule["rounds"]
            # copies are by position, never by value: a later cap equal to a committed top is fresh
            copies = sched[i]["level0"] if i < len(sched) else 0
            top0 = self.roots[table]["nodes"] if table in self.roots else (self.registered[table]["nodes"] if table in self.registered else None)
            if len(s.caps) < copies or any(top0 is None or c.hex() != "".join(top0) for c in s.caps[:copies]):
                raise ValueError(refused(f"round {i}: a copy of level 0's top is not {table}'s committed top"))
            fresh = s.caps[copies:]
            tops = [([bytes.fromhex(b) for b in reg["top"]], {"nodes": reg["nodes"], "salts": reg["salts"]}) if reg is not None and copies == j == 0
                    else self._salted(c) for j, c in enumerate(fresh)]
            rows = message_rows(s.free)
            self._pinned(f"round {i}", {"stream": stream, "k": k, "n": n, "tops": [len(top_nodes(c)) for c in fresh],
                                        "level0": copies, "commits": len(rows)},
                         sched[i] if i < len(sched) else None)
            salts = [self.fresh_salt() for _ in rows]
            bcs = commit_rows(rows, salts)
            if self.y is None:
                raise ValueError("a coin before the link exchange")
            if k == 0:
                self._send({"open": [stream, st["parent"], st["at"]]})
            coins = self._send({"round": {"stream": stream, "tops": [[b.hex() for b in t] for t, _ in tops], "level0": copies,
                                          "commits": [b.hex() for b in bcs], "n": n}})
            st["rounds"].append({"content": content, "n": n, "coins": coins})
            self.private.append({"stream": stream, "k": k, "tops": [o for _, o in tops], "elements": [f128_hex(v) for v in s.free],
                                 "rows": rows, "salts": [x.hex() for x in salts], "nonces": [x.hex() for x in s.nonces]})
            self._opened(stream, k, coins)
            return resp_coins(coins)
        if t == REQ_PROOF:
            _, table, rep, b = r
            self.proofs[(table, rep)] = b
            return resp_ok()
        if t == REQ_FINISH:
            if self.commit is None or self.y is None:
                raise ValueError("Finish before the link exchange")
            # the outer prover's own counts: an early Finish must not make it read the challenger
            ran = {s: len(v["rounds"]) for s, v in sorted(self.streams.items()) if v["rounds"]}
            self._pinned("Finish's rounds", sum(ran.values()), len(self.schedule["rounds"]))
            self._pinned("Finish's streams", ran, {s: v["rounds"] for s, v in sorted(self.schedule["streams"].items())})
            self._send({"finish": True})
            self.verdict = {"accepted": None, "why": f"{KIND}: the inner proof is V*'s witness; nothing verified here"}
            return resp_str(RESP_VERDICT, json.dumps(self.verdict))
        raise ValueError(f"request tag {t} has no place in an inner session")

    def session_record(self) -> dict:
        """The ``flock-live-session/v1`` record the live server would have written (``Server::record_json``): what
        ``Server::from_record`` replays."""
        root_f, roots, publics = self.commit
        link = {"mode": "exchange", "sigma": self.hello_v["link"]["sigma"], "points": [[f128_hex(c) for c in p] for p in self.points],
                "points_g": None, "y": [f128_hex(int.from_bytes(self.y[i:i + 8], "little") | (int.from_bytes(self.y[i + 8:i + 16], "little") << 64))
                                        for i in range(0, len(self.y), 16)],
                "root_f": root_f.hex(), "root_b": {t: v.hex() for t, v in roots}, "publics": {t: v.hex() for t, v in publics},
                "root_f_sha512": _dg(root_f), "root_b_sha512": {t: _dg(v) for t, v in roots},
                "publics_sha512": {t: _dg(v) for t, v in publics}}
        lb = root_f + b"".join(v for _, v in sorted(roots)) + b"".join(f128_bytes(c) for p in self.points for c in p) + self.y
        streams = []
        for name in sorted(self.streams):
            st = self.streams[name]
            streams.append({"stream": name, "parent": st["parent"], "label": st["label"].decode("utf-8", "replace"), "at": st["at"],
                            "rounds": [{"k": k, "g": None, "n": rd["n"], "msg_len": len(rd["content"]),
                                        "coins": [f128_hex(c) for c in rd["coins"]], "msg_sha512": _dg(rd["content"]),
                                        "msg": rd["content"].hex()} for k, rd in enumerate(st["rounds"])],
                            "root_sha512": _dg(st["cap"]) if not st["parent"] else None})
        h = self.hello_v
        return {"kind": SESSION_KIND, "hello": self.hello, "link": link, "link_mode": "exchange",
                "config": {"profile": h["profile"], "reps": h["reps"], "flavor": h["flavor"], "require_link": True, "prime_live": False,
                           "tables": [{"name": t, "binding": "R1cs (rec proxy: the statement digest is the prover's)"} for t in h["tables"]]},
                "unit_draw": self.draw, "aborted": None, "verdict": self.verdict, "streams": streams, "prime": None,
                "coin_tree": None if self.tree_spec is None else
                {"key": self.tree_rules.key.hex(), "nonce": self.tree_rules.nonce.hex(), "root": self.tree_root.hex(),
                 "spec": self.tree_spec.to_json()},
                "coin_seed": None, "link_sha512": _dg(lb),
                "proof_sha512": [{"stream": f"{t}/rep{r}", "bytes": len(b), "sha512": _dg(b)} for (t, r), b in sorted(self.proofs.items())]}

    def write(self, out: Path) -> Path:
        """The session directory (``session.json``, ``<table>.rep<r>.bin``), ``public.json``, ``private.json`` and, when the
        challenger committed to its coins, its commitments and openings, ``coins.json``; with registered tops, the private
        circuit's registration (`REGISTRATION`), left as it is when the registration wrote it before the session."""
        out = Path(out)
        sess = out / "session"
        sess.mkdir(parents=True, exist_ok=True)
        (sess / "session.json").write_text(session_text(self.session_record()))
        for (t, r), b in self.proofs.items():
            (sess / f"{t}.rep{r}.bin").write_bytes(b)
        (out / "public.json").write_text(record_bytes(self.coins.record()))
        if self.commitments:
            (out / "coins.json").write_text(json.dumps(self.coins.commitment_record(), indent=1))
        if self.registered:
            reg, rec = out / REGISTRATION, self.registration
            if not reg.exists():
                reg.write_text(json.dumps(rec, indent=1))
            elif json.loads(reg.read_text()) != rec:
                raise ValueError(f"{reg}: a registration other than the one this session was held to")
        (out / "private.json").write_text(json.dumps({"kind": KIND + "/private", "tops": TOPS, "roots": self.roots, "rounds": self.private}))
        return sess


def write_stopped(d: Path, coins: LiveCoinPart) -> None:
    """A stopped session's directory: the challenger's live-coin part's record, ``public.json``, and its coin tree's record,
    ``coin_tree.json``, when it has one."""
    d.mkdir(parents=True, exist_ok=True)
    (d / "public.json").write_text(record_bytes(coins.record()))
    # the challenger logged this tree; an audit refuses a logged tree no session reports
    if coins.tree_record is not None:
        (d / "coin_tree.json").write_text(json.dumps(coins.tree_record, indent=1, sort_keys=True))


def serve(listen: str, out: Path, rand: Callable[[int], bytes] = os.urandom, ready: Callable[[str], None] | None = None,
          sessions: int = 1, done: Callable[[dict], None] | None = None, *, schedule: dict, zk_server=None,
          parts: list[str] | None = None, stream: str = "rec", budget: int | None = None, release: dict | None = None,
          now_ms: Callable[[], int] = lambda: time.time_ns() // 1_000_000, draw: dict | None = None,
          tree: CT.Spec | None = None, source: TreeSource | None = None, lean: str | Path | None = None) -> list[dict]:
    """Accept connections on ``listen`` until ``sessions`` of them have each carried a session, one connection each (several:
    a prover's ``--warm`` and ``--runs`` sessions), write each into ``out``, or ``out/s<k>`` when there are several, and
    return their summaries, each also passed to ``done`` as it ends. A session that finishes is written whole
    (`Proxy.write`); one that stops (a refusal, or a connection that ends without ``Finish``: closed, reset, or cut inside a
    frame) has only the challenger's live-coin part's record, ``public.json``, and its coin tree's record, ``coin_tree.json``, when it has
    one, and counts as one of the ``sessions``. Without ``tree`` each session's coins
    are live: the challenger commits to none. ``ready`` is called with the bound address. Every session is held to ``schedule`` (`schedule_for`'s, from public data alone), written to
    ``out/schedule.json`` before the first is served. With ``zk_server`` (a `verity_flock.zk_server.ZkServer`), each session
    opens a recursive session on ``stream`` with its V* statements in their order (``parts``, public, from K: L0–L6 and the
    algebra at K = 4096), its id in the session directory's ``firewall.json``: a stop is that recursive session's stop, so
    the outer prover serves none of its outer sessions, and a finished session lets them be served, in that order, each once.
    ``budget`` is the stream's failure budget (the challenger's stream's ``budget``, a public parameter of the deployment,
    at least `verity_flock.zk_server.BUDGET_MIN`), which an outer prover needs: without one, or with a lesser one,
    ``serve`` raises before it listens, since a stream without a budget bounds none of its recursive sessions; once the
    stream has stopped at it, or its unended recursive sessions and its failures reach it, a connection is closed before
    anything is served and ``serve`` returns. ``release`` (``{"windows_ms": [one a
    statement]}``, public) is each recursive session's release schedule, its ``start_ms`` the time (``now_ms``) its
    connection was accepted, so that no release time depends on how long the inner session took. A recursive session the
    outer prover cannot open as given (other than `Refused`: the caller's fault, such as a schedule for other
    statements) closes the connection unserved, and ``serve`` raises. ``draw``: the verifier's sample every session's
    ``Register`` is answered with (`Proxy`). ``tree``: each session's coins are the challenger's coin tree of that spec,
    sampled by ``source`` at its ``Hello`` (`LiveCoinPart`). ``lean``: Lean's ``flock-zk-server``, each session's send
    check (`LeanZkServer`, one process a session, closed when it ends); a session it cannot start on ``schedule`` makes
    ``serve`` raise before it serves anything."""
    host, port = listen.rsplit(":", 1)
    res: list[dict] = []
    if zk_server is not None and parts is None:
        raise ValueError("serve with a ZK server opens each recursive session with its statements in their order (parts)")
    if zk_server is not None:
        from .zk_server import BUDGET_MIN, budget_ok
        if budget is None:
            raise ValueError(f"serve with a ZK server opens its stream with a failure budget (budget, at least {BUDGET_MIN}): "
                             "a stream without one bounds none of its recursive sessions")
        budget_ok(budget)
    check_schedule(schedule)
    lean_tree = None if tree is None else tree.to_json()
    if lean is not None:
        LeanZkServer(lean, schedule, lean_tree).close()
    Path(out).mkdir(parents=True, exist_ok=True)
    (Path(out) / "schedule.json").write_text(json.dumps(schedule, indent=1))
    with socket.create_server((host, int(port))) as srv:
        h, p = srv.getsockname()[:2]
        addr = f"{h}:{p}"
        if ready:
            ready(addr)
        while len(res) < sessions:
            conn, _ = srv.accept()
            sid = None
            try:
                check = None if lean is None else LeanZkServer(lean, schedule, lean_tree)
            except BaseException:
                conn.close()
                raise
            if zk_server is not None:
                from .zk_server import Refused
                try:
                    sid = zk_server.open(stream, parts, budget, None if release is None else {"start_ms": now_ms(), **release})
                except Refused as e:
                    conn.close()
                    if check is not None:
                        check.discard()
                    print("STOPPED\t" + json.dumps({"session": len(res), "refused": str(e)}), flush=True)
                    res.append({"session": None, "refused": str(e), "rounds": 0, "firewall": None})
                    if done:
                        done(res[-1])
                    break
                except BaseException:
                    conn.close()
                    if check is not None:
                        check.discard()
                    raise
            proxy = Proxy(LiveCoinPart(rand, tree, source), schedule=schedule, draw=draw, lean=check)
            try:
                with conn, conn.makefile("rb") as rf, conn.makefile("wb") as wf:
                    while (req := read_frame(rf)) is not None:
                        was = proxy.stopped
                        write_frame(wf, proxy.handle(req))
                        if was is None and proxy.stopped is not None:
                            print("STOPPED\t" + json.dumps({"session": len(res), "refused": proxy.stopped}), flush=True)
                        if proxy.verdict is not None:
                            break
            except (OSError, ValueError):
                pass
            finally:
                if check is not None:
                    try:
                        check.close()
                    except ValueError as e:
                        was = proxy.stopped
                        proxy.stop(f"rec proxy: {e}")
                        if was is None:
                            print("STOPPED\t" + json.dumps({"session": len(res), "refused": proxy.stopped}), flush=True)
            if proxy.verdict is None and proxy.stopped is None:
                proxy.stop("rec proxy: the session ended without Finish")
                print("STOPPED\t" + json.dumps({"session": len(res), "refused": proxy.stopped}), flush=True)
            d = Path(out) / f"s{len(res)}" if sessions > 1 else Path(out)
            if proxy.stopped is not None:
                write_stopped(d, proxy.coins)
                res.append({"session": None, "refused": proxy.stopped, "rounds": len(proxy.coins.rounds)})
                if zk_server is not None:
                    zk_server.stop(sid, "inner", proxy.stopped)
            else:
                sess = proxy.write(d)
                rec = proxy.coins.record()
                res.append({"session": str(sess), "rounds": len(rec["rounds"]), "message_rows": rec["message_rows"],
                            "coins": sum(r["n"] for r in rec["rounds"]), "tops": sum(len(r["tops"]) for r in rec["rounds"]),
                            "top_nodes": sum(len(t) for r in rec["rounds"] for t in r["tops"]),
                            "proof_bytes": {f"{t}/rep{r}": len(b) for (t, r), b in proxy.proofs.items()}})
                if zk_server is not None:
                    zk_server.finish(sid)
            if zk_server is not None:
                (d / "firewall.json").write_text(json.dumps({"kind": "firewall/v0/session", "session": sid}))
                res[-1]["firewall"] = sid
            if done:
                done(res[-1])
    return res


def add_tree_args(ap) -> None:
    """The coin tree's flags (``--coin-tree`` and where its trees come from), for `tree_source`."""
    ap.add_argument("--coin-tree", action="store_true",
                    help="each session's coins the challenger's coin tree (INNER_COIN_SPEC), drawn at its Hello by --tree-from "
                         "(or, in tests, --tree-test-os): the prover runs under FC_COINS=tree")
    ap.add_argument("--tree-from", metavar="HOST:PORT",
                    help="the challenger's session at HOST:PORT, which draws each session's coin tree and opens each round "
                         "after what it answers, logging both in its signed release log (remote.RemoteChallenger)")
    ap.add_argument("--tree-secret-file", metavar="FILE", help="with --tree-from: the challenger session's secret, in hex")
    ap.add_argument("--tree-test-os", action="store_true",
                    help="tests only: each coin tree drawn on this host from the OS's generator (OsTree), so its coins are "
                         "this host's, not the challenger's")


def tree_source(ap, a) -> TreeSource | None:
    """The source `add_tree_args`' flags name (None without ``--coin-tree``); the caller closes it."""
    if a.coin_tree and (a.tree_from is None) == (not a.tree_test_os):
        ap.error("--coin-tree takes its trees from the challenger (--tree-from HOST:PORT) or, in tests, this host "
                 "(--tree-test-os)")
    if not a.coin_tree and (a.tree_from or a.tree_test_os):
        ap.error("--tree-from and --tree-test-os name where --coin-tree's trees come from")
    if a.tree_secret_file and not a.tree_from:
        ap.error("--tree-secret-file is --tree-from's")
    if a.tree_from:
        from verity.protocols.proof.spot.verifier.challenger import remote
        secret = bytes.fromhex(Path(a.tree_secret_file).read_text().strip()) if a.tree_secret_file else None
        return remote.RemoteChallenger.connect(a.tree_from, secret)
    return OsTree() if a.tree_test_os else None


def main(argv=None) -> int:
    import argparse
    import sys

    ap = argparse.ArgumentParser()
    ap.add_argument("--listen", default="127.0.0.1:0")
    ap.add_argument("--out")
    ap.add_argument("--sessions", type=int, default=1, help="sessions to serve, one connection each (several: out/s<k>/)")
    ap.add_argument("--schedule", help="the schedule every session is held to (required to serve: --schedule-for's)")
    ap.add_argument("--draw", help="the verifier's sample, answered at Register and recorded (rec_inner.py stage's draw.json)")
    ap.add_argument("--schedule-for", metavar="STATEMENT",
                    help="print the schedule of a statement (flock-circuit statement's output, or its STATEMENT record) and exit")
    ap.add_argument("--holo", action="store_true", help="--schedule-for: hidden unit circuits' rounds (h after z_partial)")
    ap.add_argument("--stacked", type=int, metavar="M_R", help="--schedule-for: the stacked table R's stream, R of 2^M_R cells")
    ap.add_argument("--sparse", metavar="NU,ELL,S_LOG,T_LOG", help="--schedule-for: each rep's sparse stream at this RecSparse shape")
    ap.add_argument("--schedule-of", help="print the schedule of a challenger's record (public.json) and exit")
    ap.add_argument("--zk-server", metavar="DIR", help="the outer prover's state: each session opens a recursive session on it")
    ap.add_argument("--stream", default="rec", help="the stream the recursive sessions are on (--zk-server)")
    ap.add_argument("--parts", metavar="L0,L1,...,alg",
                    help="each recursive session's V* statements in their order, the only order served (required with --zk-server)")
    ap.add_argument("--budget", type=int,
                    help="the stream's failure budget, the challenger's stream's, a public parameter of the deployment, "
                         "at least 1 (required with --zk-server)")
    ap.add_argument("--release-windows-ms", metavar="W0,W1,...",
                    help="the release schedule's public window a statement, in ms: statement j leaves at the connection's time "
                         "plus W0 + ... + Wj (--zk-server)")
    ap.add_argument("--lean", metavar="BIN",
                    help="Lean's flock-zk-server, each session's send check (LeanZkServer): required")
    add_tree_args(ap)
    a = ap.parse_args(argv)
    if a.schedule_for:
        sparse = None
        if a.sparse:
            from .rec_sparse import Shape
            sparse = Shape(*(int(v) for v in a.sparse.split(",")))
        print(json.dumps(schedule_for(statement_of(Path(a.schedule_for).read_text()), a.holo, a.stacked, sparse), indent=1))
        return 0
    if a.schedule_of:
        print(json.dumps(schedule_of(json.loads(Path(a.schedule_of).read_text())), indent=1))
        return 0
    if not a.out or not a.schedule:
        ap.error("--out and --schedule are required (rec_live --schedule-for STATEMENT derives the schedule)")
    release = None if a.release_windows_ms is None else {"windows_ms": [int(w) for w in a.release_windows_ms.split(",")]}
    if (a.parts is not None or a.budget is not None or release is not None) and not a.zk_server:
        ap.error("--parts, --budget and --release-windows-ms need --zk-server")
    if a.zk_server and a.parts is None:
        ap.error("--zk-server needs --parts: each recursive session's V* statements in their order (L0–L6,alg at K = 4096)")
    if a.zk_server and a.budget is None:
        ap.error("--zk-server needs --budget: the stream's failure budget, the challenger's stream's, at least 1; a stream "
                 "without one bounds none of its recursive sessions")
    fw = None
    if a.zk_server:
        from .zk_server import ZkServer
        fw = ZkServer(Path(a.zk_server))
    source = tree_source(ap, a)
    if not a.lean:
        ap.error("--lean BIN: Lean's flock-zk-server is every session's send check")
    try:
        serve(a.listen, Path(a.out), ready=lambda addr: print(f"SERVING {addr}", flush=True), sessions=a.sessions,
              done=lambda res: print("REC_INNER\t" + json.dumps(res), flush=True),
              schedule=json.loads(Path(a.schedule).read_text()), zk_server=fw,
              parts=None if a.parts is None else a.parts.split(","), stream=a.stream, budget=a.budget, release=release,
              draw=json.loads(Path(a.draw).read_text()) if a.draw else None, tree=INNER_COIN_SPEC if a.coin_tree else None,
              source=source, lean=a.lean)
    finally:
        if source is not None:
            source.close()
    sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
