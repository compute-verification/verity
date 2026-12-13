"""PoUB over PoUS's P2 store (`p2-unit4/v0`): the node's registered store is PoUS's `C*`, the
weights `W` encoded under P2 (`pous.schemes.p2`, `p2-16448/v4`) at PoUS's setup, and each receipt is of a unit of four
of its 2,056-byte blocks, which a GPU sketches as it decodes them while serving.

~~~text
block j       C*'s block j: 2,056 bytes, big-endian, at byte 2056·j of the store; j = blocks_per_segment·s + v
unit g        blocks 4g … 4g + 3, 8,224 bytes at byte 8224·g: 257 whole 32-byte sectors.  U = ⌊N/4⌋ units; the last
              N − 4U blocks (none in a store of whole units, as PoUS's of 2^16-block segments) are in no unit, and no
              receipt certifies them
registration  node, P2's parameters, PoUS's commitment to W, PoUS's salt, the vk root, k_s: PoUS's setup's, the salt
              sampled after the commitment (`setup.sample_salt`) and the root the verifier built from the C* it decoded
              to the committed W (`setup.verifier_key_from_encoding`)
digest        SHA512(REGISTRATION_DOMAIN ‖ frame(node) ‖ u32be w ‖ u32be c0 ‖ u32be blocks_per_segment ‖
              u64be segments ‖ frame(expander) ‖ commitment ‖ salt ‖ root ‖ frame(layout) ‖ frame(receipt kind) ‖
              u32be k_s),  REGISTRATION_DOMAIN = "verity/remote-bandwidth/p2-registration/v0\\0"
S_i           k_s × 8224 signs (`receipts.sign_bits(seed_i, k_s, 8224)`): K = `receipts.sign_key(seed_i, k_s, 8224)`,
              under {"tag": "sketch-sha512", "k": k_s, "n": 8224} (SIGN_DOMAIN's 32 bytes at 16 rows,
              SIGN_DOMAIN_WIDE's 64 at 64), row c the first 1,028 bytes of K.stream(("row", c)), bit x (byte x // 8,
              LSB first) 1 → −1, 0 → +1
π_(i,j)       block j's partial: Σ_x S_i[c][2056·(j mod 4) + x] · int8(block_j[x]) over x < 2056, the block's bytes
              as stored; its signs are bytes 257·(j mod 4) … 257·(j mod 4) + 256 of each row.  k_s int32
              little-endian, |π[c]| ≤ 128·2056
σ_(i,g)       Σ π_(i,j) over unit g's blocks, row by row: S_i · int8(unit g's 8,224 bytes), k_s int32 little-endian,
              |σ[c]| ≤ 128·8224 < 2^21
y_(i,p)       SHA512(Z(SKETCH_RECEIPT_DOMAIN ‖ frame(seed_i)) ‖ u64be g ‖ σ_(i,g)),  g = plan_i[p]
~~~

Everything else is the audit's (`audit.py`): seeds, plans (over units), leaves of sixteen receipts, their trees,
windows, deadlines, coins and samples.  A unit is the receipt's vector so that it is whole sectors: block j starts at
byte 8j mod 32 of the store, so a receipt of one block would leave a sector half read, and the sketch's bound on a
guessed receipt (`SketchBoundRun`, over sectors) would lose a factor 2^32 a receipt.

An opening (`Opening`) is the unit's four blocks, each with its path to the registration's root, and the receipt
leaf with its salt and path to the pass's root; the honest prover's is `poub/prover/p2_prover.py`.  The verifier, the audit's session over a P2 codec
(`audit.AuditRun.verify`, by `check`), checks the leaf on the pass's root, each block on the vk root under PoUS's leaf
(`pous.verifier.leaf_hash`; `payload-path` if one fails), and the receipt recomputed from the four blocks.  It decodes
nothing: vk's leaves are of the C* the verifier decoded to the committed W at PoUS's setup, so a block on its path is
C*'s block j, by SHA-512's collision resistance.  A P2 store is fixed at setup: a session appends nothing to it
(`audit.AuditRun.append` rejects with `append`).  `audit.Rebuild` refuses a P2 codec, so
`audit.ledger` refuses a P2 record until μ_rebuild at P2's encode is stated (`codec.P2Codec`).

The decode kernel's side of the receipts: per block it decodes, π from the pass's sign bits, and
per unit σ and y.  `Sketcher` is its CPU reference.
"""

from __future__ import annotations

import hashlib
import json
import re
import struct
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from verity.commitments.randomness import frame
from verity.protocols.accounting.memory.pous.verifier import setup
from verity.protocols.accounting.memory.pous.verifier.params import SALT_BITS
from verity.protocols.accounting.memory.pous.verifier.schemes.p2 import P2Params
from verity.protocols.accounting.memory.pous.verifier.verifier import VerifierKey

from . import audit, receipts
from .codec import P2_LAYOUT, P2Codec
from .receipts import DIGEST_BYTES, SALT_BYTES, Plan

REGISTRATION_DOMAIN = b"verity/remote-bandwidth/p2-registration/v0\0"
BLOCK_BYTES = 2056
UNIT_BLOCKS = 4
UNIT_BYTES = UNIT_BLOCKS * BLOCK_BYTES
SECTOR_BYTES = 32
UNIT_SECTORS = UNIT_BYTES // SECTOR_BYTES
BLOCK_SIGN_BYTES = BLOCK_BYTES // 8
"""A block's share of each sign row, in bytes: 257, so block j's signs are whole bytes of the row."""
PROTOCOL = "verity/remote-bandwidth/p2/v0"
SESSION = {"deadline_ns": 10**9, "passes": 4, "samples": 1024, "window_ns": 20 * 10**9, "windows": 6}
"""The auditor's session parameters, which a request must carry as they are (`params_of`): the served bandwidth piece's
(`p2_stage/bandwidth.py`'s defaults, over the store the PoUS piece holds), six windows of at least 20 s,
four passes each, 1,024 openings a window and an allowance of 1 s. At δ = 2^-40 an accepted session's ε is
δ + 6,144/2^64 (`EPS_TERMS`), about 9.1e-13, which leaves out Σ_t adv_t (SHA-512 stream as PRF: not priced, not
assumed)."""
#: what an accepted session's `eps` sums (`core_answer`)
EPS_TERMS = ("δ and the samples' rejected first words, δ + Σ samples/2^64, the terms `Poub.Protocol.certify` sums; "
             "not the sketch's term at units (`SketchBoundP2`, drafted), and not Σ_t adv_t (SHA-512 stream as PRF: "
             "not priced, not assumed)")
#: what an accepted session's `gamma` is against, and what it and `q_bytes` are before (`core_answer`)
GAMMA_TERMS = ("μ_timing + μ_sample only, 1 − q_bytes/(R · span), R the read rate `r_bytes_per_s`; q_bytes and γ are "
               "before μ_chip, λ, μ_rebuild, μ_host, μ_link and μ_carrier, which `audit.ledger` does not take off a P2 "
               "record")
_HEX = re.compile(r"(?:[0-9a-f]{2})*")
#: PoUB's P2 session's name in a deployment configuration: in its `protocols` and a binding's table
COMPONENT = "bandwidth"
#: its `[[pin]]` names PoUS's key: it signs the close with the memory attester's PoUS key
CLOSER_PARTY = "bandwidth-verifier"


def codec_of(params: P2Params) -> P2Codec:
    """The codec a registration names for PoUS's parameters `params` (ValueError off the registered point)."""
    if type(params) is not P2Params:
        raise ValueError("a P2 store's parameters are PoUS's P2Params")
    return P2Codec(params.blocks_per_segment, params.segments, params.w, params.c0, params.expander)


def pous_params(codec: P2Codec) -> P2Params:
    return P2Params(codec.w, codec.c0, codec.blocks_per_segment, codec.segments, codec.expander)


def _bytes(value: object, n: int, name: str) -> bytes:
    if type(value) is not bytes or len(value) != n:
        raise ValueError(f"{name} is {n} bytes")
    return value


@dataclass(frozen=True, slots=True)
class Registration:
    """What the store is: the node, P2's parameters (`codec`), PoUS's setup's commitment to W, salt and vk root, and
    sketch-sha512's rows k_s.  Its `blocks` are the store's units, what its sessions' plans range over."""

    node: bytes
    codec: P2Codec
    commitment: bytes
    salt: bytes
    root: bytes
    rows: int = receipts.SKETCH_ROWS

    receipt = receipts.SKETCH_SHA512
    bind = False
    layout = P2_LAYOUT

    def __post_init__(self) -> None:
        audit._node(self.node)
        if type(self.codec) is not P2Codec:
            raise ValueError("a P2 registration names a P2Codec")
        if self.codec.blocks < UNIT_BLOCKS:
            raise ValueError(f"a P2 store is at least one unit of {UNIT_BLOCKS} blocks")
        _bytes(self.commitment, DIGEST_BYTES, "PoUS's commitment to W")
        _bytes(self.salt, SALT_BITS // 8, "PoUS's salt")
        _bytes(self.root, DIGEST_BYTES, "the vk root")
        receipts.sketch_rows(self.receipt, self.rows)

    @property
    def blocks(self) -> int:
        """U, the store's units."""
        return self.codec.blocks // UNIT_BLOCKS

    @property
    def params(self) -> P2Params:
        return pous_params(self.codec)

    @property
    def key(self) -> VerifierKey:
        """PoUS's root-only `vk`: what an opened block is checked on (`VerifierKey.check_path`)."""
        return VerifierKey(self.params, self.salt, self.root, ())

    @property
    def digest(self) -> bytes:
        c = self.codec
        return hashlib.sha512(
            REGISTRATION_DOMAIN + frame(self.node) + c.w.to_bytes(4, "big") + c.c0.to_bytes(4, "big")
            + c.blocks_per_segment.to_bytes(4, "big") + c.segments.to_bytes(8, "big") + frame(c.expander)
            + self.commitment + self.salt + self.root + frame(self.layout) + frame(self.receipt)
            + self.rows.to_bytes(4, "big")).digest()


def register(source: bytes, node: bytes, commitment: bytes, vk: VerifierKey, *,
             rows: int | None = None) -> Registration:
    """The verifier's registration of a node's P2 store from its PoUS setup: the salt it samples from its own secret
    `source` after the commitment (`setup.sample_salt`), which `vk`, the key it built from the C* it decoded at setup
    (`setup.verifier_key_from_encoding`), must be under."""
    salt = setup.sample_salt(source, _bytes(commitment, DIGEST_BYTES, "PoUS's commitment to W"))
    if type(vk) is not VerifierKey or type(vk.params) is not P2Params or vk.salt != salt:
        raise ValueError("vk is the verifier's own, built at PoUS's setup under the salt it drew after the commitment")
    rows = receipts.sketch_rows(receipts.SKETCH_SHA512, rows)
    return Registration(node, codec_of(vk.params), commitment, salt, vk.root, rows)


class Sketcher(receipts.SketchReceipter):
    """sketch-sha512 receipts of P2 units under one pass's seed at `rows` = k_s: `sketcher(g, unit)` is `y` of unit g
    from its 8,224 bytes, `block(j, b)` block j's partial π, `total` the partials of a unit summed, and
    `receipt(g, σ)` y from them, the decode's side."""

    def __init__(self, seed: bytes, rows: int = receipts.SKETCH_ROWS) -> None:
        super().__init__(seed, rows, UNIT_BYTES)
        self.seed = seed

    def block(self, j: int, block: bytes) -> bytes:
        """π: block j's partial, its 2,056 bytes at their place in unit j // 4."""
        if type(j) is not int or j < 0:
            raise ValueError("a block index is a nonnegative integer")
        _bytes(block, BLOCK_BYTES, "a P2 block")
        return self.partial(block, BLOCK_BYTES * (j % UNIT_BLOCKS))

    def total(self, partials: Sequence[bytes]) -> bytes:
        """σ: `partials` summed row by row, as int32 (exact: a unit's |σ[c]| < 2^21)."""
        sums = [0] * self.rows
        for x in partials:
            for c, v in enumerate(struct.unpack(f"<{self.rows}i", _bytes(x, 4 * self.rows, "a partial"))):
                sums[c] += v
        return struct.pack(f"<{self.rows}i", *sums)

    def signs(self) -> tuple[bytes, ...]:
        """S_i's sign bits, k_s rows of 1,028 bytes, what the kernel reads."""
        return receipts.sign_bits(self.seed, self.rows, UNIT_BYTES)


@dataclass(frozen=True, slots=True)
class Opening:
    """Receipt (i, p) of a window opened, position p of pass i, unit g = plan_i[p]: its four blocks, each block's path
    to the registration's root, and its receipt leaf's receipts, salt and path to pass i's root."""

    pass_index: int
    position: int
    blocks: tuple[bytes, ...]
    paths: tuple[tuple[bytes, ...], ...]
    leaf: bytes
    leaf_salt: bytes
    receipt_path: tuple[bytes, ...]

    @property
    def size(self) -> int:
        """Its bytes on the wire, with u32 and u64 headers for the indices and a u32 for each path's length."""
        return (4 + 8 + UNIT_BYTES + len(self.leaf) + len(self.leaf_salt)
                + DIGEST_BYTES * (len(self.receipt_path) + sum(len(x) for x in self.paths)) + 4 * (2 + UNIT_BLOCKS))


def _paths(paths: object) -> bool:
    return type(paths) is tuple and len(paths) == UNIT_BLOCKS and all(
        type(x) is tuple and all(type(d) is bytes and len(d) == DIGEST_BYTES for d in x) for x in paths)


def check(registration: Registration, seed: bytes, plan: Plan, root: bytes, i: int, p: int, o: Opening,
          sketcher: Sketcher | None = None) -> str | None:
    """Opening `o` of receipt (i, p), position p of pass i under `seed` and `plan`, whose receipt tree's root is
    `root`: None if it checks, else the first of `malformed` (not (i, p), not four 2,056-byte blocks with four paths of
    64-byte siblings, a leaf salt not 192 bytes, or receipts not the size of the position's leaf), `receipt-path`,
    `payload-path` (a block not unit g's on the vk root, under PoUS's leaf) and `receipt` (y recomputed from the
    four blocks not the opened one).  `sketcher` is the pass's, if the caller holds one (`Sketcher(seed, rows)`)."""
    if (type(o) is not Opening or o.pass_index != i or o.position != p or type(o.blocks) is not tuple
            or len(o.blocks) != UNIT_BLOCKS or any(type(b) is not bytes or len(b) != BLOCK_BYTES for b in o.blocks)
            or not _paths(o.paths) or type(o.leaf) is not bytes or type(o.leaf_salt) is not bytes
            or len(o.leaf_salt) != SALT_BYTES or type(o.receipt_path) is not tuple
            or any(type(x) is not bytes or len(x) != DIGEST_BYTES for x in o.receipt_path)):
        return "malformed"
    g = plan.block(p)
    y = receipts.leaf_receipt(o.leaf, p, plan.length)
    if y is None:
        return "malformed"
    if not receipts.verify_leaf(seed, plan, root, p, o.leaf, o.leaf_salt, o.receipt_path):
        return "receipt-path"
    key = registration.key
    if not all(key.check_path(UNIT_BLOCKS * g + b, x, path) for b, (x, path) in enumerate(zip(o.blocks, o.paths))):
        return "payload-path"
    if (sketcher or Sketcher(seed, registration.rows))(g, b"".join(o.blocks)) != y:
        return "receipt"
    return None


def _pairs(kvs: list) -> dict:
    if len({k for k, _ in kvs}) != len(kvs):
        raise ValueError("an object names a key twice")
    return dict(kvs)


def _refused(text: str) -> Any:
    raise ValueError(f"{text} is not an integer or a JSON constant")


def _strings(doc: Any) -> Iterator[str]:
    if isinstance(doc, str):
        yield doc
    elif isinstance(doc, list):
        for x in doc:
            yield from _strings(x)
    elif isinstance(doc, dict):
        for k, v in doc.items():
            yield k
            yield from _strings(v)


def line_json(b: bytes) -> Any:
    """A line's JSON as the prover alone reads it (`P2Session.lineJsonOf`): ValueError for bytes that aren't UTF-8 JSON,
    or name a key twice in an object, or hold a number with a fraction or an exponent, `NaN` or `Infinity`, or a string
    with a surrogate or U+FFFD (which Lean's reader makes of a lone surrogate escape)."""
    try:
        doc = json.loads(b.decode(), object_pairs_hook=_pairs, parse_float=_refused, parse_constant=_refused)
    except RecursionError:
        raise ValueError("a message nests too deep") from None
    if any(c == "\ufffd" or "\ud800" <= c <= "\udfff" for s in _strings(doc) for c in s):
        raise ValueError("a string holds a surrogate or U+FFFD")
    return doc


def message(line: bytes, key: str | None = None) -> Any:
    """The message `line` carries (its one key `key`'s value, if given; `P2Session.messageOf`): ConnectionError for a
    line its sender didn't end, ValueError for one that isn't JSON as `line_json` reads it, an object of one key
    (`key`)."""
    if not line.endswith(b"\n"):
        raise ConnectionError("the peer closed mid-session")
    doc = line_json(line[:-1])
    if not isinstance(doc, dict) or len(doc) != 1:
        raise ValueError("a message is a JSON object of one key")
    if key is None:
        return doc
    if key not in doc:
        raise ValueError(f"expected {key!r}, got {next(iter(doc))!r}")
    return doc[key]


def _unhex(x: Any) -> bytes:
    """Lowercase hex's bytes (`Flock.unhex`), else ValueError."""
    if type(x) is not str or not _HEX.fullmatch(x):
        raise ValueError("not lowercase hex")
    return bytes.fromhex(x)


def _nat(doc: Mapping[str, Any], k: str) -> int:
    v = doc[k]
    if type(v) is not int or v < 0:
        raise ValueError(f"{k} is a natural number")
    return v


def registration_json(r: Registration, plan: Plan | None = None) -> dict[str, Any]:
    c = r.codec
    out = {"blocks_per_segment": c.blocks_per_segment, "c0": c.c0, "commitment": r.commitment.hex(),
           "digest": r.digest.hex(), "expander": c.expander, "node": r.node.hex(), "root": r.root.hex(),
           "rows": r.rows, "salt": r.salt.hex(), "segments": c.segments, "w": c.w}
    return out if plan is None else out | {"plan": [list(run) for run in plan.runs]}


def plan_of(doc: Mapping[str, Any], reg: Registration) -> Plan:
    """The plan of `registration_json`'s record `doc`, its `plan` runs `[first, count]` over `reg`'s units, or every
    unit without one; refused (ValueError) unless it is a plan of them."""
    runs = doc.get("plan")
    if runs is None:
        return Plan.whole(reg.blocks)
    if not isinstance(runs, list) or not all(isinstance(r, list) and len(r) == 2 and all(type(x) is int for x in r)
                                             for r in runs):
        raise ValueError("a registration's plan is a list of runs [first, count]")
    return Plan(tuple(tuple(r) for r in runs), reg.blocks)


def registration_of(doc: Mapping[str, Any]) -> Registration:
    """`registration_json`'s inverse (`P2Session.heldOf`), refused if its `digest` (when given) isn't the fields'."""
    if type(doc["expander"]) is not str:
        raise ValueError("expander is a string")
    params = P2Params(_nat(doc, "w"), _nat(doc, "c0"), _nat(doc, "blocks_per_segment"), _nat(doc, "segments"),
                      doc["expander"])
    reg = Registration(_unhex(doc["node"]), codec_of(params), _unhex(doc["commitment"]), _unhex(doc["salt"]),
                          _unhex(doc["root"]), _nat(doc, "rows"))
    if "digest" in doc and _unhex(doc["digest"]) != reg.digest:
        raise ValueError("the registration's digest is not its fields'")
    return reg


def opening_json(o: Opening) -> dict[str, Any]:
    return {"blocks": [b.hex() for b in o.blocks], "leaf": o.leaf.hex(), "leaf_salt": o.leaf_salt.hex(),
            "pass": o.pass_index, "paths": [[x.hex() for x in path] for path in o.paths], "position": o.position,
            "receipt_path": [x.hex() for x in o.receipt_path]}


def request_of(node: bytes, *, windows: int, passes: int, samples: int, window_ns: int,
               deadline_ns: int) -> dict[str, Any]:
    return {"deadline_ns": deadline_ns, "node": node.hex(), "passes": passes, "samples": samples,
            "window_ns": window_ns, "windows": windows}


def line_of(key: str, value: Any) -> bytes:
    """The line `send` writes for `{key: value}`."""
    return json.dumps({key: value}, sort_keys=True).encode() + b"\n"


__all__ = ["BLOCK_BYTES", "CLOSER_PARTY", "COMPONENT", "EPS_TERMS", "GAMMA_TERMS", "Opening", "PROTOCOL", "Registration",
           "SESSION", "Sketcher", "UNIT_BLOCKS", "UNIT_BYTES", "codec_of", "line_json", "line_of", "message", "opening_json",
           "plan_of", "register", "registration_json", "registration_of", "request_of"]
