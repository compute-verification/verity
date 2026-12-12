"""PoUS's prover over a served model's weights: ``W`` (the weight tensors a serving system hands in) in the store's
frozen layout, the commitment to it, ``C* = P2-Enc(W, salt)`` encoded and held on the weights' device, the decode of any
tensor from ``C*`` at use, and each period's audit of what is held. PoUS's scheme attaches it to a served run
(`served`): the run registers its weights and computes each block with the weight decoded from ``C*``.

* **W** is each tensor from a block boundary over ⌈size / payload⌉ blocks, its last block zero past its end, and ``W``
  zero to whole segments of the point's ``2^16`` blocks (`layout_of`, `TensorLayout.of_ranges`; the store's
  `p2/p2_store/store.py`).
* **Commit** (`commit`): ``setup.commit(params, W)`` streamed a segment at a time, before any salt exists.
* **Encode** (`encode`): ``C*`` encoded a segment at a time under the salt (`p2_store.store.GpuEncoder`,
  ``libp2v1.so`` on the weights' GPU, which checks its own decode of the whole segment; `CpuEncoder` on the CPU), two
  blocks of each segment held to ``W`` by the reference decode, and ``C*`` held as one [blocks, block_bytes] uint8
  tensor on the weights' device; the memory attester's table of it and the root over that table
  (`VerifierKey.from_row_digests`). The salt is ``setup.sample_salt(source, commitment)``, ``source`` the auditor's coin
  flipped after the commitment (`salt_from`).
* **Setup as a spec** (`Setup`): the prover's device in `PousVerifier.SetupSpec`, where the salt is the verifier's own
  coin and ``C*`` goes to it a segment a message, encoded by the same encoder (`Encoding`).
* **Decode** (`decoder`): a tensor's bytes from ``C*`` into a fresh buffer, by the store's load
  `p2_store.load.EncodedRows.decode_into` on the GPU, refusing what the reference refuses, or the scheme's codec on the
  CPU (`Store.decode_cpu`).
* **The period** (`answer`, `audit`, `subprotocol`): `period_prover.audit` of what setup published, the prover answering each index
  from ``C*`` where it is held, the memory attester at ``period.json``'s ``challenger_host``, and the Lean answering
  where the period's tools name it.

It imports no torch and nothing of a serving system: what touches a tensor is its P2 store's (`p2_store.tensors`).
"""
from __future__ import annotations

import hashlib
import importlib
import importlib.machinery
import importlib.util
import json
import secrets
import subprocess
import sys
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

#: P2's encoded weights store, loaded as the package its directory names (``p2_store``): ``store.py``, which PoUS
#: encodes with, ``load.py``, its decode at use on the GPU, and its CUDA library's wrapper.
P2_STORE = Path(__file__).resolve().parent / "p2" / "p2_store"


def registered(scheme: str) -> Any:
    """The registered scheme ``scheme`` (`verifier.schemes`), None when none is."""
    from verity.protocols.accounting.memory.pous.verifier import schemes as pous_schemes
    return pous_schemes.get(scheme) if scheme in pous_schemes.REGISTRY else None


def geometry(scheme: str) -> Any:
    """The point's geometry at one segment: the registered scheme's (its width, prime and ``2^16`` blocks a segment)."""
    from verity.protocols.accounting.memory.pous.verifier import schemes as pous_schemes
    return pous_schemes.get(scheme).params


def salt(source: bytes, commitment: bytes) -> bytes:
    """The salt from the auditor's coin ``source``, flipped after ``commitment`` (`setup.sample_salt`)."""
    from verity.protocols.accounting.memory.pous.verifier import setup
    return setup.sample_salt(source, commitment)


def load_package(name: str, directory: Path) -> None:
    """``directory`` as the package ``name``, loaded once from its files, so its modules import one another as they do in
    their own tree while ``sys.path`` stays as it is."""
    if name in sys.modules:
        return
    init = directory / "__init__.py"
    if init.exists():
        spec = importlib.util.spec_from_file_location(name, init, submodule_search_locations=[str(directory)])
        assert spec is not None, f"{init} ends in .py, which importlib has a loader for"
    else:
        spec = importlib.machinery.ModuleSpec(name, None, is_package=True)
        spec.submodule_search_locations = [str(directory)]
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        if spec.loader is not None:
            spec.loader.exec_module(module)
    except BaseException:
        del sys.modules[name]
        raise


def p2_module(module: str) -> Any:
    """``store``, ``load`` or ``tensors``, a module of the package `P2_STORE` names (as ``p2_store.store``)."""
    load_package(P2_STORE.name, P2_STORE)
    return importlib.import_module(f"{P2_STORE.name}.{module}")


def flat(t: Any) -> Any:
    return p2_module("tensors").flat(t)


def layout_of(scheme: str, tensors: Mapping[str, Any]) -> Any:
    """The store's frozen layout over ``tensors``: each from a block boundary, in order (`p2_store/store.py`'s ``build``)."""
    from verity.protocols.accounting.memory.pous.verifier.layout import TensorLayout

    base = geometry(scheme)
    pb, block, ranges = base.payload_bytes, 0, []
    for name, t in tensors.items():
        size = t.numel() * t.element_size()
        ranges.append((name, block * pb, size))
        block += -(-size // pb)
    return TensorLayout.of_ranges(base, ranges)


def segment(layout: Any, flats: Mapping[str, Any], s: int) -> bytes:
    """Segment ``s`` of ``W``: each tensor's bytes that fall in it at their place, zeros elsewhere."""
    seg = layout.params.segment_bytes
    lo, hi = s * seg, (s + 1) * seg
    out = bytearray(seg)
    for p in layout.tensors:
        a, b = max(lo, p.offset), min(hi, p.offset + p.size)
        if a < b:
            out[a - lo:b - lo] = flats[p.name][a - p.offset:b - p.offset].cpu().numpy().tobytes()
    return bytes(out)


def commit(scheme: str, tensors: Mapping[str, Any]) -> tuple[Any, bytes]:
    """``W``'s layout and the commitment to it (no salt exists yet), ``W`` streamed a segment at a time."""
    from verity.protocols.accounting.memory.pous.verifier import setup

    layout = layout_of(scheme, tensors)
    flats = {n: flat(t) for n, t in tensors.items()}
    return layout, setup.commit(layout.params, (segment(layout, flats, s) for s in range(layout.params.segments)))


def layout_digest(layout: Any) -> str:
    return hashlib.sha256(json.dumps(layout.manifest(), sort_keys=True).encode()).hexdigest()


def salt_from(entry: str, setting: Any, commitment: bytes, params: Any) -> tuple[bytes, str]:
    """The auditor's coin for the salt, sampled after ``commitment``, and how it came."""
    if callable(setting):
        return bytes(setting(commitment)), "callable"
    if isinstance(setting, str):
        return bytes.fromhex(setting), "settings"
    line = json.dumps({"commitment": commitment.hex(), "manifest": params.manifest()}, sort_keys=True) + "\n"
    p = subprocess.run([str(a) for a in setting["command"]], input=line, capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"{entry}: the salt source's command exited {p.returncode}: {p.stderr.strip()[-400:]}")
    return bytes.fromhex(json.loads(p.stdout.strip().splitlines()[-1])["source"]), "command"


@dataclass(eq=False)
class Store:
    """``C*`` on the weights' device (``rows``, block ``i`` its row ``i``), the point, the layout, what setup published
    and the memory attester's table of ``C*``."""

    point: Any
    layout: Any
    commitment: bytes
    salt: bytes
    salt_source: str
    rows: Any
    digests: bytes
    root: bytes
    encode: dict[str, Any] = field(default_factory=dict)
    staged: Any = None

    @property
    def params(self) -> Any:
        return self.point.params

    def published(self) -> Any:
        from verity.protocols.accounting.memory.pous.verifier import run as R
        return R.Setup(self.params.blocks, self.commitment, self.root, self.salt)

    def block(self, i: int) -> bytes:
        if self.rows is None:
            raise RuntimeError("C* is freed")
        if not 0 <= i < self.params.blocks:
            raise IndexError(f"block {i} is outside C*'s {self.params.blocks}")
        return self.rows[i].cpu().numpy().tobytes()

    def segments(self) -> list[list[bytes]]:
        """``C*`` segment by segment, as setup sends it."""
        host, n = self.rows.cpu().numpy(), self.params.blocks_per_segment
        return [[host[s * n + v].tobytes() for v in range(n)] for s in range(self.params.segments)]

    def held(self) -> Any:
        """`period_prover.EncodedStore` of what this setup left: the setup case is built from ``C*`` as held now."""
        from verity.protocols.accounting.memory.pous.prover import period_prover
        from verity.protocols.accounting.memory.pous.verifier import period
        return period_prover.EncodedStore(self.point, self.published(), Blocks(self), self.digests,
                                          period.setup_case(self.params, self.commitment, self.salt, self.segments()))

    def decode_cpu(self, offset: int, size: int) -> bytes:
        """``W`` bytes ``[offset, offset + size)`` by the scheme's codec, from the segments they fall in; refused when a
        block isn't a codeword or the range's last block is nonzero past it."""
        from verity.protocols.accounting.memory.pous.verifier.schemes.p2 import decode_segment

        q = self.params
        n, pb, seg = q.blocks_per_segment, q.payload_bytes, q.segment_bytes
        end = -(-(offset + size) // pb) * pb
        s0, s1 = offset // seg, -(-end // seg)
        data = b"".join(decode_segment(q, None, self.salt, s, [self.block(s * n + v) for v in range(n)])
                        for s in range(s0, s1))
        lo = offset - s0 * seg
        if any(data[lo + size:end - s0 * seg]):
            raise ValueError(f"the block holding W byte {offset + size - 1} is nonzero past the tensor's end")
        return data[lo:lo + size]

    def free(self) -> None:
        self.rows = self.staged = None


class Blocks:
    """``C*``'s blocks as `period_prover.EncodedStore` reads them, from where they are held."""

    def __init__(self, store: Store) -> None:
        self.store = store

    def __len__(self) -> int:
        return self.store.params.blocks

    def __getitem__(self, i: int) -> bytes:
        return self.store.block(i)


class Encoding:
    """``C*`` of ``W`` under ``salt`` as it is encoded on the weights' device, a segment at a time in order, each
    segment's encode checked (module docstring); `store` is the whole."""

    def __init__(self, layout: Any, tensors: Mapping[str, Any], commitment: bytes, salt: bytes, salt_source: str,
                 lib: str | None) -> None:
        from verity.protocols.accounting.memory.pous.verifier.schemes.p2 import expand_prefix

        self.S, self.T = p2_module("store"), p2_module("tensors")
        q = layout.params
        self.device = next(iter(tensors.values())).device
        if self.device.type == "cuda":
            if not lib:
                raise ValueError("the weights are on a GPU and no p2_lib names libp2v1.so's directory "
                                 "(verity/protocols/accounting/memory/pous/prover/p2/p2_store/Makefile builds it)")
            self.enc = self.S.GpuEncoder(q, salt, str(lib), self.T.device_index(self.device))
        else:
            self.enc = self.S.CpuEncoder(q, salt)
        self.layout, self.commitment, self.salt, self.salt_source = layout, commitment, salt, salt_source
        self.prefix, self.flats = expand_prefix(q, salt), {name: flat(t) for name, t in tensors.items()}
        self.rows = self.T.rows(q.blocks, q.block_bytes, self.device)
        self.digests, self.device_s, self.encode_s, self.extra = bytearray(), 0.0, 0.0, {}

    def segment(self, s: int) -> Any:
        """Segment ``s`` of ``C*``, its blocks end to end; `ValueError` unless ``s`` is the next segment."""
        from verity.protocols.accounting.memory.pous.attester import memory_attester as mc
        from verity.protocols.accounting.memory.pous.verifier.verifier import DIGEST_BYTES

        S, q = self.S, self.layout.params
        n, nb, pb = q.blocks_per_segment, q.block_bytes, q.payload_bytes
        if not 0 <= s < q.segments or len(self.digests) != s * n * DIGEST_BYTES:
            raise ValueError(f"segment {s} of C* is asked for after {len(self.digests) // (n * DIGEST_BYTES)} of "
                             f"its {q.segments}")
        t0 = time.perf_counter()
        w_seg = segment(self.layout, self.flats, s)
        c_seg, self.extra = self.enc.encode(s, w_seg)
        self.device_s += self.extra.get("encode_s", 0.0)
        for j in S.spot_blocks(self.salt, s, n):
            if S.decode_block(q, self.prefix, s * n + j, c_seg[j * nb:(j + 1) * nb]) != w_seg[j * pb:(j + 1) * pb]:
                raise RuntimeError(f"segment {s} block {j}: the reference decode of C* is not W's payload")
        self.T.put(self.rows, s * n, c_seg, nb)
        self.digests += b"".join(mc.block_digest(c_seg[i * nb:(i + 1) * nb]) for i in range(n))
        self.encode_s += time.perf_counter() - t0
        return c_seg

    def store(self) -> Store:
        """``C*`` once its last segment is encoded; `ValueError` before."""
        from verity.protocols.accounting.memory.pous.verifier import period
        from verity.protocols.accounting.memory.pous.verifier import run as R
        from verity.protocols.accounting.memory.pous.verifier.verifier import (
            DIGEST_BYTES,
            VerifierKey,
        )

        q, digests = self.layout.params, bytes(self.digests)
        if len(digests) != q.blocks * DIGEST_BYTES:
            raise ValueError(f"C* has {len(digests) // DIGEST_BYTES} of its {q.blocks} blocks encoded")
        t0 = time.perf_counter()
        root = VerifierKey.from_row_digests(q, self.salt, [digests[DIGEST_BYTES * i:DIGEST_BYTES * (i + 1)]
                                                           for i in range(q.blocks)]).root
        timing = {"encoder": self.extra.get("encoder"), "device": self.extra.get("device", str(self.device)),
                  "wall_s": round(self.encode_s, 3), "device_encode_s": round(self.device_s, 3),
                  "root_s": round(time.perf_counter() - t0, 3),
                  "blocks_per_s": round(q.blocks / self.encode_s, 1) if self.encode_s else None}
        return Store(R.Point(q, period.K, period.LIMIT_NS), self.layout, self.commitment, self.salt, self.salt_source,
                     self.rows, digests, root, timing)


def encode(layout: Any, tensors: Mapping[str, Any], commitment: bytes, salt: bytes, salt_source: str,
           lib: str | None) -> Store:
    """``C*`` of ``W`` under ``salt`` on the weights' device, each segment's encode checked (module docstring)."""
    encoding = Encoding(layout, tensors, commitment, salt, salt_source, lib)
    for s in range(layout.params.segments):
        encoding.segment(s)
    return encoding.store()


class Setup:
    """The prover's device in the setup's spec (`PousVerifier.SetupSpec`) over ``W``, committed before any salt:
    ``segment`` is handed the salt the verifier flipped and a segment's index (4 bytes) and gives that segment of
    ``C*`` as the setup's evidence frames one (`period.framed_segment`), encoded as `encode` does. `store` is what the
    run leaves; a device whose process ends with the run is handed ``leave``, called with the store once ``C*``'s last
    segment is encoded, and what it left is held to the setup the verifier published by `published_by`."""

    #: how a store this device leaves says its salt came
    SALT_SOURCE = "the verifier's coin in the setup's spec"

    def __init__(self, layout: Any, tensors: Mapping[str, Any], commitment: bytes, lib: str | None = None,
                 leave: Callable[[Store], None] | None = None) -> None:
        self.layout, self.tensors, self.commitment, self.lib, self.leave = layout, tensors, commitment, lib, leave
        self.encoding: Encoding | None = None

    def segment(self, asked: bytes) -> bytes:
        from verity.protocols.accounting.memory.pous.verifier import period

        salt, s = asked[:-4], int.from_bytes(asked[-4:], "big")
        if self.encoding is None:
            self.encoding = Encoding(self.layout, self.tensors, self.commitment, salt, self.SALT_SOURCE, self.lib)
        if salt != self.encoding.salt:
            raise ValueError("the setup's spec names a second salt")
        c, nb = self.encoding.segment(s), self.layout.params.block_bytes
        if self.leave is not None and s + 1 == self.layout.params.segments:
            self.leave(self.encoding.store())
        return period.framed_segment([bytes(c[i:i + nb]) for i in range(0, len(c), nb)])

    def programs(self) -> dict[str, Callable[[bytes], bytes]]:
        return {"segment": self.segment}

    def store(self, kept: bytes) -> Store:
        """``C*`` as the run left it; `ValueError` where `kept`, the setup the verifier published and its device kept,
        is not this store's."""
        if self.encoding is None:
            raise ValueError("the setup's spec asked for no segment of C*")
        return published_by(self.encoding.store(), kept)


def published_by(store: Store, kept: bytes) -> Store:
    """``store``, which a run of the setup's spec left; `ValueError` where ``kept``, the setup that run's verifier
    published and its device kept, is not this store's."""
    if json.loads(kept) != store.published().to_json():
        raise ValueError("the setup the verifier published is not of this W under its salt")
    return store


def decoder(store: Store, lib: str | None) -> Callable[[Any, Any], None]:
    """``decode(placement, out)``: the placed tensor's bytes from ``C*`` into ``out`` (flat uint8, on ``C*``'s device)."""
    if store.rows.device.type == "cuda":
        from verity.protocols.accounting.memory.pous.verifier.schemes.p2 import expand_prefix

        Ld = p2_module("load")
        store.staged = Ld.EncodedRows(Ld.StoreLayout(store.params, (), expand_prefix(store.params, store.salt)), store.rows, 0,
                                str(lib))

        def decode(p: Any, out: Any) -> None:
            store.staged.decode_into(p.offset, p.size, out, end=True)
            store.staged.check()
        return decode

    T = p2_module("tensors")

    def decode_host(p: Any, out: Any) -> None:
        if p.size:
            T.fill(out, store.decode_cpu(p.offset, p.size))
    return decode_host


# --- the period ------------------------------------------------------------------------------------------------------

def answer(store: Store | None, index: int) -> bytes:
    """The prover's reply to challenge ``index``: block ``index`` of ``C*`` where it is held."""
    if store is None:
        raise RuntimeError("no C* is held: its prover is stopped")
    return store.block(index)


def details(store: Store) -> dict[str, Any]:
    """What ``store``'s setup holds, for a run's summary: its tensors and their bytes, the blocks they use and ``C*``'s, where
    it is held and how it was encoded and is decoded, and what its point certifies."""
    from verity.protocols.accounting.memory.pous.verifier import period
    from verity.protocols.accounting.memory.pous.verifier.schemes import p2 as P2

    q, tensors = store.params, store.layout.tensors
    device = store.rows.device
    cert, gaps = period.gaps(store.point)
    return {"salt_source": store.salt_source, "tensors": len(tensors), "tensor_bytes": sum(p.size for p in tensors),
            "used_blocks": sum(-(-p.size // q.payload_bytes) for p in tensors), "blocks": q.blocks,
            "c_star_bytes": q.blocks * q.block_bytes, "device": str(device), "encode": store.encode,
            "decode": "p2_store.load (libp2v1.so)" if device.type == "cuda" else "schemes.p2, CPU",
            "certifies": period.certify(store.point), "certificate": None if cert is None else cert.theorem,
            "gaps": gaps, "experimental": P2.EXPERIMENTAL}


def audit(store: Store, node: str, coins: bytes, **kw: Any) -> Any:
    """`period_prover.audit` of what ``store``'s setup published, on ``node`` under the auditor's ``coins``; ``kw`` as
    `period_prover.audit`'s."""
    from verity.protocols.accounting.memory.pous.prover import period_prover
    return period_prover.audit(node, store.held(), coins, **kw)


def subprotocol(store: Store | None, period_dir: str | Path, node: str, out: str | Path, *, audit: Callable[..., Any],
        side_of: Callable[..., Any], fresh: bool, answered: Callable[[], int],
        schemes: Mapping[str, Any] | None = None, protocol: str | None = None) -> dict[str, Any]:
    """One period's PoUS of ``store``, as `challenger_prover.subprotocol` runs it for a node's records: the memory attester at
    ``period.json``'s ``challenger_host`` (``side_of``, the runtime's ``Side.of``, its side's key and session log in
    ``pous-challenger`` beside the periods when it is this node), fresh coins handed to ``audit`` (the holder's
    `audit`), and the Lean's answer where the period's tools name ``pous-run-protocol`` (and, at the first period,
    ``fresh``, ``pous-setup``), which is the verdict alone; where they name none, the Python's accept is
    undecided (`period.unjudged`).  Writes ``out/pous.case.json``, ``out/pous.json`` and, at the first period,
    ``out/pous-setup.case.json``; returns the answer, its profile carrying where each party ran, whether
    `trusted-device` holds, which only the key the session was signed under and the period's `deployment` decide, and
    that setup was checked by the developer, not the auditor (`challenger_session.placement`).  ``answered()`` counts the rounds the prover has answered so far.
    ``schemes`` and ``protocol`` are the signatures the verifier accepts and the id it answers under (a test signer's
    in tests)."""
    from verity.protocols.accounting.memory.pous.attester import challenger_session as CS
    from verity.protocols.accounting.memory.pous.attester import memory_attester as mc
    from verity.protocols.accounting.memory.pous.prover import challenger_prover as CR
    from verity.protocols.accounting.memory.pous.verifier import period

    doc = json.loads((Path(period_dir) / "period.json").read_text())
    tools = doc.get("tools", {})
    party = side_of(doc, node, "pous", CS.command(Path(period_dir).parent / "pous-challenger"))
    before = answered()
    t = time.monotonic()
    got = audit(node, secrets.token_bytes(64), party=party, session=CR.session,
                schemes=mc.SCHEMES if schemes is None else schemes,
                protocol=period.PROTOCOL if protocol is None else protocol)
    seconds = round(time.monotonic() - t, 2)
    where = CS.placement(node, party.host, got.key_sha512, **period.deployment(doc))
    answer, lean = got.answer, {}
    if "pous-run-protocol" in tools:
        answer = lean["run"] = period.serve(tools["pous-run-protocol"], [got.case])[0]
    else:
        answer = period.unjudged(answer)
    if fresh and "pous-setup" in tools:
        lean["setup"] = period.serve(tools["pous-setup"], [got.setup_case])[0]
        if lean["setup"]["verdict"] != "accept":
            raise RuntimeError(f"pous-setup refused the setup the Python accepted: {lean['setup']}")
    if answer["profile"] is not None:
        answer = answer | {"profile": answer["profile"] | {"placement": where}}
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "pous.case.json").write_text(json.dumps(got.case, sort_keys=True))
    if fresh:
        (out / "pous-setup.case.json").write_text(json.dumps(got.setup_case, sort_keys=True))
    assert store is not None, "the audit above refuses a holder with no store"
    q = store.params
    (out / "pous.json").write_text(json.dumps({
        "answer": answer, "blocks": q.blocks, "eps": str(got.eps), "lean": lean, "placement": where,
        "rounds_answered": answered() - before, "s_bits": got.public("s_bits"), "seconds": seconds,
        "setup": {"fresh": fresh, "encode": store.encode if fresh else None}, "w_bytes": q.w_bytes},
        sort_keys=True, indent=1))
    return answer
