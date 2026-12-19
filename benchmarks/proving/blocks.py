"""The proof blocks the benchmark proves: instances of one served GEMM output coordinate, a proof block each, on seeded
values, staged as one `verity/flock-circuit` statement bound to the Program of those instances and its partition."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class Kind:
    """A kind of proof block: its Boolean Definition at ``K`` inputs, each input row's parameters, and ``values(K, n,
    rng)``: each row's u16 words per block ``(n, words)`` and the served kernel's output word per block ``(n, 1)``."""

    definition: Callable[[int], Any]
    rows: tuple[tuple[str, tuple[str, ...]], ...]
    values: Callable[[int, int, Any], tuple[dict[str, Any], Any]]
    multiple: int


@dataclass(frozen=True)
class Staged:
    """One staged statement: Flock's files in ``directory``, its ``blocks`` proof blocks of ``ands`` AND gates each."""

    directory: Path
    blocks: int
    ands: int
    pin: str

    @property
    def circuit(self) -> Path:
        return self.directory / "circuit.txt"

    @property
    def instances(self) -> Path:
        return self.directory / "inst.bin"

    @property
    def public(self) -> Path:
        return self.directory / "pub.bin"

    @property
    def partition(self) -> Path:
        return self.directory / "partition.json"

    @property
    def program(self) -> Path:
        return self.directory / "program.json"


def _bf16(v: Any) -> Any:
    import numpy as np

    u = v.astype(np.float32).view(np.uint32).astype(np.uint64)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)


def _words(*parts: Any) -> Any:
    """A row's u16 words: the parts' little-endian bytes, concatenated."""
    import numpy as np

    raw = b"".join(np.ascontiguousarray(p).astype(p.dtype.newbyteorder("<")).tobytes() for p in parts)
    return np.frombuffer(raw, dtype="<u2").copy()


def _fp8_definition(k: int) -> Any:
    from op_circuits.registry import boolean_fp8

    from verity.circuits.defs import bind

    return bind(boolean_fp8.ScaledMmFp8BlockCoordinateV2, K=k, G=128)


def _fp8_values(k: int, n: int, rng: Any) -> tuple[dict[str, Any], Any]:
    import numpy as np
    from op_circuits.numerics import derived_rows

    xs, ws, served = [], [], []
    for _ in range(n):
        xq, sx = derived_rows.fp8_group_quant_row(_bf16(rng.standard_normal(k)), G=128)
        wq, sw = derived_rows.fp8_group_quant_row(_bf16(rng.standard_normal(k) * 0.02), G=128)
        out, nonfinite = derived_rows.scaled_mm_fp8_block_row(xq, sx, wq[None], sw[None], G=128)
        if nonfinite.any():
            raise ValueError("a seeded FP8 coordinate is not finite")
        xs.append(_words(xq, sx))
        ws.append(_words(wq, sw))
        served.append(out[:1])
    return {"x": np.stack(xs), "w": np.stack(ws)}, np.stack(served)


def _s8_definition(k: int) -> Any:
    from verity.circuits.defs import bind
    from verity.circuits.ops.boolean import gemm

    return bind(gemm.ScaledMmS8Coordinate, K=k, **gemm.GEMM_SM120_S8)


def _s8_values(k: int, n: int, rng: Any) -> tuple[dict[str, Any], Any]:
    import numpy as np

    def quantized(v: Any) -> tuple[Any, Any]:
        v = v.astype(np.float32)
        scale = np.abs(v).max() / np.float32(127)
        return np.clip(np.rint(v / scale), -127, 127).astype(np.int8), scale

    xs, ws, served = [], [], []
    for _ in range(n):
        xq, sx = quantized(rng.standard_normal(k))
        wq, sw = quantized(rng.standard_normal(k) * 0.02)
        y = (np.float32(np.int32((xq.astype(np.int64) * wq).sum())) * np.float32(sx)) * np.float32(sw)
        xs.append(_words(xq.view(np.uint8), np.array([sx], np.float32).view(np.uint32)))
        ws.append(_words(wq.view(np.uint8), np.array([sw], np.float32).view(np.uint32)))
        served.append(_bf16(np.array([y], np.float32)))
    return {"x": np.stack(xs), "w": np.stack(ws)}, np.stack(served)


KINDS = {
    # one output coordinate of a block-scaled FP8 linear, its scales in groups of 128
    "fp8-coordinate": Kind(_fp8_definition, (("x", ("xq", "sx")), ("w", ("wrow", "sw"))), _fp8_values, 128),
    # one output coordinate of a W8A8 linear on sm_120
    "s8-coordinate": Kind(_s8_definition, (("x", ("x", "sx")), ("w", ("wrow", "sw"))), _s8_values, 32),
}


def stage(kind: str, k: int, n: int, out: Path) -> Staged:
    """``n`` blocks of ``kind`` at ``k`` inputs, staged under ``out`` by Flock's stager: the per-call row ``x`` and the
    weight row ``w`` hashed in the circuit, the output word a hidden output row. Raises where the circuit's outputs
    are not the served kernel's on the same values."""
    import numpy as np
    from verity_flock import class_statement

    from verity.circuits import partition_object
    from verity.circuits.codec import canonical_json, descriptor_id, encode_program
    from verity.circuits.population import wired_population_program
    from verity.commitments.rowleaf import SCHEMA_HM96_SHA512_ROW_SEG, SCHEMA_HM96_SHA512_ROW_V2

    block = KINDS[kind]
    definition = block.definition(k)
    seed = hashlib.sha512(f"benchmarks/proving\0{kind}\0{k}".encode()).digest()[:8]
    rows, served = block.values(k, n, np.random.default_rng(int.from_bytes(seed, "little")))
    program, query = wired_population_program([(definition, n)], {"templates": [[descriptor_id(definition), n]]})
    partition = partition_object.build(program, query)
    out.mkdir(parents=True, exist_ok=True)
    (out / "partition.json").write_text(json.dumps(partition, sort_keys=True))
    (out / "program.json").write_bytes(canonical_json(encode_program(program)))
    schemas = {"x": SCHEMA_HM96_SHA512_ROW_SEG, "w": SCHEMA_HM96_SHA512_ROW_V2}
    staged = class_statement.stage_unit(
        definition, f"unit/{kind}-k{k}", [(r, schemas[r], 16 * rows[r].shape[1], list(ps)) for r, ps in block.rows],
        [(SCHEMA_HM96_SHA512_ROW_V2, (0,))], rows, out,
        bind={"partition": partition_object.digest(partition), "program": partition["program"]}, indices=range(n))
    got = np.asarray(staged["outs"]["o0"], dtype=np.uint16)[:, :served.shape[1]]
    if not np.array_equal(got, served):
        raise ValueError(f"{kind} at K = {k}: the circuit's output is not the served kernel's on "
                         f"{int((got != served).any(1).sum())} of {n} blocks")
    return Staged(out, n, int(staged["ands"]), staged["circuit_sha512"])
