"""The suite's step: the lf model's tiny training step (`tests/adapters/torch/tests/frontend/train_step_lf.py`, loaded by its path)
with its log-free loss, derived by the training-step frontend at the step's batch shape and at the structure's, and handed
over as a lane hands it over (`grader.write_handover`); at a compute capability `cc`, the step's bf16 linears' GEMMs are lowered
to the routes `ROUTES` stands in for that GPU's cuBLAS and its attention to that GPU's flash attention heads at the stand-in
block size (`step_rules`), under deterministic algorithms, and the structure is that GPU's step as a structure Program
(`structure_program`), which reads no route."""
from __future__ import annotations

import collections
import contextlib
import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

import grader as G
from verity_torch.frontend.rules.training import training_rules
from verity_torch.frontend.rules.training_attention import FlashSdpa, FlashSdpaBackward
from verity_torch.frontend.train_step import AdamW, export_step, primitives, step_report
from operations.linear import matmul as MM
from operations.linear import matmul_backward as MB

LF_PATH = Path(__file__).resolve().parents[3] / "adapters" / "torch" / "tests" / "frontend" / "train_step_lf.py"
#: the step's batch and the structure Program's, as rows of tokens: the structure's attention at a T of 32 (its tokens less
#: one), whole blocks of the 16 rows and keys its stand-in heads take at a cc (`training_attention.STAND_IN`)
STEP, STRUCTURE = (2, 17), (3, 33)
#: the compute capability a step's bf16 products may be derived at, and the routes its cuBLAS stands in to take for the tiny
#: step's linears' GEMMs at M = 2 x 16 tokens (its capture covers the workloads' shapes, not these): unsplit, but for a split-K
#: over a bf16 workspace, a serial split-K and the three over grid.z (an f32 workspace and none, their slices' residue tiles
#: padded, and a bf16 workspace, its slices whole tiles), one route of each kind the grader reads
CC = MB.CAPTURED_CC
ROUTES = {**{(32, K, N, role): {"kernel": "nosplit"} for K, N in ((64, 64), (64, 192), (192, 64)) for role in MB.ROLES.values()},
          (32, 64, 64, "weight"): {"kernel": "splitk", "SPLIT_K": 2, "partial": "bf16"},
          (32, 64, 192, "input"): {"kernel": "serialk", "SPLIT_K": 3},
          (32, 64, 64, "forward"): {"kernel": "splitk", "SPLIT_K": 3, "partial": "f32", "align": 8, "tile_k": 16},
          (32, 192, 64, "forward"): {"kernel": "serialk", "SPLIT_K": 5, "align": 8, "tile_k": 32},
          (32, 64, 192, "weight"): {"kernel": "splitk", "SPLIT_K": 2, "partial": "bf16", "align": 8, "tile_k": 16}}


def step_rules(tf32: bool, deterministic: bool):
    """The step's rules at `CC` and its two settings (`training_rules`), but for its attention: the tiny step's [B, H, T, D] =
    [2, 2, 16, 32], which no capture of torch's flash attention covers, lowered to the heads at the stand-in block size
    (`training_attention.STAND_IN`), the forward unsplit over key blocks of 16 and the backward over blocks of 16 rows and 16
    keys with one dQ buffer, which a structure derivation's attention rules bind at any shape."""
    stand_in = {FlashSdpa: FlashSdpa(CC, structure=True), FlashSdpaBackward: FlashSdpaBackward(CC, structure=True)}
    rules = training_rules(cc=CC, tf32=tf32, deterministic=deterministic)
    rules.rules = [stand_in.get(type(r), r) for r in rules.rules]
    return rules


def _lf():
    spec = importlib.util.spec_from_file_location("grader_tests_lf", LF_PATH)
    mod = importlib.util.module_from_spec(spec)
    # registered before it runs: dataclasses resolve the module's string annotations through sys.modules
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


LF = _lf()


@contextlib.contextmanager
def _deterministic_algorithms():
    """torch's deterministic algorithms on for the block, under which alone the GPU's flash attention backward is a Definition,
    and afterwards as they were: the setting is the process's."""
    was, warn_only = torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled()
    torch.use_deterministic_algorithms(True)
    try:
        yield
    finally:
        torch.use_deterministic_algorithms(was, warn_only=warn_only)


def _derive(dtype, rows: int, tokens: int, cc: tuple[int, int] | None = None, structure: bool = False):
    model, batch = LF.meta_step("tiny", rows, ctx=tokens - 1, vocab=64, matmul_dtype=dtype)
    opt = AdamW(**LF.ADAMW)
    step = cc is not None and not structure
    with pytest.MonkeyPatch.context() as mp, _deterministic_algorithms() if step else contextlib.nullcontext():
        ex = export_step(model, LF.square_loss, opt, batch, gpu=cc is not None)
        if step:
            for key, route in ROUTES.items():
                mp.setitem(MB.ROUTES, key, route)
            rep = step_report(model, LF.square_loss, opt, batch, exported=ex, rules=step_rules(ex[2].tf32, ex[2].deterministic))
        else:
            rep = step_report(model, LF.square_loss, opt, batch, exported=ex, cc=cc, structure=structure)
    assert rep.program is not None, rep.unsupported
    return rep.program, ex[0]


@pytest.fixture(scope="session")
def steps(tmp_path_factory):
    """`steps(dtype, cc)`: the tiny step with its linears' operands in `dtype` (None: f32), its bf16 products at the compute
    capability `cc` (None: torch CPU's), derived once a session: its hand-over (`path`), its step Program, and the step's and
    the structure's ATen graphs (`gm`, `gm2`)."""
    made: dict = {}

    def get(dtype=None, cc: tuple[int, int] | None = None) -> SimpleNamespace:
        if (dtype, cc) not in made:
            (prog, gm), (prog2, gm2) = _derive(dtype, *STEP, cc), _derive(dtype, *STRUCTURE, cc, structure=cc is not None)
            path = G.write_handover(tmp_path_factory.mktemp("handover"), prog, prog2, run="tiny", checkpoints=[("start", 1)],
                                    frontend="0" * 40, step_batch=STEP, structure_batch=STRUCTURE)
            made[dtype, cc] = SimpleNamespace(path=path, program=prog, gm=gm, gm2=gm2)
        return made[dtype, cc]

    return get


@pytest.fixture
def unit_prices(monkeypatch):
    """|C| (`circuit_size`) with every primitive at one gate and one AND, so a class's gates are its word gates (each call of a
    primitive one gate): `test_circuit_size_on_the_tiny_step` prices the step at the Boolean prices themselves."""
    monkeypatch.setattr(G, "boolean_prices", lambda prims: {p: {"boolean": p, "and": 1, "xor": 0, "not": 0, "gates": 1}
                                                            for p in prims})


def dot_alone(monkeypatch, program) -> dict:
    """|C| (`circuit_size`) at the tensor-core dot alone: the dot `program`'s GPU routes call each k16 step at its Boolean
    price, every other primitive at none. Returns that price."""
    prims = primitives(program)
    (dot,) = [p for p in prims if p.startswith("HopperBF16WgmmaDot16")]
    price = G.boolean_prices({dot: prims[dot]})[dot]
    none = {"and": 0, "xor": 0, "not": 0, "gates": 0}
    monkeypatch.setattr(G, "boolean_prices", lambda ps: {p: price if p == dot else {"boolean": p, **none} for p in ps})
    return price


def k16_steps(handover) -> collections.Counter:
    """Each occurrence's k16 steps in a hand-over's step, the calls of its route cells' tensor-core dot: N for each 16 words
    of K, a grid.z slice's words with its residue tile padded whole (`matmul.residue_first`)."""
    nodes, calls = handover.step.root.body.nodes, handover.step.annotations["correspondence"]["calls"]
    got: collections.Counter = collections.Counter()
    for nd, c in zip(nodes[len(nodes) - len(calls):], calls):
        if getattr(nd.fn, "base_id", G.CELL) in set(G.ROWS) - {G.CELL}:
            b = nd.fn.bindings
            routine = b["routine"]
            aligned = isinstance(routine, tuple) and len(routine) == 5
            k = (sum(hi - lo + MM.residue_first(lo, hi, routine[4])[1]
                     for lo, hi in MM.aligned_bounds(b["depth"], routine[1], routine[3])) if aligned else b["depth"])
            got[c["occ"]] += (nd.n if nd.form in ("batch", "scan") else 1) * b["width"] * k // 16
    return got


def route_factor(k16: collections.Counter, products: list[dict]) -> float:
    """The mm `products`' k16 steps (`k16_steps`) over 1/16 of their MACs: the dots their routes take per a trace's MAC."""
    mm = [r for r in products if r["op"] == "mm"]
    return sum(16 * k16[r["occ"]] for r in mm) / sum(r["macs"] for r in mm)
