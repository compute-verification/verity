"""One epoch end to end through the real parts, with only vLLM simulated: the recorder writes it, the adapter compiles
its advice to a circuit, and blocks at both levels are replayed and read back. The simulated vLLM runs a toy model of
toy kernels (`Toy`, wrapping sums of words) by executing each step's planned launches; it serves through the real
recorder and replays as the second engine."""

from __future__ import annotations

import hashlib
import io
import json
import math
import os
import pickle
import re
import sys
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import SimpleNamespace as NS
from typing import Any

import numpy as np
import pytest
import torch

from verity.circuits import Array, Value, bind, composite
from verity.circuits.boolean import BIT
from verity.circuits.boolean.forms import NOT, const_bits, mux, or_reduce
from verity.circuits.boolean.trace import definition
from verity.circuits.defs import catalog_package, primitive
from verity.circuits.evaluation.reference import evaluate
from verity.circuits.ops.argmax import U16Add
from verity.circuits.ops.prims import const
from verity.circuits.refs import array_of, record_of
from verity.circuits.types import RecordType, field_types

from verity_vllm import adapter as M
from verity_vllm.advice import Arrive, Boundary, Device, Header, Sampling, Span, Step, parse
from verity_vllm.compiler import circuit as CC
from verity_vllm.compiler.circuit import REFUSED, Application, Emitted, ReplayBlock, applications
from verity_vllm.compiler.plan import (EMPTY, Advised, CallId, Carry, Constant, Output, StepPlan, Tokens,
                                        Weights, plan_step)
from verity_vllm import configuration as C
from verity_vllm.configuration import Configuration, read
from verity_vllm.errors import Refused
from verity_vllm.extensions import DEFAULT, Extensions
from verity_vllm.kernels import dispatch as D
from verity_vllm.kernels.kernel import (Advice, Argument, Call, Copied, Entry, Indexed, Launch, Operand, CallRows, Parameter, Rows, Invocation,
                                         Paged, Signature, SingleLaunch, ViewRule, Window, Wired, ZeroPad, layer,
                                         tokens)
from verity_vllm.kernels.sampling import Gather, GumbelSample, Stage, Verify
from verity_vllm.model.describe import Model
from verity_vllm.recorder import boundary as B
from verity_vllm.recorder import plugin
from verity_vllm.recorder.builds.v2_runner import UNRECORDED, V2Runner
from verity_vllm.recorder.hooks import HookSite
from verity_vllm.recorder import arming
from verity_vllm.recorder.arming import BATCH_INVARIANT
from verity_vllm.replay.align import Observed, Storage
from verity_vllm.replay.engine import REPLAY, Engine, arguments
from verity_vllm.replay.values import Moment
from test_circuit import Wiring
from verity_vllm.store import Layout

U16 = Value(16)
BUILD = "0123456789abcdef0123456789abcdef01234567"
ARCH = "sm_00"
catalog_package(__name__)   # the toy Definitions are a catalog's, as Core reads a unit's Definition


def _port(rows: int, width: int) -> Array:
    return Array(rows, Array(width, U16))


def _signature(S: Any) -> Any:
    outs = [(p, _port(r, w)) for p, r, w in S.OUT]
    return tuple((p, _port(r, w)) for p, r, w in S.IN), outs[0][1] if len(outs) == 1 else RecordType(*outs)


@composite("Toy", 1, ["OP", "IN", "OUT"], _signature)
def Toy(B: Any, S: Any, *xs: Any) -> Any:
    """Output ``o``'s word (r, j) is the wrapping sum of each input's word (r mod its rows, j + o mod its width)."""
    made = {}
    for o, (name, rows, width) in enumerate(S.OUT):
        out = []
        for r in range(rows):
            words = []
            for j in range(width):
                terms = [x[r % pr][(j + o) % pw] for (_, pr, pw), x in zip(S.IN, xs, strict=True)]
                acc = terms[0]
                for t in terms[1:]:
                    acc = B.call(U16Add, acc, t)
                words.append(acc)
            out.append(array_of(words))
        made[name] = array_of(out)
    return next(iter(made.values())) if len(made) == 1 else record_of(**made)


@primitive("ToyU16Eq", 1, [("a", U16), ("b", U16)], U16)
def ToyU16Eq(a: int, b: int) -> int:
    return int(a == b)


@primitive("ToyU16And", 1, [("a", U16), ("b", U16)], U16)
def ToyU16And(a: int, b: int) -> int:
    return a & b


@primitive("ToyU16Live", 1, [("live", U16), ("x", U16)], U16)
def ToyU16Live(live: int, x: int) -> int:
    """``x`` where ``live``, else every bit set."""
    return x if live else 0xFFFF


BITS = Array(16, BIT)
definition("ToyU16Eq", 2, lambda C, a, b: [NOT(or_reduce(C, [x ^ y for x, y in zip(a, b, strict=True)])),
                                           *const_bits(0, 15)], (("a", BITS), ("b", BITS)), BITS, word=ToyU16Eq)
definition("ToyU16And", 2, lambda C, a, b: [C.AND(x, y) for x, y in zip(a, b, strict=True)], (("a", BITS), ("b", BITS)),
           BITS, word=ToyU16And)
definition("ToyU16Live", 2, lambda C, live, x: mux(C, or_reduce(C, live), list(x), const_bits(0xFFFF, 16)),
           (("live", BITS), ("x", BITS)), BITS, word=ToyU16Live)
"""The toy acceptance's words on bits, which the Program's Boolean map reads."""


def _accept_signature(S: Any) -> Any:
    return ((("drafts", _port(S.K, 1)), ("target", _port(S.K + 1, 1))),
            RecordType(("verdict", _port(S.K, 1)), ("accepted", _port(1, 1)), ("appended", _port(S.K + 1, 1))))


@composite("ToyAccept", 1, ["K"], _accept_signature)
def ToyAccept(B: Any, S: Any, drafts: Any, target: Any) -> Any:
    """`spec.Accept` on the toy's tokens: draft ``p`` is accepted while it and every draft before it is its row's
    token; ``appended`` is each row's token up to the first rejection and the one after it, then every bit set."""
    live = B.call(const(16, 1))
    verdict, appended = [], [B.call(ToyU16Live, live, target[0][0])]
    for p in range(S.K):
        live = B.call(ToyU16And, live, B.call(ToyU16Eq, drafts[p][0], target[p][0]))
        verdict.append(live)
        appended.append(B.call(ToyU16Live, live, target[p + 1][0]))
    accepted = verdict[0]
    for v in verdict[1:]:
        accepted = B.call(U16Add, accepted, v)
    return record_of(verdict=array_of([array_of([v]) for v in verdict]), accepted=array_of([array_of([accepted])]),
                     appended=array_of([array_of([a]) for a in appended]))


@composite("ToyZero", 1, ["V"], lambda S: ((("logits", _port(1, S.V)),), _port(1, 1)))
def ToyZero(B: Any, S: Any, logits: Any) -> Any:
    """A selection that takes token 0 whatever the logits: every draft of a drafter that repeats it is accepted."""
    return array_of([array_of([B.call(const(16, 0))])])


# ---- the toy kernels: what each launch reads, as (argument, operand or parameter, rows of the port, width) ----------

Dims = Any   # (shape, model) -> (rows, width)


def _sig(symbol: str) -> Signature:
    return Signature(f"toy.{symbol}.default", Entry.DISPATCHER, writes=())


def _o(argument: str, name: str) -> Argument:
    return Argument(argument=argument, rows=Rows.PER_TOKEN, view=ViewRule.ROW_MAJOR, holds=Operand(name=name))


def _g(argument: str, name: str) -> Argument:
    """A collective's input: every rank's rows of the operand, which the argument holds whole."""
    return Argument(argument=argument, rows=Rows.WHOLE, view=ViewRule.ROW_MAJOR, holds=Operand(name=name))


def _p(argument: str, name: str) -> Argument:
    return Argument(argument=argument, rows=Rows.SHARED, view=ViewRule.CONTIGUOUS, holds=Parameter(name=name))


def _n(shape: Invocation) -> int:
    return tokens(shape)


def single_launch(symbol: str, inputs: Mapping[str, tuple[Argument, Dims]], outputs: Mapping[str, tuple[Argument, Dims]]) -> SingleLaunch:
    def statics(shape: Invocation, model: Model, configuration: Configuration) -> Mapping[str, Any]:
        return {"OP": symbol, "IN": tuple((p, *d(shape, model)) for p, (_, d) in inputs.items()),
                "OUT": tuple((p, *d(shape, model)) for p, (_, d) in outputs.items())}
    return SingleLaunch(signature=_sig(symbol), definition=Toy, statics=statics,
                  inputs={p: a for p, (a, _) in inputs.items()}, outputs={p: a for p, (a, _) in outputs.items()},
                  over=CallRows.TOKENS, per_row=False)


def rows_in(shape: Invocation, model: Model) -> tuple[int, int]:
    return _n(shape), shape.features[0]


def rows_out(shape: Invocation, model: Model) -> tuple[int, int]:
    return _n(shape), shape.features[1]


def norm_weight(shape: Invocation, model: Model) -> tuple[int, int]:
    return 1, model.hidden


def table(shape: Invocation, model: Model) -> tuple[int, int]:
    return model.vocab_rows, model.hidden


def matrix(shape: Invocation, model: Model) -> tuple[int, int]:
    return shape.features[1], shape.features[0]


def gathered(shape: Invocation, model: Model) -> tuple[int, int]:
    return model.world * _n(shape), shape.features[0]


@dataclass(frozen=True)
class ToyAttention:
    """Two launches over vLLM's paged KV cache: the new keys written into the layer's key cache at the slot mapping's
    slots, then the queries over every key of their request, read through the block table, a row a request in the
    spans' order. ``value`` also reads the value columns of qkv."""

    value: bool

    def launches(self, shape: Invocation, model: Model, configuration: Configuration) -> tuple[Launch, ...]:
        a = layer(model, shape.layer).attention
        width, n = a.kv_heads * a.head_dim, _n(shape)
        keys = sum(s.start + s.length for s in shape.spans)

        def cache(rows: Rows | tuple[Window, ...], slots: str) -> Argument:
            tables = tuple(range(len(rows))) if isinstance(rows, tuple) else ()
            return Argument(argument="key_cache", rows=rows, holds=Operand(name="kv"),
                       view=Paged(slots=slots, dim=1, start=0, stride=width, width=width, tables=tables))

        every = tuple(Window(start=(0, 0), size=(s.start + s.length, width), order=(0, 1), repeat=1) for s in shape.spans)
        write_in = {"k": _o("key", "k")} | ({"v": _o("value", "v")} if self.value else {})
        write = Call(definition=Toy, statics={"OP": "cache", "IN": tuple((p, n, width) for p in write_in),
                                              "OUT": (("kv", n, width),)},
                     inputs=write_in, outputs={"kv": cache(Rows.PER_TOKEN, "slot_mapping")}, rows=range(n), per_row=False)
        attend = Call(definition=Toy, statics={"OP": "attend", "IN": (("q", n, a.heads * a.head_dim), ("kv", keys, width)),
                                               "OUT": (("o", n, a.heads * a.head_dim),)},
                      inputs={"q": _o("query", "q"), "kv": cache(every, "block_table")}, outputs={"o": _o("output", "o")},
                      rows=range(n), per_row=False)
        return Launch(signature=_sig("cache"), calls=(write,)), Launch(signature=_sig("attend"), calls=(attend,))


def kernels(plain: bool) -> dict[tuple[str, str], Any]:
    """The toy model's kernels. ``plain``: the rope reads only its table's rows at the positions, and no kernel reads a
    column cut of qkv; else as vLLM would run it."""
    x = ("x", rows_in)
    rope_in: dict[str, tuple[Argument, Dims]] = {"table": (_o("cos_sin_cache", "rope"), lambda s, m: (_n(s), m.rope.dim))}
    if not plain:
        rope_in = {"q": (_o("query", "q"), rows_in), "k": (_o("key", "k"), rows_out), **rope_in}
    out = {
        ("embedding", "bfloat16"): single_launch("embedding", {"tok": (_o("input_ids", "tokens"), lambda s, m: (_n(s), 1)),
                                                        "table": (_p("weight", "weight"), table)},
                                          {"y": (_o("out", "y"), rows_out)}),
        ("rmsnorm", "bfloat16"): single_launch("rms_norm", {"x": (_o("input", x[0]), rows_in),
                                                     "w": (_p("weight", "weight"), norm_weight)},
                                        {"y": (_o("result", "y"), rows_out)}),
        ("add_rmsnorm", "bfloat16"): single_launch("add_rms_norm", {"x": (_o("input", "x"), rows_in),
                                                             "residual": (_o("residual", "residual"), rows_in),
                                                             "w": (_p("weight", "weight"), norm_weight)},
                                            {"y": (_o("result", "y"), rows_out),
                                             "res": (_o("residual_out", "residual"), rows_out)}),
        ("linear", "bfloat16"): single_launch("linear", {"x": (_o("input", "x"), rows_in), "w": (_p("weight", "weight"), matrix)},
                                       {"y": (_o("result", "y"), rows_out)}),
        ("logits", "bfloat16"): single_launch("logits", {"x": (_o("input", "x"), rows_in), "w": (_p("weight", "weight"), table)},
                                       {"y": (_o("result", "y"), lambda s, m: (_n(s), m.vocab_rows))}),
        ("activation", "silu_and_mul"): single_launch("silu_and_mul", {"x": (_o("input", "x"), rows_in)},
                                           {"y": (_o("result", "y"), rows_out)}),
        ("rope", "bfloat16"): single_launch("rope", rope_in, {"q": (_o("query_out", "q"), rows_in),
                                                       "k": (_o("key_out", "k"), rows_out)}),
        ("attention", "bf16"): ToyAttention(value=not plain),
        ("sample", "greedy"): GREEDY,
        ("rows", "bfloat16"): Gather(),
        ("all_reduce", "bfloat16"): single_launch("all_reduce", {"x": (_g("input", "x"), gathered)},
                                           {"y": (_o("result", "y"), rows_out)}),
        ("all_reduce_rmsnorm", "bfloat16"): single_launch("all_reduce_rms_norm", {
            "x": (_g("input", "x"), gathered), "residual": (_o("residual", "residual"), rows_in),
            "w": (_p("weight", "weight"), norm_weight)},
            {"y": (_o("result", "y"), rows_out), "res": (_o("residual_out", "residual"), rows_out)}),
        ("all_gather", "bfloat16"): single_launch("all_gather", {"x": (_g("input", "x"), gathered)},
                                           {"y": (_o("result", "y"), rows_out)}),
    }
    return out


SELECT = Stage(definition=Toy, statics=lambda n, m: {"OP": "select", "IN": (("logits", n, m.vocab),),
                                                     "OUT": (("token", n, 1),)})
"""The toy's token of a logits row: its first word, which `Machine` takes for the row's argmax."""
ACCEPT = Stage(definition=ToyAccept, statics=lambda k, m: {"K": k})
GREEDY = GumbelSample(select=SELECT, bits=None)
VERIFY = Verify(select=SELECT, accept=ACCEPT, bits=None)
"""The toy's samplers: V2's launches, with the toy's selection and acceptance; the toy's words are its tokens."""
ZERO = Stage(definition=ToyZero, statics=lambda n, m: {"V": m.vocab})
DEAD = 0xBEEF
"""What a slot of ``sampled`` the rejection sampler leaves unwritten holds in `Machine`."""


def v2_launches(op: str, rows: int, requests: int, vocab: int, padded: int, drafts: int
                ) -> list[tuple[str, Entry, dict[str, Any], int | None, tuple[int, ...]]]:
    """What vLLM V2 launches for ``op`` over ``rows`` logits rows of ``requests`` all-greedy requests, ``drafts`` the
    configuration's (`Sampler.__call__` and `gumbel_sample`; `RejectionSampler.__call__` and `rejection_sample`), as
    the observer reports each: symbol, entry, constants, warps and grid."""
    gpu, rs = "vllm.v1.worker.gpu.", "vllm.v1.worker.gpu.spec_decode.rejection_sampler_utils."
    index: list[tuple[str, Entry, dict[str, Any], int | None, tuple[int, ...]]] = [
        ("aten.index.Tensor", Entry.DISPATCHER, {}, None, ())] * 2
    counts = (gpu + "input_batch._get_num_sampled_and_rejected_kernel", Entry.TRITON, {}, 4, (requests,))
    if op == "sample":
        g = -(-vocab // 1024)
        return [*index, (gpu + "sample.gumbel._gumbel_sample_kernel", Entry.TRITON, {
                    "local_argmax_stride": g, "local_max_stride": g, "logits_cache_stride_0": 0,
                    "logits_cache_stride_1": 0, "logits_stride": padded, "vocab_size": vocab, "BLOCK_SIZE": 1024,
                    "IS_DRAFTING": False, "APPLY_TEMPERATURE": False, "USE_FP64": False, "PER_TOKEN_COL": False},
                 4, (rows, g)),
                ("aten.argmax.default", Entry.DISPATCHER, {"dim": -1, "keepdim": True}, None, ()),
                ("aten.gather.default", Entry.DISPATCHER, {"dim": -1}, None, ()), counts]
    b, r = -(-vocab // 8192), -(-vocab // 1024)
    p2b, p2r = 1 << (b - 1).bit_length(), 1 << (r - 1).bit_length()
    no = {"draft_logits_stride_0": 0, "draft_logits_stride_1": 0}
    return [*index, ("aten.sub.Tensor", Entry.DISPATCHER, {"other": 0}, None, ()),
            (rs + "_compute_local_logits_stats_kernel", Entry.TRITON, {
                "target_local_argmax_stride": b, "target_local_max_stride": b, "target_local_sumexp_stride": b,
                "draft_local_max_stride": b, "draft_local_sumexp_stride": b, "target_logits_stride": padded, **no,
                "vocab_size": vocab, "num_speculative_steps": drafts, "BLOCK_SIZE": 8192, "HAS_DRAFT_LOGITS": False},
             4, (rows, b)),
            (rs + "_rejection_kernel", Entry.TRITON, {
                "sampled_stride": drafts + 1, "target_logits_stride": padded, "target_local_argmax_stride": b,
                "target_local_max_stride": b, "target_local_sumexp_stride": b, **no, "draft_local_max_stride": b,
                "draft_local_sumexp_stride": b, "local_residual_mass_stride": 0, "vocab_num_blocks": b,
                "PADDED_VOCAB_NUM_BLOCKS": p2b, "HAS_DRAFT_LOGITS": False, "SYNTHETIC_MODE": False,
                "USE_BLOCK_VERIFICATION": False}, 1, (requests,)),
            (rs + "_resample_kernel", Entry.TRITON, {
                "resampled_local_argmax_stride": r, "resampled_local_max_stride": r, "target_logits_stride": padded,
                **no, "vocab_size": vocab, "BLOCK_SIZE": 1024, "HAS_DRAFT_LOGITS": False, "USE_FP64": False,
                "USE_BLOCK_VERIFICATION": False}, 4, (requests, r)),
            (rs + "_insert_resampled_kernel", Entry.TRITON, {
                "sampled_stride": drafts + 1, "resampled_local_argmax_stride": r, "resampled_local_max_stride": r,
                "resample_num_blocks": r, "PADDED_RESAMPLE_NUM_BLOCKS": p2r}, 4, (requests,)),
            counts]


# ---- the toy configuration ------------------------------------------------------------------------------------------

def config_json(world: int) -> bytes:
    return json.dumps({
        "model_type": "llama", "architectures": ["LlamaForCausalLM"], "hidden_size": 48, "head_dim": 16, "num_hidden_layers": 1,
        "num_attention_heads": 3, "num_key_value_heads": 3, "intermediate_size": 48, "vocab_size": 192,
        "rms_norm_eps": 1e-5, "rope_theta": 10000.0, "max_position_embeddings": 8, "tie_word_embeddings": True,
        "dtype": "bfloat16", "hidden_act": "silu"}, sort_keys=True).encode()


BLOCKS = 4
ENGINE = {"async_scheduling": False, "max_num_seqs": 4, "max_num_batched_tokens": 64, "max_num_scheduled_tokens": 64,
          "max_model_len": 64, "num_gpu_blocks_override": BLOCKS, "block_size": 16, "enable_prefix_caching": False, "cudagraph_metrics": True,
          "compilation_config": {"mode": "NONE", "cudagraph_mode": "NONE"}}


def configuration(tmp_path: Path, world: int) -> tuple[Configuration, Path]:
    """The toy configuration and its checkpoint's directory, from a supported.toml and a card's data sheet of its own."""
    cards, checkpoint = tmp_path / "cards", tmp_path / "checkpoint"
    cards.mkdir(parents=True)
    checkpoint.mkdir()
    (cards / "toy.toml").write_text(f'kind = "gpu"\nsku = "toy"\narch = "{ARCH}"\n'
                                    'driver = [{ value = "Toy GPU", source = "the test" }]\n[sm.count]\nvalue = 4\n'
                                    '[store.dram]\nvalue = 1073741824\n')
    (checkpoint / "config.json").write_bytes(config_json(world))
    engine = ", ".join(f"{k} = {json.dumps(v) if not isinstance(v, dict) else _inline(v)}" for k, v in ENGINE.items())
    (tmp_path / "supported.toml").write_text(
        f'[toy]\ncard = "toy"\nmode = "default"\nworld = {world}\nkv_cache_dtype = "bf16"\ndrafting = "none"\n'
        f'capture_sizes = []\nengine = {{ {engine} }}\nenvironment = {{}}\n'
        f'[toy.checkpoint]\nrepo = "toy/llama"\nrevision = "{BUILD}"\n'
        f'config_sha512 = "{hashlib.sha512(config_json(world)).hexdigest()}"\n'
        f'[toy.build]\nvllm = "{BUILD}"\nlibraries = {{}}\nextensions = {{}}\n')
    return read("toy", tmp_path / "supported.toml", cards), checkpoint


def _inline(v: Mapping[str, Any]) -> str:
    return "{ " + ", ".join(f"{k} = {json.dumps(x)}" for k, x in v.items()) + " }"


class ToyApi(V2Runner):
    """The simulated vLLM is vLLM's V2 runner at the toy build, on the toy card."""

    def commit(self) -> str:
        return BUILD[:9]

    def device(self, worker: Any) -> Device:
        return Device(name="Toy GPU", capability=(0, 0), sms=4)


API = ToyApi()


def wire(value: Any, kept: Any = None) -> Any:
    """``value`` as a worker in another process gets it: vLLM's multiprocess executor, which serves more than one rank,
    pickles a call's arguments to each worker and each worker's return. ``kept`` crosses as itself: a toy API that
    holds the engine, where vLLM's holds nothing."""
    out = io.BytesIO()
    p = pickle.Pickler(out, protocol=pickle.HIGHEST_PROTOCOL)
    p.persistent_id = lambda x: "kept" if kept is not None and x is kept else None  # type: ignore[method-assign]
    p.dump(value)
    u = pickle.Unpickler(io.BytesIO(out.getvalue()))
    u.persistent_load = lambda pid: kept  # type: ignore[method-assign]
    return u.load()


def extensions(plain: bool, grids: Mapping[tuple[str, str], tuple[int, ...]] = {}) -> Extensions:
    """The package's registries with the toy card's kernels and the toy build's API; ``grids``: the signatures of
    these kernels name these grids, which no launch of the simulated vLLM shows."""
    ks = {op: replace(k, signature=replace(k.signature, grid=grids[op])) if op in grids else k
          for op, k in kernels(plain).items()}
    return DEFAULT.with_(choices=tuple(D.Choice(architecture=ARCH, mode=D.DEFAULT, ops=((op, f),), kernel=k,
                                                evidence=()) for (op, f), k in ks.items()),
                         builds={BUILD: API})


IDLE = NS(trace_of=lambda scheduler: None, adopt=lambda core: None, handed_out=lambda pool, blocks: None,
          due=lambda core: False, boundary=lambda: None)


# ---- the simulated vLLM ---------------------------------------------------------------------------------------------

def weights(region: str, leaves: int) -> np.ndarray:
    seed = int.from_bytes(hashlib.sha512(region.encode()).digest()[:4], "little")
    return np.random.default_rng(seed).integers(0, 1 << 16, leaves, dtype=np.uint16)


def u16(words: Sequence[int], bits: int) -> np.ndarray:
    return np.frombuffer(b"".join(int(w).to_bytes(bits // 8, "little") for w in words), "<u2")


class Machine:
    """The ranks' memory, each allocation 16-bit words, and the planned launches run on it. Each rank's KV buffer is the
    one the recorder copies out, laid out as vLLM's: block-major, a block each layer's ``[H, N, 2D]``, and a layer's key
    cache the ``[B, N, H, D]`` view of ``kv_cache.transpose(1, 2).split(D, -1)[0]``."""

    def __init__(self, models: Sequence[Model], regions: Mapping[str, np.ndarray], prompts: Mapping[int, Sequence[int]],
                 kv: Sequence[torch.Tensor], drafts: int = 0) -> None:
        self.world, self.models, self.regions, self.prompts = len(models), models, regions, prompts
        self.drafts = drafts
        self.memory: dict[int, np.ndarray] = {}
        self.outputs: dict[CallId, dict[str, Storage]] = {}
        self.observed: list[list[Observed]] = []
        self.moments: list[dict[Moment, np.ndarray]] = []
        self.keys: list[dict[int | None, Storage]] = []
        for rank, model in enumerate(models):
            a, layers = model.layers[0].attention, len(model.layers)
            h, d, blocks = a.kv_heads, a.head_dim, kv[rank].shape[0]
            k = len(self.memory)
            self.memory[k] = kv[rank].numpy().view(np.uint16).reshape(-1)
            n = self.memory[k].size // (blocks * layers * h * 2 * d)
            self.keys.append({at: Storage(allocation=k, offset=at * h * n * 2 * d, shape=(blocks, n, h, d),
                                          strides=(layers * h * n * 2 * d, 2 * d, n * 2 * d, 1), dtype="uint16")
                              for at in range(layers)})

    def tensor(self, value: np.ndarray) -> Storage:
        k = len(self.memory)
        value = np.array(value, dtype=np.uint16, ndmin=2)
        self.memory[k] = value.reshape(-1).copy()
        return Storage(allocation=k, offset=0, shape=value.shape, strides=(value.shape[1], 1), dtype="uint16")

    def view(self, s: Storage) -> np.ndarray:
        words = self.memory[s.allocation][s.offset:]
        return np.lib.stride_tricks.as_strided(words, s.shape, tuple(2 * t for t in s.strides))

    def run(self, plan: StepPlan, rows: Sequence[tuple[int, int]], tables: Sequence[Sequence[int]]) -> None:
        """Every rank's launches, launch by launch across the ranks, observed and every moment kept; ``rows`` each
        launch row's request and position, ``tables`` each span's blocks."""
        self.observed = [[] for _ in range(self.world)]
        self.moments = [{} for _ in range(self.world)]
        self.at = [0] * self.world
        self.rows, self.tables = rows, tables
        for k in range(len(plan.launches[0])):
            for rank in range(self.world):
                planned = plan.launches[rank][k]
                if planned.operation not in ("sample", "accept"):
                    self.launch(plan, rank, k)
                elif k == 0 or plan.launches[rank][k - 1].operation != planned.operation:
                    self.v2(plan, rank, k)

    def observe(self, rank: int, launch: tuple[str, Entry, Mapping[str, Any], int | None, tuple[int, ...]],
                args: Mapping[str, Storage], run: Callable[[], None] = lambda: None) -> None:
        """One launch the rank makes: ``args`` as it begins, ``run``, then as it ends."""
        k = self.at[rank]
        self.moments[rank].update({(k, a, False): self.view(s).copy() for a, s in args.items()})
        run()
        self.moments[rank].update({(k, a, True): self.view(s).copy() for a, s in args.items()})
        symbol, entry, constants, warps, grid = launch
        self.observed[rank].append(Observed(symbol=symbol, entry=entry, constants=dict(constants), warps=warps,
                                            grid=grid, arguments=dict(args)))
        self.at[rank] += 1

    def vector(self, value: Sequence[int]) -> Storage:
        k = len(self.memory)
        self.memory[k] = np.asarray(value, dtype=np.uint16).copy()
        return Storage(allocation=k, offset=0, shape=(len(value),), strides=(1,), dtype="uint16")

    def v2(self, plan: StepPlan, rank: int, k0: int) -> None:
        """V2's sampler or rejection sampler, whatever the plan names, at the run of launches of one operation from
        ``k0``: the token of a row is its selection's Definition applied to its logits (a call over every row: their
        first word); a request's drafts are accepted while each is its row's
        token; every planned output of the operation's tokens is set to the tokens at its rows."""
        launches = plan.launches[rank]
        op = launches[k0].operation
        group = list(range(k0, next((k for k in range(k0, len(launches)) if launches[k].operation != op), len(launches))))
        calls = [(k, c, call) for k in group for c, call in enumerate(launches[k].launch.calls)]
        model = self.models[rank]

        def reading(name: str) -> list[tuple[int, int, Call, str, Argument]]:
            return [(k, c, call, port, place) for k, c, call in calls for port, place in call.inputs.items()
                    if isinstance(place, Argument) and isinstance(place.holds, Operand) and place.holds.name == name]

        selects = reading("logits")
        pieces = tuple(x for k, c, _, port, _ in selects for x in launches[k].sources[c][port])
        rows = sum(len(call.rows or ()) for _, _, call, _, _ in selects)
        logits = self.argument(plan, rank, selects[0][4], pieces, (rows, model.vocab))
        select = bind(selects[0][2].definition, **selects[0][2].statics)
        token = [int(evaluate(select, [int(w) for w in row])[0]) if selects[0][2].per_row else int(row[0])
                 for row in self.view(logits)]
        spans = [call.rows or range(0) for _, _, call, _, _ in selects] if op == "accept" else \
            [range(i, i + 1) for i in range(rows)]
        drafts = self.drafts
        spec = iter(v2_launches(op, rows, len(spans), model.vocab, model.vocab_rows * model.world, drafts))
        zero = self.vector([0] * len(spans))
        self.observe(rank, next(spec), {"return": self.vector([0] * rows)})
        if op == "sample":
            tokens = self.tensor(np.asarray(token, np.uint16).reshape(-1, 1))
            self.observe(rank, next(spec), {"return": self.vector([0] * rows)})
            self.observe(rank, next(spec), {"logits_ptr": logits, "local_argmax_ptr": self.vector([0] * rows),
                                            "local_max_ptr": self.vector([0] * rows)})
            self.observe(rank, next(spec), {"self": self.vector([0] * rows), "return": self.vector([0] * rows)})
            self.observe(rank, next(spec), {"self": self.vector([0] * rows), "return": tokens})
            self.observe(rank, next(spec), {"num_sampled_ptr": self.vector([1] * rows), "num_rejected_ptr": zero})
        else:
            drafted = [0] * rows
            for k, c, call, port, _ in reading("drafts"):
                words = np.concatenate([self.value(x, 1) for x in launches[k].sources[c][port]]).ravel()
                for i, w in zip(call.rows or (), words, strict=True):
                    drafted[i] = int(w)
            accepted = []
            for span in spans:
                a = 0
                while a < len(span) - 1 and drafted[span.start + a + 1] == token[span.start + a]:
                    a += 1
                accepted.append(a)
            d = self.vector(drafted)
            sampled = self.tensor(np.full((len(spans), drafts + 1), DEAD, np.uint16))
            num = self.vector([0] * len(spans))

            def reject() -> None:
                for r, span in enumerate(spans):
                    for i in range(min(accepted[r] + 1, len(span) - 1)):
                        self.view(sampled)[r, i] = token[span.start + i]
                    self.view(num)[r] = accepted[r]

            def insert() -> None:
                for r, span in enumerate(spans):
                    if accepted[r] == len(span) - 1:
                        self.view(sampled)[r, accepted[r]] = token[span.stop - 1]
                    self.view(num)[r] = accepted[r] + 1

            self.observe(rank, next(spec), {"return": self.vector([0] * rows)})
            self.observe(rank, next(spec), {"self": zero, "return": self.vector([0] * (len(spans) + 1))})
            self.observe(rank, next(spec), {"target_logits_ptr": logits, "target_local_argmax_ptr": self.vector([0] * rows),
                                            "target_local_max_ptr": self.vector([0] * rows)})
            self.observe(rank, next(spec), {"sampled_ptr": sampled, "rejected_steps_ptr": num, "draft_sampled_ptr": d,
                                            "target_logits_ptr": logits, "target_rejected_logsumexp_ptr": zero,
                                            "draft_rejected_logsumexp_ptr": zero}, reject)
            self.observe(rank, next(spec), {"resampled_local_argmax_ptr": zero, "resampled_local_max_ptr": zero})
            self.observe(rank, next(spec), {"sampled_ptr": sampled, "num_sampled_ptr": num}, insert)
            self.observe(rank, next(spec), {"num_sampled_ptr": num, "num_rejected_ptr": zero})
        for k, c, call in calls:
            for port, place in call.outputs.items():
                if place.holds == Operand(name="tokens"):
                    taken = [token[i] for i in call.rows or ()]
                    self.outputs.setdefault(CallId(step=plan.step, rank=rank, launch=k, call=c), {})[port] = \
                        self.tensor(np.asarray(taken, np.uint16).reshape(-1, 1))

    def launch(self, plan: StepPlan, rank: int, k: int) -> None:
        planned = plan.launches[rank][k]
        args: dict[str, Storage] = {}
        inputs: list[list[int]] = []
        for c, call in enumerate(planned.launch.calls):
            fn = bind(call.definition, **call.statics)
            dims = {p: (r, w) for p, r, w in call.statics["IN"]}
            flat: list[int] = []
            for port, _ in fn.signature()[0]:
                place, pieces = call.inputs[port], planned.sources[c][port]
                if isinstance(place, ZeroPad):
                    flat += [0] * math.prod(dims[port])
                elif isinstance(place, (Wired, Advice)):
                    got = [int(w) for p in pieces if isinstance(p, Output) for w in
                           self.view(self.outputs[p.call][p.port]).ravel()]
                    choice = place if isinstance(place, Advice) else place.rest
                    flat += got + [0 if choice is None else choice.leaf] * (math.prod(dims[port]) - len(got))
                elif isinstance(place.view, Paged):
                    args[place.argument] = s = self.keys[rank][planned.layer]
                    args["block_table"] = self.tensor(np.asarray(self.tables, np.uint16))
                    n = s.shape[1]
                    keys = [self.view(s)[self.tables[i][p // n], p % n].ravel()
                            for i, w in enumerate(place.rows) for p in range(w.size[0])]  # type: ignore[union-attr]
                    flat += [int(x) for row in keys for x in row]
                else:
                    args[place.argument] = s = self.argument(plan, rank, place, pieces, dims[port])
                    flat += [int(w) for w in self.view(s).ravel()]
            inputs.append(flat)
        for copy in planned.launch.copies:
            n = copy.rows if isinstance(copy, Copied) else len(self.rows)
            args[copy.source] = self.tensor(np.arange(n, dtype=np.uint16).reshape(n, 1))
            args[copy.into] = self.tensor(np.arange(n, dtype=np.uint16).reshape(n, 1))
            if isinstance(copy, Indexed):
                args[copy.index] = self.vector(range(n))
        for written in planned.launch.signature.writes:
            args.setdefault(written, self.tensor(np.zeros(len(self.tables), np.uint16)))
        index = self.at[rank]
        start = {(index, a, False): self.view(s).copy() for a, s in args.items()}
        for c, call in enumerate(planned.launch.calls):
            words = np.asarray(evaluate(bind(call.definition, **call.statics), *self.split(call, inputs[c])), np.uint16)
            at = 0
            for (port, rows, width), place in zip(call.statics["OUT"], call.outputs.values(), strict=True):
                value = words[at:at + rows * width].reshape(rows, width)
                at += rows * width
                if isinstance(place.view, Paged):
                    s = args[place.argument] = self.keys[rank][planned.layer]
                    n = s.shape[1]
                    slots = [self.tables[span][p // n] * n + p % n for span, p in self.spans(call.rows, n)]
                    args["slot_mapping"] = self.tensor(np.asarray(slots, np.uint16))
                    for row, slot in zip(value, slots, strict=True):
                        self.view(s)[slot // n, slot % n] = row.reshape(self.view(s).shape[2:])
                    start[index, "slot_mapping", False] = self.view(args["slot_mapping"]).copy()
                    dense = self.tensor(value)
                else:
                    dense = args[place.argument] = self.tensor(value)
                self.outputs.setdefault(CallId(step=plan.step, rank=rank, launch=k, call=c), {})[port] = dense
        sig = planned.launch.signature
        self.observed[rank].append(Observed(symbol=sig.symbol, entry=sig.entry, constants=sig.constants,
                                            warps=sig.warps, grid=sig.grid, arguments=dict(args)))
        self.moments[rank].update(start)
        self.moments[rank].update({(index, a, True): self.view(s).copy() for a, s in args.items()})
        self.at[rank] += 1

    def spans(self, rows: range | None, n: int) -> list[tuple[int, int]]:
        """Each launch row's span index and position."""
        order = list(dict.fromkeys(r for r, _ in self.rows))
        return [(order.index(self.rows[t][0]), self.rows[t][1]) for t in (rows or range(len(self.rows)))]

    def split(self, call: Call, flat: list[int]) -> list[list[int]]:
        out, at = [], 0
        for _, rows, width in call.statics["IN"]:
            out.append(flat[at:at + rows * width])
            at += rows * width
        return out

    def argument(self, plan: StepPlan, rank: int, place: Argument, pieces: tuple[Any, ...], dims: tuple[int, int]) -> Storage:
        """The tensor a port reads: the registered region, the one local output it names whole, or a new tensor its
        pieces are copied or written into."""
        if isinstance(place.holds, Parameter):
            (piece,) = pieces
            return self.tensor(self.regions[piece.region].reshape(dims))
        local = [p for p in pieces if isinstance(p, Output) and (p.call.step, p.call.rank) == (plan.step, rank)]
        if len(pieces) == 1 and local and local[0].rows is None and local[0].columns is None:
            return self.outputs[local[0].call][local[0].port]
        if len(pieces) == 1 and local and local[0].columns is not None:
            return self.columns(local[0])
        values = [self.value(p, dims[1]) for p in pieces]
        s = self.tensor(np.concatenate(values).reshape(dims))
        row = 0
        for piece, value in zip(pieces, values, strict=True):
            if piece in local and piece.columns is None:
                src = self.outputs[piece.call][piece.port]
                if piece.rows is not None:
                    src = replace(src, offset=src.offset + piece.rows.start * src.strides[0],
                                  shape=(piece.rows.stop - piece.rows.start, src.shape[1]))
                dst = replace(s, offset=row * dims[1], shape=(len(value), dims[1]))
                self.observed[rank].append(Observed(symbol="aten.copy_.default", entry=Entry.DISPATCHER, constants={},
                                                    warps=None, grid=(), arguments={"self": dst, "src": src}))
            row += len(value)
        return s

    def columns(self, piece: Output) -> Storage:
        """A column cut of an output's rows, as a view of it: how a split of vLLM's fused tensor reaches a kernel."""
        src, cut = self.outputs[piece.call][piece.port], piece.columns
        assert cut is not None
        first, n = (piece.rows.start, piece.rows.stop - piece.rows.start) if piece.rows else (0, src.shape[0])
        shape, strides = ((n, cut.width), (src.strides[0], 1)) if cut.count == 1 else \
            ((n, cut.count, cut.width), (src.strides[0], cut.stride, 1))
        return replace(src, offset=src.offset + first * src.strides[0] + cut.offset, shape=shape, strides=strides)

    def value(self, piece: Any, width: int) -> np.ndarray:
        if isinstance(piece, Output):
            v = self.view(self.outputs[piece.call][piece.port])
            if piece.rows is not None:
                v = v[piece.rows.start:piece.rows.stop]
            if piece.columns is not None:
                c = piece.columns
                v = np.concatenate([v[:, c.offset + i * c.stride:c.offset + i * c.stride + c.width]
                                    for i in range(c.count)], axis=1)
            return v.reshape(-1, width)
        if isinstance(piece, Weights):
            v = self.regions[piece.region].reshape(-1, width)
            return v if piece.rows is None else v[piece.rows.start:piece.rows.stop]
        if isinstance(piece, Tokens):
            return np.asarray(self.prompts[piece.request][piece.rows.start:piece.rows.stop], np.uint16).reshape(-1, width)
        if isinstance(piece, Constant):
            return u16(piece.words, piece.bits).reshape(-1, width)
        assert isinstance(piece, Advised)
        return np.zeros((piece.rows, width), np.uint16)


@dataclass
class Request:
    """vLLM's request as its scheduler and the recorder see it."""

    request_id: str
    all_token_ids: list[int]
    prompt: int
    max_tokens: int
    sampling_params: Any
    cache_salt: str | None = None
    num_computed_tokens: int = 0
    status: Any = field(default_factory=lambda: NS(name="WAITING"))

    @property
    def num_output_tokens(self) -> int:
        return len(self.all_token_ids) - self.prompt

    def get_finished_reason(self) -> int:
        return 1


class Waiting(list[Any]):
    def remove_requests(self, requests: Collection[Any]) -> None:
        for r in list(requests):
            self.remove(r)

    def add_request(self, request: Any) -> None:
        self.append(request)


class Vllm:
    """The simulated vLLM: a scheduler that runs every open request's remaining prompt or next token each step, in
    arrival order, and a model runner that executes the step's planned launches on `Machine`. ``serving``: an engine
    core that the recorder hooks."""

    def __init__(self, c: Configuration, x: Extensions, recorder: Any = IDLE) -> None:
        self.c, self.dispatch = c, x.resolve(c, config_json(c.world))
        models = self.dispatch.models
        self.regions = {r.name: weights(r.name, r.leaves) for r in self.dispatch.registered}
        self.prompts: dict[int, list[int]] = {}
        a, block = models[0].layers[0].attention, ENGINE["block_size"]
        self.kv = [torch.zeros((BLOCKS, len(models[0].layers) * a.kv_heads * block * 2 * a.head_dim * 2), dtype=torch.uint8)
                   for _ in range(c.world)]
        self.free = list(range(1, BLOCKS))
        self.blocks: dict[str, list[int]] = {}
        self.machine = Machine(models, self.regions, self.prompts, self.kv,
                               c.drafting.tokens if c.drafting is not None else 0)
        self.requests: dict[str, Request] = {}
        self.number: dict[str, int] = {}
        self.waiting, self.running = Waiting(), []
        self.carry: Carry = EMPTY
        self.step_number = 0
        self.recorder = recorder
        self.batch_queue = None
        self.vllm_config = NS(
            speculative_config=None, model_config=NS(dtype="torch.bfloat16", max_model_len=ENGINE["max_model_len"]),
            compilation_config=NS(cudagraph_mode=NS(name="NONE"), mode=NS(name="NONE"), cudagraph_capture_sizes=[]),
            scheduler_config=NS(async_scheduling=ENGINE["async_scheduling"], max_num_seqs=ENGINE["max_num_seqs"],
                                max_num_batched_tokens=ENGINE["max_num_batched_tokens"],
                                max_num_scheduled_tokens=ENGINE["max_num_scheduled_tokens"], policy="fcfs"),
            cache_config=NS(block_size=ENGINE["block_size"], enable_prefix_caching=ENGINE["enable_prefix_caching"],
                            num_gpu_blocks_override=BLOCKS, cache_dtype="auto"),
            observability_config=NS(cudagraph_metrics=True), parallel_config=NS(data_parallel_size=1))
        self.pool = _pool(BLOCKS)
        self.scheduler = NS(requests=self.requests, waiting=self.waiting, running=self.running, skipped_waiting=[],
                            scheduler_config=self.vllm_config.scheduler_config, connector=None,
                            kv_cache_manager=NS(block_pool=self.pool), reset_preempted_req_ids=set(),
                            _preempt_request=self._preempt)
        wraps = API.wrappers(recorder)
        self._add = wraps["scheduler-add-request"](lambda s, r: self._queue(r))
        self._schedule = wraps["scheduler-schedule"](lambda s: self._plan_schedule())
        self._update = wraps["scheduler-update-from-output"](lambda s, out, runner: self._outputs(out, runner))
        self._step = wraps["engine-core-step"](lambda core: self._run())
        self._core_add = wraps["engine-core-add-request"](lambda core, r: self._add(self.scheduler, r))

    def collective_rpc(self, fn: Any, args: tuple[Any, ...] = ()) -> list[Any]:
        workers = [NS(rank=r, device=r, model_runner=NS(kv_caches=[self.kv[r]], kv_cache_config=NS(num_blocks=BLOCKS)))
                   for r in range(self.c.world)]
        if self.c.world == 1:
            return [fn(w, *args) for w in workers]
        return [wire(fn(w, *wire(args))) for w in workers]

    def _preempt(self, request: Request, now: float) -> None:
        request.status, request.num_computed_tokens = NS(name="PREEMPTED"), 0
        self.free += self.blocks.pop(request.request_id, [])
        self.waiting.insert(0, request)

    def add(self, rid: str, prompt: list[int], max_tokens: int, *, cache_salt: str | None = None) -> None:
        r = Request(request_id=rid, all_token_ids=list(prompt), prompt=len(prompt), max_tokens=max_tokens,
                    cache_salt=cache_salt,
                    sampling_params=NS(temperature=0.0, seed=None, top_k=0, top_p=1.0, min_p=0.0, **UNRECORDED))
        self._core_add(self, r)

    def _queue(self, r: Request) -> None:
        self.number[r.request_id] = len(self.number)
        self.prompts[self.number[r.request_id]] = list(r.all_token_ids)
        self.requests[r.request_id] = r
        self.waiting.append(r)

    def step(self) -> None:
        self._step(self)

    def _run(self) -> None:
        out = self._schedule(self.scheduler)
        if out.total_num_scheduled_tokens:
            self._update(self.scheduler, out, self._model(out))

    def _plan_schedule(self) -> Any:
        self.running.extend(self.waiting)
        self.waiting.clear()
        for r in self.running:
            r.status = NS(name="RUNNING")
        scheduled = {r.request_id: len(r.all_token_ids) - r.num_computed_tokens for r in self.running}
        new = [NS(req_id=r.request_id, num_computed_tokens=r.num_computed_tokens) for r in self.running
               if r.num_computed_tokens == 0]
        cached = [r for r in self.running if r.num_computed_tokens]
        return NS(num_scheduled_tokens=scheduled, total_num_scheduled_tokens=sum(scheduled.values()),
                  scheduled_new_reqs=new, scheduled_cached_reqs=NS(
                      req_ids=[r.request_id for r in cached], num_computed_tokens=[r.num_computed_tokens for r in cached],
                      resumed_req_ids=set()),
                  preempted_req_ids=None, scheduled_spec_decode_tokens={})

    def own_step(self, out: Any) -> tuple[Step, dict[int, Arrive]]:
        spans = tuple(Span(request=self.number[r], start=self.requests[r].num_computed_tokens, length=n)
                      for r, n in out.num_scheduled_tokens.items())
        open_ = {self.number[r]: Arrive(request=self.number[r], before_step=0, prompt_tokens=self.requests[r].prompt,
                                        sampling=Sampling.GREEDY, seed=None) for r in out.num_scheduled_tokens}
        n = sum(s.length for s in spans)
        return Step(step=self.step_number, spans=spans, cached={}, preempted=(), launch_tokens=n, accepted={}), open_

    def _model(self, out: Any) -> Any:
        step, open_ = self.own_step(out)
        plan, self.carry = plan_step(self.dispatch, open_, step, 0, self.carry)
        n = ENGINE["block_size"]
        for rid, k in out.num_scheduled_tokens.items():
            held = self.blocks.setdefault(rid, [])
            while len(held) * n < self.requests[rid].num_computed_tokens + k:
                held.append(self.free.pop(0))
        rows = [(s.request, s.start + i) for s in step.spans for i in range(s.length)]
        self.machine.run(plan, rows, [self.blocks[r] for r in out.num_scheduled_tokens])
        sampled = {}
        for r in out.num_scheduled_tokens:
            (piece,) = plan.emits[self.number[r]]
            s = self.machine.outputs[piece.call][piece.port]
            sampled[r] = [int(self.machine.view(s)[piece.rows.start if piece.rows else 0, 0])]
        self.last_plan = plan
        self.step_number += 1
        return NS(req_ids=list(out.num_scheduled_tokens), sampled_token_ids=[sampled[r] for r in out.num_scheduled_tokens],
                  cudagraph_stats=NS(num_padded_tokens=step.launch_tokens, runtime_mode="CUDAGraphMode.NONE"),
                  sampled=sampled)

    def _outputs(self, out: Any, runner: Any) -> Any:
        outputs = []
        for rid, n in out.num_scheduled_tokens.items():
            r = self.requests[rid]
            r.num_computed_tokens += n
            r.all_token_ids += runner.sampled[rid]
            done = r.num_output_tokens >= r.max_tokens
            outputs.append(NS(request_id=rid, new_token_ids=runner.sampled[rid], finish_reason=1 if done else None))
            if done:
                self.running.remove(r)
                del self.requests[rid]
                self.free += self.blocks.pop(rid)
        return {0: NS(outputs=outputs)}


def _pool(blocks: int) -> Any:
    """vLLM's block pool with no block held or cached."""
    all_ = [NS(block_id=b, ref_cnt=0, is_null=b == 0, _block_hash=None) for b in range(blocks)]
    head, tail = NS(next_free_block=None), NS()
    at = head
    for b in all_[1:]:
        at.next_free_block = b
        at = b
    at.next_free_block = tail
    return NS(blocks=all_, null_block=all_[0], free_block_queue=NS(fake_free_list_head=head, fake_free_list_tail=tail),
              cached_block_hash_to_block=NS(_cache={}), cached_block_hashes_by_block={})


class Second:
    """The simulated vLLM as the second engine: restored at a boundary, stepped as the advice says, its launches
    observed and every moment kept."""

    def __init__(self, header: Header, c: Configuration, checkpoint: Path, x: Extensions) -> None:
        self.c, self.x = c, x
        self.vllm: Vllm | None = None
        self.closed = False
        self.steps: list[int] = []

    def restore(self, layout: Layout, boundary: Boundary, waiting: Sequence[Arrive]) -> None:
        state = B.read_boundary(layout, boundary.boundary)
        assert [h.request for h in state.waiting] == [a.request for a in waiting]
        for rank in range(self.c.world):
            list(B.read_rows(layout, state, rank))
        self.layout, self.vllm = layout, Vllm(self.c, self.x)
        self.vllm.step_number = boundary.before_step
        for a in waiting:
            pairs = np.frombuffer(layout.emitted(a.request).read_bytes(), "<u4").reshape(-1, 2) \
                if boundary.before_step else ()
            self.join(a, [int(t) for s, t in pairs if s < boundary.before_step])

    def join(self, a: Arrive, emitted: Sequence[int] = ()) -> None:
        """Request ``a`` with its prompt and the tokens it emitted before the boundary, as the real engine adds it; the
        simulated runner, which plans its own steps, takes them all as its prompt."""
        assert self.vllm is not None
        prompt = [int(t) for t in np.frombuffer(self.layout.prompt(a.request).read_bytes(), "<u4")] + list(emitted)
        r = Request(request_id=str(a.request), all_token_ids=prompt, prompt=len(prompt), max_tokens=1 << 20,
                    sampling_params=None)
        self.vllm.number[r.request_id] = a.request
        self.vllm.prompts[a.request] = prompt
        self.vllm.requests[r.request_id] = r
        self.vllm.waiting.append(r)

    def step(self, step: Step, joining: Sequence[Arrive], finished: Collection[int],
             keep: Sequence[Collection[Moment]]) -> tuple[tuple[Observed, ...], ...]:
        v = self.vllm
        assert v is not None
        for r in finished:
            request = v.requests.pop(str(r))
            v.running.remove(request)
            v.free += v.blocks.pop(str(r), [])
        for a in joining:
            self.join(a)
        out = v._plan_schedule()
        own, _ = v.own_step(out)
        if own.spans != step.spans:
            raise Refused("launch-diverged", f"step {step.step}: scheduled {own.spans}, the advice {step.spans}")
        v._outputs(out, v._model(out))
        self.steps.append(step.step)
        return tuple(tuple(o) for o in v.machine.observed)

    def read(self, rank: int, launch: int, argument: str, end: bool) -> np.ndarray:
        assert self.vllm is not None
        kept = self.vllm.machine.moments[rank].get((launch, argument, end))
        if kept is None:
            raise Refused("values-unavailable", f"rank {rank}: argument {argument} of launch {launch} was not kept")
        return kept

    def close(self) -> None:
        self.closed = True


# ---- the run --------------------------------------------------------------------------------------------------------

def serve(tmp_path: Path, c: Configuration, x: Extensions, stopped: Any) -> Vllm:
    """Request 0 of one prompt token runs two steps and finishes; request 1 arrives before step 2 and is still open
    when the epoch closes, carried into the next. A boundary every two steps."""
    vllm = Vllm(c, x, plugin.Recorder(c, tmp_path / "store", 2, {}, x.serving(BUILD)))
    vllm.add("a", [5], 2)
    vllm.step()
    vllm.step()
    vllm.add("b", [9], 8)
    vllm.step()
    vllm.step()
    stopped()
    vllm.step()
    return vllm


def bits_of(words: np.ndarray) -> int:
    """A value's 16-bit words as one integer, word 0 lowest."""
    return int.from_bytes(np.asarray(words, np.uint16).astype("<u2").tobytes(), "little")


def leaves(value: int, ty: Any) -> list[int]:
    out, at = [], 0
    for w in ty.leaf_widths():
        out.append(value >> at & ((1 << w) - 1))
        at += w
    return out


def wired(e: Emitted, values: Mapping[Any, Any], sources: Mapping[str, Sequence[int]], fn_of: Callable[[Application], Any]
          ) -> int:
    """Every application's input ports read back through the Program's gate layout: each run of an application's
    output, a registered or ingress input node or a constant is, at its place in the port, the leaves the replay
    supplied, or for a registered port, the leaves the application is evaluated on. Each application's Definition
    applied to them gives its outputs. Returns the runs held to a value."""
    w = Wiring(e)
    made = {}
    for a in e.applications:
        ret, outs = fn_of(a).signature()[1], values[a][1]
        fields = (ret,) if len(outs) == 1 else field_types(ret)
        made[a.path] = [x for ty, v in zip(fields, outs.values(), strict=True) for x in leaves(bits_of(v), ty)]
    held = 0
    for a in e.applications:
        ins, outs = values[a]
        fn = fn_of(a)
        args = []
        for k, (p, ty) in enumerate(fn.signature()[0]):
            supplied = leaves(bits_of(ins[p]), ty) if p in ins else [0] * ty.leaves
            at = 0
            for source, first, n in w.port(a.path, k):
                got = (made[source][first:first + n] if source in made else sources[source][first:first + n]
                       if source in sources else [int(source[source.index("[") + 1:-1], 16)] * n
                       if str(source).startswith("Const") else None)
                if got is not None:
                    if p in ins:
                        assert supplied[at:at + n] == got, (a.path, p, at, source, first)
                    else:
                        supplied[at:at + n] = got
                    held += 1
                at += n
            args.append(words(supplied, ty))
        out = np.concatenate([o.ravel() for o in outs.values()])
        assert tuple(int(x) for x in out) == tuple(evaluate(fn, *args)), a.path
    return held


def words(leaf: list[int], ty: Any) -> list[int]:
    value, at = 0, 0
    for x, width in zip(leaf, ty.leaf_widths()):
        value |= x << at
        at += width
    return [value >> (16 * k) & 0xFFFF for k in range((at + 15) // 16)]


def sources(r: Run, e: Emitted) -> dict[str, list[int]]:
    """The registered and ingress input nodes' leaves: each region serving loaded in its group's order, a layer's
    regions stacked in layer order, and each prompt's tokens."""
    held = {n: np.asarray(v) for n, v in r.vllm.regions.items()} | {
        f"prompt/{q}": np.asarray(t, np.uint16) for q, t in r.vllm.prompts.items()}
    out = {}
    for name, ty in e.fn.signature()[0]:
        group = sorted((int(m[1]), n) for n in held if (m := re.search(r"layers\.(\d+)\.", n)) and
                       n.replace(m[0], "layers.*.", 1) == name) if "*" in name else [(0, name)] * (name in held)
        width = ty.elem.w
        out.update({name: [x for _, n in group for x in leaves(bits_of(held[n]), Array(len(held[n]) * 16 // width,
                                                                                         Value(width)))]} if group else {})
    return out


def fn_of(epoch: M.Epoch) -> Callable[[Application], Any]:
    def bound(a: Application) -> Any:
        c = a.call
        call = epoch._compiler.plan(c.step).launches[c.rank][c.launch].launch.calls[c.call]
        return bind(call.definition, **call.statics)
    return bound


@dataclass
class Run:
    adapter: M.Adapter
    epoch: M.Epoch
    vllm: Vllm
    second: list[Second]


def adapter(tmp_path: Path, world: int, x: Extensions, second: list[Second] | None = None
            ) -> tuple[Configuration, M.Adapter]:
    """The toy configuration and its adapter with registries ``x``; each second engine it builds is appended to
    ``second``."""
    c, checkpoint = configuration(tmp_path, world=world)

    def engine(header: Header, conf: Configuration, checkpoint: Path, x: Extensions) -> Second:
        made = Second(header, conf, checkpoint, x)
        (second if second is not None else []).append(made)
        return made

    return c, M.Adapter(c, tmp_path / "store", checkpoint, engine, advice_bits=1 << 20, extensions=x)


def run(tmp_path: Path, end: bool = True, world: int = 1, x: Extensions | None = None) -> Run:
    """The plain toy at ``world`` ranks, its registries ``x``, served for one epoch through the real recorder; ``end``:
    and ended."""
    x = extensions(True) if x is None else x
    second: list[Second] = []
    c, a = adapter(tmp_path, world, x, second)
    epoch = a.begin_epoch()

    def stopped() -> None:
        with pytest.raises(Refused) as e:
            epoch.end_epoch()
        assert e.value.reason == "epoch-open" and "not closed it yet" in e.value.detail

    vllm = serve(tmp_path, c, x, stopped)
    if end:
        epoch.end_epoch()
    return Run(adapter=a, epoch=epoch, vllm=vllm, second=second)


@pytest.mark.parametrize("world", [1, 3])
def test_one_epoch_runs_end_to_end_through_the_real_parts(tmp_path: Path, world: int) -> None:
    """The header is accepted and the compiler takes the advice; Core accepts the circuit, at three ranks with the
    collectives' reads of the other ranks as the join's wires; both replay blocks and every instance are supplied,
    alignment total on each replayed rank and step, the keys read through the paged cache where they were written; each
    instance's Definition applied to its inputs gives its outputs, the rotary rows read at each position's leaves of
    the registered table; the replayed tokens are the served ones; release leaves no value. The toy's kernels and build
    come in as extensions."""
    r = run(tmp_path, world=world)
    epoch, blocks = r.epoch, r.epoch.blocks
    assert sorted(x.name for x in r.adapter.registration_inputs.regions) == sorted(r.vllm.regions)
    replays = [b for b in blocks if isinstance(b, ReplayBlock)]
    applied = [b for b in blocks if isinstance(b, Application)]
    assert [(b.boundary, b.steps) for b in replays] == [(0, range(0, 2)), (1, range(2, 4))]
    assert list(M.scheduled_positions(epoch)) == [(1, 1)] * 4
    assert {a.call.step for a in applied} == {0, 1, 2, 3}
    values = epoch.materialize_io(blocks)
    assert set(values) == set(blocks)
    e = epoch._compiler.emitted()
    assert tuple(applied) == e.applications
    held = wired(e, values, sources(r, e), fn_of(epoch))
    assert len(applied) == sum(map(applications, (c for p in r.vllm.last_plan.launches[0] for c in p.launch.calls))) \
        * 4 * world and held > len(applied)
    w = Wiring(e)
    ranks = {a.path: a.call.rank for a in applied}
    across = {ranks[src] != a.call.rank for a in applied for k in range(len(w.scope(a.path).spec.body.params))
              for src, _, _ in w.port(a.path, k) if src in ranks}
    assert (True in across) == (world > 1)
    rope = [first for a in applied for k in range(len(w.scope(a.path).spec.body.params))
            for src, first, _ in w.port(a.path, k) if str(src).endswith("cos_sin_cache")]
    assert rope and max(rope) > 0
    assert set(e.registered) and {n for n, _ in e.fn.signature()[0]} - set(e.registered) == {"prompt/0", "prompt/1"}
    served = {q: np.frombuffer(epoch.layout.emitted(q).read_bytes(), "<u4").reshape(-1, 2) for q in (0, 1)}
    compared = 0
    for b in replays:
        _, outs = values[b]
        for q in (0, 1):
            if f"emitted/{q}" in outs:
                want = served[q][(served[q][:, 0] >= b.steps.start) & (served[q][:, 0] < b.steps.stop), 1]
                assert outs[f"emitted/{q}"].tolist() == want.tolist()
                compared += len(want)
    assert compared == sum(map(len, served.values())) == 4
    assert r.second[0].steps == [0, 1, 2, 3]
    epoch.release_values()
    assert not any(p.exists() for p in epoch.layout.values) and r.second[0].closed
    assert epoch.advice.exists() and epoch._compiler.emitted() is e
    with pytest.raises(Refused, match="released"):
        epoch.materialize_io(blocks[:1])


PAD = 3
"""The advice words a row of `Advising`'s first launch reads, and its second reads past the first's output."""


@dataclass(frozen=True)
class Advising:
    """The activation in two launches, each reading advice: the first a port of its own beside its input, the second
    the first's output and, past it, the rest of its port."""

    pad: Advice | ZeroPad = Advice()

    def launches(self, shape: Invocation, model: Model, configuration: Configuration) -> tuple[Launch, ...]:
        n, (w_in, w_out) = _n(shape), shape.features
        pad = Call(definition=Toy, statics={"OP": "pad", "IN": (("x", n, w_in), ("pad", n, PAD)), "OUT": (("y", n, w_out),)},
                   inputs={"x": _o("input", "x"), "pad": self.pad}, outputs={"y": _o("padded", "padded")},
                   rows=range(n), per_row=False)
        rest = Call(definition=Toy, statics={"OP": "rest", "IN": (("y", 1, n * w_out + PAD),), "OUT": (("y", n, w_out),)},
                    inputs={"y": Wired(launch=0, calls=(0,), port="y", rest=Advice())}, outputs={"y": _o("result", "y")},
                    rows=range(n), per_row=False)
        return Launch(signature=_sig("pad"), calls=(pad,)), Launch(signature=_sig("rest"), calls=(rest,))


def test_zero_pad_is_a_circuit_constant_and_replays_the_same_leaves(tmp_path: Path) -> None:
    x = extensions(True).with_(choices=(D.Choice(architecture=ARCH, mode=D.DEFAULT, ops=(("activation", "silu_and_mul"),),
                                                 kernel=Advising(ZeroPad()), evidence=()),))
    r = run(tmp_path, x=x)
    e = r.epoch._compiler.emitted()
    assert {port for _, port, _ in e.advice} == {"y"}
    values = r.epoch.materialize_io(r.epoch.blocks)
    assert wired(e, values, sources(r, e), fn_of(r.epoch)) > len(e.applications)
    pads = [(a, ins["pad"]) for a, (ins, _) in values.items() if "pad" in ins]
    assert len(pads) == 4
    for a, pad in pads:
        assert pad.tolist() == [0] * len(_call_of(r, a.call).rows or ()) * PAD


def test_advice_is_the_epochs_canonical_choice_charged_and_supplied_to_the_block_that_reads_it(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """An advice port and the rest of a wired port past its writer's output are the epoch's canonical advice, zeros,
    whose bits count against the cap with the records'; the replay supplies those leaves to the blocks that read them,
    whose Definitions applied to them give their outputs."""
    from verity_vllm.compiler.circuit import Chosen
    from verity_vllm.compiler.epoch import Compiler

    x = extensions(True).with_(choices=(D.Choice(architecture=ARCH, mode=D.DEFAULT, ops=(("activation", "silu_and_mul"),),
                                                 kernel=Advising(), evidence=()),))
    r = run(tmp_path, x=x)
    e = r.epoch._compiler.emitted()
    pads = {k: v for k, v in e.advice.items() if k[1] == "pad"}
    rests = {k: v for k, v in e.advice.items() if k[1] == "y"}
    assert len(pads) == len(rests) == 4 and set(e.advice) == set(pads) | set(rests)
    assert {k[2] for k in pads} == {0} and {k[2] for k in rests} == {1}
    tokens = {k[0]: len(_call_of(r, k[0]).rows or ()) for k in pads}
    assert all(v == (Chosen(leaf=0, width=16, count=tokens[k[0]] * PAD),) for k, v in pads.items())
    assert all(v == (Chosen(leaf=0, width=16, count=PAD),) for v in rests.values())
    values = r.epoch.materialize_io(r.epoch.blocks)
    assert wired(e, values, sources(r, e), fn_of(r.epoch)) > len(e.applications)
    read = [a for a in e.applications if (a.call, "pad", 0) in e.advice or (a.call, "y", 1) in e.advice]
    assert len(read) == 8
    for a in read:
        ins = values[a][0]
        assert ins["pad"].tolist() == [0] * tokens[a.call] * PAD if "pad" in ins else ins["y"][-PAD:].tolist() == [0] * PAD
    records = r.epoch.advice.read_bytes().splitlines(keepends=True)
    charged = 8 * sum(map(len, records[1:])) + e.advice_bits
    for cap in (charged - 1, charged):
        compiler = Compiler(r.epoch._compiler._dispatch, (), cap)
        for line in records:
            compiler.feed(parse(line))
        if cap < charged:
            with monkeypatch.context() as patch:
                patch.setattr(CC._Emitter, "root", lambda *args: pytest.fail("built a body over the cap"))
                with pytest.raises(Refused, match=f"advice-too-long: {charged} bits of advice with its advice inputs"):
                    compiler.emitted()
        else:
            assert compiler.emitted().advice == e.advice


def _call_of(r: Run, cid: CallId) -> Call:
    return r.epoch._compiler.plan(cid.step).launches[cid.rank][cid.launch].launch.calls[cid.call]


def test_an_epoch_serving_has_not_opened_does_not_end(tmp_path: Path) -> None:
    _, a = adapter(tmp_path, 1, extensions(True))
    with pytest.raises(Refused, match="epoch-open: epoch .*: serving has not opened it"):
        a.begin_epoch().end_epoch()


def test_planning_a_recording_leaves_emission_to_end_epoch(tmp_path: Path) -> None:
    epoch = run(tmp_path, end=False).epoch
    epoch.plan_recording()
    epoch.plan_recording()
    with pytest.raises(Refused, match="epoch-open"):
        _ = epoch.blocks
    epoch.end_epoch()
    assert epoch.blocks


def test_a_second_engine_core_in_the_served_process_is_refused(tmp_path: Path) -> None:
    r = run(tmp_path, end=False)
    with pytest.raises(Refused, match="setting-mismatch: a second engine core"):
        r.vllm.recorder.adopt(object())


def test_nothing_is_reachable_before_end_epoch(tmp_path: Path) -> None:
    """Before `end_epoch` returns, the circuit, the blocks, the values and their release are refused, and no second
    epoch begins; after it, the epoch serving opened next."""
    r = run(tmp_path, end=False)
    for reach in (lambda: r.epoch.circuit, lambda: r.epoch.blocks, lambda: r.epoch.materialize_io([]),
                  r.epoch.release_values, r.adapter.begin_epoch):
        with pytest.raises(Refused) as e:
            reach()
        assert e.value.reason == "epoch-open"
    r.epoch.end_epoch()
    assert r.adapter.begin_epoch().layout.directory.name == "1"


def test_end_epoch_returns_only_once_the_following_boundary_0_is_written(tmp_path: Path) -> None:
    """Step one: while the closing step's ranks write the following epoch's boundary 0, the closed epoch is still
    held, so `end_epoch` refuses ``epoch-open``. Step two: once that step returns, `end_epoch` refuses ``values-unavailable``
    without that boundary's index, and with it returns, and `begin_epoch` gives the following epoch."""
    x = extensions(True)
    c, a = adapter(tmp_path, 3, x)
    epoch = a.begin_epoch()
    vllm = Vllm(c, x, plugin.Recorder(c, tmp_path / "store", 2, {}, x.serving(BUILD)))
    vllm.add("a", [5], 8)
    for _ in range(2):
        vllm.step()
    with pytest.raises(Refused, match="epoch-open"):
        epoch.end_epoch()
    following, during = Layout(tmp_path / "store" / "1").boundary(0), []

    def rpc(fn: Any, args: tuple[Any, ...] = ()) -> list[Any]:
        if fn is B.copy_rank and Path(args[1]) == following:
            with pytest.raises(Refused) as e:
                epoch.end_epoch()
            during.append(e.value.reason)
        return Vllm.collective_rpc(vllm, fn, args)

    vllm.collective_rpc = rpc  # type: ignore[method-assign]
    vllm.step()
    assert during == ["epoch-open"]
    assert sorted(p.name for p in following.iterdir()) == ["index.json", *(f"rank-{q}.{x}" for q in range(3)
                                                                          for x in ("bin", "json"))]
    (following / "index.json").rename(tmp_path / "index.json")
    with pytest.raises(Refused) as e:
        epoch.end_epoch()
    assert e.value.reason == "values-unavailable" and "boundary 0" in e.value.detail
    (tmp_path / "index.json").rename(following / "index.json")
    epoch.end_epoch()
    assert a.begin_epoch().layout.directory == following.parents[1]


def test_a_refusal_names_each_block_it_cannot_supply(tmp_path: Path) -> None:
    """Rather than leave a block out, `materialize_io` refuses ``values-unavailable`` naming every one it cannot supply."""
    epoch = run(tmp_path).epoch
    known = next(b for b in epoch.blocks if isinstance(b, Application))
    stranger, unplanned = replace(known, path=((999, 0),)), replace(known, path=((998, 0),), replay_block=7)
    with pytest.raises(Refused) as e:
        epoch.materialize_io([known, stranger, unplanned, ReplayBlock(boundary=9, steps=range(9, 10))])
    assert e.value.reason == "values-unavailable"
    assert f"{stranger.path}: values-unavailable: not an application" in e.value.detail and "replay block 9" in \
        e.value.detail and f"{known.path}" not in e.value.detail
    assert f"{unplanned.path}: values-unavailable: replay block 7" in e.value.detail


def _token_changed(data: bytes) -> bytes:
    pairs = np.frombuffer(data, "<u4").copy()
    pairs[1] += 1
    return pairs.tobytes()


@pytest.mark.parametrize(("edit", "detail"), [
    pytest.param(_token_changed, "replay-diverged: step 0: request 0 replayed tokens", id="token"),
    pytest.param(lambda data: data[:-1], "not groups of 2 words", id="part-of-a-pair"),
])
def test_a_replayed_token_serving_did_not_emit_is_refused(tmp_path: Path, edit: Any, detail: str) -> None:
    """The replay's tokens are held to the emitted ones, read as (step, token) words; a difference refuses its block's
    applications."""
    epoch = run(tmp_path).epoch
    epoch.layout.emitted(0).write_bytes(edit(epoch.layout.emitted(0).read_bytes()))
    with pytest.raises(Refused) as e:
        epoch.materialize_io([b for b in epoch.blocks if isinstance(b, Application) and b.call.step == 0])
    assert e.value.reason == "values-unavailable" and detail in e.value.detail


@pytest.mark.parametrize(("edit", "detail"), [
    pytest.param(lambda ranks: tuple(seen[:-1] for seen in ranks), "launch-diverged: step 0 rank 0", id="a-launch-short"),
    pytest.param(lambda ranks: ranks[:-1], "launch-diverged: step 0: 0 ranks replayed, the configuration has 1",
                 id="a-rank-short"),
])
def test_a_diverged_replay_refuses_its_applications(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, edit: Any,
                                                 detail: str) -> None:
    """A replay that does not follow the plan supplies none of its block's applications, and says where it diverged."""
    epoch = run(tmp_path).epoch
    step = Second.step
    monkeypatch.setattr(Second, "step", lambda self, *a: edit(step(self, *a)))
    asked = [b for b in epoch.blocks if isinstance(b, Application) and b.call.step == 0]
    with pytest.raises(Refused) as e:
        epoch.materialize_io(asked)
    assert e.value.reason == "values-unavailable" and e.value.detail.count(detail) == len(asked)


def test_a_store_that_does_not_delete_is_refused(tmp_path: Path) -> None:
    """A value directory the store holds as a file is not deleted."""
    epoch = run(tmp_path).epoch
    prompts = epoch.layout.values[0]
    for f in prompts.iterdir():
        f.unlink()
    prompts.rmdir()
    prompts.write_bytes(b"")
    with pytest.raises(Refused) as e:
        epoch.release_values()
    assert e.value.reason == "values-unreleased"


@pytest.mark.parametrize("edit, reason", [
    (lambda lines: lines[:-1], "values-unavailable"),
    (lambda lines: [lines[0].replace(BUILD.encode(), b"f" * 40), *lines[1:]], "build-mismatch"),
    (lambda lines: [*lines[:2], lines[1], *lines[2:]], "advice-malformed")])
def test_an_advice_serving_did_not_close_or_not_under_the_configuration_is_refused(
        tmp_path: Path, edit: Any, reason: str) -> None:
    """An advice that ends without its close, whose header is not the configuration's or that repeats a record is
    refused, a second call repeats the refusal, and the next epoch can begin."""
    r = run(tmp_path, end=False)
    lines = r.epoch.advice.read_bytes().splitlines(keepends=True)
    r.epoch.advice.write_bytes(b"".join(edit(lines)))
    with pytest.raises(Refused) as e:
        r.epoch.end_epoch()
    with pytest.raises(Refused) as again:
        r.epoch.end_epoch()
    assert e.value.reason == reason and str(again.value) == str(e.value)
    assert r.adapter.begin_epoch().layout.directory.name == "1"


def test_the_toy_as_vllm_would_run_it_is_stated_whole(tmp_path: Path) -> None:
    """The toy as vLLM would run it: three ranks summing across each other, the rope and attention reading column cuts of
    qkv, the rope reading its table's rows at each token's position, a prompt and a decode token in one step, and both
    requests carried across a boundary. The Program is stated and checked; a value computed in the first replay
    block is read in the second from the application that computed it; every block is supplied, and its wiring holds the
    replayed values."""
    x = extensions(False)
    c, a = adapter(tmp_path, 3, x)
    epoch = a.begin_epoch()
    vllm = Vllm(c, x, plugin.Recorder(c, tmp_path / "store", 3, {}, x.serving(BUILD)))
    vllm.add("a", [5, 6], 4)
    vllm.step()
    vllm.add("b", [9], 4)
    for _ in range(3):
        vllm.step()
    with pytest.raises(Refused, match="epoch-open"):
        epoch.end_epoch()
    vllm.step()
    epoch.end_epoch()
    e = epoch._compiler.emitted()
    assert len(e.applications) == 225 and epoch.blocks[2:] == e.applications
    w = Wiring(e)
    early = {a.path for a in e.applications if a.replay_block == 0}
    assert any(src in early for a in e.applications if a.replay_block == 1
               for k in range(len(w.scope(a.path).spec.body.params)) for src, _, _ in w.port(a.path, k))
    assert {a.definition.split('"')[1] for a in e.applications if a.row} == {"select"}
    values = epoch.materialize_io(epoch.blocks)
    assert set(values) == set(epoch.blocks)
    r = Run(adapter=a, epoch=epoch, vllm=vllm, second=[])
    assert wired(e, values, sources(r, e), fn_of(epoch)) > len(e.applications)
    rows = M.aligned(epoch)
    assert {(a.replay_block, a.step, a.rank) for a in rows} == {(b, s, q) for b, s in ((0, 0), (0, 1), (0, 2), (1, 3))
                                                               for q in range(3)}
    assert all(a.aligned == a.planned and a.reason is None for a in rows)


@pytest.mark.parametrize("world", [1, 3])
def test_the_toy_replays_from_its_plans_with_every_launch_aligned_and_every_call_prechecked(
        tmp_path: Path, world: int) -> None:
    """The replay figures come from the plans alone, by the replay `materialize_io` runs, which still supplies every
    block after them; the precheck counts every call, accepted or refused by a named condition with its message."""
    r = run(tmp_path, world=world)
    rows = M.aligned(r.epoch)
    assert [(a.replay_block, a.step, a.rank) for a in rows] == [(b, s, q) for b, s in ((0, 0), (0, 1), (1, 2), (1, 3))
                                                               for q in range(world)]
    assert all(a.aligned == a.planned == len(r.vllm.last_plan.launches[0]) and a.reason is None and a.detail is None
               and a.tokens for a in rows)
    share = M.prechecked(r.epoch)
    assert share.calls == len(r.epoch.blocks) - 2 == share.accepted + sum(share.refused.values())
    assert set(share.refused) <= set(REFUSED) and all(share.messages.values())
    assert set(r.epoch.materialize_io(r.epoch.blocks)) == set(r.epoch.blocks)
    r.epoch.release_values()
    with pytest.raises(Refused, match="released"):
        M.aligned(r.epoch)


def test_a_kernel_signature_the_replay_does_not_show_diverges_at_its_launch(tmp_path: Path) -> None:
    """The adapter's rms_norm names a grid the simulated vLLM's launch does not show: on every step the launches before
    it align and the first divergence is that launch; the replayed tokens are still the served ones."""
    c, checkpoint = configuration(tmp_path, 1)
    a = M.Adapter(c, tmp_path / "store", checkpoint, lambda h, conf, at, x: Second(h, conf, at, extensions(True)),
                  advice_bits=1 << 20, extensions=extensions(True, {("rmsnorm", "bfloat16"): (2,)}))
    epoch = a.begin_epoch()
    vllm = serve(tmp_path, c, extensions(True), lambda: pytest.raises(Refused, epoch.end_epoch))
    epoch.end_epoch()
    at = [p.launch.signature.symbol for p in vllm.last_plan.launches[0]].index("toy.rms_norm.default")
    rows = M.aligned(epoch)
    assert [a.step for a in rows] == [0, 1, 2, 3] and at > 0
    for row in rows:
        assert (row.aligned, row.reason, row.tokens) == (at, "launch-diverged", True)
        assert row.detail == f"step {row.step} rank 0 launch {at}: grid () where the plan names (2,)"


def test_a_greedy_sampler_planned_as_one_argmax_diverges_at_v2s_first_sampler_launch(tmp_path: Path) -> None:
    """Planned as one argmax from the logits to the tokens, the greedy sampler diverges where V2 launches its first
    gather; the toy's own row, V2's launches, aligns (the end-to-end tests)."""
    argmax = single_launch("argmax", {"logits": (_o("logits", "logits"), lambda s, m: (_n(s), m.vocab))},
                           {"tokens": (_o("sampled", "tokens"), lambda s, m: (_n(s), 1))})
    old = extensions(True).with_(choices=(D.Choice(architecture=ARCH, mode=D.DEFAULT, ops=(("sample", "greedy"),),
                                                   kernel=argmax, evidence=()),))
    c, checkpoint = configuration(tmp_path, 1)
    a = M.Adapter(c, tmp_path / "store", checkpoint, lambda h, conf, ck, x: Second(h, conf, ck, old), advice_bits=1 << 20,
                  extensions=old)
    epoch = a.begin_epoch()
    vllm = serve(tmp_path, c, old, lambda: pytest.raises(Refused, epoch.end_epoch))
    epoch.end_epoch()
    at = [p.operation for p in vllm.last_plan.launches[0]].index("sample")
    rows = M.aligned(epoch)
    assert [a.step for a in rows] == [0, 1, 2, 3]
    for row in rows:
        assert (row.aligned, row.reason) == (at, "launch-diverged"), row.detail
        assert "aten.index.Tensor" in row.detail, row.detail


def test_a_wrong_entry_from_outside_is_refused_by_name_before_serving(tmp_path: Path) -> None:
    """Without the toy build's API the adapter refuses ``hook-site-missing``; with a toy choice that names no kernel,
    ``kernel-missing`` with its reason."""
    toy = extensions(True)
    with pytest.raises(Refused) as e:
        adapter(tmp_path / "a", 1, DEFAULT.with_(choices=toy.choices))
    assert e.value.reason == "hook-site-missing" and BUILD in e.value.detail
    gap = D.Choice(architecture=ARCH, mode=D.DEFAULT, ops=(("embedding", "bfloat16"),),
                   kernel=D.NoKernel(why="the toy embedding has no circuit"), evidence=())
    with pytest.raises(Refused) as e:
        adapter(tmp_path / "b", 1, toy.with_(choices=(gap,)))
    assert e.value.reason == "kernel-missing" and "the toy embedding has no circuit" in e.value.detail
    c, checkpoint = configuration(tmp_path / "c", 1)
    (checkpoint / "config.json").unlink()
    with pytest.raises(Refused) as e:
        M.Adapter(c, tmp_path / "c" / "store", checkpoint, Second, advice_bits=1, extensions=toy)
    assert e.value.reason == "model-undescribed" and "config.json" in e.value.detail


def test_a_second_engine_under_a_build_other_than_the_headers_is_refused(tmp_path: Path) -> None:
    c, _ = configuration(tmp_path, 1)
    served = Header(configuration=c.name, vllm="f" * 40, libraries={}, devices=(), mode=c.mode,
                    kv_cache_dtype=c.kv_cache_dtype, drafting=None, capture_sizes=(), engine={}, environment={}, pins=())
    with pytest.raises(Refused, match="build-mismatch"):
        Engine(served, c, tmp_path / "checkpoint", extensions(True))


# ---- the second engine through the build's API ----------------------------------------------------------------------

class Runner:
    """A rank's model runner: its KV buffer, and a forward that is one launch, each scheduled token plus one."""

    def __init__(self, kv: torch.Tensor) -> None:
        self.kv_caches, self.kv_cache_config = [kv], NS(num_blocks=int(kv.shape[0]))
        self.pads: list[int | None] = []

    def execute_model(self, tokens: torch.Tensor) -> torch.Tensor:
        return tokens + 1


class Jit:
    def run(self, *args: Any, grid: Any, warmup: bool, **kwargs: Any) -> Any:
        raise AssertionError("the toy launches no Triton kernel")


PHASE = HookSite(build=BUILD, role="forward", module=__name__, attribute="Runner.execute_model", kind="phase")


class Llm:
    """vLLM's engine and engine core in one, as the second engine drives them: requests by vLLM's id, a scheduler that
    runs each request's tokens not yet run, and a worker a rank, each running the step's tokens."""

    def __init__(self, kv: Sequence[torch.Tensor]) -> None:
        self.workers = [NS(rank=r, model_runner=Runner(t)) for r, t in enumerate(kv)]
        self.scheduler = NS(requests={}, schedule=self.schedule)
        self.pool = NS(index=None)
        self.added: list[tuple[Any, ...]] = []
        self.closed = False

    def collective_rpc(self, fn: Any, args: tuple[Any, ...] = ()) -> list[Any]:
        api = args[0]  # every call through the build's API passes it first
        return [wire(fn(w, *wire(args, api)), api) for w in self.workers]

    def schedule(self) -> Any:
        scheduled = {}
        for rid, r in self.scheduler.requests.items():
            scheduled[rid] = len(r.tokens) - r.num_computed_tokens
            r.num_computed_tokens = len(r.tokens)
        return NS(num_scheduled_tokens=scheduled)

    def step(self) -> None:
        out = self.scheduler.schedule()
        tokens = [t for rid, n in out.num_scheduled_tokens.items() for t in self.scheduler.requests[rid].tokens[-n:]]
        made = [w.model_runner.execute_model(torch.tensor(tokens)) for w in self.workers][0]
        at = 0
        for rid, n in out.num_scheduled_tokens.items():
            at += n
            self.scheduler.requests[rid].tokens.append(int(made[at - 1]))


class ReplayApi(ToyApi):
    """The toy build's API over `Llm`, its workers' KV buffers ``kv``."""

    triton = (__name__, "Jit.run")

    def __init__(self, kv: Sequence[torch.Tensor]) -> None:
        self.kv_buffers = kv
        self.built: dict[str, Any] = {}
        self.llm: Llm | None = None
        self.disarm: Callable[[], None] | None = None

    def arguments(self, configuration: Configuration, checkpoint: Path) -> dict[str, Any]:
        return {**configuration.engine, "model": str(checkpoint)}

    def engine(self, arguments: Mapping[str, Any]) -> Any:
        self.built = dict(arguments)
        self.disarm = arming.replay(os.environ)         # vLLM loads its plugins in a process before it builds anything
        self.llm = Llm(self.kv_buffers)
        return self.llm

    def core(self, llm: Any) -> Any:
        return llm

    def block_pool(self, core: Any) -> Any:
        return core.pool

    def restore(self, pool: Any, index: B.PoolIndex) -> None:
        pool.index = index

    def add(self, llm: Any, request_id: str, prompt: Sequence[int], sampling: tuple[float, int, float, float],
            seed: int | None, emitted: Sequence[int], *, cache_salt: str | None = None) -> str:
        llm.last_cache_salt = cache_salt
        internal = f"internal-{request_id}"
        llm.added.append((request_id, list(prompt), sampling, seed, list(emitted)))
        llm.scheduler.requests[internal] = NS(tokens=[*prompt, *emitted], num_computed_tokens=0)
        return internal

    def requests(self, core: Any) -> list[str]:
        return list(core.scheduler.requests)

    def abort(self, llm: Any, request_ids: Sequence[str]) -> None:
        for r in request_ids:
            del llm.scheduler.requests[r]

    def step(self, llm: Any) -> None:
        llm.step()

    def close(self, llm: Any) -> None:
        llm.closed = True
        if self.disarm is not None:
            self.disarm()

    def pad(self, worker: Any, launch_tokens: int | None) -> None:
        worker.model_runner.pads.append(launch_tokens)


@dataclass
class Replayed:
    """An epoch the toy served, its records by kind, and the second engine's registries over `ReplayApi`."""

    configuration: Configuration
    extensions: Extensions
    api: ReplayApi
    checkpoint: Path
    layout: Layout
    header: Header
    boundaries: dict[int, Boundary]
    arrivals: dict[int, Arrive]
    steps: dict[int, Step]

    def engine(self) -> Engine:
        return Engine(self.header, self.configuration, self.checkpoint, self.extensions)


def replayed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kv_bytes: int | None = None) -> Replayed:
    """The toy served for one epoch, and the second engine's registries with a rank's KV buffer of the served one's size
    or of ``kv_bytes`` a block. The engine sets the process's environment and the observer swaps the phase, which the
    test puts back."""
    r = run(tmp_path)
    monkeypatch.delenv(BATCH_INVARIANT, raising=False)
    monkeypatch.setattr(Runner, "execute_model", Runner.execute_model)
    kv = [torch.zeros((t.shape[0], kv_bytes or t.shape[1]), dtype=torch.uint8) for t in r.vllm.kv]
    api = ReplayApi(kv)
    records = [parse(line) for line in r.epoch.layout.advice.read_bytes().splitlines(keepends=True)]
    (header,) = [x for x in records if isinstance(x, Header)]
    x = extensions(True).with_(sites=(PHASE,), builds={BUILD: api})
    monkeypatch.setattr(sys.modules[__name__], "REPLAYING", x, raising=False)
    monkeypatch.setattr(C, "SUPPORTED", tmp_path / "supported.toml")
    monkeypatch.setattr(C, "CARDS", tmp_path / "cards")
    monkeypatch.setenv(arming.REPLAY, json.dumps({"configuration": "toy", "extensions": f"{__name__}:REPLAYING"}))
    return Replayed(configuration=read("toy", tmp_path / "supported.toml", tmp_path / "cards"), extensions=x, api=api,
                    checkpoint=tmp_path / "checkpoint", layout=r.epoch.layout, header=header,
                    boundaries={x.boundary: x for x in records if isinstance(x, Boundary)},
                    arrivals={x.request: x for x in records if isinstance(x, Arrive)},
                    steps={x.step: x for x in records if isinstance(x, Step)})


def test_the_second_engine_reruns_sampled_steps_and_hands_on_their_launches(tmp_path: Path,
                                                                           monkeypatch: pytest.MonkeyPatch) -> None:
    """Through the build's API: restored at boundary 1 with request 1 waiting, added with its stored prompt and sampling
    values, steps 2 and 3 run as served, each launched at its served size and its one launch observed, its kept
    moments read back. vLLM is built from the arguments serving is (`arguments`): the checkpoint's directory, its
    repository's revision beside it."""
    p = replayed(tmp_path, monkeypatch)
    engine = p.engine()
    assert p.api.built == {**arguments(p.configuration, p.api, p.checkpoint), **REPLAY}
    assert p.api.built["model"] == str(p.checkpoint) and "revision" not in p.api.built
    engine.restore(p.layout, p.boundaries[1], (p.arrivals[1],))
    assert p.api.llm is not None
    llm = p.api.llm
    assert llm.added == [("1", [9], (0.0, 0, 1.0, 0.0), None, [])]
    assert llm.pool.index == B.read_boundary(p.layout, 1).pool
    keep = [{(0, "self", False), (0, "return", True)}]
    for step, token in ((2, 9), (3, 10)):
        seen = engine.step(p.steps[step], (), (), keep)
        assert [[o.symbol for o in rank] for rank in seen] == [["aten.add.Tensor"]]
        assert engine.read(0, 0, "self", False).tolist() == [token]
        assert engine.read(0, 0, "return", True).tolist() == [token + 1]
    assert llm.workers[0].model_runner.pads == [1, None, 1, None]
    engine.close()
    assert llm.closed


def test_a_second_engine_whose_process_does_not_arm_as_it_starts_is_refused_before_vllm_is_built(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A pin armed after vLLM is built misses what was built before it, so the setting vLLM's processes arm from is
    held to the engine's configuration and extensions first."""
    p = replayed(tmp_path, monkeypatch)
    setting = os.environ[arming.REPLAY]
    monkeypatch.delenv(arming.REPLAY)
    with pytest.raises(Refused) as e:
        p.engine()
    assert e.value.reason == "pin-missing" and arming.REPLAY in e.value.detail and p.api.llm is None
    monkeypatch.setenv(arming.REPLAY, json.dumps({**json.loads(setting), "extensions": "verity_vllm.extensions:DEFAULT"}))
    with pytest.raises(Refused) as e:
        p.engine()
    assert e.value.reason == "setting-mismatch" and p.api.llm is None
    monkeypatch.setenv(arming.REPLAY, '{"configuration": "toy"}')
    with pytest.raises(Refused, match="configuration-malformed"):
        p.engine()


def test_a_pin_the_header_states_that_does_not_arm_in_the_replay_is_refused(tmp_path: Path,
                                                                           monkeypatch: pytest.MonkeyPatch) -> None:
    p = replayed(tmp_path, monkeypatch)
    with pytest.raises(Refused) as e:
        Engine(replace(p.header, pins=("topp-splits",)), p.configuration, p.checkpoint, p.extensions)
    assert e.value.reason == "pin-missing" and "rank 0: topp-splits not armed" in e.value.detail


@pytest.mark.parametrize("edit", [
    pytest.param(lambda p: (replace(p.boundaries[1], before_step=3), (p.arrivals[1],)), id="before-another-step"),
    pytest.param(lambda p: (p.boundaries[1], ()), id="another-waiting-queue"),
])
def test_a_boundary_the_store_does_not_hold_as_the_advice_states_is_refused(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, edit: Any) -> None:
    p = replayed(tmp_path, monkeypatch)
    with pytest.raises(Refused) as e:
        p.engine().restore(p.layout, *edit(p))
    assert e.value.reason == "values-unavailable" and "boundary 1: the store's KV state is not the advice's" in e.value.detail


@pytest.mark.parametrize("edit", [lambda path: path.unlink(), lambda path: path.write_bytes(path.read_bytes()[:4])],
                         ids=["missing", "short"])
def test_a_waiting_request_without_its_sampling_values_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                                  edit: Any) -> None:
    p = replayed(tmp_path, monkeypatch)
    edit(p.layout.sampling(1))
    with pytest.raises(Refused) as e:
        p.engine().restore(p.layout, p.boundaries[1], (p.arrivals[1],))
    assert e.value.reason == "values-unavailable" and "sampling/1: " in e.value.detail


def test_emitted_tokens_that_are_not_step_token_pairs_are_refused(tmp_path: Path,
                                                                 monkeypatch: pytest.MonkeyPatch) -> None:
    p = replayed(tmp_path, monkeypatch)
    p.layout.emitted(1).write_bytes(np.arange(3, dtype="<u4").tobytes())
    with pytest.raises(Refused) as e:
        p.engine().restore(p.layout, p.boundaries[1], (p.arrivals[1],))
    assert e.value.reason == "values-unavailable" and "12 bytes, not groups of 2 words" in e.value.detail


def test_a_kv_buffer_unlike_the_boundarys_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    p = replayed(tmp_path, monkeypatch, kv_bytes=64)
    with pytest.raises(Refused) as e:
        p.engine().restore(p.layout, p.boundaries[1], (p.arrivals[1],))
    assert e.value.reason == "values-unavailable" and "rank 0: KV parts of [64] bytes a block" in e.value.detail


def test_a_request_that_finishes_but_was_never_added_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    p = replayed(tmp_path, monkeypatch)
    engine = p.engine()
    engine.restore(p.layout, p.boundaries[1], (p.arrivals[1],))
    with pytest.raises(Refused) as e:
        engine.step(p.steps[2], (), {0}, [set()])
    assert e.value.reason == "values-unavailable" and "step 2: requests [0] finish but were not added" in e.value.detail


def test_a_request_the_second_engine_was_not_given_is_refused_when_scheduled(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    p = replayed(tmp_path, monkeypatch)
    engine = p.engine()
    engine.restore(p.layout, p.boundaries[1], (p.arrivals[1],))
    assert p.api.llm is not None
    p.api.llm.scheduler.requests["stray"] = NS(tokens=[3], num_computed_tokens=0)
    with pytest.raises(Refused) as e:
        engine.step(p.steps[2], (), (), [set()])
    assert e.value.reason == "launch-diverged" and "scheduled requests ['stray'] it was not given" in e.value.detail


def test_spans_the_second_engine_schedules_otherwise_than_the_advice_are_refused(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    p = replayed(tmp_path, monkeypatch)
    engine = p.engine()
    engine.restore(p.layout, p.boundaries[1], (p.arrivals[1],))
    with pytest.raises(Refused) as e:
        engine.step(replace(p.steps[2], spans=(Span(request=1, start=0, length=2),)), (), (), [set()])
    assert e.value.reason == "launch-diverged"
    assert "step 2: the second engine scheduled {1: (0, 1)} (request: start, length), the advice {1: (0, 2)}" in \
        e.value.detail


@pytest.mark.parametrize("keep, moment", [
    pytest.param(set(), (0, 0, "self", False), id="not-asked"),
    pytest.param({(5, "self", False)}, (0, 5, "self", False), id="asked-of-no-launch"),
    pytest.param(set(), (1, 0, "self", False), id="no-such-rank"),
])
def test_a_moment_the_replay_did_not_keep_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                     keep: Any, moment: tuple[int, int, str, bool]) -> None:
    p = replayed(tmp_path, monkeypatch)
    engine = p.engine()
    engine.restore(p.layout, p.boundaries[1], (p.arrivals[1],))
    engine.step(p.steps[2], (), (), [keep])
    rank, launch, argument, _ = moment
    with pytest.raises(Refused) as e:
        engine.read(*moment)
    assert e.value.reason == "values-unavailable"
    assert f"rank {rank}: argument {argument} of launch {launch} at its start was not kept" in e.value.detail


@dataclass
class Verifying:
    """An epoch verifying drafts on the simulated vLLM, as it left each step: the plans, the machine, the dispatch, the
    registered weights, the prompts, and each step's launches and moments on its one rank."""

    plans: list[StepPlan]
    machine: Machine
    dispatch: Any
    regions: dict[str, np.ndarray]
    prompts: dict[int, list[int]]
    steps: list[tuple[list[Observed], dict[Moment, np.ndarray]]]

    def reader(self, step: int) -> Any:
        moments = self.steps[step][1]
        return NS(read=lambda rank, launch, argument, end: moments[launch, argument, end])

    def circuit(self) -> Emitted:
        held = CC.Held(prompts={r: len(p) for r, p in self.prompts.items()}, before=frozenset(self.prompts), written={})
        return CC.circuit(self.plans, [Boundary(boundary=0, before_step=0)], self.dispatch.registered, held)

    def bound(self, a: Application) -> Any:
        c = a.call
        call = self.plans[c.step].launches[c.rank][c.launch].launch.calls[c.call]
        return bind(call.definition, **call.statics)

    def supplied(self, e: Emitted) -> dict[Application, Any]:
        """Every application of ``e``, its values as `Epoch.materialize_io` supplies them."""
        from verity_vllm.replay.align import align
        from verity_vllm.replay.values import application_values

        out = {}
        for step, plan in enumerate(self.plans):
            aligned = align(plan, 0, self.steps[step][0], self.reader(step))
            out |= {a: application_values(a, plan, aligned, self.reader(step), e.advice) for a in e.applications
                    if a.call.step == step}
        return out


def verifying(tmp_path: Path, accept: Any, sample: Any = GREEDY) -> Verifying:
    """A prefill step, then one verifying two drafts a request (each the token sampled, repeated), the target's sampler
    ``sample`` and its rejection sampler ``accept``, on the simulated vLLM, which launches V2's sampler and rejection
    sampler. Every launch of the prefill aligns."""
    from test_plan import Repeat
    from verity_vllm.configuration import Drafting
    from verity_vllm.replay.align import align

    c, _ = configuration(tmp_path, 1)
    c = replace(c, drafting=Drafting(method="repeat", tokens=2))
    x = extensions(True).with_(choices=tuple(D.Choice(architecture=ARCH, mode=D.DEFAULT, ops=((op, "greedy"),), kernel=k,
                                                      evidence=()) for op, k in (("sample", sample), ("accept", accept))),
                               drafters={"repeat": Repeat()})
    d = x.resolve(c, config_json(1))
    regions = {r.name: weights(r.name, r.leaves) for r in d.registered}
    prompts = {0: [5, 6], 1: [9, 3]}
    a = d.models[0].layers[0].attention
    kv = [torch.zeros((BLOCKS, a.kv_heads * ENGINE["block_size"] * 2 * a.head_dim * 2), dtype=torch.uint8)]
    machine = Machine(d.models, regions, prompts, kv, drafts=2)
    requests = {r: Arrive(request=r, before_step=0, prompt_tokens=2, sampling=Sampling.GREEDY, seed=None) for r in prompts}
    carry, plans, steps = EMPTY, [], []
    for step, start, length in ((0, 0, 2), (1, 2, 3)):
        spans = tuple(Span(request=r, start=start, length=length) for r in prompts)
        plan, carry = plan_step(d, requests, Step(step=step, spans=spans, cached={}, preempted=(), launch_tokens=4 + step * 2,
                                                  accepted={r: 0 for r in prompts} if step else {}), 0, carry)
        plans.append(plan)
        machine.run(plan, [(s.request, s.start + i) for s in spans for i in range(s.length)], [[1], [2]])
        steps.append((machine.observed[0], machine.moments[0]))
    v = Verifying(plans=plans, machine=machine, dispatch=d, regions=regions, prompts=prompts, steps=steps)
    assert len(align(plans[0], 0, steps[0][0], v.reader(0)).observed) == len(plans[0].launches[0])
    return v


def _launch(plan: StepPlan, symbol: str) -> int:
    return next(k for k, p in enumerate(plan.launches[0]) if p.launch.signature.symbol.endswith(symbol))


def test_both_samplers_align_as_v2_launches_them_and_emit_what_the_engine_wrote(tmp_path: Path) -> None:
    """Every launch of a step verifying drafts aligns (`verifying`), in V2's order, and the step emits each request's
    tokens up to the first rejected draft, as the insertion leaves them."""
    from verity_vllm.replay.align import align
    from verity_vllm.replay.values import emitted

    v = verifying(tmp_path, VERIFY)
    plan, reader = v.plans[1], v.reader(1)
    assert len(align(plan, 0, v.steps[1][0], reader).observed) == len(plan.launches[0])
    rejection = [k for k, p in enumerate(plan.launches[0]) if p.operation == "accept"]
    assert [plan.launches[0][k].launch.signature.symbol.rsplit(".", 1)[-1] for k in rejection] == [
        "Tensor", "Tensor", "Tensor", "_compute_local_logits_stats_kernel", "_rejection_kernel", "_resample_kernel",
        "_insert_resampled_kernel", "_get_num_sampled_and_rejected_kernel"]
    insert = rejection[-2]
    live, sampled = (v.steps[1][1][insert, a, True] for a in ("num_sampled_ptr", "sampled_ptr"))
    for r in range(len(plan.launches[0][insert].launch.calls)):
        assert emitted(plan, r, reader) == tuple(int(t) for t in sampled[r, :live[r]])


@pytest.mark.parametrize("sample, verify, accepted", [
    (GREEDY, VERIFY, 0),
    (GumbelSample(select=ZERO, bits=None), Verify(select=ZERO, accept=ACCEPT, bits=None), 2)],
    ids=["first-draft-rejected", "every-draft-accepted"])
def test_every_application_of_a_verifying_epoch_is_supplied(tmp_path: Path, sample: Any, verify: Any,
                                                            accepted: int) -> None:
    """Every application of an epoch verifying drafts is supplied, each acceptance and each row's selection among
    them: what the engine wrote is read, and what it keeps no copy of (the verdict, a row past the counts, `appended`
    past the first rejection) is its Definition applied to its inputs, which the Program's wiring carries into its
    readers. With every draft accepted, the bonus row's token is the insertion's and the acceptance reads every row."""
    v = verifying(tmp_path, verify, sample)
    insert = _launch(v.plans[1], "_insert_resampled_kernel")
    moments = v.steps[1][1]
    assert moments[insert, "num_sampled_ptr", True].tolist() == [accepted + 1] * 2
    e = v.circuit()
    values = v.supplied(e)
    assert set(values) == set(e.applications)
    r = NS(vllm=NS(regions=v.regions, prompts=v.prompts))
    assert wired(e, values, sources(r, e), v.bound) > len(e.applications)  # type: ignore[arg-type]
    accepts = [a for a in e.applications if a.definition.startswith("ToyAccept")]
    assert len(accepts) == 2 and all(values[a][1]["accepted"].tolist() == [accepted] for a in accepts)
    past = [a for a in e.applications if (a.call.step, a.call.launch) == (1, insert) and a.row > accepted]
    assert len(past) == 2 * (2 - accepted)
    for a in past:
        assert moments[insert, "sampled_ptr", True][a.call.call, a.row] == DEAD != values[a][1]["token"][0]


def test_a_stored_output_that_disagrees_with_its_definition_is_read_not_computed(tmp_path: Path) -> None:
    """A row's token the engine wrote is read from the engine, never computed: one that is not its selection's
    output reaches the block as the engine wrote it, for the check to find."""
    v = verifying(tmp_path, VERIFY)
    insert = _launch(v.plans[1], "_insert_resampled_kernel")
    v.steps[1][1][insert, "sampled_ptr", True][0, 0] ^= 1
    e = v.circuit()
    one = next(a for a in e.applications if (a.call.step, a.call.launch, a.call.call, a.row) == (1, insert, 0, 0))
    ins, outs = v.supplied(e)[one]
    assert outs["token"].tolist() == [int(v.steps[1][1][insert, "sampled_ptr", True][0, 0])]
    assert outs["token"].tolist() != list(evaluate(v.bound(one), [int(w) for w in ins["logits"]]))


def test_the_acceptance_reads_each_rows_selection_in_the_program(tmp_path: Path) -> None:
    """In the verifying step's Program, the selection over a request's rows is an application a row, and the
    acceptance's ``target`` reads those applications' tokens, each row's selection in row order."""
    e = verifying(tmp_path, VERIFY).circuit()
    w = Wiring(e)
    selects = {a.path: a for a in e.applications if '"select"' in a.definition}
    accepts = [a for a in e.applications if a.definition.startswith("ToyAccept")]
    assert accepts and {a.row for a in selects.values()} >= {0, 1, 2}
    for a in accepts:
        port = [n for n, _ in w.scope(a.path).spec.body.params].index("target")
        rows = [selects[src].row for src, _, _ in w.port(a.path, port)]
        assert rows == sorted(rows) and len(rows) == 3


def test_a_rejection_sampler_planned_as_one_launch_diverges_at_v2s_first(tmp_path: Path) -> None:
    from verity_vllm.replay.align import align

    one = single_launch("accept", {"logits": (_o("target_logits", "logits"), lambda s, m: (_n(s), m.vocab)),
                                   "drafts": (_o("draft_sampled", "drafts"), lambda s, m: (_n(s), 1))},
                        {"tokens": (_o("sampled", "tokens"), lambda s, m: (_n(s), 1))})
    v = verifying(tmp_path, one)
    plan = v.plans[1]
    at = [p.operation for p in plan.launches[0]].index("accept")
    with pytest.raises(Refused, match=f"launch-diverged: step 1 rank 0 launch {at}: symbol 'aten.index.Tensor'"):
        align(plan, 0, v.steps[1][0], v.reader(1))


def test_rank_one_token_divergence_is_independent_of_rank_zero(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    r = run(tmp_path, world=3)
    plan = r.epoch._compiler.plan(0)
    piece = plan.rank_outputs[1][0][0]
    assert piece.call.rank == 1
    call = plan.launches[1][piece.call.launch].launch.calls[piece.call.call]
    place = call.outputs[piece.port]
    launch = piece.call.launch if place.launch is None else place.launch
    assert (launch, place.argument, True) in M.keep(plan, ())[1]
    read = Second.read

    def changed(self, rank, k, argument, end):
        value = read(self, rank, k, argument, end)
        if self.steps[-1] == 0 and (rank, k, argument, end) == (1, launch, place.argument, True):
            return value ^ 1
        return value

    monkeypatch.setattr(Second, "read", changed)
    rows = [row for row in M.aligned(r.epoch) if row.step == 0]
    assert [row.tokens for row in rows] == [True, False, True]
    assert rows[1].token_reason == "replay-diverged"
    assert rows[1].token_error and "rank 1" in rows[1].token_error
    assert all(row.aligned == row.planned > 0 for row in rows)
    with pytest.raises(Refused, match="rank 1"):
        r.epoch.materialize_io([next(b for b in r.epoch.blocks if isinstance(b, Application) and b.call.step == 0)])


def test_second_engine_restores_waiting_request_cache_namespace(tmp_path, monkeypatch):
    p = replayed(tmp_path, monkeypatch)
    arrival = replace(p.arrivals[1], salted=True)
    p.layout.write_cache_salt(1, "namespace")
    engine = p.engine()
    engine.restore(p.layout, p.boundaries[1], (arrival,))
    assert p.api.llm.last_cache_salt == "namespace"
    engine.close()


@pytest.mark.parametrize("content", [None, b'"truncated', b'""', b"true"])
def test_salted_replay_never_falls_back_to_shared_cache(tmp_path, monkeypatch, content):
    p = replayed(tmp_path, monkeypatch)
    if content is not None:
        p.layout.cache_salt(1).write_bytes(content)
    with pytest.raises(Refused, match="values-unavailable"):
        p.engine().restore(p.layout, p.boundaries[1], (replace(p.arrivals[1], salted=True),))


def test_alignment_reads_once_per_active_request_per_block(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    epoch = run(tmp_path).epoch
    expected = [(b.boundary, span.request) for b in epoch._compiler.replay_blocks for s in b.steps
                for span in epoch._compiler.scheduled(s).step.spans]
    reads = []
    read = Layout.read_emitted

    def counted(layout: Layout, request: int) -> np.ndarray:
        reads.append(request)
        return read(layout, request)

    monkeypatch.setattr(Layout, "read_emitted", counted)
    rows = M.aligned(epoch)
    assert rows and all(r.tokens and r.aligned == r.planned > 0 for r in rows)
    assert len(reads) == len(set(expected)) < len(expected)
    path = epoch.layout.emitted(0)
    path.write_bytes(_token_changed(path.read_bytes()))
    assert any(r.token_reason == "replay-diverged" for r in M.aligned(epoch))


def test_block_emissions_handle_restore_gaps_bursts_and_finish(tmp_path: Path) -> None:
    from verity_vllm.store import emitted_pairs

    layout = Layout(tmp_path)
    path = layout.emitted(1)
    path.parent.mkdir()
    path.write_bytes(emitted_pairs(0, [3]) + emitted_pairs(5, [4, 5]) + emitted_pairs(7, [6]))

    def schedule(step):
        return NS(finished={1} if step == 8 else set(), step=NS(spans=[] if step == 8 else [NS(request=1)]))

    epoch = NS(layout=layout, _compiler=NS(scheduled=schedule))
    reader = M._Emissions(epoch)
    assert [reader.step(NS(step=i)) for i in range(4, 9)] == [{1: ()}, {1: (4, 5)}, {1: ()}, {1: (6,)}, {}]
    assert not reader.active
    reader = M._Emissions(epoch)
    reader.step(NS(step=4))
    with pytest.raises(Refused, match="skipped emitted step"):
        reader.step(NS(step=6))
    path.write_bytes(emitted_pairs(5, [4]) + emitted_pairs(4, [5]))
    with pytest.raises(Refused, match="out-of-order"):
        M._Emissions(epoch).step(NS(step=4))


def test_deferred_capture_closes_and_replays_on_a_warm_engine(tmp_path: Path) -> None:
    x = extensions(False)
    c, a = adapter(tmp_path, 3, x)
    epoch = a.begin_epoch()
    store = tmp_path / "store"
    recorder = plugin.Recorder(c, store, 3, {}, x.serving(BUILD), deferred=True)
    v = Vllm(c, x, recorder)
    v.add("warm", [7], 2)
    v.step()
    v.step()
    assert not v.requests and recorder.trace is None and not (store / "0").exists()
    store.mkdir(exist_ok=True)
    (store / "start").touch()
    v.add("timed", [5, 6], 2)
    (store / "start").unlink()
    v.step()
    v.step()
    with pytest.raises(Refused, match="epoch-open"):
        epoch.end_epoch()
    v.step()
    epoch.end_epoch()
    epoch.materialize_io(epoch.blocks)
    rows = M.aligned(epoch)
    assert {(r.step, r.rank) for r in rows} == {(s, q) for s in range(2) for q in range(3)}
    assert all(r.planned > 0 and r.aligned == r.planned and r.reason is None for r in rows)


@pytest.mark.parametrize("busy", ["requests", "batch"])
def test_deferred_capture_refuses_work_in_flight(tmp_path: Path, busy: str) -> None:
    x = extensions(False)
    c, _ = adapter(tmp_path, 1, x)
    store = tmp_path / "store"
    store.mkdir(exist_ok=True)
    v = Vllm(c, x, plugin.Recorder(c, store, 3, {}, x.serving(BUILD), deferred=True))
    if busy == "requests":
        v.add("warm", [7], 2)
    else:
        v.batch_queue = [object()]  # type: ignore[assignment]
    (store / "start").touch()
    with pytest.raises(Refused, match="drained engine"):
        v.step()
    assert not (store / "0").exists()


def test_deferred_capture_keeps_warm_cache_rows_on_all_ranks(tmp_path: Path) -> None:
    x = extensions(False)
    c, _ = adapter(tmp_path, 3, x)
    store = tmp_path / "store"
    store.mkdir(exist_ok=True)
    recorder = plugin.Recorder(c, store, 3, {}, x.serving(BUILD), deferred=True)
    v = Vllm(c, x, recorder)
    assert not recorder.due(v)
    block = v.pool.blocks[1]
    allocate = API.wrappers(recorder)["block-pool-new-blocks"](lambda pool: [block])
    allocate(v.pool)
    block._block_hash, block._block_hash_num_tokens = b"warm", ENGINE["block_size"]
    v.pool.cached_block_hash_to_block._cache[b"warm"] = block
    for rank, cache in enumerate(v.kv):
        cache[1].fill_(rank + 1)
    (store / "start").touch()
    assert recorder.due(v)
    recorder.boundary()
    layout = Layout(store / "0")
    state = B.read_boundary(layout, 0)
    assert state.rows == {1: 0}
    for rank, cache in enumerate(v.kv):
        assert list(B.read_rows(layout, state, rank)) == [((1,), 0, cache[1].numpy().tobytes())]
