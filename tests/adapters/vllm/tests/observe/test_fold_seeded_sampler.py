"""vLLM V1's sampler on a seeded request sampled at a temperature (`patterns.seeded_sampler`): synthetic sample-phase events, the
draft-free sample and a verify step's bonus sample and rejection sampler, resolved against the pinned profile; and the
generator offset a seeded call reads and moves on, folded over two steps."""

from __future__ import annotations

import dataclasses

import pytest
from verity.circuits.defs import bind

from tests.observe.test_fold_synthetic import PATTERNS, REQ, Pat, toy_log, weight_field
from tests.observe.test_fold_synthetic import C as TOY_C
from tests.observe.test_patterns_synthetic import PROF, Builder, by_spec
from verity_vllm.check.match import recorded as R
from verity_vllm.definitions.registry import b1
from verity_vllm.definitions.registry import torch_sampler as TS
from verity_vllm.definitions.registry import torch_sampler_words as TW
from verity_vllm.observe.events import (
    RunHeader,
    SampleEnd,
    StepEnd,
    StepStart,
    ViewDesc,
)
from verity_vllm.observe.fold.fold import fold
from verity_vllm.observe.fold.patterns import ComputeGroup, members
from verity_vllm.observe.fold.patterns import seeded_sampler as SS
from verity_vllm.observe.fold.resolver import (
    Compute,
    Param,
    PerRow,
    Pieces,
    Profile,
    StepContext,
    Supplied,
    Transparent,
    Unsupported,
    generator_state,
    resolve_step,
)
from verity_vllm.observe.fold.tree import step_events

V = PROF.C["V"]
CUDA = "cuda:0"
B300 = {"name": "NVIDIA B300 SXM6 AC", "compute_capability": "10.3", "multi_processor_count": 148}
SAMPLED = {"seed": 1234, "temperature": 0.7, "top_p": 0.9, "top_k": 0}
INDEX = "aten::index.Tensor(Tensor self, Tensor?[] indices) -> Tensor"
TO_COPY = ("aten::_to_copy(Tensor self, *, ScalarType? dtype=None, Layout? layout=None, Device? device=None, bool? pin_memory=None, "
           "bool non_blocking=False, MemoryFormat? memory_format=None) -> Tensor")
DIV_ = "aten::div_.Tensor(Tensor(a!) self, Tensor other) -> Tensor(a!)"
SOFTMAX = "aten::softmax.int(Tensor self, int dim, ScalarType? dtype=None) -> Tensor"
EXPONENTIAL_ = "aten::exponential_(Tensor(a!) self, float lambd=1, *, Generator? generator=None) -> Tensor(a!)"
ARGMAX = "aten::argmax(Tensor self, int? dim=None, bool keepdim=False) -> Tensor"
CLONE = "aten::clone(Tensor self, *, MemoryFormat? memory_format=None) -> Tensor"
EQ = "aten::eq.Scalar(Tensor self, Scalar other) -> Tensor"
RAND = "aten::rand(SymInt[] size, *, ScalarType? dtype=None, Layout? layout=None, Device? device=None, bool? pin_memory=None) -> Tensor"
UNIFORM_ = "aten::uniform_(Tensor(a!) self, float from=0, float to=1, *, Generator? generator=None) -> Tensor(a!)"
RECIPROCAL = "aten::reciprocal(Tensor self) -> Tensor"
TOPP = {"_topp_sb_stats_kernel": {"BLOCK": 8192}, "_topp_sb_step_kernel": {"BLOCK": 2048, "F": 8, "NUM_ROUNDS": 5},
        "_topp_sb_mask_kernel": {"BLOCK": 8192, "F": 8, "NUM_ROUNDS": 5, "MASK_VALUE": float("-inf")}}
GEN = {"generator": {"$repr": "torch.Generator"}}


def f32(alloc, shape, offset=0, dtype="float32"):
    strides = (shape[1], 1) if len(shape) == 2 else (1,)
    return ViewDesc(alloc, offset, tuple(shape), strides, dtype, CUDA)


def header(sampling: dict, request: dict, known: int = 32) -> RunHeader:
    workload = {"requests": [{"request_id": "r0", "prompt_token_ids": list(range(known)), "max_tokens": 16, **request}],
                "sampling": sampling}
    return RunHeader("verity-capture/log/v1", "2026-09-16T00:00:00Z", "88e1b098d719", {"vllm": "d9105ea80", "gpu": B300},
                     {"repo": "HuggingFaceTB/SmolLM2-135M", "config": {}}, workload)


def _chain(b: Builder, rows: int, logits: ViewDesc, temp: ViewDesc, top_p: ViewDesc, base: int, S: int, clone: bool) -> ViewDesc:
    """The temperature, the top-p split pipeline and the softmax on the float32 widening (and, ``clone``, its copy) of ``logits``."""
    l32 = f32(base, (rows, V))
    b.leaf("aten._to_copy.default", TO_COPY, [logits], {"dtype": "torch.float32"}, outs=l32, phase="sample")
    if clone:
        copy = f32(base + 1, (rows, V))
        b.leaf("aten.clone.default", CLONE, [l32], outs=copy, phase="sample")
        l32 = copy
    b.leaf("aten.div_.Tensor", DIV_, [l32, temp], outs=l32, phase="sample")
    kernels = ["_topp_sb_stats_kernel"] + ["_topp_sb_step_kernel"] * 5 + ["_topp_sb_mask_kernel"]
    for r, k in enumerate(kernels):
        consts = {"HAS_K": False, "VOCAB_SIZE": V, "S": S, **TOPP[k]}
        args = {"LOGITS": l32, "K": l32, "P": top_p, **({"ROUND": r - 1} if k == "_topp_sb_step_kernel" else {}), **consts}
        b.triton(f"vllm.v1.sample.ops.topk_topp_triton.{k}", args, consts, [rows * S], 4, 3, phase="sample")
    probs = f32(base + 2, (rows, V))
    b.leaf("aten.softmax.int", SOFTMAX, [l32, -1, "torch.float32"], outs=probs, phase="sample")
    return probs


def sample_step(drafts: int = 0, unseeded: bool = False, temperature: float | None = None, known: int = 32):
    """One step of request `r0` at position 32 with ``drafts`` drafts: the bonus sample of its last logits row, then under drafting
    the rejection sampler on the rows before it."""
    n = drafts + 1
    rows = [("r0", 32 + j) for j in range(n)]
    input_ids = ViewDesc(300, 0, (n,), (1,), "int32", CUDA) if drafts else None
    start = StepStart(1, rows, [7] * n, [32 + j for j in range(n)], {"r0": 32 + n}, {"r0": 32}, {"r0": [0, 1, 2]}, 16,
                      [32 + j for j in range(n)], rows, list(range(n)), 1, n, n, input_ids, None, "decode")
    b = Builder(1)
    logits = ViewDesc(310, 0, (n, V), (V, 1), "bfloat16", CUDA)
    temp, top_p = f32(403, (1,)), f32(404, (1,))
    bonus = logits
    if drafts:
        bonus = ViewDesc(401, 0, (1, V), (V, 1), "bfloat16", CUDA)
        b.leaf("aten.index.Tensor", INDEX, [logits, [ViewDesc(320, 0, (1,), (1,), "int32", CUDA)]], outs=bonus, phase="sample")
    probs = _chain(b, 1, bonus, ViewDesc(403, 0, (1, 1), (1, 1), "float32", CUDA), top_p, 410, 32, False)
    q = f32(420, (1, V))
    gen = {} if unseeded else GEN
    b.leaf("aten.exponential_.default", EXPONENTIAL_, [f32(420, (V,))], gen, outs=f32(420, (V,)), phase="sample")
    b.leaf("aten.div_.Tensor", DIV_, [probs, q], outs=probs, phase="sample")
    sampled = ViewDesc(421, 0, (1,), (1,), "int64", CUDA)
    b.leaf("aten.argmax.default", ARGMAX, [probs, -1], outs=sampled, phase="sample")
    if drafts:
        target = ViewDesc(430, 0, (drafts, V), (V, 1), "bfloat16", CUDA)
        b.leaf("aten.index.Tensor", INDEX, [logits, [ViewDesc(321, 0, (drafts,), (1,), "int32", CUDA)]], outs=target, phase="sample")
        cu = ViewDesc(322, 0, (1,), (1,), "int32", CUDA)
        for out, src, to in ((f32(440, (drafts,)), temp, 1), (f32(441, (drafts,)), top_p, 0)):
            b.triton("vllm.v1.sample.rejection_sampler.expand_kernel", {"output_ptr": out, "input_ptr": src, "cu_num_tokens_ptr": cu,
                                                                        "replace_from": 0, "replace_to": to, "MAX_NUM_TOKENS": 128},
                     {"MAX_NUM_TOKENS": 128}, [1], 4, 3, phase="sample")
        b.leaf("aten.eq.Scalar", EQ, [temp, 0], outs=f32(460, (1,), dtype="bool"), phase="sample")
        u = f32(461, (drafts,), dtype="float64")
        b.leaf("aten.rand.default", RAND, [[drafts]], {"dtype": "torch.float64"}, outs=u, phase="sample")
        b.leaf("aten.uniform_.default", UNIFORM_, [u], GEN, outs=u, phase="sample")
        t_probs = _chain(b, drafts, target, ViewDesc(440, 0, (drafts, 1), (1, 1), "float32", CUDA), f32(441, (drafts,)), 450, 16, True)
        rq = f32(470, (1, V))
        b.leaf("aten.exponential_.default", EXPONENTIAL_, [rq], outs=rq, phase="sample")
        b.leaf("aten.exponential_.default", EXPONENTIAL_, [f32(470, (V,))], GEN, outs=f32(470, (V,)), phase="sample")
        inv_q = f32(471, (1, V))
        b.leaf("aten.reciprocal.default", RECIPROCAL, [rq], outs=inv_q, phase="sample")
        recovered, draft_ids = f32(472, (drafts,), dtype="int32"), f32(474, (drafts,), dtype="int32")
        drafted = {"cu_num_draft_tokens_ptr": cu, "draft_token_ids_ptr": draft_ids, "draft_probs_ptr": None, "target_probs_ptr": t_probs,
                   "vocab_size": V}
        b.triton("vllm.v1.sample.rejection_sampler.sample_recovered_tokens_kernel",
                 {"output_token_ids_ptr": recovered, **drafted, "inv_q_ptr": inv_q, "BLOCK_SIZE": 8192},
                 {"BLOCK_SIZE": 8192, "NO_DRAFT_PROBS": True, "USE_FP64_GUMBEL": False}, [1, drafts], 4, 3, phase="sample")
        b.events[-1] = dataclasses.replace(b.events[-1], src_sha=SS.RECOVERED_SRC_SHA)
        out = ViewDesc(473, 0, (1, n), (n, 1), "int32", CUDA)
        b.triton("vllm.v1.sample.rejection_sampler.rejection_random_sample_kernel",
                 {"output_token_ids_ptr": out, **drafted, "bonus_token_ids_ptr": sampled, "recovered_token_ids_ptr": recovered,
                  "uniform_probs_ptr": u, "is_greedy_ptr": f32(460, (1,), dtype="bool"), "max_spec_len": drafts,
                  "synthetic_conditional_rates_ptr": None},
                 {"NO_DRAFT_PROBS": True, "SYNTHETIC_MODE": False}, [1], 4, 3, phase="sample")
        b.events[-1] = dataclasses.replace(b.events[-1], src_sha=SS.RANDOM_SRC_SHA)
    sampling = {"greedy": False, "temperature": SAMPLED["temperature"], "top_p": SAMPLED["top_p"]}
    request = {**SAMPLED, **({"seed": None} if unseeded else {}), **({} if temperature is None else {"temperature": temperature})}
    events = [start, *b.events, SampleEnd(1, logits, [5] * n, sampled), StepEnd(1)]
    se = step_events(events)
    ctx = StepContext(header(sampling, request, known), start, se.sample, [], {}, PROF.C, PROF.PROFILE)
    return se, ctx, resolve_step(se, ctx)


def _gaps(res) -> list[str]:
    return [r.reason for r in res if isinstance(r, Unsupported)]


def test_a_seeded_sample_binds_the_chain_with_the_seed_and_the_generator_offset_as_inputs():
    se, ctx, res = sample_step()
    assert _gaps(res) == []
    specs = by_spec(res)
    assert {k: len(v) for k, v in specs.items()} == {
        f"F32RowDivBy_v1{{V={V}}}": 1, f"TopPMask_v2{{V={V},S=32}}": 1, f"SoftmaxF32RowWords_v1{{V={V}}}": 1,
        f"CurandExponentialRowWords_v1{{N={V},SMS=148,TPS=2048}}": 1, f"CurandOffsetAfterWords_v1{{N={V},SMS=148,TPS=2048}}": 1,
        f"F32RowDiv_v1{{V={V}}}": 1, f"F32ArgmaxNanFirstWords_v1{{V={V}}}": 1}
    numbers, = specs[f"CurandExponentialRowWords_v1{{N={V},SMS=148,TPS=2048}}"]
    move, = specs[f"CurandOffsetAfterWords_v1{{N={V},SMS=148,TPS=2048}}"]
    state = generator_state(ctx.header.workload, "r0")
    assert numbers.operands == (Param("seed", ("r0",)), Param("generator", ("r0",)))
    assert numbers.outputs == (PerRow(ViewDesc(420, 0, (1, V), (V, 1), "float32", CUDA)),)
    assert move.operands == (Param("generator", ("r0",)),) and move.outputs == (PerRow(state),)
    div, = specs[f"F32RowDivBy_v1{{V={V}}}"]
    mask, = specs[f"TopPMask_v2{{V={V},S=32}}"]
    assert div.operands[1].name == "temperature" and mask.operands[1].name == "top_p" and mask.operands[2].bits == 32
    argmax, = specs[f"F32ArgmaxNanFirstWords_v1{{V={V}}}"]
    assert argmax.outputs == (PerRow(ViewDesc(421, 0, (1, 1), (1, 1), "int64", CUDA)),) and argmax.attribution == (("r0", 32),)
    consumed = [i for r in res for i in r.consumed]
    assert sorted(consumed) == sorted(i for root in se.roots for i in root.ids())


def test_a_verify_step_folds_the_rejection_sampler_with_no_gap():
    _, ctx, res = sample_step(drafts=2)
    assert _gaps(res) == []
    specs = by_spec(res)
    counts: dict[str, int] = {}
    for k, v in specs.items():
        counts[k.split("{")[0]] = counts.get(k.split("{")[0], 0) + len(v)
    assert counts == {"F32RowDivBy_v1": 3, "TopPMask_v2": 3, "SoftmaxF32RowWords_v1": 2, "CurandExponentialRowWords_v1": 2,
                      "CurandOffsetAfterWords_v1": 2, "F32RowDiv_v1": 1, "F32ArgmaxNanFirstWords_v1": 1, "F32RowReciprocal_v1": 1,
                      "CurandUniformDoubleRowWords_v1": 1, "CurandOffsetAfterDoubleWords_v1": 1, "RecoveredTokenWords_v1": 2,
                      "RejectionRandomSampleWords_v1": 1}
    numbers, = specs["CurandUniformDoubleRowWords_v1{N=2,SMS=148,TPS=2048}"]
    move, = specs["CurandOffsetAfterDoubleWords_v1{N=2,SMS=148,TPS=2048}"]
    assert numbers.operands == (Param("seed", ("r0",)), Param("generator", ("r0",)))
    assert numbers.outputs == (PerRow(ViewDesc(461, 0, (1, 2), (2, 1), "float64", CUDA)),)
    assert move.outputs == (PerRow(generator_state(ctx.header.workload, "r0")),)
    first, second = specs[f"RecoveredTokenWords_v1{{V={V}}}"]
    assert [c.operands[0].view.offset for c in (first, second)] == [0, V] and first.operands[1].view.offset == 0
    assert [c.operands[2] for c in (first, second)] == [Pieces(((ViewDesc(300, p, (), (), "int32", CUDA),),)) for p in (1, 2)]
    assert [c.outputs[0].view.offset for c in (first, second)] == [0, 1]
    accept, = specs[f"RejectionRandomSampleWords_v1{{K=2,V={V}}}"]
    rows, us, drafts, recs, bonus = accept.operands
    assert rows.view.shape == (1, 2 * V) and us.view == ViewDesc(461, 0, (1, 2), (2, 1), "float64", CUDA)
    assert recs.view == ViewDesc(472, 0, (1, 2), (2, 1), "int32", CUDA) and bonus == Pieces(((ViewDesc(421, 0, (1,), (1,), "int64", CUDA),),))
    assert drafts == Pieces(((ViewDesc(300, 1, (), (), "int32", CUDA), ViewDesc(300, 2, (), (), "int32", CUDA)),))
    assert accept.outputs == (PerRow(ViewDesc(473, 0, (1, 3), (3, 1), "int32", CUDA)),)
    assert [c.attribution for c in specs[f"F32RowDivBy_v1{{V={V}}}"]] == [(("r0", 34),), (("r0", 32),), (("r0", 33),)]
    assert f"TopPMask_v2{{V={V},S=16}}" in specs
    noops = [r for r in res if isinstance(r, Transparent) and r.pattern == "sample.seeded" and r.effect == "noop"]
    assert len(noops) == 2 * 6 + 2 + 3       # the split kernels before each mask, expand_kernel twice, is_greedy, rand, the global exponential_


def test_a_prompt_chunks_discarded_sample_computes_its_numbers_and_leaves_the_generator_where_it_was():
    """The request holds 64 tokens and the step leaves 33 in the cache: vLLM discards the sample and rewinds the generator by
    the call's advance, so the numbers are computed from the offset and nothing writes it."""
    _, _, res = sample_step(known=64)
    assert _gaps(res) == []
    specs = by_spec(res)
    assert f"CurandExponentialRowWords_v1{{N={V},SMS=148,TPS=2048}}" in specs
    assert not [k for k in specs if k.startswith("CurandOffsetAfter")]
    assert TS.curand_launch(V, 148, 2048)[1] == 4


@pytest.mark.parametrize("unseeded,temperature,reason", [
    (True, None, "exponential_ from the rank's own generator: an unseeded request's numbers, which no input states"),
    (False, 1e-6, "a temperature below vLLM's eps but not 0: the sampler's where and expand_kernel's replace of 0 disagree on it"),
])
def test_what_no_input_states_is_refused(unseeded, temperature, reason):
    _, _, res = sample_step(unseeded=unseeded, temperature=temperature)
    assert reason in _gaps(res)


def test_a_greedy_header_leaves_the_sampler_to_the_greedy_patterns():
    from verity_vllm.observe.fold.patterns.seeded_sampler import SeededSampler

    se, _, _ = sample_step()
    ctx = StepContext(header({"greedy": True, "temperature": 0.0}, {}), se.start, se.sample, [], {}, PROF.C, PROF.PROFILE)
    assert all(SeededSampler().match(root, ctx) is None for root in se.roots)


def test_the_generator_offset_starts_fresh_and_carries_from_step_to_step():
    """Each step's sampled row moves request `r0`'s generator offset on: the first read, in a log from its arrival, a fresh
    generator's 0; the next step's, the first step's result; and in a log whose steps began before it, an input."""
    after = bind(TW.CurandOffsetAfterWords, N=8, SMS=1, TPS=256)

    def offset(node, ctx):
        if node.op != "aten.argmax.default" or node.phase != "sample":
            return None
        logits = node.args[0]
        select = Compute(bind(b1.TokenSelect, V=TOY_C["V"]), logits.shape[0], (PerRow(logits),), (PerRow(node.outs),), (node.id,), "sampler")
        move = Compute(after, 1, (Param("generator", (REQ,)),), (PerRow(generator_state(ctx.header.workload, REQ)),), (), "offset")
        return ComputeGroup(select.spec, select.rows, select.operands, select.outputs, select.consumed, hint="sampler", also=(move,))

    profile = Profile("toy", [*PATTERNS[:-1], Pat("argmax", offset)], dict(TOY_C), weight_field, False)
    r = fold(toy_log(), profile, strict=True)
    assert not r.errors and r.report.unsupported == 0
    moves = [m for m in r.instances if m["spec"] == after.id]
    consts = [m for m in r.instances if m.get("const") and m["name"].endswith("generator_offset")]
    assert [m["step"] for m in moves] == [0, 1] and [m["step"] for m in consts] == [0]
    nodes = r.body.nodes
    assert list(nodes[moves[1]["node"]].args[0].refs) == [("n", moves[0]["node"], 0)]
    assert list(nodes[moves[0]["node"]].args[0].refs) == [("n", consts[0]["node"], 0)]
    carried = fold(toy_log(), profile, strict=True, carried=True)
    assert [m for m in carried.instances if m.get("const") and m["name"].endswith("generator_offset")] == []
    assert dict(carried.params)["carried_64"].leaves == 1

    def stating(emitted: int) -> list:
        events = toy_log()
        i, h = next((i, e) for i, e in enumerate(events) if isinstance(e, RunHeader))
        reqs = [{**r, "emitted": emitted} if r["request_id"] == REQ else r for r in h.workload["requests"]]
        events[i] = dataclasses.replace(h, workload={**h.workload, "requests": reqs})
        return events

    arrived = fold(stating(0), profile, strict=True, carried=True)
    consts = [m for m in arrived.instances if m.get("const") and m["name"].endswith("generator_offset")]
    assert [m["step"] for m in consts] == [0] and dict(arrived.params)["carried_64"].leaves == 0
    held = fold(stating(3), profile, strict=True, carried=True)
    assert dict(held.params)["carried_64"].leaves == 1
    assert not [m for m in held.instances if m.get("const") and m["name"].endswith("generator_offset")]
    names = [name for name, _ in held.params]
    c64 = names.index("carried_64")
    assert held.generators == [{"param": c64, "leaf": 0, "request": REQ, "step": held.steps[0]["step"]}]
    stated = R.Held(held, None, frozenset({c64}), offsets={(c64, 0): 12})
    assert stated.of_run("p", c64, 0, 1).tolist() == [12]
    with pytest.raises(LookupError, match="carried"):
        R.Held(held, None, frozenset({c64})).of_run("p", c64, 0, 1)
    if "seed" in names:
        seed = next(r["seed"] for r in held.requests if r["request_id"] == REQ)
        assert stated.of_run("p", names.index("seed"), 0, 1).tolist() == [seed % (1 << 64)]
    with pytest.raises(Exception, match="generator|Unresolved|unresolved"):
        r = fold(stating(3), profile, strict=True)
        if r.errors or r.report.unsupported:
            raise RuntimeError(f"unresolved: {r.errors[:1]}")


def test_the_supplied_values_are_the_requests_under_registered_values():
    se, _, _ = sample_step()
    prof = dataclasses.replace(PROF.PROFILE, registered_values=True)
    sampling = {"greedy": False, "temperature": SAMPLED["temperature"], "top_p": SAMPLED["top_p"]}
    ctx = StepContext(header(sampling, SAMPLED), se.start, se.sample, [], {}, PROF.C, prof)
    res = resolve_step(se, ctx)
    ops = [m.operands[1] for r in res for m in members(r) if isinstance(m, Compute) and m.spec.base_id in ("F32RowDivBy_v1", "TopPMask_v2")]
    assert [(type(o), o.binding, o.name, o.request) for o in ops] == [(Supplied, "run", "temperature", "r0"), (Supplied, "run", "top_p", "r0")]
