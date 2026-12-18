"""[ov-sampling] the B1 (Qwen2.5-1.5B) sampling workloads and the per-request variant (mixed batch) of the SHARED-CODE
`load_workload` / `sampling_params` change.  The adapter imports torch, so the pure functions are exec'd from source."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from verity_vllm.check.workloads import workload_file

PROFILES = Path(__file__).resolve().parents[5] / "adapters" / "vllm" / "workloads"
B1 = ["temp07", "topk50", "topp09", "topk50_topp09", "n2", "2req_seeds", "noseed", "combo", "mixed"]


@pytest.mark.parametrize("name", B1)
def test_b1_sampling_workloads_schema(name):
    doc = json.loads(workload_file(PROFILES / f"workload_b1_sampling_{name}.json").read_text())
    assert doc["case"] == "B1" and doc["model"] == "Qwen/Qwen2.5-1.5B"
    assert doc["sampling"]["variant"] in doc["variants"] and doc["variants"]["greedy"]["temperature"] == 0.0
    base = json.loads(workload_file(PROFILES / "workload_qwen15_32x16_1req.json").read_text())["requests"][0]["prompt_token_ids"]
    for r in doc["requests"]:
        assert r["prompt_token_ids"] == base and r["max_tokens"] == 16 and "accepted_token_ids" not in r
        if "variant" in r:
            assert r["variant"] in doc["variants"]
    ids = [r["request_id"] for r in doc["requests"]]
    assert len(set(ids)) == len(ids)










# ---------------------------------------------------------------------------------------------------------
# registry Definition `GumbelArgmaxBf16_v1` (torch-free): the circuit against the NumPy libdevice oracle
# ---------------------------------------------------------------------------------------------------------


def _program_output_gate(P):
    """The composite returns `step[0][1]`: the `idx` slot of the last scan step's state (y, idx, count)."""
    steps = [c for c in P.circuit.root_calls() if not c.is_primitive and c.fn.name == "GumbelArgmaxStep"]
    return steps[-1].returns[1]


def _evaluate_gumbel(V: int, seed: int, pos: int, words: list[int]) -> int:
    from verity.circuits import Program, bind
    from verity.circuits.evaluation.reference import evaluate_region

    from op_circuits.registry.sampling import GumbelArgmaxBf16
    P = Program(bind(GumbelArgmaxBf16, V=V, SEED=seed, POS=pos))
    C = P.circuit
    gates = [g for _, _, g in P.input_coll(0).refs]
    assert len(gates) == V
    t = dict(zip(gates, words))
    evaluate_region(C, C[0:C.size], t)
    return int(t[_program_output_gate(P)])


def _oracle(V: int, seed: int, pos: int, words: list[int]) -> int:
    import numpy as np

    from tests.engine.gumbel_oracle import gumbel_noise_exact
    logits = (np.asarray(words, dtype=np.uint32) << 16).view(np.float32)
    y = logits + gumbel_noise_exact(seed, pos, V)      # f32 add, round-to-nearest (the kernel's `logits + gumbel`)
    return int(np.argmax(y))                            # lowest index on ties, like the kernel's block-max scan


@pytest.mark.parametrize("seed,pos", [(0, 0), (12345, 3), (2**63 - 1, 17), (0xDEADBEEF, 1)])
def test_gumbel_argmax_definition_matches_the_libdevice_oracle(seed, pos):
    import numpy as np
    rng = np.random.default_rng(seed % 1000 + pos)
    V = 96
    mag = rng.integers(0x3E00, 0x4100, size=V)                          # bf16 magnitudes in [0.125, 4)
    words = [int(w) | (0x8000 if s else 0) for w, s in zip(mag, rng.random(V) < 0.3)]   # ~30% negative
    assert _evaluate_gumbel(V, seed, pos, words) == _oracle(V, seed, pos, words)


def test_gumbel_argmax_definition_is_a_function_of_the_seed_and_position():
    words = [0x3F80] * 32                                              # all-equal logits: the noise alone decides
    a, b, c = (_evaluate_gumbel(32, s, p, words) for s, p in [(1, 0), (2, 0), (1, 1)])
    assert a == _oracle(32, 1, 0, words) and b == _oracle(32, 2, 0, words) and c == _oracle(32, 1, 1, words)
    assert len({a, b, c}) > 1


# ---------------------------------------------------------------------------------------------------------
# recognizer `sample.gumbel_argmax` on the synthetic gumbel decode step (SmolLM2 geometry, pinned profile + ours)
# ---------------------------------------------------------------------------------------------------------


def _lane_ctx(events, start, sampling, seed=None, sample=None):
    import dataclasses

    from tests.observe import test_patterns_synthetic as S
    from verity_vllm.observe.fold.profiles.gen_ov_sampling_patterns import (
        ov_sampling_patterns,
    )
    from verity_vllm.observe.fold.resolver import StepContext
    hdr = S.header(sampling)
    if seed is not None:
        hdr.workload["requests"][0]["seed"] = seed
    prof = dataclasses.replace(S.PROF.PROFILE, patterns=ov_sampling_patterns(S.C) + list(S.PROF.PROFILE.patterns))
    roots: dict = {}
    for r in S.weights_roots():
        roots.setdefault(r.view.alloc, []).append(r)
    return StepContext(hdr, start, sample, [], roots, S.C, prof)


SAMPLED = {"greedy": False, "temperature": 1.0, "top_p": 1.0, "top_k": 0, "logprobs": None, "seed": None}


def test_seeded_gumbel_row_is_one_gumbel_argmax_compute():
    from tests.observe import test_patterns_synthetic as S
    from verity_vllm.observe.fold.resolver import (
        Compute,
        PerRow,
        Unsupported,
        resolve_step,
    )
    from verity_vllm.observe.fold.tree import step_events
    events, start = S.decode_step(sampler="gumbel")
    se = step_events(events)
    res = resolve_step(se, _lane_ctx(events, start, SAMPLED, seed=4242))
    assert not [r for r in res if isinstance(r, Unsupported)], [r for r in res if isinstance(r, Unsupported)]
    cs = [m for r in res for m in S.members(r) if isinstance(m, Compute) and m.spec.name == "GumbelArgmaxBf16"]
    assert len(cs) == 1
    c = cs[0]
    assert c.spec.id == f"GumbelArgmaxBf16_v1{{V={S.V},SEED=4242,POS=32}}"
    assert c.operands == (PerRow(S.bf(310, (1, S.V))),) and c.outputs == (PerRow(S.i64(311, (1, 1))),)
    assert c.pattern == "ov_sampling.gumbel_token_sample" and c.attribution == (("r0", 32),)
    assert "_gumbel_sample_kernel" in c.kernels
    by_op = {root.op: r for root, r in zip(se.roots, res)}
    assert by_op["vllm.v1.worker.gpu.sample.gumbel._gumbel_sample_kernel"].effect == "noop"
    assert by_op["aten.argmax.default"].effect == "noop"
    assert "TokenSelect_v1" not in " ".join(S.by_spec(res))


def test_greedy_rows_are_left_to_the_pinned_token_select():
    from tests.observe import test_patterns_synthetic as S
    from verity_vllm.observe.fold.resolver import Unsupported, resolve_step
    from verity_vllm.observe.fold.tree import step_events
    events, start = S.decode_step(sampler="gumbel")
    se = step_events(events)
    res = resolve_step(se, _lane_ctx(events, start, S.GREEDY, sample=se.sample))
    assert not [r for r in res if isinstance(r, Unsupported)]
    assert list(S.by_spec(res)) .count(f"TokenSelect_v1{{V={S.V}}}") == 1
    assert not [k for k in S.by_spec(res) if k.startswith("GumbelArgmax")]


def test_unseeded_sampled_row_is_unsupported_not_a_constant():
    from tests.observe import test_patterns_synthetic as S
    from verity_vllm.observe.fold.resolver import Unsupported, resolve_step
    from verity_vllm.observe.fold.tree import step_events
    events, start = S.decode_step(sampler="gumbel")
    se = step_events(events)
    res = resolve_step(se, _lane_ctx(events, start, SAMPLED, seed=None))
    uns = [r for r in res if isinstance(r, Unsupported)]
    assert uns and uns[0].op.endswith("_gumbel_sample_kernel") and "unseeded" in uns[0].reason
    assert not [k for k in S.by_spec(res) if k.startswith("GumbelArgmax") or k.startswith("TokenSelect")]


@pytest.mark.parametrize("sampling,needle", [
    ({**SAMPLED, "temperature": 0.7}, "temperature"),
    ({**SAMPLED, "top_k": 50}, "top_k/top_p"),
    ({**SAMPLED, "top_p": 0.9}, "top_k/top_p"),
])
def test_filtered_or_tempered_rows_are_unsupported(sampling, needle):
    from tests.observe import test_patterns_synthetic as S
    from verity_vllm.observe.fold.resolver import Unsupported, resolve_step
    from verity_vllm.observe.fold.tree import step_events
    events, start = S.decode_step(sampler="gumbel")
    se = step_events(events)
    res = resolve_step(se, _lane_ctx(events, start, sampling, seed=1))
    uns = [r for r in res if isinstance(r, Unsupported)]
    assert uns and uns[0].op.endswith("_gumbel_sample_kernel") and needle in uns[0].reason
    assert not [k for k in S.by_spec(res) if k.startswith("GumbelArgmax")]


def test_tempered_row_is_gumbel_argmax_temp_over_the_bf16_source():
    """A `_temperature_kernel` launch on the float32 widening ahead of the sampler (T=0.7): the launch is a claimed noop and
    the sampled row is `GumbelArgmaxTempBf16_v1{V,SEED,POS,T}` over the bf16 logits (T = the request's temperature, fp32 bits)."""
    import numpy as np

    from tests.observe import test_patterns_synthetic as S
    from verity_vllm.observe.events import TritonLaunch
    from verity_vllm.observe.fold.resolver import (
        Compute,
        PerRow,
        Unsupported,
        resolve_step,
    )
    from verity_vllm.observe.fold.tree import step_events
    events, start = S.decode_step(sampler="gumbel", f32_logits=True)
    k = next(i for i, e in enumerate(events) if isinstance(e, TritonLaunch) and e.fn.endswith("_gumbel_sample_kernel"))
    g = events[k]
    l32 = g.args["logits_ptr"]
    assert l32.dtype == "float32"
    temp = TritonLaunch(g.id - 1 + 500000, None, g.step, "sample", "vllm.v1.worker.gpu.sample.gumbel._temperature_kernel", "sha",
                        {"logits_ptr": l32, "temperature_ptr": g.args["temp_ptr"], "expanded_idx_mapping_ptr": g.args["expanded_idx_mapping_ptr"],
                         "logits_stride": S.V, "vocab_size": S.V, "BLOCK_SIZE": 8192}, {"BLOCK_SIZE": 8192}, [1, 6], 4, 3, 7)
    events = events[:k] + [temp] + events[k:]
    se = step_events(events)
    res = resolve_step(se, _lane_ctx(events, start, {**SAMPLED, "temperature": 0.7}, seed=1))
    assert not [r for r in res if isinstance(r, Unsupported)], [r for r in res if isinstance(r, Unsupported)]
    cs = [m for r in res for m in S.members(r) if isinstance(m, Compute) and m.spec.name.startswith("GumbelArgmax")]
    assert len(cs) == 1
    tb = int(np.float32(0.7).view(np.uint32))
    assert cs[0].spec.id == f"GumbelArgmaxTempBf16_v1{{V={S.V},SEED=1,POS=32,T={tb}}}"
    assert cs[0].operands == (PerRow(S.bf(310, (1, S.V))),)          # the bf16 logits, not the float32 quotient
    by_op = {root.op: r for root, r in zip(se.roots, res)}
    t = by_op["vllm.v1.worker.gpu.sample.gumbel._temperature_kernel"]
    assert t.effect == "noop" and t.kernels == ("_temperature_kernel",)
    # without the temperature launch the same header is refused: nobody divided
    res2 = resolve_step(step_events(events[:k] + events[k + 1:]), _lane_ctx(events, start, {**SAMPLED, "temperature": 0.7}, seed=1))
    uns = [r for r in res2 if isinstance(r, Unsupported)]
    assert uns and "non-unit temperature" in uns[0].reason


def test_gumbel_argmax_temp_definition_matches_the_div_full_oracle():
    """div.full.f32 quotient (F32Mul(DivFullScaleA(x,T), DivFullRcp(T))) + noise, lowest-index argmax."""
    import numpy as np
    from verity.circuits import Program, bind
    from verity.circuits.evaluation.reference import evaluate_region

    from tests.engine.gumbel_oracle import gumbel_noise_exact
    from op_circuits.registry import prims as P
    from op_circuits.registry.sampling import GumbelArgmaxTempBf16
    V, seed, pos = 80, 11, 5
    for T in (0.7, 1.3):
        tb = int(np.float32(T).view(np.uint32))
        rng = np.random.default_rng(int(T * 10))
        mag = rng.integers(0x3E00, 0x4100, size=V)
        words = [int(w) | (0x8000 if s else 0) for w, s in zip(mag, rng.random(V) < 0.3)]
        Pg = Program(bind(GumbelArgmaxTempBf16, V=V, SEED=seed, POS=pos, T=tb))
        C = Pg.circuit
        t = dict(zip([g for _, _, g in Pg.input_coll(0).refs], words))
        evaluate_region(C, C[0:C.size], t)
        steps = [c for c in C.root_calls() if not c.is_primitive and c.fn.name == "GumbelArgmaxTempStep"]
        rcp: np.float32 = np.uint32(P.DivFullRcp.evaluate(tb)).view(np.float32)
        x = (np.asarray(words, dtype=np.uint32) << 16).view(np.float32)
        y = (x * rcp).astype(np.float32) + gumbel_noise_exact(seed, pos, V)
        assert int(t[steps[-1].returns[1]]) == int(np.argmax(y))
