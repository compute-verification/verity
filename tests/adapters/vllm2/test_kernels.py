"""The real kernels on GLM-5.3 at eight B300 ranks: rank 0's plan of a step of two requests, six rows each, deep in
their prompts, with five drafts. The frozen op circuits are made by ``fixtures/make_kernels.py``."""

from __future__ import annotations

import dataclasses
import hashlib
import json
from pathlib import Path

from verity.circuits.defs import bind
from verity_vllm2 import advice as A
from verity_vllm2.compiler.plan import EMPTY, Carry, Constant, plan_step
from verity_vllm2.configuration import load
from verity_vllm2.kernels.dispatch import Dispatch
from verity_vllm2.model.describe import describe

FIXTURES = Path(__file__).resolve().parent / "fixtures"
OLD = set(json.loads((FIXTURES / "kernels.json").read_text()))


def plan():
    c = load("glm53-fp8-b300-tp8-mtp5")
    data = (FIXTURES / "configs" / "GLM53.config.json").read_bytes()
    c = dataclasses.replace(c, capture_sizes=(), checkpoint=dataclasses.replace(
        c.checkpoint, config_sha512=hashlib.sha512(data).hexdigest()))
    models = tuple(describe(data, c.checkpoint, c.world, r) for r in range(c.world))
    requests = {r: A.Arrive(request=r, before_step=0, prompt_tokens=64, sampling=A.Sampling.GREEDY, seed=None)
                for r in (0, 1)}
    starts = {0: 76598, 1: 44886}
    step = A.Step(step=0, spans=tuple(A.Span(request=r, start=s, length=6) for r, s in starts.items()), cached={},
                  preempted=(), launch_tokens=12, accepted={0: 5, 1: 3})
    tokens = {(rank, r): {q: Constant(words=(0,), bits=32) for q in range(s, s + 6)}
              for rank in range(c.world) for r, s in starts.items()}
    return plan_step(Dispatch.of(c, models[0]), models, requests, step, 0, Carry(tokens=tokens, caches=EMPTY.caches))[0]


PLAN = plan()
CALLS = [call for planned in PLAN.launches[0] for call in planned.launch.calls]


def test_every_call_binds_its_definition_at_its_ports() -> None:
    """Each call's statics complete its Definition and its input ports are the Definition's parameters."""
    for call in CALLS:
        specialized = bind(call.definition, **call.statics)
        assert set(call.inputs) == {name for name, _ in specialized.signature()[0]}, specialized.id


def test_the_op_circuits_are_the_old_compilers_but_for_named_differences() -> None:
    """The Definitions and statics equal what the old compiler planned for this step but for: the query latent's norm,
    which B300 fuses into the cache write (`DsaRMSNorm`) and the plan states as its own norm; the verification
    (`Accept`), which the plan has no operation for; and the later draft passes, which this plan launches at two rows
    (no capture sizes), so their router takes the dot-product tier, and whose positions past the step's rows the old
    compiler did not plan."""
    ours = {bind(call.definition, **call.statics).id for call in CALLS}
    only_ours = {i for i in ours - OLD if not i.startswith(("DsaButterflyRowsPad_v1", "LlBf16DotprodGemm_v1",
                                                            "RMSNormCudaVector8_v1{N=2048"))}
    only_old = {i for i in OLD - ours if not i.startswith(("Accept_v1", "DsaRMSNorm_v1", "LlBf16SplitKGemm_v1"))}
    assert only_ours == set() and only_old == set()
    assert len(ours & OLD) == 76
