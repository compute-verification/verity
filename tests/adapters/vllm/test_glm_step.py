"""The circuit description of one planned GLM-5.3 step on the real configuration's eight ranks: one request's verified
token and five drafts at position 4096, launched at eight tokens, read against the state before the epoch."""

from __future__ import annotations

import dataclasses
import hashlib
from pathlib import Path

import pytest

from verity_vllm import advice as A
from verity_vllm.compiler import circuit as C
from verity_vllm.compiler import description as D
from verity_vllm.compiler.plan import EMPTY, Carry, Constant, plan_step
from verity_vllm.configuration import load
from verity_vllm.extensions import DEFAULT

START, ROWS, LAUNCH, PROMPT, KEYS = 4096, 6, 8, 64, 4097


def emitted(start: int, world: int = 8) -> C.Emitted:
    data = (Path(__file__).parent / "fixtures/configs/GLM53.config.json").read_bytes()
    c = load("glm53-fp8-b300-tp8-mtp5")
    c = dataclasses.replace(c, world=world, capture_sizes=(), checkpoint=dataclasses.replace(
        c.checkpoint, config_sha512=hashlib.sha512(data).hexdigest()))
    requests = {0: A.Arrive(request=0, before_step=0, prompt_tokens=PROMPT, sampling=A.Sampling.GREEDY, seed=None)}
    record = A.Step(step=0, spans=(A.Span(request=0, start=start, length=ROWS),), cached={}, preempted=(),
                    launch_tokens=LAUNCH, accepted={0: 3})
    tokens = {(rank, 0): {q: Constant(words=(0,), bits=32) for q in range(start, start + ROWS)} for rank in range(c.world)}
    dispatch = DEFAULT.resolve(c, data)
    plan = plan_step(dispatch, requests, record, 0, Carry(tokens=tokens, caches=EMPTY.caches))[0]
    held = C.Held(prompts={0: PROMPT}, before=frozenset({0}), written={})
    return C.circuit([plan], [A.Boundary(boundary=0, before_step=0)], dispatch.registered, held)


@pytest.fixture(scope="module")
def step() -> C.Emitted:
    return emitted(START)


def at(e: C.Emitted, template: str) -> int:
    """The first launch of rank 0 that applies ``template``."""
    return next(x.launch for x in e.description.instances if x.rank == 0 and x.template.startswith(template + "_v"))


def port(e: C.Emitted, path: tuple[int, ...], k: int) -> D.Port:
    return next(x.inputs[k] for x in e.description.instances if x.path == path)


def out(*path: int, start: int = 0, bits: int) -> D.Slice:
    return D.Slice(source=D.Output(instance=(0, *path), port=0), start=start, bits=bits)


def test_the_step_is_stated_whole_and_passes_the_structural_check(step: C.Emitted) -> None:
    """Every call row of every rank is an instance (Accept's five candidates are one), each port's slices make its
    bits (`description.check`, run by `circuit`), and every slot has its origin."""
    d = step.description
    assert len(d.instances) == 121_424 and {x.rank for x in d.instances} == set(range(8))
    assert set(d.origins.values()) == {D.Origin.REGISTERED, D.Origin.PRIOR, D.Origin.ADVICE}


def test_the_indexer_reads_its_keys_and_their_scales_as_the_fields_of_the_key_row(step: C.Emitted) -> None:
    """The logits of row 0 read the cached keys and, for this step's position, the key row's first field; its scales
    read the cached scales and the row's second field."""
    logits, row = at(step, "DsaMqaLogitsBlackwell"), at(step, "DsaIndexerKRow")
    keys, scales = port(step, (0, 0, logits, 0, 0), 2), port(step, (0, 0, logits, 0, 0), 3)
    assert keys == (D.Slice(source="prior/r0/indexer/0/0", start=0, bits=START * 1024), out(0, row, 2, 0, bits=1024))
    assert scales == (D.Slice(source="prior/r0/indexer_scales/0/0", start=0, bits=START * 32),
                      out(0, row, 2, 0, start=1024, bits=32))


def test_the_top_k_reads_the_logits_launch_and_counts_its_keys_at_the_size_class(step: C.Emitted) -> None:
    """Row 0's top-k reads its logits; its mask at the size class 6144 counts the 4097 keys, the logits buffer's rest
    being advice; its settings read the mask."""
    logits, top = at(step, "DsaMqaLogitsBlackwell"), at(step, "DsaTopKRow")
    assert top == logits + 1
    assert port(step, (0, 0, top, 0, 0), 0) == (out(0, logits, 0, 0, bits=KEYS * 32),)
    assert port(step, (0, 0, top, 1, 0), 0) == (out(0, logits, 0, 0, bits=KEYS * 32), D.Slice(
        source=f"advice/0.0.{top}.1.0/scores/1", start=0, bits=2047 * 32))
    assert port(step, (0, 0, top, 1, 0), 1) == (D.Slice(source=D.Literal(bits=32, value=KEYS), start=0, bits=32),)
    assert port(step, (0, 0, top, 2, 0), 0) == (out(0, top, 1, 0, bits=6144),)


def test_the_size_class_pad_is_advice_and_the_value_absorption_reads_every_rows_attention(step: C.Emitted) -> None:
    pad = at(step, "DsaButterflyRowsPad")
    absorb = next(x.launch for x in step.description.instances if x.rank == 0 and x.launch > pad and
                  x.template.startswith("BatchedGemm_v"))
    assert port(step, (0, 0, pad, 0, 0), 2) == (D.Slice(source=f"advice/0.0.{pad}.0.0/pad/0", start=0,
                                                         bits=2047 * 4608),)
    for r in range(ROWS):
        assert port(step, (0, 0, absorb, 0, r), 0) == (out(0, pad, 2 * r + 1, 0, bits=8 * 512 * 16),)


def test_a_row_of_at_most_top_k_keys_is_selected_by_its_length() -> None:
    """At position 100 every row's keys are fewer than top-k: its selection reads its keys, the position plus one."""
    e = emitted(100, world=1)
    short = at(e, "DsaTopKShortRow")
    for r in range(ROWS):
        assert port(e, (0, 0, short, r, 0), 0) == (D.Slice(source=D.Literal(bits=32, value=101 + r), start=0, bits=32),)
