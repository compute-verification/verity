"""Dispatch's table: closed over the cards' architectures, total over its keys, and resolving the supported
configuration's model."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import re
import tomllib
from pathlib import Path

import pytest
from op_circuits.evidence import entry
from op_circuits.registry.bf16_gemm_check import DEVICE_PINS

from verity_vllm.adapter import Adapter
from verity_vllm.configuration import Mode, load
from verity_vllm.errors import Refused
from verity_vllm.compiler.plan import registered
from verity_vllm.kernels.dispatch import CHOICES, TENSOR_CORE, Choice, DevicePin, NoKernel, Run
from verity_vllm.kernels.kernel import layouts
from verity_vllm.kernels.single import MXF8_GEMM, MXF8_LINEAR, UE8M0_ROWS
from verity_vllm.extensions import DEFAULT
from verity_vllm.model.describe import describe
from verity_vllm.model.architectures import ARCHITECTURES
from verity_vllm.model.weights import ScaleLayout

ROOT = Path(__file__).resolve().parents[3]
GLM = Path(__file__).resolve().parent / "fixtures" / "configs" / "GLM53.config.json"


def supported():
    c = load("glm53-fp8-b300-tp8-mtp5")
    data = GLM.read_bytes()
    c = dataclasses.replace(c, checkpoint=dataclasses.replace(c.checkpoint, config_sha512=hashlib.sha512(data).hexdigest()))
    return c, describe(data, c.checkpoint, c.world, 0, ARCHITECTURES)


def test_every_architecture_and_mode_states_every_key_once() -> None:
    """No two choices share a run; each architecture is a GPU data sheet's own spelling, and every architecture and
    mode states a choice for the same keys."""
    runs = [(c.architecture, c.mode, c.ops) for c in CHOICES]
    assert len(runs) == len(set(runs))
    sheets = {tomllib.loads(p.read_text()).get("arch") for p in (ROOT / "calibration/hardware/cards").glob("*.toml")}
    stated = {(c.architecture, c.mode): set() for c in CHOICES}
    for c in CHOICES:
        stated[(c.architecture, c.mode)].add(c.ops)
    assert {c.architecture for c in CHOICES} <= sheets and len({frozenset(v) for v in stated.values()}) == 1
    assert {(a, m) for a, m in stated} == {(a, m) for a in {a for a, _ in stated} for m in Mode}


def test_the_supported_configuration_resolves_and_holds_its_scales_as_deepgemm_reads_them() -> None:
    """GLM-5.3 on B300 resolves; its block-FP8 linear holds UE8M0 scale rows, and so do its regions."""
    c, model = supported()
    d = DEFAULT.dispatch(c, model)
    assert layouts(d.kernel(("linear", "fp8_block128"))) == {UE8M0_ROWS}
    name = "model.layers.40.self_attn.q_b_proj.weight_scale_inv"
    (region,) = (r for r in registered(d, [model]) if r.parameter == name)
    assert region.leaf_bits == 8


HALVES = ScaleLayout(name="halves", bits=16, leaves=lambda rows, cols, block: 2 * rows)


def test_a_kernels_scale_layout_sizes_its_weights_regions() -> None:
    c, model = supported()
    gemm = dataclasses.replace(MXF8_LINEAR, parts=(MXF8_LINEAR.parts[0], dataclasses.replace(MXF8_GEMM, scales=HALVES)))
    d = DEFAULT.with_(choices=[Choice(architecture=c.card.arch, mode=c.mode, ops=(("linear", "fp8_block128"),),
                                              kernel=gemm, evidence=())]).dispatch(c, model)
    name = "model.layers.40.self_attn.q_b_proj.weight_scale_inv"
    (region,) = (r for r in registered(d, [model]) if r.parameter == name)
    a = model.layers[40].attention
    assert (region.leaf_bits, region.leaves) == (16, 2 * a.heads * (a.nope + a.rope))  # type: ignore[union-attr]


def test_kernels_of_one_weight_reading_its_scales_in_two_layouts_are_refused() -> None:
    c, model = supported()
    both = dataclasses.replace(MXF8_LINEAR, parts=(dataclasses.replace(MXF8_GEMM, scales=HALVES), MXF8_GEMM))
    d = DEFAULT.with_(choices=[Choice(architecture=c.card.arch, mode=c.mode, ops=(("linear", "fp8_block128"),),
                                              kernel=both, evidence=())]).dispatch(c, model)
    with pytest.raises(Refused, match=r"no-kernel: .*\.weight: the kernels at .* read its scales in \['halves', "
                                      r"'ue8m0_rows'\]"):
        registered(d, [model])


def test_refusals_name_the_operation() -> None:
    """A choice holding no kernel is refused ``no-kernel`` naming the operation and its reason, at resolution or when
    a step asks for it."""
    c, model = supported()
    with pytest.raises(Refused) as e:
        DEFAULT.dispatch(dataclasses.replace(c, mode=Mode.BATCH_INVARIANT), model)
    assert e.value.reason == "no-kernel" and "batch-invariant" in e.value.detail
    with pytest.raises(Refused) as e:
        DEFAULT.dispatch(c, model).kernel(("sample", "seeded"))
    assert e.value.reason == "no-kernel" and "seeded" in e.value.detail
    assert all(c.why and ";" not in c.why for c in (x.kernel for x in CHOICES) if isinstance(c, NoKernel))


def test_a_bf16_kv_cache_resolves_its_cache_operations_by_the_caches_format() -> None:
    """An operation over the cache is keyed by the cache's format, and a bf16 cache's keys are rows of the table."""
    c, model = supported()
    with pytest.raises(Refused) as e:
        DEFAULT.dispatch(dataclasses.replace(c, kv_cache_dtype="bf16"), model)
    assert "no choice" not in e.value.detail


def test_the_supported_configuration_constructs_an_adapter(tmp_path: Path) -> None:
    """Every pin its kernels name, the canonical DSA top-k's included, is one serving arms at its vLLM build."""
    c, _ = supported()
    (tmp_path / "config.json").write_bytes(GLM.read_bytes())
    Adapter(c, tmp_path / "store", tmp_path, lambda h, conf, x: None, advice_bits=1,  # type: ignore[arg-type,return-value]
            extensions=DEFAULT)


def test_every_tensor_core_kernel_names_evidence_at_its_architectures_capability() -> None:
    """A row whose kernel runs a tensor-core step names runs or a device pin at its architecture's compute capability;
    no other row names any."""
    pins = [json.loads(f.read_text()) for f in DEVICE_PINS.glob("*.json")]
    for c in CHOICES:
        digits = re.fullmatch(r"sm_(\d+)a", c.architecture)
        assert digits, c.architecture
        cc = (int(digits[1][:-1]), int(digits[1][-1]))
        assert bool(c.evidence) == (any(op in TENSOR_CORE for op, _ in c.ops) and not isinstance(c.kernel, NoKernel)), c
        for e in c.evidence:
            if isinstance(e, Run):
                assert entry(e.property, cc, e.run), (c, e)
            else:
                assert isinstance(e, DevicePin)
                assert any(tuple(p["compute_capability"]) == cc and e.field in p["evidence"] for p in pins), (c, e)
