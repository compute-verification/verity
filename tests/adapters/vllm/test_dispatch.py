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
from verity_vllm.extensions import DEFAULT
from verity_vllm.kernels.dispatch import CHOICES, KEYS, TENSOR_CORE, DevicePin, Dispatch, NoKernel, Run, needs
from verity_vllm.kernels.kernel import Held, Operation, ScaleLayout
from verity_vllm.model.describe import describe

ROOT = Path(__file__).resolve().parents[3]
GLM = Path(__file__).resolve().parent / "fixtures" / "configs" / "GLM53.config.json"


def supported():
    c = load("glm53-fp8-b300-tp8-mtp5")
    data = GLM.read_bytes()
    c = dataclasses.replace(c, checkpoint=dataclasses.replace(c.checkpoint, config_sha512=hashlib.sha512(data).hexdigest()))
    return c, describe(data, c.checkpoint, c.world, 0)


def test_every_architecture_and_mode_states_every_key_once() -> None:
    """No two choices share a key; each architecture is a GPU data sheet's own spelling, and each architecture and mode
    states a choice for every key."""
    keys = [(c.architecture, c.mode, c.operation, c.format) for c in CHOICES]
    assert len(keys) == len(set(keys))
    sheets = {tomllib.loads(p.read_text()).get("arch") for p in (ROOT / "calibration/hardware/cards").glob("*.toml")}
    for arch in {c.architecture for c in CHOICES}:
        assert arch in sheets
        for mode in Mode:
            assert {(c.operation, c.format) for c in CHOICES if (c.architecture, c.mode) == (arch, mode)} == set(KEYS)


def test_the_supported_configuration_resolves_and_holds_its_scales_as_deepgemm_reads_them() -> None:
    """Every (operation, format) GLM-5.3 needs on B300 has a kernel; its block-FP8 linear holds UE8M0 scale rows."""
    c, model = supported()
    d = Dispatch.of(c, model)
    assert all(key in d.kernels for key in needs(c, model))
    linear = d.kernel(Operation.LINEAR, "fp8_block128")
    assert isinstance(linear, Held) and linear.scales is ScaleLayout.UE8M0_ROWS


def test_refusals_name_the_operation() -> None:
    """A choice holding no kernel is refused ``no-kernel`` naming the operation and its reason, at resolution or when
    a step asks for it."""
    c, model = supported()
    with pytest.raises(Refused) as e:
        Dispatch.of(dataclasses.replace(c, mode=Mode.BATCH_INVARIANT), model)
    assert e.value.reason == "no-kernel" and "batch-invariant" in e.value.detail
    with pytest.raises(Refused) as e:
        Dispatch.of(c, model).kernel(Operation.SAMPLE, "seeded")
    assert e.value.reason == "no-kernel" and "seeded" in e.value.detail
    assert all(c.why and ";" not in c.why for c in (x.kernel for x in CHOICES) if isinstance(c, NoKernel))


def test_every_key_a_bf16_kv_cache_needs_is_one_dispatch_states() -> None:
    """An operation over the cache is keyed by the cache's format, so a bf16 cache's needs are keys of the table."""
    c, model = supported()
    assert set(needs(dataclasses.replace(c, kv_cache_dtype="bf16"), model)) <= set(KEYS)


def test_the_supported_configuration_is_refused_for_the_pins_serving_cannot_arm(tmp_path: Path) -> None:
    """Its DSA top-k names a pin no hook arms at its vLLM build: the adapter refuses before serving."""
    c, _ = supported()
    (tmp_path / "config.json").write_bytes(GLM.read_bytes())
    with pytest.raises(Refused) as e:
        Adapter(c, tmp_path / "store", tmp_path, lambda h, conf, x: None, advice_bits=1,  # type: ignore[arg-type,return-value]
                extensions=DEFAULT)
    assert e.value.reason == "pin-missing"
    assert e.value.detail.startswith("kernels name canonical-dsa-topk;")


@pytest.mark.parametrize("name, world", [("GLM53", 1), ("GLM53", 8), ("LLAMA32_1B", 1), ("LLAMA32_1B", 2)])
def test_needs_are_the_keys_of_the_models_programs(name: str, world: int) -> None:
    """What `Dispatch.of` resolves up front is what the plan's programs ask for, no more and no less."""
    from verity_vllm.compiler.plan import _head, draft_program, target_program

    data = GLM.with_name(f"{name}.config.json").read_bytes()
    c, _ = supported()
    c = dataclasses.replace(c, world=world, kv_cache_dtype="bf16" if name != "GLM53" else c.kv_cache_dtype,
                            drafting=c.drafting if name == "GLM53" else None,
                            checkpoint=dataclasses.replace(c.checkpoint, config_sha512=hashlib.sha512(data).hexdigest()))
    model = describe(data, c.checkpoint, world, 0)
    ops = [*target_program(model, c.kv_cache_dtype), *_head(model, Operation.SAMPLE, "greedy")]
    if c.drafting is not None:
        ops += [*draft_program(model, c.kv_cache_dtype, 1), *draft_program(model, c.kv_cache_dtype, 2),
                *_head(model, Operation.ACCEPT, "greedy"), *_head(model, Operation.DRAFT_SELECT, "greedy")]
    assert set(needs(c, model)) == {(o.operation, o.format) for o in ops}


def test_every_tensor_core_kernel_names_evidence_at_its_architectures_capability() -> None:
    """A row whose kernel runs a tensor-core step names runs or a device pin at its architecture's compute capability;
    no other row names any."""
    pins = [json.loads(f.read_text()) for f in DEVICE_PINS.glob("*.json")]
    for c in CHOICES:
        digits = re.fullmatch(r"sm_(\d+)a", c.architecture)
        assert digits, c.architecture
        cc = (int(digits[1][:-1]), int(digits[1][-1]))
        assert bool(c.evidence) == (c.operation in TENSOR_CORE and not isinstance(c.kernel, NoKernel)), c
        for e in c.evidence:
            if isinstance(e, Run):
                assert entry(e.property, cc, e.run), (c, e)
            else:
                assert isinstance(e, DevicePin)
                assert any(tuple(p["compute_capability"]) == cc and e.field in p["evidence"] for p in pins), (c, e)
