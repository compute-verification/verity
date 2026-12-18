"""Dispatch's table: closed over the cards' architectures, total over its keys, and resolving the supported
configuration's model."""

from __future__ import annotations

import dataclasses
import hashlib
import tomllib
from pathlib import Path

import pytest

from verity_vllm2.adapter import Adapter
from verity_vllm2.configuration import Mode, load
from verity_vllm2.errors import Refused
from verity_vllm2.kernels.dispatch import CHOICES, KEYS, Dispatch, NoKernel, needs
from verity_vllm2.kernels.kernel import Held, Operation, ScaleLayout
from verity_vllm2.model.describe import describe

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
    assert all(c.why for c in (x.kernel for x in CHOICES) if isinstance(c, NoKernel))


def test_every_key_a_bf16_kv_cache_needs_is_one_dispatch_states() -> None:
    """An operation over the cache is keyed by the cache's format, so a bf16 cache's needs are keys of the table."""
    c, model = supported()
    assert set(needs(dataclasses.replace(c, kv_cache_dtype="bf16"), model)) <= set(KEYS)


def test_the_supported_configuration_is_refused_for_the_pins_serving_cannot_arm(tmp_path: Path) -> None:
    """Its kernels name the two engine pins, which have no hook sites at its vLLM build: the adapter refuses before
    serving."""
    c, _ = supported()
    (tmp_path / "config.json").write_bytes(GLM.read_bytes())
    with pytest.raises(Refused) as e:
        Adapter(c, tmp_path / "store", tmp_path, lambda h, conf: None, advice_bits=1)  # type: ignore[arg-type,return-value]
    assert e.value.reason == "pin-missing"
    assert "captured-kv-writes" in e.value.detail and "topp-splits" in e.value.detail
