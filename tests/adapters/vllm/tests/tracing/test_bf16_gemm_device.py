"""The bf16 GEMM rules read the pin of the device the Build answers for: a device with no pin is refused by name, an error out
of the rule's `applies` that ends the Build, never a reason that lets another rule or another card's pin bind the launch."""
from __future__ import annotations

import pytest

from op_circuits.registry import bf16_gemm_check as BC
from verity_vllm.dispatch import targets
from verity_vllm.dispatch.cublas_default import active_device_name
from verity_vllm.tracing.rules.bindings import bf16_gemm
from verity_vllm.tracing.rules.bindings.observations import clear_observations, observe_device_name
from verity_vllm.dispatch.target_profile import TargetProfile

#: a captured f32-output launch: the scan's split-K route at M 17
LAUNCH = (17, 6144, 256)
SERVED = TargetProfile(compute_capability=(9, 0), num_sms=132, batch_invariant=False)


@pytest.fixture(autouse=True)
def _clean():
    clear_observations()
    yield
    clear_observations()


def test_the_h200_and_a_build_naming_no_device_bind_the_captured_route():
    clear_observations()
    unnamed = bf16_gemm.f32out_route(SERVED, *LAUNCH, active_device_name())
    observe_device_name(BC.ROUTE_CONDITIONS["device"])
    assert bf16_gemm.f32out_route(SERVED, *LAUNCH, active_device_name()) == unnamed == ("router", "cublas_splitk_gemm_f32out", {"SPLIT_K": 4})


@pytest.mark.parametrize("device", ["NVIDIA H100 80GB HBM3", "NVIDIA B300"])
def test_a_device_with_no_pin_is_refused_by_name(device):
    observe_device_name(device)
    with pytest.raises(KeyError, match=f"no device pin {device.replace(' ', '_')}.json in device_pins/"):
        bf16_gemm.f32out_route(SERVED, *LAUNCH, active_device_name())


def test_a_target_registering_no_router_tiers_is_refused_by_name():
    served_rtx = TargetProfile(compute_capability=(12, 0), num_sms=188, batch_invariant=False)
    with pytest.raises(targets.UnregisteredTarget, match=r"no registered router_gemm kernel on blackwell_consumer \(cc 12\.0"):
        bf16_gemm.f32out_route(served_rtx, *LAUNCH, active_device_name())
