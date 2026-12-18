"""vLLM's default cuBLAS route at a bf16 GEMM: the device whose route pin a Build reads (`observe_device_name`), and an
f32-output ``torch.mm``'s route family and route (`f32out_phase`, `f32out_route`)."""
from __future__ import annotations

from op_circuits.registry import bf16_gemm_check
from verity_vllm.dispatch import targets

_DEVICE: dict[str, str | None] = {"name": None}


def observe_device_name(name: str | None) -> None:
    """The device the Build answers for (vLLM's `current_platform.get_device_name()`: the declared one, else the host's), whose
    cuBLAS device pin the bf16 GEMM routes read (`bf16_gemm_check.default_cublas_route`); None: the route scan's device (`ROUTE_CONDITIONS["device"]`)."""
    _DEVICE["name"] = name


def active_device_name() -> str | None:
    return _DEVICE["name"]


def f32out_phase(K: int, N: int) -> str:
    """The captured route family of a bf16 -> f32 ``torch.mm(x, W.T, out_dtype=float32)`` at (K, N): ``"f32out"``, a direct call,
    when the shape has captured routes of its own, else ``"router"``, `GateLinear`'s cuBLAS tier, which vLLM dispatches only past
    its cuteDSL tiers.  The two families' captured shapes are disjoint, so a shape binds only in the family it was captured in."""
    return "f32out" if f"f32out {K} {N}" in bf16_gemm_check.CUBLAS_ROUTES["routes"] else "router"


def f32out_route(target, M: int, K: int, N: int, device: str | None) -> tuple[str, str, dict[str, int]] | str:
    """``aten.mm.dtype(x [M,K], W.T, float32)`` at M launch tokens on `target` (a `TargetProfile`) under ``device``'s route pin
    (`bf16_gemm_check.default_cublas_route`): its route family (`f32out_phase`), the role it binds and the route's statics, or
    why vLLM runs no captured cuBLAS route there."""
    phase = f32out_phase(K, N)
    kernel, _ = targets.router_gemm_tier(target, M, K, N)
    if phase == "router" and kernel != "cublas":
        return f"vLLM dispatches the {kernel} tier at M={M}, K={K}, N={N}, not aten.mm.dtype"
    route = bf16_gemm_check.default_cublas_route(phase, M, K, N, device)
    if route is None:
        return f"no captured vLLM-default cuBLAS {phase} route for M={M}, K={K}, N={N}"
    return phase, "cublas_splitk_gemm_f32out" if route[0] == "splitk" else "cublas_gemm_f32out", route[1]
