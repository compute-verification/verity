"""A device's cuBLAS device pin: the `definitions/registry/device_pins/<device>.json` a Build naming that device reads
(`bf16_gemm_check.pinned_routes`), whose `conditions` hold a serving process on it (`bf16_gemm_check.route_departures`).  Its
routes and conditions are probed on the device by `verity-vllm device-pin probe` (`pipeline.device_pin_probe`)."""
from __future__ import annotations

from collections.abc import Callable
from typing import Any

from verity_vllm.options import UsageError
from verity_vllm.definitions.registry import bf16_gemm_check as BC


def probe(like: str, evidence: str, routes_at: Callable[[list[list[int]]], dict[str, Any]],
          facts_of_record: Callable[[], dict[str, Any]]) -> dict[str, Any]:
    """This device's pin at `like`'s probed shapes: its routes (`routes_at`, the shapes' probe) and the route conditions it ran
    under (`facts_of_record()["cublas"]`, read in this process); refused when a condition could not be read."""
    shapes = [[int(v) for v in k.split(",")] for k in BC.device_pin(like)["cublas"]]
    got = routes_at(shapes)
    seen = facts_of_record()["cublas"]
    env = seen["env"] if isinstance(seen.get("env"), dict) else {}
    conditions = {k: seen.get(k) for k in BC.ROUTE_CONDITIONS if k != "env"} | {"env": {v: env.get(v) for v in BC.ROUTE_CONDITIONS["env"]}}
    unread = {k: v for k, v in conditions.items() if v is None or (isinstance(v, str) and v.startswith("unavailable"))}
    if unread:
        raise UsageError(f"route conditions not read in this process: {unread}")
    if conditions["device"] != got["device"]:
        raise UsageError(f"the routes were probed on {got['device']!r}, the conditions read on {conditions['device']!r}")
    return {"device": got["device"], "compute_capability": conditions["compute_capability"], "sms": conditions["multiprocessors"],
            "versions": got["versions"], "evidence": {"cublas": evidence}, "conditions": conditions, "cublas": got["routes"]}


__all__ = ["probe"]
