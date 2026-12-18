"""`verity-vllm device-pin probe`: this device's cuBLAS device pin (`pipeline.device_pin`), its routes probed here
(`served.probe_routes`) under the route conditions this process reads (`engine_facts_of_record`).  Run it on the device under
the environment it serves in."""
from __future__ import annotations

import json
from dataclasses import dataclass, field

from verity_vllm.options import option
from verity_vllm.definitions.registry.bf16_gemm_check import ROUTE_CONDITIONS
from verity_vllm.log import write
from verity_vllm.pipeline import device_pin


@dataclass(frozen=True, kw_only=True)
class ProbeOptions:
    like: str = option("--like", default=ROUTE_CONDITIONS["device"],
                       help="the pinned device whose shapes are probed (the name its pin is filed under; default the route scan's)")
    out: str = option("--out", help="the pin's path (definitions/registry/device_pins/<device>.json registers it)")
    evidence: str = option("--evidence", help="the run that probes (its run id), the pin's evidence.cublas")
    cmd: str = field(default="probe", init=False)


COMMANDS = {"probe": ProbeOptions}


def main(a: ProbeOptions) -> int:
    from verity_vllm.acquire.served import probe_routes
    from verity_vllm.check.replay.driver import engine_facts_of_record

    pin = device_pin.probe(a.like, a.evidence, probe_routes, engine_facts_of_record)
    with open(a.out, "w") as f:
        f.write(json.dumps(pin, indent=1) + "\n")
    write(f"[device-pin] {pin['device']}: {len(pin['cublas'])} routes at {a.like}'s shapes -> {a.out}")
    return 0


__all__ = ["COMMANDS", "main"]
