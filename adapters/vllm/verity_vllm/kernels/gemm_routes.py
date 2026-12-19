"""Which kernel computes a bf16 GEMM: the gate's by vLLM's `GateLinear` tables, and cuBLAS's route by shape on each
device, from the route scan (`cublas_routes.json`) and the device pins (`device_pins/`). A route is spelled as
`matmul.launch_statics` reads it."""

from __future__ import annotations

import json
from collections.abc import Mapping
from functools import cache
from pathlib import Path
from typing import Any

Route = dict[str, Any]

GATE_MAX_ROWS = 16
"""`GateLinear` runs ``ll_bf16_gemm`` up to this many rows, and cuBLAS past it."""

DOTPROD_MAX_ROWS, DOTPROD_MIN_DEPTH = 4, 2048
DOTPROD_LANES, DOTPROD_VECTOR = 128, 8
SPLIT_K, SPLIT_K_TILE, SPLIT_K_WARPS = 6, 256, 4

GATE_TABLES: Mapping[str, tuple[Mapping[tuple[int, int], Mapping[int, int]], Mapping[tuple[int, int], Mapping[int, int]]]] = {
    "sm90": ({(4096, 256): {1: 256, 3: 256}, (7168, 384): {1: 256, 2: 256}},
             {(4096, 256): {5: 8, 6: 8, 7: 8, 10: 8, 11: 8, 13: 8, 14: 8, 15: 8, 16: 8},
              (7168, 256): {8: 6},
              (6144, 256): {9: 8, 11: 8},
              (7168, 384): {6: 8, 7: 7, 8: 8, 9: 7, 10: 7, 11: 7, 12: 8, 13: 7, 14: 7, 15: 7, 16: 7}}),
    "sm100f": ({(6144, 256): {1: 256, 3: 256, 4: 256}},
               {(4096, 256): {5: 8, 8: 8, 9: 8}, (7168, 256): {14: 8}, (6144, 256): {9: 8, 12: 8, 16: 8},
                (7168, 384): {13: 7, 16: 7}}),
}
"""`LLBf16Gemm`'s tuned tables by tier: the dot-product kernel's lanes, then the split-K kernel's splits, each by the gate's
(depth, width) and the launch's rows; a launch in neither takes the default."""


def gate_route(tier: str, rows: int, depth: int, width: int) -> Route | None:
    """The ``ll_bf16_gemm`` kernel `GateLinear` launches for ``rows`` rows of a bf16 gate, or None past `GATE_MAX_ROWS`,
    where it calls cuBLAS."""
    if rows > GATE_MAX_ROWS:
        return None
    lanes, splits = GATE_TABLES[tier]
    if rows <= DOTPROD_MAX_ROWS or depth < DOTPROD_MIN_DEPTH:
        return {"kernel": "dotprod", "BS": lanes.get((depth, width), {}).get(rows, DOTPROD_LANES), "VEC": DOTPROD_VECTOR,
                "FMA": 1}
    return {"kernel": "ll_splitk", "SPLIT_K": splits.get((depth, width), {}).get(rows, SPLIT_K), "TILE_K": SPLIT_K_TILE,
            "WARPS": SPLIT_K_WARPS}


DEVICE_PINS = Path(__file__).with_name("device_pins")
"""A device's measured cuBLAS routes, one file a device, named as its driver reports it with ``_`` for a space:
``cublas`` the bf16-output route at each probed "rows,depth,width", ``cublas_f32out`` the f32-output one, and
``cublas_runs`` the ranges of rows a sample found one route over, as the scan spells them."""

SCAN = json.loads(Path(__file__).with_name("cublas_routes.json").read_text())
"""The scan of one device (``conditions.device``) over every row count: "<phase> <depth> <width>" to runs
[first rows, last rows, splits or null], null the serial chain."""

PIN_TABLES = {"linear": ("cublas", "linear"), "router": ("cublas_f32out", "f32out")}
"""A phase's point table and the name of its runs in a device pin."""


@cache
def _pin(device: str) -> Mapping[str, Any] | None:
    path = DEVICE_PINS / f"{device.replace(' ', '_')}.json"
    return json.loads(path.read_text()) if path.is_file() else None


def _of_run(runs: list[list[Any]], rows: int) -> Route | None:
    for first, last, splits in runs:
        if first <= rows <= last:
            return {"kernel": "nosplit"} if splits is None else {"kernel": "splitk", "SPLIT_K": splits}
    return None


def cublas_route(phase: str, rows: int, depth: int, width: int, device: str) -> Route | None:
    """cuBLAS's route for a ``phase`` ("linear": bf16 output; "router": f32 output) launch of ``rows`` rows on the device
    its driver names ``device``: the scan's on the scanned device, else the pin's at the shape, else its run holding
    ``rows``. None on a device with no pin and at a shape with no recorded route."""
    pin = _pin(device)
    if pin is None:
        return None
    scanned = device == SCAN["conditions"]["device"]
    points, runs = PIN_TABLES[phase]
    if scanned:
        route = _of_run(SCAN["routes"].get(f"{phase} {depth} {width}", []), rows)
        if route is not None or phase != "linear":
            return route
    return (pin.get(points, {}).get(f"{rows},{depth},{width}")
            or (None if scanned else _of_run(pin.get("cublas_runs", {}).get(f"{runs} {depth} {width}", []), rows)))
