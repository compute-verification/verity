"""numpy models of GLM-5.3's and DeepSeek-V4-Pro's bf16 GEMMs on sm_90, the arithmetic `ll_bf16` and `cublas_bf16` compute, and
vLLM d9105ea80's choice of kernel for the MoE gate (`GateLinear.forward`, `LLBf16Gemm.dispatch`):

* `gate_rows`: x (M, K) bf16 against the gate's W (N, K) -> f32 words (M, N); M <= 16 is `ll_bf16_gemm` (`dispatch_sm90`), past
  it cuBLAS's ``torch.mm(x, W.T, out_dtype=float32)`` (`f32out_rows`);
* `dotprod_rows`: `LlBf16DotprodGemm_v1` per token row: BS lane chains from +0 (FFMA, or FMUL then FADD) over `dotprod_rounds`,
  each warp's butterfly, then the warp sums in order from +0; `skinny_rows`: `SkinnyGemm_v1`, those words rounded to bf16
  (vLLM's GLM low-latency plan on cc 10.3: GLM-5.3's MTP eh_proj at 1 to 3 tokens);
* `splitk_rows`: `LlBf16SplitKGemm_v1{DOT=HopperBF16WgmmaDot16_v1}` per token row: each (cluster rank, MMA warp)'s k16 blocks
  ascend, so its chain is `DotBf16` over those columns (`mla_check.dot_chain`), then the warps' and the ranks' ordered sums;
* `f32out_rows`: `GemmF32Out_v1{DOT=HopperBF16WgmmaDot16_v1}` (also DeepSeek-V4-Pro's compressor GEMMs); `linear_rows`: core's
  `Gemm_v2` (lm_head, GLM-5.3's indexer `wk_weights_proj`, DeepSeek-V4-Pro's `weights_proj`); `bmm_rows`: `BatchedGemm_v1`,
  `mla_check.bmm_rows`;
* `cublas_splitk_rows`: cuBLAS 12.9.1's H200 route in `cublas_bf16`: equal 64-element-aligned contiguous chunks, a final
  remainder, f32 partials and a serial increasing-order f32 reduction. `default_cublas_route` reads the selected route at
  every launch to `CUBLAS_ROUTES["m_max"]` tokens out of `cublas_routes.json`, the capture's scan over M
  (`glm53_bf16_gemm_capture_gpu.scan_routes`), in which `fit_cublas_split_k` names the split counts whose route computes a
  launch's observed words exactly, so the split count is read out of the words (Kineto reports grid.z = 1 for these launches,
  so no profile field carries it).  Any other model's bf16-output routes are the cc 9.0 device pin's (`pinned_routes`,
  `device_pins/`), measured by the served Build's probe (`probe_routes`), which the predicted served Program reads too.  The routes hold
  under the scan's conditions only (`ROUTE_CONDITIONS`): `route_departures` names how a serving process's facts differ, which a
  Commit's verdict, TP1's and each TP rank's, refuses for a Program that binds one of the `ROUTE_DEFINITIONS`
  (`check.cublas_route_pin`).  So a torch or cuBLAS upgrade in the serving venv refuses every such Program until the scan
  reruns under it, on an H200 with the serving venv's python: one `tests/properties/glm53_bf16_gemm_capture_gpu.py --scan-run
  --served-default --scan-m LO:HI` process per model of `glm53,dsv4-pro`, phase of `linear,f32out,router` and M range,
  the ranges tiling 1:HI (the router's from 17; HI the largest launch served, which becomes `m_max`), then its
  `--write-routes` over their scan.json files, which writes `cublas_routes.json` under that run's record (`CUBLAS_ROUTES["run_record"]`, which `evidence_runs/cublas_route_scan/h200-sxm-141gb/default.json`
  names too) and refuses a gap, an overlap or two scans' conditions that differ.  A shape another capture scans under the same
  conditions (GLM-5.3's MTP eh_proj, `glm53_mtp_eh_proj_capture_gpu --add-routes`) is added after, under its own run record
  (`CUBLAS_ROUTES["route_records"]`);
* the cc 12.0 routes beside it: `cublas_splitk_rows(partial="bf16")` (a bf16 workspace), `cublas_aligned_splitk_rows` (the
  same over grid.z slices at an alignment, each slice's k-tiles residue first, with a bf16 or an f32 workspace),
  `cublas_serial_splitk_rows` and `cublas_serial_aligned_rows` (slices meeting through the bf16 output) and
  `cublas_gemv_rows` (M = 1 gemvx lanes); `cublas_route_rows` is a device pin route's twin, and `cublas_routes_at` with
  `route_probe_rows` what the probe tells apart.

NaN payloads are not part of any comparison (`mla_check._words_equal`): the GPU's FFMA and FADD write 0x7FFFFFFF, numpy keeps
an operand's.
"""
from __future__ import annotations

import json
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np

from verity_vllm.definitions.numerics import derived_rows as DR
from verity_vllm.definitions.registry import cublas_bf16 as CB
from verity_vllm.definitions.registry import mla_check as MK

U32 = np.uint32
WARP = 32
#: `LLBf16Gemm`'s defaults and its sm_90 tables by gate (K, N), vLLM d9105ea80 `cute_dsl/ll_bf16.py`
DOTPROD_MAX_M, DOTPROD_BS, DOTPROD_VEC = 4, 128, 8
SPLITK_DEFAULT, SPLITK_TILE_K, SPLITK_WARPS = 6, 256, 4
SM90_DOTPROD_BS = {(4096, 256): {1: 256, 3: 256}, (7168, 384): {1: 256, 2: 256}}
SM90_SPLITK = {(4096, 256): {**{m: 8 for m in range(5, 8)}, 10: 8, 11: 8, 13: 8, 14: 8, 15: 8, 16: 8},
               (7168, 256): {8: 6},
               (6144, 256): {9: 8, 11: 8},
               (7168, 384): {m: (8 if m in (6, 8, 12) else 7) for m in range(6, 17)}}
#: its tables for the cc 10.x family (`is_device_capability_family(100)`), the B300's
SM100F_DOTPROD_BS = {(6144, 256): {1: 256, 3: 256, 4: 256}}
SM100F_SPLITK = {(4096, 256): {5: 8, 8: 8, 9: 8}, (7168, 256): {14: 8}, (6144, 256): {9: 8, 12: 8, 16: 8},
                 (7168, 384): {13: 7, 16: 7}}
LL_MAX_M = 16
DEFAULT_LL_BF16_FMA = 1
#: cuBLAS 12.9.1's default route on the H200 by "phase K N": [m0, m1, split] runs over M (split None: the non-split serial
#: chain), as the capture's decode-batch scan (its run record `run_record`) mapped them; a shape in `route_records` was scanned
#: under the same conditions by the run whose record it names there
CUBLAS_ROUTES = json.loads(Path(__file__).with_name("cublas_routes.json").read_text())
_ROUTES = {(p, int(k), int(n)): runs for (p, k, n), runs in ((key.split(), v) for key, v in CUBLAS_ROUTES["routes"].items())}
#: what the scan's process ran on and under, as `glm53_bf16_gemm_capture_gpu.switch` read it (its device beside): the device, torch,
#: the cuBLAS it mapped, its reduced-precision flags, preferred backend and workspace variables.  cuBLAS picks a route from these
#: and the launch's shape, so the routes are a serving process's own only when its facts of record (`cublas` in
#: `check.replay.driver.engine_facts_of_record`) are these
ROUTE_CONDITIONS: dict[str, Any] = CUBLAS_ROUTES["conditions"]
#: the Definitions a Program binds only at a route of the pin (the vocabulary's `cublas_*` roles, which `vllm_bindings.bf16_gemm`, the
#: fold and the predictor bind at `default_cublas_route`); `Gemm_v2` is bound at the pin's non-split linear routes too, but also by
#: every other rule, so its presence does not say the pin was read
ROUTE_DEFINITIONS = (CB.CublasSplitKGemmWord, CB.CublasSplitKGemmF32OutWord, CB.GemmF32OutWord)


def route_bound(by_family: dict[str, int]) -> dict[str, int]:
    """The entries of `by_family` (a Program's row counts by Definition id) whose Definition is one of `ROUTE_DEFINITIONS`."""
    ids = {d.id for d in ROUTE_DEFINITIONS}
    return {f: n for f, n in sorted(by_family.items()) if f in ids}


def route_pin_of(device: Any) -> tuple[str, dict[str, Any] | None]:
    """The route pin a Program built for `device` binds, (its record, its conditions): the scan's (`cublas_routes.json`) for the
    scan's device and for a Build that names none, else that device's pin's own `conditions`, measured where its routes were
    (`verity-vllm device-pin probe`); None for a device with no pin or a pin without them."""
    if not isinstance(device, str) or device == ROUTE_CONDITIONS["device"]:
        return CUBLAS_ROUTES["run_record"], ROUTE_CONDITIONS
    try:
        pin = device_pin(device)
    except KeyError:
        return f"no device pin of {device!r}", None
    return str(pin.get("evidence", {}).get("cublas", f"device_pins/{device.replace(' ', '_')}.json")), pin.get("conditions")


def route_departures(engine: dict[str, Any] | None, device: str | None = None) -> list[str]:
    """Each way a serving process's facts of record (`engine_facts_of_record`) are not the route conditions of the device its
    Program was built for (`route_pin_of(device)`, the scan's when the Build names none), by name: a fact recorded otherwise
    (a process on another device than the Build's among them), or not recorded (a fact the process could not read is recorded
    as 'unavailable: <why>', which no condition is); [] when it ran under them."""
    seen = (engine or {}).get("cublas")
    if not isinstance(seen, dict):
        return [f"no cuBLAS facts recorded (engine_of_record.cublas; the pin's: {ROUTE_CONDITIONS})"]
    record, conditions = route_pin_of(device)
    if conditions is None:
        return [f"the Program was built for {device!r}, on which no route pin is measured ({record}): run `verity-vllm device-pin probe` there"]
    env = seen.get("env") if isinstance(seen.get("env"), dict) else {}
    pairs = [(k, seen.get(k, KeyError), w) for k, w in conditions.items() if k != "env"]
    pairs += [(v, env.get(v, KeyError), w) for v, w in conditions["env"].items()]
    return [f"{k} not recorded (pin: {w!r})" if got is KeyError else f"{k} {got!r} (pin: {w!r})" for k, got, w in pairs if got != w]


def _route_run(phase: str, M: int, K: int, N: int) -> list | None:
    return next((r for r in _ROUTES.get((phase, K, N), ()) if r[0] <= M <= r[1]), None)


def default_cublas_split_k(phase: str, M: int, K: int, N: int) -> int | None:
    """The split count selected by cuBLAS 12.9.1 on the pinned H200, or None for its non-split routes."""
    run = _route_run(phase, M, K, N)
    return run[2] if run else None


#: each pinned device's measured facts, `<its name in vLLM's file-name form>.json`: its compute capability, multiprocessor count,
#: library versions and cuBLAS routes
DEVICE_PINS = Path(__file__).with_name("device_pins")


@cache
def device_pin(device: str) -> dict[str, Any]:
    """The pin of the device that reports `device` (`torch.cuda.get_device_name`)."""
    path = DEVICE_PINS / f"{device.replace(' ', '_')}.json"
    if not path.is_file():
        raise KeyError(f"no device pin {path.name} in {DEVICE_PINS.name}/")
    return json.loads(path.read_text())


def pinned_routes(device: str | None = None) -> dict[str, dict[str, Any]]:
    """`device`'s bf16-output cuBLAS route at each probed (M, K, N), "M,K,N" -> {"kernel": "nosplit"} or {"kernel": "splitk",
    "SPLIT_K": s}: `torch.mm(x, w.t())`, which an unbiased `aten.linear` and the served wrapper's extern mm both run.  Without a
    device, the scan's device's (`ROUTE_CONDITIONS`)."""
    return device_pin(device if device is not None else ROUTE_CONDITIONS["device"])["cublas"]


def default_cublas_route(phase: str, M: int, K: int, N: int, device: str | None = None) -> tuple[str, dict[str, int]] | None:
    """The captured default cuBLAS route, else the device pin's (a linear's `pinned_routes`, an f32-output launch's ``cublas_f32out``
    on a device other than the scan's), distinguishing a known non-split launch
    from a shape/M with no record.  The captured routes are the scan's device's (`ROUTE_CONDITIONS`): another named device reads its
    own pin only, and one with no pin is refused (KeyError naming the file), whatever the phase.  Where a named device's pin holds
    no route at M itself, the route is its run's (``cublas_runs``, "<linear|f32out> K N" -> [M_lo, M_hi, SPLIT_K or null], the
    scan's form): a range of row counts its probe sampled and found one route at, so a row count in it that takes another
    route is a step whose fold is not its description's."""
    pinned = pinned_routes(device)
    run = _route_run(phase, M, K, N) if device in (None, ROUTE_CONDITIONS["device"]) else None
    if run is not None:
        return ("splitk", {"SPLIT_K": run[2]}) if run[2] is not None else ("non_split", {})
    named = device_pin(device) if device not in (None, ROUTE_CONDITIONS["device"]) else {}
    f32out = named.get("cublas_f32out", {})
    r = {"linear": pinned, "router": f32out, "f32out": f32out}.get(phase, {}).get(f"{M},{K},{N}")
    if r is not None:
        return ("splitk", {"SPLIT_K": r["SPLIT_K"]}) if r["kernel"] == "splitk" else ("non_split", {})
    runs = named.get("cublas_runs", {}).get(f"{'linear' if phase == 'linear' else 'f32out'} {K} {N}", ())
    run = next((r for r in runs if r[0] <= M <= r[1]), None) if phase in ("linear", "router", "f32out") else None
    if run is None:
        return None
    return ("splitk", {"SPLIT_K": run[2]}) if run[2] is not None else ("non_split", {})


SPLITK_CANDIDATES = range(2, 17)


def fit_cublas_split_k(x: np.ndarray, w: np.ndarray, got: np.ndarray, *, out: str,
                       candidates: range = SPLITK_CANDIDATES) -> list[int]:
    """The split counts in `candidates` under which the modeled route (`cublas_splitk_rows` at the default hypothesis,
    `CUBLAS_SPLITK_HYPOTHESIS`) computes exactly the observed words `got` of x's rows against every row of w; [] names a route
    no candidate models.  Under `splitk_count_probe` rows the fit is unique by construction; elsewhere more than one fit means
    these rows cannot tell the candidates apart."""
    x, w, got = np.asarray(x, np.uint16), np.asarray(w, np.uint16), np.asarray(got)
    fits = []
    for s in candidates:
        if not 1 < s <= x.shape[1] // 16:
            continue
        want = cublas_splitk_rows(x, w, s, out=out)
        if not (~MK._words_equal(got, want, f32_words=out == "f32")).any():
            fits.append(int(s))
    return fits


def splitk_count_probe(K: int, max_rows: int, candidates: range = SPLITK_CANDIDATES) -> np.ndarray:
    """W rows that tell every candidate split count apart through an all-ones activation row, under either output rounding.

    Each row tests one chunk boundary t of some candidate's partition: -2^25 at t - 16, +2^25 at t and +1 at t + 16 (zeros
    elsewhere).  A serial chain that crosses no boundary at t cancels the pair exactly before adding the +1; a partition split
    at t reduces two +-2^25 partials whose chunk chains absorbed (lost) the +1.  The 1-against-0 difference survives the bf16
    rounding, unlike the low-bit reassociation noise random rows leave, so `fit_cublas_split_k` over these rows reads the
    served partition out of the words at any output type.  A greedy cover picks boundaries until every pair of candidates with
    distinct partitions differs somewhere and every candidate has a probed boundary (so the unsplit serial chain fits no
    candidate), and the builder verifies those distinctions on the models, raising otherwise."""
    cands = [s for s in candidates if 1 < s <= K // 16]
    sets = {s: frozenset(int(c[0]) for c in _split_cols(K, s, "contiguous")[1:]) for s in cands}
    usable = sorted({t for b in sets.values() for t in b if 16 <= t <= K - 32})
    pairs = {(a, b) for i, a in enumerate(cands) for b in cands[i + 1:] if sets[a] != sets[b]}
    chosen: list[int] = []
    while pairs:
        t = max(usable, key=lambda t: sum((t in sets[a]) != (t in sets[b]) for a, b in pairs))
        covered = {(a, b) for a, b in pairs if (t in sets[a]) != (t in sets[b])}
        if not covered:
            raise ValueError(f"split count probe cannot separate {sorted(pairs)} at K {K}")
        chosen.append(t)
        pairs -= covered
    for s in cands:
        if not sets[s] & set(chosen):
            hit = next((t for t in usable if t in sets[s]), None)
            if hit is None:
                raise ValueError(f"split count probe has no usable boundary for {s} splits at K {K}")
            chosen.append(hit)
    if len(chosen) > max_rows:
        raise ValueError(f"split count probe needs {len(chosen)} rows at K {K}, only {max_rows} available")
    w = np.zeros((len(chosen), K), np.uint16)
    for i, t in enumerate(chosen):
        w[i, t - 16], w[i, t], w[i, t + 16] = 0xCC00, 0x4C00, 0x3F80
    x = np.full((1, K), 0x3F80, np.uint16)
    for out in ("f32", "bf16"):
        serial = MK.dot_chain(x, w) if out == "f32" else MK.bf16_of(MK.dot_chain(x, w))
        models = {s: cublas_splitk_rows(x, w, s, out=out) for s in cands}
        for i, a in enumerate(cands):
            if np.array_equal(models[a], serial):
                raise ValueError(f"split count probe does not tell {a} splits from the serial chain at K {K} ({out})")
            for b in cands[i + 1:]:
                if sets[a] != sets[b] and np.array_equal(models[a], models[b]):
                    raise ValueError(f"split count probe does not tell {a} from {b} apart at K {K} ({out})")
    return w


def dispatch_sm90(M: int, K: int, N: int) -> tuple[str, dict]:
    """The kernel `GateLinear` runs for a bf16 gate on sm_90 at M tokens: ``("dotprod", {BS, VEC})``, ``("splitk", {SPLIT_K,
    TILE_K, WARPS})`` (`ll_bf16_gemm`), or ``("cublas", {})`` (tier 4).  The split-K tables' second entry, ``num_stages``, only
    pipelines the loads."""
    return _dispatch(M, K, N, SM90_DOTPROD_BS, SM90_SPLITK)


def dispatch_sm100f(M: int, K: int, N: int) -> tuple[str, dict]:
    """`dispatch_sm90` on the cc 10.x family, from its own tables."""
    return _dispatch(M, K, N, SM100F_DOTPROD_BS, SM100F_SPLITK)


def _dispatch(M: int, K: int, N: int, dotprod_bs: dict, splitk: dict) -> tuple[str, dict]:
    if M <= 0:
        raise ValueError(f"M = {M}: no token rows")
    if M > LL_MAX_M:
        return "cublas", {}
    if M <= DOTPROD_MAX_M or K < 2048:
        return "dotprod", {"BS": dotprod_bs.get((K, N), {}).get(M, DOTPROD_BS), "VEC": DOTPROD_VEC}
    return "splitk", {"SPLIT_K": splitk.get((K, N), {}).get(M, SPLITK_DEFAULT), "TILE_K": SPLITK_TILE_K,
                      "WARPS": SPLITK_WARPS}


def _ordered_sum(parts) -> np.ndarray:
    out = np.zeros(np.shape(parts[0]), U32)
    for p in parts:
        out = MK.add(out, p)
    return out


def _reduce(parts: list[np.ndarray], order: str) -> np.ndarray:
    """F32-add partials in a hypothesized reduction order."""
    if order == "forward":
        return _ordered_sum(parts)
    if order == "reverse":
        return _ordered_sum(parts[::-1])
    if order == "tree":
        level = list(parts)
        while len(level) > 1:
            level = [MK.add(level[i], level[i + 1]) if i + 1 < len(level) else level[i] for i in range(0, len(level), 2)]
        return level[0]
    raise ValueError(f"unknown reduction order {order!r}")


def _split_cols(K: int, splits: int, partition: str) -> list[np.ndarray]:
    """k16-block columns under the contiguous or round-robin partition hypothesis."""
    if K <= 0 or K % 16 or not 1 < splits <= K // 16:
        raise ValueError(f"cublas split-k: K {K}, splits {splits}")
    blocks = K // 16
    if partition == "contiguous":
        chunk = ((K + splits - 1) // splits + 63) // 64 * 64
        bounds = list(range(0, K, chunk)) + [K]
        if len(bounds) != splits + 1:
            bounds = [16 * (z * blocks // splits) for z in range(splits)] + [K]
        return [np.arange(lo, hi) for lo, hi in zip(bounds, bounds[1:])]
    if partition == "strided":
        return [np.concatenate([np.arange(16 * b, 16 * b + 16) for b in range(z, blocks, splits)]) for z in range(splits)]
    raise ValueError(f"unknown split partition {partition!r}")


def cublas_splitk_rows(x: np.ndarray, w: np.ndarray, SPLIT_K: int, *, partition: str = "contiguous",
                       partial: str = "f32", reduction: str = "forward", out: str = "f32") -> np.ndarray:
    """One cuBLAS split-K hypothesis: k16 chains from +0, then a reduction of the partials and the requested output rounding."""
    x, w = np.asarray(x, np.uint16), np.asarray(w, np.uint16)
    if x.ndim != 2 or w.ndim != 2 or x.shape[1] != w.shape[1]:
        raise ValueError(f"cublas split-k: x {x.shape}, W {w.shape}")
    parts = [MK.dot_chain(x[:, cols], w[:, cols]) for cols in _split_cols(x.shape[1], SPLIT_K, partition)]
    if partial == "bf16":
        parts = [DR.bf16_to_f32_words(MK.bf16_of(p)) for p in parts]
    elif partial != "f32":
        raise ValueError(f"unknown partial precision {partial!r}")
    result = _reduce(parts, reduction)
    if out == "bf16":
        return MK.bf16_of(result)
    if out != "f32":
        raise ValueError(f"unknown output precision {out!r}")
    return result


CUBLAS_SPLITK_HYPOTHESIS = "contiguous-f32-forward"
CUBLAS_SPLITK_ALTERNATIVES = (
    CUBLAS_SPLITK_HYPOTHESIS,
    "strided-f32-forward",
    "contiguous-f32-reverse",
    "contiguous-f32-tree",
    "contiguous-bf16-forward",
)


def cublas_splitk_hypotheses(x: np.ndarray, w: np.ndarray, SPLIT_K: int, *, out: str) -> dict[str, np.ndarray]:
    """The capture probe's distinct split partition, partial precision and reduction-order alternatives.

    With two partials, reverse order is the same single commutative add as forward order; with two or three partials, this
    pairwise tree has exactly forward order's parenthesization.  Those are not distinct hypotheses at those split counts.
    """
    ans = {}
    for name in CUBLAS_SPLITK_ALTERNATIVES:
        partition, partial, reduction = name.split("-")
        if (reduction == "reverse" and SPLIT_K == 2) or (reduction == "tree" and SPLIT_K <= 3):
            continue
        ans[name] = cublas_splitk_rows(x, w, SPLIT_K, partition=partition, partial=partial, reduction=reduction, out=out)
    return ans


def cublas_serial_splitk_rows(x: np.ndarray, w: np.ndarray, SPLIT_K: int) -> np.ndarray:
    """`CublasSerialSplitKGemm_v1{K, N, SPLIT_K, HopperBF16WgmmaDot16_v1}` of every row of x (M, K) against w (N, K): the contiguous
    chunks in order, each chunk's k16 chain from +0 added in f32 to the previous chunk's bf16 output and rounded to bf16 again
    (the first rounded alone): bf16 words (M, N)."""
    x, w = np.asarray(x, np.uint16), np.asarray(w, np.uint16)
    out = None
    for cols in _split_cols(x.shape[1], SPLIT_K, "contiguous"):
        p = MK.dot_chain(x[:, cols], w[:, cols])
        out = MK.bf16_of(p if out is None else MK.add(p, DR.bf16_to_f32_words(out)))
    return out


def _aligned_chains(x: np.ndarray, w: np.ndarray, SPLIT_K: int, ALIGN: int, TILE_K: int) -> list[np.ndarray]:
    """Each of `cublas_bf16.aligned_bounds`' chunks' k16 chain from +0, over its k-tiles residue first
    (`cublas_bf16.residue_first`): f32 words (M, N)."""
    x, w = np.asarray(x, np.uint16), np.asarray(w, np.uint16)
    chains = []
    for lo, hi in CB.aligned_bounds(x.shape[1], SPLIT_K, ALIGN):
        r, z = CB.residue_first(lo, hi, TILE_K)
        xs, ws = (np.hstack([a[:, lo:lo + r], np.zeros((a.shape[0], z), np.uint16), a[:, lo + r:hi]]) for a in (x, w))
        chains.append(MK.dot_chain(xs, ws))
    return chains


def cublas_aligned_splitk_rows(x: np.ndarray, w: np.ndarray, SPLIT_K: int, ALIGN: int, TILE_K: int,
                               partial: str = "bf16") -> np.ndarray:
    """`CublasSplitKGemmBf16PartialsAligned_v2{K, N, SPLIT_K, ALIGN, TILE_K, HopperBF16WgmmaDot16_v3}` (``partial`` "bf16") or
    `CublasSplitKGemmAligned_v2` ("f32") of every row of x (M, K) against w (N, K): `_aligned_chains`, the partials rounded to
    bf16 and widened (a bf16 workspace) or kept (an f32 one), a serial increasing-order f32 reduction and one bf16 rounding:
    bf16 words (M, N)."""
    parts = _aligned_chains(x, w, SPLIT_K, ALIGN, TILE_K)
    if partial == "bf16":
        parts = [DR.bf16_to_f32_words(MK.bf16_of(p)) for p in parts]
    elif partial != "f32":
        raise ValueError(f"unknown partial precision {partial!r}")
    return MK.bf16_of(_ordered_sum(parts))


def cublas_serial_aligned_rows(x: np.ndarray, w: np.ndarray, SPLIT_K: int, ALIGN: int, TILE_K: int) -> np.ndarray:
    """`CublasSerialSplitKGemmAligned_v2{K, N, SPLIT_K, ALIGN, TILE_K, HopperBF16WgmmaDot16_v3}` of every row of x (M, K)
    against w (N, K): `_aligned_chains` in order, each added in f32 to the previous chunk's bf16 output and rounded to bf16
    again (the first rounded alone): bf16 words (M, N)."""
    out = None
    for p in _aligned_chains(x, w, SPLIT_K, ALIGN, TILE_K):
        out = MK.bf16_of(p if out is None else MK.add(p, DR.bf16_to_f32_words(out)))
    return out


def cublas_gemv_rows(x: np.ndarray, w: np.ndarray, LANES: int, FMA: int = 1) -> np.ndarray:
    """`CublasGemv_v1{K, N, LANES, FMA}` of every row of x (M, K) against w (N, K): lane t of LANES runs one f32 chain from +0 over
    k = t, t + LANES, ... (FFMA when FMA, else FMUL then FADD), the lanes meet in a butterfly (offsets LANES/2, ..., 1: lane i
    adds lane i + o), and lane 0's sum, added to +0 (so a -0 sum leaves as +0), is rounded to bf16: bf16 words (M, N)."""
    x, w = np.asarray(x, np.uint16), np.asarray(w, np.uint16)
    (M, K), N = x.shape, w.shape[0]
    xf, wf = DR.bf16_to_f32_words(x), DR.bf16_to_f32_words(w)
    acc = np.zeros((M, N, LANES), U32)
    for k0 in range(0, K, LANES):
        n = min(LANES, K - k0)
        a, b, c = xf[:, None, k0:k0 + n], wf[None, :, k0:k0 + n], acc[..., :n]
        acc[..., :n] = MK.fma(a, b, c) if FMA else MK.add(c, MK.mul(a, b))
    o = LANES // 2
    while o:
        acc = MK.add(acc[..., :o], acc[..., o:2 * o])
        o //= 2
    return MK.bf16_of(MK.add(np.zeros((M, N), U32), acc[..., 0]))


def cublas_route_rows(route: dict[str, Any], x: np.ndarray, w: np.ndarray) -> np.ndarray:
    """The bf16 words of `torch.mm(x, w.t())` (x (M, K), w (N, K)) along a probed cuBLAS route, a device pin's ``cublas`` entry."""
    kind = route["kernel"]
    if kind == "nosplit":
        return linear_rows(x, w)
    if "align" in route:
        grid_z = (int(route["SPLIT_K"]), int(route["align"]), int(route["tile_k"]))
        if kind == "serialk" and "partial" not in route:
            return cublas_serial_aligned_rows(x, w, *grid_z)
        if kind == "splitk" and route.get("partial") in ("bf16", "f32"):
            return cublas_aligned_splitk_rows(x, w, *grid_z, partial=route["partial"])
        raise ValueError(f"unknown cuBLAS route {route}")
    if kind == "splitk":
        return cublas_splitk_rows(x, w, int(route["SPLIT_K"]), partial=route.get("partial", "f32"), out="bf16")
    if kind == "serialk":
        return cublas_serial_splitk_rows(x, w, int(route["SPLIT_K"]))
    if kind == "gemv":
        return cublas_gemv_rows(x, w, int(route["LANES"]))
    raise ValueError(f"unknown cuBLAS route {route}")


def cublas_routes_at(fits: list[int]) -> list[dict[str, Any]]:
    """The routes `splitk_count_probe`'s words leave: the unsplit ones (the k16 chain, the gemvx lanes at 16 and 32, whose
    count-probe words need not be the chain's) and, at each fitting split count, the f32- and bf16-workspace split-K and the serial
    split-K."""
    return ([{"kernel": "nosplit"}, {"kernel": "gemv", "LANES": 16}, {"kernel": "gemv", "LANES": 32}]
            + [r for s in fits for r in ({"kernel": "splitk", "SPLIT_K": s}, {"kernel": "splitk", "SPLIT_K": s, "partial": "bf16"},
                                         {"kernel": "serialk", "SPLIT_K": s})])


def route_probe_rows(M: int, K: int, C: int, rng: np.random.Generator) -> list[tuple[np.ndarray, np.ndarray]]:
    """Two probes of a route at (M, K), each (x (M, K), w (C, K)) bf16 words sampled from `rng`: spread rows (x of exponents -6 to 6,
    w of -10 to 2), and cancelling rows (x all ones; each W row small words and one +-2^8..2^13 pair, so which chain each product
    lands in decides what the chains absorb, and the small sum shows it through the bf16 rounding)."""
    def words(shape, lo, hi):
        f = rng.standard_normal(shape, dtype=np.float32) * np.exp2(rng.integers(lo, hi, shape)).astype(np.float32)
        return (f.view(U32) >> 16).astype(np.uint16)
    wc = DR.bf16_to_f32_words(words((C, K), -12, -5)).view(np.float32)
    k1 = rng.integers(0, K, C)
    k2 = (k1 + rng.integers(1, K, C)) % K
    big = np.exp2(rng.integers(8, 14, C)).astype(np.float32)
    wc[np.arange(C), k1], wc[np.arange(C), k2] = big, -big
    return [(words((M, K), -6, 7), words((C, K), -10, 3)), (np.full((M, K), 0x3F80, np.uint16), (wc.view(U32) >> 16).astype(np.uint16))]


def dotprod_rounds(K: int, BS: int, VEC: int) -> list[np.ndarray]:
    """`LLBf16Dotprod`'s K loop as rounds, each the k every thread adds then (-1: none): the vector loads at width VEC over K's
    whole tiles of VEC BS, then at width VEC/2 over what is left (its 64-bit tail at VEC 8), then scalar rounds of BS, the last
    ragged."""
    t, rounds, k0 = np.arange(BS), [], 0
    for width in (VEC, VEC // 2):
        tiles = (K - k0) // (width * BS) if width else 0
        rounds += [k0 + width * (BS * i + t) + v for i in range(tiles) for v in range(width)]
        k0 += tiles * width * BS
    rounds += [np.where(s + t < K, s + t, -1) for s in range(k0, K, BS)]
    return rounds


def dotprod_rows(x: np.ndarray, w: np.ndarray, BS: int = DOTPROD_BS, VEC: int = DOTPROD_VEC, FMA: int = 1) -> np.ndarray:
    """`LlBf16DotprodGemm_v1{N, K, BS, VEC, FMA}` of every row of x (M, K) against w (N, K): f32 words (M, N)."""
    x, w = np.asarray(x, np.uint16), np.asarray(w, np.uint16)
    (M, K), N = x.shape, w.shape[0]
    if K < BS or BS % WARP or VEC < 1 or w.shape[1] != K:
        raise ValueError(f"dotprod: K {K} at least BS {BS}, BS of 32, VEC {VEC} >= 1 and W [N, K] (W {w.shape})")
    xf, wf = DR.bf16_to_f32_words(x), DR.bf16_to_f32_words(w)
    acc = np.zeros((M, N, BS), U32)
    for ks in dotprod_rounds(K, BS, VEC):
        a, b = xf[:, None, np.maximum(ks, 0)], wf[None, :, np.maximum(ks, 0)]
        acc = np.where(ks >= 0, MK.fma(a, b, acc) if FMA else MK.add(acc, MK.mul(a, b)), acc)
    lanes = acc.reshape(M, N, BS // WARP, WARP)
    o = WARP // 2
    while o:
        lanes = MK.add(lanes[..., :o], lanes[..., o:2 * o])
        o //= 2
    return _ordered_sum([lanes[:, :, j, 0] for j in range(BS // WARP)])


def skinny_rows(x: np.ndarray, w: np.ndarray, BS: int, VEC: int, FMA: int = 1) -> np.ndarray:
    """`SkinnyGemm_v1{K, N, BS, VEC, FMA}` of every row of x (M, K) against w (N, K): bf16 words (M, N)."""
    if x.shape[1] % (BS * VEC):
        raise ValueError(f"skinny: K {x.shape[1]} is not whole tiles of BS {BS} x VEC {VEC}")
    return MK.bf16_of(dotprod_rows(x, w, BS, VEC, FMA))


def splitk_rows(x: np.ndarray, w: np.ndarray, SPLIT_K: int, TILE_K: int = SPLITK_TILE_K, WARPS: int = SPLITK_WARPS) -> np.ndarray:
    """`LlBf16SplitKGemm_v1{N, K, SPLIT_K, TILE_K, WARPS, HopperBF16WgmmaDot16_v1}` of every row of x (M, K) against w (N, K)."""
    x, w = np.asarray(x, np.uint16), np.asarray(w, np.uint16)
    K = x.shape[1]
    tiles, blocks = K // TILE_K, TILE_K // 16
    if K % TILE_K or TILE_K % 16 or blocks % WARPS or not 0 < SPLIT_K <= tiles or w.shape[1] != K:
        raise ValueError(f"splitk: K {K}, TILE_K {TILE_K}, WARPS {WARPS}, SPLIT_K {SPLIT_K} (W {w.shape})")
    ranks = []
    for z in range(SPLIT_K):
        parts = []
        for j in range(WARPS):
            cols = np.concatenate([np.arange(16) + TILE_K * t + 16 * (j + WARPS * ki)
                                   for t in range(z, tiles, SPLIT_K) for ki in range(blocks // WARPS)])
            parts.append(MK.dot_chain(x[:, cols], w[:, cols]))
        ranks.append(_ordered_sum(parts))
    return _ordered_sum(ranks)


def f32out_rows(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    """`GemmF32Out_v1{K, N, HopperBF16WgmmaDot16_v1}`: x (M, K), w (N, K) -> f32 words (M, N)."""
    return MK.dot_chain(x, w)


def linear_rows(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    """core's `Gemm_v2{K, N, HopperBF16WgmmaDot16_v1}`: x (M, K), w (N, K) -> bf16 words (M, N)."""
    return MK.bf16_of(MK.dot_chain(x, w))


def bmm_rows(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """`BatchedGemm_v1{B, K, N, HopperBF16WgmmaDot16_v1}`: a (B, M, K), b (B, K, N) -> bf16 words (B, M, N)."""
    return MK.bmm_rows(a, b)


def gate_rows(x: np.ndarray, w: np.ndarray, FMA: int = 1) -> np.ndarray:
    """A bf16 MoE gate on sm_90: the kernel `dispatch_sm90` names at x's M and the gate's (K, N), as the Definition that is its
    function."""
    kind, st = dispatch_sm90(x.shape[0], x.shape[1], w.shape[0])
    if kind == "dotprod":
        return dotprod_rows(x, w, FMA=FMA, **st)
    if kind == "splitk":
        return splitk_rows(x, w, **st)
    return f32out_rows(x, w)
