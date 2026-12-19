"""`experts.ExpertMatmul`'s reference in numpy on whole batches of pairs: each tensor-core step by its silicon model
(`group_sum_total_batch`), each f32 step by the word operation it is, elementwise."""
from __future__ import annotations

from functools import cache

import numpy as np
from verity.circuits.kernels.tc import group_sum_total_batch
from verity.circuits.ops import fp32 as W
from verity.circuits.ops import mufu as MU
from verity.circuits.ops import prims as VP
from verity.circuits.ops import scalar as VS
from verity.circuits.silicon import models as M
from verity.circuits.silicon.cast import e4m3_to_f32_word

#: a gathered word for an expert id outside [0, E)
FILL = {"bf16": 0x7FFF, "e4m3": 0x7F, "f32": 0x7FC00000}
TRTLLM_BLOCK = 128

#: each e4m3 byte as the bf16 word of its value, the operands of MMAv2's widened k16 steps
E4M3_AS_BF16 = np.array([e4m3_to_f32_word(e) >> 16 for e in range(256)], dtype=np.uint16)
#: the k of MMAv2's two chained k16 steps in a 32-wide block
MMAV2_HALVES = (np.array([k for k in range(32) if k % 4 < 2]), np.array([k for k in range(32) if k % 4 >= 2]))


def _ew(f, n: int):
    g = np.frompyfunc(lambda *a: f(*(int(x) for x in a)), n, 1)
    return lambda *a: g(*np.broadcast_arrays(*(np.asarray(x, dtype=np.uint64) for x in a))).astype(np.uint32)


@cache
def _ops() -> dict:
    return {"mul": _ew(W.F32Mul.evaluate, 2), "fma": _ew(W.F32Fma.evaluate, 3), "bf16": _ew(VP.F2fpBf16.evaluate, 1),
            "mul2": _ew(W.F32MulV2.evaluate, 2), "fma2": _ew(W.F32FmaV2.evaluate, 3), "mulftz2": _ew(W.F32MulFtzV2.evaluate, 2),
            "fabs": _ew(VS.F32Fabs.evaluate, 1), "fmaxf": _ew(VS.F32Fmaxf.evaluate, 2), "rcp": _ew(MU.MufuRcpFtz.evaluate, 1),
            "e4m3": _ew(VP.F32ToE4m3Sat.evaluate, 1)}


def _step(model, acc: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    shape = acc.shape
    a, b = np.broadcast_arrays(a, b)
    out = group_sum_total_batch(model, acc.reshape(-1), a.reshape(-1, a.shape[-1]), b.reshape(-1, b.shape[-1]))[0]
    return np.asarray(out, dtype=np.uint32).reshape(shape)


def _mmav2(acc, a, b):
    for half in MMAV2_HALVES:
        acc = _step(M.HOPPER_BF16_M16N8K16, acc, E4M3_AS_BF16[a[..., half]], E4M3_AS_BF16[b[..., half]])
    return acc


#: each dot's step by its name: (k, the step on (acc, a, b))
STEPS = {
    "HopperBF16WgmmaDot16": (16, lambda acc, a, b: _step(M.HOPPER_BF16_WGMMA_K16, acc, a, b)),
    "AmpereBF16TcDot16": (16, lambda acc, a, b: _step(M.AMPERE_BF16_M16N8K16, acc, a, b)),
    "HopperE4m3QgmmaDot32": (32, lambda acc, a, b: _step(M.HOPPER_E4M3_K32, acc, a, b)),
    "BlackwellE4m3QmmaDot32": (32, lambda acc, a, b: _step(M.BLACKWELL_SM120_E4M3_M16N8K32, acc, a, b)),
    "HopperE4m3MmaV2Dot32": (32, _mmav2),
}


def _gather(stack: np.ndarray, expert: np.ndarray, fmt: str) -> np.ndarray:
    """stack[p, expert[p]] for each pair p, FILL where the id is outside [0, E)."""
    e = np.asarray(expert, dtype=np.uint32).view(np.int32)
    ok = (e >= 0) & (e < stack.shape[1])
    rows = stack[np.arange(stack.shape[0]), np.where(ok, e, 0)]
    return np.where(ok.reshape((-1,) + (1,) * (rows.ndim - 1)), rows, rows.dtype.type(FILL[fmt]))


def _triton_e4m3(S, x, x_scale, weight, weight_scale):
    k_step, step = STEPS[S["step"]]
    o = _ops()
    P, N, K = weight.shape
    rows = np.arange(N) // S["group_size"]
    acc = np.zeros((P, N), dtype=np.uint32)
    for t in range(K // S["depth_tile"]):
        d = np.zeros((P, N), dtype=np.uint32)
        for st in range(S["depth_tile"] // k_step):
            lo = t * S["depth_tile"] + k_step * st
            d = step(d, x[:, None, lo:lo + k_step], weight[:, :, lo:lo + k_step])
        kb = t * S["depth_tile"] // S["group_size"]
        a, b = np.broadcast_to(x_scale[:, kb, None], (P, N)), weight_scale[:, rows, kb]
        first, second = (b, a) if S["scale_order"] == "weight_first" else (a, b)
        acc = o["fma"](o["mul"](d, first), second, acc)
    return acc


def _trtllm(S, x, x_scale, weight, weight_scale):
    o = _ops()
    P, N, K = weight.shape
    G = TRTLLM_BLOCK
    rows = np.arange(N) // G
    acc = np.zeros((P, N), dtype=np.uint32)
    for kb in range(K // G):
        d = np.zeros((P, N), dtype=np.uint32)
        for st in range(G // 32):
            lo = kb * G + 32 * st
            d = _step(M.BLACKWELL_SM100_E4M3, d, x[:, None, lo:lo + 32], weight[:, :, lo:lo + 32])
        acc = o["fma2"](o["mulftz2"](weight_scale[:, rows, kb], x_scale[:, kb, None]), d, acc)
    return acc


def satfinite(acc: np.ndarray) -> np.ndarray:
    """``F2FP.SATFINITE.BF16.F32`` on f32 words."""
    y = _ops()["bf16"](acc).astype(np.uint16)
    ax = acc & np.uint32(0x7FFFFFFF)
    sat = (ax >= np.uint32(0x7F7F8000)) & (ax <= np.uint32(0x7F800000))
    return np.where(sat, np.where(acc >> 31, np.uint16(0xFF7F), np.uint16(0x7F7F)), y).astype(np.uint16)


def quantize_groups(acc: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The trtllm routine's e4m3 epilogue on each 128 columns of (P, N) f32 words: ((P, N) e4m3, (P, N/128) f32)."""
    o = _ops()
    P, N = acc.shape
    g = acc.reshape(P, N // TRTLLM_BLOCK, TRTLLM_BLOCK)
    amax = np.full(g.shape[:2], 0x03E00001, dtype=np.uint32)
    for c in range(TRTLLM_BLOCK):
        amax = o["fmaxf"](amax, o["fabs"](g[..., c]))
    m = o["mulftz2"](o["rcp"](amax), np.uint32(0x43E00000))
    q = o["e4m3"](o["mul2"](acc, np.repeat(m, TRTLLM_BLOCK, axis=1))).astype(np.uint8)
    return q, o["rcp"](m)


def experts(S: dict, *ports: np.ndarray):
    """`ExpertMatmul_v1` at statics ``S`` on P pairs, each port an array with the pairs on its first axis (words: uint16 bf16,
    uint8 e4m3, uint32 f32 and i32): (P, N) bf16, or under quantization ((P, N) e4m3, (P, N/128) f32)."""
    ports = list(ports)
    x = np.asarray(ports.pop(0))
    x_scale = np.asarray(ports.pop(0), dtype=np.uint32) if S["format"] == "e4m3" else None
    expert = np.asarray(ports.pop(0)) if S["experts"] is not None else None
    g = np.asarray(ports.pop(0), dtype=np.uint32) if S["routed_weight"] else None
    weight = np.asarray(ports.pop(0))
    weight_scale = np.asarray(ports.pop(0), dtype=np.uint32) if S["format"] == "e4m3" else None
    if expert is not None:
        weight = _gather(weight, expert, S["format"])
        if weight_scale is not None:
            weight_scale = _gather(weight_scale, expert, "f32")
    o = _ops()
    if S["routine"] == "trtllm":
        acc = _trtllm(S, x, x_scale, weight, weight_scale)
        return quantize_groups(acc) if S["quantization"] else satfinite(acc)
    if S["format"] == "bf16":
        k_step, step = STEPS[S["step"]]
        acc = np.zeros(weight.shape[:2], dtype=np.uint32)
        for lo in range(0, weight.shape[2], k_step):
            acc = step(acc, x[:, None, lo:lo + k_step], weight[:, :, lo:lo + k_step])
    else:
        acc = _triton_e4m3(S, x, x_scale, weight, weight_scale)
    if g is not None:
        acc = o["mul"](acc, g[:, None])
    return o["bf16"](acc).astype(np.uint16)
