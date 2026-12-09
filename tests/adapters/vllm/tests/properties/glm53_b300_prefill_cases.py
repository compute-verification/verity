"""GLM-5.3's served prefill attention shapes on one TP8 rank (8 heads, qk 256 = 192 nope + 64 rope, v 256) and their operands,
generated on the CPU from each case's name so a device's words can be checked without the GPU.

`dense` cases are what vLLM runs as dense MHA (every prefill of the step at most `TOPK` keys: `TRTLLM_RAGGED` on cc 10.x), `masked`
cases what it runs as FA4's masked MHA (a prefill past `TOPK` keys that `_MASKED_MHA_THRESHOLDS` admits).  A case's `ctx` is each
request's context (rows already in the cache) and `seqlens` its new rows; a key's index is its position in its request.
"""
from __future__ import annotations

import zlib
from typing import Any

import numpy as np

NH, NOPE, ROPE, DV, TOPK = 8, 192, 64, 256, 2048
D = NOPE + ROPE
SCALE = D ** -0.5

DENSE_LENGTHS = (1, 2, 3, 63, 64, 65, 127, 128, 129, 255, 256, 257, 300, 511, 512, 1000, 1023, 1024, 1500, 2047, 2048)
DENSE_VARLEN = {"varlen_mixed": [512, 512, 64], "varlen_long_short": [1000, 30, 30], "varlen_blocks": [1, 128, 129, 300],
                "varlen_full": [2048, 2048, 1000, 17]}
#: pure prefills: past 8192 the step's token budget is above 8192; 32768 is the longest whose mask fits the workspace
MASKED_LENGTHS = (2049, 2100, 2304, 3000, 4096, 8192, 16384, 32768)
MASKED_VARLEN = {"mvarlen_short": [3000, 500, 1], "mvarlen_four": [2049, 2049, 2049, 2045]}
#: (context, new rows) of one request at 8192-token chunks that `_MASKED_MHA_THRESHOLDS[(256, 256)]["FLASHINFER_MLA_SPARSE"][8]`'s
#: context ranges admit: seq <= 20K with at least 4K new rows, seq <= 24K with 8K
MASKED_CONTEXT = ((2048, 4096), (8192, 8192), (12288, 4096), (16384, 4096), (16384, 8192))


def case_list() -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for n in DENSE_LENGTHS:
        out.append({"name": f"dense{n}", "path": "dense", "seqlens": [n], "ctx": [0]})
    out += [{"name": k, "path": "dense", "seqlens": v, "ctx": [0] * len(v)} for k, v in DENSE_VARLEN.items()]
    out.append({"name": "dense_wide", "path": "dense", "seqlens": [161, 300], "ctx": [0, 0], "wide": True})
    out.append({"name": "dense_trend", "path": "dense", "seqlens": [2048], "ctx": [0], "trend": True})
    out.append({"name": "dense_ctx300", "path": "dense", "seqlens": [300], "ctx": [1700]})
    out.append({"name": "dense_ctx1", "path": "dense", "seqlens": [1], "ctx": [2047]})
    out.append({"name": "dense_ctx_two", "path": "dense", "seqlens": [5, 100], "ctx": [1000, 300]})
    for n in MASKED_LENGTHS:
        out.append({"name": f"masked{n}", "path": "masked", "seqlens": [n], "ctx": [0]})
    out += [{"name": k, "path": "masked", "seqlens": v, "ctx": [0] * len(v)} for k, v in MASKED_VARLEN.items()]
    out.append({"name": "masked_wide", "path": "masked", "seqlens": [3000], "ctx": [0], "wide": True})
    out.append({"name": "masked_trend", "path": "masked", "seqlens": [4096], "ctx": [0], "trend": True})
    for c, n in MASKED_CONTEXT:
        out.append({"name": f"masked_ctx{c}_{n}", "path": "masked", "seqlens": [n], "ctx": [c]})
    return out


def bf16_words(x: np.ndarray) -> np.ndarray:
    """f32 to bf16 round-to-nearest-even, as uint16 words (no NaN reaches it)."""
    b = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    return ((b + 0x7FFF + ((b >> 16) & 1)) >> 16).astype(np.uint16)


def operands(c: dict[str, Any]) -> dict[str, Any]:
    """Each request's rows over its context and new rows (q only for the new): q [n, NH, D], and for every key row kv [NH, NOPE + DV]
    (k_nope ++ v, kv_b_proj's output) and k_pe [ROPE] shared by the heads; bf16 words.  `wide` scales every word by 2^U(-8, 8);
    `trend` adds a direction to q that each key carries in proportion to its position, so a row's maximum keeps rising."""
    rng = np.random.default_rng(zlib.crc32(c["name"].encode()))
    reqs = []
    for n, ctx in zip(c["seqlens"], c["ctx"]):
        L = ctx + n
        q = rng.standard_normal((n, NH, D), dtype=np.float32)
        kv = rng.standard_normal((L, NH, NOPE + DV), dtype=np.float32)
        kpe = rng.standard_normal((L, ROPE), dtype=np.float32)
        if c.get("wide"):
            for a in (q, kv, kpe):
                a *= np.exp2(rng.integers(-8, 9, a.shape)).astype(np.float32)
        if c.get("trend"):
            u = rng.standard_normal(NOPE, dtype=np.float32)
            u /= np.linalg.norm(u)
            q[:, :, :NOPE] += 4 * u
            kv[:, :, :NOPE] += (np.arange(L, dtype=np.float32) / L * 24)[:, None, None] * u
        reqs.append({"q": bf16_words(q), "kv": bf16_words(kv), "kpe": bf16_words(kpe), "ctx": ctx, "n": n})
    return {"reqs": reqs}


def topk(c: dict[str, Any]) -> list[np.ndarray]:
    """Each request's top-k rows for its new rows, int32 [n, TOPK]: at absolute position p every key 0..p when p < TOPK, else a
    random TOPK of them; ascending, -1 past the valid ones (the canonical selector's order; the mask is the set)."""
    rng = np.random.default_rng(zlib.crc32(("topk " + c["name"]).encode()))
    out = []
    for n, ctx in zip(c["seqlens"], c["ctx"]):
        t = np.full((n, TOPK), -1, dtype=np.int32)
        for i in range(n):
            p = ctx + i
            sel = np.arange(p + 1) if p < TOPK else np.sort(rng.choice(p + 1, TOPK, replace=False))
            t[i, :len(sel)] = sel
        out.append(t)
    return out


def keys(r: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """A request's k [L, NH, D] = k_nope ++ k_pe (broadcast over the heads) and v [L, NH, DV], bf16 words."""
    L = r["kv"].shape[0]
    k = np.concatenate((r["kv"][..., :NOPE], np.broadcast_to(r["kpe"][:, None, :], (L, NH, ROPE))), axis=-1)
    return k, r["kv"][..., NOPE:]
