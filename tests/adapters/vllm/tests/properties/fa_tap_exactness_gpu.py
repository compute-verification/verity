"""GPU run of the FA-tap exactness property (`tests.properties.fa_tap_exactness`): check a tap build on this GPU and write the sealed
record `<out>/fa_tap_exactness.json`.  Exit status 1 unless ok; `--verify RECORD` re-derives a record's digest and verdict without a GPU.

The launch arguments are the ones `vllm.vllm_flash_attn.flash_attn_varlen_func` passes to the installed op (recorded at the op), so the
check follows the installed interface.  It lives under tests/ because it seeds a random generator, wraps the installed op and parses
arguments, which library code may not do yet (lints P3, P9, P6).

    cd adapters/vllm; PY=/workspace/venv312/bin/python     # PYTHONPATH as gate (b)
    $PY tests/properties/fa_tap_exactness_gpu.py --so /workspace/cp/fa2/build/matReq/verity_fa2_matReq.so --out DIR          # FA2 (L40S)
    $PY tests/properties/fa_tap_exactness_gpu.py --so /workspace/cp/fa2/build/fa3_matReq/verity_fa3_matReq.so --out DIR      # FA3 (H100)

A guarded-max build (`verity_tap_row3() == 1`, and its MS class with `verity_tap_src() & 64`) is checked against the record of the
default build on the same GPU, `--baseline`:

    $PY tests/properties/fa_tap_exactness_gpu.py --so /workspace/cp/fa2/build/matReqG/verity_fa2_matReqG.so --baseline DIR/fa_tap_exactness.json --out DIR_G

An FA3 build is checked under FA3's per-iteration `Check_inf` chain with `--construction check-inf-per-iteration` (property (g)): the MS
words against `AttnBlock_v4` and every output row against `Attention_v4` on the launch's inputs.  `--against-decode` runs the prefill
cases only and also checks every row against the decode-shaped Definitions (`Attention_v4` at the one-row decode's tile and
`MASKED_FROM`, which the window circuit binds at prompt positions too), ending in a `FA3-PREFILL-VS-DECODE EXACT|INEXACT` line:

    $PY tests/properties/fa_tap_exactness_gpu.py --so .../verity_fa3_matReq.so --hdims 64 --construction check-inf-per-iteration --against-decode --out DIR
"""
from __future__ import annotations

import hashlib

import argparse
import glob
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from verity.circuits.defs import bind
from verity.circuits.evaluation.reference import evaluate

from tests.properties.capture_run import environment as _environment
from tests.properties.capture_run import u16 as _words
from tests.properties.fa_tap_exactness import CONSTRUCTIONS, FILL, INSTALLED, PAGE, QUICK, RECORD, SCHEMA, case_ok, cases, decode_shaped, masked_from, negative_ok, prefill_cases, scale_log2_bits, visited_rows
from op_circuits.numerics import derived_rows as DR
from op_circuits.registry import attention_vocab, hopper
from op_circuits.registry import fa3_check_inf as F3


def _inputs(c: dict[str, Any], D: int, seed: int) -> dict[str, Any]:
    import torch

    g = torch.Generator(device="cuda").manual_seed(seed)
    b, H, Hk = len(c["seqlens_q"]), c["H"], c["Hk"]
    per_seq = -(-max(c["seqlens_k"]) // PAGE)
    blocks = b * per_seq + 8
    q = torch.randn(sum(c["seqlens_q"]), H, D, device="cuda", generator=g).to(torch.bfloat16)
    k = torch.randn(blocks, PAGE, Hk, D, device="cuda", generator=g).to(torch.bfloat16)
    v = torch.randn(blocks, PAGE, Hk, D, device="cuda", generator=g).to(torch.bfloat16)
    if c.get("special"):                     # k[..., 0] < 0 everywhere: q[t, :, 0] = +inf / -inf / NaN makes every score of t -inf / +inf / NaN
        k[..., 0] = -(k[..., 0].abs() + 0.5)
        for kind, toks in c["special"].items():
            q[toks, :, 0] = {"-inf": float("inf"), "+inf": float("-inf"), "nan": float("nan")}[kind]
    block_table = torch.randperm(blocks, device="cuda", generator=g).to(torch.int32)[: b * per_seq].reshape(b, per_seq).contiguous()
    cu_q = torch.zeros(b + 1, dtype=torch.int32, device="cuda")
    cu_q[1:] = torch.cumsum(torch.tensor(c["seqlens_q"], device="cuda"), 0)
    return {"q": q, "k": k, "v": v, "cu_seqlens_q": cu_q, "seqused_k": torch.tensor(c["seqlens_k"], dtype=torch.int32, device="cuda"),
            "block_table": block_table, "max_seqlen_q": max(c["seqlens_q"]), "max_seqlen_k": max(c["seqlens_k"]),
            "scale": float(np.float32(D ** -0.5))}


def _vllm_args(fa_version: int, c: dict[str, Any], t: dict[str, Any]) -> tuple:
    """The positional arguments vLLM's `flash_attn_varlen_func` hands the installed op for this launch."""
    import torch
    from vllm.vllm_flash_attn import flash_attn_varlen_func

    ns_name, op_name = INSTALLED[fa_version]
    ns = getattr(torch.ops, ns_name)
    op = getattr(ns, op_name)
    seen: list[tuple[tuple, dict]] = []

    def record(*args, **kwargs):
        seen.append((args, kwargs))
        return op(*args, **kwargs)

    setattr(ns, op_name, record)
    try:
        flash_attn_varlen_func(t["q"], t["k"], t["v"], max_seqlen_q=t["max_seqlen_q"], cu_seqlens_q=t["cu_seqlens_q"],
                               max_seqlen_k=t["max_seqlen_k"], seqused_k=t["seqused_k"], softmax_scale=t["scale"], causal=True,
                               window_size=list(c["window"]), softcap=c["softcap"], block_table=t["block_table"], num_splits=1,
                               fa_version=fa_version)
    finally:
        setattr(ns, op_name, op)
    if len(seen) != 1 or seen[0][1]:
        raise RuntimeError(f"flash_attn_varlen_func made {len(seen)} {ns_name}.{op_name} call(s), keyword arguments "
                           f"{sorted(seen[0][1]) if seen else []}: the hidden sources wrap exactly one positional call")
    return seen[0][0]


def _call(op, args: tuple) -> tuple:
    """`op` on private copies of the tensor arguments (the ops write `out` and may write `q`), returning (out, softmax_lse)."""
    import torch

    r = op(*(a.clone() if isinstance(a, torch.Tensor) else a for a in args))
    return r[0], r[1]


def _same(x, y) -> bool:
    import torch

    def bits(t):
        return t.contiguous().view(torch.int16 if t.element_size() == 2 else torch.int32)

    return x.shape == y.shape and x.dtype == y.dtype and bool(torch.equal(bits(x), bits(y)))


