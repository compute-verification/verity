"""The B300's sparse decode on the FP8 cache (`glm53_b300_fp8_decode_dump_gpu`'s words) against `SparseMlaBlackwellE4m3Head_v1`
and the kernel model: every (launch, row, head) output word."""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from verity.circuits.defs import bind
from verity.circuits.evaluation import evaluate

from tests.program.trtllm_mla_model import kernel_model
from verity_vllm.definitions.registry import sparse_mla_trtllm as X

DV, DR = 512, 64
_A: dict = {}


def _load(path: str) -> None:
    _A.update(np.load(path))


def _row(job) -> tuple:
    si, B, r, T, ns, scale, oscale, model = job
    idx = _A[f"b{B}_idx"][r]
    kv = _A[f"s{si}_cache"][idx[:T]]
    q8, out = _A[f"s{si}_b{B}_q8"][r], _A[f"s{si}_b{B}_out"][r]
    fn = bind(X.SparseMlaBlackwellE4m3Head, T=T, NS=ns, DR=DR, DV=DV, BN=128, DOT=X.BlackwellE4m3QmmaDot32, SCALE=scale,
              OSCALE=oscale)
    flat, rows = kv.reshape(-1).tolist(), kv.astype(np.int64).tolist()
    bad = bad_model = 0
    for h in range(q8.shape[0]):
        qn, qr, want = q8[h, :DV].tolist(), q8[h, DV:].tolist(), out[h].tolist()
        got = list(evaluate(fn, qn, qr, flat))
        bad += sum(a != b for a, b in zip(got, want))
        if model:
            bad_model += sum(a != b for a, b in zip(kernel_model(qn, qr, rows, ns, scale, e4m3=True, oscale_f=oscale), want))
    return si, B, r, T, q8.shape[0] * DV, bad, bad_model


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", required=True, help="the dump's directory (fp8_decode.npz, fp8_decode.json)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--model-rows", type=int, default=2, help="rows a launch also held to the kernel model")
    ap.add_argument("--limit", type=int, default=0, help="rows a launch, 0 every row")
    a = ap.parse_args()
    meta = json.loads((Path(a.dump) / "fp8_decode.json").read_text())
    jobs, sets = [], []
    for L in meta["launches"]:
        if L["scales"] not in sets:
            sets.append(L["scales"])
        si, B = sets.index(L["scales"]), L["batch"]
        scale, oscale, ns = L["bmm1_scale"], L["bmm2_scale"], X.ctas_kv(B)
        for r in range(B if not a.limit else min(B, a.limit)):
            jobs.append((si, B, r, L["valid"][r], ns, scale, oscale, r < a.model_rows))
    npz = str(Path(a.dump) / "fp8_decode.npz")
    words = bad = bad_model = 0
    per: dict = {}
    with ProcessPoolExecutor(a.jobs, initializer=_load, initargs=(npz,)) as ex:
        for si, B, r, T, n, b, bm in ex.map(_row, jobs):
            words, bad, bad_model = words + n, bad + b, bad_model + bm
            k = f"s{si}_b{B}"
            per.setdefault(k, [0, 0])
            per[k][0] += n
            per[k][1] += b
            print(f"[compare] {k} row {r} T={T}: {b} mismatched", flush=True)
    rec = {"words": words, "mismatched": bad, "model_mismatched": bad_model, "launches": per}
    Path(a.out).write_text(json.dumps(rec, indent=1))
    print("GLM53-FP8-DECODE", "MATCH" if bad == bad_model == 0 else "MISMATCH", json.dumps(rec))
    return 0 if bad == bad_model == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
