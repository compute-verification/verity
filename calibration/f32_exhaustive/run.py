"""Every binary32 input of a scalar routine of `operations.math`, in one of two modes.

    uv run --with gmpy2 calibration/f32_exhaustive/run.py log --out DIR [--procs N] [--lo U --hi U]
    uv run calibration/f32_exhaustive/run.py boolean SqrtF32 [STATIC=VALUE ...] --out DIR [--procs N] [--lo U --hi U]

``log`` and ``exp`` run a correctly rounded evaluator (`correctly_rounded.log_rn`, `exp_rn`) against MPFR's correctly rounded
result at 24 bits (gmpy2, emin -148, emax 128, subnormalized, nearest even), NaN canonical 0x7FC00000. ``boolean WORD`` runs a
Boolean Definition bit-sliced (`verity.circuits.evaluation.bits.evaluate_words`) against its word primitive's evaluator: WORD
is a scalar routine of `operations.math` at its statics (``ExpF32 routine=correctly_rounded``; `words.word`, whose evaluator is
the routine's reference), or a registered word primitive's id (``NcpRneClampI7_v1``) with its Boolean version
(`verity.circuits.ops.boolean.versions.boolean_version`); it takes one 32-bit word and gives one word of at most 32 bits.

Writes DIR/exhaustive-<fn>.json (``exhaustive-boolean-WORD.json``): the inputs checked, the mismatches (up to 1000, each the
input and the two words) and their count. A pass is a mismatch count of 0 over [0, 2^32).
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import struct
import sys
import time
from functools import cache

CHUNK = 1 << 18
NAN = 0x7FC00000


def _ctx():
    import gmpy2

    return gmpy2.context(precision=24, emin=-148, emax=128, subnormalize=True, round=gmpy2.RoundToNearest)


def _mpfr_word(fn: str, u: int) -> int:
    import gmpy2

    x = struct.unpack("<f", struct.pack("<I", u))[0]
    with _ctx():
        r = getattr(gmpy2, fn)(gmpy2.mpfr(x))
        if gmpy2.is_nan(r):
            return NAN
        return struct.unpack("<I", struct.pack("<f", float(r)))[0]


def _evaluator(fn: str):
    from operations.math import correctly_rounded as CR

    return {"log": CR.log_rn, "exp": CR.exp_rn}[fn].__wrapped__


def _static(text: str):
    """A static's value as the command line writes it: an integer, True, False, None, or the text itself."""
    if text.lstrip("-").isdigit():
        return int(text)
    return {"True": True, "False": False, "None": None}.get(text, text)


@cache
def _boolean(name: str, statics: tuple[str, ...]):
    """(the word primitive, its Boolean version) of the `operations.math` routine ``name`` at ``statics`` or of the registered
    word primitive whose id ``name`` is, refused unless it maps one 32-bit word to one of at most 32 bits."""
    from verity.circuits.codec import lookup_primitive
    from verity.circuits.defs import REGISTRY
    from verity.circuits.ops.boolean.versions import boolean_version

    from operations import catalog
    from operations.math import float as floats, int as ints, libdevice
    from operations.math.words import word as word_of

    routine = next((getattr(m, name) for m in (floats, ints, libdevice) if hasattr(m, name)), None)
    if routine is None:
        catalog.load()
        word = lookup_primitive(REGISTRY, name)
    else:
        word = word_of(routine, **{k: _static(v) for k, _, v in (s.partition("=") for s in statics)})
    params, ret = word.signature()
    if [(t.leaves, t.homogeneous_width()) for _, t in params] != [(1, 32)] or ret.leaves != 1 or ret.homogeneous_width() > 32:
        raise SystemExit(f"{word.id}: not one 32-bit word to one, so not this script's 2^32 inputs")
    return word, boolean_version(word)


def _chunk(args: tuple[str, tuple[str, ...], int, int]) -> tuple[int, int, list[tuple[int, int, int]]]:
    fn, word, lo, hi = args
    if fn == "boolean":
        import numpy as np

        from verity.circuits.evaluation.bits import evaluate_words

        word, bits = _boolean(word[0], word[1:])
        got = evaluate_words(bits, np.arange(lo, hi, dtype=np.uint64).reshape(-1, 1)).reshape(-1).tolist()
        want = [word.evaluate(u) for u in range(lo, hi)]
    else:
        ev = _evaluator(fn)
        got = [ev(u) for u in range(lo, hi)]
        want = [_mpfr_word(fn, u) for u in range(lo, hi)]
    return lo, hi - lo, [(u, g, w) for u, g, w in zip(range(lo, hi), got, want) if g != w]


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("fn", choices=("log", "exp", "boolean"))
    ap.add_argument("word", nargs="*", help="boolean: a routine of operations.math and its statics (ExpF32 routine=correctly_rounded), "
                                            "or a registered word primitive's id")
    ap.add_argument("--out", required=True)
    ap.add_argument("--procs", type=int, default=len(os.sched_getaffinity(0)))
    ap.add_argument("--lo", type=lambda s: int(s, 0), default=0)
    ap.add_argument("--hi", type=lambda s: int(s, 0), default=1 << 32)
    a = ap.parse_args(argv)
    if (a.fn == "boolean") != bool(a.word):
        ap.error("boolean takes a routine or a word primitive's id, and only boolean does")
    rec: dict = {"fn": a.fn}
    labels = ("evaluator", "mpfr")
    if a.fn == "boolean":
        word, bits = _boolean(a.word[0], tuple(a.word[1:]))
        rec.update(word=word.id, boolean=bits.id)
        labels = ("boolean", "word")
    jobs = [(a.fn, tuple(a.word), lo, min(lo + CHUNK, a.hi)) for lo in range(a.lo, a.hi, CHUNK)]
    every = max(1, len(jobs) // 64)
    checked, bad, t0 = 0, [], time.monotonic()
    print(f"{a.fn} {' '.join(a.word)}: [{a.lo:#x}, {a.hi:#x}) in {len(jobs)} chunks on {a.procs} processes", flush=True)
    with mp.Pool(a.procs) as pool:
        for i, (lo, n, b) in enumerate(pool.imap_unordered(_chunk, jobs), 1):
            checked += n
            bad += b
            if b or i % every == 0 or i == len(jobs):
                print(f"{i}/{len(jobs)} chunks, {checked} inputs, {len(bad)} mismatches, {time.monotonic() - t0:.0f} s"
                      + (f"; first in chunk {lo:#x}: {b[0]}" if b else ""), flush=True)
    os.makedirs(a.out, exist_ok=True)
    rec.update(lo=a.lo, hi=a.hi, checked=checked, mismatches=len(bad),
               first_mismatches=[{"x": f"{u:#010x}", labels[0]: f"{g:#010x}", labels[1]: f"{w:#010x}"}
                                 for u, g, w in sorted(bad)[:1000]])
    name = f"exhaustive-{a.fn}" + (f"-{rec['word']}" if a.word else "")
    with open(os.path.join(a.out, f"{name}.json"), "w") as f:
        json.dump(rec, f, indent=1)
    print(json.dumps({k: rec[k] for k in ("fn", "word", "boolean", "checked", "mismatches") if k in rec}), flush=True)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
