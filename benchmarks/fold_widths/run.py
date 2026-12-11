"""What folding a stand-in capture costs, and the share of it `Builder.finish`'s width check (`E_REINTERPRET`) takes.

The input is a `verity-vllm call-match capture` directory (its `log/`, `checkpoints.json` and `checkpoint/config.json`): the
GLM-5.3 one-card stand-in served on the B300, one request of 300 prompt tokens and 2 more, which `run.sh` captures on one
GPU unless given ``CAPTURE=DIR``. The fold reads its profile from the directory alone (the role, repository and revision
`checkpoints.json` names, the cut config and the log's KV cache dtype). It stops at the flat body, as the Match's fold does: the
Program's encoding needs more memory than one CPU job is given.

    verity bench fold_widths --capture DIR --out OUT [--guard DIGEST]

prints `FOLD-WIDTHS fold_s=.. finish_s=.. calls=.. digest=..`, writes OUT/fold_widths.json (those, `FoldResult.timings` and
peak RSS) and records `circuits/fold-widths-fold-seconds`. The digest is SHA-256 over the body: its parameters, return
type and gate offsets, and each node's form, Definition, arguments and shape. `--guard DIGEST` fails the run unless the
digest is DIGEST: a faster width check folds to the same body, so the digest the code before the change gives on the same
capture is the guard. The target is a fold of at most 600 s: the fold is the first step of every Match and replay, and a served
window's capture is larger.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import resource
import sys
import time
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--capture", type=Path, required=True, help="a `call-match capture` directory")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--guard", metavar="DIGEST", help="exit 1 unless the body digest is DIGEST")
    a = ap.parse_args(argv)

    from verity.circuits import defs
    from verity_vllm.observe.events import RunHeader
    from verity_vllm.observe.fold.fold import fold
    from verity_vllm.observe.fold.profiles.generic import build_profile
    from verity_vllm.observe.log import read_log

    ck = json.loads((a.capture / "checkpoints.json").read_text())["checkpoints"][0]
    events = list(read_log(a.capture / "log" / "log.jsonl.gz"))
    kv = next(e for e in events if isinstance(e, RunHeader)).profile["cache"]["kv_cache_dtype"]
    profile = build_profile(ck["role"], 1, hf_config=json.loads((a.capture / "checkpoint" / "config.json").read_text()),
                            repo=ck["repo"], revision=ck["revision"], kv_cache_dtype=kv)
    finish_s = [0.0]
    real = defs.Builder.finish

    def timed(self, *args, **kw):
        t0 = time.perf_counter()
        try:
            return real(self, *args, **kw)
        finally:
            finish_s[0] += time.perf_counter() - t0

    defs.Builder.finish = timed
    t0 = time.perf_counter()
    res = fold(events, profile, strict=False, with_program=False)
    fold_s = time.perf_counter() - t0
    digest = body_digest(res.body)
    doc = {"capture": str(a.capture), "fold_s": round(fold_s, 1), "finish_s": round(finish_s[0], 1), "calls": len(res.instances),
           "refused": res.report.unsupported, "errors": len(res.errors), "digest": digest, "timings": res.timings,
           "peak_gib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1 << 20), 1)}
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "fold_widths.json").write_text(json.dumps(doc, indent=1) + "\n")
    print(f"FOLD-WIDTHS fold_s={doc['fold_s']} finish_s={doc['finish_s']} calls={doc['calls']} digest={digest}")
    bad = bool(a.guard) and digest != a.guard
    if bad:
        print(f"guard: the body digest is {digest}, not {a.guard}", file=sys.stderr)
    from verity_bench import kit
    w = kit.writer(a.out)
    w.validation("failed" if bad else "passed", "the body digest against --guard",
                 f"digest {digest}" + (f", guard {a.guard}" if a.guard else ", no guard given"))
    w.measurement("circuits/fold-widths-fold-seconds", None if bad else doc["fold_s"], "seconds", mark="measured",
                  why="the body digest is not the guard's" if bad else None,
                  extra={k: doc[k] for k in ("finish_s", "calls", "digest", "peak_gib")})
    return 1 if bad else 0


def body_digest(body) -> str:
    h = hashlib.sha256()
    for part in (repr(body.params), repr(body.ret_type), repr(body.ret), repr(body.offsets)):
        h.update(part.encode() + b"\0")
    for n in body.nodes:
        fn = getattr(n.fn, "id", None) or f"{n.fn.name}_v{n.fn.version}"
        h.update(repr((n.form, fn, n.args, n.out, n.axes, n.n, n.n_xs)).encode() + b"\0")
    return h.hexdigest()


if __name__ == "__main__":
    sys.exit(main())
