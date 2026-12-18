"""φ of a row, and what a predicted Program is put beside a traced Build's with.

`phi_of` reads φ from a row's DECLARED inputs only (the row id, its workload manifest, the declared target
`target_family.declared_profile`, the pinned checkpoint's `config.json`), never from a Build output: the traced Programs are
what a prediction is compared with (`aot`).  `request_component`, `workload_program` and `predict_workload` compose the
predicted request Programs into GP-01's workload Program, `load_descriptor` reads a traced descriptor, and `code_version` is
the predictor's code, which a predicted row's record states.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import pkgutil
import subprocess
from pathlib import Path, PurePosixPath
from typing import Any

import verity
from verity.circuits.codec import descriptor_id

import verity_vllm
from verity_vllm.program import workload as W

from .build import BuildResult, Unexpressible, build_program
from .phi import Phi, hf_config_path, phi_of, sampling_of

__all__ = ["hf_config_path", "phi_of", "request_component", "sampling_of"]

# ------------------------------------------------------------------------------------------------------------------- φ of a row


# ------------------------------------------------------------------------------------------------------------------- the workload Program


def request_component(r: BuildResult) -> W.RequestComponent:
    """A predicted request Program (a `BuildResult`) as GP-01's component (`program.workload.program_component`): its own root,
    whose definitions are this process's, so nothing is decoded."""
    params = [(name, repr(t)) for name, t in r.program.fn.signature()[0]]
    fn = getattr(r.program, "program_fn_id", None) or descriptor_id(r.program.fn)
    return W.program_component(r.program.root, r.digest, fn, params)


def predict_workload(phi: Phi, comps: dict | None = None) -> dict:
    """`workload_program`'s digest, function id, root node count and lag."""
    wl = workload_program(phi, comps)
    return {"digest": wl.digest, "function": wl.fn.id[:300], "n_root_nodes": len(wl.program.root.body.nodes), "lag": wl.lag}



def request_id_of(index: int) -> str:
    """A request's id in every Program and record: `r<k>`, k its 0-based position in the workload manifest."""
    return f"r{int(index)}"


def workload_program(phi: Phi, comps: dict | None = None):
    """GP-01's composition (`program.workload.WorkloadProgram`) over the predicted request components, manifest order, with the
    lag the declared target resolves (`TargetProfile.lag()`); `comps` holds components already built (`request_component`), by
    (LP, T), so a caller that has each request's Program need not hold them all."""
    reqs = phi.requests
    if any(int(r.get("n") or 1) != 1 for r in reqs):
        raise Unexpressible("a request with n > 1 (parallel sampling) in the workload")
    comps = dict(comps or {})
    for LP, T in phi.request_shapes():
        if (LP, T) not in comps:
            comps[(LP, T)] = request_component(build_program(phi, "request", LP=LP, T=T))
    wreqs = []
    for i, q in enumerate(reqs):
        lp, mt = int(q["prompt_len"]), int(q["max_tokens"])
        wreqs.append(W.WorkloadRequest(request_id_of(i), i, lp, mt, int(q.get("arrive_step") or 0), comps[(lp, mt - 1)], T=mt - 1))
    return W.WorkloadProgram(wreqs, manifest_digest=None, lag=int(phi.target_profile().lag()))


# ------------------------------------------------------------------------------------------------------------------- a traced descriptor


def load_descriptor(path: str | os.PathLike) -> dict[str, Any]:
    with (gzip.open(path, "rb") if str(path).endswith(".gz") else open(path, "rb")) as f:
        return json.loads(f.read())


def _refs_view(a: dict) -> str:
    return json.dumps(a.get("refs"), sort_keys=True)[:240]


def first_divergence(pred: dict, traced: dict) -> dict:
    """The first place two descriptors differ, in the order a reader would look: program_fn, the definition sets, a shared
    definition's content, then the root body node by node (callee, form, argument types and references)."""
    if pred.get("program_fn") != traced.get("program_fn"):
        return {"where": "program_fn", "predicted": str(pred.get("program_fn"))[:300], "traced": str(traced.get("program_fn"))[:300]}
    dp, dt = pred["definitions"], traced["definitions"]
    root = traced.get("root")
    only_p, only_t = sorted(set(dp) - set(dt)), sorted(set(dt) - set(dp))
    if only_p or only_t:
        return {"where": "definitions", "only_predicted": only_p[:6], "only_traced": only_t[:6], "n_only_predicted": len(only_p),
                "n_only_traced": len(only_t)}
    differing = [k for k in sorted(dp) if k != root and dp[k] != dt[k]]
    if differing:
        k = differing[0]
        fields = sorted(f for f in set(dp[k]) | set(dt[k]) if dp[k].get(f) != dt[k].get(f))
        return {"where": "definition", "definition": k, "fields": fields, "n_differing": len(differing)}
    for key in ("types", "callees", "schema"):
        a, b = pred.get(key), traced.get(key)
        if a != b:
            a, b = a if a else [], b if b else []   # a table a descriptor leaves out, or holds empty, has no entry to show
            i = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
            return {"where": key, "index": i, "predicted": str(a[i] if i < len(a) else None)[:300], "traced": str(b[i] if i < len(b) else None)[:300],
                    "n_predicted": len(a), "n_traced": len(b)}
    bp, bt = dp[root]["body"], dt[root]["body"]
    cp, ct = pred["callees"], traced["callees"]
    tp, tt = pred["types"], traced["types"]
    for k, (x, y) in enumerate(zip(bp["nodes"], bt["nodes"])):
        if x == y:
            continue
        fx, fy = cp[x["fn"]], ct[y["fn"]]
        d = {"where": "root node", "node": k, "callee_predicted": fx[:200], "callee_traced": fy[:200]}
        if fx == fy:
            xs, ys = x.get("args"), y.get("args")   # a node that states no arguments has none to differ in
            for ai, (ax, ay) in enumerate(zip(xs if xs else [], ys if ys else [])):
                if ax != ay:
                    d.update(arg=ai, type_predicted=str(tp[ax["type"]])[:160], type_traced=str(tt[ay["type"]])[:160], refs_predicted=_refs_view(ax),
                             refs_traced=_refs_view(ay))
                    break
            else:
                d["fields"] = sorted(f for f in set(x) | set(y) if x.get(f) != y.get(f))
        return d
    if len(bp["nodes"]) != len(bt["nodes"]):
        return {"where": "root length", "n_predicted": len(bp["nodes"]), "n_traced": len(bt["nodes"])}
    if bp.get("ret") != bt.get("ret"):
        return {"where": "root ret", "predicted": json.dumps(bp.get("ret"))[:300], "traced": json.dumps(bt.get("ret"))[:300]}
    return {"where": "annotations or encoding only"}


# ------------------------------------------------------------------------------------------------------------------- the predictor's code


def code_version() -> str:
    """The predictor's code: a digest of the files git tracks in the two packages a predicted Program is built from (`verity`,
    `verity_vllm`), as they are on disk.  Only tracked files count (`git ls-files`), so a file a test, a build or a run writes into
    a package's tree (a `.lake`, a cache, a report) never moves it; an edit to a tracked file does.  A namespace package's portions
    are hashed as one tree, by path under the package, and only those holding a module, so neither sys.path order nor a directory
    that joined the namespace from the cwd moves it.  A portion outside a git checkout is refused: nothing says which of its files
    are source."""
    h = hashlib.sha256()
    for pkg in (verity, verity_vllm):
        files = []
        for root in (Path(r).resolve() for r in pkg.__path__ if any(pkgutil.iter_modules([r]))):
            ls = subprocess.run(["git", "-C", str(root), "ls-files", "-z"], capture_output=True)
            if ls.returncode:
                raise RuntimeError(f"code_version: {root} is not in a git checkout, so its tracked files aren't known; run from a "
                                   f"checkout (research ships one) ({ls.stderr.decode(errors='replace').strip()})")
            files += [(PurePosixPath(rel), root / rel) for rel in ls.stdout.decode().split("\0") if rel]
        for rel, p in sorted(files):
            if p.is_file():
                h.update(f"{pkg.__name__}/{rel}\0".encode() + hashlib.sha256(p.read_bytes()).digest())
    return h.hexdigest()[:16]
