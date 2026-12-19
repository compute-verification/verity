"""What the readers of a derived Program share: its recorded flat body re-emitted over new arguments (`replayer`), and every
value of a Program from its inputs (`materialize`)."""
from __future__ import annotations

from typing import Any

from verity.circuits.defs import Body, Builder
from verity.circuits.evaluation.reference import evaluate_region
from verity.circuits.layout import resolve
from verity.circuits.refs import Affine, Coll, Concat, PartLog, Refs, Strided, concat, prefix_runs, runs

__all__ = ["materialize", "replayer", "substitute"]

Env = dict[tuple[str, int], Any]


def _scattered(p: Refs) -> bool:
    """A `Strided` whose runs are one leaf or one short row each (a transposed weight, a row repeated): at a model's sizes
    over a million runs, so it is rebased whole and never substituted run by run."""
    if not isinstance(p, Strided) or (p.outer_stride == 0 and p.inner_stride == 0):
        return False
    if p.inner == 1:
        return p.outer_stride not in (0, 1)
    return p.inner_stride != 1 or (p.outer_stride == 0 and p.count > p.inner)


def _rebase(p: Strided, env: Env) -> Strided | None:
    """``p`` on the target's refs when those over its leaf span are one contiguous run, so every leaf moves by one shift."""
    outer = -(-p.count // p.inner)
    last = p.count - (outer - 1) * p.inner
    leaves = [p.base + q * p.outer_stride + r * p.inner_stride
              for q in {0, max(outer - 2, 0), outer - 1} for r in (0, (last if q == outer - 1 else p.inner) - 1)]
    lo, hi = min(leaves), max(leaves) + 1
    t = env[(p.space, p.idx)].slice(lo, hi)
    if isinstance(t, Affine) and t.count == hi - lo:
        return Strided(t.space, t.idx, t.base + (p.base - lo), p.inner, p.outer_stride, p.inner_stride, p.count)
    return None


def _run_by_run(refs: Refs, env: Env) -> list[Refs]:
    return [env[(space, idx)].slice(lo, hi) for space, idx, lo, hi in runs(refs)]


def _substitute_scattered(refs: Refs, env: Env) -> Refs | None:
    """``refs`` part by part where a scattered part rebases; None where none does. A `Concat` cut from a `PartLog` keeps the
    memoised path: its parts are attention prefixes, never scattered."""
    if isinstance(refs, Concat):
        if refs.prefix is not None:
            return None
        parts = refs.parts
    elif _scattered(refs):
        parts = (refs,)
    else:
        return None
    rebased = [_rebase(p, env) if _scattered(p) else None for p in parts]
    if not any(r is not None for r in rebased):
        return None
    return concat([x for p, r in zip(parts, rebased) for x in ([r] if r is not None else _run_by_run(p, env))])


def substitute(refs: Refs, env: Env, logs: dict[int, tuple[PartLog, PartLog]] | None = None) -> Refs:
    """``refs`` with every (space, idx) run replaced by that run of ``env[(space, idx)]``. ``logs`` (one per ``env``) maps a
    `PartLog` the body cut ``refs`` from to the log of its substituted shared runs, so the runs every longer cut shares
    are substituted once."""
    fast = _substitute_scattered(refs, env)
    if fast is not None:
        return fast
    rs, log, shared = prefix_runs(refs)
    if log is None or logs is None or shared == 0:
        parts = [env[(space, idx)].slice(lo, hi) for space, idx, lo, hi in rs]
        return concat(parts) if parts else refs
    hit = logs.get(id(log))
    if hit is None or hit[0] is not log:
        hit = logs[id(log)] = (log, PartLog())
    done = hit[1]
    if len(done) < shared:
        for space, idx, lo, hi in log.shared_runs(len(done), shared):
            done.append(env[(space, idx)].slice(lo, hi))
    return done.cut(shared, [env[(space, idx)].slice(lo, hi) for space, idx, lo, hi in rs[shared:]])


def replayer(body: Body):
    """A body builder that re-emits the recorded flat ``body`` over the arguments it is given."""
    def replay(B: Builder, S, *args: Coll) -> Coll:
        env: Env = {("p", i): a.refs for i, a in enumerate(args)}
        logs: dict[int, tuple[PartLog, PartLog]] = {}
        for k, node in enumerate(body.nodes):
            colls = [Coll(a.type, substitute(a.refs, env, logs)) for a in node.args]
            if node.form in ("call", "primitive"):
                out = B.call(node.fn, *colls, name=node.name)
            elif node.form == "batch":
                out = B.batch(node.fn, *colls, axes=node.axes, n=node.n, name=node.name)
            else:
                out = B.scan(node.fn, colls[0], xs=colls[1:1 + node.n_xs], shared=colls[1 + node.n_xs:], n=node.n,
                             name=node.name)
            env[("n", k)] = out.refs
        return Coll(body.ret_type, substitute(body.ret, env))
    return replay


def materialize(program, inputs: list[list[int]]) -> dict[int, int]:
    """``program``'s every value on ``inputs`` (one flat word list an input, in leaf order), by root gate index."""
    circuit = program.circuit
    values: dict[int, int] = {}
    for i, words in enumerate(inputs):
        coll = program.input_coll(i)
        if coll.type.leaves != len(words):
            raise ValueError(f"input {i}: expected {coll.type.leaves} words, got {len(words)}")
        for j, word in enumerate(words):
            values[resolve(circuit.root_scope, coll.refs[j])] = word
    evaluate_region(circuit, circuit[0:program.gates], values)
    return values
