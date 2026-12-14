"""A replayed window's recording on one rank (`pipeline.window_rerun.observe`: the observer's log of the steps it saw and
the operands and results of the steps it kept) read back as the kernel calls the fold names.

`fold_recording` folds the log under the launch's profile, as `call_match.check` folds a capture. A window's recording
has no run header, which the fold reads its requests and its target from, so the caller states them: ``target`` (the
launch's `TargetProfile`, as JSON) and ``requests`` (each request the recorded steps ran, with the token ids it had
before the first of them). The steps began before the log: what they read of earlier ones (a token, the K/V rows of
earlier positions) is carried in (`fold`'s ``carried``), and a Call's values are read from its snapshots. `Recorded.call` is one of a step's Calls, by its Definition and its place among the step's
Calls of it, in the order the engine launched them; `Recorded.io` its operand and result words as the recording holds
them; and `Recorded.evaluate` its Definition evaluated on its operands and held to its results (`call_eval.call_twin`).

An operand that is a registered value (a weight or a buffer of the model) is in a recording only where its replay kept
the model's (`window_rerun.Window.roots`): `io` leaves it out where it is not, and `evaluate` needs it.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import numpy as np

from verity_vllm.check.match import call_eval

__all__ = ["Recorded", "Unreadable", "fold_recording"]

#: a one-row GEMM of more output rows is evaluated on a sample of this many rows, beside its argmax row
ROWS_OVER, ROWS = 16384, 256


class Unreadable(LookupError):
    """A recording the fold does not read as Calls."""


class Recorded:
    """A folded recording: ``res`` the fold's result with each instance's Definition attached, ``store`` its snapshots,
    ``vals`` its values by provenance and ``registered`` the allocations of the model's weights and buffers."""

    def __init__(self, res: Any, store: Any, vals: Any, registered: frozenset[int] = frozenset()) -> None:
        self.res, self.store, self.vals, self.registered = res, store, vals, registered
        self._writes = call_eval.write_events(res)
        self._by_step: dict[int, dict[str, list[dict]]] = {}
        for m in sorted((m for m in res.instances if "const" not in m), key=lambda m: m["event"]):
            self._by_step.setdefault(m["step"], {}).setdefault(m["_spec"].id, []).append(m)

    @property
    def steps(self) -> list[int]:
        """The steps the fold read a Call of; the observer numbers the steps it saw from 0."""
        return sorted(self._by_step)

    def call(self, step: int, definition: str, place: int) -> dict:
        """Step ``step``'s Call number ``place`` of the Definition with id ``definition``."""
        calls = self._by_step.get(step, {}).get(definition, [])
        if not 0 <= place < len(calls):
            raise LookupError(f"recorded step {step} ran {len(calls)} calls of {definition}, and call {place} is asked for")
        return calls[place]

    def io(self, call: Mapping[str, Any]) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray]]:
        """The Call's operands by their place in its Definition's parameters, without the registered values the
        recording does not hold, and its results by return component: each one the recording has a view of, read from
        the last snapshot before another Call writes its allocation."""
        from verity_vllm.check.fold_compare import _component_ranges

        m = dict(call)
        node, operands = self.res.body.nodes[m["node"]], {}
        for k in range(len(node.args)):
            try:
                operands[k] = call_eval.operands(self.res, self.store, self.vals, m, upto=k + 1)[k]
            except LookupError:
                view = m["operand_views"][k] if k < len(m["operand_views"]) else None
                if view is None or view.alloc not in self.registered:
                    raise
        comps, views = _component_ranges(m), m["output_views"]
        first = len(comps) - len(views)
        results = {k: call_eval.producer_words(m, self.store, lo, hi, m["node"], self._writes).astype(np.uint64)
                   for k, (lo, hi) in enumerate(comps) if k >= first and views[k - first] is not None}
        return operands, results

    def evaluate(self, call: Mapping[str, Any]) -> dict[str, Any]:
        """The Call's Definition evaluated on its recorded operands against its recorded results (`call_eval.call_twin`:
        ``compared``, ``agree``, ``first_diff``); a wide one-row GEMM on a sample of its rows (`call_eval.gemm_rows_twin`)."""
        from verity.circuits.evaluation import evaluate_batch

        m, spec = dict(call), call["_spec"]
        if call_eval.gemm_rows(spec) and spec.bindings["N"] > ROWS_OVER:
            x = call_eval.operands(self.res, self.store, self.vals, m, upto=1)[0]
            return call_eval.gemm_rows_twin(self.store, m, x, ROWS, 0)
        if spec.name == "Embedding":
            tok = call_eval.operands(self.res, self.store, self.vals, m, upto=1)[0]
            spec, args = call_eval.embedding_operands(self.store, m, tok)
        else:
            args = call_eval.operands(self.res, self.store, self.vals, m)
        got = np.asarray(evaluate_batch(spec, *[w.reshape(1, -1) for w in args])).reshape(-1)
        return call_eval.call_twin(self.store, m, [int(x) for x in got], self._writes)


def fold_recording(directory: Path, *, role: str, hf_config: Mapping[str, Any], world: int, rank: int = 0,
                   kv_cache_dtype: str = "auto", repo: str | None = None, revision: str | None = None,
                   target: Mapping[str, Any] | None = None, requests: Iterable[Mapping[str, Any]] = (),
                   steps: Iterable[int] | None = None) -> Recorded:
    """The recording in ``directory`` folded under the profile of rank ``rank`` of a ``world``-way engine of
    ``hf_config``: every step its log holds, or ``steps`` of them alone, the log's first step 0 (the steps whose
    values the recording kept; of another step the fold then reads its allocations only). Refused (`Unreadable`)
    where the fold reads no Call of it."""
    from verity_vllm.check import fold_compare
    from verity_vllm.check.fold_compare import SnapshotStore, Values, _attach_specs
    from verity_vllm.observe.events import SCHEMA, Note, Root, RunHeader, StorageAlloc, StorageFree
    from verity_vllm.observe.fold.fold import FoldError, fold
    from verity_vllm.observe.fold.profiles.generic import build_profile
    from verity_vllm.observe.log import read_log, split_steps

    for dt in ("float8_e4m3fn", "float8_e5m2", "float8_e8m0fnu"):
        fold_compare._NP.setdefault(dt, np.uint8)
    directory = Path(directory)
    events = list(read_log(directory / "log.jsonl.gz"))
    if steps is not None:
        keep, between = frozenset(steps), (StorageAlloc, StorageFree, Root, Note)
        events = [e for pre, step in split_steps(events)
                  for e in (*pre, *(step if step and step[0].step in keep else (x for x in step if isinstance(x, between))))]
    if not any(isinstance(e, RunHeader) for e in events):
        workload = {"requests": [{"request_id": r["request_id"], "prompt_token_ids": list(r["prompt_token_ids"]),
                                  **({"seed": r["seed"]} if r.get("seed") is not None else {})} for r in requests],
                    "sampling": {"greedy": False}}
        profile = {"cache": {"kv_cache_dtype": kv_cache_dtype}, **({"target": dict(target)} if target else {})}
        notes = {"tp2": {"rank": rank, "world_size": world}} if world > 1 else {}
        events.insert(0, RunHeader(SCHEMA, "", "", profile, {"repo": repo, "revision": revision}, workload, notes))
    made = build_profile(role, world, hf_config=dict(hf_config), repo=repo, revision=revision, kv_cache_dtype=kv_cache_dtype)
    try:
        res = fold(events, made, strict=False, with_program=False, check_widths=False, carried=True)
    except FoldError as e:
        raise Unreadable(f"the fold does not read {directory}: {e}") from e
    _attach_specs(res)
    store = SnapshotStore(directory)
    registered = frozenset(e.view.alloc for e in events if isinstance(e, Root) and e.role in ("weight", "buffer"))
    carried = frozenset(i for i, (name, _) in enumerate(res.params) if name.startswith("carried_"))

    class Held(Values):
        def of_run(self, space: str, idx: int, lo: int, hi: int) -> np.ndarray:
            if space == "p" and idx in carried:
                raise LookupError("a value the recorded steps carried in, which no snapshot holds")
            return super().of_run(space, idx, lo, hi)
    recorded = Recorded(res, store, Held(res, store, None), registered)
    if not recorded.steps:
        errors = list(getattr(res, "errors", ()))
        raise Unreadable(f"the fold reads no Call of {directory}: {len(errors)} errors, the first "
                         f"{[str(e)[:200] for e in errors[:3]]}")
    return recorded
