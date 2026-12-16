"""An epoch's circuit description, compiled from its advice one record at a time.

The compiler is a step function. `Compiler.feed` takes one advice record, a record of the engine's step trace
(`verity_vllm.engine.step_trace`: a request's arrival, an engine step's rows, a boundary), and returns the circuit
records it appends; it reads no value and nothing but the advice and φ, the launch it was registered for
(`program.predict.phi.Phi`). What it keeps from record to record is bounded by the launch: each open request's prompt
length and sampling (kept one step past its finish: under async scheduling the step after a request's last still
holds its row), each template named so far with its unit count, and the stage-one block the next step is in.
`compile_records` scans it over a whole advice.

A circuit record is one JSON object, of ``kind``:

- ``header``: the `SCHEMA` and ``ranks``, the tensor-parallel world;
- ``template``: template ``template`` (its number), named at its first unit: ``id``, the Definition every rank runs for
  it, or ``ids``, rank r's where they differ (the embedding's shard); for calls no Definition states, ``gap`` (why),
  ``route`` (the call) and ``what`` (its statics) in place of them, so a description says what of the epoch it does not
  state;
- ``step``: engine step ``step`` in stage-one block ``block``, and its ``units``, ``[template, n, at]`` each: every rank
  runs n more units of the template, units ``at`` up to ``at + n`` of the epoch's;
- ``boundary``: boundary ``boundary`` falls before step ``before_step``. Stage-one block k is the steps from boundary k
  up to boundary k + 1.

A unit is one call of its template's Definition and a stage-two block; a step's units of one template are in the order
the engine launches them. Each kernel is the one the registered launch runs eagerly at the step's tokens
(`program.predict.step_needs.StepNeeds`, which counts what `predict.dsa` writes), or, where the advice's header states
an engine drafting with its MTP layer over an fp8 cache at two ranks or more, the one that served engine runs
(`program.predict.served_needs.ServedNeeds`: its captured graphs' launches and its draft passes, a step with a
prompt's rows refused in place). The description states no wire yet: which unit reads which.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Iterator, Mapping
from typing import Any

from verity_vllm.program.predict import served_needs
from verity_vllm.program.predict.phi import Phi
from verity_vllm.program.predict.step_needs import Need, StepNeeds
from verity_vllm.records.schema_ids import EPOCH_CIRCUIT_SCHEMA as SCHEMA

__all__ = ["SCHEMA", "Compiler", "compile_records", "sampling_kinds", "unit_at"]

#: the sampling parameters that leave a request's outputs out of what its next token is selected from, by their default
PENALTIES = (("presence_penalty", 0.0), ("frequency_penalty", 0.0), ("repetition_penalty", 1.0))


def sampling_kinds(sampling: Mapping[str, Any]) -> tuple[str, ...]:
    """A request's sampling parameters (an ``arrive`` record's) as the sampler routes them: ``greedy``, ``seeded`` or
    ``random``, then each filter and extra it applies (``top_k``, ``top_p``, ``min_p``, ``penalties``)."""
    kinds = ["greedy" if float(sampling.get("temperature") or 0.0) < 1e-5 else
             "seeded" if sampling.get("seed") is not None else "random"]
    if kinds[0] != "greedy":
        kinds += [k for k, on in (("top_k", int(sampling.get("top_k") or 0) > 0),
                                  ("top_p", float(sampling.get("top_p") or 1.0) < 1.0),
                                  ("min_p", float(sampling.get("min_p") or 0.0) > 0.0)) if on]
    if any(float(sampling.get(name) or default) != default for name, default in PENALTIES):
        kinds.append("penalties")
    return tuple(kinds)


class Compiler:
    """The step function for φ (module docstring). ``flashinfer_sampler``: whether the launch runs vLLM's FlashInfer
    sampler, its default."""

    def __init__(self, phi: Phi, *, flashinfer_sampler: bool = True) -> None:
        self.phi, self.needs = phi, StepNeeds(phi, routes={})
        self.served: served_needs.ServedNeeds | None = None
        self.prompts: dict[str, int] = {}
        self._previous: Mapping[str, Any] | None = None
        self.ranks = self.needs.W
        self.flashinfer_sampler = flashinfer_sampler
        self.block = -1
        self.templates: dict[Need | str, int] = {}
        self.units: list[int] = []
        self.sampling: dict[str, tuple[str, ...]] = {}
        self._finished: list[str] = []
        self._opened = False
        V, H = int(self.needs.C["V"]), self.needs.H
        self._shard = self.needs.kind("embedding_shard", VS=V, H=H, START=self.needs.net.rank * V)
        doc = phi.to_json()
        self._shards = [StepNeeds(Phi.from_json({**doc, "tp": {**doc["tp"], "rank": r}}), routes={}).kind(
            "embedding_shard", VS=V, H=H, START=r * V).id for r in range(self.ranks)]
        spec = (phi.engine or {}).get("speculative")
        self._draft = Need("mtp-draft", f"draft{{{','.join(f'{k}={v}' for k, v in sorted(spec.items()))}}}",
                           "speculative decoding's draft", "no") if spec else None

    def _template(self, need: Need, out: list[dict[str, Any]]) -> int:
        # a Definition is one template, whichever of the decoder's calls runs it
        key = need if need.gap else need.id
        t = self.templates.get(key)
        if t is None:
            t = self.templates[key] = len(self.units)
            self.units.append(0)
            named = ({"gap": need.gap, "route": need.route, "what": need.id} if need.gap else
                     {"ids": self._shards} if need.id == self._shard.id else {"id": need.id})
            out.append({"kind": "template", "template": t, **named})
        return t

    def _serve(self, config: Mapping[str, Any]) -> None:
        """Take the served engine's needs where the advice's header states the engine they count: MTP drafting over an
        fp8 cache at two ranks or more (they count its collectives), its CUDA graphs at vLLM's sizes for the stated
        limits."""
        spec = config.get("speculative")
        if (self.ranks < 2 or not isinstance(spec, Mapping) or spec.get("method") != "mtp"
                or config.get("kv_cache_dtype") != "fp8"):
            return
        k, tp = int(spec["num_speculative_tokens"]), self.phi.target_profile()
        sizes = served_needs.capture_sizes(k, int(config["max_num_seqs"]), int(config["max_num_batched_tokens"]))
        ranks = [served_needs.ServedNeeds(self.phi.hf_config, world=self.ranks, rank=r, target=tp, capture_sizes=sizes, k=k)
                 for r in range(self.ranks)]
        self.served, self._draft = ranks[int(self.phi.tp["rank"])], None
        self._shard, self._shards = self.served.shard(), [s.shard().id for s in ranks]

    def _served_step(self, record: Mapping[str, Any]) -> Counter[Need]:
        assert self.served is not None
        greedy = {rid: kinds[0] == "greedy" for rid, kinds in self.sampling.items()}
        asked = served_needs.step_requests(record, self._previous, self.prompts, greedy)
        return self.served.step(asked, self.served.launch(sum(r.rows for r in asked)))

    def feed(self, record: Mapping[str, Any]) -> list[dict[str, Any]]:
        """The circuit records one advice record appends."""
        out: list[dict[str, Any]] = []
        if not self._opened:
            self._opened = True
            out.append({"kind": "header", "schema": SCHEMA, "ranks": self.ranks})
        kind = record["kind"]
        if kind == "header":
            self._serve(record.get("config") or {})
        elif kind == "arrive":
            self.sampling[record["request"]] = sampling_kinds(record["sampling"])
            self.prompts[record["request"]] = int(record.get("prompt_len") or 0)
        elif kind == "boundary":
            self.block = int(record["boundary"])
            out.append({"kind": "boundary", "boundary": self.block, "before_step": int(record["before_step"])})
        elif kind == "step":
            rows = [(rid, int(start or 0), int(n)) for rid, start, n in record["rows"]]
            tokens = sum(n for _, _, n in rows)
            kinds = Counter(k for rid, _, _ in rows for k in self.sampling[rid])
            need = (self._served_step(record) if self.served is not None else
                    self.needs.step(tokens, tokens, [(n, start) for _, start, n in rows], [], len(rows), kinds,
                                    self.flashinfer_sampler))
            self._previous = record
            if self._draft is not None:
                need[self._draft] += len(rows)
            per: dict[int, int] = {}
            for nd, n in need.items():
                t = self._template(nd, out)
                per[t] = per.get(t, 0) + n
            units = []
            for t, n in per.items():
                units.append([t, n, self.units[t]])
                self.units[t] += n
            out.append({"kind": "step", "step": int(record["step"]), "block": self.block, "units": units})
            for rid in self._finished:
                self.sampling.pop(rid, None)
                self.prompts.pop(rid, None)
            self._finished = list(record.get("finished") or ())
        elif kind == "finish":
            self._finished.append(record["request"])
        return out


def compile_records(phi: Phi, advice: Iterable[Mapping[str, Any]], *, flashinfer_sampler: bool = True) -> Iterator[dict[str, Any]]:
    """The circuit records of a whole ``advice``, in order."""
    compiler = Compiler(phi, flashinfer_sampler=flashinfer_sampler)
    for record in advice:
        yield from compiler.feed(record)


def unit_at(circuit: Iterable[Mapping[str, Any]], template: int, unit: int) -> tuple[int, int]:
    """Where the description ``circuit`` puts unit ``unit`` of ``template``: its engine step, and its place among the
    step's units of the template. Refused for a unit the description does not hold."""
    for record in circuit:
        if record["kind"] == "step":
            for t, n, at in record["units"]:
                if t == template and at <= unit < at + n:
                    return int(record["step"]), unit - at
    raise LookupError(f"the description holds no unit {unit} of template {template}")
