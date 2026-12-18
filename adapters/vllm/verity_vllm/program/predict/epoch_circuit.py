"""An epoch's circuit description, compiled from its advice one record at a time.

The compiler is a step function. `Compiler.feed` takes one advice record, a record of the engine's step trace
(`verity_vllm.engine.step_trace`: a request's arrival, an engine step's rows, a boundary), and returns the circuit
records it appends; it reads no value and nothing but the advice and φ, the launch it was registered for
(`program.predict.phi.Phi`). What it keeps from record to record is bounded by the launch: each open request's prompt
length and sampling (kept one step past its finish: under async scheduling the step after a request's last still
holds its row), each template, segment and wiring named so far, with each template's unit count, and the stage-one block
the next step is in.
`compile_records` scans it over a whole advice. An advice is at most the length its compiler was registered with
(``advice_bits``, the public advice length limit), the bits of its records' lines as the step trace writes them apart
from their request values (`step_trace.split`: of an advice recorded as one file, its records without them), and the
compiler refuses a record past it.

A circuit record is one JSON object, of ``kind``:

- ``header``: the `SCHEMA` and ``ranks``, the tensor-parallel world;
- ``template``: template ``template`` (its number), named at its first unit: ``id``, the Definition every rank runs for
  it, or ``ids``, rank r's where they differ (the embedding's shard); for calls no Definition states, ``gap`` (why),
  ``route`` (the call) and ``what`` (its statics) in place of them, so a description says what of the epoch it does not
  state;
- ``segment`` and ``wiring``: segment or wiring ``segment``/``wiring`` (its name, `wiring.named` of its body), named at the
  first step it wires, with its ``units`` or its ``items`` (`program.predict.wiring`);
- ``step``: engine step ``step`` in stage-one block ``block``, its ``units``, ``[template, n, at]`` each: every rank
  runs n more units of the template, units ``at`` up to ``at + n`` of the epoch's; and its ``wires``, ``{"wiring",
  "params"}``: its calls in the fold's order, each with its site and its operands' sources (`wiring.expand` at a rank),
  or in their place ``unwired``, why the description states none;
- ``boundary``: boundary ``boundary`` falls before step ``before_step``. Stage-one block k is the steps from boundary k
  up to boundary k + 1.

A unit is one call of its template's Definition and a stage-two block; a step's units of one template are in the order
the engine launches them. The model is φ's description (`engine.profiles.model_description`). Each kernel is the one the
registered launch runs eagerly at the step's tokens: for a dense decoder its batch-invariant launch at one rank
(`program.predict.dense_needs.DenseNeeds`), for sparse latent attention `program.predict.step_needs.StepNeeds`, which
counts what `predict.dsa` writes; or, where the advice's header states
an engine drafting with its MTP layer over an fp8 cache, the one that served engine runs at the stated rank
(`program.predict.served_needs.ServedNeeds`: its captured graphs' launches, its prompts' chunks and its draft passes, a
step it does not count refused in place). The wires are stated for that served engine's steps
(`program.predict.served_wires.ServedWires`, which says of a step it states none for why not).
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Iterator, Mapping
from typing import TYPE_CHECKING, Any

from verity_vllm.engine.profiles.model_description import Attention, SparseMLA, describe
from verity_vllm.engine.step_trace import record_line, sampling_kinds, split
from verity_vllm.program.predict import served_needs
from verity_vllm.program.predict.dense_needs import DenseNeeds
from verity_vllm.program.predict.phi import Phi
from verity_vllm.program.predict.served_needs import Need
from verity_vllm.program.predict.served_wires import (
    ServedWires,
    registered_weight_fields,
)
from verity_vllm.program.predict.wiring import named
from verity_vllm.records.schema_ids import EPOCH_ADVICE_SCHEMA as ADVICE_SCHEMA
from verity_vllm.records.schema_ids import EPOCH_CIRCUIT_SCHEMA as SCHEMA

if TYPE_CHECKING:
    from verity_vllm.program.predict.step_needs import StepNeeds

__all__ = ["SCHEMA", "Compiler", "compile_records", "sampling_kinds", "unit_at"]

class Compiler:
    """The step function for φ (module docstring). ``flashinfer_sampler``: whether the launch runs vLLM's FlashInfer
    sampler, its default; ``advice_bits``: the most bits of advice it compiles (None: no limit). ``read_bits`` is how
    many it has read."""

    def __init__(self, phi: Phi, *, flashinfer_sampler: bool = True, advice_bits: int | None = None) -> None:
        self.phi = phi
        self.desc = describe(phi.hf_config)
        self.needs: StepNeeds | None = None
        self.advice_bits, self.read_bits = advice_bits, 0
        self._split = True
        self.served: served_needs.ServedNeeds | None = None
        self.dense: DenseNeeds | None = None
        self.wires: ServedWires | None = None
        self.named: set[str] = set()
        self.prompts: dict[str, int] = {}
        self._previous: Mapping[str, Any] | None = None
        self.ranks = int(phi.tp["world"])
        self.flashinfer_sampler = flashinfer_sampler
        self.block = -1
        self.templates: dict[Need | str, int] = {}
        self.units: list[int] = []
        self.sampling: dict[str, tuple[str, ...]] = {}
        self._finished: list[str] = []
        self._opened = False
        self._shard: Need | None = None
        self._shards: list[str] = []
        spec = (phi.engine or {}).get("speculative")
        self._draft = Need("mtp-draft", f"draft{{{','.join(f'{k}={v}' for k, v in sorted(spec.items()))}}}",
                           "speculative decoding's draft", "no") if spec else None

    def _eager(self) -> StepNeeds:
        """The needs of the launch φ registers, run eagerly (`step_needs.StepNeeds`), made at the first step the advice's
        header states no served engine for."""
        if self.needs is None:
            from verity_vllm.program.predict.step_needs import StepNeeds
            self.needs = StepNeeds(self.phi, routes={})
            V, H = int(self.needs.C["V"]), self.needs.H
            self._shard = self.needs.kind("embedding_shard", VS=V, H=H, START=self.needs.net.rank * V)
            doc = self.phi.to_json()
            self._shards = [StepNeeds(Phi.from_json({**doc, "tp": {**doc["tp"], "rank": r}}), routes={}).kind(
                "embedding_shard", VS=V, H=H, START=r * V).id for r in range(self.ranks)]
        return self.needs

    def _template(self, need: Need, out: list[dict[str, Any]]) -> int:
        # a Definition is one template, whichever of the decoder's calls runs it
        key = need if need.gap else need.id
        t = self.templates.get(key)
        if t is None:
            t = self.templates[key] = len(self.units)
            self.units.append(0)
            named = ({"gap": need.gap, "route": need.route, "what": need.id} if need.gap else
                     {"ids": self._shards} if self._shard is not None and need.id == self._shard.id else {"id": need.id})
            out.append({"kind": "template", "template": t, **named})
        return t

    def _serve(self, config: Mapping[str, Any]) -> None:
        """Take the served engine's needs where the advice's header states the engine they count: MTP drafting over an
        fp8 cache at any number of ranks, its CUDA graphs at vLLM's sizes for the stated limits."""
        spec = config.get("speculative")
        if not isinstance(self.desc.layers[0].attention, SparseMLA) or not self.desc.draft:
            return
        if not isinstance(spec, Mapping) or spec.get("method") != "mtp" or config.get("kv_cache_dtype") != "fp8":
            return
        k, tp = int(spec["num_speculative_tokens"]), self.phi.target_profile()
        sizes = served_needs.capture_sizes(k, int(config["max_num_seqs"]), int(config["max_num_batched_tokens"]))
        ranks = [served_needs.ServedNeeds(self.phi.hf_config, world=self.ranks, rank=r, target=tp, capture_sizes=sizes, k=k)
                 for r in range(self.ranks)]
        self.served, self._draft = ranks[int(self.phi.tp["rank"])], None
        self._shard, self._shards = self.served.shard(), [s.shard().id for s in ranks]
        self.wires = ServedWires(self.served, registered_weight_fields(self.phi, str(config["kv_cache_dtype"])))

    def _served_step(self, record: Mapping[str, Any], out: list[dict[str, Any]]) -> tuple[Counter[Need], dict[str, Any]]:
        assert self.served is not None and self.wires is not None
        greedy = {rid: kinds[0] == "greedy" for rid, kinds in self.sampling.items()}
        asked = served_needs.step_requests(record, self._previous, self.prompts, greedy)
        launch = self.served.launch(sum(r.rows for r in asked))
        need = self.served.step(asked, launch)
        why = self.wires.refusal(asked, launch)
        if why:
            return need, {"unwired": why}
        items, segments = self.wires.wiring(asked, launch)
        for name, _ in items:
            if name not in self.named:
                self.named.add(name)
                out.append({"kind": "segment", "segment": name, "units": segments[name]})
        wiring = named(items)
        if wiring not in self.named:
            self.named.add(wiring)
            out.append({"kind": "wiring", "wiring": wiring, "items": items})
        return need, {"wires": {"wiring": wiring, "params": self.wires.params(asked, launch)}}

    def feed(self, record: Mapping[str, Any]) -> list[dict[str, Any]]:
        """The circuit records one advice record appends; refused where it takes the advice past ``advice_bits``."""
        if record["kind"] == "header":
            self._split = record.get("advice") == ADVICE_SCHEMA
        advice = dict(record) if self._split else split(dict(record))[0]
        self.read_bits += 8 * len(record_line(advice).encode())
        if self.advice_bits is not None and self.read_bits > self.advice_bits:
            raise ValueError(f"the advice is past the {self.advice_bits} bits its compiler is registered for: its "
                             f"{record['kind']} record takes it to {self.read_bits}")
        out: list[dict[str, Any]] = []
        if not self._opened:
            self._opened = True
            out.append({"kind": "header", "schema": SCHEMA, "ranks": self.ranks})
        kind = record["kind"]
        if kind == "header":
            self._serve(record["config"])
        elif kind == "arrive":
            # an advice recorded as one file with its request values states the sampling itself
            self.sampling[record["request"]] = tuple(record["kinds"]) if "kinds" in record else sampling_kinds(record["sampling"])
            self.prompts[record["request"]] = int(record.get("prompt_len") or 0)
        elif kind == "boundary":
            self.block = int(record["boundary"])
            out.append({"kind": "boundary", "boundary": self.block, "before_step": int(record["before_step"])})
        elif kind == "step":
            rows = [(rid, int(start or 0), int(n)) for rid, start, n in record["rows"]]
            tokens = sum(n for _, _, n in rows)
            kinds = Counter(k for rid, _, _ in rows for k in self.sampling[rid])
            if self.served is not None:
                need, wires = self._served_step(record, out)
            elif all(isinstance(layer.attention, Attention) for layer in self.desc.layers):
                if self.dense is None:
                    self.dense = DenseNeeds(self.desc, self.phi.target_profile(), self.ranks)
                need = self.dense.step([(start, n) for _, start, n in rows], [self.sampling[rid][0] == "greedy" for rid, _, _ in rows])
                wires = {"unwired": "the dense decoder's wires are not stated"}
            else:
                need = self._eager().step(tokens, tokens, [(n, start) for _, start, n in rows], [], len(rows), kinds,
                                       self.flashinfer_sampler)
                wires = {"unwired": "the eager launch, whose wires are not stated"}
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
            out.append({"kind": "step", "step": int(record["step"]), "block": self.block, "units": units, **wires})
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
