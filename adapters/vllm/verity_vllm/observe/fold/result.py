"""What `fold.fold` returns: the Program it built and its own records of how (each instance, read and write, sampled token,
error and layout), which the checks and the persisted summaries read."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from verity_vllm.observe.fold.resolver import ResolutionReport

__all__ = ["FoldResult"]


@dataclass
class FoldResult:
    program: Any
    spec: Any
    report: ResolutionReport
    digest: str
    outputs: dict[str, list]
    instances: list[dict] = field(default_factory=list)
    memory: dict = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    body: Any = None                      # the flat verity.circuits.defs.Body (nodes = instances in log order)
    steps: list[dict] = field(default_factory=list)      # per-step summaries
    errors: list[dict] = field(default_factory=list)     # Unresolved / fold errors recorded in development mode
    timings: dict = field(default_factory=dict)
    sampled: dict = field(default_factory=dict)          # request -> [(step, token id)] from SampleEnd, SERVED samples only
    #: request -> [(step, token id, logits position)] sampled at a partial-prefill / partial-recompute step and dropped by the
    #: engine (`StepStart.seq_lens[r] < prompt_len_r + served so far`): computed (TokenSelect instance in the Program), never
    #: served, never fed back
    discarded: dict = field(default_factory=dict)
    #: token rows past the prompt WITHOUT a StepLink that were wired to the served sample producing their
    #: position (post-preemption recompute): `{step, row, request, position, src_step, token}` — the audit evidence that the
    #: recompute wiring path was exercised (empty on a run without preemption)
    refed: list[dict] = field(default_factory=list)
    weights_type: Any = None
    params: tuple = ()
    requests: list = field(default_factory=list)         # the RunHeader's requests (request_id, prompt_token_ids, ...)
    #: the memory-access journal (exhaustive provenance).  Every read and write the fold made, in order, as plain
    #: dicts: {"seq", "event", "step", "kind": "alloc"|"free"|"root"|"read"|"write", "view": ViewDesc|None, "alloc": int,
    #: "rows": [row indices]|None (GatherMany), "refs": [(space, idx, lo, hi), ...] (reads: what the memory model
    #: answered; writes: what was stored), "what": str}.
    accesses: list[dict] = field(default_factory=list)
    #: each event the fold resolved, by its id: the part of its root's resolution that consumed it, ``as`` ``compute``,
    #: ``unsupported`` or a Transparent's effect (with its ``hint``, ``pattern`` and ``token``)
    resolved: dict[int, dict] = field(default_factory=dict)
    #: tensor-parallel rank log: {"rank", "world"} (None on a TP1 log); one record per collective the fold executed
    #: ({step, k, kind, site, rows, N, rank, world, event, own_view, fields:[{request, param, field, ordinal, rows, offset}]}); and the
    #: `peers_<i>` parameter layout (`_Fold._peers_layout`) -- what program.json states about the collective_received roots
    tp: dict | None = None
    collectives: list[dict] = field(default_factory=list)
    peers_layout: list[dict] = field(default_factory=list)
    #: the witness parameters (`WitnessInputs.layout`): parameter index, request, witness name and the leaf range each read took
    witness_layout: list[dict] = field(default_factory=list)
    #: a `registered_values` profile's supplied inputs (`_Fold.supplied`): the registered `values` and each request's `run_<i>`,
    #: every field's name, width, bits and leaf offset; empty otherwise
    supplied: dict = field(default_factory=dict)
    #: of a carried fold, each generator offset a step read before the log wrote it: its `carried_64` leaf (``param``,
    #: ``leaf``), the request and the step, whose `StepStart.generators` states it
    generators: list[dict] = field(default_factory=list)
    #: the Program's descriptor (`verity.circuits.codec.encode_program`) as built for the digest: `persist_program`
    #: writes THIS instead of encoding the same Program a second time (36 s + a second digest at B8 1024/128; the descriptor is the
    #: digest's input, so program.json's `program` and `digest` come from one encoding by construction)
    descriptor: Any = None

    @property
    def unresolved(self) -> int:
        return sum(1 for e in self.errors if e.get("class") == "Unresolved")

    @property
    def reference_eligible(self) -> bool:
        """A fold with ANY recorded error / Unsupported resolution is NOT eligible as an
        accepted reference Program (`gates.fold_integrity` applies the same rule to the persisted `fold_summary.json`)."""
        return not self.errors and int(getattr(self.report, "unsupported", 0) or 0) == 0
