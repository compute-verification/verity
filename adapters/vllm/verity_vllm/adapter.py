"""The vLLM adapter's interface to Verity's prover: what it registers, and each epoch's advice, circuit description and
values. Only the prover's code calls it; the adapter commits, samples, proves and decides nothing.

    adapter = Adapter(directory, phi, checkpoint, second=..., advice_bits=..., close_s=...)
    adapter.registration_inputs          # the compiler, by digest, its advice's format and length limit; the
                                         # registered values and the ranks holding each
    epoch = adapter.begin_epoch()
    epoch.advice.more()                  # the advice appended since the last call: everything the compiler reads
    epoch.circuit.more()                 # the circuit description appended since: compiler(advice)
    epoch.end_epoch()                    # returns once the advice ends with its close and the description is
                                         # compiled through it
    epoch.materialize_io(blocks)         # {block: (inputs, outputs)}
    epoch.release_values()               # stops recording and replay, and deletes what the adapter kept of the
                                         # epoch's values; the advice and the description stay

An epoch is a stored record, a directory another process reads too: the serving engine core writes its advice, the
request values beside it and the K/V cache at each boundary there (`recorder.epoch_plugin`, under vLLM's own server),
and `Epoch.circuit` compiles the advice into the description beside it (`compiler.epoch_circuit`), in the
caller's process and never on the engine's thread. One engine core records one epoch.

Of the two logs, `recorder.epoch_plugin.ADVICE` is the advice, charged at its length: the scheduler's choices, and
of each request only what the compiler reads (its prompt's length, the kinds of its sampling, when it finished).
`recorder.epoch_plugin.VALUES` is values, which enter a block through its ports and are never advice: each request's
prompt ids, sampling parameters and end token, by request, and the ids each step emitted and the stop each request
finished at, by step (`recorder.step_trace.split`). The adapter joins the two (`recorder.step_trace.joined`); an epoch
recorded as one log, without `VALUES`, holds the values in the advice's records.

A stage-one block (`StageOne`) is the engine steps between two boundaries. Its values come from storage: in, the K/V
cache at its first boundary (the cache's index, and for each cached block the boundary whose pages hold its rows: the
output of an earlier block), the requests open there (each with its prompt, its sampling, the tokens it has emitted
and its sampler's state) and the requests that arrive in it; out, the K/V pages it wrote, the cache's index at its
last boundary, the tokens it emitted and the requests open there.

A stage-one block's interior (`Epoch.interior`) is what its steps computed on each rank: of each step, every value
its calls produced, in the order they produced them, each by its SHA-512. It comes from a replay of the block on a
second engine (`replay.window_rerun`), started once: the engine loads the K/V cache at the block's first boundary and
runs its steps as the advice has them, its observer hashing each value on the way and keeping none
(`replay.capture`'s digests); an interior of some of the block's steps observes those alone. A replay whose tokens or whose K/V at the last boundary are not the served ones is
refused. Before the first replay of a block that a second engine records, it runs the block once unobserved: what an
engine builds at first use is then built, and each replay starts where a run of the block left the engine.

A stage-two block (`StageTwo`) is one call of the description, named before any replay: on one rank, one unit of one
template, however many results it has. The description's step record that holds the unit says which stage-one block
holds it, and `calls` lists a block's calls with why the description states none of some: a template of no Definition
(a gap), or a step it states no wires for. A stated call's values, its operands and results in its Definition's port
order, come from two more replays of its stage-one block: one logs the steps that hold the asked calls, which
`replay.recorded` folds to Calls of Definitions (`name_calls`), and one keeps the views those Calls read
(`read_calls`). Unit i of a template in a step is the step's Call i of the template's Definition at the rank, in the
order the engine launched them, of a fold whose units at the step are the ones the description's wires expand to.
Both replays hash the steps they log, and one that numbers a step's calls otherwise than the other is refused.
`materialize_io` supplies every block asked for or raises `Unsupplied`, naming each it cannot supply and why.

A step the description wires states its units by a wiring over segments (`compiler.wiring`): `expand` gives its
units at a rank, in the form a logged step's template holds them (``TEMPLATES``), `digest` is what the two are held to
by, and `first_difference` says where they part.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import time
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from verity_vllm.base.schema_ids import EPOCH_ADVICE_SCHEMA as ADVICE_SCHEMA
from verity_vllm.compiler.epoch_circuit import Compiler, read
from verity_vllm.compiler.joined import Joined, translate
from verity_vllm.compiler.phi import Phi
from verity_vllm.recorder.epoch_log import Log
from verity_vllm.replay.epoch_record import EpochRecord, StageOne, StageTwo, Unsupplied, Values

__all__ = ["Adapter", "Block", "Epoch", "RegistrationInputs", "Unsupplied", "Values"]

#: a block of the circuit's partition (`Epoch.circuit`'s ``partition``, `verity.circuits.partition_object.levels`): its
#: level (0: a stage-one block's root calls, 1: one root call) and its root calls ``[lo, hi)``
Block = tuple[int, int, int]


@dataclass(frozen=True)
class RegistrationInputs:
    """What is registered before an epoch: the compiler by ``compiler``, the SHA-512 of the engine it compiles for
    (`Phi`) and of its code's files, with the name of the advice's format it reads (``advice``, the schema the advice
    log's header states) and the public advice length limit (``advice_bits``, the most bits of advice it compiles; None:
    none), and the registered values, each file of the checkpoint's weights with the ranks whose cards hold a share of
    it."""

    compiler: str
    values: Mapping[str, tuple[Path, tuple[int, ...]]]
    advice: str = ADVICE_SCHEMA
    advice_bits: int | None = None


def _compiler_files() -> list[tuple[str, Path]]:
    """The files that decide a compiled circuit, each under the name its digest reads: the compiler, the model
    descriptions, the dispatch rows, the step trace the advice is read through, and the operation circuits' Definitions
    (circuit-check sidecars left out)."""
    package = Path(__file__).resolve().parent
    library = Path(importlib.util.find_spec("op_circuits").origin).parent
    trees = [(package, package / d) for d in ("compiler", "models", "dispatch")] + [(library.parent, library)]
    files = [(str(f.relative_to(root)), f) for root, t in trees for f in t.rglob("*.py")
             if not f.name.endswith(".circuit-check.py")]
    return sorted([*files, ("recorder/step_trace.py", package / "recorder" / "step_trace.py")])


class Adapter:
    """vLLM, attached to Verity's prover: ``directory`` is the one its serving engine core records its epoch in
    (``VERITY_EPOCH``'s ``dir``), ``phi`` the engine it serves with, ``checkpoint`` the directory of its weights, and
    ``second(header)`` builds the second engine for replays (`replay.epoch_record.EpochRecord`, as are ``evaluate``,
    ``workers`` and ``fold_s``). ``advice_bits`` is the public advice length limit the compiler is registered with and
    refuses an advice past (None: none). ``registered`` states each registered value's size as the circuit's wires
    number it (`compiler.joined.translate`; None: none stated). ``close_s`` and ``sleep`` are the epoch's (`Epoch`)."""

    def __init__(self, directory: Path, phi: Phi, checkpoint: Path, *,
                 second: Callable[[dict[str, Any]], Any] | None = None, evaluate: bool = False, workers: int = 0,
                 fold_s: float | None = None, advice_bits: int | None = None,
                 registered: Mapping[str, tuple[int, int]] | None = None, close_s: float | None = None,
                 sleep: Callable[[float], None] = time.sleep) -> None:
        self._dir, self._phi, self._checkpoint, self._second = Path(directory), phi, Path(checkpoint), second
        self._evaluate, self._workers, self._fold_s, self._advice_bits = evaluate, workers, fold_s, advice_bits
        self._registered, self._close_s, self._sleep = registered, close_s, sleep
        self._epoch: Epoch | None = None

    @property
    def registration_inputs(self) -> RegistrationInputs:
        h = hashlib.sha512(json.dumps(self._phi.to_json(), sort_keys=True, separators=(",", ":")).encode())
        for name, p in _compiler_files():
            h.update(name.encode() + b"\0" + p.read_bytes())
        ranks = tuple(range(int(self._phi.tp["world"])))
        return RegistrationInputs(h.hexdigest(), {p.name: (p, ranks) for p in sorted(self._checkpoint.glob("*.safetensors"))},
                                  ADVICE_SCHEMA, self._advice_bits)

    def begin_epoch(self) -> Epoch:
        """The epoch the serving engine core records. An engine core records one."""
        if self._epoch is not None:
            raise RuntimeError("the serving engine core records one epoch, and it is open: a second epoch needs an "
                               "engine core of its own")
        record = EpochRecord(self._dir, Compiler(self._phi, advice_bits=self._advice_bits), phi=self._phi,
                             second=self._second, evaluate=self._evaluate, workers=self._workers, fold_s=self._fold_s,
                             close_s=self._close_s, sleep=self._sleep)
        self._epoch = Epoch(record, self._registered)
        return self._epoch

    @classmethod
    def recorded(cls, directory: Path, *, registered: Mapping[str, tuple[int, int]] | None = None,
                 close_s: float | None = None, sleep: Callable[[float], None] = time.sleep) -> Epoch:
        """The epoch recorded in ``directory``, read back by another process than the one that compiles it: its
        description as compiled there, and no second engine, so its call blocks' values are the replays it holds."""
        return Epoch(EpochRecord(directory, close_s=close_s, sleep=sleep), registered)


class Epoch:
    """One epoch (the module's docstring), which `Adapter.begin_epoch` or `Adapter.recorded` gives. ``record`` is the
    adapter's own record of it, its replays and its call blocks (`replay.epoch_record`), which benchmarks/serve_tax
    measures; Verity reads none of it."""

    def __init__(self, record: EpochRecord, registered: Mapping[str, tuple[int, int]] | None) -> None:
        self.record = record
        self.advice: Log = record.advice
        self._registered = registered
        self._joined: Joined | None = None

    @property
    def circuit(self) -> Joined:
        """The closed epoch's circuit in Core's form: its description (`compiler.epoch_circuit`) as one circuit joined
        from its ranks, its Program and query, and its partition object, a stage-one block a coarse block and a root call
        a fine one (`compiler.joined.translate`). Refused (`base.errors.Refused`, naming every refusal) where the
        translation cannot state it, and before the advice ends with its close."""
        if self._joined is None:
            if not self.record.closed():
                raise RuntimeError(f"the epoch in {self.record.dir} is not closed: its description is not frozen")
            self._joined = translate(read(self.record.description), self._registered)
        return self._joined

    def end_epoch(self) -> None:
        """Close the epoch (`replay.epoch_record.EpochRecord.close`): returns once the advice ends with its close and
        the description is compiled through it."""
        self.record.close()

    def materialize_io(self, blocks: Iterable[Block]) -> dict[Block, tuple[Values, Values]]:
        """Every one of ``blocks``, blocks of `circuit`'s partition, with its input and output values: a coarse block's
        are its stage-one block's, a fine block's its root call's (`replay.epoch_record.EpochRecord.supply`). Raises
        `Unsupplied`, naming each block it cannot supply and why."""
        m = self.circuit.map
        coarse = {(lo, hi): k for k, lo, hi in m.blocks}
        own: dict[Block, StageOne | StageTwo] = {}
        why: dict[Block, str] = {}
        for b in dict.fromkeys(blocks):
            level, lo, hi = b
            if level == 0 and (lo, hi) in coarse:
                own[b] = StageOne(coarse[lo, hi])
            elif level == 1 and hi == lo + 1 and 0 <= lo < len(m.calls):
                c = m.calls[lo]
                own[b] = StageTwo(c.rank, c.template, c.unit)
            else:
                why[b] = f"no block of the circuit's partition, whose levels are its {len(coarse)} stage-one blocks and its {len(m.calls)} root calls"
        of = {v: b for b, v in own.items()}
        try:
            got = self.record.supply(own.values())
        except Unsupplied as e:
            why |= {of[x]: reason for x, reason in e.why.items()}
            got = {}
        if why:
            raise Unsupplied(why)
        return {b: got[x] for b, x in own.items()}

    def release_values(self) -> None:
        """Stop recording and replay, and delete what the adapter kept of the epoch's values; the advice and the
        description stay (`replay.epoch_record.EpochRecord.release`)."""
        self.record.release()
