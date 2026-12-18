"""One epoch of an arm that records one (`serve_tax`'s ``prod-epoch``) taken through the protocol's four steps over the
adapter's interface (`verity_vllm.adapter`), and what each step took.

    epoch.py --arm-dir OUT/prod-epoch [--checkpoint DIR] [--tp N] [--card SKU] [--stage-one N] [--stage-two N]
             [--interior-steps N] [--workers N] [--fold-s S] [--coin HEX] [--check] [--release] --private DIR --out DIR

1. Registration: the adapter's (`Adapter.registration_inputs`), its compiler registered for φ (`phi_of`).
2. Serving, which is over: the circuit description compiled from the advice (`Epoch.circuit`), timed against the
   engine's own steps; every stage-one block's input and output values read back from storage
   (`Epoch.materialize_io`) and committed, a block one step of row tables (`commit`: a hiding leaf a row, on the CPU),
   under one root over the blocks' (`verity.commitments.row_table`).
3. Stage one: ``--stage-one`` blocks sampled with the coin (`verity.commitments.randomness`), one row of each opened
   against the epoch's root.
4. Stage two: each sampled block's interior (`Epoch.interior`: every value every step's calls produced on every rank,
   each by its SHA-512, from a replay of the block on a second engine built as the served one, eager
   (`second_engine`), which the adapter refuses unless the replay's tokens and K/V are the served ones) is
   committed, a rank a table and a step a row, before its coin; ``--stage-two`` values are sampled among them, and the
   adapter rematerializes the Call that produced each (two more replays), whose values are committed. A sampled value is
   a ``call`` (the engine's call that produced it folds to Calls of Definitions, or a later Call it was staged for),
   a ``gap`` (a call no Definition states, an integer computed from request values among them), ``unread`` (a call
   the fold failed on), or what the fold makes of a call that computes nothing (`check.match.classes`): a ``wire`` (a
   view, or a copy of equal width), a ``constant`` (bytes of the call's own scalar arguments), ``metadata`` (integers
   the transparent rule admits: of the step's record, or read by no later call), ``moved`` (a copy across widths),
   ``alloc`` or ``staged`` (staged for a Call no later call of the step is). With ``--check`` each sampled Call's
   Definition is evaluated on its recorded inputs and held to its recorded outputs (`check`). A sampled value passes
   where it is a wire whose value the interior hashed as it hashed its source's (a value of the step; of several
   possible sources, one of them), a constant or record metadata the interior hashed as its bytes, or a Call whose
   value the last replay hashed as the interior has it and whose Definition agrees; any other fails the epoch
   (``failed``, by what it is), a wire whose source is outside the step (a weight, or bytes carried in) and a value the
   interior holds no digest of (`observe.digests.UNHASHED`) among them. Under ``--interior-steps`` the first coin also samples that many steps of each sampled block, and the
   interior committed before the second coin is theirs alone: the replay observes no other step, and a step outside
   them is never checked.
   Each step the replays folded is held to the description compiled before the coin (``described``, `held_to_fold`:
   its wires, by digest, to the fold's template of the step): reported, and part of ``passed`` once the description
   states wires for every folded step (no part of it while some folded step has none).

The interior's values are hashed on the host, from copies of the card's memory that are dropped once hashed. Its
commitment lists a step's values in one row, so opening one shows the step's other digests. A Call's operands are read
where the engine's call read them: that each is the result the description wires to it is held only as far as
`held_to_fold` holds the folded steps' wires.

epoch.json has what each step took and found, and holds no request value: the replays' records stay in the epoch's
directory, which ``--release`` deletes at the end (`Epoch.release_values`). The second engine's own edges go under
``--private``.
"""
from __future__ import annotations

import argparse
import bisect
import gzip
import json
import re
import statistics
import sys
import time
from collections import Counter
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "tools" / "config"))
sys.path.append(str(ROOT))
from verity_config.settings import SHARED  # noqa: E402 (from the tree's tools/config, put on sys.path above)
import replay as R  # noqa: E402 (beside this file)
import serve_tax as S  # noqa: E402

SCHEMA = "verity-bench/serve-tax/epoch/v0"
#: class G's workload of record, whose φ the driver's is made from (`phi`)
ROW, CASE = "glm53__fp8__h200__tp8__b8__i256__o32__mixed-arrivals__greedy__eager", "GLM53"
#: the arm a replay of an epoch arm's block runs under: the served plugins and environment, with the cut and the carried
#: pool in place of the epoch's record, which the second engine does not keep
SECOND = "prod-carried"
#: what of a served launch (its step trace's header) φ leaves out, for want of a φ that states it on this card. The
#: compiler reads the first two from the advice's header: an engine drafting with its MTP layer over an fp8 cache
#: compiles to what it serves (`program.predict.served_needs`)
LEFT_OUT = ("kv_cache_dtype", "speculative", "max_model_len")
STAGE_ONE, STAGE_TWO = "verity/serve-tax/stage-one/v1", "verity/serve-tax/stage-two/v2"
#: the tag of the domain of an epoch's tree over its stage-one blocks' roots
BLOCKS = "verity/serve-tax/epoch-blocks/v1"


def phi_of(hf_config: Mapping[str, Any], tp: int, card: str, header: Mapping[str, Any],
           topk: str | None = None) -> tuple[Any, dict[str, Any]]:
    """φ the driver registers the compiler for: class G's (`step_needs.workload_phi`) at the served checkpoint's
    config ``hf_config``, the served tensor-parallel width and the target the card ``card`` (its data sheet's name) is;
    and what of the served launch it leaves out (`LEFT_OUT`, each as the advice's header states it). ``topk`` is the
    DSA top-k plugin's pass the engines ran under (`VERITY_DSA_TOPK`): under any of its canonical passes, each of which
    serves the canonical row, φ's environment states the class's (`engine_classes.DSA_TOPK_ENV`), so a row past
    INDEX_TOPK keys compiles to its selection; under none it states none, and such a row's top-k is a gap."""
    from verity_vllm.engine.profiles.engine_classes import DSA_TOPK_ENV
    from verity_vllm.program.predict.phi import Phi
    from verity_vllm.program.predict.step_needs import workload_phi

    doc = workload_phi(ROW, CASE).to_json()
    target = {k: v for k, v in doc["target"].items() if k not in ("compute_capability", "num_sms")} | {"card": card}
    env = {**(doc["engine"].get("env") or {}), **(DSA_TOPK_ENV if (topk or "").startswith("canonical") else {})}
    made = Phi.from_json({**doc, "model": {**doc["model"], "hf_config": dict(hf_config)}, "target": target,
                          "tp": {"world": tp, "rank": 0}, "engine": {**doc["engine"], "tensor_parallel_size": tp, "env": env}})
    return made, {k: header["config"][k] for k in LEFT_OUT if header["config"].get(k) is not None}


def second_engine(header: dict, server_argv: list[str], checkpoint: Path, tp: int,
                  up: Callable[[], None]) -> tuple[Any, float]:
    """The served engine built again (`replay.engine`), eager, for the replays of the epoch's blocks
    (`window_rerun.Rerun`), and the seconds it took to be up; ``header`` is the advice's, and ``up`` is called once the
    engine is up (`replay.refuse_tactics`). Where the served engine ran compiled, each batch is sized as its CUDA graphs
    were (`window_rerun.size_as_compiled`; what each rank resolved is the engine's ``sized``)."""
    sys.path.insert(0, str(ROOT / "adapters/vllm"))
    from verity_vllm.pipeline.window_rerun import Rerun, compilation_of, size_as_compiled

    t0 = time.monotonic()
    eng = R.engine(server_argv, checkpoint, header, True, tp)
    served = R.engine_args(server_argv, checkpoint, header, False, tp)
    sized = None if served.enforce_eager else eng.collective_rpc(size_as_compiled, args=(compilation_of(served),))
    up()
    ready = time.monotonic() - t0
    second = Rerun(eng)
    second.sized = sized
    limit, served_limit = second.trace.records[0]["config"].get("max_model_len"), header["config"].get("max_model_len")
    if limit != served_limit:
        raise SystemExit(f"the replays' engine has a context limit of {limit}, the served engine's was {served_limit}: "
                         "not the engine that served this epoch")
    return second, ready


class Rows:
    """A value as bit rows, read a row at a time: an array's rows along its first axis (one row for a vector or a
    scalar), and anything else, an empty array included, the one row of its canonical JSON."""

    def __init__(self, value: Any) -> None:
        import numpy as np

        self._rows = self._one = None
        if isinstance(value, np.ndarray) and value.size:
            a = value if value.ndim >= 2 else value.reshape(1, -1)
            self._rows = a.reshape(a.shape[0], -1)
        else:
            if isinstance(value, np.ndarray):
                value = {"shape": list(value.shape), "dtype": str(value.dtype)}
            self._one = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()

    def __len__(self) -> int:
        return 1 if self._rows is None else len(self._rows)

    def __getitem__(self, i: int) -> tuple[bytes, int]:
        row = self._one if self._rows is None else self._rows[i].tobytes()
        return row, 8 * len(row)

    def __iter__(self) -> Iterator[tuple[bytes, int]]:
        return (self[i] for i in range(len(self)))


class Interior(Rows):
    """A rank's interior of a stage-one block (`Epoch.interior`: its index and its records) as bit rows, a row a step:
    the step's signature, then the record of each value its calls produced, in their order."""

    def __init__(self, index: Mapping[str, Any], records: Any) -> None:
        self._steps, self._records = index["steps"], records

    def __len__(self) -> int:
        return len(self._steps)

    def __getitem__(self, i: int) -> tuple[bytes, int]:
        s = self._steps[i]
        row = bytes.fromhex(s["signature"]) + self._records[s["at"]:s["at"] + s["n"]].tobytes()
        return row, 8 * len(row)


def commit(context: bytes, index: int, values: tuple[Mapping[str, Any], Mapping[str, Any]],
           salts: list[list[bytes]] | None = None) -> tuple[Any, list, dict[str, Any]]:
    """A block's input and output values committed as step ``index`` of row tables under ``context``, a table a value in
    name order, the inputs' then the outputs': the step, each table's rows and salts, and what it took. Under
    ``salts``, an earlier commitment's of the same values, it is that commitment again."""
    from verity.commitments import row_table as RT

    named = [part[name] if isinstance(part[name], Rows) else Rows(part[name]) for part in values for name in sorted(part)]
    tables = list(zip(named, salts or [[RT.INST.fresh_salt() for _ in range(len(rows))] for rows in named], strict=True))
    t = time.monotonic()
    step = RT.Step(context, index, [RT.commit(RT.table_domain(context, index, i, len(rows)), rows, salts)
                                    for i, (rows, salts) in enumerate(tables)])
    return step, tables, {"tables": len(tables), "rows": sum(len(r) for r, _ in tables),
                          "bytes": sum(n // 8 for r, _ in tables for _, n in r), "s": time.monotonic() - t}


def tree(context: bytes, roots: list[bytes]) -> Any:
    """The epoch's tree over its stage-one blocks' roots, in boundary order."""
    from verity.commitments import row_table as RT
    from verity.commitments.identity import identity_digest_sha512
    from verity.commitments.indexed import RangeIndexedDomain
    from verity.commitments.merkle import CommitmentDomain

    domain = CommitmentDomain(identity_digest_sha512(BLOCKS, {"context": context.hex(), "blocks": len(roots)}), -1,
                              RangeIndexedDomain(0, len(roots)), hash="sha512")
    return RT.RootTree(domain, roots)


def opened(over: Any, at: int, step: Any, tables: list, key: Any) -> bool:
    """Whether a row of the committed block ``step``, sampled with ``key``, opens with its row and salt against the
    block's root, and that root, the leaf at ``at`` of the epoch's tree ``over``, against the epoch's."""
    from verity.commitments import row_table as RT

    table = key.uniform(len(tables), ("table", step.step))
    rows, salts = tables[table]
    rank = key.uniform(len(rows), ("row", step.step))
    return (RT.verify_roots(over.root, over.domain.domain_id, over.count, over.open([at]))
            and over.roots[at] == step.root
            and RT.verify_step(step.root, step.context, step.step, len(tables), len(rows), step.open(table, [rank]),
                               {rank: (*rows[rank], salts[rank])}))


def described(circuit: list[dict[str, Any]], advice: list[dict[str, Any]], compile_s: float, sizes: tuple[int, int]) -> dict[str, Any]:
    """What the description holds and what compiling it took: its records and bytes over the advice's, its templates
    and units, those of them that name no Definition (``gap_units_by_call``: by the call that has none), the steps it
    wires and why it states no wires for the others (``unwired``, by reason), and the
    compiler's seconds a step (``compile_s``: its step function's, over the advice) beside the engine's own (the
    median seconds between two steps' outputs by the advice's clock, and ``engine_s_per_step_mean``, their mean)."""
    templates = {r["template"]: r for r in circuit if r["kind"] == "template"}
    units: Counter[int] = Counter()
    for r in circuit:
        if r["kind"] == "step":
            for t, n, _ in r["units"]:
                units[t] += n
    steps = [r for r in advice if r["kind"] == "step"]
    gaps = [t for t, r in templates.items() if "gap" in r]
    between = [b["t"] - a["t"] for a, b in zip(steps, steps[1:]) if b["step"] == a["step"] + 1]
    calls: Counter[str] = Counter()
    for t in gaps:
        calls[templates[t]["route"]] += units[t]
    return {"records": len(circuit), "bytes": sizes[1], "advice_records": len(advice), "advice_bytes": sizes[0],
            "bytes_per_advice_byte": sizes[1] / sizes[0] if sizes[0] else None, "steps": len(steps),
            "templates": len(templates), "units": sum(units.values()), "gap_templates": len(gaps),
            "gap_units": sum(units[t] for t in gaps), "gap_units_by_call": dict(calls.most_common()),
            "wired_steps": sum(1 for r in circuit if r["kind"] == "step" and r.get("wires")),
            "unwired": dict(Counter(r["unwired"] for r in circuit if r["kind"] == "step" and "unwired" in r).most_common()),
            "compile_s": compile_s, "compile_s_per_step": compile_s / len(steps) if steps else None,
            "engine_s_per_step": statistics.median(between) if between else None,
            "engine_s_per_step_mean": statistics.mean(between) if between else None}


def sampled_values(key: Any, interior: Mapping[int, tuple[Mapping[str, Any], Any]], first: int, n: int) -> list[Any]:
    """``n`` stage-two blocks sampled with ``key`` among the values of ``interior`` (`Epoch.interior`), whose block's
    first step is ``first``: each a rank, then one of the values the steps it holds produced, each as likely as
    another."""
    from verity_vllm.adapter import StageTwo

    out = []
    for i in range(n):
        rank = key.uniform(len(interior), ("rank", i))
        index, records = interior[rank]
        if not len(records):
            continue
        j = key.uniform(len(records), ("value", i))
        step = index["steps"][bisect.bisect_right([s["at"] for s in index["steps"]], j) - 1]
        out.append(StageTwo(rank, first + step["step"], j - step["at"]))
    return list(dict.fromkeys(out))


def short(text: Any) -> str:
    """A reason without its numbers, which name calls and views."""
    return re.sub(r"\d+", "N", str(text))[:200]


def tally(epoch: Any, blocks: list[Any], values: Mapping[Any, Any], evaluated: bool) -> dict[str, Any]:
    """What the adapter found of the sampled ``blocks`` (`Epoch.found`), counted: by ``kinds``; the gaps and the wires by
    the engine's call, the unread by reason, the Calls by Definition; the Calls whose value the last replay did not
    hash as the interior has it (``not_committed``) and those it kept no values of (``not_kept``, by reason); the
    wires held to their sources (``wires``: ``checked``, those the interior hashed as their source, a value of the
    step; ``outside``, by what the source is; ``differ``; ``unheld``, by why); the constants and integer metadata
    held to their bytes (``held``, by kind); and ``failed``, the sampled values that do not pass (the module's
    docstring), by what each is: a value the interior holds no digest of among them."""
    kinds: Counter[str] = Counter()
    by: dict[str, Counter[str]] = {k: Counter() for k in ("gap", "wire", "unread", "call", "not_kept", "failed")}
    wires: dict[str, Any] = {"checked": 0, "outside": Counter(), "differ": 0, "unheld": Counter()}
    held: Counter[str] = Counter()
    not_committed = 0
    for b in blocks:
        f = epoch.found[b]
        kind = f["kind"]
        kinds[kind] += 1
        by.setdefault(kind, Counter())[
            short(f["why"]) if kind == "unread" else re.sub(r"\{.*", "", f["definition"]) if kind == "call" else str(f["op"])] += 1
        if f.get("unhashed"):
            by["failed"][f"a value without its digest: {f['unhashed']}"] += 1
            continue
        if kind == "wire":
            source = f.get("source") or {"of": None, "why": "no source named"}
            if source.get("same"):
                wires["checked"] += 1
            elif source.get("same") is False:
                wires["differ"] += 1
                by["failed"]["a wire whose value is not its source's"] += 1
            elif source["of"] in ("weight", "before"):
                wires["outside"][source["of"]] += 1
                by["failed"][f"a wire whose source is outside the step: {source['of']}"] += 1
            else:
                wires["unheld"][short(source.get("why"))] += 1
                by["failed"]["a wire not held to a source"] += 1
            continue
        if kind in ("constant", "metadata"):
            same = f.get("held", {}).get("same")
            if same:
                held[kind] += 1
            else:
                what = f"{kind} of {f['of']}" if f.get("of") else kind
                by["failed"][f"a {what} whose value is not its bytes" if same is False else f"a {what}: {short(f.get('why'))}"] += 1
            continue
        if kind != "call":
            by["failed"][f"{kind}: {short(f['why'])}" if f.get("why") and kind not in ("gap", "unread") else kind] += 1
            continue
        twin = f.get("twin")
        if not f["committed"]:
            not_committed += 1
            by["failed"]["a value the replays hashed differently"] += 1
        elif b not in values:
            by["not_kept"][short(f.get("why"))] += 1
            by["failed"]["a call whose values the replay did not keep"] += 1
        elif evaluated and not (twin and twin["agree"]):
            by["failed"]["a call its Definition does not give" if twin and twin["agree"] is False else "a call not evaluated"] += 1
    return {"kinds": dict(kinds), **{k: dict(v.most_common()) for k, v in by.items()}, "not_committed": not_committed,
            "held": dict(held),
            "wires": {k: dict(v.most_common()) if isinstance(v, Counter) else v for k, v in wires.items()}}


def held_to_fold(circuit: list[dict[str, Any]], folded: Mapping[str, Any], directory: Path) -> dict[str, Any]:
    """The description ``circuit`` held to the fold of the steps a replay logged (``folded``: `Epoch.replays`'
    ``templates``, by ``rank/step``, each with the digest its step's template is filed under in ``directory``): a step
    agrees where the description wires it and its wires at that rank (the adapter's `expand`) are the template's units, by
    digest, and the fold holds no gap and read every call. ``differ`` has each step that does not: where its wires first
    part from the fold's (`first_difference`: the call, and its Definition, its site or which operand's source),
    or why the description states none (``unwired``) with the Definitions whose counts differ, a constant aside (the
    description counts no unit of one), and the description's units that are gaps; and the engine's calls the fold has
    no Definition for or did not read."""
    from verity_vllm.adapter import digest, expand, first_difference
    templates = {r["template"]: r for r in circuit if r["kind"] == "template"}
    segments = {r["segment"]: r["units"] for r in circuit if r["kind"] == "segment"}
    wirings = {r["wiring"]: r["items"] for r in circuit if r["kind"] == "wiring"}
    steps = {r["step"]: r for r in circuit if r["kind"] == "step"}
    agree, differ = 0, []
    for where, summary in folded.items():
        rank, step = (int(x) for x in where.split("/"))
        if not summary:
            differ.append({"rank": rank, "step": step, "unread": True})
            continue
        with gzip.open(Path(directory) / f"{summary['sha256']}.json.gz", "rb") as f:
            fold = json.load(f)
        fold_gaps = sum(fold["gaps"].values()) + fold["unread"]
        mine = steps.get(step) or {"unwired": "the description holds no such step"}
        wires = mine.get("wires")
        if wires:
            units = expand(wirings[wires["wiring"]], segments, wires["params"], rank)
            if digest(units) == digest(fold["units"]) and not fold_gaps:
                agree += 1
            else:
                differ.append({"rank": rank, "step": step, "first": first_difference(units, fold["units"]), "fold_gaps": fold_gaps})
            continue
        want: Counter[str] = Counter()
        for definition, _, _, n in fold["units"]:
            if not definition.startswith("Const"):
                want[definition] += n
        counted: Counter[str] = Counter()
        gaps = 0
        for t, n, _ in mine.get("units", ()):
            one = templates[t]
            if "gap" in one:
                gaps += n
            else:
                counted[one["id"] if "id" in one else one["ids"][rank]] += n
        definitions = sum(1 for i in counted.keys() | want.keys() if counted.get(i, 0) != want.get(i, 0))
        differ.append({"rank": rank, "step": step, "unwired": mine.get("unwired", "the step states no wires"),
                       "definitions": definitions, "described_gaps": gaps, "fold_gaps": fold_gaps})
    return {"steps": len(folded), "agree": agree, "differ": differ}


def check(epoch: Any, blocks: list[Any]) -> dict[str, Any]:
    """Of ``blocks``, the stage-two blocks ``epoch`` rematerialized, how many Calls the adapter evaluated on their
    recorded inputs and found to give their recorded outputs (`Epoch.found`'s ``twin``), each that differs, and why
    the rest were not evaluated, and those three counts by the Calls' Definition (``by_definition``)."""
    agree, differ, missed = 0, [], Counter()
    by: dict[str, Counter] = {}
    for b in blocks:
        twin = epoch.found[b].get("twin")
        if twin is None or twin["agree"] is None:
            missed[short((twin or {}).get("why", "nothing compared"))] += 1
            outcome = "not_evaluated"
        elif twin["agree"]:
            agree += 1
            outcome = "agree"
        else:
            differ.append({"rank": b.rank, "step": b.step, "unit": b.unit, "definition": epoch.found[b]["definition"],
                           "first_diff": twin.get("first_diff")})
            outcome = "differ"
        by.setdefault(str(epoch.found[b].get("definition")), Counter())[outcome] += 1
    return {"evaluated": agree + len(differ), "agree": agree, "differ": differ, "not_evaluated": dict(missed),
            "by_definition": {d: dict(c) for d, c in sorted(by.items())}}


def through(adapter: Any, coin: bytes, n_one: int, n_two: int, write: Callable[[dict[str, Any]], None],
            evaluate: bool = False, n_steps: int = 0) -> dict[str, Any]:
    """The epoch ``adapter`` records taken through the protocol's steps (the module's docstring) under ``coin``, sampling
    ``n_one`` stage-one blocks and ``n_two`` values in each one's interior, and with ``evaluate`` holding each sampled
    Call to its Definition (`check`): what each step took and found, handed to ``write`` as it grows. Under
    ``n_steps`` a sampled block's interior is that of ``n_steps`` of its steps, sampled with the first coin."""
    from verity.commitments import row_table as RT
    from verity.commitments.randomness import derive
    from verity_vllm.adapter import TEMPLATES, Epoch, StageOne
    from verity_vllm.pipeline import epoch_plugin as EP
    from verity_vllm.program.predict.common import Unexpressible

    registration = adapter.registration_inputs
    context = bytes.fromhex(registration.compiler)
    out: dict[str, Any] = {"registration": {"compiler": registration.compiler, "values": len(registration.values),
                                            "advice": registration.advice, "advice_bits": registration.advice_bits}}
    t = time.monotonic()
    try:
        epoch = adapter.begin_epoch()
        circuit, advice = list(epoch.circuit), list(epoch.advice)
        out["circuit"] = described(circuit, advice, epoch.circuit.compile_s,
                                   (epoch.circuit.read_bits // 8, epoch.circuit.path.stat().st_size))
        out["circuit"]["describe_s"] = time.monotonic() - t
    except Unexpressible as e:
        epoch, circuit = Epoch(adapter.dir, None, adapter), []
        advice, out["circuit"] = list(epoch.advice), {"refused": str(e)}
    boundaries = sorted(r["boundary"] for r in advice if r["kind"] == "boundary")
    # boundary 0 falls before the engine's first step, where it holds no request: it costs the serving nothing
    found = S.edges_in(epoch.dir / EP.BOUNDARIES, epoch.dir / EP.CUT, advice)[1:]
    closed = bool(advice) and advice[-1]["kind"] == "close"
    if closed and found and found[-1]["cut"] is None and found[-1]["cost_s"] is None:
        # the cut's log does not hold the boundary the close took, and no step of the epoch follows it: its cost is its
        # copy, and what a request it cut computes again falls after the epoch's last step, as that request's serving does
        found[-1]["cost_s"] = found[-1]["rows"]["index_s"] + found[-1]["rows"]["copy_s"]
    cost = S.cost_of(found, advice)
    recorder = next((r.get("recorded_s") for r in reversed(advice) if r["kind"] == "close"), None)
    # what the epoch's record cost the serving: its boundaries and the advice's records made on the engine's thread
    out["serving"] = {"closed": closed, "boundaries": len(boundaries), "edges": found, "edge_cost": cost, "recorder_s": recorder,
                      "share": (cost["cost_s"] + recorder) / cost["serving_s"] if recorder is not None and cost["share"] is not None else None}
    write(out)
    blocks = boundaries[:-1]
    if not blocks:
        raise SystemExit(f"{epoch.dir} holds {len(boundaries)} boundaries: a stage-one block is the steps between two")
    # a block's committed rows are as large as its values, so the driver holds one block's at a time: of the others
    # their roots and salts, under which a sampled block is committed again to be opened
    roots, salts, took = {}, {}, []
    for k in blocks:
        t = time.monotonic()
        values = epoch.materialize_io([StageOne(k)])[StageOne(k)]
        read = time.monotonic() - t
        step, tables, c = commit(context, k, values)
        roots[k], salts[k] = step.root, [y for _, y in tables]
        took.append({"block": k, "read_s": read, **c})
        del values, step, tables
    over = tree(context, [roots[k] for k in blocks])
    root = over.root
    out["stage_one_commit"] = {"blocks": took, "bytes": sum(c["bytes"] for c in took), "s": sum(c["s"] for c in took),
                               "root": root.hex()}
    write(out)
    key = derive(coin, STAGE_ONE, {"root": root})
    sampled = [blocks[i] for i in key.subset(min(n_one, len(blocks)), len(blocks), "blocks")]

    def opens(k: int) -> bool:
        step, tables, _ = commit(context, k, epoch.materialize_io([StageOne(k)])[StageOne(k)], salts[k])
        return step.root == roots[k] and opened(over, blocks.index(k), step, tables, key)

    out["stage_one"] = {"sampled": sampled, "opened": all(opens(k) for k in sampled)}
    out["stage_two"] = []
    write(out)
    first = {r["boundary"]: r["before_step"] for r in advice if r["kind"] == "boundary"}
    for k in sampled:
        one: dict[str, Any] = {"block": k}
        out["stage_two"].append(one)
        t = time.monotonic()
        length = first[boundaries[boundaries.index(k) + 1]] - first[k]
        steps = [first[k] + i for i in key.subset(n_steps, length, ("steps", k))] if 0 < n_steps < length else None
        try:
            interior = epoch.interior(k, steps)
        except (RuntimeError, LookupError) as e:
            one |= {"refused": f"{type(e).__name__}: {e}", "replay": epoch.replays.get(k)}
            write(out)
            continue
        names = [f"rank{r:03d}" for r in sorted(interior)]
        step, tables, c = commit(roots[k], 0, ({name: Interior(*interior[r]) for name, r in zip(names, sorted(interior))}, {}))
        one["interior"] = {
            "s": time.monotonic() - t, "block_steps": length, "steps": len(interior[0][0]["steps"]),
            "values": sum(len(x) for _, x in interior.values()),
            "hashed_bytes": sum(s["bytes"] for i, _ in interior.values() for s in i["steps"]),
            "unhashed": sum(s["unhashed"] for i, _ in interior.values() for s in i["steps"]),
            "signatures": len({s["signature"] for i, _ in interior.values() for s in i["steps"]}),
            "commit": c, "root": step.root.hex()}
        write(out)
        two = derive(coin, STAGE_TWO, {"root": step.root})
        mine = sampled_values(two, interior, first[k], n_two)
        one["sampled"] = len(mine)
        # each sampled value's step, a row of its rank's table, opens against the interior's root
        row = {x["step"]: i for i, x in enumerate(interior[0][0]["steps"])}
        one["opened"] = all(RT.verify_step(step.root, step.context, step.step, len(tables), len(tables[b.rank][0]),
                                           step.open(b.rank, [at]), {at: (*tables[b.rank][0][at], tables[b.rank][1][at])})
                            for b in mine for at in [row[b.step - first[k]]])
        if not mine:
            continue
        t = time.monotonic()
        try:
            values = epoch.materialize_io(mine)
        except (RuntimeError, LookupError) as e:
            one |= {"refused": f"{type(e).__name__}: {e}", "replay": epoch.replays.get(k)}
            write(out)
            continue
        one |= {"rematerialize_s": time.monotonic() - t, "replay": epoch.replays[k], "rematerialized": len(values),
                **tally(epoch, mine, values, evaluate)}
        if circuit:
            one["described"] = held_to_fold(circuit, epoch.replays[k].get("templates") or {}, epoch.dir / TEMPLATES)
        committed = [commit(step.root, 1 + i, values[b])[2] for i, b in enumerate(mine) if b in values]
        one["commit"] = {"bytes": sum(c["bytes"] for c in committed), "s": sum(c["s"] for c in committed)}
        if evaluate:
            one["check"] = check(epoch, [b for b in mine if epoch.found[b]["kind"] == "call"])
        write(out)
    out["passed"] = bool(out["stage_two"]) and out["stage_one"]["opened"] and all(
        one.get("opened") and "refused" not in one and not one.get("failed") for one in out["stage_two"])
    held = [one["described"] for one in out["stage_two"] if "described" in one]
    if held and not any("unwired" in d for x in held for d in x["differ"]):
        out["passed"] = out["passed"] and not any(x["differ"] for x in held)
    out["epoch"] = epoch
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--arm-dir", type=Path, required=True)
    ap.add_argument("--checkpoint", type=Path)
    ap.add_argument("--tp", type=int, default=1, help="the tensor-parallel width the epoch was served at")
    ap.add_argument("--card", help="the data sheet of the card the epoch was served on (default: the card this runs on)")
    ap.add_argument("--stage-one", type=int, default=1, help="the stage-one blocks sampled")
    ap.add_argument("--stage-two", type=int, default=8, help="the values sampled in each sampled block's interior")
    ap.add_argument("--interior-steps", type=int, default=0,
                    help="the steps of a sampled block, sampled with the first coin, whose interior is committed (default: every step)")
    ap.add_argument("--workers", type=int, default=8, help="the processes that fold a replay's recordings")
    ap.add_argument("--fold-s", type=float,
                    help="the seconds a fold of one step of one rank may take: past them it is stopped and its values are unread")
    ap.add_argument("--coin", default="00" * 32, help="the verifier's coin, hex: a benchmark's stand-in for a live one")
    ap.add_argument("--check", action="store_true",
                    help="evaluate each sampled Call's Definition: the replay then keeps the weights it reads")
    ap.add_argument("--release", action="store_true", help="delete the epoch's values at the end (Epoch.release_values)")
    ap.add_argument("--private", type=Path, required=True,
                    help="a directory outside every run's, for the edges the second engine keeps")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    a.private = S.outside(a.private.resolve(), a.out)
    a.out.mkdir(parents=True, exist_ok=True)
    if sys.flags.hash_randomization:
        raise SystemExit("run with PYTHONHASHSEED=0, as the served engine did: the scheduler iterates sets of request ids")
    meta = json.loads((a.arm_dir / "meta.json").read_text())
    kept = S.private_of(a.arm_dir)
    if kept is None or not (kept / S.EPOCH_DIR).is_dir():
        raise SystemExit(f"{a.arm_dir} kept no epoch: an arm that records one (prod-epoch) does, under its private directory")
    directory, checkpoint = kept / S.EPOCH_DIR, a.checkpoint or Path(meta["checkpoint"])
    tactics = a.arm_dir / "server" / S.AUTOTUNE_FILE
    tactics = tactics if tactics.is_file() else None
    under = R.served_under(SECOND, a.out / ".site", a.private, tactics)
    R.use_env(under, a.out / ".site")
    R.refuse_tactics(tactics, under, meta.get("autotune"))
    sys.path.insert(0, str(ROOT / "benchmarks/harness"))
    from verity_bench import kit
    from verity_vllm.adapter import Adapter, Epoch

    header = next(iter(Epoch(directory).advice))
    made, left = phi_of(json.loads((checkpoint / "config.json").read_text()), a.tp, a.card or kit.run_card_sku(), header,
                        S.value_settings()["values"].get("VERITY_DSA_TOPK"))
    ready: list[float] = []

    def second(header: dict[str, Any]) -> Any:
        engine, s = second_engine(header, meta["server_argv"], checkpoint, a.tp,
                                  lambda: R.refuse_tactics(tactics, under, meta.get("autotune")))
        ready.append(s)
        return engine

    top = {"schema": SCHEMA, "arm_dir": str(a.arm_dir), "run_id": SHARED.RESEARCH_RUN_ID, "served_run_id": meta.get("run_id"),
           "gpus": a.tp, "settings": S.value_settings(), "private": str(a.private),
           "phi": {k: made.to_json()[k] for k in ("target", "tp", "execution", "engine")}, "left_out": left}

    def write(out: dict[str, Any], finished: bool = False) -> None:
        (a.out / "epoch.json").write_text(json.dumps(
            {**top, **out, "engine_ready_s": ready[0] if ready else None, "finished": finished}, indent=1))

    out = through(Adapter(directory, made, checkpoint, second=second, evaluate=a.check, workers=a.workers, fold_s=a.fold_s),
                  bytes.fromhex(a.coin), a.stage_one, a.stage_two, write, evaluate=a.check, n_steps=a.interior_steps)
    epoch = out.pop("epoch")
    if a.release:
        epoch.release_values()
        out["released"] = True
    write(out, finished=True)
    print(json.dumps({"circuit": {k: out["circuit"].get(k) for k in ("refused", "units", "gap_units", "compile_s_per_step",
                                                                    "engine_s_per_step", "bytes_per_advice_byte")},
                      "edge_cost": out["serving"]["edge_cost"], "recorder_s": out["serving"]["recorder_s"],
                      "share": out["serving"]["share"], "closed": out["serving"]["closed"],
                      "stage_one": out["stage_one"], "stage_one_commit": {k: out["stage_one_commit"][k] for k in ("bytes", "s")},
                      "stage_two": [{k: v for k, v in one.items() if k != "replay"} for one in out["stage_two"]],
                      "passed": out["passed"]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
