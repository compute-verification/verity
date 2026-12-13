#!/usr/bin/env python3
"""The loop's benchmark: what one request to the Lean process that hosts a party costs as its run grows (`move`, a `next`,
and `hold`, at `n` entries of the order passed; `inside`, the same with those entries in runs inside), and the memory
specs' runs on real clocks, the memory attester in this process and the prover and the verifier each in one of its own
over TCP on the loopback interface (`pous`, `wipe`, `p2`, and `wipe-devices` and `p2-devices` on the devices a deployment binds).
Prints one JSON object. `--guard` runs each of the three at its smallest size on the simulated clock in place of the
numbers, and exits 0 where each is accepted and each party sent the model's messages (`guard`). What builds each run
is `tests/benchmarks/loop/loop_runs.py`'s `RUNS`, loaded by file.

    verity bench loop [--only move,inside,pous,wipe,wipe-devices,p2,p2-devices] [--runs N] [--guard]
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import socket
import statistics
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any

import verity_difftest as D

from verity import lean_process
from verity.channel import Message
from verity.party import Send
from verity.runtime import loop
from verity.runtime import sources as S
from verity.runtime.framing import decode, encode
from verity.runtime.runner import run

ROOT = Path(__file__).resolve().parents[2]
#: where `loop_runs` is, on the prover's process's path too
RUNS = ROOT / "tests/benchmarks/loop"


def _module(name: str, path: Path):
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, path)
        sys.modules[name] = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(sys.modules[name])
    return sys.modules[name]


R = _module("loop_runs", RUNS / "loop_runs.py")
EXAMPLES = ROOT / "tests/verity/runtime/lean"
LONG = "example/long"
#: runs of the long toy, one after another, and then the last round
FOR_EACH = "forEach(example/long)"
#: the run of each spec on its statement, after the prover says it
INNER = 1
NS = (100, 1_000, 10_000)
ASKS = 50
ACCEPT = {"outcome": {"bit": True, "reason": None}, "refused": None}
SEED = b"verity/benchmarks/loop"
clock = time.perf_counter_ns


def _line(request: dict) -> str:
    return json.dumps(request, separators=(",", ":"))


def _asked(child: lean_process.Served, request: dict) -> Any:
    answer = json.loads(child.ask(_line(request)))
    if isinstance(answer, dict) and "error" in answer:
        raise loop.NoAnswer(answer["error"])
    return answer


def _entry(k: int, run: tuple[int, ...] = ()) -> dict:
    """Entry `k` of a run of the long toy's honest run: the prover's at an even place, the verifier's at an odd one."""
    sender, receiver = ("prover", "verifier") if k % 2 == 0 else ("verifier", "prover")
    return {"run": list(run), "place": k, "sender": sender, "receivers": [receiver], "bytes": bytes([k & 255]).hex(),
            "time": k}


def _us(times: list[int]) -> float:
    return round(statistics.median(times) / 1000, 1)


def _timed(id: str, statement: Any, entries: list[dict], n: int, asks: int) -> dict:
    """The prover of `id` with `statement` said first (`R.adaptive`), hosted by one process, holds the statement and
    `entries[:n]`, entries of the run on it; the median time of `asks` `next` requests then, and of the `hold` of each
    of the next `asks` entries, in µs."""
    spec = loop.Hosted.of((str(D.build(EXAMPLES, "core-spec-example")),), R.adaptive(id))
    child = lean_process.Served([*spec.command, "serve"])
    text = json.dumps(statement, separators=(",", ":")).encode()
    said = {"run": [], "place": 0, "sender": "prover", "receivers": ["verifier"], "bytes": text.hex(), "time": 0}
    try:
        _asked(child, {"ask": "open", "spec": spec.id, "params": None,
                       "given": loop.adaptive(statement, b"").hex(), "party": "prover"})
        for e in [said, *entries[:n]]:
            _asked(child, {"ask": "hold", "entry": e})
        nexts = []
        for _ in range(asks):
            t = clock()
            said = _asked(child, {"ask": "next", "now": n, "randomness": None})
            nexts.append(clock() - t)
        want = entries[n]
        if (said["move"], said.get("run"), said.get("place")) != ("send", want["run"], want["place"]):
            raise RuntimeError(f"at {n} the prover's move is {said}, not its message {want}")
        holds = []
        for e in entries[n:n + asks]:
            t = clock()
            _asked(child, {"ask": "hold", "entry": e})
            holds.append(clock() - t)
    finally:
        child.close()
    return {"next_us": _us(nexts), "hold_us": _us(holds)}


def move(ns=NS, asks: int = ASKS) -> dict:
    """At each `n`: the long toy's prover holds the run's first `n` messages (`_timed`)."""
    return {str(n): _timed(LONG, n + asks + 1, [_entry(k, (INNER,)) for k in range(n + asks + 1)], n, asks)
            for n in ns}


def inside(ns=NS, asks: int = ASKS) -> dict:
    """At each `n`: the prover of runs of the long toy (`FOR_EACH`) holds the first `n` messages (`_timed`), all in one run
    (`one`), or in ten runs one after another, the first nine `n // 10` rounds each (`ten`)."""
    out = {}
    for name, runs in (("one", 1), ("ten", 10)):
        out[name] = {}
        for n in ns:
            sizes = [n // runs] * (runs - 1) + [n - (runs - 1) * (n // runs) + asks + 1]
            entries = [_entry(k, (INNER, run)) for run, m in enumerate(sizes) for k in range(m)]
            out[name][str(n)] = _timed(FOR_EACH, sizes, entries, n, asks)
    return out


def placed(case: R.Case, mode: str):
    """One run of `case`: in `live`, the memory attester here and each other party in a process of its own, so that an
    answer's time on the attester's clock holds no other party's work; in `simulated`, every party here."""
    here = [p for p in case.spec.parties if mode == "simulated" or p == R.ATTESTER]
    given = {p: case.capabilities(p) for p in here}
    if mode == "simulated":
        return run(case.config, here, mode, None, protocols={case.spec.id: case.protocol}, seed=SEED,
                   authenticate=False, capabilities=given)
    os.environ[R.ENV] = json.dumps({"kind": case.run.name, "size": case.size, "out": str(case.out)})
    child = {"protocols": {case.spec.id: "loop_runs:PROTOCOL"}, "capabilities": "loop_runs:capabilities",
             "path": [str(RUNS)]}
    apart = [p for p in case.spec.parties if p not in here]
    # the processes reach this one at the ports it binds for them, and each other at the address the first states
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        address = f"127.0.0.1:{s.getsockname()[1]}"
    config = {**case.config, "party": [{**p, "address": address} if p["name"] == apart[0] else p
                                       for p in case.config["party"]]}
    return run(config, here, mode, None, protocols={case.spec.id: case.protocol}, authenticate=False,
               processes=dict.fromkeys(apart, child), capabilities=given)


def _verdict(r) -> str:
    """`accepted`, or the refusal of the first party that refused for a reason other than another's leaving, the
    verifier's first."""
    if r.outcomes.get("verifier") == ACCEPT:
        return "accepted"
    for p in ("verifier", *sorted(r.outcomes)):
        if (o := r.outcomes.get(p)) and o.get("refused") and "left" not in (o.get("outcome") or {}):
            return f"{p}: {o['refused']}: {json.dumps(o.get('outcome'))[:300]}"
    return f"{r.status}: {json.dumps(r.outcomes)[:300]}"


def answered(kind: R.Run, runs: int, tmp: Path) -> dict:
    """`runs` runs of `kind`: how many were accepted, the attester's time of every timed answer of those, and of each
    other the timed round whose answer the attester refused as late (from 0), or its refusal."""
    size = kind.served()
    accepted, answers, late = 0, [], []
    first = 3 + 2 * size["warmups"] + 1
    for i in range(runs):
        (out := tmp / f"{kind.name}-{i}").mkdir()
        case = kind.case(size, out)
        r = placed(case, "live")
        if (verdict := _verdict(r)) == "accepted":
            accepted += 1
            answers.extend(R.rounds(case))
            continue
        said = r.outcomes.get(R.ATTESTER, {})
        place = (said.get("outcome") or {}).get("place")
        late.append((place - first) // 2 if said.get("refused") == "abort" and place is not None else verdict)
    d = sorted(answers)
    return {"accepted": accepted, "runs": runs, **kind.shown(size), "challenges": size["challenges"], "warmups": size["warmups"], "limit_ns": size["limit_ns"],
            "answers": len(d), "late_rounds": late,
            **({"median_us": d[len(d) // 2] / 1000, "p90_us": d[int(len(d) * 0.9)] / 1000, "max_us": d[-1] / 1000}
               if d else {})}


def _fill_rate(transcript, fill: int) -> float | None:
    """The fill's bytes a second, from the attester's clock reading before it sent the fill to the reading after the
    prover's acknowledgement reached it."""
    reading = sent = None
    acked = False
    for e in transcript:
        if e.dir == "in" and e.channel == "clock":
            reading = decode(S.CLOCK, e.data).fields["ns"]
            if sent is not None and acked:
                return fill / ((reading - sent) / 1e9)
        elif e.dir == "out" and e.channel == loop.PROVER and sent is None:
            sent, acked = reading, False
        elif e.dir == "in" and e.channel == loop.PROVER and sent is not None:
            acked = True
    return None


def one(kind: R.Run, tmp: Path) -> dict:
    (out := tmp / kind.name).mkdir()
    case = kind.case(kind.served(), out)
    t = time.monotonic()
    r = placed(case, "live")
    said = {"verdict": _verdict(r), "seconds": round(time.monotonic() - t, 1), "size": case.size}
    if kind.fill:
        rate = _fill_rate(r.transcripts[R.ATTESTER], case.size["labels"] * 64)
        said["fill_bytes_per_s"] = None if rate is None else round(rate)
    return said


def _sent(spec: loop.Hosted, r) -> Counter:
    """Each message the run's parties sent one another: its sender, its receiver and its frame's SHA-512, which is what
    a transcript keeps of a frame past its bound."""
    return Counter((p, e.channel, e.data if e.elided else hashlib.sha512(e.data).digest())
                   for p in spec.parties for e in r.transcripts[p] if e.dir == "out" and e.channel in spec.parties)


def _model(spec: loop.Hosted, log: list[dict]) -> Counter:
    """The same of the model's log: each message's frame as the loop sends it (`Round`)."""
    registry = loop.manifest(spec).registry
    return Counter((e["sender"], to, hashlib.sha512(encode(registry, Message(
        "Round", {"run": ".".join(map(str, e["run"])), "place": e["place"]}, bytes.fromhex(e["bytes"])))).digest())
        for e in log for to in e["receivers"])


class Sevens(S.SeededCoins):
    """Coins that are all the byte 7, which the model's run is asked for too."""

    def on(self, msg):
        return [Send(S.OWNER, Message("Coins", body=bytes([7]) * msg.message.fields["n"]))]


def _long(run: R.Run, size: dict, out: Path) -> R.Case:
    spec = loop.Hosted.of((str(D.build(EXAMPLES, "core-spec-example")),), R.adaptive(LONG))
    return R.Case(run, size, spec, R._config(spec, None), out, size["n"], LONG)


#: the long toy's run of 4 rounds, whose parties' machines give nothing
TOY = R.Run("long", lambda: {"n": 4}, lambda: {"n": 4}, _long, lambda case, party: {})


def _recorded(machine: dict, table: dict) -> dict:
    """`machine`, each of its device's functions recording each input's output in `table`, by spec id and name."""
    def kept(id: str, name: str, f):
        def answer(data: bytes) -> bytes:
            out = f(data)
            table.setdefault(id, {}).setdefault(name, {})[data.hex()] = out.hex()
            return out
        return answer
    programs = {id: {name: kept(id, name, f) for name, f in named.items()}
                for id, named in machine.get("programs", {}).items()}
    return {**machine, "programs": programs}


def guard(tmp: Path, kinds: tuple[R.Run, ...] = (TOY, *R.RUNS)) -> list[str]:
    """The long toy and each memory run at its smallest size on the simulated clock, every party's coins the byte 7:
    what fails of accepted, and of every party sending the messages of the model's honest run under the same coins
    (`Core.Hosted.honest`), each device's functions the outputs the run's devices gave. The model's clock reads the
    count of messages, so the attester's record, which holds its clock's readings, is not the run's, and the model has
    no signature of it and stops there: every message it sent before the record is the run's."""
    failed = []
    for kind in kinds:
        (out := tmp / f"guard-{kind.name}").mkdir()
        case = kind.case(kind.small(), out)
        table: dict = {}
        given = {p: _recorded(case.capabilities(p), table) for p in case.spec.parties}
        r = run(case.config, case.spec.parties, "simulated", None, protocols={case.spec.id: case.protocol}, seed=SEED,
                authenticate=False, capabilities=given, sources={p: {"coins": Sevens(b"")} for p in case.spec.parties})
        if (verdict := _verdict(r)) != "accepted":
            failed.append(f"{kind.name}: {verdict}")
            continue
        model = case.spec.ask("honest", params=case.config["params"]["params"],
                              given=given[loop.PROVER]["given"].hex(), coins=7, fuel=1 << 16, programs=table)
        want, got = _model(case.spec, model["log"]), _sent(case.spec, r)
        timed = [e for e in model["log"][-1:] if e["sender"] == R.ATTESTER
                 and any(f["party"] == R.ATTESTER for f in model["refusals"])]
        if not want or (want - got) - _model(case.spec, timed):
            failed.append(f"{kind.name}: of the model's {want.total()} messages, {(want - got).total()} are not the run's")
        if model["bit"] is True and got != want:
            failed.append(f"{kind.name}: the model's run is accepted and the run's messages are not its")
        print(json.dumps({"guard": kind.name, "messages": got.total(), "model": want.total(), "model_bit": model["bit"],
                          "model_refusals": model["refusals"]}), file=sys.stderr)
    return failed


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    names = ",".join(("move", "inside", *(r.name for r in R.RUNS)))
    ap.add_argument("--only", default=names, help=f"which of {names} (comma-separated)")
    ap.add_argument("--runs", type=int, default=10, help="the runs of each that reports its answers' times")
    ap.add_argument("--guard", action="store_true", help="run each at its smallest size on the simulated clock")
    a = ap.parse_args(argv)
    with tempfile.TemporaryDirectory(prefix="verity-loop-bench-") as d:
        tmp = Path(d)
        if a.guard:
            failed = guard(tmp)
            print(json.dumps({"guard": "pass" if not failed else "fail", "failed": failed}))
            return 1 if failed else 0
        only, said = a.only.split(","), {"cores": os.cpu_count()}
        if "move" in only:
            said["move"] = move()
        if "inside" in only:
            said["inside"] = inside()
        for kind in R.RUNS:
            if kind.name in only:
                said[kind.name] = answered(kind, a.runs, tmp) if kind.answers else one(kind, tmp)
        print(json.dumps(said))
    return 0


if __name__ == "__main__":
    sys.exit(main())
