#!/usr/bin/env python3
"""The loop's benchmark: what one request to the Lean process that hosts a party costs as its run grows (`move`, a `next`,
and `hold`, at `n` entries of the order passed), and the memory specs' runs on real clocks, the verifier and the memory
attester in this process and the prover in one of its own over TCP on the loopback interface (`pous`, `wipe`, `p2`).
Prints one JSON object. `--guard` runs each of the three at its smallest size on the simulated clock in place of the
numbers, and exits 0 where each is accepted and each party sent the model's messages (`guard`).

    verity bench loop [--only move,pous,wipe,p2] [--runs N] [--guard]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import loop_runs as R  # noqa: E402
import verity_difftest as D  # noqa: E402

from verity import lean_process  # noqa: E402
from verity.protocols.accounting.memory.poub.verifier import p2_parties  # noqa: E402
from verity.protocols.accounting.memory.pous.verifier import period  # noqa: E402
from verity.runtime import loop  # noqa: E402
from verity.runtime import sources as S  # noqa: E402
from verity.channel import Message  # noqa: E402
from verity.party import Send  # noqa: E402
from verity.runtime.framing import decode, encode  # noqa: E402
from verity.runtime.runner import run  # noqa: E402

INTERFACE = R.ROOT / "verity/protocols/interface"
LONG = "example/long"
NS = (100, 1_000, 10_000)
ASKS = 50
#: `benchmarks/runs/onsite_full.toml`'s count of PoUS's timed rounds, the warm-ups and the deployed limit, over a store of
#: 128 blocks of the small point: the registered point's setup takes far over a minute on a CPU
SERVED = {"pous": {"store": 128 * 126, "challenges": 320, "warmups": 8, "limit_ns": period.LIMIT_NS},
          "wipe": {"labels": 1 << 20, "reads": 2_152, "limit_ns": 20_000_000},
          "p2": {"session": p2_parties.SESSION}}
#: the smallest sizes that run each one's code; each link takes 1 ms on the simulated clock
SMALL = {"pous": {"store": 48, "challenges": 3, "warmups": 1, "limit_ns": 3_000_000},
         "wipe": {"labels": 4, "reads": 3, "limit_ns": 3_000_000},
         "p2": {"session": p2_parties.SESSION}}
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


def _entry(k: int) -> dict:
    """Entry `k` of the long toy's honest run: the prover's at an even place, the verifier's at an odd one."""
    sender, receiver = ("prover", "verifier") if k % 2 == 0 else ("verifier", "prover")
    return {"run": [], "place": k, "sender": sender, "receivers": [receiver], "bytes": bytes([k & 255]).hex(), "time": k}


def _us(times: list[int]) -> float:
    return round(statistics.median(times) / 1000, 1)


def move(ns=NS, asks: int = ASKS) -> dict:
    """At each `n`: the prover of the long toy, hosted by one process, holds the run's first `n` messages; the median
    time of `asks` `next` requests then, and of the `hold` of each of the next `asks` messages, in µs."""
    spec = loop.Hosted.of((str(D.build(INTERFACE, "core-spec-example")),), LONG)
    out = {}
    for n in ns:
        child = lean_process.Served([*spec.command, "serve"])
        try:
            _asked(child, {"ask": "open", "spec": LONG, "params": None, "statement": n + asks + 1, "party": "prover"})
            for k in range(n):
                _asked(child, {"ask": "hold", "entry": _entry(k)})
            nexts = []
            for _ in range(asks):
                t = clock()
                said = _asked(child, {"ask": "next", "now": n, "randomness": None})
                nexts.append(clock() - t)
            if (said["move"], said.get("place")) != ("send", n):
                raise RuntimeError(f"at {n} the prover's move is {said}, not its message {n}")
            holds = []
            for k in range(n, n + asks):
                t = clock()
                _asked(child, {"ask": "hold", "entry": _entry(k)})
                holds.append(clock() - t)
        finally:
            child.close()
        out[str(n)] = {"next_us": _us(nexts), "hold_us": _us(holds)}
    return out


def placed(case: R.Case, mode: str):
    """One run of `case`: in `live`, the prover in a process of its own; in `simulated`, every party here."""
    here = [p for p in case.spec.parties if mode == "simulated" or p != loop.PROVER]
    given = {p: case.capabilities(p) for p in here}
    if mode == "simulated":
        return run(case.config, here, mode, None, protocols={case.spec.id: case.protocol}, seed=SEED,
                   authenticate=False, capabilities=given)
    os.environ[R.ENV] = json.dumps({"kind": case.kind, "size": case.size, "out": str(case.out)})
    child = {"protocols": {case.spec.id: "loop_runs:PROTOCOL"}, "capabilities": "loop_runs:capabilities",
             "path": [str(HERE)]}
    return run(case.config, here, mode, None, protocols={case.spec.id: case.protocol}, authenticate=False,
               processes={loop.PROVER: child}, capabilities=given)


def _verdict(r) -> str:
    """`accepted`, or the refusal of the first party that refused for a reason other than another's leaving, the
    verifier's first."""
    if r.outcomes.get("verifier") == ACCEPT:
        return "accepted"
    for p in ("verifier", *sorted(r.outcomes)):
        if (o := r.outcomes.get(p)) and o.get("refused") and "left" not in (o.get("outcome") or {}):
            return f"{p}: {o['refused']}: {json.dumps(o.get('outcome'))[:300]}"
    return f"{r.status}: {json.dumps(r.outcomes)[:300]}"


def pous(runs: int, tmp: Path) -> dict:
    """`runs` runs of PoUS's: how many were accepted, the attester's time of every timed answer of those, and of each
    other the timed round whose answer the attester refused as late (from 0), or its refusal."""
    size = SERVED["pous"]
    accepted, answers, late = 0, [], []
    first = 3 + 2 * size["warmups"] + 1
    for i in range(runs):
        (out := tmp / f"pous-{i}").mkdir()
        case = R.pous(size, out)
        r = placed(case, "live")
        if (verdict := _verdict(r)) == "accepted":
            accepted += 1
            answers.extend(R.rounds(case))
            continue
        said = r.outcomes.get(R.ATTESTER, {})
        place = (said.get("outcome") or {}).get("place")
        late.append((place - first) // 2 if said.get("refused") == "abort" and place is not None else verdict)
    d = sorted(answers)
    return {"accepted": accepted, "runs": runs, "block_bytes": period.W // 8, "blocks": size["store"] // 126,
            "challenges": size["challenges"], "warmups": size["warmups"], "limit_ns": size["limit_ns"],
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


def one(kind: str, tmp: Path) -> dict:
    (out := tmp / kind).mkdir()
    case = R.CASES[kind](SERVED[kind], out)
    t = time.monotonic()
    r = placed(case, "live")
    said = {"verdict": _verdict(r), "seconds": round(time.monotonic() - t, 1), "size": case.size}
    if kind == "wipe":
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


def long_case(n: int, out: Path) -> R.Case:
    spec = loop.Hosted.of((str(D.build(INTERFACE, "core-spec-example")),), LONG)
    return R.Case("long", {"n": n}, spec, R._config(spec, None, n), out)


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


def guard(tmp: Path, kinds: tuple[str, ...] = ("long", *R.CASES)) -> list[str]:
    """The long toy and each memory run at its smallest size on the simulated clock, every party's coins the byte 7:
    what fails of accepted, and of every party sending the messages of the model's honest run under the same coins
    (`Core.Hosted.honest`), each device's functions the outputs the run's devices gave. The model's clock reads the
    count of messages, so the attester's record, which holds its clock's readings, is not the run's, and the model has
    no signature of it and stops there: every message it sent before the record is the run's."""
    failed = []
    for kind in kinds:
        (out := tmp / f"guard-{kind}").mkdir()
        case = long_case(4, out) if kind == "long" else R.CASES[kind](SMALL[kind], out)
        table: dict = {}
        given = {p: _recorded(case.capabilities(p), table) for p in case.spec.parties} if kind != "long" else {}
        r = run(case.config, case.spec.parties, "simulated", None, protocols={case.spec.id: case.protocol}, seed=SEED,
                authenticate=False, capabilities=given, sources={p: {"coins": Sevens(b"")} for p in case.spec.parties})
        if (verdict := _verdict(r)) != "accepted":
            failed.append(f"{kind}: {verdict}")
            continue
        params = case.config["params"]
        model = case.spec.ask("honest", params=params["params"], statement=params["statement"], coins=7, fuel=1 << 16,
                              programs=table)
        want, got = _model(case.spec, model["log"]), _sent(case.spec, r)
        timed = [e for e in model["log"][-1:] if e["sender"] == R.ATTESTER
                 and any(f["party"] == R.ATTESTER for f in model["refusals"])]
        if not want or (want - got) - _model(case.spec, timed):
            failed.append(f"{kind}: of the model's {want.total()} messages, {(want - got).total()} are not the run's")
        if model["bit"] is True and got != want:
            failed.append(f"{kind}: the model's run is accepted and the run's messages are not its")
        print(json.dumps({"guard": kind, "messages": got.total(), "model": want.total(), "model_bit": model["bit"],
                          "model_refusals": model["refusals"]}), file=sys.stderr)
    return failed


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--only", default="move,pous,wipe,p2", help="which of move, pous, wipe, p2 (comma-separated)")
    ap.add_argument("--runs", type=int, default=10, help="PoUS's runs")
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
        if "pous" in only:
            said["pous"] = pous(a.runs, tmp)
        for kind in ("wipe", "p2"):
            if kind in only:
                said[kind] = one(kind, tmp)
        print(json.dumps(said))
    return 0


if __name__ == "__main__":
    sys.exit(main())
