"""Pearl+'s spec (`run_spec_device`) on an epoch a served engine retained, in two commands.

    python served_spec.py salt --pipes DIR --exe EXE --state STATE --out FILE
    python served_spec.py after --epoch DIR --w W --exe EXE --state STATE --out FILE

``salt`` makes the engine's two salt pipes in DIR (`commit_coins.SaltPipes`, serve-openai's ``--salt-pipes DIR``) and
answers its first ask: on the weights' root the engine sends, one run of Pearl+'s spec before the epoch is served
(`run_spec_device.salted`), the verifier's state in STATE, and back to the engine the commitment, the opening and the
salt epoch as the prover received them. Every later ask is answered with a refusal, since the verifier's device keeps one
salt commitment until the run after serving. ``after`` rebuilds the prover's device from the epoch the scheme retained in
DIR and its window record W (`Device.of`) and runs Pearl+'s spec after serving against the verifier's state in STATE.
Each writes its seconds to FILE, ``after`` the verifier's outcome too, and prints one line; neither writes a coin, a salt
or a root."""
from __future__ import annotations

import argparse
import contextlib
import importlib.util
import json
import os
import sys
import time
from collections.abc import Iterator
from pathlib import Path

from verity_vllm.pipeline.commit_coins import COINS_PIPE, ROOT_PIPE

from verity.runtime import loop
from verity_cli import pearl_plus as PP

HERE = Path(__file__).resolve().parent
#: what a later ask is answered with: the salt pipe's reader refuses a line without the three fields
ONE_EPOCH = "the job's run before serving opens one epoch: the verifier's device keeps one salt commitment"


def _module(name: str, path: Path):
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, path)
        sys.modules[name] = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(sys.modules[name])
    return sys.modules[name]


RS = _module("pearl_c_vllm_run_spec_device", HERE / "run_spec_device.py")
SD = RS.SD


def pipes(directory: Path) -> None:
    """The two named pipes of `directory`, owner-only."""
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    for name in (ROOT_PIPE, COINS_PIPE):
        os.mkfifo(directory / name, 0o600)


def answer(directory: Path, exe: str, state: Path) -> float:
    """The engine's first ask over the pipes in `directory` answered by one run before serving -> its seconds, from the
    root read to the answer written. Where the run is not accepted the engine is answered with why, and this raises."""
    with open(directory / ROOT_PIPE) as f:
        root = bytes.fromhex(f.readline().strip())
    t = time.perf_counter()
    try:
        coins, opening = RS.salted(exe, root, os.urandom(64), {}, state)
    except Exception as e:
        with open(directory / COINS_PIPE, "w") as f:
            f.write(json.dumps({"refused": str(e)[:300]}) + "\n")
        raise
    s = time.perf_counter() - t
    with open(directory / COINS_PIPE, "w") as f:
        f.write(json.dumps({"commitment": coins, "opening": opening, "pass_index": RS.PASS_INDEX}) + "\n")
    return s


def refuse_more(directory: Path) -> None:
    """Every later ask over the pipes in `directory` answered with `ONE_EPOCH`, until this process is stopped."""
    while True:
        with open(directory / ROOT_PIPE) as f:
            f.readline()
        with open(directory / COINS_PIPE, "w") as f:
            f.write(json.dumps({"refused": ONE_EPOCH}) + "\n")


def salt(args: argparse.Namespace) -> int:
    directory = Path(args.pipes)
    pipes(directory)
    s = answer(directory, args.exe, Path(args.state))
    Path(args.out).write_text(json.dumps({"before_s": s}) + "\n")
    print(f"SALT the run before serving accepted, in {s:.2f} s; its coin sent to the engine", flush=True)
    refuse_more(directory)
    return 0


@contextlib.contextmanager
def split(device) -> Iterator[dict]:
    """The seconds of the run after serving by where they go: each of the device's functions, the spec's executable by
    party (each party's own process of it, from its start to its exit, and ``spec``, the requests that read the spec)
    and each tile replay (its tiles and seconds); the loop is the rest of ``after_s``. Device calls and requests are
    sequential, so the parts add up."""
    seconds = {"statement": 0.0, "passes": 0.0, "over": 0.0, "files": 0.0,
               "lean": {"prover": 0.0, "verifier": 0.0, "spec": 0.0}, "replays": []}

    inside: list[bool] = []

    def timed(at, key, f):
        """`f`, its seconds added to ``at`` under ``key``'s, but for a call made inside another timed call (a party's
        process asked to open from its start)."""
        def g(*a, **kw):
            if inside:
                return f(*a, **kw)
            inside.append(True)
            t = time.perf_counter()
            try:
                return f(*a, **kw)
            finally:
                inside.pop()
                k = key(a, kw)
                at[k] = at.get(k, 0.0) + time.perf_counter() - t
        return g

    def replay(passes, todo, *a, **kw):
        t = time.perf_counter()
        try:
            return real["replay"](passes, todo, *a, **kw)
        finally:
            seconds["replays"].append({"tiles": len(todo), "s": time.perf_counter() - t})

    def opened(self, spec, given, **kw):
        self.timed_party = kw.get("party")
        return real["__init__"](self, spec, given, **kw)

    for key in ("statement", "passes", "over", "files"):
        setattr(device, key, timed(seconds, lambda a, kw, key=key: key, getattr(device, key)))
    lean, party = seconds["lean"], (lambda a, kw: a[0].timed_party)
    real = {"replay": SD.VR.replay, "hosted": loop.ask, **{k: getattr(loop._Opened, k) for k in ("__init__", "ask", "close")}}
    SD.VR.replay, loop.ask = replay, timed(lean, lambda a, kw: "spec", real["hosted"])
    loop._Opened.__init__ = timed(lean, lambda a, kw: kw["party"], opened)
    loop._Opened.ask, loop._Opened.close = timed(lean, party, real["ask"]), timed(lean, party, real["close"])
    try:
        yield seconds
    finally:
        SD.VR.replay, loop.ask = real["replay"], real["hosted"]
        for k in ("__init__", "ask", "close"):
            setattr(loop._Opened, k, real[k])


def after(args: argparse.Namespace) -> int:
    t = time.perf_counter()
    device = PP.device(Path(args.epoch), json.loads(Path(args.w).read_text()))
    with split(device) as seconds:
        r = RS.after(args.exe, device, os.urandom(64), state=Path(args.state))
    s = time.perf_counter() - t
    parts = sum(v for k, v in seconds.items() if k not in ("lean", "replays")) + sum(seconds["lean"].values())
    seconds["loop"] = s - parts
    outcome = r.outcomes.get("verifier")
    bits = [json.loads(e.data) for e in r.transcripts.get("verifier", ()) if e.dir == "record"]
    doc = {"after_s": s, "status": r.status, "verifier": outcome, "passes": len(device.paths),
           "runs": [{"run": b["run"], "bit": b["bit"]} for b in bits], "seconds": seconds,
           "tiles_opened": device.opened, "matmuls_credited": device.credited_matmuls()}
    Path(args.out).write_text(json.dumps(doc, indent=1) + "\n")
    accepted = r.status == "completed" and outcome == {"outcome": {"bit": True, "reason": None}, "refused": None}
    print(f"VERDICT Pearl+'s run after serving: {'accept' if accepted else 'reject'} ({r.status}, {json.dumps(outcome)}) "
          f"over {len(device.paths)} retained passes, {len(bits)} runs' bits recorded, in {s:.0f} s", flush=True)
    return 0 if accepted else 1


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("salt")
    s.add_argument("--pipes", required=True, help="the directory the two salt pipes are made in (serve-openai's --salt-pipes)")
    a = sub.add_parser("after")
    a.add_argument("--epoch", required=True, help="the retained epoch: served.json, coins.json, retention.json, pass-NNNNN/")
    a.add_argument("--w", required=True, help="the window record W served_passes.py retain --window-record wrote")
    for q in (s, a):
        q.add_argument("--exe", required=True, help="pouw-pearlplus, built")
        q.add_argument("--state", required=True, help="the verifier's state directory, kept from the run before serving")
        q.add_argument("--out", required=True)
    args = p.parse_args(argv)
    return salt(args) if args.cmd == "salt" else after(args)


if __name__ == "__main__":
    sys.exit(main())
