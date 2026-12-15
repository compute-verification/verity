"""What makes a pass for Pearl+'s run on a CPU and runs the spec on the simulated transport (`PouwVerifier.PearlPlus.RunSpec`,
which `pouw-pearlplus spec` hosts with its statement said first, `Core.Hosted.asAdaptive`): the run before the epoch is
served (`salted`), one pass served at the served size under the coin that run opens (`serve`), and the run after on the
prover's device (`after`), which is Pearl+'s prover's (`clear/spec_device.py`). The pass is the pouw suite's
`proved_pass` (k = 1,024 in 64 x 64 tiles), which this loads from its test module by path."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from unittest.mock import patch

from verity.channel import canonical
from verity.runtime import loop
from verity.runtime.framing import decode
from verity.runtime.runner import run

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "verity/protocols/accounting/compute/pouw/prover/clear"))
import spec_device as SD  # noqa: E402

H100 = "pearl-c-h100-v1-h3"
#: the served size, the smallest whose work the check credits
SIZE = {"tile": (64, 64), "k": 1024, "k_min": 1024}
PASS_INDEX = 0


def device(epoch: Path, w: dict, record: str | None = None) -> SD.Device:
    return SD.Device.of(epoch, w, record, frame=loop.frame, canonical=canonical)


def capabilities(role: str, data: str) -> dict:
    """Give the subparty only Pearl+'s programs and, when supplied, the party's whole input."""
    d = json.loads(Path(data).read_text())
    given = {"given": bytes.fromhex(d["given"])} if "given" in d else {}
    return {"programs": device(Path(d["epoch"]), d["w"], d["record"]).programs(), **given}


def _fixture():
    name = "test_pearl_c_vllm"
    path = ROOT / "tests" / "benchmarks" / "pouw" / "test_pearl_c_vllm.py"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, path)
        sys.modules[name] = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(sys.modules[name])
    return sys.modules[name]


def statement(device: SD.Device) -> dict:
    return device.statement(_fixture().challenger_sample())


class _Stop(Exception):
    pass


def fixed_root(tmp: Path) -> bytes:
    """The fixed operands' root of `proved_pass`'s weights, which it commits before it asks for its salt coin."""
    T = _fixture()
    seen, real = {}, T.weights_root

    def root(roots):
        seen["root"] = real(roots)
        return seen["root"]

    def coin(after, entropy=7):
        raise _Stop

    with patch.object(T, "weights_root", root), patch.object(T, "live_coin", coin):
        try:
            T.proved_pass(tmp, H100, live=PASS_INDEX, **SIZE)
        except _Stop:
            return seen["root"]
    raise RuntimeError("proved_pass asked for no salt coin")


def received(spec: loop.Hosted, log, place: int) -> bytes:
    """The message of round `place` of the run on the statement, as the party of the transcript `log` received it."""
    registry = loop.manifest(spec).registry
    got = [decode(registry, e.data) for e in log if e.dir == "in" and e.channel in spec.parties]
    (m,) = [m for m in got if m.fields["run"] == SD.INNER and m.fields["place"] == place]
    return m.body


def salted(exe: str, root: bytes, seed: bytes, kept: dict, state: Path | None = None) -> tuple[dict, dict]:
    """One run of Pearl+'s spec before the epoch is served, where the prover is given the fixed operands' root `root`
    -> the salt session's commitment and its coin's opening, as the prover received them. The verifier's device keeps
    the commitment in `kept`, its kept store by spec id, and with `state` in ``STATE/verifier/kept.json`` too, where a
    later run of the verifier with that state directory reads it. Refuses unless the verifier accepts."""
    spec = loop.Hosted.of((exe, "spec"), SD.ADAPTIVE)
    if spec.parties != ("prover", "verifier"):
        raise RuntimeError(f"Pearl+'s spec has the parties {spec.parties}")
    before = {"before": {"epoch": SD.EPOCH, "pass_index": PASS_INDEX}}
    config = {"protocol": spec.id, "params": {"params": before},
              "party": [{"name": p, "machine": "local"} for p in spec.parties]}
    r = run(config, spec.parties, "simulated", state, protocols={spec.id: loop.protocol(spec)}, seed=seed,
            authenticate=False, capabilities={"prover": {"given": loop.adaptive(None, root)}, "verifier": {"kept": kept}})
    if r.status != "completed" or r.outcomes["verifier"] != {"outcome": {"bit": True, "reason": None}, "refused": None}:
        raise RuntimeError(f"the run before serving is not accepted: {r.status} {r.outcomes}")
    coins, opening = (json.loads(received(spec, r.transcripts["prover"], place)) for place in (1, 3))
    return coins, opening


def after(exe: str, device: SD.Device, seed: bytes, kept: dict | None = None, state: Path | None = None):
    """One run of Pearl+'s spec after the epoch is served, on the prover's device `device`, at the statement of what
    the check publishes (`Device.statement`, under the test's seeded sample `challenger_sample`) -> the run's result. The
    verifier's device holds what the run before serving kept: `kept`, or the kept store in its state directory `state`."""
    spec = loop.Hosted.of((exe, "spec"), SD.ADAPTIVE)
    config = {"protocol": spec.id, "params": {"params": SD.AFTER},
              "party": [{"name": p, "machine": "local"} for p in spec.parties]}
    verifier = {} if kept is None else {"kept": kept}
    said = statement(device)
    return run(config, spec.parties, "simulated", state, protocols={spec.id: loop.protocol(spec)}, seed=seed,
               authenticate=False, capabilities={"prover": {"programs": device.programs(),
                                                            "given": loop.adaptive(said, b"")},
                                                 "verifier": verifier})


def serve(device: SD.Device, coins: dict, opening: dict) -> dict:
    """The pass under the salt coin `opening` opens, served and retained in `device`'s directory -> the window record W
    over it."""
    T = _fixture()
    live = T.Ch.LiveCommitment.from_json(coins), T.Ch.LiveOpening.from_json(opening)
    with patch.object(T, "live_coin", lambda after, entropy=7: live):
        path = T.proved_pass(device.tmp / "pass-00000", H100, live=PASS_INDEX, **SIZE)[0]
    units = len(json.loads(path.read_text())["matmuls"])
    (device.tmp / "coins.json").write_text(json.dumps(coins))
    (device.tmp / "served.json").write_text(json.dumps({"schema": T.PWR.SERVED_SCHEMA, "passes": [
        {"pass": 0, "units": units, "manifest": str(path), "timed": True}]}))
    device.paths, device.coins = [path], coins
    device.w = T.PWR.record(device.manifests())
    return device.w
