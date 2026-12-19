"""The PoUW benchmark off the card: the served call (`PearlCDeviceRun`) on a device that records its launches and
computes nothing, with scripted seconds for the two sides."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from benchmarks import bench as B
from benchmarks.pouw import benchmark as R

torch = pytest.importorskip("torch")

from verity.protocols.accounting.compute.pouw.prover.serving.pearl_c import Kernel, kernel as loader  # noqa: E402

SCHEME = "pearl-c-h100-v1-h3"
SMALL = {"m": 16, "n": 128, "k": 1024, "calls": 2, "reps": 3, "samples": 1, "cubin": "pearl_c_sm90.cubin"}
#: a pass of stock GEMMs and of PoUW calls, in seconds, as the scripted clock gives them
STOCK, POUW = 2.0, 5.0


class Recording:
    """What the served call touches of the kernel's device (`run.Dev`): each launch's name is recorded, and a read
    gives zeros."""

    sms, dev = 132, 0

    def __init__(self) -> None:
        self.stream, self.launched, self.next = None, [], 0

    def launch(self, name, *_, **__) -> None:
        self.launched.append(name)

    def ck(self, *_) -> None:
        pass

    def get(self, f, *_) -> int:
        return {"cuDeviceGetAttribute": 232448, "cuFuncGetAttribute": 0}[f]

    def fn(self, name):
        return name

    def alloc(self, n) -> int:
        self.next += 1 << 20
        return self.next

    def free(self, p) -> None:
        pass

    def sync(self) -> None:
        pass

    def read(self, p, n) -> bytes:
        return bytes(n)

    def tmap(self, *_, **__) -> bytes:
        return bytes(128)


@pytest.fixture
def card(monkeypatch: pytest.MonkeyPatch) -> R.Card:
    """The seam on a recording device: the sm_90a build's pipeline, the stock GEMM torch's on the CPU, and a clock
    that charges a pass by the side that ran it."""
    run, _ = loader._load("pearl_c_run", R.build("sm_90a") / "run.py")
    dev = Recording()

    def stock(x, weight):
        return lambda: dev.launched.append("stock")

    def seconds(call) -> float:
        before = len(dev.launched)
        call()
        return STOCK if dev.launched[before] == "stock" else POUW

    c = R.Card(Kernel(run, dev, "0" * 64), SCHEME, torch.device("cpu"), stock, seconds, {"pearl_c_sm90.cubin": "00"})
    monkeypatch.setattr(R, "card", lambda configuration, p: c)
    return c


def test_each_repetition_is_a_pass_of_calls_on_each_side(tmp_path: Path, card: R.Card,
                                                         monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(R, "replayed", lambda run, x, weight, out, samples: B.Guard(True, "accepted"))
    r = B.run("pouw", R.BENCHMARK, "pearl-plus", SMALL, tmp_path)
    share, slowdown = r.numbers
    assert r.guard.held and (share.value, share.n) == (pytest.approx(STOCK / POUW), 3)
    assert slowdown.value == pytest.approx(POUW / STOCK) and r.binaries == {"pearl_c_sm90.cubin": "00"}
    passes = SMALL["reps"] + 1
    assert card.kernel.dev.launched.count("stock") == passes * SMALL["calls"]
    assert card.kernel.dev.launched.count("gemm_pearlc_d") == passes * SMALL["calls"]


def test_the_guard_is_the_reference_replays_verdict_on_a_retained_pass_and_a_rejection_has_no_numbers(
        tmp_path: Path, card: R.Card, monkeypatch: pytest.MonkeyPatch) -> None:
    """The replay is a stand-in, since the reference's needs the Lean verifier built: it rejects, as the reference
    would a pass whose kernel computed nothing."""
    asked = {}

    class Replay:
        @staticmethod
        def epoch_coins(path: Path) -> dict:
            return json.loads(path.read_text())

        @staticmethod
        def verify(manifest: Path, samples: int, jobs: int, commit: str, **given) -> dict:
            asked.update(given, samples=samples, manifest=json.loads(manifest.read_text()))
            return {"accepted": False, "line": "REJECT tile 0"}

    monkeypatch.setattr(R, "reference", Replay)
    r = B.run("pouw", R.BENCHMARK, "pearl-plus", SMALL, tmp_path)
    assert not r.guard.held and r.guard.checked.endswith("REJECT tile 0") and r.numbers == ()
    assert asked["samples"] == SMALL["samples"] and asked["fast"] and len(asked["source"]) == 32
    assert asked["manifest"]["scheme"] == SCHEME and asked["coins"] == asked["manifest"]["coins"]


@pytest.mark.parametrize(("configuration", "parameters", "refusal"), [
    ("nothing", {}, "--configuration nothing: a PoUW scheme, one of pearl-plus"),
    ("pearl-plus", {"reps": 1}, "--reps: at least 2"),
    ("pearl-plus", {"calls": 0}, "--calls: 1 to 65536"),
    ("pearl-plus", {"k": 1000}, "takes no 128 x 1000 linear"),
])
def test_a_wrong_configuration_or_parameter_is_refused(tmp_path: Path, card: R.Card, configuration: str,
                                                       parameters: dict, refusal: str) -> None:
    with pytest.raises(B.Refused, match=refusal):
        B.run("pouw", R.BENCHMARK, configuration, {**SMALL, **parameters}, tmp_path)
    assert not (tmp_path / "result.json").exists()


@pytest.mark.parametrize("parameters", [{}, {"cubin": "pearl_c_sm90.cubin"}])
def test_a_machine_without_the_card_or_a_run_without_the_cubin_is_refused(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, parameters: dict) -> None:
    monkeypatch.setattr(R.shutil, "which", lambda _: None)
    with pytest.raises(B.Refused, match="pouw needs a card a kernel build runs on"):
        B.run("pouw", R.BENCHMARK, "pearl-plus", parameters, tmp_path)
