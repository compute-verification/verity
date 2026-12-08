"""The serving job's end of the engine's salt pipes (`pearl_c_vllm/served_spec.py`): on the weights' root the engine
sends through `commit_coins.SaltPipes`, one run of Pearl+'s spec before serving answers with the coin the prover
received, which the scheme takes as a salt session's (`serving.given_salt`), opened after the salt epoch's open root of
that root, and the verifier's state directory keeps the salt session's commitment for the run after serving."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import shutil
import sys
import threading
from pathlib import Path

import pytest

pytest.importorskip("torch")

import verity_difftest as D
from verity_vllm.pipeline.commit_coins import SaltPipes

from verity.commitments.live_coin import LiveCommitment
from verity.protocols.accounting.compute.pouw.prover import serving as SV
from verity.runtime import loop

ROOT = Path(__file__).resolve().parents[4]
PACKAGE = ROOT / "verity" / "protocols" / "accounting" / "compute" / "pouw" / "verifier" / "lean" / "pearlplus"
pytestmark = [pytest.mark.slow, pytest.mark.skipif(shutil.which("lake") is None, reason="no Lean toolchain")]


def _module(name: str, path: Path):
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, path)
        sys.modules[name] = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(sys.modules[name])
    return sys.modules[name]


SS = _module("pearl_c_vllm_served_spec", ROOT / "benchmarks" / "pouw" / "pearl_c_vllm" / "served_spec.py")


def test_the_engines_salt_coin_is_the_run_before_servings_over_its_pipes(tmp_path) -> None:
    exe = str(D.build(PACKAGE, "pouw-pearlplus"))
    pipes, state, root = tmp_path / "salt", tmp_path / "state", hashlib.sha512(b"the weights' root").digest()
    SS.pipes(pipes)
    took: list[float] = []
    job = threading.Thread(target=lambda: took.append(SS.answer(pipes, exe, state)))
    job.start()
    commitment, opening, k = SV.given_salt(SaltPipes(pipes), root)
    job.join()
    assert len(took) == 1 and k == SS.RS.PASS_INDEX
    assert opening.after == SV.epoch_open_root(root, k)
    kept = json.loads((state / "verifier" / loop.KEPT).read_text())
    assert list(kept) == [SS.RS.PROTOCOL]
    assert LiveCommitment.from_json(json.loads(bytes.fromhex(kept[SS.RS.PROTOCOL]))) == commitment
