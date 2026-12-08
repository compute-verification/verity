"""Every party of a spec's run in a process of its own, each started alone (`python -m verity.runtime.process SPEC`)
from the configuration, its name, its key and its device, the processes meeting over loopback TCP at the addresses the
configuration gives (`runner.dials`), with authentication on, real clocks and the operating system's coins: the run is
accepted; each party sends the one-process run's messages, of the same lengths, and those sent before any coin is
flipped are the same bytes. A party listening for several peers without authentication is refused by name."""

from __future__ import annotations

import json
import shutil
import socket
import subprocess
import sys

import deploy_example as X
import loop_example as L
import pytest

from verity.channel import Refused
from verity.runtime import loop
from verity.runtime.framing import decode
from verity.runtime.runner import run
from verity.runtime.transcript import PartyLog

pytestmark = pytest.mark.skipif(shutil.which("lake") is None, reason="no Lean toolchain")
ACCEPT = {"outcome": {"bit": True, "reason": None}, "refused": None}


def free_address() -> str:
    with socket.create_server(("127.0.0.1", 0)) as s:
        return "{}:{}".format(*s.getsockname()[:2])


def apart_config(id: str) -> dict:
    """`id`'s configuration, each party with an address and the public key of its test key."""
    return {**L.config(id), "party": [{"name": p, "machine": "local", "address": free_address(),
                                       "key": X.PartyKey(p).public_key.hex()} for p in L.spec(id).parties]}


def rounds(id: str, party: str, t: PartyLog) -> list[tuple[str, int, str, str, str]]:
    """The rounds' messages `party` sent: each one's run, place, sender, receiver and bytes."""
    registry = loop.manifest(L.spec(id)).registry
    sent = [(e.channel, decode(registry, e.data)) for e in t if e.dir == "out" and e.channel in L.spec(id).parties]
    return sorted((m.fields["run"], m.fields["place"], party, to, m.body.hex()) for to, m in sent)


def test_each_party_started_alone_in_its_own_process_meets_the_others_and_the_run_is_accepted(tmp_path):
    id = L.THREE
    config = apart_config(id)
    parties = L.spec(id).parties
    children = {}
    for p in parties:
        (spec := tmp_path / f"{p}.json").write_text(json.dumps({
            "config": config, "parties_here": [p], "mode": "live", "state_dir": str(tmp_path / p),
            "protocol": f"loop_example:{'checked' if loop.CHECK_ALL else 'protocol'}", "keys": "deploy_example:PartyKey", "verify": "deploy_example:verify",
            "capabilities": "loop_example:capabilities", "device": id, "path": [str(L.HERE)]}))
        children[p] = subprocess.Popen([sys.executable, "-m", "verity.runtime.process", str(spec)],
                                       stdout=subprocess.PIPE)
    summaries = {}
    for p, child in children.items():
        out, _ = child.communicate()
        assert child.returncode == 0, p
        summaries[p] = json.loads(out.decode().strip().splitlines()[-1])
    assert {p: s["status"] for p, s in summaries.items()} == dict.fromkeys(parties, "completed")
    assert summaries["verifier"]["outcomes"]["verifier"] == ACCEPT
    alone = {p: PartyLog.read(tmp_path / p / "runs" / "1" / f"{p}.transcript", p) for p in parties}
    for p in parties:
        dirs = [e.dir for e in alone[p] if e.dir.startswith("handshake")]
        assert (dirs.count("handshake-out"), dirs.count("handshake-in")) == (4, 4), p
    one = run(L.config(id), parties, "simulated", None, protocols={id: L.PROTOCOL}, seed=b"one process",
              authenticate=False, capabilities={p: L.capabilities(p, id) for p in parties}).transcripts
    for p in parties:
        got, want = rounds(id, p, alone[p]), rounds(id, p, one[p])
        assert [(*m[:4], len(m[4])) for m in got] == [(*m[:4], len(m[4])) for m in want], p
    # each run's first message is the prover's, before any coin of the run is flipped; every later one reads coins
    fixed = [m for m in rounds(id, loop.PROVER, one[loop.PROVER]) if m[1] == 0]
    assert len(fixed) > 2 and [m for m in rounds(id, loop.PROVER, alone[loop.PROVER]) if m[1] == 0] == fixed


def test_a_party_listening_for_several_peers_without_authentication_is_refused():
    config = apart_config(L.THREE)
    first = config["party"][0]["name"]
    with pytest.raises(Refused) as e:
        run(config, [first], "live", None, protocols={L.THREE: L.PROTOCOL}, authenticate=False)
    assert e.value.name == "unnamed-peers"
