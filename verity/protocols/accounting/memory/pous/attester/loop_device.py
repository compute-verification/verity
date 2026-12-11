"""The memory attester's device on the loop: its signing function in each spec it signs in, under the key the auditor
pinned for it (`onsite.signer`) and over its session log."""

from __future__ import annotations

import tomllib
from pathlib import Path
from typing import Any

from verity.channel import Refused
from verity.protocols.accounting.memory.pous.attester import memory_attester as mc
from verity.protocols.accounting.memory.pous.attester import onsite


def device(party: str, data: str) -> dict[str, Any]:
    """What the memory attester `party`'s device gives it in a run (a binding's ``device``, called with its ``data``):
    `memory_attester.programs` under each spec id `data`'s TOML names in ``specs``, signed with the key in ``state``
    (its device directory, from the file's directory) that a ``[[pin]]`` of the file pins for `party` in that spec,
    every spec's ids claimed in that directory's one session log (``sessions``, made there when it has none, as
    `onsite.device_key` makes it). Refused by name as `onsite.pin` and `onsite.signer` refuse: no pin, no state
    directory, no key, another key."""
    path = Path(data)
    doc = tomllib.loads(path.read_text())
    if not (specs := doc.get("specs")):
        raise Refused("pin", f"{path} names no spec the memory attester signs in, so no key is pinned for one")
    state = path.parent / doc["state"] if "state" in doc else None
    signers: dict[str, mc.LmsSigner] = {}
    pins = {spec: onsite.pin(doc, party, spec) for spec in specs}
    for pinned in pins.values():
        if pinned not in signers:
            signers[pinned] = onsite.signer(state, pinned)
    # `onsite.signer` refused a file that names no state directory
    sessions = path.parent / doc["state"] / "sessions"
    if not sessions.exists():
        mc.SessionLog.create(sessions)
    log = mc.SessionLog(sessions)
    return {"programs": {spec: mc.programs(signers[pinned], log) for spec, pinned in pins.items()}}


__all__ = ["device"]
