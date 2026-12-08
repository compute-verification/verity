"""The toy specs of `CoreProtocol.SpecExample` and `CoreProtocol.RecExample` as the runtime runs them (`verity.runtime.loop`), each with a run's
parameters and what each party's machine gives it. `core-spec-example` hosts them."""

from __future__ import annotations

import dataclasses
import functools
import hashlib
import json
from pathlib import Path
from typing import Any

import verity_difftest as D

from verity.protocol import ProtocolDef
from verity.runtime import loop

INTERFACE = Path(__file__).resolve().parents[3] / "verity" / "protocols" / "interface"
HERE = Path(__file__).parent
MEMORY = "memory"
V = bytes([1, 2])
BLOCKS = [bytes([1, 2]), bytes([3, 4]), bytes([5, 6])]
STORE = b"".join(BLOCKS)
DIGESTS = [hashlib.sha512(b).hexdigest() for b in BLOCKS]
KEY = bytes([7, 9])
#: ns: longer than any run here takes on a machine's clock
DEADLINE = 60_000_000_000
AUDIT = {"challenges": 2, "block": 2, "deadline": DEADLINE}
ECHO, OPENED, AUDITED = "example/echo", "example/opened", "example/audit"
OVER, SAMPLED = "over(example/echo)", "sampled(example/echo)"
COUNTED, SIGNED, WINDOWED = "example/counted", "example/signed", "example/windowed"
#: ns: the window, and how long after it the second answer may still come
WINDOW = {"window": 50_000_000, "deadline": 10_000_000}
THREE = "[example/echo, example/audit, over(example/echo)]"
STATED = "stated(example/echo)"
SIZED = "example/sized"
REC, REC_SAMPLED = (f"rec({id},example/sha512,example/shown)" for id in (ECHO, SAMPLED))
#: bytes: the most in the toy outer argument system's message
SHOWN = 256


def sign(message: bytes) -> bytes:
    return hashlib.sha512(KEY + message).digest()


#: for each spec: its parameters, its statement, and what each party's machine gives it
RUNS: dict[str, tuple[Any, Any, dict[str, dict[str, Any]]]] = {
    ECHO: (None, V.hex(), {"prover": {"given": V}}),
    OPENED: (None, V.hex(), {"prover": {"given": V}}),
    AUDITED: (AUDIT, DIGESTS, {"prover": {"given": STORE}}),
    OVER: (None, [V.hex(), V.hex()], {"prover": {"given": V}}),
    SAMPLED: ({"blocks": 3, "block": 2, "samples": 2}, None, {"prover": {"given": STORE}}),
    COUNTED: (None, 1, {}),
    SIGNED: (KEY.hex(), V.hex(), {MEMORY: {"programs": {SIGNED: {"sign": sign}}}}),
    WINDOWED: (WINDOW, None, {"prover": {"given": V}}),
    THREE: ([None, AUDIT, None], [V.hex(), DIGESTS, [V.hex()] * 3],
            {"prover": {"given": loop.frame([V, STORE, V])}}),
    STATED: (None, None, {"prover": {"given": loop.frame([json.dumps(V.hex()).encode(), V])}}),
    SIZED: (len(V), V.hex(), {"prover": {"given": V}}),
    REC: ({"inner": None, "outer": SHOWN}, V.hex(), {"prover": {"given": V}}),
    REC_SAMPLED: ({"inner": {"blocks": 3, "block": 2, "samples": 2}, "outer": SHOWN}, None,
                  {"prover": {"given": STORE}}),
}


@functools.cache
def command() -> tuple[str, ...]:
    return (str(D.build(INTERFACE, "core-spec-example")),)


@functools.cache
def spec(id: str) -> loop.Hosted:
    return loop.Hosted.of(command(), id, check=True)


def config(id: str, **params: Any) -> dict:
    """The deployment configuration of one run of the spec `id`: `RUNS`'s parameters and statement, but for `params`."""
    pp, x, _ = RUNS[id]
    return {"protocol": id, "params": {"params": pp, "statement": x, **params},
            "party": [{"name": p, "machine": "local"} for p in spec(id).parties]}


def capabilities(party: str, id: str = THREE) -> dict[str, Any]:
    return RUNS[id][2].get(party, {})


def protocol(config: dict) -> ProtocolDef:
    """The configuration's spec as a run takes it, for a party started alone (`verity.runtime.process`'s
    ``protocol``)."""
    return loop.protocol(spec(config["protocol"]))


def checked(config: dict) -> ProtocolDef:
    """`protocol`, its moves checked against the walk of the whole log (`Hosted.check`)."""
    return loop.protocol(dataclasses.replace(spec(config["protocol"]), check=True))


PROTOCOL = loop.protocol(spec(THREE))
PROCESS = {"protocols": {THREE: "loop_example:PROTOCOL"}, "capabilities": "loop_example:capabilities",
           "path": [str(HERE)]}
"""What a local process needs to run a party of `THREE` (`verity.runtime.process`)."""
