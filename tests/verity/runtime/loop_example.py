"""The toy specs of `Examples.Spec` and `Examples.Rec` as the runtime runs them (`verity.runtime.loop`), each with a run's
parameters, its statement and what each party's machine gives it. `core-spec-example` (`lean/`, the spec examples'
package) hosts them, each with a statement said in the run (`Core.Hosted.asAdaptive`), whose prover is given the statement
and then its input (`loop.adaptive`)."""

from __future__ import annotations

import dataclasses
import functools
import hashlib
from pathlib import Path
from typing import Any

import verity_difftest as D

from verity.protocol import ProtocolDef
from verity.runtime import loop

PROTOCOL_EXAMPLES = Path(__file__).resolve().parents[3] / "tests" / "verity" / "protocols" / "lean"
HERE = Path(__file__).parent
EXAMPLES = HERE / "lean"
MEMORY = "memory"
V = bytes([1, 2])
BLOCKS = [bytes([1, 2]), bytes([3, 4]), bytes([5, 6])]
STORE = b"".join(BLOCKS)
DIGESTS = [hashlib.sha512(b).hexdigest() for b in BLOCKS]
KEY = bytes([7, 9])
#: ns: longer than any run here takes on a machine's clock
DEADLINE = 60_000_000_000
AUDIT = {"challenges": 2, "block": 2, "deadline": DEADLINE}


def adaptive(id: str) -> str:
    """The id of the spec `id` with its statement said in the run."""
    return f"adaptive({id})"


SAMPLED = "sampled(example/echo)"
#: the signed toy's own id, which its device's functions are under
SIGNING = "example/signed"
ECHO, OPENED, AUDITED, FOR_EACH, COUNTED, SIGNED, SIZED = map(adaptive, (
    "example/echo", "example/opened", "example/audit", "forEach(example/echo)", "example/counted", SIGNING,
    "example/sized"))
WINDOWED = "example/windowed"
#: ns: the window, and how long after it the second answer may still come
WINDOW = {"window": 50_000_000, "deadline": 10_000_000}
THREE = adaptive("[example/echo, example/audit, forEach(example/echo)]")
REC = adaptive("rec(example/echo,example/sha512,example/shown)")
REC_SAMPLED = f"rec({SAMPLED},example/sha512,example/shown)"
#: bytes: the most in the toy outer argument system's message
SHOWN = 256


def sign(message: bytes) -> bytes:
    return hashlib.sha512(KEY + message).digest()


#: for each spec: its parameters, its statement (none where the spec has none), and what each party's machine gives
#: it, the prover's input before the statement is put ahead of it
RUNS: dict[str, tuple[Any, Any, dict[str, dict[str, Any]]]] = {
    ECHO: (None, V.hex(), {"prover": {"given": V}}),
    OPENED: (None, V.hex(), {"prover": {"given": V}}),
    AUDITED: (AUDIT, DIGESTS, {"prover": {"given": STORE}}),
    FOR_EACH: (None, [V.hex(), V.hex()], {"prover": {"given": V}}),
    SAMPLED: ({"blocks": 3, "block": 2, "samples": 2}, None, {"prover": {"given": STORE}}),
    COUNTED: (None, 1, {}),
    SIGNED: (KEY.hex(), V.hex(), {MEMORY: {"programs": {SIGNING: {"sign": sign}}}}),
    WINDOWED: (WINDOW, None, {"prover": {"given": V}}),
    THREE: ([None, AUDIT, None], [V.hex(), DIGESTS, [V.hex()] * 3],
            {"prover": {"given": loop.frame([V, STORE, V])}}),
    SIZED: (len(V), V.hex(), {"prover": {"given": V}}),
    REC: ({"inner": None, "outer": SHOWN}, V.hex(), {"prover": {"given": V}}),
    REC_SAMPLED: ({"inner": {"blocks": 3, "block": 2, "samples": 2}, "outer": SHOWN}, None,
                  {"prover": {"given": STORE}}),
}


@functools.cache
def command() -> tuple[str, ...]:
    return (str(D.build(EXAMPLES, "core-spec-example")),)


@functools.cache
def spec(id: str) -> loop.Hosted:
    return loop.Hosted.of(command(), id, check=True)


def config(id: str, **params: Any) -> dict:
    """The deployment configuration of one run of the spec `id`: `RUNS`'s parameters, but for `params`."""
    return {"protocol": id, "params": {"params": RUNS[id][0], **params},
            "party": [{"name": p, "machine": "local"} for p in spec(id).parties]}


def capabilities(party: str, id: str = THREE, **said: Any) -> dict[str, Any]:
    """What `party`'s machine gives it in a run of `id`. Where the spec's statement is said in the run, the prover is
    given the statement, `RUNS`'s or ``said["statement"]``, and then its input (`loop.adaptive`)."""
    machine = RUNS[id][2].get(party, {})
    if party != loop.PROVER or not id.startswith("adaptive("):
        return machine
    return {**machine, "given": loop.adaptive(said.get("statement", RUNS[id][1]), machine.get("given", b""))}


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
