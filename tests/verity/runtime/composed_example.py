"""A protocol of three sessions for the deployment layer's tests: two of the worked example (`deploy_example`) and one
of `TALLY`, whose `Challenge` and `Answer` are other messages than the worked example's.

`TALLY`'s asker sends a number (`Challenge`), its adder must answer the number plus `add` (`Answer`), and the asker
finishes with the sum, refused `wrong` for another.
"""

from __future__ import annotations

import deploy_example as X

from verity.channel import Int, Message, Schema
from verity.party import Finish, Received, Send
from verity.protocol import Channel, Manifest, ProtocolDef, Role, composed

TALLY_ID = "verity/example/tally"
TALLY_MANIFEST = Manifest(
    TALLY_ID, 1, "composed_example:PARAMS",
    parties=(Role("asker", "auditor"), Role("adder", "developer")),
    channels=(Channel("asker", "adder", ("Challenge",), latency_ms=1), Channel("adder", "asker", ("Answer",), latency_ms=1)),
    messages=(Schema("Challenge", 1, "structure", {"n": Int()}), Schema("Answer", 1, "private", {"n": Int()})))


class Asker:
    def start(self, params, identity):
        self.n, self.add = params["n"], params["add"]
        return [Send("adder", Message("Challenge", {"n": self.n}))]

    def on(self, r: Received):
        m = r.message
        if m.type != "Answer":
            return [Finish({"told": m.type}, "closed")]
        return [Finish({"sum": m.fields["n"]}, None if m.fields["n"] == self.n + self.add else "wrong")]


class Adder:
    def start(self, params, identity):
        self.add = params["add"]
        return []

    def on(self, r: Received):
        m = r.message
        if m.type != "Challenge":
            return [Finish({"told": m.type}, "closed")]
        return [Send("asker", Message("Answer", {"n": m.fields["n"] + self.add})), Finish({})]


TALLY = ProtocolDef(TALLY_MANIFEST, {"asker": Asker, "adder": Adder})

ID = "verity/example/three"
PROTOCOL = composed(ID, {"first": X.PROTOCOL, "second": X.PROTOCOL, "tally": TALLY})
PROTOCOLS = {ID: PROTOCOL}
PARAMS = {"first": {"deadline_ns": 5_000_000}, "second": {"deadline_ns": 7_000_000}, "tally": {"n": 3, "add": 4}}
AUDITOR = ("first.challenger", "second.challenger", "tally.asker")
DEVELOPER = ("first.responder", "second.responder", "tally.adder")
ALL = (*AUDITOR, *DEVELOPER)


def config(**extra) -> dict:
    """The deployment configuration: the protocol, each session's parameters, and each sub-party's machine and key."""
    return {"protocol": ID, "params": {s: dict(p) for s, p in PARAMS.items()},
            "party": [{"name": p, "machine": "auditor-box" if p in AUDITOR else "gpu-node",
                       "key": X.PartyKey(p).public_key.hex()} for p in ALL],
            **extra}


PROCESS = dict(X.PROCESS, protocols={ID: "composed_example:PROTOCOL"})
