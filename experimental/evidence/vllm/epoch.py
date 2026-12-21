"""Use the integration's simulated engine. Only public epoch operations cross into this example."""
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from test_e2e import run
from verity.circuits.codec import descriptor_id
from verity_vllm.compiler.circuit import Application, ReplayBlock


def replay(epoch, group):
    # This fixture has one rank and direct root calls. Refuse any other path.
    nodes = epoch.circuit.root.body.nodes
    calls = {}
    for block in epoch.blocks:
        if isinstance(block, Application) and block.replay_block == group.boundary:
            ((index, member),) = block.path
            if member != 0 or index in calls or descriptor_id(nodes[index].fn) != block.definition:
                raise ValueError("unexpected application path")
            calls[index] = block

    def op(index):
        return nodes[index].fn.statics.get("OP")

    selected = sorted(i for i in calls if op(i) == "attend")
    if len(selected) != 2:
        raise ValueError("expected two attention calls")
    # Resolve the actual q and cache producers from the circuit, including
    # the first cache write read again at the second step.
    sources = {}
    for j, index in enumerate(selected):
        q, kv = nodes[index].args
        for arg, count, name in ((q, 1, "rope"), (kv, j + 1, "cache")):
            refs = list(arg.refs)
            ids = [node for _, node, _ in refs[::48]]
            if len(ids) != count or refs != [("n", n, k) for n in ids for k in range(48)]:
                raise ValueError("unexpected port wiring")
            if any(n not in calls or op(n) != name for n in ids):
                raise ValueError("unexpected source")
            sources[index, name] = ids
    if sources[selected[0], "cache"] != sources[selected[1], "cache"][:1]:
        raise ValueError("cache row was not reused")

    needed = set(selected).union(*sources.values())
    io = epoch.materialize_io([calls[i] for i in sorted(needed)])
    for index in selected:
        inputs, outputs = io[calls[index]]
        q, kv, out = inputs["q"], inputs["kv"], outputs["o"]
        for name, port, actual in (("rope", "q", q), ("cache", "kv", kv)):
            expected = np.concatenate([io[calls[n]][1][port] for n in sources[index, name]])
            np.testing.assert_array_equal(actual, expected, strict=True)
        if len(q) != 48 or len(out) != 48 or any(x.dtype != "<u2" for x in (q, kv, out)):
            raise ValueError("unexpected word layout")
        yield q.tobytes() + kv.tobytes().ljust(192, b"\0") + out.tobytes() + os.urandom(192)


with TemporaryDirectory() as directory:
    root = Path(directory)
    epoch = run(root).epoch
    try:
        groups = [b for b in epoch.blocks if isinstance(b, ReplayBlock)]
        if [g.boundary for g in groups] != [0, 1]:
            raise ValueError("unexpected replay blocks")
        path = root / "rows"
        path.write_bytes(b"".join(row for g in groups for row in replay(epoch, g)))
        subprocess.run([sys.argv[1], path], check=True)
    finally:
        epoch.release_values()
