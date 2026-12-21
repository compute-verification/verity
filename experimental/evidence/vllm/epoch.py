"""Project the simulated epoch's direct calls. Lean checks their wiring and builds the proof rows."""
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from test_e2e import run
from verity.circuits.codec import descriptor_id
from verity_vllm.compiler.circuit import Application, ReplayBlock


def sources(arg):
    """This fixture reads whole 48-word outputs from root nodes, in order."""
    refs = list(arg.refs)
    ids = [node for _, node, _ in refs[::48]]
    if refs != [("n", n, k) for n in ids for k in range(48)]:
        raise ValueError("unexpected port wiring")
    return ids


def words(value):
    if value.dtype != "<u2" or value.ndim != 1:
        raise ValueError("unexpected word layout")
    return value.tolist()


def replay(epoch, group):
    nodes = epoch.circuit.root.body.nodes
    calls = {}
    for block in epoch.blocks:
        if isinstance(block, Application) and block.replay_block == group.boundary:
            ((index, member),) = block.path
            if not 0 <= index < len(nodes) or member or index in calls or descriptor_id(nodes[index].fn) != block.definition:
                raise ValueError("unexpected application path")
            calls[index] = block

    def find(op):
        return sorted(i for i in calls if nodes[i].fn.statics.get("OP") == op)

    steps = list(zip(find("rope"), find("cache"), find("attend"), strict=True))
    io = epoch.materialize_io([calls[i] for step in steps for i in step])
    for rope, cache, attend in steps:
        inputs, outputs = io[calls[attend]]
        yield {"rope": rope, "cache": cache, "attend": attend, "sources": list(map(sources, nodes[attend].args)),
               "query": words(io[calls[rope]][1]["q"]), "write": words(io[calls[cache]][1]["kv"]),
               "q": words(inputs["q"]), "kv": words(inputs["kv"]), "out": words(outputs["o"])}


with TemporaryDirectory() as directory:
    root = Path(directory)
    epoch = run(root).epoch
    try:
        groups = [b for b in epoch.blocks if isinstance(b, ReplayBlock)]
        if [g.boundary for g in groups] != [0, 1]:
            raise ValueError("unexpected replay blocks")
        path = root / "replay.json"
        path.write_text(json.dumps([list(replay(epoch, g)) for g in groups]))
        subprocess.run([sys.argv[1], path], check=True)
    finally:
        epoch.release_values()
