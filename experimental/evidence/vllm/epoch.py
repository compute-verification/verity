"""Give Lean the declared circuit and replay the direct calls it requests."""
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from test_e2e import run
from verity.circuits.codec import descriptor_chunks, descriptor_id
from verity_vllm.compiler.circuit import Application, ReplayBlock


def words(value):
    if value.dtype != "<u2" or value.ndim != 1:
        raise ValueError("unexpected word layout")
    return value.tolist()


def replay(epoch, group, requests):
    calls = {}
    nodes = epoch.circuit.root.body.nodes
    for block in epoch.blocks:
        if isinstance(block, Application) and block.replay_block == group.boundary:
            ((index, member),) = block.path
            if not 0 <= index < len(nodes) or member or index in calls or descriptor_id(nodes[index].fn) != block.definition:
                raise ValueError("unexpected application path")
            calls[index] = block
    io = epoch.materialize_io([calls[i] for step in requests for i in step])
    for step in requests:
        rope, cache, attend = (io[calls[i]] for i in step)
        yield {"nodes": step, "query": words(rope[1]["q"]), "key": words(rope[1]["k"]),
               "write": words(cache[1]["kv"]), "q": words(attend[0]["q"]),
               "kv": words(attend[0]["kv"]), "out": words(attend[1]["o"])}


with TemporaryDirectory() as directory:
    root = Path(directory)
    epoch = run(root).epoch
    try:
        groups = [b for b in epoch.blocks if isinstance(b, ReplayBlock)]
        if [g.boundary for g in groups] != [0, 1]:
            raise ValueError("unexpected replay blocks")
        declaration = root / "declaration.json"
        with declaration.open("wb") as stream:
            stream.writelines(descriptor_chunks(epoch.circuit))
        command = [sys.argv[1], declaration]
        requests = json.loads(subprocess.check_output([*command, "--request"]))
        path = root / "replay.json"
        path.write_text(json.dumps([list(replay(epoch, g, r)) for g, r in zip(groups, requests, strict=True)]))
        subprocess.run([*command, path], check=True)
    finally:
        epoch.release_values()
