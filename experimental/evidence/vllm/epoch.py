"""Give Lean the declared circuit and replay the direct calls it requests."""
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from test_e2e import Toy, run
from verity.circuits.codec import descriptor_id
from verity.circuits.defs import SpecializedDefinition
from verity_vllm.compiler.circuit import Application, ReplayBlock


def declaration(epoch):
    """Project the simulated attention calls, retaining their root paths and every word use."""
    nodes = epoch.circuit.root.body.nodes
    gates, parts, outputs = [], [None] * len(nodes), []
    sources, boundary = {}, {}
    for i, node in enumerate(nodes):
        if node.form != "call" or not isinstance(node.fn, SpecializedDefinition) or node.fn.defn is not Toy:
            continue
        op = node.fn.statics["OP"]
        if op not in {"rope", "cache", "attend"}:
            continue
        args = [list(a.refs) for a in node.args]
        count = len(args[-1]) // 48
        code, inputs, result = {
            "rope": (1, (("table", 1, 16),), (("q", 1, 48), ("k", 1, 48))),
            "cache": (2, (("k", 1, 48),), (("kv", 1, 48),)),
            "attend": (3, (("q", 1, 48), ("kv", count, 48)), (("o", 1, 48),)),
        }[op]
        if (node.fn.statics != {"OP": op, "IN": inputs, "OUT": result}
                or [len(a) for a in args] != [r*w for _, r, w in inputs]
                or (op == "attend" and count not in (1, 2))):
            raise ValueError("unexpected attention profile")
        if op == "rope":
            for ref in args[0]:
                if ref not in boundary:
                    boundary[ref] = len(gates)
                    gates.append(None)
            wires = [[boundary[args[0][(j + o) % 16]]] for o in range(2) for j in range(48)]
        else:
            rows = [a[k:k+48] for a in args for k in range(0, len(a), 48)]
            wires = [[sources[ref] for ref in lane] for lane in zip(*rows, strict=True)]
        ids = []
        for j, refs in enumerate(wires):
            ids.append(len(gates))
            sources["n", i, j] = len(gates)
            gates.append([code, refs])
        parts[i] = [ids, ids]
        if op == "attend":
            outputs.extend(ids)
    return [1, gates, outputs, [parts]]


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
        circuit = root / "circuit.json"
        circuit.write_text(json.dumps(declaration(epoch), separators=(",", ":")))
        command = [sys.argv[1], circuit]
        requests = json.loads(subprocess.check_output([*command, "--request"]))
        path = root / "replay.json"
        path.write_text(json.dumps([list(replay(epoch, g, r)) for g, r in zip(groups, requests, strict=True)]))
        subprocess.run([*command, path], check=True)
    finally:
        epoch.release_values()
