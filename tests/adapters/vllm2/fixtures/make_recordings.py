"""Writes recordings.json: the four single-layer MoE recordings as the observer reports them, what each one's header
states of its serving, and the old fold's calls on each with their operand views.

Run from the repository root as ``python tests/adapters/vllm2/fixtures/make_recordings.py RECORDINGS FOLDS``:
RECORDINGS is the directory of the recorded logs (``*.jsonl.gz``), FOLDS that of the old fold's frozen output on them
(``*.fold.json``). A dispatcher op with an op inside it is not reported, its insides are; a tensor argument is named by
its schema, a result ``return`` or ``return.i``."""

from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

NAMES = ("glm53_tp8_moe_l3.rank0", "qwen3_235b_a22b_tp8_moe_l47.rank0", "qwen3_235b_a22b_tp8_moe_l47.rank7",
         "qwen3_30b_a3b_tp2_moe_l24.rank0")


def storage(v):
    return list(v["$v"][:5]) if isinstance(v, dict) and "$v" in v else None


def constant(v):
    if isinstance(v, bool | int | str):
        return v
    if isinstance(v, float):
        return repr(v)
    if v is None or isinstance(v, dict):
        return None
    return repr(v)


def schema_names(schema):
    inside = schema[schema.index("(") + 1:schema.rindex(") ->")]
    names, depth, part = [], 0, ""
    for ch in inside + ",":
        if ch == "," and depth == 0:
            if part.strip() not in ("*", ""):
                names.append(part.strip().split("=")[0].split()[-1])
            part = ""
            continue
        depth += ch in "([" and 1 or 0
        depth -= ch in ")]" and 1 or 0
        part += ch
    return names


def observed(path):
    events = [json.loads(line) for line in gzip.open(path, "rt")]
    parents = {e["parent"] for e in events if e["$e"] in ("DispatchEnter", "TritonLaunch")}
    exits = {e["id"]: e.get("outs") for e in events if e["$e"] == "DispatchExit"}
    steps, starts = {}, {}
    for e in events:
        if e["$e"] == "StepStart":
            starts[e["step"]] = {k: e.get(k) for k in ("rows", "positions", "seq_lens", "slot_mapping", "block_tables")}
        if e["$e"] == "DispatchEnter" and e["id"] not in parents:
            names = schema_names(e["schema"])
            args, consts = {}, {}
            for name, v in [*zip(names, e["args"], strict=False), *e["kwargs"].items()]:
                if storage(v) is not None:
                    args[name] = storage(v)
                elif constant(v) is not None:
                    consts[name] = constant(v)
            outs = exits[e["id"]]
            outs = [outs] if isinstance(outs, dict) else outs or []
            for i, v in enumerate(outs):
                if storage(v) is not None:
                    args["return" if len(outs) == 1 else f"return.{i}"] = storage(v)
            op = {"event": e["id"], "symbol": e["op"], "entry": "dispatcher", "constants": consts, "warps": None,
                  "grid": [], "arguments": args, "module": e.get("module")}
        elif e["$e"] == "TritonLaunch":
            op = {"event": e["id"], "symbol": e["fn"], "entry": "triton", "constants": e.get("constexprs", {}),
                  "warps": e.get("num_warps"), "grid": e.get("grid", []), "module": e.get("module"),
                  "arguments": {k: storage(v) for k, v in e["args"].items() if storage(v) is not None}}
        else:
            continue
        steps.setdefault(e["step"], []).append(op)
    return {str(k): {"start": starts.get(k), "observed": v} for k, v in sorted(steps.items())}


def header(path):
    """The serving the recording's header states: the vLLM commit, the card, the ranks, the environment and engine."""
    with gzip.open(path, "rt") as f:
        profile = json.loads(f.readline())["profile"]
    kwargs = profile["engine_kwargs"]
    return {"vllm": profile["vllm"]["commit"], "gpu": profile["gpu"]["name"],
            "compute_capability": profile["gpu"]["compute_capability"], "sms": profile["gpu"]["multi_processor_count"],
            "world": profile["parallelism"]["tensor_parallel_size"], "quantization": profile["quantization"],
            "environment": profile["engine_flags"], "engine": {k: kwargs[k] for k in ("moe_backend",) if k in kwargs},
            "enforce_eager": kwargs["enforce_eager"], "model": profile["model"]["repo"]}


def operand(x):
    if x is None:
        return None
    kind = x["__type__"]
    if kind in ("PerRow", "Shared"):
        v = x["view"]
        return {"view": [v["alloc"], v["offset"], v["shape"], v["strides"], v["dtype"]]}
    if kind in ("Gather", "GatherMany"):
        v = x["view"]
        return {"view": [v["alloc"], v["offset"], v["shape"], v["strides"], v["dtype"]], "rows": x["indices"]}
    return {"constant": kind}


def fold(path):
    doc = json.loads(Path(path).read_text())
    out = {}
    for st in doc["steps"]:
        calls = []
        for r in st["resolutions"]:
            for p in r["parts"]:
                if "compute" in p:
                    calls.append({"id": p["compute"]["id"], "ports": p["compute"]["ports"], "rows": p["rows"],
                                  "events": p["consumed"], "inputs": [operand(x) for x in p["operands"]],
                                  "outputs": [operand(x) for x in p["outputs"]]})
        out[str(st["step"])] = calls
    return out


def main(recordings: Path, folds: Path) -> None:
    doc = {name: {"header": header(recordings / f"{name}.jsonl.gz"), "steps": observed(recordings / f"{name}.jsonl.gz"),
                  "fold": fold(folds / f"{name}.fold.json")} for name in NAMES}
    target = Path(__file__).with_name("recordings.json")
    target.write_text(json.dumps(doc, sort_keys=True, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
