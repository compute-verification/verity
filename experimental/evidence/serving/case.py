"""From a recorded vLLM run: the advice, and the circuit read off the trace.

This file never sees the Lean program's execution. It reads which rows vLLM ran (the adapter's
step trace) and writes (1) the advice string in the order the program asks for it and (2) the
model gates those rows performed. `compare` holds the unrolled circuit to (2).
"""
import json, math, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
LAKE = os.path.join(HERE, "../../.lake")
BIN, OUT = LAKE + "/build/bin/serving", LAKE + "/serving"
os.makedirs(OUT, exist_ok=True)

def recorded(name):
    return json.load(open(f"{HERE}/recorded/{name}.json"))


def load(run):
    recs = run["trace"]
    arrive = [r for r in recs if r["kind"] == "arrive"]
    steps = sorted((r for r in recs if r["kind"] == "step"), key=lambda r: r["step"])
    assert [s["step"] for s in steps] == list(range(len(steps)))
    return arrive, steps


def width(run):
    return int(math.log2(run["positions"])) + 1


def word(n, w):
    assert n < 2 ** w
    return format(n, f"0{w}b")


def advice(run):
    """Arrivals by step, two lengths per request, and one stop bit per sample. Nothing else."""
    arrive, steps = load(run)
    w, index = width(run), {a["request"]: i for i, a in enumerate(arrive)}
    q = run["requests"]
    known = [a["prompt_len"] for a in arrive]
    limit = [a["prompt_len"] + a["sampling"]["max_tokens"] for a in arrive]
    finished = {i: s["step"] for s in steps for r in s["finished"] for i in [index[r]]
                if s["finished"][r]["reason"] == "stop"}
    out, seen = [], set()
    for s in steps:
        for i in range(q):
            if i in seen:
                continue
            here = i < len(arrive) and arrive[i]["before_step"] <= s["step"]
            out.append("1" if here else "0")
            if here:
                seen.add(i)
                out += [word(known[i], w), word(limit[i], w)]
        for r, _, _ in s["rows"]:
            if s["emitted"].get(r):
                assert s["emitted"][r] == 1
                out.append("1" if finished.get(index[r]) == s["step"] else "0")
    return "".join(out)


def circuit(run):
    """The model gates vLLM's rows performed, each with the gates its operands come from."""
    arrive, steps = load(run)
    index = {a["request"]: i for i, a in enumerate(arrive)}
    gates, known, ends = [], [a["prompt_len"] for a in arrive], []
    token = {(i, p): ["prompt", i, p] for i, n in enumerate(known) for p in range(n)}
    kv = {}

    def gate(op, *args):
        gates.append([op, *args])
        return len(gates) - 1
    for s in steps:
        # Exactly the runner's row order, as recorded.
        for r, start, n in s["rows"]:
            i = index[r]
            for p in range(start, start + n):
                x = gate("embed", token[i, p])
                for layer in range(run["layers"]):
                    kv[i, layer, p] = gate("kv", x, p)
                    acc = gate("attn0", x)
                    for j in range(p, -1, -1):
                        acc = gate("attn", acc, x, kv[i, layer, j])
                    x = gate("mlp", acc, x)
            if start + n == known[i]:
                token[i, known[i]] = gate("sample", x)
                known[i] += 1
                gate("eos", token[i, known[i] - 1])
                assert s["emitted"].get(r) == 1, "vLLM sampled where the trace says it did not"
            else:
                assert not s["emitted"].get(r), "a partial prefill emitted a token"
        ends.append(len(gates))
    return gates, ends


def step_ends(run, events):
    """How many model gates the unrolled circuit has performed by the end of each step."""
    model, count, starts = {"embed", "kv", "attn0", "attn", "mlp", "sample", "eos"}, 0, []
    for i, e in enumerate(events):
        # A step opens by setting its token budget, just after the last step's pool and running count.
        if e[0] == "gate" and e[2] == events[3][2] and (
                i == 3 or (events[i-1][2], events[i-2][2]) == ("sub", "add")):
            starts.append(count)
        count += e[0] == "gate" and isinstance(e[2], str) and e[2] in model
    assert len(starts) == sum(r["kind"] == "step" for r in run["trace"]), "steps not found"
    return starts[1:] + [count]


def model_gates(events):
    """The unrolled circuit's model gates, renumbered, with positions read from the control part."""
    number, words, out = {}, {}, []
    model = {"embed", "kv", "attn0", "attn", "mlp", "sample", "eos"}
    counts = {"control": 0, "tests": 0, "model": 0}
    for e in events:
        if e[0] != "gate":
            counts["tests"] += e[0] == "test"
            continue
        _, k, op, *args = e
        if isinstance(op, str) and op in model:
            counts["model"] += 1
            refs = [number[a] if isinstance(a, int) and a in number else a for a in args]
            if op == "kv":
                refs[1] = words[args[1]]
            number[k] = len(out)
            out.append([op, *refs])
            continue
        counts["control"] += 1
        # The control gates that determine positions depend only on constants and advice.
        name, param = op if isinstance(op, list) else (op, None)
        v = [words.get(a) if isinstance(a, int) else None for a in args]
        words[k] = (param if name == "const" else None if None in v else
                    {"add": lambda: v[0] + v[1], "sub": lambda: max(0, v[0] - v[1]), "min": lambda: min(v), "and": lambda: min(v),
                     "lt": lambda: int(v[0] < v[1]), "eq": lambda: int(v[0] == v[1]),
                     "ceilDiv": lambda: -(-v[0] // param), "bit": lambda: v[0] >> param & 1}[name]())
    return out, counts


def samples(run):
    """Each request's prefixes and the token vLLM sampled after each. Refuse two answers to one prefix."""
    table = {}
    for prompt, out in zip(run["prompts"], run["outputs"]):
        for t in range(len(out)):
            key = tuple(prompt + out[:t])
            assert table.setdefault(key, out[t]) == out[t], "one prefix sampled two tokens"
    return [[list(k), v] for k, v in table.items()]


def prepare(run):
    arrive, steps = load(run)
    return {**{k: run[k] for k in ("requests", "positions", "layers", "budget", "max_running", "blocks",
                                   "block_size", "threshold", "prompts", "eos")},
            "steps": len(steps), "limits": [a["prompt_len"] + a["sampling"]["max_tokens"] for a in arrive],
            # The first stop token among each request's outputs, counting from one. Zero is none.
            "stops": [o.index(run["eos"]) + 1 if run["eos"] in o else 0 for o in run["outputs"]],
            "arrivals": [a["before_step"] for a in arrive], "samples": samples(run), "advice": advice(run)}


def compare(run, result):
    want, ends = circuit(run)
    got, counts = model_gates(result["events"])
    same = want == got
    if not same:
        k = next((i for i, (a, b) in enumerate(zip(want, got)) if a != b), min(len(want), len(got)))
        print("first difference at model gate", k, want[k:k + 1], got[k:k + 1], len(want), len(got))
    steps = ends == step_ends(run, result["events"])
    if not steps:
        print("the model gates are divided between steps differently")
    return same and steps, counts


if __name__ == "__main__":
    kind, *paths = sys.argv[1:]
    run = json.load(open(paths[0]))
    if kind == "prepare":
        json.dump(prepare(run), open(paths[1], "w"))
    else:
        same, counts = compare(run, json.load(open(paths[1])))
        print("unrolled model circuit equals the circuit of the recorded rows, step by step:", same, counts)
        sys.exit(not same)
