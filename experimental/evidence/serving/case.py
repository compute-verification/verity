"""From a recorded vLLM run: the program's inputs and advice, and the circuit read off the trace.

This file never sees the program's execution. It reads which rows vLLM ran (the adapter's step trace) and
writes (1) the advice string in the order the program asks for it and (2) the model gates those rows
performed. `compare` holds the unrolled circuit, and its named calls, to (2).
"""
import contextlib, dataclasses, itertools, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "../../../integrations/program")]
import numpy as np
import scheduler
from verity_program import frontend
LAKE = os.path.join(HERE, "../../.lake")
BIN, OUT = LAKE + "/build/bin/serving", LAKE + "/serving"
os.makedirs(OUT, exist_ok=True)
STEPS = 32  # what a registered program holds unless its settings say otherwise
MODEL = {"embed", "kv", "attn0", "attn", "mlp", "sample"}
CALLS = ("step", "row", "token", "layer")


def recorded(name):
    return json.load(open(f"{HERE}/recorded/{name}.json"))


def load(run):
    recs = run["trace"]
    arrive = [r for r in recs if r["kind"] == "arrive"]
    steps = sorted((r for r in recs if r["kind"] == "step"), key=lambda r: r["step"])
    assert [s["step"] for s in steps] == list(range(len(steps))) and len(steps) <= room(run)
    return arrive, steps


def room(run):
    """The steps its program holds, whatever the run needs."""
    return run.get("steps", STEPS)


def config(run):
    return scheduler.Config(steps=room(run), noise=run["vocab"] if run.get("random") else 0, prefix=run.get("prefix", False), cut="cut" in run, min_p="min_p" in run, penalties="penalties" in run, spec=tuple(run.get("spec", ())), processors=run["vocab"] if "processors" in run else 0,
                            logprobs=run.get("top", 0), **{k: run[k] for k in (
        "requests", "positions", "layers", "budget", "max_running", "blocks", "block_size", "threshold")})


def drawn(run):
    """For each request, its temperature's bits and the noise rows of its samples in order, padded to the capacity.
    A step whose rows all sample greedily draws no noise."""
    arrive, steps = load(run)
    rows = {a["request"]: [] for a in arrive}
    for s, noise in zip(steps, run["noise"], strict=True):
        for at, (r, _, _) in enumerate(s["rows"]):
            if s["emitted"].get(r):
                rows[r].append(noise[at] if noise else [0] * run["vocab"])
    blank, f32 = [0] * run["vocab"], lambda x: int(np.array(x, np.float32).view(np.uint32))
    cut = [[k, f32(p)] for k, p in run["cut"]] if "cut" in run else [[]] * len(arrive)
    cut = [kp + [f32(m)] for kp, m in zip(cut, run["min_p"])] if "min_p" in run else cut
    out = [[f32(t), *[x for row in rows[a["request"]] + [blank] * (run["positions"] - len(rows[a["request"]])) for x in row], *kp]
           for a, t, kp in zip(arrive, run["temperatures"], cut)]
    return out + [[0] * (1 + run["positions"] * run["vocab"] + len(cut[0]))] * (run["requests"] - len(arrive))


def program(run):
    """The registered file. It depends on the settings and on nothing else about the run."""
    return frontend.write(scheduler.FAMILY, scheduler.registered(config(run)))


def word(n, w):
    assert n < 2 ** w
    return format(n, f"0{w}b")


def lengths(arrive):
    return [a["prompt_len"] for a in arrive], [a["prompt_len"] + a["sampling"]["max_tokens"] for a in arrive]


def advice(run):
    """Arrivals by step, two lengths per request, and one stop bit per sample. Nothing else."""
    arrive, steps = load(run)
    w, index = config(run).width, {a["request"]: i for i, a in enumerate(arrive)}
    known, limit = lengths(arrive)
    finished = {index[r]: s["step"] for s in steps for r in s["finished"] if s["finished"][r]["reason"] == "stop"}
    out, seen = [], set()
    for t in range(room(run)):
        for i in range(run["requests"]):
            if i in seen:
                continue
            here = i < len(arrive) and arrive[i]["before_step"] <= t
            out.append("1" if here else "0")
            if here:
                seen.add(i)
                out += [word(known[i], w), word(limit[i], w)]
        for r, _, _ in steps[t]["rows"] if t < len(steps) else ():
            for k in range(steps[t]["emitted"].get(r, 0)):  # more than one with drafts accepted
                out.append("1" if finished.get(index[r]) == t and k == steps[t]["emitted"][r] - 1 else "0")
    return "".join(out)


def circuit(run):
    """The model gates vLLM's rows performed, each with the gates its operands come from.
    Also the range of gates in each step, row, token and layer."""
    arrive, steps = load(run)
    index = {a["request"]: i for i, a in enumerate(arrive)}
    gates, known, calls = [], lengths(arrive)[0], {k: [] for k in CALLS}
    token = {(i, p): ["prompt", i, p] for i, n in enumerate(known) for p in range(n)}
    kv = {}

    def gate(op, *args):
        gates.append([op, *args])
        return len(gates) - 1

    @contextlib.contextmanager
    def call(name):
        start = len(gates)
        yield
        calls[name].append([start, len(gates)])

    def layer(i, p, k, x):
        kv[i, k, p] = gate("kv", x, p)
        acc = gate("attn0", x)
        for j in range(p, -1, -1):
            acc = gate("attn", acc, x, kv[i, k, j])
        return gate("mlp", acc, x)

    def row(i, start, n, emitted):
        for p in range(start, start + n):
            with call("token"):
                x = gate("embed", token[i, p])
                for k in range(run["layers"]):
                    with call("layer"):
                        x = layer(i, p, k, x)
        if start + n == known[i]:
            token[i, known[i]] = gate("sample", x)
            known[i] += 1
            assert emitted == 1, "vLLM did not sample where a request's known tokens end"
        else:
            assert not emitted, "a partial prefill emitted a token"
    for s in steps:
        with call("step"):
            # Exactly the runner's row order, as recorded.
            for r, start, n in s["rows"]:
                with call("row"):
                    row(index[r], start, n, s["emitted"].get(r))
    calls["step"] += [[len(gates)] * 2] * (room(run) - len(steps))  # the steps after the run do nothing
    return gates, calls


def model_gates(run, result):
    """The unrolled circuit's model gates, renumbered, with positions read from the control part.
    Also the range of model gates each named call covers."""
    l = run["positions"]
    number = {i * (l + 3) + p: ["prompt", i, p] for i in range(run["requests"]) for p in range(l)}
    words, out, before = {}, [], [0] * result["inputs"]
    counts = {"control": 0, "tests": 0, "model": 0}
    for e in result["events"]:
        if e[0] != "gate":
            counts["tests"] += e[0] == "test"
            continue
        _, k, op, *args = e
        assert k == len(before)
        before.append(len(out))
        if isinstance(op, str) and op in MODEL:
            counts["model"] += 1
            refs = [number.get(a, a) for a in args]
            if op == "kv":
                refs[1] = words[args[1]]
            number[k] = len(out)
            out.append([op, *refs])
            continue
        counts["control"] += 1
        # The control gates that determine positions depend only on constants and advice.
        name, param = op if isinstance(op, list) else (op, None)
        v = [words.get(a) for a in args]
        words[k] = (param if name == "const" else None if None in v else
                    {"add": lambda: v[0] + v[1], "sub": lambda: max(0, v[0] - v[1]), "min": lambda: min(v), "and": lambda: min(v),
                     "lt": lambda: int(v[0] < v[1]), "eq": lambda: int(v[0] == v[1]),
                     "ceilDiv": lambda: -(-v[0] // param), "bit": lambda: v[0] >> param & 1}[name]())
    before.append(len(out))
    calls = {n: [[before[c["start"]], before[c["stop"]]] for c in result["calls"] if c["name"] == n] for n in CALLS}
    return out, calls, counts


def samples(run):
    """Each request's prefixes and the token vLLM sampled after each. Refuse two answers to one prefix."""
    table = {}
    for prompt, out in zip(run["prompts"], run["outputs"]):
        for t in range(len(out)):
            key = tuple(prompt + out[:t])
            assert table.setdefault(key, out[t]) == out[t], "one prefix sampled two tokens"
    return [[list(k), v] for k, v in table.items()]


def prepare(run):
    """The inputs and advice for the program. Unused requests are empty and never arrive."""
    arrive, steps = load(run)
    known, limit = lengths(arrive)
    q, l = run["requests"], run["positions"]
    spare = [0] * (q - len(arrive))
    extra = drawn(run) if run.get("random") else [[]] * q
    if "penalties" in run:
        f32 = lambda x: int(np.array(x, np.float32).view(np.uint32))
        extra = [d + [f32(x) for x in p] for d, p in zip(extra, run["penalties"] + [(1.0, 0.0, 0.0)] * len(spare))]
    if "processors" in run:
        f32 = lambda x: int(np.array(x, np.float32).view(np.uint32))
        extra = [d + [least, *map(f32, bias)] for d, (least, bias) in zip(extra, run["processors"] + [(0, [0.0] * run["vocab"])] * len(spare))]
    inputs = [x for p, n, m, d in zip(run["prompts"] + [[] for _ in spare], known + spare, limit + spare, extra)
              for x in [*p, *[0] * (l - len(p)), n, m, run["eos"], *d]]
    inputs += [i < len(arrive) and arrive[i]["before_step"] <= t for t in range(room(run)) for i in range(q)]
    # Ask for the last layer of the last token of the last row of the last step.
    rows = steps[-1]["rows"]
    return {**dataclasses.asdict(config(run)), "inputs": inputs,
            "owners": [i if p < l else None for i in range(q) for p in range(l + 3 + len(extra[i]))],
            # The most tokens each request can generate. A stop position is at most this.
            "limits": [a["sampling"]["max_tokens"] for a in arrive] + spare,
            # The first stop token among each request's outputs, counting from one. Zero is none.
            "stops": [o.index(run["eos"]) + 1 if run["eos"] in o else 0 for o in run["outputs"]] + spare,
            # Children of one request share a prompt and draw different tokens, which a model that only looks up samples
            # cannot do. A program that holds the model needs none.
            "samples": [] if "parallel" in run else samples(run), "advice": advice(run),
            "find": [["step", len(steps) - 1], ["row", len(rows) - 1], ["token", rows[-1][2] - 1], ["layer", run["layers"] - 1]]}


def with_model(run, weights):
    """The case for a program that holds the model too. Its advice is the tokens vLLM sampled and the experts its layers
    chose, and nothing else. They come in the order of the program's tests: row by row, token by token, layer by layer."""
    said, advice, scores, rings = {a["request"]: iter(o) for a, o in zip(load(run)[0], run["outputs"])}, [], [], []
    choice = lambda k, of: word(k, (of - 1).bit_length()) if of > 1 else ""
    for at, (s, made) in enumerate(zip(load(run)[1], run["made"], strict=True)):
        tokens, rows = iter(range(len(made["hidden"]))), iter(made["scores"])
        drafted = run["drafted"][at] if "drafted" in run else {}
        for r, _, n in s["rows"]:
            # Rows that sample nothing are scored too. A row with drafts is scored after each of them as well.
            scored = [next(rows) for _ in range(1 + drafted.get(r, 0))]
            for t in itertools.islice(tokens, n):
                advice += [choice(k, of) for of, chosen in made["experts"] for k in chosen[t]]
            for score in scored[:s["emitted"].get(r, 0)]:
                advice.append(choice(next(said[r]), run["vocab"]))
                scores.append(score)
        assert next(rows, None) is None
    for p, o in zip(run["prompts"], run["outputs"]):
        # A ring ends turned to the last token, which was sampled and never computed.
        ring, at = [*p, *o, *[0] * (run["positions"] - len(p) - len(o))], len(p) + len(o) - 1
        rings += ring[at:] + ring[:at]
    rings += [0] * run["positions"] * (run["requests"] - len(run["prompts"]))
    covered = [1] if run.get("prefix") else []  # the run is one the program covers
    if "logprobs" in run:  # each sample's record, in a ring turned to the next
        f32 = lambda x: int(np.array(x, np.float32).view(np.uint32))
        n, size = run["top"], 2 + 2 * run["top"]
        for o, each in zip(run["outputs"], run["logprobs"]):
            records = []
            for token, at in zip(o, each):
                mine, = [e for e in at if e[0] == token]
                records.append([f32(mine[1]), mine[2], *[x for t, v, k in sorted(at, key=lambda e: e[2])[:n] for x in (t, f32(v))]])
            records += [[0] * size] * (run["positions"] - len(records))
            covered += [x for r in records[len(o):] + records[:len(o)] for x in r]
        covered += [0] * size * run["positions"] * (run["requests"] - len(run["prompts"]))
    if "accounting" in run:  # each step's challenge comes after what is stored, and its answers after the rings
        (blank, last), told = run["accounting"]["blank"], run["accounting"]["steps"]
        weights = [*weights, *(x for s in told for x in s["challenge"]), *[0] * blank * (room(run) - len(told))]
        for s in told:
            covered += [*s["answers"], *[0] * (last - len(s["said"])), *s["said"]]
        covered += [0] * (run["accounting"]["answers"] + last) * (room(run) - len(told))
    return {"inputs": [*weights, *prepare(run)["inputs"]], "unknown": len(weights), "outputs": rings + covered,
            "advice": "".join(advice),
            # What vLLM's model made, in the order of the program's calls.
            "made": [["token", [x for p in run["made"] for x in p["hidden"]]], ["scores", scores]]}


def rows(calls):
    """Tokens in each row of each step, from the paths of the named calls. Also the layers in each token."""
    step, row, token, layer = ([p for t, p in calls if scheduler.FAMILY.tags[t] == n] for n in CALLS)
    within = lambda inner, outer: [p for p in inner if p[:len(outer)] == outer]
    return [[len(within(token, r)) for r in within(row, s)] for s in step], {len(within(layer, t)) for t in token}


def compare(run, result):
    want, spans = circuit(run)
    got, named, counts = model_gates(run, result)
    if want != got:
        k = next((i for i, (a, b) in enumerate(zip(want, got)) if a != b), min(len(want), len(got)))
        print("first difference at model gate", k, want[k:k + 1], got[k:k + 1], len(want), len(got))
    layers = [c for c in result["calls"] if c["name"] == "layer"]
    return {"gates": want == got, "calls": spans == named, "found": bool(layers) and result["found"] == layers[-1]}, counts


if __name__ == "__main__":
    kind, *paths = sys.argv[1:]
    run = json.load(open(paths[0]))
    if kind == "prepare":
        json.dump(prepare(run), open(paths[1], "w"))
        open(paths[2], "wb").write(program(run))
    else:
        same, counts = compare(run, json.load(open(paths[1])))
        print("the unrolled circuit agrees with the recorded rows:", same, counts)
        sys.exit(not all(same.values()))


def interfaces(defs, d):
    """How many wires a named call reads and gives. Each step of its body adds what it makes to what the rest can read."""
    d, steps = defs[d][2], 0
    while defs[d][0] == "let":
        d, steps = defs[d][3], steps + 1
    _, reads, gives, _ = defs[d]
    for _ in range(steps):
        reads = reads[1]
    return frontend.wires_of(reads), frontend.wires_of(gives)


def part(family, program, name, reads, gives):
    """The program's own definition of a named call, as a program by itself. Its size picks it out."""
    defs = frontend.read(program)[1]
    at, = [i for i, d in enumerate(defs) if d[0] == "annotate" and family.tags[d[1]] == name and interfaces(defs, i) == (reads, gives)]
    alone = frontend.reachable(defs, at)
    return frontend.write(family, frontend.build(family, lambda x: frontend.call(alone, (x,), frontend.array(gives), tags=family.tags),
                                                frontend.array(reads)))
