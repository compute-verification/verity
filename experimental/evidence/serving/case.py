"""The recorded runs, and for each the circuit read off its schedule: the model gates its rows performed. `compare` holds the
unrolled circuit, and its named calls, to that. It never sees the program run."""
import contextlib, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "../../..")
sys.path[:0] = [HERE, f"{ROOT}/adapters/vllm", f"{ROOT}/integrations/program", ROOT]
from verity_program import frontend
from verity_vllm.mirror import scheduler
from verity_vllm.mirror.case import config, interfaces, lengths, load, part, prepare, room, with_model
LAKE = os.path.join(HERE, "../../.lake")
BIN, OUT = LAKE + "/build/bin/serving", LAKE + "/serving"
os.makedirs(OUT, exist_ok=True)
MODEL = {"embed", "kv", "attn0", "attn", "mlp", "sample"}
CALLS = ("step", "row", "token", "layer")


def recorded(name):
    return json.load(open(f"{HERE}/recorded/{name}.json"))


def program(run):
    """The registered file. It depends on the settings and on nothing else about the run."""
    return frontend.write(scheduler.FAMILY, scheduler.registered(config(run)))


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


