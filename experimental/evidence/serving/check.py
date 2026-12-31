"""Check every recorded run, then check that wrong inputs fail. Usage, from `experimental/`: python3 evidence/serving/check.py

Build first with `lake build serving`. `recorded/` holds what vLLM did, which is not regenerated here.
"""
import array, copy, dataclasses, json, os, resource, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, os.path.dirname(__file__))
import case, frontend, scheduler
from case import BIN, HERE, OUT, recorded

RUNS = ["batching", "stops", "chunked", "capped", "preempt"]
soft, hard = resource.getrlimit(resource.RLIMIT_STACK)
resource.setrlimit(resource.RLIMIT_STACK, (hard, hard))


def serving(name, c, program):
    """Run the program file on a case. None when Core refuses the advice."""
    source, file, target = (f"{OUT}/{name}.{end}" for end in ("case.json", "bin", "out.json"))
    if os.path.exists(target):
        os.remove(target)  # never read an earlier result
    json.dump(c, open(source, "w"))
    open(file, "wb").write(program)
    p = subprocess.run([BIN, file, source, target], capture_output=True, text=True)
    if "the advice was refused" in p.stderr:
        return None
    assert os.path.exists(target), p.stderr
    return {**json.load(open(target)), "line": p.stdout.strip()}


def positive(name):
    run = recorded(name)
    out = serving(name, case.prepare(run), case.program(run))
    if out is None:
        return False, f"{name}: the advice was refused"
    same, counts = case.compare(run, out)
    found = {"Core's unrolling is the recorded rows, in vLLM's order": same["gates"],
             "its named calls are the recorded steps, rows, tokens and layers": same["calls"],
             "one layer of one step is found by name": same["found"],
             "Core's execution is the same circuit": out["execution_equals_unrolling"],
             "the decisions agree": out["decisions_agree"], "stop positions recover the advice": out["stops_recover_the_advice"],
             "every changed stop position is caught": out["changed_stops_accepted"] == 0}
    return all(found.values()), f"{name}: " + "; ".join(k if v else "NOT " + k for k, v in found.items()) + f" {counts} {out['line']}"


def reject(name, settings=None, advice=None):
    """The recorded run against another registered program, or with other advice."""
    run = recorded("chunked")
    c = case.prepare(run)
    out = serving("negative-" + name.replace(" ", "-"), {**c, "advice": advice or c["advice"]},
                  case.program({**run, **(settings or {})}))
    return out is None or not all(case.compare(run, out)[0].values()), f"{name} is rejected"


def tampered():
    """Traces that did not happen. Each is compared with the circuit already unrolled for the real one."""
    run = recorded("chunked")
    out = json.load(open(f"{OUT}/chunked.out.json"))
    moved = copy.deepcopy(run)
    steps = [r for r in moved["trace"] if r["kind"] == "step"]
    x = steps[0]["rows"][0]
    y = next(r for r in steps[1]["rows"] if r[0] == x[0])
    x[2] -= 1; y[1] -= 1; y[2] += 1
    same = case.compare(moved, out)[0]
    yield same["gates"] and not same["calls"], "one token moved to the next step has the same gates and is rejected by the calls"
    swapped = copy.deepcopy(run)
    rows = next(r["rows"] for r in swapped["trace"] if r["kind"] == "step" and len(r["rows"]) > 1)
    rows[0], rows[1] = rows[1], rows[0]
    yield not case.compare(swapped, out)[0]["gates"], "two rows swapped is rejected"


def files():
    """The registered file, without running it."""
    a, b = recorded("batching"), recorded("stops")
    lengths = [len(case.load(r)[1]) for r in (a, b)]
    yield case.program(a) == case.program(b) and lengths[0] != lengths[1], (
        f"one registered file serves a run of {lengths[0]} steps and a run of {lengths[1]}")

    def load(name, data, c):
        open(f"{OUT}/{name}.bin", "wb").write(data)
        p = subprocess.run([BIN, "load", f"{OUT}/{name}.bin", *map(str, (c.requests, c.positions, c.steps))],
                           capture_output=True, text=True, timeout=60)
        return p.returncode, p.stdout.strip()
    c, data = case.config(a), case.program(a)
    yield load("tiny", data, c)[0] == 0, f"Core reads the tiny file and writes back the same bytes: {load('tiny', data, c)[1]}"
    yield load("cut", data[:-1], c)[0] == 2, "a file cut short is refused"
    yield load("shape", data, dataclasses.replace(c, positions=2 * c.positions))[0] == 2, "a file for another interface is refused"
    big = scheduler.Config(256, 131072, 80, 10 ** 6, 8192, 256, 10 ** 6, 16, 0)
    code, said = load("large", frontend.write(scheduler.FAMILY, scheduler.registered(big)), big)
    yield code == 0, f"Core reads 256 requests, 131072 positions, 80 layers and a million steps: {said}"


def compute(name, program, cases):
    """Run a program that holds the model's arithmetic. One result for each case."""
    source = f"{OUT}/{name}.json"
    json.dump(cases, open(source, "w"))
    p = subprocess.run([BIN + "-model", f"{HERE}/recorded/{program}.bin", source], capture_output=True, text=True)
    out = [json.loads(l) for l in p.stdout.splitlines()]
    assert len(out) == len(cases) and p.returncode in (0, 1), p.stderr
    good = [r["wrong"] == 0 and r["layers agree"] and r["unrolls to the same circuit"] for r in out]
    assert all(good) == (p.returncode == 0)
    return good, out


def layer():
    """vLLM's layer against the same kernels run in Python, bit for bit, up to a full cache."""
    cases = recorded("layer")
    good, out = compute("layer", "layer", cases)
    yield all(good), f"vLLM's traced layer gives the recorded bits at three cache lengths, in {[r['gates'] for r in out]} gates"
    # The inputs end with 16 cached values of width 8, newest first, then the position and the length. The last case uses 15.
    for name, at in (("weight", 0), ("cached value", -3 - 8 - 3)):
        changed = copy.deepcopy(cases[2:])
        changed[0]["inputs"][at] ^= 1 << 22
        yield not compute("layer-changed", "layer", changed)[0][0], f"a changed {name} changes the layer's result"


def tiny(kind):
    """The scheduler and the model as one program, against the numbers and tokens vLLM had."""
    run, weights = recorded("tiny"), array.array("I", open(f"{HERE}/recorded/tiny.weights", "rb").read())
    c = case.with_model(run, weights)
    if kind == "output":
        c["outputs"][0] ^= 1
    elif kind == "advice":
        c["advice"] = str(1 - int(c["advice"][0])) + c["advice"][1:]
    elif kind == "weight":
        c["inputs"][27 * 16 + 5] ^= 1 << 30  # the embedding of token 27, which is sampled and then read
    elif kind == "hidden number":
        c["layers"][7][3] ^= 1  # the last bit of one number inside the model
    (good,), (r,) = compute(f"tiny-{kind.split()[0]}", "tiny", [c])
    if kind != "real":
        return not good, f"a changed {kind} is caught"
    steps = [[n for _, _, n in s["rows"]] for s in case.load(run)[1]]
    spans = case.rows(r["calls"]) == (steps + [[]] * (case.STEPS - len(steps)), {run["layers"]})
    count = sum(map(len, c["layers"]))
    return good and spans, (f"computing vLLM's Llama gives its {count} hidden numbers bit for bit, its {len(c['advice']) // 6} tokens and its "
                            f"rows: {r['gates']} gates, {r['tests']} tests, {r['advice']} bits of advice")


def replay(what, blocks, change=None, lies=()):
    """vLLM's record of the tiny run, checked one block at a time. Expect these blocks to fail."""
    c = case.with_record(recorded("tiny"), array.array("I", open(f"{HERE}/recorded/tiny.weights", "rb").read()))
    if change:
        change(c)
    source = f"{OUT}/replay-{what.replace(' ', '-')}.json"
    json.dump({**c, "lies": lies}, open(source, "w"))
    p = subprocess.run([BIN + "-replay", f"{HERE}/recorded/tiny.bin", source], capture_output=True, text=True)
    r = json.loads(p.stdout)
    if lies:
        return r["failed"] == [] and all(l["same path"] and l["block"] in l["only this value"] and l["and all that follows"] == [l["block"]]
                                         for l in r["lies"]), f"{what}: only the block that made it fails"
    if blocks:
        return set(r["failed"]) == set(blocks), f"{what} fails {len(blocks)} of {len(r['gates'])} blocks"
    own, *rest = r["gates"]
    return r["failed"] == [] and p.returncode == 0, (
        f"{what} passes in {len(rest)} blocks of at most {max(rest)} gates, from {r['recorded']} recorded numbers. "
        f"The verifier computes the other {own - r['inputs']} gates")


def replays():
    layers = [k for k, vs in enumerate(case.with_record(recorded("tiny"), [])["record"], 1) if len(vs) > 1]
    table, turns, end = 64 * 16, 16 * 8, 16 + 64 * 16  # what comes before the layers' weights

    def token(c):
        c["record"][10][0][1] ^= 1

    def missing(c):
        del c["record"][0][0]

    def weight(c):
        # A value's. At a first position the query does not matter: one entry gets all the attention.
        c["inputs"][table + turns + end + (16 + 8) * 16] ^= 1 << 22
    return [("vLLM's own record", []), ("a changed token", [0, 11], token), ("a missing number", [2], missing),
            ("a changed weight in the first layer", layers[::2], weight),
            ("a forged number with everything after it recomputed", [], None, [(1, 0), (7, 3), (19, 20)])]


if __name__ == "__main__":
    a = case.prepare(recorded("chunked"))["advice"]
    k = a.rfind("0", 0, len(a) // 2)
    jobs = [(tiny, k) for k in ("real", "output", "hidden number", "advice", "weight")] + [(replay, *r) for r in replays()] + [(positive, n) for n in reversed(RUNS)] + [
        (reject, "token budget 7", dict(budget=7)), (reject, "chunk limit 4", dict(threshold=4)),
        (reject, "advice cut", None, a[:-1]), (reject, "advice with one bit flipped", None, a[:k] + "1" + a[k+1:])]
    with ThreadPoolExecutor(4) as pool:
        results = [f.result() for f in [pool.submit(*j) for j in jobs]]
    results += [*tampered(), *files(), *layer()]
    for ok, what in results:
        print("ok  " if ok else "FAIL", what)
    sys.exit(not all(ok for ok, _ in results))
