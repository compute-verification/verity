"""Check every recorded run, then check that wrong inputs fail. Usage, from `experimental/`: python3 evidence/serving/check.py

Build first with `lake build serving`. `recorded/` holds what vLLM did, which is not regenerated here.
"""
import copy, json, os, resource, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, os.path.dirname(__file__))
import case
from case import BIN, OUT, recorded

RUNS = ["batching", "stops", "chunked", "capped", "preempt"]
soft, hard = resource.getrlimit(resource.RLIMIT_STACK)
resource.setrlimit(resource.RLIMIT_STACK, (hard, hard))


def unroll(name, c):
    """What Core unrolled, or None when the advice is refused."""
    if os.path.exists(f"{OUT}/{name}.out.json"):
        os.remove(f"{OUT}/{name}.out.json")  # never read an earlier result
    json.dump(c, open(f"{OUT}/{name}.case.json", "w"))
    p = subprocess.run([BIN, f"{OUT}/{name}.case.json", f"{OUT}/{name}.out.json"],
                       capture_output=True, text=True)
    if "the advice was refused" in p.stderr:
        return None
    assert os.path.exists(f"{OUT}/{name}.out.json"), p.stderr
    return {**json.load(open(f"{OUT}/{name}.out.json")), "line": p.stdout.strip()}


def positive(name):
    run = recorded(name)
    out = unroll(name, case.prepare(run))
    if out is None:
        return False, f"{name}: the advice was refused"
    same, counts = case.compare(run, out)
    found = {"Core's unrolling is the recorded rows, in vLLM's order": same,
             "Core's execution is the same circuit": out["execution_equals_unrolling"],
             "the decisions agree": out["decisions_agree"], "stop positions recover the advice": out["stops_recover_the_advice"],
             "every changed stop position is caught": out["changed_stops_accepted"] == 0}
    return all(found.values()), f"{name}: " + "; ".join(k if v else "NOT " + k for k, v in found.items()) + f" {counts} {out['line']}"


def reject(name, change):
    run = recorded("chunked")
    out = unroll("negative-" + name.replace(" ", "-"), {**case.prepare(run), **change})
    return out is None or not case.compare(run, out)[0], f"{name} is rejected"


def tampered():
    """Traces that did not happen. Each is compared with the circuit already unrolled for the real one."""
    run = recorded("chunked")
    out = json.load(open(f"{OUT}/chunked.out.json"))
    moved = copy.deepcopy(run)
    steps = [r for r in moved["trace"] if r["kind"] == "step"]
    x = steps[0]["rows"][0]
    y = next(r for r in steps[1]["rows"] if r[0] == x[0])
    x[2] -= 1; y[1] -= 1; y[2] += 1
    yield not case.compare(moved, out)[0], "one token moved to the next step is rejected"
    swapped = copy.deepcopy(run)
    rows = next(r["rows"] for r in swapped["trace"] if r["kind"] == "step" and len(r["rows"]) > 1)
    rows[0], rows[1] = rows[1], rows[0]
    yield not case.compare(swapped, out)[0], "two rows swapped is rejected"


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    a = case.prepare(recorded("chunked"))["advice"]
    k = a.rfind("0", 0, len(a) - 6)
    jobs = [(positive, n) for n in reversed(RUNS)] + [
        (reject, "token budget 7", dict(budget=7)), (reject, "chunk limit 4", dict(threshold=4)),
        (reject, "advice cut", dict(advice=a[:-1])),
        (reject, "advice with one bit flipped", dict(advice=a[:k] + "1" + a[k+1:]))]
    with ThreadPoolExecutor(4) as pool:
        results = [f.result() for f in [pool.submit(*j) for j in jobs]]
    results += tampered()
    for ok, what in results:
        print("ok  " if ok else "FAIL", what)
    sys.exit(not all(ok for ok, _ in results))
