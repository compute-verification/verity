"""What must hold of a run of vLLM and its program, whatever the model, the setting or the protocol.

    check.py                  the invariants, each once, on the smallest recorded run that shows it. Run it before every push
    check.py NAME ...         replay these recorded runs in Lean: each is one feature of vLLM
    check.py all              replay every recorded run

Run from `experimental/`, after `lake build serving serving-model program-values`. vLLM is not needed: `recorded/` holds what it
did. To add an invariant, write a function whose first line states it. To try a model, use `harness.py`, and do not add a check.
"""
import array, glob, json, os, resource, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, os.path.dirname(__file__))
import case
from verity_program import constructions, frontend, lean
from verity_program.gates import scalars
from case import BIN, HERE, OUT, recorded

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


def file(program):
    return open(f"{HERE}/recorded/{program}.bin", "rb").read()


def weights(name):
    return array.array("I", open(f"{HERE}/recorded/{name}.weights", "rb").read()).tolist()


def cases(name):
    """A recording's runs, as Lean takes them. All are runs of its one program."""
    run = recorded(name)
    return [{**case.with_model(r, weights(name)), **({"ports": r["ports"]} if "ports" in r else {})} for r in run.get("runs", [run])]


def replay(name):
    """Lean's run of the recorded program has every token, hidden number, score, answer and kernel value that vLLM had, and the
    advice alone unrolls to its circuit."""
    if not os.path.exists(f"{HERE}/recorded/{name}.weights"):  # a schedule without a model's numbers
        return positive(name)[0]
    return all(map(lean.exact, lean.check(file(name), cases(name))))


def fixed():
    """The program is fixed before the run: one file serves runs of different lengths."""
    a, b = recorded("batching"), recorded("stops")
    return case.program(a) == case.program(b) and len(case.load(a)[1]) != len(case.load(b)[1]) and replay("stops")


def equal():
    """The program computes what vLLM did, bit for bit, with accounting in it, and its advice alone gives the circuit."""
    return replay("accounted-both")


def caught():
    """A wrong bit is caught, in an output or in one kernel's values, and so is wrong advice."""
    (output,), (kernel,), (advice,) = (cases("accounted-plain") for _ in range(3))
    output["outputs"][0] ^= 1
    kernel["ports"][len(kernel["ports"]) // 2][1][1][0] ^= 1
    advice["advice"] = str(1 - int(advice["advice"][0])) + advice["advice"][1:]
    a, b, c = lean.check(file("accounted-plain"), [output, kernel, advice])
    return a["wrong"] == 1 and not b["wrong"] and len(b["kernels that differ"]) == 1 and not c["unrolls to the same circuit"]


def causal():
    """A step's challenge changes that step's answers, and nothing before it."""
    run, (c,) = recorded("accounted-both"), cases("accounted-both")
    (each, last), rings = run["accounting"]["blank"], run["requests"] * run["positions"]
    size, changed = run["accounting"]["answers"] + last, list(c["inputs"])
    step = lambda out, t: out[rings + t * size:rings + (t + 1) * size]
    changed[len(weights("accounted-both")) + 3 * each] ^= 1  # a word of step 3's challenge
    out = lean.execute(file("accounted-both"), [changed], len(c["outputs"]))[0]["outputs"]
    return [step(out, t) == step(c["outputs"], t) for t in range(4)] == [True] * 3 + [False]


def released():
    """Under network accounting the batches follow from the certified releases: the same ones give vLLM's run, and a later one does not."""
    run, (c,), (late,) = recorded("accounted-network"), cases("accounted-network"), cases("accounted-network")
    late["inputs"][1 - run["requests"]] += 100_000  # the second request's, one bucket
    a, b = lean.check(file("accounted-network"), [c, late])
    return lean.exact(a) and not lean.exact(b)


def supplied():
    """The accounted kernels in the program are the constructions' own programs."""
    program = file("accounted-both")
    family, defs = scalars(recorded("accounted-both")["tags"]), frontend.read(program)[1]
    for name, call in (("forced read", constructions.read), ("forced matmul", constructions.multiply)):
        found = {case.interfaces(defs, i) for i, d in enumerate(defs) if d[0] == "annotate" and family.tags[d[1]] == name}
        for reads, gives in found:
            n = 16 if name == "forced read" else gives // 2
            k = 16 if name == "forced read" else reads // (2 + 2 * n)
            ours = frontend.build(family, lambda *x: call(*x), *map(frontend.array, (k * n, k * n, k) if name == "forced read" else (k, k * n) * 2))
            if not same(*(case.part(family, p, name, reads, gives) for p in (program, frontend.write(family, ours)))):
                return False
        if not found:
            return False
    return True


def same(*programs):
    """The same program, however its definitions are ordered."""
    known, ends = {}, set()
    for p in programs:
        at = []
        for d in frontend.read(p)[1]:
            at.append(known.setdefault(repr([at[x] if j in frontend.inside(d) else x for j, x in enumerate(d)]), len(known)))
        ends.add(at[-1])
    return len(ends) == 1


INVARIANTS = [equal, causal, released, caught, fixed, supplied]
RUNS = sorted(os.path.basename(p)[:-5] for p in glob.glob(f"{HERE}/recorded/*.json") if '"trace"' in open(p).read())


def main(names):
    jobs = {" ".join(f.__doc__.split()): f for f in INVARIANTS} if not names else {n: lambda n=n: replay(n) for n in (RUNS if names == ["all"] else names)}

    def one(what, check):
        start = time.time()
        good = check()
        print("ok  " if good else "FAIL", f"{time.time() - start:5.1f} s ", what, flush=True)
        return good
    with ThreadPoolExecutor(4) as pool:
        return not all(list(pool.map(one, jobs, jobs.values())))


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
