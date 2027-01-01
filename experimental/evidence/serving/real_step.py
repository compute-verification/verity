"""The kernels of one step of a real configuration on its card, each translated at full size and compared gate by gate.

Usage: real_step.py OUT.json. The step is the one that `test_glm_step.py` plans with the older adapter's recorded rules:
GLM-5.3's settings with seven layers on one sm_103a card, a token and five drafts at position 4096. The comparison is
`same.py`'s. Each kernel has a process of its own, with SECONDS and GIGABYTES to do it in. Some have too many inputs to compare,
such as all the weights of a matrix, so the comparison takes the smaller sizes in PART.
"""
import json, os, pathlib, resource, subprocess, sys, tempfile, time
from concurrent.futures import ThreadPoolExecutor
SECONDS, GIGABYTES, AT_ONCE = (int(os.environ.get(k, v)) for k, v in (("STEP_SECONDS", 300), ("STEP_GIGABYTES", 6), ("STEP_AT_ONCE", 2)))
PART = {"Matmul": {"width": 8}, "ScaledMatmul": {"width": 8}, "IndexerLogits": {"keys": 8}, "GatherRows": {"width": 8}, "SparseMlaAttention": {"heads": 1},
        "TokenEmbedding": {"rows": 64}, "ExpertFfn": {"experts": 8, "depth": 256, "width": 128}}
ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / p) for p in (".", "library/circuits", "adapters/vllm", "integrations/program", "tests/adapters/vllm",
                                        "tests/integrations/program", "tools/verity/circuit_check/src")]
sys.setrecursionlimit(100_000)


def planned():
    """The kernels of the step: for each, its circuit, the vLLM call that launches it, and how often it runs."""
    import test_glm_step
    from verity.circuits.defs import bind

    class Planned(Exception):
        pass

    def stop(plans, *_):
        raise Planned(plans)
    test_glm_step.C.circuit = stop  # the plan is enough
    try:
        test_glm_step.emitted(test_glm_step.START)
    except Planned as e:
        plan, = e.args[0]
    found, moves = {}, {}
    for launch in (p.launch for rank in plan.launches for p in rank):
        for c in launch.calls:
            fn = bind(c.definition, **c.statics)
            r = found.setdefault(fn.id, {"fn": fn, "definition": c.definition, "statics": dict(c.statics), "call": launch.signature.symbol, "runs": 0})
            r["runs"] += len(c.rows) if c.rows is not None and c.per_row else 1
        if not launch.calls:
            moves[launch.signature.symbol] = moves.get(launch.signature.symbol, 0) + 1
    return found, moves


def one(index):
    """Translate and compare one kernel."""
    import same, library as recorded
    from circuit_check import sidecars, targets
    from verity.circuits.defs import bind
    from verity_program import frontend, library
    resource.setrlimit(resource.RLIMIT_AS, (GIGABYTES << 30,) * 2)
    _, r = list(planned()[0].items())[index]
    targets.load_registries = targets.preload = lambda: None

    def compared(fn):
        sidecars.load_pins = lambda: {"definitions": {fn.id: {"and": 0}}}
        recorded.circuit = lambda name: fn
        with tempfile.NamedTemporaryFile() as f:
            same.main(f.name)
            line = next(x for x in map(json.loads, open(f.name)) if x.get("id") == fn.id)
        return {"same": False, **{k: line[k] for k in ("same", "why", "gates", "error") if k in line}}
    fn, statics = r["fn"], r["statics"]
    part = PART.get(fn.id.split("_v")[0], {})
    found = compared(bind(r["definition"], **statics | part)) | ({"compared at": part} if part else {})
    print("RESULT", json.dumps(found), flush=True)
    print("RESULT", json.dumps(found | {"bytes": len(frontend.write(*library.translate(fn)))}), flush=True)


def main(path):
    found, moves = planned()

    def run(i):
        start = time.time()
        try:
            p = subprocess.run([sys.executable, "-B", __file__, "--one", str(i)], capture_output=True, text=True, timeout=SECONDS)
            out, why = p.stdout, (p.stderr.strip().splitlines() or [""])[-1][:150] if p.returncode else None
        except subprocess.TimeoutExpired as e:
            out, why = (e.stdout or b"").decode(), f"not done in {SECONDS} s"
        lines = [x[7:] for x in out.splitlines() if x.startswith("RESULT ")]
        return (json.loads(lines[-1]) if lines else {}) | ({"why": why} if why else {}), round(time.time() - start)
    with ThreadPoolExecutor(AT_ONCE) as pool:
        for (name, r), (got, seconds) in zip(found.items(), pool.map(run, range(len(found)))):
            for k in ("fn", "definition", "statics"):
                del r[k]
            r |= got
            print(seconds, name[:90], {k: v for k, v in got.items() if k != "gates"}, flush=True)
    json.dump({"kernels": found, "no arithmetic": moves}, open(path, "w"), indent=1)
    print(sum(r.get("same", False) for r in found.values()), "of", len(found), "the same, gate by gate;", sum("bytes" in r for r in found.values()), "translated at full size")


if __name__ == "__main__":
    one(int(sys.argv[2])) if sys.argv[1] == "--one" else main(sys.argv[1])
