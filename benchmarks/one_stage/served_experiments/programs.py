"""Window program digests of the smallest class's windows under several request sets, as served and with the weights
listed as the circuit's values (Experiment 1)."""
import dataclasses
import sys

sys.path.insert(0, "/agent/repos/verity/benchmarks/one_stage")
sys.path.insert(0, "/agent/repos/verity/tests/adapters/vllm")
import served_small as SM  # noqa: E402
from tests.program.predict import test_window_circuit as TC  # noqa: E402
from tests.program.predict import test_window_rows as TW  # noqa: E402
from verity.circuits.codec import program_digest  # noqa: E402

cls = TC.PROVABLE_CLASS
print("class", cls, "prompt", cls.prompt, "lanes", cls.lanes)
p = cls.prompt
base = SM.lanes(cls)
sets = {"served_small": base,
        "other ids": [(1, 1, 1, [18] + [0] * (p - 1)), *base[1:]]}
if p > 1:
    sets["prompt 2"] = [(1, 2, 1, [17, 18] + [0] * (p - 2)), *base[1:]]
if cls.lanes > 1:
    sets["two requests"] = [base[0], (1, 1, 1, [19] + [0] * (p - 1)), *base[2:]]
sets["max_tokens 2"] = [(1, 1, 2, [17] + [0] * (p - 1)), *base[1:]]
for name, lanes in sets.items():
    try:
        w = TW.served_window(lanes, TC.PROVABLE, cls, TC.PROVABLE_GRAIN)
    except Exception as e:  # noqa: BLE001
        print(name, "not built:", type(e).__name__, str(e)[:200])
        continue
    c = w.low.circuit
    reg = dataclasses.replace(c.registered, values=(*sorted(w.values), *c.registered.values))
    print(f"{name:14s} served {program_digest(c.program()[0])[:16]}  weights-as-values "
          f"{program_digest(dataclasses.replace(c, registered=reg).program()[0])[:16]}  "
          f"registration {sorted({v.program[:16] for v in w.values.values()})}", flush=True)
