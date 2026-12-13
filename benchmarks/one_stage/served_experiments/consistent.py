"""Each wired port's public table against its writer's: through each unit's ref (`wiring.strings`), the b || c it reads is
its writer's output row at the leaf its wire gives (`Binding.reads`); and the header's sparse narrowing
(`flock_inputs.read_rows`) reads the body's tables and refs whole. Python, no circuit."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "/agent/repos/verity/benchmarks/prove_path")
sys.path.insert(0, "/agent/repos/verity/benchmarks/one_stage")
import records_audit as RA  # noqa: E402
import served_small as SM  # noqa: E402
from verity.commitments.periods import flock_inputs as FI, wiring as WI  # noqa: E402

d = Path(sys.argv[1]) / "window"
mine, doc, _sets = RA.verifier_window(d, SM.RULE, None)
win = json.loads((d / "window.json").read_text())
publics = {m.key: (d / f"m{k}-public.bin").read_bytes() for k, m in enumerate(mine.members)}
ok = bad = 0
for k, m in enumerate(mine.members):
    for w in m.wired:
        tree = np.concatenate([WI.strings(publics, wm, w.out) for wm in mine.chunks[w.writer]])
        got = WI.strings(publics, m, w.port)
        if got is not None and np.array_equal(got, tree[mine.reads(m, w.port)]) and len(tree) == dict(m.tables)[w.port]:
            ok += 1
        else:
            bad += 1
            print("MISMATCH", k, m.key, w.port)
    mem = win["members"][k]
    if mem.get("shared_rows"):
        entries = {p: {"positions": list(range(int(n))), "paths": [""] * int(n)} for p, n in mem["shared_rows"].items()}
        FI.read_rows(entries, {**mem, "name": m.key}, publics[m.key], keyed=())
print("wired ports consistent", ok, "inconsistent", bad)
