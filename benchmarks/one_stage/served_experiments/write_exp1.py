"""Experiment 1: `served_small.write` with each weight a value of the circuit (listed beside the scan state in its
Registered.values, so the record registers it) and committed under the window's own program digest."""
import dataclasses
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, "/agent/repos/verity/benchmarks/one_stage")
import served_small as SM  # noqa: E402


def write(d: Path, built: tuple[Any, Any], run_inputs: bool) -> int:
    from verity.circuits.codec import program_digest
    from verity.commitments.periods import rows as CS
    from verity.protocols.run import schemes
    from verity_vllm.program.predict import scan_state as SS
    from verity_vllm.program.predict import window_record as WREC
    from verity_vllm.program.predict import window_rows as WR

    SR = schemes.catalog("network-attester", "scan_state_rows")
    w, cls = built
    low = dataclasses.replace(w.low, circuit=dataclasses.replace(w.low.circuit, run_inputs=True)) if run_inputs else w.low
    reg = low.circuit.registered
    weights = tuple(sorted(w.values))
    reg = dataclasses.replace(reg, values=(*weights, *reg.values))
    low = dataclasses.replace(low, circuit=dataclasses.replace(low.circuit, registered=reg))
    prog = program_digest(low.circuit.program()[0])
    print("window program", prog[:16], "weights' registration program", {v.program[:16] for v in w.values.values()},
          flush=True)
    values = {p: CS.registered(prog, p, v.rows.words, os.urandom(len(v.rows) * CS.SALT_BYTES), keep_rows=True,
                               schema=v.schema) for p, v in sorted(w.values.items())}
    heads = [([occ, lp, *ids], m) for occ, lp, m, ids in SM.lanes(cls)]
    state = WR.state_value(prog, cls, SR.standin_rows(cls, heads), window=SM.RUN)
    _rows, win = WREC.commit(low, cls, w.slots, {**values, SS.SCAN_STATE: state}, SM.RUN,
                             WREC.window_design(SM.RULE, low.circuit), SM.MEMBER_UNITS, None, d / "window", 0,
                             strings=WR.leaf_strings, workers=1, lap=lambda _step: None)
    (d / "registered.json").write_text(json.dumps([{"program": prog, "values": {p: v.entry() for p, v in values.items()}}]))
    return len(win.window.members)


if __name__ == "__main__":
    out = Path(sys.argv[1])
    forms = sys.argv[2:] or list(SM.FORMS)
    t = time.time()
    built = SM.build()
    for form in forms:
        dd = out / form
        dd.mkdir(parents=True, exist_ok=True)
        try:
            print(form, "members", write(dd, built, SM.FORMS[form]), round(time.time() - t), flush=True)
        except Exception as e:  # noqa: BLE001
            import traceback
            traceback.print_exc()
            print(form, "REFUSED", type(e).__name__, str(e)[:2000], flush=True)
