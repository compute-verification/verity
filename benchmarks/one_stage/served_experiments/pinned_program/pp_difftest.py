"""Lean against Python on the registration and caller ports, with W pinned at its record root and every pinned-program change."""
import copy
import json
import sys
from pathlib import Path

T = Path("/agent/repos/verity/tests/verity/protocols/proof/spot/verifier/lean")
sys.path[:0] = [str(T), str(T.parent)]
import test_difftest as TD  # noqa: E402
import verity_difftest as D  # noqa: E402

pp_change = TD.SUPPLIED[7]
seen = {}
for port in (TD.REGISTRATION, TD.CALLER):
    with D.Server(port.argv()) as s:
        for setup in TD.REGISTERED_SETUPS:
            for values in setup.values[:2]:
                a = TD._v2_audit(setup, values)
                w = next((e for e in a["record"]["registered"] if e["value"] == "W"), None)
                if w is None:
                    continue
                for x in range(10):
                    b = copy.deepcopy(a)
                    b["params"]["pinned"] = {"W": w["root"]}
                    pp_change(b, x)
                    for rec_domain in (None, "f0"):
                        c = copy.deepcopy(b)
                        if rec_domain:
                            import verity.commitments.registered_value as RV
                            c["record"]["registered"] = [
                                {**e, "domain": RV.domain("f0" * 64, "W", e["words"], e["leaves"], e.get("bits", 16)).domain_id.hex()}
                                if e["value"] == "W" else e for e in c["record"]["registered"]]
                        kind, out = D.replay(port, json.loads(json.dumps(TD._REGISTRATION_OF(c))), s)
                        key = (port.fn if hasattr(port, "fn") else "caller", x, rec_domain,
                               kind, tuple(json.loads(out)["codes"]) if kind == "output" and "codes" in json.loads(out) else out[:60])
                        seen[key] = seen.get(key, 0) + 1
for k, n in sorted(seen.items(), key=str):
    print(n, k)
