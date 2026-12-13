"""The checks before the draw, in the verifier's Python copy only (no Lean, no door): the docket (`docket.check`),
each member's header (`members.population_why` against `a5.member_form`'s slices) and a5's `shared_rows` check.
Usage: check.py DIR [--weights]   (DIR holds window/ and registered.json; --weights: give the docket the pinned weights
as registered and pinned)."""
import collections
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path("/agent/repos/verity")
sys.path.insert(0, str(ROOT / "benchmarks" / "prove_path"))
sys.path.insert(0, str(ROOT / "benchmarks" / "one_stage"))
import records_audit as RA  # noqa: E402
import served_small as SM  # noqa: E402
import a5 as A5  # noqa: E402
from verity.commitments.periods import flock_inputs as FI, interface as IF, rows as CS  # noqa: E402
from verity.protocols.proof.spot.verifier.one_stage import docket as DK, members as MB  # noqa: E402


def header_of(wdir: Path, k: int, win: dict, rec: dict, out: Path) -> tuple[dict, int]:
    """Member k's public file under a stand-in circuit whose META is the member's own ports (no door): the header
    `flock_input_files` writes, whose scheme, instances, units.indices and frame_v3 are the circuit's-independent part."""
    mem = win["members"][k]
    meta = {"ports": mem["ports"], "out_ports": mem["out_ports"], "input_ports": mem["input_ports"],
            "row_schemas": mem.get("row_schemas"), "scheme": CS.SCHEME, "vus_per_block": 1, "units_per_vu": 1}
    fc = FI.FlockCircuit(meta, "0" * 128, "0" * 128)
    got = FI.flock_input_files(wdir, k, fc, out, write=("pub",), files=(win, rec))
    p = Path(got["pub"])
    with open(p, "rb") as f:
        h = json.loads(f.readline())
    return h, p.stat().st_size


def main() -> None:
    d = Path(sys.argv[1])
    weights = "--weights" in sys.argv
    wdir = d / "window"
    mine, doc, sets = RA.verifier_window(wdir, SM.RULE, None)
    rec = json.loads((wdir / "registration.json").read_text())
    win = json.loads((wdir / "window.json").read_text())
    reg_json = json.loads((d / "registered.json").read_text())
    pins = RA.pinned(reg_json)
    ties, untied = RA.window_pins(rec.get("window") or {}, doc, RA.catalog_resolve, rec)
    pins |= ties | untied
    decl = IF.declarations(doc)[2]
    if weights:
        own = RA.phase_values(rec, decl.values)
        tied, tie_pins = {"registered": {v: int(e["words"]) for v, e in own.items()},
                          "schemas": {v: IF.value_format(decl, v)[0] for v in decl.values}}, {}
    else:
        tied, tie_pins = RA.tie_of(doc, None, None, RA.phase_values(rec, decl.values if decl else ()))
    pins |= tie_pins
    reads = IF.registered_file(doc, mine, pins, rec.get("roots") or ())
    want = CS.expected_ports(mine) | IF.run_input_ports(doc, mine)
    publics = {m.key: (wdir / f"m{k}-public.bin").read_bytes() for k, m in enumerate(mine.members)}
    kw = dict(tied)
    fresh = set(kw.get("registered") or ()) - set(kw.get("outputs") or ())
    if fresh:
        kw["window_root"] = mine.run
    if weights:
        given = {v: e for g in reg_json for v, e in g["values"].items()}
        kw["registered"] = {**(kw.get("registered") or {}), **{v: int(e["words"]) for v, e in given.items()}}
        kw["pinned"] = {v: e["root"] for v, e in given.items()}
    v = DK.check(rec, mine.program, mine.query, mine.law, CS.SCHEME, want, leaf_layer=CS.leaf_layer(publics),
                 work_table=mine.work_table, partition=mine.partition, **kw)
    vj = v.to_json()
    print("DOCKET ok", vj.get("ok"), "codes", vj.get("codes"))
    for c, det in (vj.get("detail") or {}).items():
        print("  ", c, json.dumps(det, default=str)[:600])
    form = A5.member_form(mine, rec)
    if isinstance(form, str):
        print("MEMBER-FORM refused:", form)
        return
    why_count, shared_bad, rows = collections.Counter(), 0, []
    for k, m in enumerate(mine.members):
        h, size = header_of(wdir, k, win, rec, d / "pub")
        opened = {(p, mine.tree(m, p)) for p, _ in m.outs if mine.tree(m, p) != m.port(p)}
        rd, held = MB.registered_reads(reads.get(m.key))
        why = MB.population_why([[m.base, m.base + m.n]], form[0], h, form[1][m.key], opened | rd, held)
        shared_ok = h.get("shared_rows") == ({**dict(m.tables), **{p: m.n for p, _ in m.out_rows}} if m.tables else None)
        shared_bad += not shared_ok
        why_count[why or "pass"] += 1
        rows.append({"k": k, "key": m.key, "n": m.n, "wired": [w.port for w in m.wired], "tables": dict(m.tables),
                     "why": why, "pub_bytes": size, "body_bytes": len(publics[m.key]),
                     "frame_v3": {p: [h["frame_v3"]["roots"][p][:16], h["frame_v3"]["domain_ids"][p][:16]]
                                  for p in h["frame_v3"]["roots"]},
                     "slice": {r["port"]: [str(r.get("root"))[:16], str(r.get("domain"))[:16], r.get("leaves"), r.get("tree")]
                               for r in form[1][m.key]["roots"]}})
    print("MEMBERS", len(mine.members), "population_why:")
    for w, n in why_count.most_common():
        print(f"  {n:3d}  {w}")
    print("shared_rows mismatches:", shared_bad)
    (d / "members.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
