"""Docket codes and members' population_why for one form's DIR, the weights given as registered and pinned, each under
its registration's program (records_audit's way). Usage: check2.py DIR [--no-programs]"""
import collections, json, sys
from pathlib import Path
sys.path.insert(0, "/agent/repos/verity/benchmarks/prove_path"); sys.path.insert(0, "/agent/repos/verity/benchmarks/one_stage")
import records_audit as RA, served_small as SM, a5 as A5
from verity.commitments.periods import flock_inputs as FI, interface as IF, rows as CS
from verity.protocols.proof.spot.verifier.one_stage import docket as DK, members as MB

def header_of(wdir, k, win, rec, out):
    mem = win["members"][k]
    meta = {"ports": mem["ports"], "out_ports": mem["out_ports"], "input_ports": mem["input_ports"],
            "row_schemas": mem.get("row_schemas"), "scheme": CS.SCHEME, "vus_per_block": 1, "units_per_vu": 1}
    got = FI.flock_input_files(wdir, k, FI.FlockCircuit(meta, "0" * 128, "0" * 128), out, write=("pub",), files=(win, rec))
    with open(got["pub"], "rb") as f:
        return json.loads(f.readline())

d = Path(sys.argv[1]); wdir = d / "window"
mine, doc, sets = RA.verifier_window(wdir, SM.RULE, None)
design, _ = A5.S.params_sampling_design(SM.RULE, mine.program, mine.query,
                                        IF.of_records(wdir, {}, RA.catalog_resolve)[0].work_table)
rec = json.loads((wdir / "registration.json").read_text()); win = json.loads((wdir / "window.json").read_text())
reg_json = json.loads((d / "registered.json").read_text())
pins = RA.pinned(reg_json)
ties, untied = RA.window_pins(rec.get("window") or {}, doc, RA.catalog_resolve, rec)
pins |= ties | untied
decl = IF.declarations(doc)[2]
tied, tie_pins = RA.tie_of(doc, None, None, RA.phase_values(rec, decl.values if decl else ()))
tied = RA.pinned_tie(tied, reg_json, mine.program)
if "--no-programs" in sys.argv:
    tied = {k: v for k, v in tied.items() if k != "pinned_programs"}
pins |= tie_pins
reads = IF.registered_file(doc, mine, pins, rec.get("roots") or ())
want = CS.expected_ports(mine) | IF.run_input_ports(doc, mine)
publics = {m.key: (wdir / f"m{k}-public.bin").read_bytes() for k, m in enumerate(mine.members)}
kw = dict(tied)
if set(kw.get("registered") or ()) - set(kw.get("outputs") or ()) - set(kw.get("pinned") or ()):
    kw["window_root"] = mine.run
print("TIE keys", sorted(kw), "registered", len(kw.get("registered") or {}), "pinned", len(kw.get("pinned") or {}),
      "programs", sorted(set((kw.get("pinned_programs") or {}).values())))
v = DK.check(rec, mine.program, mine.query, design, CS.SCHEME, want, leaf_layer=CS.leaf_layer(publics),
             work_table=mine.work_table, partition=mine.partition, **kw).to_json()
print("DOCKET ok", v.get("ok"), "codes", v.get("codes"))
for c, det in (v.get("detail") or {}).items():
    print("  ", c, json.dumps(det, default=str)[:700])
form = A5.member_form(mine, rec)
if isinstance(form, str):
    print("MEMBER-FORM refused:", form); sys.exit()
count, bad = collections.Counter(), 0
for k, m in enumerate(mine.members):
    h = header_of(wdir, k, win, rec, d / "pub")
    opened = {(p, mine.tree(m, p)) for p, _ in m.all_rows if mine.tree(m, p) != m.port(p)}
    rd, held = MB.registered_reads(reads.get(m.key))
    why = MB.population_why([[m.base, m.base + m.n]], form[0], h, form[1][m.key], opened | rd, held)
    bad += h.get("shared_rows") != ({**dict(m.tables), **{p: m.n for p, _ in m.out_rows}} if m.tables else None)
    count[why or "pass"] += 1
    if why: print("  member", k, m.key, why)
print("MEMBERS", len(mine.members))
for w, n in count.most_common(): print(f"  {n:3d}  {w}")
print("shared_rows mismatches:", bad)
