module

public import CoreHardware
public import RegistrationLog.HardwareCheck

/-!
# The hardware description's difftest: `Core.HardwareDescription` behind `Difftest.serve`

`hardware-difftest` serves `table` to the core difftest harness, whose Python half (`tests/test_hardware_difftest.py`) holds it
to `verity.hardware.device`. The hardware description is its own package's (`CoreHardware`, in `core_hardware`); its port is here, beside the
registration log's check, because the log is what the hardware description is folded from. The functions,
on the JSON `verity.hardware.device` writes, with the deployed digests (`Registration.sha512`):

* `site_refusal`, `{"auditor", "log", "entry"}`: the entry held to the log, `{"refusal": name | null, "head", "digest"}`;
* `site_check`, `{"auditor", "log"}`: the log checked and folded, `{"site", "head"}`, or `{"refused": {"entry", "name"}}`;
* `site_views`, `{"auditor", "log"}`: the views of the log's hardware description, unchecked: its `units` and `boundary`, and for each
  of its locations' ids, `outside` and `nowhere`, its `sheet`, `device` (at ticks of the hardware description's own unit of time, with
  no CUDA-core ops, oracle queries or side channels), `node`, `tiers`, `boundary`, `registered` and `host`.
-/

@[expose] public section
set_option backward.privateInPublic true
set_option backward.privateInPublic.warn false

namespace RegistrationLog.HardwareDifftest

open Lean (Json toJson)
open Flock (V)
open Core Core.HardwareDescription Core.HardwareDescription.Registration

def D : Digests := Registration.sha512

private def optJson {α : Type} (f : α → Json) : Option α → Json
  | none => .null
  | some x => f x

def siteRefusal (j : Json) : V Json := do
  exactly j ["auditor", "entry", "log"] "the input"
  let A ← Auditor.ofJson (← Flock.J.get j "auditor" "the input")
  let (c, log) ← Registration.ofJson (← Flock.J.get j "log" "the input")
  let e ← Registration.Entry.ofJson (← Flock.J.get j "entry" "the input")
  let h := head D c log
  pure (Json.mkObj [("digest", .str (D.entry e)), ("head", .str h),
    ("refusal", optJson (fun r : Refusal => .str r.name) (e.refusal D A c (HardwareDescription.ofLog log) h))])

def siteCheck (j : Json) : V Json := do
  exactly j ["auditor", "log"] "the input"
  let A ← Auditor.ofJson (← Flock.J.get j "auditor" "the input")
  let (c, log) ← Registration.ofJson (← Flock.J.get j "log" "the input")
  match Registration.check D A c log with
  | .ok S => pure (Json.mkObj [("head", .str (head D c log)), ("site", S.toJson)])
  | .error (i, r) => pure (Json.mkObj [("refused", Json.mkObj [("entry", toJson i), ("name", .str r.name)])])

def ids (ks : List Link) : Json := .arr (ks.map fun k => Json.str k.id).toArray

def model (m : DeviceModel Empty) : Json :=
  Json.mkObj [("bw", toJson m.bw), ("cap", Json.mkObj []), ("chip", toJson m.chip), ("mem", toJson m.mem),
    ("rate", Json.mkObj [("cuda", toJson (m.rate .cuda)), ("oracle", toJson (m.rate .oracle)),
      ("tc", toJson (m.rate .tc))])]

def views (S : HardwareDescription) (A : Auditor) (i : String) : Json :=
  Json.mkObj [
    ("boundary", ids (S.boundary (some i))),
    ("device", optJson model (S.device D.sheet A i 0 0 (Empty.elim : Empty → Nat))),
    ("host", optJson .str (S.host i)),
    ("node", optJson HardwareDescription.toJson (S.node D.sheet i)),
    ("registered", .bool (S.registered i)),
    ("sheet", optJson Sheet.toJson (S.sheetOf D.sheet i)),
    ("tiers", Json.mkObj ((S.tiers D.sheet i).map fun (t, n) => (t.name, toJson n)))]

def siteViews (j : Json) : V Json := do
  exactly j ["auditor", "log"] "the input"
  let A ← Auditor.ofJson (← Flock.J.get j "auditor" "the input")
  let (_, log) ← Registration.ofJson (← Flock.J.get j "log" "the input")
  let S := HardwareDescription.ofLog log
  pure (Json.mkObj [("boundary", ids (S.boundary none)),
    ("ids", Json.mkObj ((S.locs.map (·.id) ++ [outside, "nowhere"]).map fun i => (i, views S A i))),
    ("units", .arr (S.units.map Json.str).toArray)])

def table : List (String × (Json → V Json)) :=
  [("site_refusal", siteRefusal), ("site_check", siteCheck), ("site_views", siteViews)]

end RegistrationLog.HardwareDifftest
