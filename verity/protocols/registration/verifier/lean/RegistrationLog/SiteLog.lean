module

public import CoreHardware

/-!
# The site log

A site's registration log as code, over the hardware description's types (`CoreHardware`): its entries
(`HardwareDescription.Registration.Entry`, each naming the head it follows and adding a site entry,
`HardwareDescription.Entry`), the hardware description a log folds to (`HardwareDescription.ofLog`), the composites a
log is registered for (`Registration.Composite`), the digests the log names things by (`Registration.Digests`), the
refusals (`Registration.Refusal`), what the checks read by kind and by tolerance (`Kind.parents`, `Kind.links`,
`WithinTolerance`, `DeviceFigures.Accepted`, `SCHEMES`), and the log's JSON. The deployed digests
(`Registration.sha512`) are `SHA-512(tag ‖ 0 ‖ canon(j))` under `verity/registration/site/v2`,
`verity/registration/sheet/v2` (`Sheet.sha512`) and `verity/registration/genesis/v1`. The check each entry passes is
`RegistrationLog.HardwareCheck`'s; `verity/protocols/registration/verifier/site_log.py` is the log's Python.
-/

@[expose] public section

namespace Core

namespace HardwareDescription

/-- The kinds of parent a location of each kind may have, `none` being the root. -/
def Kind.parents : Kind → List (Option Kind)
  | .site => [none]
  | .host => [some .site]
  | .accelerator => [some .host]
  | .memory => [some .accelerator, some .host]
  | .certifier | .challenger => [some .site, some .auditorHost]
  | .auditorHost => [some .site]
  | .outside => []

/-- The pairs of kinds a link may join, in either order. No link ends at an auditor's device. -/
def Kind.links : List (Kind × Kind) :=
  [(.host, .host), (.host, .outside), (.certifier, .host), (.certifier, .outside), (.challenger, .host)]

/-- `x` is within relative tolerance `τ` of `e`, in both directions (`Verity.WithinTolerance`): `(1 - τ)·e ≤ x ≤
(1 + τ)·e`, `1 - τ` truncated at 0. -/
def WithinTolerance (τ e x : Figure) : Prop := max (1 - τ.1) 0 * e.1 ≤ x.1 ∧ x.1 ≤ (1 + τ.1) * e.1

instance instDecidableWithinTolerance (τ e x : Figure) : Decidable (WithinTolerance τ e x) := by
  unfold WithinTolerance; infer_instance

/-- Registration's check of a device's figures `d` against the auditor's estimate `est` (`DeviceFigures.Accepted`): the
SKU is the estimate's, the clock and every peak rate are within the tolerance of the estimate's in both directions, and
every peak rate is positive. -/
def DeviceFigures.Accepted (est : DeviceEstimate) (d : DeviceFigures) : Prop :=
  d.sku = est.figures.sku ∧ WithinTolerance est.tolerance est.figures.clock d.clock ∧
    (∀ c ∈ OperandClass.all, WithinTolerance est.tolerance (est.figures.peakRate c) (d.peakRate c)) ∧
    ∀ c ∈ OperandClass.all, 0 < (d.peakRate c).1

instance DeviceFigures.instDecidableAccepted (est : DeviceEstimate) (d : DeviceFigures) : Decidable (d.Accepted est) := by
  unfold DeviceFigures.Accepted; infer_instance

/-- The signature schemes a registered key may be of: one LMS key that signs, and a root LMS key that certifies the
keys that sign. -/
def SCHEMES : List String := ["lms-sha512/n64-w1-h20/v0", "hss-lms-sha512/n64-w1-h20/n64-w1-h20/v0"]

/-- A site entry: the sheets, locations and links it adds to the hardware description. -/
structure Entry where
  sheets : List Sheet := []
  locs : List Loc := []
  links : List Link := []
  deriving DecidableEq

end HardwareDescription

/-- An entry of the registration, by its kind, naming the head of the log it follows: the site entry. -/
inductive HardwareDescription.Registration.Entry
  | site (previous : String) (entry : HardwareDescription.Entry)
  deriving DecidableEq

/-- **The registration**: the log the hardware description is folded from, oldest entry first. -/
abbrev HardwareDescription.Registration : Type := List HardwareDescription.Registration.Entry

namespace HardwareDescription

namespace Registration.Entry

/-- The head of the log the entry follows. -/
def previous : Entry → String
  | .site p _ => p

/-- What the entry adds to the hardware description. -/
def added : Entry → HardwareDescription.Entry
  | .site _ s => s

end Registration.Entry

/-- The hardware description an entry's additions extend `S` to, unchecked. -/
def add (S : HardwareDescription) (e : Entry) : HardwareDescription :=
  ⟨S.sheets ++ e.sheets, S.locs ++ e.locs, S.links ++ e.links⟩

/-- **The hardware description of a log**: its entries' sheets, locations and links, in the log's order. -/
def ofLog (log : Registration) : HardwareDescription :=
  ⟨log.flatMap (·.added.sheets), log.flatMap (·.added.locs), log.flatMap (·.added.links)⟩

end HardwareDescription

namespace HardwareDescription.Registration

/-- **A composite**: the ids of the protocols it composes, in the order of their ids, the spec's
`Verity.Registration.Composite`: both are `List String`, so a composite here is the spec's. A site's log is registered
for one. -/
abbrev Composite : Type := List String

/-- **Onsite**, the spec's `Verity.Registration.Composite.onsite`: the ids of `Core.Onsite.components`. -/
def Composite.onsite : Composite :=
  ["verity/certifier/v0", "verity/inference-only/v0", "verity/pous/p2/v4/run", "verity/pouw/pearl-plus/v1",
    "verity/remote-bandwidth/p2/v0", "verity/sampled-proofs/v1", "verity/wipe/v0"]

/-- **Remote**, the spec's `Verity.Registration.Composite.remote`: the ids of `Core.Remote.V1.components`. -/
def Composite.remote : Composite :=
  ["verity/inference-only/v0", "verity/pouw/pearl-plus/v1", "verity/sampled-proofs/v1"]

/-- **Remote's plain sibling**, the spec's `Verity.Registration.Composite.plain`: remote's list with the inference-only
policy's rows check in place of v0. No composite the code builds is this list: `Core.Composites.ofIds` refuses it by
name. -/
def Composite.plain : Composite :=
  ["verity/inference-only/rows/v1", "verity/pouw/pearl-plus/v1", "verity/sampled-proofs/v1"]

/-- The digests the log names things by: a sheet's, an entry's, and the head of a composite's empty log. -/
structure Digests where
  sheet : Sheet → String
  entry : Entry → String
  genesis : Composite → String

/-- A refusal, named by the check that fails. -/
inductive Refusal
  | previous
  | duplicateId
  | unknownRef
  | kind
  | sheetDigest
  | figures
  | capacity
  | owner
  | inventory
  | uncertified
  | challengerReach
  deriving DecidableEq, Repr

end HardwareDescription.Registration

namespace HardwareDescription

open Lean (Json)
open Flock (V)

def SITE : String := "verity/registration/site/v2"
def GENESIS : String := "verity/registration/genesis/v1"

/-- A composite's name in the site log's Python (`site_log.py`'s `COMPOSITES`): onsite's and remote's. No other list has
a name there, so it is named by its ids, comma-separated, and no log read from JSON is registered for it
(`Registration.Composite.ofJson` reads the two names). -/
def Registration.Composite.name (c : Registration.Composite) : String :=
  if c = .onsite then "onsite" else if c = .remote then "remote" else ",".intercalate c

/-- A refusal's name in the site log's Python (`site_log.py`'s `REFUSALS`): the constructor's, in kebab case. -/
def Registration.Refusal.name : Registration.Refusal → String
  | .previous => "previous" | .duplicateId => "duplicate-id" | .unknownRef => "unknown-ref" | .kind => "kind"
  | .sheetDigest => "sheet-digest" | .figures => "figures" | .capacity => "capacity" | .owner => "owner"
  | .inventory => "inventory" | .uncertified => "uncertified" | .challengerReach => "challenger-reach"

def Registration.Entry.toJson : Registration.Entry → Json
  | .site p s => Json.mkObj [("format", .str SITE), ("links", .arr (s.links.map Link.toJson).toArray),
      ("locs", .arr (s.locs.map Loc.toJson).toArray), ("previous", .str p),
      ("sheets", .arr (s.sheets.map Sheet.toJson).toArray)]

/-- The deployed digests: SHA-512 over the JSON `verity.hardware.device` and `site_log.py` write, under the registration
log's tags. -/
def Registration.sha512 : Registration.Digests where
  sheet := Sheet.sha512
  entry e := tagged SITE e.toJson
  genesis c := tagged GENESIS (Json.mkObj [("composite", .str c.name)])

def Registration.Entry.ofJson (j : Json) : V Registration.Entry := do
  exactly j ["format", "links", "locs", "previous", "sheets"] "an entry"
  if (← Flock.J.str j "format" "an entry") != SITE then throw s!"an entry: format is not {SITE}"
  let sheets ← (← Flock.J.arr j "sheets" "an entry").toList.mapM Sheet.ofJson
  let locs ← (← Flock.J.arr j "locs" "an entry").toList.mapM Loc.ofJson
  let links ← (← Flock.J.arr j "links" "an entry").toList.mapM Link.ofJson
  pure (.site (← Flock.J.str j "previous" "an entry") ⟨sheets, locs, links⟩)

def Registration.Composite.ofJson (j : Json) : V Registration.Composite :=
  byName [.onsite, .remote] Registration.Composite.name j "the log's composite"

/-- A log as `Registration.to_json` writes it: its composite and its entries. -/
def Registration.ofJson (j : Json) : V (Registration.Composite × Registration) := do
  exactly j ["composite", "entries"] "the log"
  pure (← Registration.Composite.ofJson (← Flock.J.get j "composite" "the log"),
    ← (← Flock.J.arr j "entries" "the log").toList.mapM Registration.Entry.ofJson)

end HardwareDescription

end Core
