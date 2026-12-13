module

public import Definitions.Core.HardwareDescription
public import CoreHardware
public import RegistrationLog.HardwareCheck

/-!
# The hardware description's code: its fold and its check are the spec's

`Core.HardwareDescription` (`verity/hardware/lean/CoreHardware.lean`, package `core_hardware`) and registration's check on
it (`verity/protocols/registration/verifier/lean/RegistrationLog/HardwareCheck.lean`, package
`core_registration`) are code, so they require nothing of `security/`: they copy `Verity.HardwareDescription` and `Verity.Registration` (`Definitions.Core.HardwareDescription`) over types
of its own. These are its properties, each a `Prop` stated against the code's functions and the spec's definitions, on
the hardware description, log, digests and auditor a code value denotes (`site`, `log`, `digests`, `auditor`), and
`Proofs.Properties.Core.HardwareDescription` proves every one:

* `Fold`: the code's hardware description of a log is the spec's hardware description of the log it denotes (`Verity.HardwareDescription.ofLog`).
* `Refuses`: an entry's refusal in code is the spec's (`Verity.Registration.Entry.refusal`), check for check, so
  `EntryValid`: the code accepts an entry exactly when it is valid (`Verity.Registration.Entry.Valid`).
* `Checks`: the code's check of a log accepts it exactly when the log is valid (`Verity.Registration.Valid`) and its
  hardware description is complete against the auditor's figures (`Verity.Registration.Complete`), with the spec's hardware description of it, and
  `RefusedAt`: when it refuses, the index it names is the first entry the spec refuses, with that refusal, or the log's
  end, where every entry passes and the log's hardware description is not complete.

The code's difftest (`hardware-difftest`) holds it to `verity.hardware.device`, so these carry the Python hardware description to the spec. A code
figure (`Core.HardwareDescription.Figure`, a nonnegative `Rat`) denotes the same rational in `ℚ≥0` (`figure`).
-/

@[expose] public section

open scoped NNRat

namespace Properties.HardwareDescription

/-- The spec's kind of a code kind. -/
def kind : Core.HardwareDescription.Kind → Verity.HardwareDescription.Kind
  | .site => .site
  | .host => .host
  | .accelerator => .accelerator
  | .memory => .memory
  | .certifier => .certifier
  | .challenger => .challenger
  | .auditorHost => .auditorHost
  | .outside => .outside

/-- The code's kind of a spec kind. -/
def ofKind : Verity.HardwareDescription.Kind → Core.HardwareDescription.Kind
  | .site => .site
  | .host => .host
  | .accelerator => .accelerator
  | .memory => .memory
  | .certifier => .certifier
  | .challenger => .challenger
  | .auditorHost => .auditorHost
  | .outside => .outside

/-- The spec's tier of a code tier. -/
def tier : Core.HardwareDescription.Tier → Verity.HardwareDescription.Tier
  | .hbm => .hbm
  | .dram => .dram
  | .disk => .disk

/-- The code's tier of a spec tier. -/
def ofTier : Verity.HardwareDescription.Tier → Core.HardwareDescription.Tier
  | .hbm => .hbm
  | .dram => .dram
  | .disk => .disk

/-- The spec's owner of a code owner. -/
def owner : Core.HardwareDescription.Owner → Verity.HardwareDescription.Owner
  | .prover => .prover
  | .auditor => .auditor

/-- The code's owner of a spec owner. -/
def ofOwner : Verity.HardwareDescription.Owner → Core.HardwareDescription.Owner
  | .prover => .prover
  | .auditor => .auditor

/-- The spec's operand class of a code operand class. -/
def operandClass : Core.HardwareDescription.OperandClass → Verity.OperandClass
  | .uniformS8 => .uniformS8
  | .uniformS2 => .uniformS2
  | .uniformU2 => .uniformU2
  | .uniformU4 => .uniformU4
  | .zero => .zero

/-- The code's operand class of a spec operand class. -/
def ofOperandClass : Verity.OperandClass → Core.HardwareDescription.OperandClass
  | .uniformS8 => .uniformS8
  | .uniformS2 => .uniformS2
  | .uniformU2 => .uniformU2
  | .uniformU4 => .uniformU4
  | .zero => .zero

/-- The spec's nonnegative rational of a code figure: the same rational. -/
def figure (q : Core.HardwareDescription.Figure) : ℚ≥0 := ⟨q.1, q.2⟩

/-- The code's figure of a spec nonnegative rational: the same rational. -/
def ofFigure (q : ℚ≥0) : Core.HardwareDescription.Figure := ⟨q.1, q.2⟩

/-- The spec's figures of a code device's figures. -/
def deviceFigures (d : Core.HardwareDescription.DeviceFigures) : Verity.DeviceFigures :=
  ⟨d.sku, figure d.clock, fun c => figure (d.peakRate (ofOperandClass c))⟩

/-- The code's figures of a spec device's figures. -/
def ofDeviceFigures (d : Verity.DeviceFigures) : Core.HardwareDescription.DeviceFigures :=
  ⟨d.sku, ofFigure d.clock, fun c => ofFigure (d.peakRate (operandClass c))⟩

/-- The spec's sheet of a code sheet. -/
def sheet (k : Core.HardwareDescription.Sheet) : Verity.HardwareDescription.Sheet := ⟨deviceFigures k.figures, k.bw, k.chip, k.mem⟩

/-- The code's sheet of a spec sheet. -/
def ofSheet (k : Verity.HardwareDescription.Sheet) : Core.HardwareDescription.Sheet := ⟨ofDeviceFigures k.figures, k.bw, k.chip, k.mem⟩

/-- The spec's shared rate of a code shared rate: the tier's, and the same rate. -/
def shared (p : Core.HardwareDescription.Tier × Nat) : Verity.HardwareDescription.Tier × ℕ := (tier p.1, p.2)

/-- The code's shared rate of a spec shared rate. -/
def ofShared (p : Verity.HardwareDescription.Tier × ℕ) : Core.HardwareDescription.Tier × Nat := (ofTier p.1, p.2)

/-- The spec's location of a code location. -/
def loc (x : Core.HardwareDescription.Loc) : Verity.HardwareDescription.Loc :=
  { id := x.id, kind := kind x.kind, parent := x.parent, owner := owner x.owner, sheet := x.sheet,
    tier := x.tier.map tier, bytes := x.bytes, key := x.key, scheme := x.scheme, bw := x.bw, chip := x.chip,
    shared := x.shared.map shared, drift := x.drift.map figure, timeUnit := x.timeUnit.map figure,
    timebase := x.timebase }

/-- The spec's link of a code link. -/
def link (k : Core.HardwareDescription.Link) : Verity.HardwareDescription.Link := ⟨k.id, k.ends, k.β, k.latency, k.unmediated⟩

/-- The spec's figures for a memory leaf of the code's. -/
def memoryFigures (f : Core.HardwareDescription.MemoryFigures) : Verity.HardwareDescription.MemoryFigures := ⟨f.host, f.bw, f.bytes⟩

/-- The spec's figures for a host of the code's. -/
def hostFigures (h : Core.HardwareDescription.HostFigures) : Verity.HardwareDescription.HostFigures :=
  ⟨h.chip, h.cards, h.shared.map shared, h.ways⟩

/-- The spec's site entry of a code site entry. -/
def entry (e : Core.HardwareDescription.Entry) : Verity.HardwareDescription.Entry := ⟨e.sheets.map sheet, e.locs.map loc, e.links.map link⟩

/-- **The hardware description a code hardware description denotes.** -/
def site (S : Core.HardwareDescription) : Verity.HardwareDescription := ⟨S.sheets.map sheet, S.locs.map loc, S.links.map link⟩

/-- The spec's entry of the registration of a code entry. -/
def regEntry : Core.HardwareDescription.Registration.Entry → Verity.Registration.Entry
  | .site p e => .site p (entry e)

/-- **The log a code log denotes.** -/
def log (l : Core.HardwareDescription.Registration) : Verity.Registration := l.map regEntry

/-- The code's location of a spec location. -/
def ofLoc (x : Verity.HardwareDescription.Loc) : Core.HardwareDescription.Loc :=
  { id := x.id, kind := ofKind x.kind, parent := x.parent, owner := ofOwner x.owner, sheet := x.sheet,
    tier := x.tier.map ofTier, bytes := x.bytes, key := x.key, scheme := x.scheme, bw := x.bw, chip := x.chip,
    shared := x.shared.map ofShared, drift := x.drift.map ofFigure, timeUnit := x.timeUnit.map ofFigure,
    timebase := x.timebase }

/-- The code's link of a spec link. -/
def ofLink (k : Verity.HardwareDescription.Link) : Core.HardwareDescription.Link := ⟨k.id, k.ends, k.β, k.latency, k.unmediated⟩

/-- The code's site entry of a spec site entry. -/
def ofEntry (e : Verity.HardwareDescription.Entry) : Core.HardwareDescription.Entry :=
  ⟨e.sheets.map ofSheet, e.locs.map ofLoc, e.links.map ofLink⟩

/-- The code's entry of the registration of a spec entry: its head and what it adds to the hardware description. The code's log here
holds only site entries, so an information entry or a declaration, which no code entry denotes, is read as the empty
site entry following the same head. -/
def ofRegEntry (e : Verity.Registration.Entry) : Core.HardwareDescription.Registration.Entry := .site e.previous (ofEntry e.added)

/-- The spec's refusal of a code refusal. -/
def refusal : Core.HardwareDescription.Registration.Refusal → Verity.Registration.Refusal
  | .previous => .previous
  | .duplicateId => .duplicateId
  | .unknownRef => .unknownRef
  | .kind => .kind
  | .sheetDigest => .sheetDigest
  | .figures => .figures
  | .capacity => .capacity
  | .owner => .owner
  | .inventory => .inventory
  | .uncertified => .uncertified
  | .challengerReach => .challengerReach

/-- **The digests code digests denote**: each of a spec value, the code's of the code value it denotes. -/
def digests (D : Core.HardwareDescription.Registration.Digests) : Verity.Registration.Digests :=
  ⟨fun k => D.sheet (ofSheet k), fun e => D.entry (ofRegEntry e), D.genesis⟩

/-- **The auditor a code auditor denotes**: the same sheets, as the spec's, the same tolerance, the same keys and
schemes, and the same figures for each memory leaf, each host and each of its own hosts' clocks and time bases. -/
def auditor (A : Core.HardwareDescription.Registration.Auditor) : Verity.Registration.Auditor :=
  { sheet := fun sku => (A.sheet sku).map sheet, tolerance := ⟨figure A.tolerance⟩, key := A.key, scheme := A.scheme,
    memory := A.memory.map fun p => (p.1, memoryFigures p.2), hosts := A.hosts.map fun p => (p.1, hostFigures p.2),
    drift := A.drift.map fun p => (p.1, figure p.2), timebases := A.timebases }

/-- **The fold is the spec's**: the code's hardware description of a log is the spec's hardware description of the log it denotes. -/
def Fold : Prop := ∀ l : Core.HardwareDescription.Registration, site (Core.HardwareDescription.ofLog l) = Verity.HardwareDescription.ofLog (log l)

/-- **An entry's refusal is the spec's**: against a hardware description and a head, the code refuses an entry with the refusal the spec
gives the entry it denotes, or with none when the spec gives none. -/
def Refuses : Prop :=
  ∀ (D : Core.HardwareDescription.Registration.Digests) (A : Core.HardwareDescription.Registration.Auditor) (c : Core.HardwareDescription.Registration.Composite)
    (S : Core.HardwareDescription) (head : String) (e : Core.HardwareDescription.Registration.Entry),
    (e.refusal D A c S head).map refusal =
      Verity.Registration.Entry.refusal (digests D) (auditor A) c (site S) head (regEntry e)

/-- **The code accepts exactly the valid entries**: an entry has no refusal against a hardware description and a head exactly when the
entry it denotes is valid against them. -/
def EntryValid : Prop :=
  ∀ (D : Core.HardwareDescription.Registration.Digests) (A : Core.HardwareDescription.Registration.Auditor) (c : Core.HardwareDescription.Registration.Composite)
    (S : Core.HardwareDescription) (head : String) (e : Core.HardwareDescription.Registration.Entry),
    e.refusal D A c S head = none ↔
      Verity.Registration.Entry.Valid (digests D) (auditor A) c (site S) head (regEntry e)

/-- **The check of a log is the spec's**: it accepts a log exactly when the log it denotes is valid and its hardware description is
complete against the auditor's figures, and then with the spec's hardware description of that log. -/
def Checks : Prop :=
  ∀ (D : Core.HardwareDescription.Registration.Digests) (A : Core.HardwareDescription.Registration.Auditor) (c : Core.HardwareDescription.Registration.Composite)
    (l : Core.HardwareDescription.Registration),
    (Core.HardwareDescription.Registration.check D A c l).toOption.map site =
      if Verity.Registration.Valid (digests D) (auditor A) c (log l) ∧
          Verity.Registration.Complete (digests D) (auditor A) (Verity.HardwareDescription.ofLog (log l)) then
        some (Verity.HardwareDescription.ofLog (log l))
      else none

/-- **A refusal names the first invalid entry, or the log's end**: when the check refuses a log at index `i` with
refusal `r`, the log's first `i` entries are valid, and either `i` is an entry's index and the spec refuses entry `i`
against them with `r`, or `i` is the log's length, `r` is `inventory`, and the log's hardware description is not complete against the
auditor's figures. -/
def RefusedAt : Prop :=
  ∀ (D : Core.HardwareDescription.Registration.Digests) (A : Core.HardwareDescription.Registration.Auditor) (c : Core.HardwareDescription.Registration.Composite)
    (l : Core.HardwareDescription.Registration) (i : Nat) (r : Core.HardwareDescription.Registration.Refusal),
    Core.HardwareDescription.Registration.check D A c l = .error (i, r) →
      Verity.Registration.Valid (digests D) (auditor A) c (log (l.take i)) ∧
        ((∃ hi : i < l.length,
            Verity.Registration.Entry.refusal (digests D) (auditor A) c
              (Verity.HardwareDescription.ofLog (log (l.take i))) (Verity.Registration.head (digests D) c (log (l.take i)))
              (regEntry l[i]) = some (refusal r)) ∨
          (i = l.length ∧ r = .inventory ∧
            ¬Verity.Registration.Complete (digests D) (auditor A) (Verity.HardwareDescription.ofLog (log l))))

/-! ## The witnesses' instances

A log the check accepts and one it refuses, hand-built, and the checks that accept everything: what the
guarantees' honest and nontrivial witnesses (`Proofs.Properties.Core.HardwareDescription`) are stated at. -/

/-- Digests that name each kind of thing by one string: the genesis is `genesis`, and every entry is `entry`. -/
def witnessDigests : Core.HardwareDescription.Registration.Digests := ⟨fun _ => "sheet", fun _ => "entry", fun _ => "genesis"⟩

/-- An auditor with no data sheet, no tolerance and no device or host of its own, and its figures for the one host
`h0`: one bit of on-chip state, and no card, shared rate or way out. -/
def witnessAuditor : Core.HardwareDescription.Registration.Auditor :=
  { sheet := fun _ => none, tolerance := ⟨0, le_refl _⟩, key := fun _ => none, hosts := [("h0", { chip := 1 })] }

/-- The empty hardware description, the hardware description of the empty log. -/
def emptyHardware : Core.HardwareDescription := ⟨[], [], []⟩

/-- A site entry: a site, whose unit of time is a second, one host in it, at the auditor's figure for it, and the host's
uplink to the outside. -/
def hostEntry : Core.HardwareDescription.Entry :=
  { locs := [{ id := "dc", kind := .site, timeUnit := some ⟨1, by decide⟩ },
      { id := "h0", kind := .host, parent := some "dc", chip := some 1 }]
    links := [{ id := "uplink", ends := ("h0", Core.HardwareDescription.outside), β := some 1, latency := 1 }] }

/-- The honest log's one entry: `hostEntry`, following the genesis. -/
def honestEntry : Core.HardwareDescription.Registration.Entry := .site "genesis" hostEntry

/-- An entry that follows no head the witnesses' logs have. -/
def staleEntry : Core.HardwareDescription.Registration.Entry := .site "stale" {}

/-- A log the check accepts: `honestEntry` alone. -/
def honestLog : Core.HardwareDescription.Registration := [honestEntry]

/-- A log the check refuses at its second entry: `honestEntry`, then `staleEntry`. -/
def staleLog : Core.HardwareDescription.Registration := [honestEntry, staleEntry]

/-- An entry check that accepts everything: it refuses no entry. -/
def acceptAllRefusal (_ : Core.HardwareDescription.Registration.Entry) : Option Core.HardwareDescription.Registration.Refusal := none

/-- A log check that accepts everything: every log, with the code's hardware description of it. -/
def acceptAllCheck (l : Core.HardwareDescription.Registration) : Except (Nat × Core.HardwareDescription.Registration.Refusal) Core.HardwareDescription :=
  .ok (Core.HardwareDescription.ofLog l)

end Properties.HardwareDescription
