module

public import Definitions.Core.HardwareDescription
public import Definitions.System.Accounting.Network.Count

/-!
# Network attestation's coverage: what enters the developer's hardware passes an auditor's device (trusted)

Where the auditor's devices sit is a fact of the hardware description, which is public before the run. The
verifier's check of it reads nothing the developer computes, so to the argument it is a layer with no error
(`coverage`). Its set is the computations that, where they are within the hardware's links, are delivered to each
server only what the links at an auditor's device deliver (`EntersAttested`). With the attester's count on those
links (`countOn`), that bounds what entered.

The hardware description's links are the hardware's (`HardwareDescription.linkEnds`); the developer's leaves are its hosts with
what is under them (`HardwareDescription.developer`), and the auditor's are its network attesters and memory attesters
(`HardwareDescription.auditors`). The Lean folds the hardware description from the registration log (`HardwareDescription.ofLog`). A log the
check accepts on site (`Registration.Valid`), none of whose boundary links says why no network attester splits it
(`HardwareDescription.Mediated`), has an auditor's device at an end of every link across the boundary of the developer's leaves,
whatever the links' capacities (`HardwareCovered`). So at a hardware with those links, the check enforces
`EntersAttested` at the frame whose one server is the developer's leaves (`CoverageEnters`). That is the
developer's hardware as one server: a link between two of its hosts is no boundary link of the hardware
description, and no check asks for a device on it.
-/

@[expose] public section

namespace Verity.HardwareDescription

variable (S : HardwareDescription)

/-- **The leaves link `e` joins**, by their ids: the hardware description's links as a hardware's
(`ResourceAccounting.Hardware.ends`). -/
def linkEnds (e : Fin S.links.length) : String × String := S.links[e].ends

/-- **The developer's leaves**: the ids of its hosts, their devices and their memory leaves. -/
def developer : Finset String :=
  (S.locs.map (·.id)).toFinset.filter fun i =>
    S.kind? i = some .host ∨ S.kind? i = some .accelerator ∨ S.kind? i = some .memory

/-- **The leaves of the auditor's devices**: the ids of its network attesters and its memory attesters. -/
def auditors : Finset String :=
  (S.locs.map (·.id)).toFinset.filter fun i => S.kind? i = some .certifier ∨ S.kind? i = some .challenger

/-- **Every boundary link is mediated**: none says why no network attester splits it. Registration admits a
boundary link that says so, at a capacity or at none, and nothing bounds what such a link delivers. -/
def Mediated : Prop := ∀ k ∈ S.links, S.Boundary k → k.unmediated = none

end Verity.HardwareDescription

namespace Verity.Security

open Verity ResourceAccounting Finset

/-- **What enters a server enters past an auditor's device**: the computations that, where they are within the
links of `hw`, are delivered to each server of the frame, in each of its windows, at most the bits the links with
an end in `cert` deliver. -/
def EntersAttested {L E : Type*} [DecidableEq L] (F : Frame L) (hw : Hardware L E) (cert : Finset L) :
    Set (Computation L E) :=
  {M | M ∈ DeliveredWithin hw → ∀ i j, M.delivered F i j univ ≤ M.observed F i j hw cert}

/-- **The attesters' coverage**, to the argument: `covered a` is the verifier's check of the public hardware at the
output `a`, and its set is `EntersAttested` at the auditor's devices' leaves `cert`, with no error. -/
noncomputable def coverage {L E : Type*} [DecidableEq L] {α : Type} (F : Frame L) (hw : Hardware L E)
    (cert : Finset L) (covered : α → Prop) : Layer α (Computation L E) :=
  ⟨covered, fun _ => EntersAttested F hw cert, 0⟩

end Verity.Security

namespace Verity.Guarantees

open Verity ResourceAccounting Verity.Security

universe v

/-- **A hardware description the check accepts on site has an auditor's device on every way in.** For all digests
`D`, auditors `A` and logs: where the check accepts the log on site (`Registration.Valid`) and none of the boundary
links of its hardware description says why no network attester splits it (`HardwareDescription.Mediated`), every link across the
boundary of the developer's leaves (`HardwareDescription.developer`) has an end at a network attester's or a memory attester's
leaf (`Covered` at `HardwareDescription.auditors`), at any capacities `β` of the links. -/
def HardwareCovered : Prop :=
  ∀ (D : Registration.Digests) (A : Registration.Auditor) (log : Registration)
    (β : Fin (HardwareDescription.ofLog log).links.length → ℕ),
    Registration.Valid D A Registration.Composite.onsite log → (HardwareDescription.ofLog log).Mediated →
      Covered (HardwareDescription.ofLog log).linkEnds β (HardwareDescription.ofLog log).auditors (HardwareDescription.ofLog log).developer

/-- **The coverage enforces that what enters the developer's hardware enters past an auditor's device.** For all
digests `D`, auditors `A` and logs, and every hardware `hw` whose links are the log's hardware description's: at
the frame whose one server is the developer's leaves, the coverage, whose verdict is the check of the log on site
(`Registration.Valid`) with every boundary link mediated (`HardwareDescription.Mediated`), enforces `EntersAttested` at the
auditor's devices' leaves in the run, with no error. -/
def CoverageEnters : Prop :=
  ∀ {α : Type} (D : Registration.Digests) (A : Registration.Auditor) (log : Registration) (t : ℕ) (cuts : Cuts t)
    (I : Interaction.{_, v} α (Computation String (Fin (HardwareDescription.ofLog log).links.length)))
    (hw : Hardware String (Fin (HardwareDescription.ofLog log).links.length)),
    hw.ends = (HardwareDescription.ofLog log).linkEnds →
    (coverage (Frame.single (HardwareDescription.ofLog log).developer t cuts) hw (HardwareDescription.ofLog log).auditors fun _ =>
      Registration.Valid D A Registration.Composite.onsite log ∧ (HardwareDescription.ofLog log).Mediated).Enforces I

end Verity.Guarantees
