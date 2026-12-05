module

public import Definitions.Core.Site
public import Definitions.System.Accounting.Network.Count

/-!
# Registration: what enters the developer's hardware passes an auditor's device (trusted)

Registration's verdict is the verifier's check of the registration log, which is public before the run, and reads
nothing the developer computes. To the argument it is a narrowing with no error (`registration`). Its set is the
computations that, where they are within the hardware's links, are delivered to each server only what the links at
an auditor's device deliver (`EntersAttested`).

The hardware description's links are the hardware's (`Site.linkEnds`); the developer's leaves are its hosts with
what is under them (`Site.developer`), and the auditor's are its network attesters and memory attesters
(`Site.auditors`). A log the check accepts on site (`Registration.Valid`), none of whose boundary links says why no
network attester splits it (`Site.Mediated`), has an auditor's device at an end of every link across the boundary
of the developer's leaves, whatever the links' capacities (`RegistrationCovered`). So at a hardware with those
links, registration enforces `EntersAttested` at the frame whose one server is the developer's leaves
(`RegistrationEnters`). That is the developer's hardware as one server: a link between two of its hosts is no
boundary link of the hardware description, and no check asks for a device on it.
-/

@[expose] public section

namespace Verity.Site

variable (S : Site)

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

end Verity.Site

namespace Slowdown.Security

open Verity ResourceAccounting Finset

/-- **What enters a server enters past an auditor's device**: the computations that, where they are within the
links of `hw`, are delivered to each server of the frame, in each of its windows, at most the bits the links with
an end in `cert` deliver. -/
def EntersAttested {L E : Type*} [DecidableEq L] (F : Frame L) (hw : Hardware L E) (cert : Finset L) :
    Set (Computation L E) :=
  {M | M ∈ DeliveredWithin hw → ∀ i j, M.delivered F i j univ ≤ M.observed F i j hw cert}

/-- **Registration**, to the argument: `registered a` is the verifier's check of the public hardware at the output
`a`, and its set is `EntersAttested` at the auditor's devices' leaves `cert`, with no error. -/
noncomputable def registration {L E : Type*} [DecidableEq L] {α : Type} (F : Frame L) (hw : Hardware L E)
    (cert : Finset L) (registered : α → Prop) : Narrowing α (Computation L E) :=
  ⟨registered, fun _ => EntersAttested F hw cert, 0⟩

end Slowdown.Security

namespace Slowdown.Guarantees

open Verity ResourceAccounting Slowdown.Security

universe v

/-- **A log registration accepts on site has an auditor's device on every way in.** For all digests `D`, auditors
`A` and logs: where the check accepts the log on site (`Registration.Valid`) and none of the boundary links of its
hardware description says why no network attester splits it (`Site.Mediated`), every link across the boundary of
the developer's leaves (`Site.developer`) has an end at a network attester's or a memory attester's leaf (`Covered`
at `Site.auditors`), at any capacities `β` of the links. -/
def RegistrationCovered : Prop :=
  ∀ (D : Registration.Digests) (A : Registration.Auditor) (log : Registration)
    (β : Fin (Site.ofLog log).links.length → ℕ),
    Registration.Valid D A Registration.Composite.onsite log → (Site.ofLog log).Mediated →
      Covered (Site.ofLog log).linkEnds β (Site.ofLog log).auditors (Site.ofLog log).developer

/-- **Registration enforces that what enters the developer's hardware enters past an auditor's device.** For all
digests `D`, auditors `A` and logs, and every hardware `hw` whose links are the log's hardware description's: at
the frame whose one server is the developer's leaves, registration, whose verdict is the check of the log on site
(`Registration.Valid`) with every boundary link mediated (`Site.Mediated`), enforces `EntersAttested` at the
auditor's devices' leaves in the run, with no error. -/
def RegistrationEnters : Prop :=
  ∀ {α : Type} (D : Registration.Digests) (A : Registration.Auditor) (log : Registration) (t : ℕ) (cuts : Cuts t)
    (I : Interaction.{_, v} α (Computation String (Fin (Site.ofLog log).links.length)))
    (hw : Hardware String (Fin (Site.ofLog log).links.length)),
    hw.ends = (Site.ofLog log).linkEnds →
    (registration (Frame.single (Site.ofLog log).developer t cuts) hw (Site.ofLog log).auditors fun _ =>
      Registration.Valid D A Registration.Composite.onsite log ∧ (Site.ofLog log).Mediated).Enforces I

end Slowdown.Guarantees
