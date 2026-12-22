import Definitions.Registration.View
import security.Definitions.Protocols.Registration

/-!
# What an accepted registration log establishes

The model's relation is `Registration.Valid` with `Registration.Complete`; Core's is `Security.RegisteredAtSetup`. Both
are imported. `Facts` is what theorems read of a valid log: the deployed `View.Holds` with one conjunct weakened to
what the Site's coverage rule gives, that an onsite boundary link is certified *or states why no certifier splits it*.
The deployed `RegistrationSound` drops the second case, and is false for it.
-/

set_option autoImplicit false

namespace Verity.Constructions.Registration

open Verity.Registration (Digests Auditor Composite View)

/-- **The relation**: the log is valid entry by entry, and its Site complete against the auditor's figures. -/
def Holds (D : Digests) (A : Auditor) (c : Composite) (log : Registration) : Prop :=
  Registration.Valid D A c log ∧ Registration.Complete D A (Site.ofLog log)

/-- Every onsite boundary link is certified or states why no certifier splits it, and every onsite memory leaf is in a
host a memory challenger reaches. -/
def Covered (v : View) (c : Composite) : Prop :=
  c = .onsite →
    (∀ k ∈ v.site.links, v.site.Boundary k → v.site.Certified k ∨ k.unmediated.isSome) ∧
    ∀ x ∈ v.site.locs, x.kind = .memory → ∃ h, v.site.host? x = some h ∧ h ∈ v.site.reached

/-- **The registered facts a valid log gives**: `View.Holds` with `Covered` for `View.Onsite`. -/
def Facts (v : View) (D : Digests) (A : Auditor) (c : Composite) : Prop :=
  v.Devices D A ∧ Covered v c ∧ v.Once ∧ v.site.Checked D A c

/-- **How `Facts` differs from the deployed `View.Holds`**: by exactly the unmediated boundary links of an onsite
Site, each of which `View.Holds` asks to be certified. -/
theorem holds_iff_facts (v : View) (D : Digests) (A : Auditor) (c : Composite) :
    v.Holds D A c ↔ Facts v D A c ∧
      (c = .onsite → ∀ k ∈ v.site.links, v.site.Boundary k → k.unmediated.isSome → v.site.Certified k) := by
  constructor
  · rintro ⟨h, on, once, checked⟩
    exact ⟨⟨h, fun hc => ⟨fun k hk b => .inl ((on hc).1 k hk b), (on hc).2⟩, once, checked⟩,
      fun hc k hk b _ => (on hc).1 k hk b⟩
  · rintro ⟨⟨h, on, once, checked⟩, all⟩
    exact ⟨h, fun hc => ⟨fun k hk b => ((on hc).1 k hk b).elim id (all hc k hk b), (on hc).2⟩, once, checked⟩

end Verity.Constructions.Registration
