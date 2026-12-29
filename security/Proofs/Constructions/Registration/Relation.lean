import Definitions.Registration.Guarantees
import Proofs.Core.Site

/-!
# What an accepted registration log establishes

The relation is the model's, `Registration.Valid` with `Registration.Complete`. The Site's
coverage rule gives that an onsite boundary link is certified *or states why no certifier splits it*. The deployed
`RegistrationSound` drops the second case, and is false (`not_registrationSound`).
-/

set_option autoImplicit false

namespace Verity.Constructions.Registration

open Verity.Registration (Digests Auditor Composite View)

/-- **The relation**: the log is valid entry by entry, and its Site complete against the auditor's figures. -/
def Holds (D : Digests) (A : Auditor) (c : Composite) (log : Registration) : Prop :=
  Registration.Valid D A c log ∧ Registration.Complete D A (Site.ofLog log)

/-- An onsite log of one host, whose uplink states that no certifier splits it. -/
def unmediatedLog : Registration := [.site "genesis" {
  locs := [{ id := "dc", kind := .site, timeUnit := some 1 },
    { id := "h0", kind := .host, parent := some "dc", chip := some 1 }]
  links := [{ id := "uplink", ends := ("h0", Site.outside), β := some 1, latency := 1, unmediated := some "none" }] }]

/-- An auditor whose one figure is the host's. -/
def hostAuditor : Auditor where
  sheet _ := none
  tolerance := ⟨0⟩
  key _ := none
  hosts := [("h0", { chip := 1 })]

/-- **The deployed `RegistrationSound` is false**: `unmediatedLog` is valid, and its boundary link is not certified. -/
theorem not_registrationSound : ¬ Guarantees.RegistrationSound := fun sound => by
  have h := (sound Registration.Example.digests hostAuditor .onsite unmediatedLog (by decide +kernel)).1.2.1 rfl
  exact absurd (h.1 _ List.mem_cons_self (by decide +kernel)) (by decide +kernel)

/-! ## A valid log holds the facts -/

variable {D : Registration.Digests} {A : Registration.Auditor} {c : Registration.Composite}

theorem items_once {log : Registration} (h : Registration.Valid D A c log) :
    (log.items.map Registration.Item.key).Nodup := by
  rcases List.eq_nil_or_concat' log with rfl | ⟨l, e, rfl⟩
  · simp [Registration.items]
  · simpa [Registration.items, Registration.Entry.ItemsOnce] using
      (Registration.valid_append_singleton.1 h).2.2.1

end Verity.Constructions.Registration
