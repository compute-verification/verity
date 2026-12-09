module

public import Properties.Onsite.Joined
public import Proofs.Properties.Onsite.SpaceList
public import Proofs.Properties.Onsite.WipeList

/-!
# On site's spec is sound for PoUS's and the wipe's runs on one statement: the proofs

On site's spec is sound at 0 for PoUS's `OnsiteHeld` (`Space.onsiteHolds`) and for the wipe's (`Wipe.onsiteHolds`), so
for both at their errors' sum, 0 (`Core.Spec.soundForAnd`). Each reads the statement the verifier holds at place 0,
one message, so the statement each reads is one (`onsiteHolds`).
-/

@[expose] public section

namespace Properties.Onsite.Joined

open Core Core.Spec
open Lean (Json)

theorem onsiteHolds : OnsiteHolds := by
  intro pp x device fuel
  have h := soundForAnd Core.Onsite.list.spec pp x device fuel _ _ 0 0 (Space.onsiteHolds pp x device fuel)
    (Wipe.onsiteHolds pp x device fuel)
  refine soundForMono Core.Onsite.list.spec pp x device fuel _ _ _ 0 ?_ (by simp) h
  rintro run ⟨⟨e, he, y, hy, hS⟩, ⟨e₁, he₁, y₁, hy₁, hW⟩⟩
  obtain rfl : e₁ = e := Option.some.inj (he₁.symm.trans he)
  obtain rfl : y₁ = y := Except.ok.inj (hy₁.symm.trans hy)
  exact ⟨e₁, he₁, y₁, hy₁, hS, hW⟩

end Properties.Onsite.Joined
