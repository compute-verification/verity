module

public import Properties.Onsite.Joined
public import Proofs.Properties.Onsite.Shared
public import Proofs.Properties.Onsite.SpaceList
public import Proofs.Properties.Onsite.WipeList

/-!
# On site's spec is sound for five of its entries' runs on one statement: the proofs

On site's spec is sound at 0 for remote's three entries' runs and their ties (`Shared.onsiteHolds`), for PoUS's
`OnsiteHeld` (`Space.onsiteHolds`) and for the wipe's (`Wipe.onsiteHolds`), so for all at their errors' sum, 0
(`Core.Spec.soundForAnd`). Each reads the statement the verifier holds at place 0, one message, so the statement each
reads is one (`onsiteHolds`). It takes `Properties.Remote.CallerCheckSound` by name, as SPOT's does.
-/

@[expose] public section

namespace Properties.Onsite.Joined

open Core Core.Spec
open Lean (Json)

theorem onsiteHolds (hm : Properties.Remote.CallerCheckSound) : OnsiteHolds := by
  intro pp x device fuel
  have h := soundForAnd Core.Onsite.list.spec pp x device fuel _ _ 0 _ (Shared.onsiteHolds hm pp x device fuel)
    (soundForAnd Core.Onsite.list.spec pp x device fuel _ _ 0 0 (Space.onsiteHolds pp x device fuel)
      (Wipe.onsiteHolds pp x device fuel))
  refine soundForMono Core.Onsite.list.spec pp x device fuel _ _ _ 0 ?_ (by simp) h
  rintro run ⟨⟨e, he, y, hy, hP, hW, hS, hpt, hwt, hst⟩, ⟨e₁, he₁, y₁, hy₁, hSp⟩, ⟨e₂, he₂, y₂, hy₂, hWi⟩⟩
  obtain rfl : e₁ = e := Option.some.inj (he₁.symm.trans he)
  obtain rfl : e₂ = e₁ := Option.some.inj (he₂.symm.trans he₁)
  obtain rfl : y₁ = y := Except.ok.inj (hy₁.symm.trans hy)
  obtain rfl : y₂ = y₁ := Except.ok.inj (hy₂.symm.trans hy₁)
  exact ⟨e₂, he₂, y₂, hy₂, hP, hSp, hW, hS, hWi, hpt, hwt, hst⟩

end Properties.Onsite.Joined
