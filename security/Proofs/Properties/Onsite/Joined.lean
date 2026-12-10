module

public import Properties.Onsite.Joined
public import Proofs.Properties.Onsite.BandwidthList
public import Proofs.Properties.Onsite.CommunicationList
public import Proofs.Properties.Onsite.Shared
public import Proofs.Properties.Onsite.SpaceList
public import Proofs.Properties.Onsite.Store
public import Proofs.Properties.Onsite.WipeList

/-!
# On site's spec is sound for its seven entries' runs on one statement: the proofs

On site's spec is sound at 0 for communication's `OnsiteHeld` (`Communication.onsiteHolds`), for remote's three
entries' runs and their ties (`Shared.onsiteHolds`), for PoUS's `OnsiteHeld` (`Space.onsiteHolds`), for PoUB's
(`Bandwidth.onsiteHolds`), for the wipe's (`Wipe.onsiteHolds`) and for the store's tie (`Store.storeHolds`), so for all
at their errors' sum, 0 (`Core.Spec.soundForAnd`). Each reads the statement the verifier holds at place 0, one
message, so the statement each reads is one (`onsiteHolds`). It takes `Properties.Remote.CallerCheckSound` by name, as
SPOT's does.
-/

@[expose] public section

namespace Properties.Onsite.Joined

open Core Core.Spec
open Lean (Json)

theorem onsiteHolds (hm : Properties.Remote.CallerCheckSound) : OnsiteHolds := by
  intro pp x device fuel
  have h := soundForAnd Core.Onsite.list.spec pp x device fuel _ _ 0 _ (Communication.onsiteHolds pp x device fuel)
    (soundForAnd Core.Onsite.list.spec pp x device fuel _ _ 0 _ (Shared.onsiteHolds hm pp x device fuel)
      (soundForAnd Core.Onsite.list.spec pp x device fuel _ _ 0 _ (Space.onsiteHolds pp x device fuel)
        (soundForAnd Core.Onsite.list.spec pp x device fuel _ _ 0 _ (Bandwidth.onsiteHolds pp x device fuel)
          (soundForAnd Core.Onsite.list.spec pp x device fuel _ _ 0 0 (Wipe.onsiteHolds pp x device fuel)
            (Store.storeHolds pp x device fuel)))))
  refine soundForMono Core.Onsite.list.spec pp x device fuel _ _ _ 0 ?_ (by simp) h
  rintro run ⟨⟨e₀, he₀, y₀, hy₀, hC⟩, ⟨e, he, y, hy, hP, hW, hS, hpt, hwt, hst⟩, ⟨e₁, he₁, y₁, hy₁, hSp⟩,
    ⟨e₃, he₃, y₃, hy₃, hB⟩, ⟨e₂, he₂, y₂, hy₂, hWi⟩, ⟨e₄, he₄, y₄, hy₄, hsT, hbT⟩⟩
  obtain rfl : e = e₀ := Option.some.inj (he.symm.trans he₀)
  obtain rfl : y = y₀ := Except.ok.inj (hy.symm.trans hy₀)
  obtain rfl : e₁ = e := Option.some.inj (he₁.symm.trans he)
  obtain rfl : e₂ = e₁ := Option.some.inj (he₂.symm.trans he₁)
  obtain rfl : e₃ = e₂ := Option.some.inj (he₃.symm.trans he₂)
  obtain rfl : e₄ = e₃ := Option.some.inj (he₄.symm.trans he₃)
  obtain rfl : y₁ = y := Except.ok.inj (hy₁.symm.trans hy)
  obtain rfl : y₂ = y₁ := Except.ok.inj (hy₂.symm.trans hy₁)
  obtain rfl : y₃ = y₂ := Except.ok.inj (hy₃.symm.trans hy₂)
  obtain rfl : y₄ = y₃ := Except.ok.inj (hy₄.symm.trans hy₃)
  exact ⟨e₄, he₄, y₄, hy₄, hC, hP, hSp, hW, hB, hS, hWi, hpt, hwt, hst, hsT, hbT⟩

end Properties.Onsite.Joined
