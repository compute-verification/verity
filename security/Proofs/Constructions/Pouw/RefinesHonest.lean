import Proofs.Constructions.Pouw.Refines
import constructions.PearlPlus.Complete

/-!
# PoUW, the library's honest run at the deployed scheme

`honestRunAccepted` holds at every scheme whose sample draws below the total, and the deployed sample does
(`deployed_sampleBelow`, from `uniformOn`'s range), so the library's honest run is accepted at `deployed` with the
prover's `commit` and `path` any functions (`deployed_honestRunAccepted`). ONE execution of the honest prover. Its
side conditions are `Servable`'s, by kind: the wire (each message's words fit `width` bits), ranges (each call's
operand declared, each tile's rows in its matrices), the commitment (`opens`), the arithmetic (`admissible`: the
deployed `encode` and `checked` defined and the rules kept on the opened rows) and a ticket with tickets.

It says nothing as it stands: no work is servable at `deployed` (`deployed_unservable`), because `Servable.opens` asks
the commitment to open under every domain, and the deployed opening check refuses every list that is not one of its
three trees' domains. What remains is a statement of `Servable` whose commitment opens under the domains the honest
run's trees use, with `Scheme.commit` taking the domain: the deployed `hm96` root of a call's rows is bound to its
salt, call index and size, which the library's `commit` does not read. That is a change to the library's `Scheme`.
-/

set_option autoImplicit false

namespace Verity.Constructions.Pouw.Refines

open Properties.Pouw.PearlPlus
open _root_.Constructions.PearlPlus (SampleBelow HonestRunAccepted Servable)

variable (width t : ℕ)

/-- **The deployed sample draws below the total**, at every total above 0. -/
theorem deployed_sampleBelow : SampleBelow (deployed width t) := by
  intro source words W hW n hn
  change n ∈ drawSample t source words W at hn
  unfold drawSample at hn
  split at hn
  · split at hn
    · obtain ⟨j, -, rfl⟩ := List.mem_map.1 hn
      cases e : FlockSoundness.Randomness.uniformOn W
          (FlockSoundness.Randomness.stream _ [.str "u", .int j] (PouwCommit.DRAW_WORDS * Flock.Draw.width W)) with
      | none => simpa [e] using hW
      | some r => simpa [e] using uniformOn_lt hW e
    · cases hn
  · cases hn

/-- **The honest run at the deployed scheme.** For any `commit` and `path` of the prover, at `deployed width t` with
them, every servable work's honest run is accepted at both challenges' widths. ONE execution of the honest prover. -/
theorem deployed_honestRunAccepted (commit : List (List ℕ) → ℕ) (path : List (List ℕ) → ℕ → List ℕ)
    (saltBits sampleBits : ℕ) :
    HonestRunAccepted { deployed width t with commit := commit, path := path } saltBits sampleBits :=
  _root_.Constructions.PearlPlus.honestRunAccepted (S := { deployed width t with commit := commit, path := path })
    (fun source words W hW n hn => deployed_sampleBelow width t source words W hW n hn) saltBits sampleBits

/-- **No work is servable at the deployed scheme**, whatever its `commit` and `path`: the deployed opening check
refuses the empty domain, under which `Servable.opens` asks every commitment to open. -/
theorem deployed_unservable (commit : List (List ℕ) → ℕ) (path : List (List ℕ) → ℕ → List ℕ)
    (w : _root_.Constructions.PearlPlus.Witness) (c1 : Rounds.Message) :
    ¬ Servable { deployed width t with commit := commit, path := path } w c1 := fun sv => by
  have h := sv.opens [] [[]] 0 [] rfl
  change opensWord [] (commit [[]]) 0 [] (path [[]] 0) = true at h
  cases h

end Verity.Constructions.Pouw.Refines
