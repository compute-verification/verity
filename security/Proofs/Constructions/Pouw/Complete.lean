module

public import Proofs.Constructions.Pouw.Sound

/-!
# PoUW, completeness: an honest run is accepted

* `accept_of_tiles`: a planned run whose every requested tile passes is accepted. With `accept_checks` this makes the
  verdict exactly the tiles' verdicts, up to tiles over their inert-work bound.
* `AdmissibleForms`: **open**, the one fact about the check's arithmetic that an honest prover needs and no theorem gives.
-/

@[expose] public section

namespace Verity.Constructions.Pouw

open PouwVerifier.PearlPlus Properties.Pouw.PearlPlus

/-- **A planned run whose every requested tile passes is accepted.** -/
theorem accept_of_tiles {i : Input} {opener : ℕ → ℕ → Except String TileOpening} {pl : Plan} (hpl : plan i = .ok pl)
    (h : ∀ pi tid, (pi, tid) ∈ pl.todo → ∃ p o, pl.passes[pi]? = some p ∧ opener pi tid = .ok o ∧
      checkTile p (noiseOf p tid) tid o = .pass) : (check i opener).accept = true := by
  have hv : ∀ v ∈ replay pl opener, v.ok i.overInertBound = true := by
    intro v hv
    rw [replay_eq pl opener (passes_kconsistent hpl)] at hv
    obtain ⟨⟨pi, tid⟩, hm, rfl⟩ := List.mem_map.1 hv
    obtain ⟨p, o, hp, ho, hpass⟩ := h pi tid hm
    have hp! : pl.passes[pi]! = p := by
      obtain ⟨hl, he⟩ := List.getElem?_eq_some_iff.1 hp
      rw [getElem!_pos pl.passes pi hl, he]
    have ht : ∃ y, p.tile? tid = some y := by
      cases ht : p.tile? tid with
      | some y => exact ⟨y, rfl⟩
      | none => unfold checkTile at hpass; rw [ht] at hpass; cases hpass
    obtain ⟨y, ht⟩ := ht
    simp only [verdictOf, hp!, ht, ho, TileVerdict.ok, hpass]
  unfold check
  rw [hpl]
  dsimp only
  rw [ite_eq_left]
  rw [List.isEmpty_iff, List.filterMap_eq_nil_iff]
  exact fun v hm => ite_eq_left (hv v hm)

/-- **Open: admissible operands always form.** On rows of `k` finite words that pass the rules, the check's noise, encoding
and FP32 chain return values and no word is rejected as non-finite, whatever the salt and root. It is open because the
overflow bound of the chain and the peel at the rules' scale α has no proof. `accept_of_tiles` needs it: `checkTile` fails
a tile whose words don't form (`inadmissible inputs`), however honest its prover. -/
def AdmissibleForms : Prop :=
  ∀ (salt rootB : ByteArray) (index k : ℕ) (rows cols : List ℕ) (aRows bRows : List ByteArray),
    0 < k → k ≤ 2 ^ 16 → 128 ∣ k → aRows.length = rows.length → bRows.length = cols.length →
    (∀ b ∈ aRows ++ bRows, ∃ x s ρw αw βw, Words.parseRow b k = .ok x ∧ Words.s5Stats x = .ok (s, ρw, αw, βw) ∧
      Rule.rowPasses ρw αw x = true) →
    ∃ wn ops ch, Words.fixedNoise salt rootB k = .ok wn ∧
      Words.encode salt rootB wn index k rows aRows cols bRows = .ok ops ∧ Words.checked ops = .ok ch

end Verity.Constructions.Pouw
