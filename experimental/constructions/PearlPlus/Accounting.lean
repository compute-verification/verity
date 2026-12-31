module

public import constructions.PearlPlus.Headline
public import verity.protocols.accounting.compute.Batch

/-! How Verity uses Pearl+: the sampling hypothesis of Core's accounting theorem
    (`Verity.Compute.trace_recovery`, `sampling`), supplied at each first challenge. -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.PearlPlus
open Common Rounds Rounds.Execution Verity Verity.Compute

variable {S : Scheme} (saltBits sampleBits : Nat) {σ : Strategy} {d : Message} {sources : List Message}

/-- Each position needs its owning tile. -/
def batch (S : Scheme) (T : Ticket) : Batch Nat Nat := ⟨List.range (total S T), fun n => [owner (weights S T) n]⟩

/-- Fix the first challenge. If fewer than m positions survive, acceptance
    with no over-bound draw occurs on at most a ((den − num)/den)^t
    fraction of sample sources, plus the sampling error. -/
theorem sampling_bound {c1 ticket : Message} {T : Ticket} (e1 : σ [[c1]] = some ticket)
    (hT : readTicket (dec S.width ticket) = some T) (t num den m : Nat) (samplingError : Message → Prop)
    (within : Within (fun c2 => S.sample (unword c2) T.words (total S T)) t sources (total S T) (hits sources samplingError))
    (positiveDen : 0 < den)
    (share : num * total S T ≤ (total S T + 1 - m) * den) (M : Nat → Bool)
    (excluded : ∀ u, M u = true ↔ ¬CanOpenWithinBound S σ d sources c1 u) :
    ¬((batch S T).survivors M).length < m ∨
      hits sources (fun c2 => verdict S saltBits sampleBits σ d c1 c2 = some [true] ∧
          ((σ [[c1], [c1, c2]]).map (over S d c1 ticket c2)).getD 0 = 0) ≤
        ErrorRate.allowance ⟨(den - num) ^ t, den ^ t⟩ sources.length + hits sources samplingError := by
  by_cases lost : ((batch S T).survivors M).length < m
  · right
    have survivors : ((batch S T).survivors M).length =
        hits (List.range (total S T)) (fun n => ¬excludedPosition S σ d sources c1 T n) := by
      unfold Batch.survivors batch
      rw [← List.countP_eq_length_filter]
      refine (hits.count _ _ fun n => ?_).symm
      have := excluded (owner (weights S T) n)
      cases hM : M (owner (weights S T) n) <;> simp_all [excludedPosition]
    have all := hits_compl (List.range (total S T)) (excludedPosition S σ d sources c1 T)
    rw [List.length_range] at all
    have less : ((batch S T).survivors M).length < m := lost
    rw [survivors] at less
    have heavy : num * total S T ≤ hits (List.range (total S T)) (excludedPosition S σ d sources c1 T) * den :=
      Nat.le_trans share (Nat.mul_le_mul_right _ (by omega))
    have bound := headline_at saltBits sampleBits (d := d) e1 hT t (hits sources samplingError)
      (fun x => if x = 0 then num else den + 1) den ((den - num) ^ t) within fun x fits => by
        by_cases z : x = 0
        · subst z; simp [miss_zero]
        · simp only [z, ite_false] at fits; omega
    have dpos : 0 < den ^ t := Nat.pow_pos positiveDen
    refine Nat.le_trans ((Nat.le_div_iff_mul_le dpos).mpr (Nat.le_trans (Nat.mul_le_mul_right _
      (hits.mono sources fun c2 h => ?_)) bound)) (Nat.le_of_eq ?_)
    · exact ⟨h.1, by simpa [h.2] using heavy⟩
    · rw [Nat.add_mul_div_right _ _ dpos, Nat.mul_comm]; rfl
  · exact .inl lost

end Constructions.PearlPlus
