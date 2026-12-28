import constructions.PearlPlus.Headline
import security.Properties.Compute

/-! How Verity uses Pearl+: the sampling premise of Core's accounting theorem
    (`Verity.Compute.accounting`, its hypothesis `spot`), supplied at each first challenge. -/
set_option autoImplicit false
namespace Constructions.PearlPlus
open Rounds Rounds.Execution Verity Verity.Compute

variable {S : Scheme} (saltBits sampleBits : Nat) {σ : Strategy} {d : Message} {sources : List Message}

/-- The tickets of a ticket as Core's positions: each needs its own tile. -/
def positions (S : Scheme) (T : Ticket) : Batch Nat Nat := ⟨List.range (total S T), fun n => [owner (weights S T) n]⟩

/-- **Core's sampling premise, at one first challenge.** COUNT over the sample sources. With the
    tickets as positions, the tiles as blocks and the wrong tiles excluded (`M`, true exactly on the
    tiles the prover opens at no sample), either at least m tickets survive, or the runs accepted
    with no draw over the bound are at most ((den − num)/den)^t of the sources and those of
    `spotError`, when m survivors of the tickets leave a share num/den of them wrong. This is the
    hypothesis `spot` of `Verity.Compute.accounting` with the sources as its seeds. Idealized: the
    sample, within the sources of `spotError` of uniform. -/
theorem accounting_spot {c1 ticket : Message} {T : Ticket} (e1 : σ [[c1]] = some ticket)
    (hT : readTicket (dec S.width ticket) = some T) (t num den m : Nat) (spotError : Message → Prop)
    (within : Within (fun c2 => S.sample (unword c2) T.words (total S T)) t sources (total S T) (hits sources spotError))
    (positiveDen : 0 < den)
    (share : num * total S T ≤ (total S T + 1 - m) * den) (M : Nat → Bool)
    (excluded : ∀ u, M u = true ↔ ¬Opened S σ d sources c1 u) :
    ¬(positions S T).harmful ⟨m, ⟨(den - num) ^ t, den ^ t⟩⟩ M ∨
      hits sources (fun c2 => verdict S saltBits sampleBits σ d c1 c2 = some [true] ∧
          ((σ [[c1], [c1, c2]]).map (over S d c1 ticket c2)).getD 0 = 0) ≤
        ErrorRate.allowance ⟨(den - num) ^ t, den ^ t⟩ sources.length + hits sources spotError := by
  by_cases harm : (positions S T).harmful ⟨m, ⟨(den - num) ^ t, den ^ t⟩⟩ M
  · right
    by_cases positive : 0 < total S T
    · have survivors : (PoUW.credited (positions S T).positions (positions S T).needs M).length =
          hits (List.range (total S T)) (fun n => ¬wrong S σ d sources c1 T n) := by
        unfold PoUW.credited positions
        rw [← List.countP_eq_length_filter]
        refine (hits.count _ _ fun n => ?_).symm
        have := excluded (owner (weights S T) n)
        cases hM : M (owner (weights S T) n) <;> simp_all [wrong]
      have all := hits_compl (wrong S σ d sources c1 T) (List.range (total S T))
      rw [List.length_range] at all
      have heavy : num * total S T ≤ hits (List.range (total S T)) (wrong S σ d sources c1 T) * den := by
        have less : (PoUW.credited (positions S T).positions (positions S T).needs M).length < m := harm
        rw [survivors] at less
        exact Nat.le_trans share (Nat.mul_le_mul_right _ (by omega))
      have bound := sampled (fun c2 => S.sample (unword c2) T.words (total S T)) t sources (total S T)
        (hits sources spotError) positive within (wrong S σ d sources c1 T)
        (fun c2 => verdict S saltBits sampleBits σ d c1 c2 = some [true])
        (fun c2 => ((σ [[c1], [c1, c2]]).map (over S d c1 ticket c2)).getD 0)
        (fun c2 m2 ok => draws_caught saltBits sampleBits e1 hT m2 ok)
        (fun x => if x = 0 then num else den + 1) den ((den - num) ^ t) (fun x fits => by
          by_cases z : x = 0
          · subst z; simp [miss_zero]
          · simp only [z, ite_false] at fits; omega)
      have dpos : 0 < den ^ t := Nat.pow_pos positiveDen
      unfold ErrorRate.allowance
      have step : hits sources (fun c2 => verdict S saltBits sampleBits σ d c1 c2 = some [true] ∧
          ((σ [[c1], [c1, c2]]).map (over S d c1 ticket c2)).getD 0 = 0) * den ^ t ≤
          (den - num) ^ t * sources.length + hits sources spotError * den ^ t :=
        Nat.le_trans (Nat.mul_le_mul_right _ (hits.mono_mem sources fun c2 _ h => ⟨h.1, by simpa [h.2] using heavy⟩)) bound
      have := (Nat.le_div_iff_mul_le dpos).mpr step
      rw [Nat.add_mul_div_right _ _ dpos, Nat.mul_comm] at this
      exact this
    · rw [hits.zero sources fun c2 _ h => by
        obtain ⟨tk, os, T', f1, -, -, hT', pos, -⟩ := accepted saltBits sampleBits σ h.1
        cases Option.some.inj (e1.symm.trans f1)
        cases Option.some.inj (hT.symm.trans hT')
        exact positive pos]
      exact Nat.zero_le _
  · exact .inl harm

end Constructions.PearlPlus
