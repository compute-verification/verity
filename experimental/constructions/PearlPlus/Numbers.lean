import constructions.PearlPlus.Headline

/-! The parameter point: 44 tickets drawn. A set of one tenth of the tickets is missed by at most one
    sequence in a hundred, so the headline's bound there is 1/100 and η. By kernel evaluation. -/
set_option autoImplicit false
namespace Constructions.PearlPlus
open Rounds Rounds.Execution Verity

/-- 44 draws miss one tenth of the tickets on at most 1/100 of the sequences. -/
theorem tenth : miss 10 1 44 0 * 100 ≤ 10 ^ 44 := by rw [miss_zero]; decide

/-- The least shares, in billionths, that 3, 44 and 90 draws miss on at most 1/100 of the sequences:
    78.4556531%, 9.9371980% and 4.9881493%; one billionth less is missed more often. -/
theorem shares :
    (miss (10^9) 784556531 3 0 * 100 ≤ (10^9) ^ 3 ∧ ¬miss (10^9) 784556530 3 0 * 100 ≤ (10^9) ^ 3) ∧
    (miss (10^9) 99371980 44 0 * 100 ≤ (10^9) ^ 44 ∧ ¬miss (10^9) 99371979 44 0 * 100 ≤ (10^9) ^ 44) ∧
    (miss (10^9) 49881493 90 0 * 100 ≤ (10^9) ^ 90 ∧ ¬miss (10^9) 49881492 90 0 * 100 ≤ (10^9) ^ 90) := by
  simp only [miss_zero]; decide

private theorem scale (P Q h L n η : Nat) (positive : 0 < P) (key : Q * 100 ≤ P)
    (bound : h * P ≤ L * (Q * n + η * P)) : h * 100 ≤ L * (n + 100 * η) := by
  refine Nat.le_of_mul_le_mul_right (c := P) ?_ positive
  calc h * 100 * P = h * P * 100 := by ac_rfl
    _ ≤ L * (Q * n + η * P) * 100 := Nat.mul_le_mul_right _ bound
    _ = L * (Q * 100 * n + 100 * η * P) := by rw [Nat.mul_assoc L, Nat.add_mul]; congr 2 <;> ac_rfl
    _ ≤ L * (P * n + 100 * η * P) :=
        Nat.mul_le_mul_left _ (Nat.add_le_add_right (Nat.mul_le_mul_right _ key) _)
    _ = L * (n + 100 * η) * P := by rw [Nat.mul_assoc L, Nat.add_mul]; congr 2; ac_rfl

/-- **The headline at 44 draws.** COUNT over both challenges, any ONE prover: the runs accepted with
    no draw over the bound while the wrong tiles hold at least one tenth of the tickets are at most
    1/100 of all runs, and η sources for each first challenge. The schedule's share for a run with a
    draw over the bound is above one, which no set of tickets reaches. Idealized: the sample, error η. -/
theorem sound_tenth (S : Scheme) (saltBits sampleBits : Nat) (σ : Strategy) (d : Message)
    (C1 sources : List Message) (η : Nat)
    (within : ∀ c1 ∈ C1, ∀ ticket T, σ [[c1]] = some ticket → readTicket (dec S.width ticket) = some T →
      Within (fun c2 => S.sample (unword c2) T.words (total S T)) 44 sources (total S T) η) :
    hits (C1.flatMap fun c1 => sources.map (Prod.mk c1))
        (fun ω => verdict S saltBits sampleBits σ d ω.1 ω.2 = some [true] ∧
          Short S σ d sources (fun x => if x = 0 then 1 else 11) 10 ω.1 ω.2) * 100 ≤
      C1.length * (sources.length + 100 * η) := by
  refine scale (10 ^ 44) (9 ^ 44) _ _ _ _ (by decide) (by decide) ?_
  refine sound saltBits sampleBits C1 44 η _ 10 (9 ^ 44) within fun x fits => ?_
  by_cases z : x = 0
  · subst z; simp [miss_zero]
  · simp only [z, ite_false] at fits; omega

end Constructions.PearlPlus
