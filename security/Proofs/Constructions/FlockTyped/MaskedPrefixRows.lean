module

public import Proofs.Constructions.FlockTyped.OpeningPrefixRows
public import Proofs.Constructions.FlockTyped.MaskedCapDraws

/-! Later words in the actual masked session. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Verity.Security Rounds Rounds.Execution Common

/-- At either repetition and any fold before the last, choose the split
before seeing the prover. One pool per challenge prefix then suffices
against that prover. The loss is one missing-position term plus the
success count of a collision finder using fresh independent continuations. -/
theorem masked_rows_at_cap {F Digest : Type} [Add F] [Mul F] [OfNat F 0] [OfNat F 1]
    [DecidableEq Digest] {Op : Nat → Type} {Blind : Type} {w : Nat}
    (coin : Codec F) (bits : ℕ) (digest : Codec Digest) (width : ℕ)
    (D : CircuitDescription Op) (commit : Commitment Blind w)
    (constraints : DecidedStatement D commit → Constraints)
    (s : DecidedStatement D commit) (d : MaskedSessionResponse Digest F (constraints s))
    (shape : (maskedSessionPhase coin bits digest width (constraints s)).Shaped d)
    (low : F → ℕ) (node : Digest → Digest → Digest) (leaf : List Word → List Bool → Digest)
    (saltBits : ℕ) (second : Bool) (l : ℕ) (valid : l < levelsAt (constraints s).m - 1)
    (elements : List F) (many : everyMaskedSession elements (constraints s) ≠ []) :
    let S := constraints s
    let cs := everyMaskedSession elements S
    let lv := (hiddenSchedule S.m).getD (l + 1) noLevel
    let size := 2 ^ lv.lanes
    ∃ (P : Type) (Q : Type) (xs : List P) (ys : List Q) (join : P → Q → MaskedSessionCoins F S)
      (read : MaskedSessionCoins F S → P),
      Splits cs xs ys join ∧
      (∀ x ∈ xs, ∀ y, read (join x y) = x) ∧
      (∀ a b, read a = read b ↔ sameSessionPrefix second l a b) ∧
      ∀ (σ : Strategy) (n : ℕ), 0 < n →
        let run := maskedRunResponse coin bits digest width D commit constraints s σ
        let answers := fun c => laterEntries low second c (run c)
        let reruns := seqs ys n
        let pool := fun x (zs : List Q) => zs.flatMap fun y => answers (join x y)
        ∃ pick : P → List Q, (∀ x ∈ xs, pick x ∈ reruns) ∧
          (hits cs (fun c => rowDisagrees node leaf saltBits lv size (l + 1)
            (pool (read c) (pick (read c))) (answers c)) : ℝ) * reruns.length ≤
            ((2 ^ lv.d : ℕ) : ℝ) / (Real.exp 1 * n) * (Transfer.pairs cs reruns).length +
            hits (Transfer.pairs cs reruns) (fun t => (findRowCollision node leaf saltBits lv size (l + 1)
              (pool (read t.1) t.2) (answers t.1)).isSome) := by
  intro S cs lv size
  obtain ⟨P, Q, xs, ys, join, read, split, back, same⟩ := masked_session_at_cap elements S l second valid
  refine ⟨P, Q, xs, ys, join, read, split, back, same, ?_⟩
  intro σ n pos run answers reruns pool
  refine rows_at_split node leaf saltBits lv size (l + 1) cs many xs ys join read split back answers n ?_
  intro x hx
  refine hits_masked_later coin bits digest width D commit constraints s σ d shape low node leaf saltBits
    second l valid ys (join x) ?_ ?_ n pos
  · intro y hy
    have mem : join x y ∈ everyMaskedSession elements S := split.mem_iff.mpr
      (List.mem_map.mpr ⟨(x, y), mem_pairs.mpr ⟨hx, hy⟩, rfl⟩)
    simp only [everyMaskedSession, List.mem_flatMap, List.mem_map] at mem
    obtain ⟨p, _, a, ha, b, hb, eq⟩ := mem
    rw [← eq]
    exact ⟨fit_maskedDraws ha, fit_maskedDraws hb⟩
  · intro y _ z _
    exact (same _ _).mp ((back x hx y).trans (back x hx z).symm)

end Constructions.FlockTyped
