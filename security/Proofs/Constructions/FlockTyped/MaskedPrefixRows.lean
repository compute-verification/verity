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
theorem masked_rows_at_cap {F Digest Peer : Type} [Add F] [Mul F] [OfNat F 0] [OfNat F 1]
    [DecidableEq Digest] {S : Constraints}
    (node : Digest → Digest → Digest) (leaf : List Word → List Bool → Digest)
    (saltBits : ℕ) (second : Bool) (l : ℕ) (valid : l < levelsAt S.m - 1)
    (entries : Peer → MaskedSessionCoins F S → List (Entry Digest))
    (fixed : ∀ p, FixedCap second l (entries p))
    (elements : List F) (many : everyMaskedSession elements S ≠ []) :
    let cs := everyMaskedSession elements S
    let lv := (hiddenSchedule S.m).getD (l + 1) noLevel
    let size := 2 ^ lv.lanes
    ∃ (P : Type) (Q : Type) (xs : List P) (ys : List Q) (join : P → Q → MaskedSessionCoins F S)
      (read : MaskedSessionCoins F S → P),
      Splits cs xs ys join ∧
      (∀ x ∈ xs, ∀ y, read (join x y) = x) ∧
      (∀ a b, read a = read b ↔ sameSessionPrefix second l a b) ∧
      ∀ (σ : Peer) (n : ℕ), 0 < n →
        let answers := entries σ
        let reruns := seqs ys n
        let pool := fun x (zs : List Q) => zs.flatMap fun y => answers (join x y)
        ∃ pick : P → List Q, (∀ x ∈ xs, pick x ∈ reruns) ∧
          (hits cs (fun c => rowDisagrees node leaf saltBits lv size (l + 1)
            (pool (read c) (pick (read c))) (answers c)) : ℝ) * reruns.length ≤
            ((2 ^ lv.d : ℕ) : ℝ) / (Real.exp 1 * n) * (Transfer.pairs cs reruns).length +
            hits (Transfer.pairs cs reruns) (fun t => (findRowCollision node leaf saltBits lv size (l + 1)
              (pool (read t.1) t.2) (answers t.1)).isSome) := by
  intro cs lv size
  obtain ⟨P, Q, xs, ys, join, read, split, back, same⟩ := masked_session_at_cap elements S l second valid
  refine ⟨P, Q, xs, ys, join, read, split, back, same, ?_⟩
  intro σ n pos answers reruns pool
  refine rows_at_split node leaf saltBits lv size (l + 1) cs many xs ys join read split back answers n ?_
  intro x hx
  obtain ⟨cap,stable,key⟩ := fixed σ
  have fit (y) (hy : y ∈ ys) : (join x y).Fit := by
    apply fit_maskedSession (elements := elements)
    exact split.mem_iff.mpr (List.mem_map.mpr ⟨(x, y), mem_pairs.mpr ⟨hx, hy⟩, rfl⟩)
  exact hits_at_cap node leaf saltBits lv size (l + 1) ys n pos
    (fun y => entries σ (join x y)) (fun y => cap (join x y))
    (fun y hy z hz => stable _ _ (fit y hy) (fit z hz)
      ((same _ _).mp ((back x hx y).trans (back x hx z).symm)))
    (fun y hy => key _ (fit y hy))

end Constructions.FlockTyped
