module

public import Proofs.Constructions.FlockTyped.OpeningFixedPool
public import Proofs.Constructions.FlockTyped.Counts.Blocks
import security.Proofs.Transfer.Finite

/-! Recover a word from a challenge prefix and count disagreements on the original draws. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Common

variable {C P Q Digest : Type}

variable [DecidableEq Digest] (node : Digest → Digest → Digest)
  (leaf : List Word → List Bool → Digest) (saltBits : ℕ) (lv : Level) (width l : ℕ)

/-- A verified answer disagrees with the word reconstructed from the pool. -/
def rowDisagrees (pool entries : List (Entry Digest)) : Prop :=
  ∃ e ∈ entries, e.level = l ∧
    opens node leaf saltBits e.cap lv.cap lv.d width e.pos e.row e.salt e.path = true ∧
    e.row ≠ recoveredWord node leaf saltBits e.cap lv width pool e.pos

/-- Return the first collision witnessed by a fresh opening at level l
and an authenticated row from the reruns. -/
def findRowCollision (pool entries : List (Entry Digest)) :=
  entries.findSome? fun e =>
    if e.level = l then rowBreak node leaf saltBits e.cap lv width pool e else none

theorem findRowCollision_iff (pool entries : List (Entry Digest)) :
    (findRowCollision node leaf saltBits lv width l pool entries).isSome ↔
      ∃ e ∈ entries, e.level = l ∧ rowBreak node leaf saltBits e.cap lv width pool e ≠ none := by
  rw [findRowCollision, List.findSome?_isSome_iff]
  apply exists_congr
  intro e
  by_cases h : e.level = l <;> simp [h, Option.isSome_iff_ne_none]

/-- One pool per prefix suffices. The collision term draws the prefix
and a fresh continuation together, then resamples only the continuation.
The probability of missing a position is charged once for the level. -/
theorem rows_at_split (cs : List C) (many : cs ≠ []) (xs : List P) (ys : List Q)
    (join : P → Q → C) (read : C → P) (split : Splits cs xs ys join)
    (back : ∀ x ∈ xs, ∀ y, read (join x y) = x)
    (answers : C → List (Entry Digest)) (n : ℕ)
    (lost : ∀ x ∈ xs,
      let trials := Transfer.pairs ys (seqs ys n)
      let entries := fun y => answers (join x y)
      (hits trials (fun t => ∃ e ∈ entries t.1, e.level = l ∧
        opens node leaf saltBits e.cap lv.cap lv.d width e.pos e.row e.salt e.path = true ∧
        savedRow node leaf saltBits e.cap lv width (t.2.flatMap entries) e.pos = none) : ℝ) ≤
        ((2 ^ lv.d : ℕ) : ℝ) / (Real.exp 1 * n) * trials.length) :
    let reruns := seqs ys n
    let pool := fun x (zs : List Q) => zs.flatMap fun y => answers (join x y)
    ∃ pick : P → List Q, (∀ x ∈ xs, pick x ∈ reruns) ∧
      (hits cs (fun c => rowDisagrees node leaf saltBits lv width l
        (pool (read c) (pick (read c))) (answers c)) : ℝ) * reruns.length ≤
        ((2 ^ lv.d : ℕ) : ℝ) / (Real.exp 1 * n) * (Transfer.pairs cs reruns).length +
        hits (Transfer.pairs cs reruns) (fun t => (findRowCollision node leaf saltBits lv width l
          (pool (read t.1) t.2) (answers t.1)).isSome) := by
  intro reruns pool
  refine comparison_at_split cs many xs ys join read split back n
    (((2 ^ lv.d : ℕ) : ℝ) / (Real.exp 1 * n))
    (fun x c zs => rowDisagrees node leaf saltBits lv width l (pool x zs) (answers c))
    (fun x c zs => (findRowCollision node leaf saltBits lv width l (pool x zs) (answers c)).isSome) ?_
  intro x hx hy
  simp only [findRowCollision_iff]
  exact fixed_rows node leaf saltBits lv width l ys hy n (fun y => answers (join x y)) (lost x hx)

end Constructions.FlockTyped
