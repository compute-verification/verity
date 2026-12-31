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

private theorem on_split (cs : List C) (xs : List P) (ys : List Q) (join : P → Q → C)
    (split : Splits cs xs ys join) (event : C → Prop) :
    hits cs event = hits (Transfer.pairs xs ys) (fun p => event (join p.1 p.2)) := by
  classical
  exact (show hits cs event = hits ((Transfer.pairs xs ys).map fun p => join p.1 p.2) event from
    split.countP_eq _).trans (hits_map _ _ _)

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
  have len := split.length_eq
  rw [List.length_map, Transfer.pairs_length] at len
  have hy : ys ≠ [] := by
    intro eq
    exact many (List.length_eq_zero_iff.mp (by simp [len, eq]))
  let bad := fun x y zs => rowDisagrees node leaf saltBits lv width l (pool x zs) (answers (join x y))
  let clash := fun x (t : Q × List Q) =>
    (findRowCollision node leaf saltBits lv width l (pool x t.2) (answers (join x t.1))).isSome = true
  let loss := ((2 ^ lv.d : ℕ) : ℝ) / (Real.exp 1 * n) * (Transfer.pairs ys reruns).length
  obtain ⟨pick, mem, bound⟩ := fix_by_prefix xs ys reruns [] bad clash loss (fun x hx => by
    simp only [clash, findRowCollision_iff]
    exact fixed_rows node leaf saltBits lv width l ys hy n (fun y => answers (join x y)) (lost x hx))
  refine ⟨pick, mem, ?_⟩
  have changeCount (E : P → C → Prop) :
      hits cs (fun c => E (read c) c) = hits (Transfer.pairs xs ys) (fun p => E p.1 (join p.1 p.2)) := by
    rw [on_split cs xs ys join split]
    exact hits_congr _ fun p hp => by rw [back p.1 (mem_pairs.mp hp).1]
  have collisionCount (E : P → C → List Q → Prop) :
      hits (Transfer.pairs cs reruns) (fun t => E (read t.1) t.1 t.2) =
        hits (Transfer.pairs xs (Transfer.pairs ys reruns)) (fun t => E t.1 (join t.1 t.2.1) t.2.2) := by
    rw [Transfer.pairs, hits.columns, Transfer.pairs, hits.rows]
    simp only [Transfer.pairs, hits.columns]
    have each (zs : List Q) := changeCount (fun x c => E x c zs)
    simp only [each, Transfer.pairs, hits.rows]
    exact sum_swap reruns xs (fun zs x => hits ys fun y => E x (join x y) zs)
  rw [changeCount (fun x c => rowDisagrees node leaf saltBits lv width l (pool x (pick x)) (answers c)),
    collisionCount (fun x c zs => (findRowCollision node leaf saltBits lv width l (pool x zs) (answers c)).isSome)]
  refine bound.trans_eq ?_
  unfold loss
  rw [Transfer.pairs_length, Transfer.pairs_length, len]
  push_cast
  ring

end Constructions.FlockTyped
