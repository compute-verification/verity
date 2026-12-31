module

public import Proofs.Constructions.FlockTyped.OpeningRecovery
public import Proofs.Constructions.FlockTyped.Counts.Comparison

/-! Fixing one word across the continuations of a cap. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Common

/-- With a common cap, a single pool recovers the rows across the
whole continuation list except for the missing-position loss and the
success count of a collision finder on independently drawn transcripts. -/
theorem fixed_rows {X Digest : Type} [DecidableEq Digest]
    (node : Digest → Digest → Digest) (leaf : List Word → List Bool → Digest)
    (saltBits : ℕ) (lv : Level) (width l : ℕ) (draws : List X) (many : draws ≠ [])
    (n : ℕ) (answers : X → List (Entry Digest)) :
    let trials := Transfer.pairs draws (seqs draws n)
    let pool := fun ys : List X => ys.flatMap answers
    let ok := fun e : Entry Digest => opens node leaf saltBits e.cap lv.cap lv.d width e.pos e.row e.salt e.path = true
    let loss := ((2 ^ lv.d : ℕ) : ℝ) / (Real.exp 1 * n) * trials.length
    (hits trials (fun x => ∃ e ∈ answers x.1, e.level = l ∧ ok e ∧
      savedRow node leaf saltBits e.cap lv width (pool x.2) e.pos = none) : ℝ) ≤ loss →
    ∃ ys ∈ seqs draws n,
      (hits draws (fun c => ∃ e ∈ answers c, e.level = l ∧ ok e ∧
        e.row ≠ recoveredWord node leaf saltBits e.cap lv width (pool ys) e.pos) : ℝ) *
          (seqs draws n).length ≤ loss +
        hits trials (fun x => ∃ e ∈ answers x.1, e.level = l ∧
          rowBreak node leaf saltBits e.cap lv width (pool x.2) e ≠ none) := by
  intro trials pool ok loss bound
  have nonempty : seqs draws n ≠ [] := by
    apply List.ne_nil_of_length_pos
    rw [length_seqs]
    exact pow_pos (List.length_pos_iff.mpr many) n
  refine fix_reruns draws (seqs draws n) nonempty
    (fun x => ∃ e ∈ answers x.1, e.level = l ∧ ok e ∧
      e.row ≠ recoveredWord node leaf saltBits e.cap lv width (pool x.2) e.pos) _ _ ?_ loss bound
  rintro x ⟨e, mem, lev, good, ne⟩
  by_cases h : savedRow node leaf saltBits e.cap lv width (pool x.2) e.pos = none
  · exact .inl ⟨e, mem, lev, good, h⟩
  · exact .inr ⟨e, mem, lev, fun eq => ne (recoveredWord_eq node leaf saltBits e.cap lv width
      (pool x.2) e good h eq)⟩

end Constructions.FlockTyped
