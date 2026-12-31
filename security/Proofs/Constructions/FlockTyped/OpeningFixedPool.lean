module

public import Proofs.Constructions.FlockTyped.OpeningRecovery
import Mathlib.Data.Finset.Max

/-! Fixing one word across the continuations of a cap. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Common

/-- A single choice of reruns does at least as well as the average,
counting both errors together. Only the comparison word in the proof
uses this choice. The collision experiment samples independent reruns. -/
theorem fix_reruns {X Y : Type} (xs : List X) (ys : List Y) (many : ys ≠ [])
    (bad lost clash : X × Y → Prop) (covers : ∀ p, bad p → lost p ∨ clash p)
    (b : ℝ) (loss : (hits (Transfer.pairs xs ys) lost : ℝ) ≤ b) :
    ∃ y ∈ ys, (hits xs (fun x => bad (x, y)) : ℝ) * ys.length ≤
      b + hits (Transfer.pairs xs ys) clash := by
  classical
  let count := fun y => hits xs fun x => bad (x, y)
  obtain ⟨y, mem, best⟩ := Finset.exists_min_image ys.toFinset count
    (by simpa [List.toFinset_nonempty_iff] using many)
  refine ⟨y, List.mem_toFinset.mp mem, ?_⟩
  have le : count y * ys.length ≤ hits (Transfer.pairs xs ys) bad := by
    rw [Transfer.pairs, hits.columns, Nat.mul_comm, ← sum_const]
    exact sum_le ys fun z hz => best z (List.mem_toFinset.mpr hz)
  have both := le.trans (hits.split _ covers)
  exact (show (count y : ℝ) * ys.length ≤ (hits (Transfer.pairs xs ys) lost : ℝ) +
    hits (Transfer.pairs xs ys) clash by exact_mod_cast both).trans (add_le_add_left loss _)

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


/-- Choose the same reruns whenever a prefix is repeated. Summing
over prefixes preserves their multiplicities and incurs no union
bound over possible prefixes. -/
theorem fix_by_prefix {A B C : Type} (xs : List A) (ys : List B) (zs : List C)
    (defaultSeed : C) (bad : A → B → C → Prop) (clash : A → B × C → Prop) (loss : ℝ)
    (localBound : ∀ x ∈ xs, ∃ z ∈ zs, (hits ys (fun y => bad x y z) : ℝ) * zs.length ≤
      loss + hits (Transfer.pairs ys zs) (clash x)) :
    ∃ pick : A → C, (∀ x ∈ xs, pick x ∈ zs) ∧
      (hits (Transfer.pairs xs ys) (fun p => bad p.1 p.2 (pick p.1)) : ℝ) * zs.length ≤
        xs.length * loss + hits (Transfer.pairs xs (Transfer.pairs ys zs)) (fun p => clash p.1 p.2) := by
  classical
  let pick := fun x => if h : x ∈ xs then (localBound x h).choose else defaultSeed
  have chosen (x : A) (hx : x ∈ xs) : pick x ∈ zs ∧
      (hits ys (fun y => bad x y (pick x)) : ℝ) * zs.length ≤
        loss + hits (Transfer.pairs ys zs) (clash x) := by
    simp only [pick, dite_eq_left hx]
    exact (localBound x hx).choose_spec
  refine ⟨pick, fun x hx => (chosen x hx).1, ?_⟩
  rw [Transfer.pairs, hits.rows, Transfer.pairs, hits.rows]
  have bound := fun x hx => (chosen x hx).2
  clear chosen
  generalize pick = f at bound ⊢
  clear pick localBound
  induction xs with
  | nil => simp
  | cons x xs ih =>
    simp only [List.map_cons, List.sum_cons, List.length_cons, Nat.cast_add, Nat.cast_one, add_mul, one_mul]
    exact (add_le_add (bound x List.mem_cons_self)
      (ih (fun a ha => bound a (List.mem_cons_of_mem _ ha)))).trans_eq (by ring)

end Constructions.FlockTyped
