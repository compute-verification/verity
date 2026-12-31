module

public import Proofs.Constructions.FlockTyped.Counts.Blocks
public import Proofs.Constructions.FlockTyped.Counts.Reruns
import Mathlib.Data.Finset.Max
import security.Proofs.Transfer.Finite

/-! Fix comparison runs for each prefix while counting collisions on independent reruns. -/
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

variable {C P Q : Type}

theorem Splits.suffix_ne_nil {cs : List C} {xs : List P} {ys : List Q} {join : P → Q → C}
    (split : Splits cs xs ys join) (many : cs ≠ []) : ys ≠ [] := by
  intro eq
  have len := split.length_eq
  rw [List.length_map, Transfer.pairs_length, eq, List.length_nil, Nat.mul_zero] at len
  exact many (List.length_eq_zero_iff.mp len)

private theorem rate_bound {X Y : Type} (xs : List X) (ys : List Y) (nonempty : ys ≠ [])
    (a b : ℕ) (r : ℝ)
    (bound : (a : ℝ) * ys.length ≤ r * (Transfer.pairs xs ys).length + b) (many : xs ≠ []) :
    (a : ℝ) ≤ (r + b / (Transfer.pairs xs ys).length) * xs.length := by
  have hx : (0 : ℝ) < xs.length := by exact_mod_cast List.length_pos_iff.mpr many
  have hy : (0 : ℝ) < ys.length := by exact_mod_cast List.length_pos_iff.mpr nonempty
  apply (mul_le_mul_iff_left₀ hy).mp
  refine bound.trans_eq ?_
  rw [Transfer.pairs_length, Nat.cast_mul, mul_assoc, add_mul, div_mul_cancel₀ _ (by positivity)]

theorem Splits.rerun_rate {cs : List C} {xs : List P} {ys : List Q} {join : P → Q → C}
    (split : Splits cs xs ys join) (many : cs ≠ []) (n a b : ℕ) (rate : ℝ)
    (bound : (a : ℝ) * (seqs ys n).length ≤ rate * (Transfer.pairs cs (seqs ys n)).length + b) :
    (a : ℝ) ≤ (rate + b / (Transfer.pairs cs (seqs ys n)).length) * cs.length := by
  apply rate_bound cs (seqs ys n) _ a b rate bound many
  rw [← List.length_pos_iff, length_seqs]
  exact pow_pos (List.length_pos_iff.mpr (split.suffix_ne_nil many)) n

private theorem on_split (cs : List C) (xs : List P) (ys : List Q) (join : P → Q → C)
    (split : Splits cs xs ys join) (event : C → Prop) :
    hits cs event = hits (Transfer.pairs xs ys) (fun p => event (join p.1 p.2)) := by
  classical
  exact (show hits cs event = hits ((Transfer.pairs xs ys).map fun p => join p.1 p.2) event from
    split.countP_eq _).trans (hits_map _ _ _)

/-- Transfer a conditional comparison bound to the original experiment.
Only the suffix is resampled. Repeated prefixes use the same comparison. -/
theorem comparison_at_split (cs : List C) (many : cs ≠ []) (xs : List P) (ys : List Q)
    (join : P → Q → C) (read : C → P) (split : Splits cs xs ys join)
    (back : ∀ x ∈ xs, ∀ y, read (join x y) = x) (n : ℕ) (rate : ℝ)
    (bad clash : P → C → List Q → Prop)
    (each : ∀ x ∈ xs, ys ≠ [] →
      let reruns := seqs ys n
      let trials := Transfer.pairs ys reruns
      ∃ zs ∈ reruns, (hits ys (fun y => bad x (join x y) zs) : ℝ) * reruns.length ≤
        rate * trials.length + hits trials (fun t => clash x (join x t.1) t.2)) :
    let reruns := seqs ys n
    ∃ pick : P → List Q, (∀ x ∈ xs, pick x ∈ reruns) ∧
      (hits cs (fun c => bad (read c) c (pick (read c))) : ℝ) * reruns.length ≤
        rate * (Transfer.pairs cs reruns).length +
        hits (Transfer.pairs cs reruns) (fun t => clash (read t.1) t.1 t.2) := by
  intro reruns
  have len := split.length_eq
  rw [List.length_map, Transfer.pairs_length] at len
  have hy := split.suffix_ne_nil many
  let loss := rate * (Transfer.pairs ys reruns).length
  obtain ⟨pick, mem, bound⟩ := fix_by_prefix xs ys reruns []
    (fun x y zs => bad x (join x y) zs) (fun x t => clash x (join x t.1) t.2) loss
    (fun x hx => each x hx hy)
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
  rw [changeCount (fun x c => bad x c (pick x)), collisionCount clash]
  refine bound.trans_eq ?_
  unfold loss
  rw [Transfer.pairs_length, Transfer.pairs_length, len]
  push_cast
  ring

/-- Charge missing evidence on each suffix and measure conflicts in
a separate experiment with independent suffixes. -/
theorem missing_or_collision (cs : List C) (many : cs ≠ []) (xs : List P) (ys : List Q)
    (join : P → Q → C) (read : C → P) (split : Splits cs xs ys join)
    (back : ∀ x ∈ xs, ∀ y, read (join x y) = x) (n : ℕ) (rate : ℝ)
    (missing clash : P → C → List Q → Prop)
    (loss : ∀ x ∈ xs, let trials := Transfer.pairs ys (seqs ys n)
      (hits trials (fun t => missing x (join x t.1) t.2) : ℝ) ≤ rate * trials.length) :
    let trials := Transfer.pairs cs (seqs ys n)
    ∃ pick : P → List Q, (∀ x ∈ xs, pick x ∈ seqs ys n) ∧
      (hits cs (fun c => missing (read c) c (pick (read c)) ∨
        clash (read c) c (pick (read c))) : ℝ) ≤
        (rate + (hits trials (fun t => clash (read t.1) t.1 t.2) : ℝ) / trials.length) * cs.length := by
  obtain ⟨pick, mem, bound⟩ := comparison_at_split cs many xs ys join read split back n rate
    (fun p c zs => missing p c zs ∨ clash p c zs) clash (fun x hx hy => by
      have nonempty : seqs ys n ≠ [] := by
        rw [← List.length_pos_iff, length_seqs]
        exact pow_pos (List.length_pos_iff.mpr hy) n
      exact fix_reruns ys (seqs ys n) nonempty _ _ (fun t => clash x (join x t.1) t.2)
        (fun _ h => h) _ (loss x hx))
  exact ⟨pick, mem, split.rerun_rate many n _ _ _ bound⟩

end Constructions.FlockTyped
