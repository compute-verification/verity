module

public import Proofs.Constructions.FlockTyped.MerkleBinding
public import Proofs.Constructions.Reruns

/-! Recovering rows after the prover has sent a Merkle cap. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Constructions.Common

variable {Digest : Type} [DecidableEq Digest] (node : Digest → Digest → Digest)
  (leaf : List Word → List Bool → Digest) (saltBits : ℕ) (cap : List Digest) (lv : Level) (width : ℕ)

/-- Check a row against the fixed cap, ignoring the cap and level
reported alongside it. Keep the path to account for disagreements. -/
def savedRow (pool : List (Entry Digest)) (j : ℕ) : Option (Entry Digest) :=
  pool.find? fun e => e.pos == j && opens node leaf saltBits cap lv.cap lv.d width j e.row e.salt e.path

/-- Any disagreement with a saved row supplies the two inputs of
a collision, including when the prover varies its salts. -/
def savedRowCollision (pool : List (Entry Digest)) (j : ℕ) (e a : Entry Digest)
    (saved : savedRow node leaf saltBits cap lv width pool j = some a)
    (ok : opens node leaf saltBits cap lv.cap lv.d width j e.row e.salt e.path = true)
    (ne : e.row ≠ a.row) :
    HashCollision (fun x : List Word × List Bool => leaf x.1 x.2) ⊕
      HashCollision (fun x : Digest × Digest => node x.1 x.2) :=
  pathCollision node leaf saltBits ne ok (by
    have h := List.find?_some saved
    simp only [Bool.and_eq_true] at h
    exact h.2)

/-- The probability that a fresh run opens a new position is at most
the number of positions divided by e times the rerun count. Every run
can open many rows, repeat positions, stop, or send malformed paths. -/
theorem hits_new_row {X : Type} (draws : List X) (n : ℕ) (pos : 0 < n)
    (answers : X → List (Entry Digest)) :
    let trials := Transfer.pairs draws (seqs draws n)
    (hits trials (fun d => ∃ e ∈ answers d.1, e.pos < 2 ^ lv.d ∧
      opens node leaf saltBits cap lv.cap lv.d width e.pos e.row e.salt e.path = true ∧
      savedRow node leaf saltBits cap lv width (d.2.flatMap answers) e.pos = none) : ℝ) ≤
        ((2 ^ lv.d : ℕ) : ℝ) / (Real.exp 1 * n) * trials.length := by
  intro trials
  refine fresh_alone_any draws n (2 ^ lv.d) pos (fun j x => ∃ e ∈ answers x, e.pos = j ∧
    opens node leaf saltBits cap lv.cap lv.d width j e.row e.salt e.path = true) _ ?_
  rintro d _ ⟨e, mem, lt, ok, missing⟩
  refine ⟨e.pos, lt, ⟨e, mem, rfl, ok⟩, ?_⟩
  rintro x hx ⟨a, ha, eq, valid⟩
  have no := List.find?_eq_none.mp missing a (List.mem_flatMap.mpr ⟨x, hx, ha⟩)
  simp [eq, valid] at no

/-- Restrict the new-row bound to entries at one level. Only entries
that were actually received need to agree on the commitment. -/
theorem hits_at_cap {X : Type} (l : ℕ) (draws : List X) (n : ℕ) (pos : 0 < n)
    (answers : X → List (Entry Digest))
    (key : ∀ c ∈ draws, ∀ e ∈ answers c, e.level = l → e.cap = cap ∧ e.pos < 2 ^ lv.d) :
    let trials := Transfer.pairs draws (seqs draws n)
    (hits trials (fun x => ∃ e ∈ answers x.1, e.level = l ∧
      opens node leaf saltBits e.cap lv.cap lv.d width e.pos e.row e.salt e.path = true ∧
      savedRow node leaf saltBits e.cap lv width (x.2.flatMap answers) e.pos = none) : ℝ) ≤
      ((2 ^ lv.d : ℕ) : ℝ) / (Real.exp 1 * n) * trials.length := by
  refine le_trans ?_ (hits_new_row node leaf saltBits cap lv width draws n pos answers)
  apply Nat.cast_le.mpr
  refine hits.mono_mem _ ?_
  rintro x hx ⟨e, mem, level, ok, missing⟩
  obtain ⟨eq, lt⟩ := key x.1 (mem_pairs.mp hx).1 e mem level
  rw [eq] at ok missing
  exact ⟨e, mem, lt, ok, missing⟩

/-- Check the fresh entry and compare it with the first verified
opening in the pool. No search over unobserved hash inputs. -/
def rowBreak (pool : List (Entry Digest)) (e : Entry Digest) :
    Option (HashCollision (fun x : List Word × List Bool => leaf x.1 x.2) ⊕
      HashCollision (fun x : Digest × Digest => node x.1 x.2)) :=
  if ok : opens node leaf saltBits cap lv.cap lv.d width e.pos e.row e.salt e.path = true then
    match saved : savedRow node leaf saltBits cap lv width pool e.pos with
    | none => none
    | some a =>
      if ne : e.row ≠ a.row then some (savedRowCollision node leaf saltBits cap lv width pool e.pos e a saved ok ne)
      else none
  else none

/-- The reruns determine a word before the fresh queries. Missing
positions have the empty row, which is never used on the good event. -/
def recoveredWord (pool : List (Entry Digest)) (j : ℕ) : List Word :=
  ((savedRow node leaf saltBits cap lv width pool j).map Entry.row).getD []

theorem recoveredWord_eq (pool : List (Entry Digest)) (e : Entry Digest)
    (ok : opens node leaf saltBits cap lv.cap lv.d width e.pos e.row e.salt e.path = true)
    (seen : savedRow node leaf saltBits cap lv width pool e.pos ≠ none)
    (same : rowBreak node leaf saltBits cap lv width pool e = none) :
    e.row = recoveredWord node leaf saltBits cap lv width pool e.pos := by
  unfold recoveredWord
  unfold rowBreak at same
  simp only [ok, ↓reduceDIte] at same
  split at same
  · rename_i missing
    exact (seen missing).elim
  · rename_i a found
    rw [found]
    split at same
    · contradiction
    · rename_i h
      exact not_not.mp h

/-- A pool per level suffices. In particular both repetitions can
use the same pool at level zero and different pools thereafter. -/
theorem rowsOn_recovered (widthAt : ℕ → Level → ℕ)
    (levels : List (Level × List Digest × List ℕ)) (caps : ℕ → List Digest) (shape : ℕ → Level)
    (o : Openings Digest) (pool : ℕ → List (Entry Digest))
    (ok : opened node leaf saltBits widthAt levels o = true)
    (fixed : ∀ e ∈ entries levels o, e.cap = caps e.level ∧ e.lv = shape e.level)
    (seen : ∀ e ∈ entries levels o, savedRow node leaf saltBits e.cap e.lv (widthAt e.level e.lv)
      (pool e.level) e.pos ≠ none)
    (same : ∀ e ∈ entries levels o, rowBreak node leaf saltBits e.cap e.lv (widthAt e.level e.lv)
      (pool e.level) e = none) :
    let words := fun l => recoveredWord node leaf saltBits (caps l) (shape l) (widthAt l (shape l)) (pool l)
    RowsOn (words 0) words (entries levels o) := by
  intro words e mem
  have eq := recoveredWord_eq node leaf saltBits e.cap e.lv (widthAt e.level e.lv) (pool e.level) e
    (entries_open node leaf saltBits widthAt levels o ok e mem) (seen e mem) (same e mem)
  rw [(fixed e mem).1, (fixed e mem).2] at eq
  change e.row = words e.level e.pos at eq
  split
  · rename_i h
    rw [h] at eq
    exact eq
  · exact eq

end Constructions.FlockTyped
