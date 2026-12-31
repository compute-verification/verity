module

public import Proofs.Constructions.FlockTyped.InnerColumns
public import Proofs.Constructions.FlockTyped.Counts.Reruns

/-! Recover a partial table by rerunning a prover from a fixed pad root.
The current run never participates in choosing the table. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Constructions.Common

variable {F Digest : Type} [DecidableEq Digest] (node : Digest → Digest → Digest)
  (leaf : List Word → List Bool → Digest) (saltBits : ℕ) (unpack : F → Word) (root : Digest) (depth : ℕ)

/-- Only a path to this root at the requested position can fill the slot. -/
def saveColumn (j : ℕ) (entry : ℕ × (F × F) × List Bool × List Digest) :
    Option ((F × F) × List Bool × List Digest) :=
  let (i, (u, v), salt, path) := entry
  if i == j && opens node leaf saltBits [root] 0 depth 2 j [unpack u, unpack v] salt path
  then some entry.2 else none

variable {X : Type} (entries : X → List (ℕ × (F × F) × List Bool × List Digest))

/-- Record the first verifying answer to each query across all reruns. -/
def savedColumn (runs : List X) (j : ℕ) :=
  (runs.flatMap entries).findSome? (saveColumn node leaf saltBits unpack root depth j)

theorem savedColumn_valid (runs : List X) (j : ℕ) {answer : (F × F) × List Bool × List Digest}
    (found : savedColumn node leaf saltBits unpack root depth entries runs j = some answer) :
    opens node leaf saltBits [root] 0 depth 2 j [unpack answer.1.1, unpack answer.1.2] answer.2.1 answer.2.2 = true := by
  obtain ⟨⟨i, uv, salt, path⟩, _, h⟩ := List.exists_of_findSome?_eq_some found
  simp only [saveColumn] at h
  split at h
  · next good =>
    cases h
    exact (Bool.and_eq_true_iff.mp good).2
  · contradiction

/-- An authenticated position supplied only by the fresh run costs at
most N/(e·n) of all draws for N positions and n independent reruns. -/
theorem hits_unsaved (draws : List X) (n : ℕ) (pos : 0 < n) :
    let samples := Transfer.pairs draws (seqs draws n)
    (hits samples (fun d => ∃ j < 2 ^ depth,
      (savedColumn node leaf saltBits unpack root depth entries [d.1] j).isSome = true ∧
      savedColumn node leaf saltBits unpack root depth entries d.2 j = none) : ℝ) ≤
        ((2 ^ depth : ℕ) : ℝ) / (Real.exp 1 * n) * samples.length := by
  intro samples
  refine fresh_alone_any draws n (2 ^ depth) pos
    (fun j x => (savedColumn node leaf saltBits unpack root depth entries [x] j).isSome = true) _ ?_
  rintro d _ ⟨j, lt, fresh, missing⟩
  refine ⟨j, lt, fresh, ?_⟩
  intro x hx seen
  simp only [savedColumn, List.flatMap_cons, List.flatMap_nil, List.append_nil, List.findSome?_isSome_iff] at seen
  obtain ⟨a, ha, ok⟩ := seen
  have empty := List.findSome?_eq_none_iff.mp missing a (List.mem_flatMap.mpr ⟨x, hx, ha⟩)
  rw [empty] at ok
  contradiction

/-- The completed table is fixed by the reruns alone, even at positions
they never opened. Use zero there. -/
def columnTable [Zero F] (runs : List X) (j : ℕ) :=
  (savedColumn node leaf saltBits unpack root depth entries runs j).getD ((0, 0), [], [])

variable [Add F] [Mul F] [Zero F] [OfNat F 1] [DecidableEq F] {S : Constraints}
  (tauLeaf : Word → List Bool → Digest) (point : ℕ → F) (low : F → ℕ)
  (rows : List (Equation (Affine F (padCount S)))) (r : InnerResponse F Digest) (c : InnerCoins F)

/-- Outside the event counted by hits_unsaved, every position of a
passing check has a saved path. The fresh openings can be part of a
larger transcript, and need not be the ones selected by the reruns. -/
theorem checkInner_saved (runs : List X) (x : X) (o : InnerOpenings F Digest)
    (record : (columnsAt (k := padCount S) low c.columns).zip
      (o.columns.zip (o.salts.zip o.paths)) ⊆ entries x)
    (covered : ∀ j < 2 ^ innerDepth (padCount S),
      (savedColumn node leaf saltBits unpack root (innerDepth (padCount S)) entries [x] j).isSome = true →
      savedColumn node leaf saltBits unpack root (innerDepth (padCount S)) entries runs j ≠ none) :
    let test := checkInner (S := S) node leaf tauLeaf saltBits unpack point low root rows r c o
    let saved := columnTable node leaf saltBits unpack root (innerDepth (padCount S)) entries runs
    Hold test.1 → test.2 = true → ∀ j ∈ columnsAt (k := padCount S) low c.columns,
      opens node leaf saltBits [root] 0 (innerDepth (padCount S)) 2 j
        [unpack (saved j).1.1, unpack (saved j).1.2] (saved j).2.1 (saved j).2.2 = true := by
  intro test saved eqs ok j hj
  obtain ⟨u, v, salt, path, mem, auth, _⟩ := checkInner_column node leaf tauLeaf saltBits unpack
    point low root rows r c o eqs ok j hj
  have lt : j < 2 ^ innerDepth (padCount S) := by
    obtain ⟨w, _, rfl⟩ := List.mem_map.mp hj
    exact Nat.mod_lt _ (Nat.two_pow_pos _)
  have found := covered j lt (by
    unfold savedColumn
    rw [List.flatMap_cons, List.flatMap_nil, List.append_nil]
    exact List.findSome?_isSome_iff.mpr ⟨_, record mem, by simp [saveColumn, auth]⟩)
  obtain ⟨a, h⟩ := Option.ne_none_iff_exists'.mp found
  have eq : saved j = a := by simp [saved, columnTable, h]
  rw [eq]
  exact savedColumn_valid node leaf saltBits unpack root _ entries runs j h

/-- The sampling bound for the table actually recovered from the reruns.
Even the fresh transcript may be chosen after seeing all the positions.
The two exceptional events are exactly a missing position and a collision. -/
theorem hits_checkInner_reruns (runs : List X) (elements : List F) (inj : Function.Injective unpack)
    (D : Finset ℕ) (inside : D ⊆ Finset.range (2 ^ innerDepth (padCount S)))
    (uniform : ∀ v < 2 ^ innerDepth (padCount S),
      hits elements (fun x => low x % 2 ^ innerDepth (padCount S) = v) *
        2 ^ innerDepth (padCount S) = elements.length) :
    let depth := innerDepth (padCount S)
    let saved := columnTable node leaf saltBits unpack root depth entries runs
    let read := savedColumn node leaf saltBits unpack root depth entries
    (∀ j ∈ D, codeAt r.y (point j) ≠ (saved j).1.1 + c.β * (saved j).1.2) →
    hits (seqs elements innerQueries) (fun xs => ∃ (x : X) (o : InnerOpenings F Digest),
      let js := columnsAt (k := padCount S) low xs
      let test := checkInner (S := S) node leaf tauLeaf saltBits unpack point low root rows r
        { c with columns := xs } o
      js.zip (o.columns.zip (o.salts.zip o.paths)) ⊆ entries x ∧
      Hold test.1 ∧ test.2 = true ∧
      (∀ j < 2 ^ depth, (read [x] j).isSome = true → read runs j ≠ none) ∧
      columnCollision node leaf saltBits unpack root depth saved js o = none) *
      (2 ^ depth) ^ innerQueries ≤ (elements.length * (2 ^ depth - D.card)) ^ innerQueries := by
  intro depth saved read diff
  refine (Nat.mul_le_mul_right _ (hits.mono _ ?_)).trans
    (hits_checkInner node leaf tauLeaf saltBits unpack point low root rows r c elements inj saved D inside diff uniform)
  rintro xs ⟨x, o, record, eqs, ok, covered, clean⟩
  refine ⟨o, eqs, ok, fun j hj _ => ?_, clean⟩
  exact checkInner_saved node leaf saltBits unpack root entries tauLeaf point low rows r
    { c with columns := xs } runs x o record covered eqs ok j hj

end Constructions.FlockTyped
