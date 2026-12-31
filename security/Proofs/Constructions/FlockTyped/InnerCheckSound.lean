module

public import Proofs.Constructions.FlockTyped.InnerRecovery
public import Proofs.Constructions.FlockTyped.InnerSeal
public import Proofs.Constructions.FlockTyped.InnerReruns

/-! The close and far cases for the actual verifier. The pad vector is selected
before any row, and the scalar opening before β. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Constructions.Common Code
open scoped NNReal

/-- For a fixed pair of recovered words, one h works against all later
choices of messages. Outside the two exceptions for the sealed scalar,
count the challenge prefixes permitting *any* passing close answer when
the product or a row is false. The queries may even be chosen by the
prover here. Their randomness is used only for the far case. -/
theorem hits_checkInner_close {F Digest Draw : Type} [Field F] [Fintype F] [DecidableEq F]
    [CharP F 2] [DecidableEq Digest] {S : Constraints} {N : ℕ} [NeZero N]
    [NeZero (padCount S + innerPadding)] (dom : Fin N ↪ F) (fits : padCount S + innerPadding ≤ N)
    (δ : ℝ≥0) (radius : δ ≤ relativeUniqueDecodingRadius
      (ReedSolomon.code dom (padCount S + innerPadding) : Set (Fin N → F))) (U V : Fin N → F)
    (node : Digest → Digest → Digest) (leaf : List Word → List Bool → Digest)
    (tauLeaf : Word → List Bool → Digest) (saltBits : ℕ) (unpack : F → Word)
    (inj : Function.Injective unpack) (point : ℕ → F) (low : F → ℕ) (root : Digest) :
    ∃ h : Fin (padCount S) → F, ∀ (elements : List F), elements.Nodup →
      ∀ (rows : List (Equation (Affine F (padCount S)))) (ρ σ : F → F),
      let n := rows.length + 3
      ∀ (digest : F → (Fin n → F) → Digest) (answer : F → (Fin n → F) → Draw → Option (F × List Bool))
        (runs : F → (Fin n → F) → List Draw),
      (¬ (h (Slot.product : Slot S).index = h (Slot.a : Slot S).index * h (Slot.b : Slot S).index ∧
        ∀ e ∈ rows, e.1.eval h = e.2.eval h)) →
      hits (Transfer.pairs (Transfer.pairs elements (draws elements n)) elements) (fun ((ε, γ), β) =>
        ∃ (repeated : F) (y columns : List F) (o : InnerOpenings F Digest) (τ : F) (salt : List Bool),
        let r : InnerResponse F Digest := ⟨repeated, ρ ε, σ ε, digest ε γ, y⟩
        let c : InnerCoins F := ⟨ε, List.ofFn γ, β, columns⟩
        let test := checkInner (S := S) node leaf tauLeaf saltBits unpack point low root rows r c o
        Hold test.1 ∧ test.2 = true ∧ Veil.Agree δ (fun j => U j + β * V j) (fun j => codeAt y (dom j)) ∧
        savedOpening (fun a : F × List Bool => tauLeaf (unpack a.1) a.2) (digest ε γ)
          (answer ε γ) (runs ε γ) = some (τ, salt) ∧
        HashCollision.between (fun a : Word × List Bool => tauLeaf a.1 a.2)
          (unpack o.τ, o.salt) (unpack τ, salt) = none) ≤ (N + 3) * elements.length ^ (n + 1) := by
  obtain ⟨h, bound⟩ := inner_algebraic (S := S) dom fits δ radius U V
  refine ⟨h, ?_⟩
  intro elements nodup rows ρ σ n digest answer runs bad
  let all := fun ε => rows ++ tripleRows (S := S) ε (ρ ε) (σ ε)
  let saved := fun ε γ => savedOpening (fun a : F × List Bool => tauLeaf (unpack a.1) a.2)
    (digest ε γ) (answer ε γ) (runs ε γ)
  refine (hits.mono _ ?_).trans (bound elements nodup all n (by unfold n; omega)
    (by intro ε; simp [all, tripleRows, n])
    (fun ε => ⟨ρ ε, σ ε, fun _ he => List.mem_append_right _ he⟩)
    (fun ε γ => ((saved ε γ).getD (0, [])).1))
  rintro ⟨⟨ε, γ⟩, β⟩ ⟨repeated, y, columns, o, τ, salt, eqs, ok, close, found, clean⟩
  obtain ⟨len, dot⟩ := checkInner_dot node leaf tauLeaf saltBits unpack point low root rows
    ⟨repeated, ρ ε, σ ε, digest ε γ, y⟩ ⟨ε, List.ofFn γ, β, columns⟩ o inj (answer ε γ) (runs ε γ) τ salt
    eqs ok found clean
  refine ⟨fun good => bad ⟨good.1, fun e he => good.2 e (List.mem_append_left _ he)⟩, y, len, close, ?_⟩
  change saved ε γ = some (τ, salt) at found
  simp only [found, Option.getD_some]
  exact dot


/-- If two words are not close, the set of discrepancies leaves strictly
fewer than (1−δ)N possible hits for a single uniform query. -/
theorem disagreements {K : Type} [Field K] (N : ℕ) (δ : ℝ≥0) (u v : ℕ → K)
    (far : ¬ Veil.Agree δ (fun j : Fin N => u j) (fun j => v j)) :
    ∃ D : Finset ℕ, D ⊆ Finset.range N ∧ (∀ j ∈ D, v j ≠ u j) ∧
      ((N - D.card : ℕ) : ℝ≥0) < (1 - δ) * N := by
  classical
  let same := Finset.univ.filter fun j : Fin N => u j = v j
  let other := Finset.univ \ same
  refine ⟨other.map Fin.valEmbedding, ?_, ?_, ?_⟩
  · intro i hi
    obtain ⟨j, _, rfl⟩ := Finset.mem_map.mp hi
    exact Finset.mem_range.mpr j.isLt
  · intro i hi
    obtain ⟨j, hj, rfl⟩ := Finset.mem_map.mp hi
    exact fun eq => (Finset.mem_sdiff.mp hj).2 (Finset.mem_filter.mpr ⟨Finset.mem_univ _, eq.symm⟩)
  · have le : same.card ≤ N := by simpa using Finset.card_le_univ same
    rw [Finset.card_map, show other.card = N - same.card by
      simp [other, Finset.card_sdiff_of_subset (Finset.subset_univ same)], Nat.sub_sub_self le]
    exact lt_of_not_ge fun h => far ⟨same, h, fun _ hj => (Finset.mem_filter.mp hj).2⟩

variable {F Digest Draw : Type} [Field F] [DecidableEq F] [DecidableEq Digest] {S : Constraints}
  (node : Digest → Digest → Digest) (leaf : List Word → List Bool → Digest) (saltBits : ℕ)
  (unpack : F → Word) (root : Digest) (entries : Draw → List (ℕ × (F × F) × List Bool × List Digest))
  (tauLeaf : Word → List Bool → Digest) (point : ℕ → F) (low : F → ℕ)
  (rows : List (Equation (Affine F (padCount S)))) (r : InnerResponse F Digest) (c : InnerCoins F)

/-- The sampling bound for the table actually recovered from the reruns.
Even the fresh transcript may be chosen after seeing all the positions.
The two exceptional events are exactly a missing position and a collision. -/
theorem hits_checkInner_far (runs : List Draw) (elements : List F) (inj : Function.Injective unpack)
    (δ : ℝ≥0)
    (uniform : ∀ v < 2 ^ innerDepth (padCount S),
      hits elements (fun x => low x % 2 ^ innerDepth (padCount S) = v) *
        2 ^ innerDepth (padCount S) = elements.length) :
    let depth := innerDepth (padCount S)
    let saved := columnTable node leaf saltBits unpack root depth entries runs
    let read := savedColumn node leaf saltBits unpack root depth entries
    ¬ Veil.Agree δ (fun j : Fin (2 ^ depth) => (saved j).1.1 + c.β * (saved j).1.2)
      (fun j => codeAt r.y (point j)) →
    ∃ a : ℕ, (a : ℝ≥0) < (1 - δ) * (2 ^ depth : ℕ) ∧
    hits (seqs elements innerQueries) (fun xs => ∃ (x : Draw) (o : InnerOpenings F Digest),
      let js := columnsAt (k := padCount S) low xs
      let test := checkInner (S := S) node leaf tauLeaf saltBits unpack point low root rows r
        { c with columns := xs } o
      js.zip (o.columns.zip (o.salts.zip o.paths)) ⊆ entries x ∧
      Hold test.1 ∧ test.2 = true ∧
      (∀ j < 2 ^ depth, (read [x] j).isSome = true → read runs j ≠ none) ∧
      columnCollision node leaf saltBits unpack root depth saved js o = none) *
      (2 ^ depth) ^ innerQueries ≤ (elements.length * a) ^ innerQueries := by
  intro depth saved read far
  obtain ⟨D, inside, diff, small⟩ := disagreements (2 ^ depth) δ
    (fun j => (saved j).1.1 + c.β * (saved j).1.2) (fun j => codeAt r.y (point j)) far
  refine ⟨_, small, ?_⟩
  refine (Nat.mul_le_mul_right _ (hits.mono _ ?_)).trans
    (hits_checkInner node leaf tauLeaf saltBits unpack point low root rows r c elements inj saved D inside diff uniform)
  rintro xs ⟨x, o, record, eqs, ok, covered, clean⟩
  refine ⟨o, eqs, ok, fun j hj _ => ?_, clean⟩
  exact checkInner_saved node leaf saltBits unpack root entries tauLeaf point low rows r
    { c with columns := xs } runs x o record covered eqs ok j hj

end Constructions.FlockTyped
