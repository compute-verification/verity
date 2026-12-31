module

public import Proofs.Constructions.FlockTyped.InnerCheckSound
import security.Proofs.Finite

/-! A single bound for the masked verifier's inner test on arbitrary
responses, apart from the missing-opening and collision events. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Constructions.Common Code
open scoped NNReal

/-- Separate an exceptional prefix from a test on the remaining draws.
The scale allows the second bound to be given without division. -/
private theorem prefix_bound {A B : Type} (as : List A) (bs : List B) (P : A × B → Prop)
    (close : A → Prop) (a b scale : ℕ)
    (first : hits as (fun x => close x ∧ ∃ y, P (x, y)) ≤ a)
    (last : ∀ x, ¬ close x → hits bs (fun y => P (x, y)) * scale ≤ b) :
    hits (Transfer.pairs as bs) P * scale ≤
      a * bs.length * scale + as.length * b := by
  classical
  let early := fun x => close x ∧ ∃ y, P (x, y)
  refine (Nat.mul_le_mul_right scale (hits.split _ (b := fun w => early w.1)
    (c := fun w => ¬ close w.1 ∧ P w) ?_)).trans ?_
  · intro w hw
    by_cases h : close w.1
    · exact .inl ⟨h, _, hw⟩
    · exact .inr ⟨h, hw⟩
  rw [Nat.add_mul, Transfer.pairs, hits.rows, sum_hits_const as bs early, hits.rows]
  refine Nat.add_le_add (Nat.mul_le_mul_right _ (Nat.mul_le_mul_right _ first)) ?_
  rw [Nat.mul_comm _ scale, ← sum_mul]
  refine (sum_le (g := fun _ => b) as ?_).trans_eq (sum_const as b)
  intro x _
  rw [Nat.mul_comm scale]
  by_cases h : close x
  · rw [hits.zero _ (fun _ _ e => e.1 h), zero_mul]; exact Nat.zero_le _
  · exact (Nat.mul_le_mul_right _ (hits.mono _ fun _ e => e.2)).trans (last x h)

variable {F Digest Draw Seed : Type} [Field F] [Fintype F] [DecidableEq F] [CharP F 2]
  [DecidableEq Digest] {S : Constraints} [NeZero (padCount S + innerPadding)]

/-- Fix the root and the reruns before the rows. One vector h then works
for all choices respecting the order of the challenges. If a row or the
product fails at h, passing outside the explicit exceptions costs at most
(N+3)/q + (a/N)^168, with q distinct field challenges and a bounding
the number of matching positions of a far word. -/
theorem inner_bound (node : Digest → Digest → Digest) (leaf : List Word → List Bool → Digest)
    (tauLeaf : Word → List Bool → Digest) (saltBits : ℕ) (unpack : F → Word) (inj : Function.Injective unpack)
    (point : ℕ → F) (low : F → ℕ) (root : Digest)
    (entries : Draw → List (ℕ × (F × F) × List Bool × List Digest)) (runs : List Draw)
    (dom : Fin (2 ^ innerDepth (padCount S)) ↪ F) (points : ∀ j, dom j = point j)
    (fits : padCount S + innerPadding ≤ 2 ^ innerDepth (padCount S)) (δ : ℝ≥0)
    (radius : δ ≤ relativeUniqueDecodingRadius
      (ReedSolomon.code dom (padCount S + innerPadding) : Set (Fin (2 ^ innerDepth (padCount S)) → F)))
    (a : ℕ) (limit : ∀ m : ℕ, (m : ℝ≥0) < (1 - δ) * (2 ^ innerDepth (padCount S) : ℕ) → m ≤ a) :
    let depth := innerDepth (padCount S)
    let N := 2 ^ depth
    let saved := columnTable node leaf saltBits unpack root depth entries runs
    let read := savedColumn node leaf saltBits unpack root depth entries
    ∃ h : Fin (padCount S) → F, ∀ (elements : List F), elements.Nodup →
      (∀ v < N, hits elements (fun x => low x % N = v) * N = elements.length) →
      ∀ (rows : List (Equation (Affine F (padCount S)))) (repeated : F) (ρ σ : F → F),
      let n := rows.length + 3
      let pre := Transfer.pairs (Transfer.pairs elements (draws elements n)) elements
      let queries := seqs elements innerQueries
      ∀ (digest : F → (Fin n → F) → Digest) (answer : F → (Fin n → F) → Seed → Option (F × List Bool))
        (seeds : F → (Fin n → F) → List Seed) (response : F → (Fin n → F) → F → List F),
      (¬ (h (Slot.product : Slot S).index = h (Slot.a : Slot S).index * h (Slot.b : Slot S).index ∧
        ∀ e ∈ rows, e.1.eval h = e.2.eval h)) →
      hits (Transfer.pairs pre queries) (fun (((ε, γ), β), xs) =>
        let js := columnsAt (k := padCount S) low xs
        let r : InnerResponse F Digest := ⟨repeated, ρ ε, σ ε, digest ε γ, response ε γ β⟩
        let c : InnerCoins F := ⟨ε, List.ofFn γ, β, xs⟩
        ∃ (x : Draw) (o : InnerOpenings F Digest) (τ : F) (s : List Bool),
          let test := checkInner (S := S) node leaf tauLeaf saltBits unpack point low root rows r c o
          Hold test.1 ∧ test.2 = true ∧
          savedOpening (fun z : F × List Bool => tauLeaf (unpack z.1) z.2) r.sealed
            (answer ε γ) (seeds ε γ) = some (τ, s) ∧
          HashCollision.between (fun z : Word × List Bool => tauLeaf z.1 z.2)
            (unpack o.τ, o.salt) (unpack τ, s) = none ∧
          js.zip (o.columns.zip (o.salts.zip o.paths)) ⊆ entries x ∧
          (∀ j < N, (read [x] j).isSome = true → read runs j ≠ none) ∧
          columnCollision node leaf saltBits unpack root depth saved js o = none) * N ^ innerQueries ≤
        (N + 3) * elements.length ^ (n + 1) * queries.length * N ^ innerQueries +
          pre.length * (elements.length * a) ^ innerQueries := by
  intro depth N saved read
  let U := fun j : Fin N => (saved j).1.1
  let V := fun j : Fin N => (saved j).1.2
  obtain ⟨h, bound⟩ := hits_checkInner_close (Draw := Seed) (S := S) dom fits δ radius U V
    node leaf tauLeaf saltBits unpack inj point low root
  refine ⟨h, ?_⟩
  intro elements nodup uniform rows repeated ρ σ n pre queries digest answer seeds response bad
  let close := fun w : (F × (Fin n → F)) × F => Veil.Agree δ
    (fun j => U j + w.2 * V j) (fun j => codeAt (response w.1.1 w.1.2 w.2) (dom j))
  refine prefix_bound pre queries _ close _ _ _ ?_ ?_
  · refine (hits.mono _ ?_).trans (bound elements nodup rows ρ σ digest answer seeds bad)
    rintro ⟨⟨ε, γ⟩, β⟩ ⟨near, xs, x, o, τ, s, eqs, ok, found, clean, _⟩
    exact ⟨repeated, response ε γ β, xs, o, τ, s, eqs, ok, near, found, clean⟩
  · rintro ⟨⟨ε, γ⟩, β⟩ far
    simp only [close, points] at far
    obtain ⟨m, small, count⟩ := hits_checkInner_far node leaf saltBits unpack root entries tauLeaf point low
      rows ⟨repeated, ρ ε, σ ε, digest ε γ, response ε γ β⟩ ⟨ε, List.ofFn γ, β, []⟩ runs elements inj δ uniform far
    refine (Nat.mul_le_mul_right _ (hits.mono _ ?_)).trans
      (count.trans (Nat.pow_le_pow_left (Nat.mul_le_mul_left _ (limit m small)) _))
    rintro xs ⟨x, o, _, _, eqs, ok, _, _, record, covered, clean⟩
    exact ⟨x, o, record, eqs, ok, covered, clean⟩

end Constructions.FlockTyped
