module

public import Proofs.Constructions.FlockTyped.OpeningSamplesCount
public import Proofs.Constructions.FlockTyped.Counts.Prefix

/-! Two samples isolate the candidates for the query check. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity

/-- After two samples, except on the stated draws, every listed
table on the new claim was on the old one, and all such tables
agree on the front. A query test may use both facts. -/
theorem sample_prefix {F X : Type} [Field F] [CharP F 2] [Extension F]
    (elements : List F) (nodup : elements.Nodup) (n : ℕ) (V : Front F) (size : V.size = 2 ^ n)
    (A : Wide F) (Y₀ : (Fin n → F) → Wide F) (Y₁ : (Fin n → F) → F → (Fin n → F) → Wide F)
    (B : List (List F × F) → Wide F)
    (claim : ∀ z₀ β₀ z₁ β₁, B [(List.ofFn z₀, β₀), (List.ofFn z₁, β₁)] =
      A + Y₀ z₀ * β₀ + Y₁ z₀ β₀ z₁ * β₁)
    (tables : List (ℕ → F)) (xs : List X) (P : List (List F × F) × X → Prop) (bound : ℕ)
    (rest : ∀ s, (∀ g ∈ tables, ((V.sampled s).withTable g).inner = B s → (V.withTable g).inner = A) →
      (∀ g u, g ∈ tables → u ∈ tables →
        ((V.sampled s).withTable g).inner = B s → ((V.sampled s).withTable u).inner = B s →
        ∀ i < V.size, g i = u i) → hits xs (fun x => P (s, x)) ≤ bound) :
    let q := elements.length
    let L := tables.length
    let samples := sampleDraws elements n
    hits (Transfer.pairs samples xs) P ≤
      ((L + L) * (2 * q ^ (2 * n + 1)) +
       L * L * (n * q ^ (n - 1) * (q * (n * q ^ (n - 1) * q)))) * xs.length +
      samples.length * bound := by
  classical
  intro q L samples
  let off := tables.filter fun g => decide (A ≠ (V.withTable g).inner)
  let on := fun s g => ((V.sampled s).withTable g).inner = B s
  let bad := fun s => (∃ g ∈ off, on s g) ∨
    ∃ g ∈ tables, ∃ u ∈ tables, (∃ i < V.size, g i ≠ u i) ∧ on s g ∧ on s u
  have early := samples_count elements nodup n V size A Y₀ Y₁ off tables
    (fun _ mem => of_decide_eq_true (List.mem_filter.mp mem).2) bad (by
      intro z₀ β₀ z₁ β₁ _ ev
      simp only [bad, on, claim, eq_comm (a := ((V.sampled _).withTable _).inner)] at ev
      exact ev)
  have shorter : off.length ≤ L := List.length_filter_le _ _
  apply Nat.le_of_mul_le_mul_right _ (by decide : 0 < 1)
  rw [Nat.add_mul, Nat.mul_one (samples.length * _)]
  refine prefix_bound samples xs P bad _ _ 1 ?_ ?_
  · refine (hits.mono _ fun _ h => h.1).trans (early.trans ?_)
    exact Nat.add_le_add_right (Nat.mul_le_mul_right _ (Nat.add_le_add_right shorter _)) _
  intro s ok
  rw [Nat.mul_one]
  refine rest s ?_ ?_
  · intro g mem eq
    by_contra ne
    exact ok (.inl ⟨g, List.mem_filter.mpr ⟨mem, decide_eq_true (Ne.symm ne)⟩, eq⟩)
  · intro g u mg mu eg eu i hi
    by_contra ne
    exact ok (.inr ⟨g, mg, u, mu, ⟨i, hi, ne⟩, eg, eu⟩)

end Constructions.FlockTyped
