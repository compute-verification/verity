module

public import Proofs.Constructions.FlockTyped.OpeningHiddenBatch
public import Proofs.Constructions.FlockTyped.OpeningSamplePrefix

/-! The first masked level after blinding. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity

variable {F : Type} [Field F] [CharP F 2] [Extension F]

/-- If every listed table on the blinded claim is far from the corrected
rows, the two samples and the subsequent queries leave no listed table
on the new claim outside the ordinary sampling and query errors. -/
theorem hidden_samples_queries (packing : Packing F) (ω : ℕ → F) (padding : F)
    (lv : Level) (rep : ℕ) (pair : Wide F × Wide F) (ybar : List (Wide F))
    (low : F → ℕ) (elements : List F) (nodup : elements.Nodup)
    (radius : ℕ) (word : ℕ → List Word) (rounds : List (Wide F))
    (V : Front F) (size : V.size = 2 ^ (lv.cols + 1)) (A : Wide F)
    (tables : List (ℕ → F))
    (Y₀ : (Fin (lv.cols + 1) → F) → Wide F)
    (Y₁ : (Fin (lv.cols + 1) → F) → F → (Fin (lv.cols + 1) → F) → Wide F)
    (B : List (List F × F) → Wide F)
    (claim : ∀ z₀ β₀ z₁ β₁, B [(List.ofFn z₀, β₀), (List.ofFn z₁, β₁)] =
      A + Y₀ z₀ * β₀ + Y₁ z₀ β₀ z₁ * β₁)
    (far : ∀ g ∈ tables, (V.withTable g).inner = A →
      radius < hits (List.range (2 ^ lv.d)) fun p =>
        (word p).length ≠ 2 ^ lv.lanes + extraLanes ∨
          hiddenFold packing ω padding lv rep pair ybar rounds word p ≠ encodeAt ω lv g p)
    (uniform : ∀ t ≤ lv.d, ∀ v < 2 ^ t, hits elements (fun x => low x % 2 ^ t = v) * 2 ^ t = elements.length)
    (K : ℕ) (hK : (lv.strata.flatMap fun c => (List.range (2 ^ c)).map fun s => (c, s)).length ≤ 2 ^ K) :
    let Q := (lv.strata.flatMap fun c => (List.range (2 ^ c)).map fun s => (c, s)).length
    let n := lv.cols + 1
    let q := elements.length
    let L := tables.length
    let samples := sampleDraws elements n
    let queries := draws elements (Q + K + 1)
    hits (Transfer.pairs samples queries) (fun (s, r) =>
      let pos := positions low lv (List.ofFn fun i : Fin Q => r ⟨i.val, by omega⟩)
      let alpha := List.ofFn fun j : Fin K => r ⟨Q + j.val, by omega⟩
      let β := r ⟨Q + K, by omega⟩
      let rows := pos.map word
      (∀ j < Q, (word (pos.getD j 0)).length = 2 ^ lv.lanes + extraLanes) ∧
      ∃ g ∈ tables,
        B s + blindSum ω packing.pack padding lv rep pair ybar pos alpha rows * β +
          Wide.lift (A := F) (enforced packing.pack rounds alpha (rows.map (·.take (2 ^ lv.lanes)))) * β =
            (((V.sampled s).join (consistency ω lv pos alpha) β).withTable g).inner) ≤
      ((L + L) * (2 * q ^ (2 * n + 1)) +
        L * L * (n * q ^ (n - 1) * (q * (n * q ^ (n - 1) * q)))) * queries.length +
      samples.length * (((q * (2 ^ lv.d - (radius + 1))) ^ Q / (2 ^ lv.d) ^ Q * q ^ K +
        q ^ Q * (K * q ^ (K - 1))) * q + (1 + L) * q ^ (Q + K)) := by
  intro Q n q L samples queries
  refine sample_prefix elements nodup n V size A Y₀ Y₁ B claim tables queries _ _ ?_
  intro s old unique
  refine hidden_queries_prefix packing ω padding lv rep pair ybar low elements nodup radius word rounds
    (V.sampled s) ((sampled_size s V).trans size) (B s) (· ∈ tables) L tables le_rfl
    (fun g hg => ⟨g, hg, fun _ _ => rfl⟩) ?_ (fun g hg eq => far g hg (old g hg eq)) uniform K hK
  intro g u hg hu eg eu
  rw [sampled_size]
  exact unique g u hg hu eg eu

end Constructions.FlockTyped
