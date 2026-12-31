module

public import Proofs.Constructions.FlockTyped.OpeningHiddenStep
public import Proofs.Constructions.FlockTyped.OpeningOutOfDomain
public import Proofs.Constructions.FlockTyped.OpeningQueries

/-! The levels after the first have ordinary rows in both modes. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity

variable {F : Type} [Field F] [CharP F 2] [Extension F]
  (packing : Packing F) (ω : ℕ → F) (low : F → ℕ)

/-- A fold of a nearby table cannot satisfy a claim which excludes
all nearby tables after the lane rounds. -/
theorem fold_excluded (S : Constraints) (rad : ℕ → ℕ) (l : ℕ)
    (word : ℕ → List Word) (W : Front F) (rs : List (Wide F)) (nonempty : rs ≠ [])
    (size : (W.rounds true rs).1.size = 2 ^ ((levelOf S.m l).cols + 1)) (A : Wide F)
    (off : ∀ g, Near packing ω (levelOf S.m l) (rad l) word g → A ≠ (foldedAt W rs g).inner)
    (u : ℕ → F) (onClaim : ((W.rounds true rs).1.withTable u).inner = A) :
    ¬ FoldOfNear packing ω S rad word l W rs u := by
  rintro ⟨g, near, fold⟩
  apply off g near
  rw [← onClaim, ← folded_split_inner W rs nonempty g]
  apply withTable_inner
  intro i hi
  rw [size, pow_succ] at hi
  have hy : i / 2 < 2 ^ (levelOf S.m l).cols := by omega
  unfold splitOf
  rw [fold _ hy]
  simp only [unsplit]
  split_ifs <;> exact congrArg u (by omega)

/-- At any ordinary intermediate level, count all ways for the claim to
reach a nearby next table. Only the next word needs a list bound here.
The second answer may depend on the first sample and its batch. -/
theorem suffix_samples_queries (elements : List F) (nodup : elements.Nodup)
    (S : Constraints) (rad : ℕ → ℕ) (l : ℕ) (word wordn : ℕ → List Word)
    (W : Front F) (rs : List (Wide F)) (nonempty : rs ≠ [])
    (size : (W.rounds true rs).1.size = 2 ^ ((levelOf S.m l).cols + 1)) (A : Wide F)
    (off : ∀ g, Near packing ω (levelOf S.m l) (rad l) word g → A ≠ (foldedAt W rs g).inner)
    (fold : Folds packing ω S rad word l W rs)
    (tables : List (ℕ → F))
    (cover : ∀ g, Near packing ω (levelOf S.m (l + 1)) (rad (l + 1)) wordn g →
      ∃ u ∈ tables, ∀ i < (W.rounds true rs).1.size, g i = u i)
    (Y₀ : (Fin ((levelOf S.m l).cols + 1) → F) → F)
    (Y₁ : (Fin ((levelOf S.m l).cols + 1) → F) → F → (Fin ((levelOf S.m l).cols + 1) → F) → F)
    (uniform : ∀ t ≤ (levelOf S.m l).d, ∀ v < 2 ^ t,
      hits elements (fun x => low x % 2 ^ t = v) * 2 ^ t = elements.length)
    (K : ℕ) (hK : ((levelOf S.m l).strata.flatMap fun c => (List.range (2 ^ c)).map fun s => (c, s)).length ≤ 2 ^ K) :
    let lv := levelOf S.m l
    let Q := (lv.strata.flatMap fun c => (List.range (2 ^ c)).map fun s => (c, s)).length
    let n := lv.cols + 1
    let q := elements.length
    let L := tables.length
    let samples := sampleDraws elements n
    let queries := draws elements (Q + K + 1)
    hits (Transfer.pairs samples queries) (fun (s, r) =>
      let V := (W.rounds true rs).1.sampled s
      let pos := positions low lv (List.ofFn fun i : Fin Q => r ⟨i.val, by omega⟩)
      let al := List.ofFn fun j : Fin K => r ⟨Q + j.val, by omega⟩
      let β := r ⟨Q + K, by omega⟩
      (∀ j < Q, (word (pos.getD j 0)).length = 2 ^ lv.lanes) ∧
      ∃ g, Near packing ω (levelOf S.m (l + 1)) (rad (l + 1)) wordn g ∧
        sampledClaim A Y₀ Y₁ s + Wide.lift (A := F) (enforced packing.pack rs al (pos.map word)) * β =
          ((V.join (consistency ω lv pos al) β).withTable g).inner) ≤
      ((L + L) * (2 * q ^ (2 * n + 1)) +
        L * L * (n * q ^ (n - 1) * (q * (n * q ^ (n - 1) * q)))) * queries.length +
      samples.length * (((q * (2 ^ lv.d - (rad l + 1))) ^ Q / (2 ^ lv.d) ^ Q * q ^ K +
        q ^ Q * (K * q ^ (K - 1))) * q + (1 + L) * q ^ (Q + K)) := by
  intro lv Q n q L samples queries
  let V := (W.rounds true rs).1
  refine sample_prefix elements nodup n V size A
    (fun z => ⟨Y₀ z, Sent.zero F⟩) (fun z β w => ⟨Y₁ z β w, Sent.zero F⟩)
    (sampledClaim A Y₀ Y₁) (sampledClaim_pair A Y₀ Y₁) tables queries _ _ ?_
  intro s old unique
  refine queries_prefix packing ω low elements nodup S rad l word wordn W rs s
    (sampledClaim A Y₀ Y₁ s) ((sampled_size s V).trans size) fold ?_ L tables le_rfl
    (by rw [sampled_size]; exact cover) uniform K hK
  intro g ng eg
  obtain ⟨u, hu, gu⟩ := cover g ng
  have eq := (withTable_inner (V.sampled s) g u (by rw [sampled_size]; exact gu)).symm.trans eg.symm
  constructor
  · exact fold_excluded packing ω S rad l word W rs nonempty size A off g
      ((withTable_inner V g u gu).trans (old u hu eq))
  · intro h nh eh i hi
    obtain ⟨v, hv, hv'⟩ := cover h nh
    have eq' := (withTable_inner (V.sampled s) h v (by rw [sampled_size]; exact hv')).symm.trans eh.symm
    rw [sampled_size] at hi
    exact (hv' i hi).trans ((unique v u hv hu eq' eq i hi).trans (gu i hi).symm)

end Constructions.FlockTyped
