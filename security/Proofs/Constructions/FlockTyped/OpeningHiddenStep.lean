module

public import Proofs.Constructions.FlockTyped.OpeningHiddenBatch
public import Proofs.Constructions.FlockTyped.OpeningSamplePrefix
public import constructions.FlockTyped.OpeningPhase

/-! The first masked level after blinding. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity

variable {F : Type} [Field F] [CharP F 2] [Extension F]

section
variable {n : ℕ}

omit [CharP F 2] [Extension F] in
/-- Only the sample points and their batches are needed to compute the
claim when the responses are given in the order of the conversation. -/
def sampledClaim (A : Wide F) (Y₀ : (Fin n → F) → F) (Y₁ : (Fin n → F) → F → (Fin n → F) → F)
    (samples : List (List F × F)) : Wide F :=
  let point := fun p : List F => fun i : Fin n => p.getD i.val 0
  match samples with
  | [(z, β), (w, γ)] => A + (⟨Y₀ (point z), Sent.zero F⟩ : Wide F) * β +
      (⟨Y₁ (point z) β (point w), Sent.zero F⟩ : Wide F) * γ
  | _ => A

omit [CharP F 2] [Extension F] in
theorem sampledClaim_pair (A : Wide F) (Y₀ : (Fin n → F) → F) (Y₁ : (Fin n → F) → F → (Fin n → F) → F)
    (z : Fin n → F) (β : F) (w : Fin n → F) (γ : F) :
    sampledClaim A Y₀ Y₁ [(List.ofFn z, β), (List.ofFn w, γ)] =
      A + (⟨Y₀ z, Sent.zero F⟩ : Wide F) * β + (⟨Y₁ z β w, Sent.zero F⟩ : Wide F) * γ := by
  simp only [sampledClaim, getD_ofFn]

/-- The first component computed by the verifier, with its actual two
sample messages, ready for the query count. -/
theorem sampledClaim_level {Digest : Type}
    (pack : Word → F) (low : F → ℕ) (lv : Level) (f : Fold Digest F) (c : FoldCoins F)
    (o : Queried Digest) (s : Carried F F) (blind : Wide F) (fallback : F × Said F)
    (Y₀ : (Fin n → F) → F) (Y₁ : (Fin n → F) → F → (Fin n → F) → F)
    (z : Fin n → F) (β : F) (w : Fin n → F) (γ : F)
    (len : f.samples.length = 2) (drawn : c.samples = [(List.ofFn z, β), (List.ofFn w, γ)])
    (first : (f.samples.getD 0 fallback).1 = Y₀ z)
    (second : (f.samples.getD 1 fallback).1 = Y₁ z β w) :
    let rows := o.rows.map (·.take (2 ^ lv.lanes))
    let start := { s with claim := (s.claim.1 + blind * c.query.batch, s.claim.2) }
    (level pack low 0 lv { f with rounds := [] } c { o with rows := rows } start).1.claim.1 =
      sampledClaim s.claim.1 Y₀ Y₁ c.samples + blind * c.query.batch +
        Wide.lift (A := F) (enforced pack c.rounds c.query.alpha rows) * c.query.batch := by
  obtain ⟨a, b, sent⟩ := List.length_eq_two.mp len
  rw [sent] at first second
  change a.1 = Y₀ z at first
  change b.1 = Y₁ z β w at second
  intro rows start
  rw [hidden_level_claim pack low lv f c o s blind a.1 b.1 a.2 b.2 _ _ _ _ sent drawn,
    drawn, sampledClaim_pair, first, second]

end

/-- If every listed table on the blinded claim is far from the corrected
rows, the two samples and the subsequent queries leave no listed table
on the new claim outside the ordinary sampling and query errors. -/
theorem hidden_samples_queries (packing : Packing F) (ω : ℕ → F) (padding : F)
    (lv : Level) (rep : ℕ) (pair : Wide F × Wide F) (ybar : List (Wide F))
    (low : F → ℕ) (elements : List F) (nodup : elements.Nodup)
    (radius : ℕ) (word : ℕ → List Word) (rounds : List (Wide F))
    (V : Front F) (size : V.size = 2 ^ (lv.cols + 1)) (A : Wide F)
    (tables : List (ℕ → F))
    (Y₀ : (Fin (lv.cols + 1) → F) → F)
    (Y₁ : (Fin (lv.cols + 1) → F) → F → (Fin (lv.cols + 1) → F) → F)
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
        sampledClaim A Y₀ Y₁ s + blindSum ω packing.pack padding lv rep pair ybar pos alpha rows * β +
          Wide.lift (A := F) (enforced packing.pack rounds alpha (rows.map (·.take (2 ^ lv.lanes)))) * β =
            (((V.sampled s).join (consistency ω lv pos alpha) β).withTable g).inner) ≤
      ((L + L) * (2 * q ^ (2 * n + 1)) +
        L * L * (n * q ^ (n - 1) * (q * (n * q ^ (n - 1) * q)))) * queries.length +
      samples.length * (((q * (2 ^ lv.d - (radius + 1))) ^ Q / (2 ^ lv.d) ^ Q * q ^ K +
        q ^ Q * (K * q ^ (K - 1))) * q + (1 + L) * q ^ (Q + K)) := by
  intro Q n q L samples queries
  refine sample_prefix elements nodup n V size A
    (fun z => ⟨Y₀ z, Sent.zero F⟩) (fun z β w => ⟨Y₁ z β w, Sent.zero F⟩)
    (sampledClaim A Y₀ Y₁) (sampledClaim_pair A Y₀ Y₁) tables queries _ _ ?_
  intro s old unique
  refine hidden_queries_prefix packing ω padding lv rep pair ybar low elements nodup radius word rounds
    (V.sampled s) ((sampled_size s V).trans size) (sampledClaim A Y₀ Y₁ s) (· ∈ tables) L tables le_rfl
    (fun g hg => ⟨g, hg, fun _ _ => rfl⟩) ?_ (fun g hg eq => far g hg (old g hg eq)) uniform K hK
  intro g u hg hu eg eu
  rw [sampled_size]
  exact unique g u hg hu eg eu

end Constructions.FlockTyped
