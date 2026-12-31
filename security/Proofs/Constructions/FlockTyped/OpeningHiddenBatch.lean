module

public import Proofs.Constructions.FlockTyped.OpeningHiddenQueries

/-! Batching the masked queries against the list at the next level. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity

variable {F : Type} [Field F] [CharP F 2] [Extension F]

omit [CharP F 2] [Extension F] in
/-- The verifier adds the blind contribution before the two samples
and the ordinary contribution afterwards. Both use the same batch. -/
theorem blind_batch (A B E : Wide F) (β : F) :
    A + B * β + E * β = A + (E + B) * β := by
  ext <;> simp only [wide_add, wide_smul] <;> ring

/-- Moving the contribution of the extra lanes past the samples leaves
the first component of the verifier's actual claim unchanged. -/
theorem hidden_level_claim {Digest : Type}
    (pack : Word → F) (low : F → ℕ) (lv : Level) (f : Fold Digest F) (c : FoldCoins F)
    (o : Queried Digest) (s : Carried F F) (blind : Wide F)
    (y₀ y₁ : F) (m₀ m₁ : Said F) (z₀ z₁ : List F) (β₀ β₁ : F)
    (sent : f.samples = [(y₀, m₀), (y₁, m₁)])
    (drawn : c.samples = [(z₀, β₀), (z₁, β₁)]) :
    let rows := o.rows.map (·.take (2 ^ lv.lanes))
    let start := { s with claim := (s.claim.1 + blind * c.query.batch, s.claim.2) }
    let sample := s.claim.1 + (⟨y₀, Sent.zero F⟩ : Wide F) * β₀ + (⟨y₁, Sent.zero F⟩ : Wide F) * β₁
    (level pack low 0 lv { f with rounds := [] } c { o with rows := rows } start).1.claim.1 =
      sample + blind * c.query.batch +
        Wide.lift (A := F) (enforced pack c.rounds c.query.alpha rows) * c.query.batch := by
  simp only [level, sent, drawn, lanes, List.zip_cons_cons, List.zip_nil_left,
    List.foldl_cons, List.foldl_nil, join, query]
  ac_rfl

/-- Fix the table candidates after sampling. At most one is on the
claim, up to equality on the level, and any such table is far from
the masked fold. Then the ordinary query bound applies unchanged. -/
theorem hidden_queries_prefix (packing : Packing F) (ω : ℕ → F) (padding : F)
    (lv : Level) (rep : ℕ) (pair : Wide F × Wide F) (ybar : List (Wide F))
    (low : F → ℕ) (elements : List F) (nodup : elements.Nodup)
    (radius : ℕ) (word : ℕ → List Word) (rounds : List (Wide F))
    (V : Front F) (size : V.size = 2 ^ (lv.cols + 1)) (A : Wide F)
    (near : (ℕ → F) → Prop) (L : ℕ) (tables : List (ℕ → F)) (bound : tables.length ≤ L)
    (listed : ∀ g, near g → ∃ u ∈ tables, ∀ i < V.size, g i = u i)
    (unique : ∀ g u, near g → near u → (V.withTable g).inner = A →
      (V.withTable u).inner = A → ∀ i < V.size, g i = u i)
    (far : ∀ g, near g → (V.withTable g).inner = A →
      radius < hits (List.range (2 ^ lv.d)) fun p =>
        (word p).length ≠ 2 ^ lv.lanes + extraLanes ∨
          hiddenFold packing ω padding lv rep pair ybar rounds word p ≠ encodeAt ω lv g p)
    (uniform : ∀ t ≤ lv.d, ∀ v < 2 ^ t, hits elements (fun x => low x % 2 ^ t = v) * 2 ^ t = elements.length)
    (K : ℕ) (hK : (lv.strata.flatMap fun c => (List.range (2 ^ c)).map fun s => (c, s)).length ≤ 2 ^ K) :
    let Q := (lv.strata.flatMap fun c => (List.range (2 ^ c)).map fun s => (c, s)).length
    hits (draws elements (Q + K + 1)) (fun r =>
      let pos := positions low lv (List.ofFn fun i : Fin Q => r ⟨i.val, by omega⟩)
      let alpha := List.ofFn fun j : Fin K => r ⟨Q + j.val, by omega⟩
      let β := r ⟨Q + K, by omega⟩
      let rows := pos.map word
      (∀ j < Q, (word (pos.getD j 0)).length = 2 ^ lv.lanes + extraLanes) ∧
      ∃ g, near g ∧
        A + blindSum ω packing.pack padding lv rep pair ybar pos alpha rows * β +
          Wide.lift (A := F) (enforced packing.pack rounds alpha (rows.map (·.take (2 ^ lv.lanes)))) * β =
            ((V.join (consistency ω lv pos alpha) β).withTable g).inner) ≤
      ((elements.length * (2 ^ lv.d - (radius + 1))) ^ Q / (2 ^ lv.d) ^ Q * elements.length ^ K +
        elements.length ^ Q * (K * elements.length ^ (K - 1))) * elements.length +
        (1 + L) * elements.length ^ (Q + K) := by
  intro Q
  let pos := fun q : Fin Q → F => positions low lv (List.ofFn q)
  let C := fun (g : ℕ → F) (q : Fin Q → F) (α : Fin K → F) =>
    ({ V.withTable g with weight := consistency ω lv (pos q) (List.ofFn α) } : Front F).inner
  let e := fun (q : Fin Q → F) (α : Fin K → F) =>
    let rows := (pos q).map word
    Wide.lift (A := F) (enforced packing.pack rounds (List.ofFn α) (rows.map (·.take (2 ^ lv.lanes)))) +
      blindSum ω packing.pack padding lv rep pair ybar (pos q) (List.ofFn α) rows
  let good := fun q : Fin Q → F => ∀ j < Q, (word ((pos q).getD j 0)).length = 2 ^ lv.lanes + extraLanes
  have same : ∀ g u, (∀ i < V.size, g i = u i) → C g = C u := by
    intro g u h
    funext q α
    exact withTable_inner ({ V with weight := consistency ω lv (pos q) (List.ofFn α) }) g u h
  refine (hits.mono _ ?_).trans (queries_block elements nodup Q K L _ near A
    (fun g => (V.withTable g).inner) C e good tables bound ?_
    (fun g u hg hu eq eq' => same g u (unique g u hg hu eq eq')) ?_)
  · rintro r ⟨ok, g, hg, eq⟩
    refine ⟨ok, g, hg, ?_⟩
    rw [blind_batch] at eq
    exact eq.trans (join_inner (V.withTable g) _ _)
  · intro g hg
    obtain ⟨u, mem, h⟩ := listed g hg
    exact ⟨u, mem, withTable_inner V g u h, same g u h⟩
  · intro g hg eq
    exact hidden_kept_few packing ω padding lv rep pair ybar low elements nodup radius word rounds g
      (far g hg eq) uniform K hK V size

end Constructions.FlockTyped
