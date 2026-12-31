module

public import Proofs.Constructions.FlockTyped.OpeningQueryCount

/-! The queries' count at fixed coins before them, at a level below the last (`queries_prefix`) and at the last
(`lastQueries_prefix`). After the next table's samples at most one table near the next word is on the claim, and it
is no fold; the queries and their batch move the claim. A table off it is put on it by one batching coin at most; the
one on it is far from the folded rows, so kept on it at few query and consistency coins (`kept_few`). -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Finset
open Constructions.Common (hits_map hits_congr)

variable {F : Type} [Field F] [CharP F 2] [Extension F]

section fixed
variable (packing : Packing F) (ω : ℕ → F) (low : F → ℕ)

/-- **A table kept on the claim, far from the rows**: a table whose codeword mismatches the folded rows (a row of the
    wrong length a mismatch) at more than `radius` of the level's positions, and C its sum against the queries'
    weight, its codeword at each query (`hC`). Of the draws of the query and consistency coins, those at which the
    rows are of the right length and the queries' sum is C number at most
    (|elements|·(2^d − radius − 1))^Q / 2^(d·Q)·|elements|^K + |elements|^Q·K·|elements|^(K−1). Hypotheses: the coins'
    low bits uniform below 2^d (a check on the draws). -/
theorem kept_few (elements : List F) (nodup : elements.Nodup) (lv : Level) (radius : ℕ) (word : ℕ → List Word)
    (rounds : List (Wide F)) (g : ℕ → F)
    (far : radius < hits (List.range (2 ^ lv.d)) fun p =>
      (word p).length ≠ 2 ^ lv.lanes ∨ rowFold packing rounds (word p) ≠ encodeAt ω lv g p)
    (uniform : ∀ t ≤ lv.d, ∀ v < 2 ^ t, hits elements (fun x => low x % 2 ^ t = v) * 2 ^ t = elements.length)
    (K : ℕ) (hK : (lv.strata.flatMap fun c => (List.range (2 ^ c)).map fun s => (c, s)).length ≤ 2 ^ K)
    (C : (Fin (lv.strata.flatMap fun c => (List.range (2 ^ c)).map fun s => (c, s)).length → F) → (Fin K → F) → Wide F)
    (hC : ∀ x α, C x α = ∑ j ∈ range (lv.strata.flatMap fun c => (List.range (2 ^ c)).map fun s => (c, s)).length,
      encodeAt ω lv g ((positions low lv (List.ofFn x)).getD j 0) * Wide.ofE (eqList (List.ofFn α) j)) :
    let Q := (lv.strata.flatMap fun c => (List.range (2 ^ c)).map fun s => (c, s)).length
    hits (draws elements (Q + K)) (fun r =>
      (∀ j < Q, (word ((positions low lv (List.ofFn fun i : Fin Q => r ⟨i.val, by omega⟩)).getD j 0)).length =
        2 ^ lv.lanes) ∧
      Wide.lift (A := F) (enforced packing.pack rounds (List.ofFn fun j : Fin K => r ⟨Q + j.val, by omega⟩)
        ((positions low lv (List.ofFn fun i : Fin Q => r ⟨i.val, by omega⟩)).map word)) =
          C (fun i => r ⟨i.val, by omega⟩) (fun j => r ⟨Q + j.val, by omega⟩)) ≤
      (elements.length * (2 ^ lv.d - (radius + 1))) ^ Q / (2 ^ lv.d) ^ Q * elements.length ^ K +
        elements.length ^ Q * (K * elements.length ^ (K - 1)) := by
  intro Q
  let pos := fun q : Fin Q → F => positions low lv (List.ofFn q)
  let e := fun (q : Fin Q → F) (α : Fin K → F) =>
    Wide.lift (A := F) (enforced packing.pack rounds (List.ofFn α) ((pos q).map word))
  refine kept_sum ω low elements nodup lv radius (2 ^ lv.lanes) word
    (fun p => rowFold packing rounds (word p)) g far uniform K hK e ?_ C hC
  intro x α
  have eq := enforced_positions packing rounds (List.ofFn α) (pos x) word
  rw [show (pos x).length = Q from positions_length low lv x] at eq
  exact eq

/-- **Level l's queries at fixed coins before them**, for any prover: the word, the next word, the weight, the lane
    coins, the samples and the claim A after them fixed; the lanes fold the word (`hfold`) and of the tables near the
    next word at most one is on A, no fold (`honly`), as `Sampled` gives them. Hypotheses: the next table's front has
    the next table's size (no assumption: the schedule's lengths); the near tables are listed, up to that size, by at
    most L (a `Prop` still to be proved, the list size); the coins' low bits are uniform below 2^d, d the level's (a
    check on the draws). Then of the draws of the query, consistency and batching coins, those at which the opened
    rows can be the word's and some near table is on the claim after the batch number at most
    ((|elements|·(2^d − rad l − 1))^Q / 2^(d·Q)·|elements|^K + |elements|^Q·K·|elements|^(K−1))·|elements| +
    (1 + L)·|elements|^(Q+K). -/
theorem queries_prefix (elements : List F) (nodup : elements.Nodup) (S : Constraints) (rad : ℕ → ℕ) (l : ℕ)
    (word wordn : ℕ → List Word) (W : Front F) (rounds : List (Wide F)) (samples : List (List F × F)) (A : Wide F)
    (hsize : ((W.rounds true rounds).1.sampled samples).size = 2 ^ ((levelOf S.m l).cols + 1))
    (hfold : Folds packing ω S rad word l W rounds)
    (honly : ∀ u, Near packing ω (levelOf S.m (l + 1)) (rad (l + 1)) wordn u →
      A = (((W.rounds true rounds).1.sampled samples).withTable u).inner →
      ¬ FoldOfNear packing ω S rad word l W rounds u ∧
        ∀ u', Near packing ω (levelOf S.m (l + 1)) (rad (l + 1)) wordn u' →
          A = (((W.rounds true rounds).1.sampled samples).withTable u').inner →
          ∀ i < ((W.rounds true rounds).1.sampled samples).size, u' i = u i)
    (L : ℕ) (Ls : List (ℕ → F)) (hL : Ls.length ≤ L)
    (listed : ∀ g, Near packing ω (levelOf S.m (l + 1)) (rad (l + 1)) wordn g →
      ∃ g' ∈ Ls, ∀ i < ((W.rounds true rounds).1.sampled samples).size, g i = g' i)
    (uniform : ∀ t ≤ (levelOf S.m l).d, ∀ v < 2 ^ t,
      hits elements (fun x => low x % 2 ^ t = v) * 2 ^ t = elements.length)
    (K : ℕ) (hK : ((levelOf S.m l).strata.flatMap fun c => (List.range (2 ^ c)).map fun s => (c, s)).length ≤ 2 ^ K) :
    let lv := levelOf S.m l
    let Q := (lv.strata.flatMap fun c => (List.range (2 ^ c)).map fun s => (c, s)).length
    let V := (W.rounds true rounds).1.sampled samples
    hits (draws elements (Q + K + 1)) (fun r =>
      let pos := positions low lv (List.ofFn fun i : Fin Q => r ⟨i.val, by omega⟩)
      let al := List.ofFn fun j : Fin K => r ⟨Q + j.val, by omega⟩
      (∀ j < Q, (word (pos.getD j 0)).length = 2 ^ lv.lanes) ∧
      ∃ g, Near packing ω (levelOf S.m (l + 1)) (rad (l + 1)) wordn g ∧
        A + Wide.lift (A := F) (enforced packing.pack rounds al (pos.map word)) * r ⟨Q + K, by omega⟩ =
          ((V.join (consistency ω lv pos al) (r ⟨Q + K, by omega⟩)).withTable g).inner) ≤
      ((elements.length * (2 ^ lv.d - (rad l + 1))) ^ Q / (2 ^ lv.d) ^ Q * elements.length ^ K +
        elements.length ^ Q * (K * elements.length ^ (K - 1))) * elements.length + (1 + L) * elements.length ^ (Q + K) := by
  intro lv Q V
  let slots := lv.strata.flatMap fun c => (List.range (2 ^ c)).map fun s => (c, s)
  let pos := fun q : Fin Q → F => positions low lv (List.ofFn q)
  let C := fun (g : ℕ → F) (q : Fin Q → F) (α : Fin K → F) =>
    ({ V.withTable g with weight := consistency ω lv (pos q) (List.ofFn α) } : Front F).inner
  let e := fun (q : Fin Q → F) (α : Fin K → F) =>
    Wide.lift (A := F) (enforced packing.pack rounds (List.ofFn α) ((pos q).map word))
  let good := fun q : Fin Q → F => ∀ j < Q, (word ((pos q).getD j 0)).length = 2 ^ lv.lanes
  have hlift : ∀ a : Wide F, Wide.lift (A := F) a = a := fun a => by ext <;> simp [Wide.lift, Sent.zero]
  have hB : ∀ g g', (∀ i < V.size, g i = g' i) → (V.withTable g).inner = (V.withTable g').inner :=
    fun g g' h => withTable_inner V g g' h
  have hC : ∀ g g', (∀ i < V.size, g i = g' i) → C g = C g' := fun g g' h => by
    funext q α
    exact withTable_inner ({ V with weight := consistency ω lv (pos q) (List.ofFn α) }) g g' h
  have main := queries_block elements nodup Q K L
    ((elements.length * (2 ^ lv.d - (rad l + 1))) ^ Q / (2 ^ lv.d) ^ Q * elements.length ^ K +
      elements.length ^ Q * (K * elements.length ^ (K - 1)))
    (Near packing ω (levelOf S.m (l + 1)) (rad (l + 1)) wordn) A (fun g => (V.withTable g).inner) C e good Ls hL
    (fun g hg => ?listed) (fun g g' hg hg' hb hb' => ?unique) (fun g hg hb => ?few)
  refine le_trans (hits.mono _ ?cov) main
  case cov =>
    rintro r ⟨hgood, g, hg, h⟩
    refine ⟨hgood, g, hg, ?_⟩
    rw [h]
    exact join_inner (V.withTable g) _ _
  case listed =>
    obtain ⟨g', hg', hag⟩ := listed g hg
    exact ⟨g', hg', hB g g' hag, hC g g' hag⟩
  case unique =>
    exact (hC g' g ((honly g hg hb.symm).2 g' hg' hb'.symm)).symm
  case few =>
    refine kept_few packing ω low elements nodup lv (rad l) word rounds g ?_ (by simpa using uniform) K hK (C g)
      fun x α => ?_
    · exact Nat.lt_of_not_le fun h => (honly g hg hb.symm).1 (hfold g h)
    · simp only [C]; rw [consistency_inner ω lv _ _ V g hsize, positions_length]

/-- **The last level's queries at fixed coins before them**, for any prover: the last word u, read as numbers of K,
    the word, the weight, the lane coins and the claim A after them fixed; the lanes fold the word (`hfold`) and every
    table near the word, folded, is off A (`hoff`), as `LanesDoomed` gives them. Hypotheses: a folded table's front
    has the last word's size and the folded weight (no assumption: the schedule's lengths); the coins' low bits are
    uniform below 2^d (a check on the draws). Then of the draws of the query, consistency and batching coins, those at
    which the opened rows can be the word's and the last word is on the claim after the batch number at most
    ((|elements|·(2^d − rad R − 1))^Q / 2^(d·Q)·|elements|^K + |elements|^Q·K·|elements|^(K−1))·|elements| +
    2·|elements|^(Q+K): the last word is one table, a fold, so off the claim, or far. -/
theorem lastQueries_prefix (elements : List F) (nodup : elements.Nodup) (S : Constraints) (rad : ℕ → ℕ)
    (word : ℕ → List Word) (W : Front F) (rounds : List (Wide F)) (A : Wide F) (u : ℕ → F)
    (hfold : Folds packing ω S rad word (lastIndex S.m) W rounds)
    (hoff : ∀ g, Near packing ω (levelOf S.m (lastIndex S.m)) (rad (lastIndex S.m)) word g →
      A ≠ (foldedAt W rounds g).inner)
    (hfolded : ∀ g, (foldedAt W rounds g).size = 2 ^ (levelOf S.m (lastIndex S.m)).cols ∧
      (foldedAt W rounds g).weight = ((W.rounds false rounds).1).weight)
    (uniform : ∀ t ≤ (levelOf S.m (lastIndex S.m)).d, ∀ v < 2 ^ t,
      hits elements (fun x => low x % 2 ^ t = v) * 2 ^ t = elements.length)
    (K : ℕ) (hK : ((levelOf S.m (lastIndex S.m)).strata.flatMap fun c =>
      (List.range (2 ^ c)).map fun s => (c, s)).length ≤ 2 ^ K) :
    let lv := levelOf S.m (lastIndex S.m)
    let Q := (lv.strata.flatMap fun c => (List.range (2 ^ c)).map fun s => (c, s)).length
    hits (draws elements (Q + K + 1)) (fun r =>
      let pos := positions low lv (List.ofFn fun i : Fin Q => r ⟨i.val, by omega⟩)
      let al := List.ofFn fun j : Fin K => r ⟨Q + j.val, by omega⟩
      (∀ j < Q, (word (pos.getD j 0)).length = 2 ^ lv.lanes) ∧
        A + Wide.lift (A := F) (enforced packing.pack rounds al (pos.map word)) * r ⟨Q + K, by omega⟩ =
          (⟨2 ^ lv.cols, unsplit u, fun y => ((W.rounds false rounds).1).weight y +
            consistency ω lv pos al (2 * y) * r ⟨Q + K, by omega⟩⟩ : Front F).inner) ≤
      ((elements.length * (2 ^ lv.d - (rad (lastIndex S.m) + 1))) ^ Q / (2 ^ lv.d) ^ Q * elements.length ^ K +
        elements.length ^ Q * (K * elements.length ^ (K - 1))) * elements.length + (1 + 1) * elements.length ^ (Q + K) := by
  intro lv Q
  let W' := (W.rounds false rounds).1
  let pos := fun q : Fin Q → F => positions low lv (List.ofFn q)
  let B := (⟨2 ^ lv.cols, unsplit u, W'.weight⟩ : Front F).inner
  let C := fun (_ : Unit) (q : Fin Q → F) (α : Fin K → F) =>
    (⟨2 ^ lv.cols, unsplit u, fun y => consistency ω lv (pos q) (List.ofFn α) (2 * y)⟩ : Front F).inner
  let e := fun (q : Fin Q → F) (α : Fin K → F) =>
    Wide.lift (A := F) (enforced packing.pack rounds (List.ofFn α) ((pos q).map word))
  let good := fun q : Fin Q → F => ∀ j < Q, (word ((pos q).getD j 0)).length = 2 ^ lv.lanes
  have main := queries_block elements nodup Q K 1
    ((elements.length * (2 ^ lv.d - (rad (lastIndex S.m) + 1))) ^ Q / (2 ^ lv.d) ^ Q * elements.length ^ K +
      elements.length ^ Q * (K * elements.length ^ (K - 1)))
    (fun _ : Unit => True) A (fun _ => B) C e good [()] le_rfl (fun _ _ => ⟨(), List.mem_singleton_self _, rfl, rfl⟩)
    (fun _ _ _ _ _ _ => rfl) (fun _ _ hb => ?few)
  refine le_trans (hits.mono _ ?cov) main
  case cov =>
    rintro r ⟨hgood, h⟩
    exact ⟨hgood, (), trivial, h.trans (join_inner (⟨2 ^ lv.cols, unsplit u, W'.weight⟩ : Front F) _ _)⟩
  case few =>
    refine kept_few packing ω low elements nodup lv (rad (lastIndex S.m)) word rounds u ?_ uniform K hK (C ())
      fun x α => ?_
    · refine Nat.lt_of_not_le fun h => ?_
      obtain ⟨g, hg, hw⟩ := hfold u h
      refine hoff g hg (hb.symm.trans ?_)
      obtain ⟨hs, hwt⟩ := hfolded g
      simp only [B]; rw [inner_eq, inner_eq, hs]
      exact sum_congr rfl fun y hy => by rw [hw y (mem_range.mp hy), hwt]
    · simp only [C]; rw [consistency_last ω lv _ _ u, positions_length]

end fixed

end Constructions.FlockTyped
