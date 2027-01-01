module

public import Proofs.Constructions.FlockTyped.OpeningQueryBlock

/-! The claim and the weight after a level's queries, as the check and the weight fold them (`next_claim`,
`next_inner`), the weight's sizes through the levels (`weightAt_size`), and the queries' sum and weight as sums over
the queries (`enforced_range`, `consistency_inner`, `consistency_last`). -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Finset
open Constructions.Common (hits_map hits_congr)

variable {F : Type} [Field F] [CharP F 2] [Extension F]

/-! ## The claim and the weight after a level's queries -/

section level
variable (packing : Packing F) (ω : ℕ → F) (low : F → ℕ) {Digest : Type}

omit [CharP F 2] in
/-- The check's state before level k + 1 is level k's step from the state before level k, at messages and coins of
    the schedule's many levels. -/
theorem carried_succ (S : Constraints) (b : Batched F F S) (r : OpeningResponse Digest F) (c : OpeningCoins F)
    (o : Openings Digest) (hr : r.folds.length = lastIndex S.m) (hc : c.folds.length = lastIndex S.m) (k : ℕ)
    (hk : k < lastIndex S.m) : carriedAt packing low S b r c o (k + 1) =
      (level packing.pack low k (levelOf S.m k) (foldMessagesAt r k) (foldCoinsAt c k) (o.getD k ⟨[], [], []⟩)
        (carriedAt packing low S b r c o k)).1 := by
  exact beforeLevel_succ packing low (schedule S.m) (begin b.total r.value r.first c.point c.batch).claim r c o hr hc k hk

omit [CharP F 2] [Extension F] in
theorem samples_claim (l : ℕ) : ∀ (L : List ((F × Said F) × (List F × F))) (s : Carried F F),
    (L.foldl (fun s ((y, m), (z, β)) =>
      { s with claim := join s.claim ⟨y, Sent.zero F⟩ m β, samples := s.samples ++ [⟨z, β, some l⟩] }) s).claim =
      L.foldl (fun s ((y, m), (_, β)) => join s ⟨y, Sent.zero F⟩ m β) s.claim
  | [], _ => rfl
  | ⟨⟨_, _⟩, ⟨_, _⟩⟩ :: L, _ => samples_claim l L _

omit [CharP F 2] in
/-- **The claim after level l's queries**: the claim after its samples, with the queries' sum at their batching
    coin. -/
theorem next_claim (S : Constraints) (b : Batched F F S) (r : OpeningResponse Digest F) (c : OpeningCoins F)
    (o : Openings Digest) (hr : r.folds.length = lastIndex S.m) (hc : c.folds.length = lastIndex S.m) (l : ℕ)
    (hl : l < lastIndex S.m) : (carriedAt packing low S b r c o (l + 1)).claim.1 =
      claimSampled packing low S b r c o l + Wide.lift (A := F) (enforced packing.pack (foldCoinsAt c l).rounds
        (foldCoinsAt c l).query.alpha (o.getD l ⟨[], [], []⟩).rows) * (foldCoinsAt c l).query.batch := by
  rw [carried_succ packing low S b r c o hr hc l hl]
  dsimp only [level, query]
  rw [show ∀ (s : Wide F × Said F) y m (β : F), (join s y m β).1 = s.1 + y * β from fun _ _ _ _ => rfl,
    samples_claim]
  simp only [claimSampled, claimLanes, laneMessages, laneCoins, hl, ↓reduceIte]

/-- **The weight after level l's queries**: a table's sum against it is its sum against the weight after the samples,
    with its sum against the queries' weight at their batching coin. -/
theorem next_inner (S : Constraints) (b : Batched F F S) (c : OpeningCoins F) (l : ℕ) (g : ℕ → F) :
    let W := weightAt ω low S b c l
    let V := ((W.rounds true (foldCoinsAt c l).rounds).1).sampled (foldCoinsAt c l).samples
    ((weightAt ω low S b c (l + 1)).withTable g).inner = (V.withTable g).inner +
      ({ V.withTable g with weight := (consistency ω (levelOf S.m l)
        (positions low (levelOf S.m l) (foldCoinsAt c l).query.queries) (foldCoinsAt c l).query.alpha) } :
          Front F).inner * (foldCoinsAt c l).query.batch := by
  intro W V
  exact join_inner (V.withTable g) _ _

omit [CharP F 2] [Extension F] in
theorem sampled_size (samples : List (List F × F)) (f : Front F) : (f.sampled samples).size = f.size := by
  induction samples generalizing f with
  | nil => rfl
  | cons zb zs ih => exact ih _

omit [CharP F 2] in
/-- Only the number of lane challenges affects the size. The query
schedule may change the weights arbitrarily. -/
theorem weightAt_size_of_rounds (S : Constraints) (b : Batched F F S) (c : OpeningCoins F) (h1 : 22 ≤ S.m) (h2 : S.m ≤ 35)
    (atLevel : ℕ → Level)
    (lengths : ∀ l < lastIndex S.m, (foldCoinsAt c l).rounds.length = (levelOf S.m l).lanes) : ∀ l ≤ lastIndex S.m,
      (weightAt ω low S b c l atLevel).size = 2 ^ ((levelOf S.m l).lanes + (levelOf S.m l).cols)
  | 0, _ => by
    have hs := schedule_shape S.m h1 h2
    rw [show levelOf S.m 0 = levelAt S.m 0 from schedule_getD S.m 0 (by omega)]
    simp only [weightAt, firstFront, initialFront, Front.tabled_eq, levelAt, ↓reduceIte, Nat.mul_zero, Nat.sub_zero]
    congr 1; omega
  | l + 1, hl => by
    have hs := schedule_shape S.m h1 h2
    have hR : lastIndex S.m = levelsAt S.m - 1 := by simp [lastIndex, schedule]
    have hl' : l < lastIndex S.m := by omega
    have ih := weightAt_size_of_rounds S b c h1 h2 atLevel lengths l (by omega)
    have hlen := lengths l hl'
    rw [show levelOf S.m l = levelAt S.m l from schedule_getD S.m l (by omega)] at ih hlen
    rw [show levelOf S.m (l + 1) = levelAt S.m (l + 1) from schedule_getD S.m (l + 1) (by omega)]
    have hne : (foldCoinsAt c l).rounds ≠ [] := by
      intro h; rw [h] at hlen; simp [levelAt] at hlen; split at hlen <;> omega
    show (((weightAt ω low S b c l atLevel).rounds true _).1.sampled _).size = _
    rw [sampled_size, (rounds_halves _ _).2 hne]
    simp only [Front.split, halveAll_size, ih, hlen, pow_add, Nat.mul_div_cancel_left _ (Nat.two_pow_pos _)]
    simp only [levelAt, Nat.add_one_ne_zero, ↓reduceIte]
    rw [← pow_succ', ← pow_add]
    congr 1
    omega

omit [CharP F 2] in
/-- **The weight's size before level l**, at coins of the schedule's lengths: 2^(lanes + cols) of the level's. -/
theorem weightAt_size (S : Constraints) (b : Batched F F S) (c : OpeningCoins F) (h1 : 22 ≤ S.m) (h2 : S.m ≤ 35)
    (hfit : c.Fit S) : ∀ l ≤ lastIndex S.m,
      (weightAt ω low S b c l).size = 2 ^ ((levelOf S.m l).lanes + (levelOf S.m l).cols) :=
  weightAt_size_of_rounds ω low S b c h1 h2 (levelOf S.m) fun l hl => by
    have hc : l < c.folds.length := by rw [hfit.2.1]; exact hl
    have := (hfit.2.2.1 l hc).1
    simpa [foldCoinsAt, List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hc, levelOf] using this

omit [CharP F 2] in
/-- The next table's front after level l's samples has the next table's size, 2^(cols + 1). -/
theorem sampledFront_size (S : Constraints) (b : Batched F F S) (c : OpeningCoins F) (h1 : 22 ≤ S.m) (h2 : S.m ≤ 35)
    (hfit : c.Fit S) (l : ℕ) (hl : l < lastIndex S.m) :
    (((weightAt ω low S b c l).rounds true (foldCoinsAt c l).rounds).1.sampled (foldCoinsAt c l).samples).size =
      2 ^ ((levelOf S.m l).cols + 1) := by
  have hs := schedule_shape S.m h1 h2
  have hR : lastIndex S.m = levelsAt S.m - 1 := by simp [lastIndex, schedule]
  have h := weightAt_size ω low S b c h1 h2 hfit (l + 1) hl
  rw [show levelOf S.m (l + 1) = levelAt S.m (l + 1) from schedule_getD S.m (l + 1) (by omega)] at h
  rw [show levelOf S.m l = levelAt S.m l from schedule_getD S.m l (by omega)]
  refine h.trans ?_
  simp only [levelAt, Nat.add_one_ne_zero, ↓reduceIte]
  congr 1; omega

omit [CharP F 2] in
/-- Folding once per lane leaves exactly the columns, with the same
weight for every choice of table. -/
theorem folded_shape (lv : Level) (W : Front F) (rs : List (Wide F))
    (size : W.size = 2 ^ (lv.lanes + lv.cols)) (len : rs.length = lv.lanes) (g : ℕ → F) :
    (foldedAt W rs g).size = 2 ^ lv.cols ∧
      (foldedAt W rs g).weight = (W.rounds false rs).1.weight := by
  refine ⟨?_, by rw [foldedAt, rounds_weight, rounds_weight]; rfl⟩
  rw [foldedAt, (rounds_halves _ _).1, halveAll_size, len]
  show W.size / 2 ^ lv.lanes = _
  rw [size, pow_add, Nat.mul_div_cancel_left _ (Nat.two_pow_pos _)]

omit [CharP F 2] in
/-- A table folded at the last level's lane coins has the last word's size and the folded weight. -/
theorem foldedLast (S : Constraints) (b : Batched F F S) (c : OpeningCoins F) (h1 : 22 ≤ S.m) (h2 : S.m ≤ 35)
    (hfit : c.Fit S) (g : ℕ → F) :
    (foldedAt (weightAt ω low S b c (lastIndex S.m)) c.rounds g).size = 2 ^ (levelOf S.m (lastIndex S.m)).cols ∧
      (foldedAt (weightAt ω low S b c (lastIndex S.m)) c.rounds g).weight =
        ((weightAt ω low S b c (lastIndex S.m)).rounds false c.rounds).1.weight := by
  have hs := schedule_shape S.m h1 h2
  have hR : lastIndex S.m = levelsAt S.m - 1 := by simp [lastIndex, schedule]
  apply folded_shape _ _ _ (weightAt_size ω low S b c h1 h2 hfit _ le_rfl) _ g
  rw [show levelOf S.m (lastIndex S.m) = levelAt S.m (lastIndex S.m) from schedule_getD S.m _ (by omega)]
  simpa only [levelAt, show lastIndex S.m ≠ 0 by omega, ↓reduceIte] using hfit.2.2.2.1

end level

/-! ## The queries' sum and the queries' weight -/

omit [CharP F 2] [Extension F] in
/-- eq at a list of coins is eq at the coins. -/
theorem eqList_ofFn {K : ℕ} (α : Fin K → F) (u : ℕ) : eqList (List.ofFn α) u = eqAt α u := by
  unfold eqList
  rw [eqAt_prod, eqAt_prod]
  let f := fun j : ℕ => if h : j < K then (if u.testBit j then α ⟨j, h⟩ else 1 + α ⟨j, h⟩) else 1
  have h1 : ∀ n (hn : n = K) (p : Fin n → F), (∀ j : Fin n, p j = α ⟨j, hn ▸ j.isLt⟩) →
      (∏ j : Fin n, if u.testBit j then p j else 1 + p j) = ∏ j ∈ range K, f j := by
    intro n hn p hp; subst hn; rw [← Fin.prod_univ_eq_prod_range f]
    exact prod_congr rfl fun j _ => by simp [f, hp]
  rw [h1 _ (List.length_ofFn) _ fun j => by simp, h1 K rfl α fun j => rfl]

/-- A sum along a list with its indices. -/
theorem zipIdx_sum {α R : Type} [AddCommMonoid R] (d : α) (row : List α) (f : α → ℕ → R) :
    row.zipIdx.foldl (fun acc (p : α × ℕ) => acc + f p.1 p.2) 0 = ∑ j ∈ range row.length, f (row.getD j d) j := by
  have h := take_zipIdx d row row.length le_rfl
  rw [List.take_length] at h
  rw [h, List.foldl_map, foldl_range]

/-- **The queries' sum**: each opened row folded at the lane coins, at its consistency coins' weight. -/
theorem enforced_range (pack : Word → F) (fold : List (Wide F)) (alpha : List F) (rows : List (List Word)) :
    enforced pack fold alpha rows = ∑ j ∈ range rows.length,
      (rows.getD j []).zipIdx.foldl (fun acc (p : Word × ℕ) => acc + eqList fold p.2 * pack p.1) 0 *
        Wide.ofE (eqList alpha j) := by
  unfold enforced
  rw [← zipIdx_sum [] rows fun row j => row.zipIdx.foldl (fun acc (p : Word × ℕ) => acc + eqList fold p.2 * pack p.1) 0 *
    Wide.ofE (eqList alpha j)]
  congr 1; funext acc p; obtain ⟨row, j⟩ := p; rw [← smul_ofE]

/-- **The queries' weight on a table**: at a front of the next table's size, a table's sum against the queries'
    weight is its codeword at each query position, at that query's consistency coins' weight. -/
theorem consistency_inner (ω : ℕ → F) (lv : Level) (pos : List ℕ) (alpha : List F) (f : Front F) (g : ℕ → F)
    (hs : f.size = 2 ^ (lv.cols + 1)) :
    ({ f.withTable g with weight := consistency ω lv pos alpha } : Front F).inner =
      ∑ j ∈ range pos.length, encodeAt ω lv g (pos.getD j 0) * Wide.ofE (eqList alpha j) := by
  let v := fun y => ∑ j ∈ range pos.length, eqList alpha j * xhat ω (svTable ω (lv.cols + 1)) lv.cols (pos.getD j 0) y
  have hv : ∀ y, pos.zipIdx.foldl (fun acc (p : ℕ × ℕ) => acc + eqList alpha p.2 *
      xhat ω (svTable ω (lv.cols + 1)) lv.cols p.1 y) 0 = v y := fun y =>
    zipIdx_sum 0 pos fun p j => eqList alpha j * xhat ω (svTable ω (lv.cols + 1)) lv.cols p y
  have hc : ∀ i, consistency ω lv pos alpha i =
      if i % 2 = 0 then Wide.ofE (v (i / 2)) else Wide.u * Wide.ofE (v (i / 2)) := fun i => by
    rw [← hv]; rfl
  have he : ∀ p, encodeAt ω lv g p = ∑ y ∈ range (2 ^ lv.cols),
      unsplit g y * Wide.ofE (xhat ω (svTable ω (lv.cols + 1)) lv.cols p y) := fun p => foldl_range _ _
  rw [inner_eq]
  simp only [Front.withTable, hs, hc, he, pow_succ', sum_pairs, Function.comp_apply]
  simp only [show ∀ y, 2 * y % 2 = 0 from fun y => by omega, show ∀ y, (2 * y + 1) % 2 = 1 from fun y => by omega,
    show ∀ y, 2 * y / 2 = y from fun y => by omega, show ∀ y, (2 * y + 1) / 2 = y from fun y => by omega,
    ↓reduceIte, one_ne_zero]
  simp only [v, ofE_sum, ofE_mul, sum_mul, mul_sum]
  rw [sum_comm]
  refine sum_congr rfl fun y _ => ?_
  rw [← sum_add_distrib]
  refine sum_congr rfl fun j _ => ?_
  have hu : unsplit g y = Wide.ofE (g (2 * y)) + Wide.u * Wide.ofE (g (2 * y + 1)) := by ext <;> simp [unsplit]
  rw [hu]; ring

omit [Field F] [CharP F 2] [Extension F] in
/-- A count over the first n numbers is the size of the set it counts. -/
theorem hits_range_card (P : ℕ → Prop) [DecidablePred P] : ∀ n, hits (List.range n) P = ((range n).filter P).card
  | 0 => rfl
  | n + 1 => by
    rw [List.range_succ, Constructions.Common.hits_append, hits_range_card P n, range_add_one, filter_insert]
    by_cases h : P n
    · rw [ite_eq_left_iff.mpr (fun h' => absurd h h'), card_insert_of_notMem (by simp)]; simp [hits, h]
    · rw [ite_eq_right_iff.mpr (fun h' => absurd h' h)]; simp [hits, h]

omit [Field F] [CharP F 2] [Extension F] in
/-- The query positions at coins of the slots' many: slot j's block, at its coin's low bits. -/
theorem positions_getD (low : F → ℕ) (lv : Level) (q : Fin (lv.strata.flatMap fun c =>
    (List.range (2 ^ c)).map fun s => (c, s)).length → F) (j : Fin (lv.strata.flatMap fun c =>
    (List.range (2 ^ c)).map fun s => (c, s)).length) :
    let slots := lv.strata.flatMap fun c => (List.range (2 ^ c)).map fun s => (c, s)
    (positions low lv (List.ofFn q)).getD j 0 = slots[j].2 <<< (lv.d - slots[j].1) ||| low (q j) % 2 ^ (lv.d - slots[j].1) := by
  intro slots
  rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem (by simpa [positions] using j.isLt), Option.getD_some]
  simp [positions, slots]

omit [Field F] [CharP F 2] [Extension F] in
theorem positions_length (low : F → ℕ) (lv : Level) (q : Fin (lv.strata.flatMap fun c =>
    (List.range (2 ^ c)).map fun s => (c, s)).length → F) :
    (positions low lv (List.ofFn q)).length = (lv.strata.flatMap fun c => (List.range (2 ^ c)).map fun s => (c, s)).length := by
  simp [positions]

/-- A table's sum against a front reads it only at the front's entries. -/
theorem withTable_inner (f : Front F) (g g' : ℕ → F) (h : ∀ i < f.size, g i = g' i) :
    (f.withTable g).inner = (f.withTable g').inner := by
  rw [inner_eq, inner_eq]
  exact sum_congr rfl fun i hi => by simp only [Front.withTable, Function.comp_apply, h i (mem_range.mp hi)]

/-- **The last queries' weight on the last word**: its sum, read as numbers of K, against the queries' weight is its
    codeword at each query position, at that query's consistency coins' weight. -/
theorem consistency_last (ω : ℕ → F) (lv : Level) (pos : List ℕ) (alpha : List F) (u : ℕ → F) :
    (⟨2 ^ lv.cols, unsplit u, fun y => consistency ω lv pos alpha (2 * y)⟩ : Front F).inner =
      ∑ j ∈ range pos.length, encodeAt ω lv u (pos.getD j 0) * Wide.ofE (eqList alpha j) := by
  have hv : ∀ y, pos.zipIdx.foldl (fun acc (p : ℕ × ℕ) => acc + eqList alpha p.2 *
      xhat ω (svTable ω (lv.cols + 1)) lv.cols p.1 y) 0 =
      ∑ j ∈ range pos.length, eqList alpha j * xhat ω (svTable ω (lv.cols + 1)) lv.cols (pos.getD j 0) y := fun y =>
    zipIdx_sum 0 pos fun p j => eqList alpha j * xhat ω (svTable ω (lv.cols + 1)) lv.cols p y
  have hc : ∀ y, consistency ω lv pos alpha (2 * y) = Wide.ofE (∑ j ∈ range pos.length,
      eqList alpha j * xhat ω (svTable ω (lv.cols + 1)) lv.cols (pos.getD j 0) y) := fun y => by
    rw [← hv]; simp only [consistency, show 2 * y % 2 = 0 by omega, show 2 * y / 2 = y by omega, ↓reduceIte]
  have he : ∀ p, encodeAt ω lv u p = ∑ y ∈ range (2 ^ lv.cols),
      unsplit u y * Wide.ofE (xhat ω (svTable ω (lv.cols + 1)) lv.cols p y) := fun p => foldl_range _ _
  rw [inner_eq]
  simp only [hc, he, ofE_sum, ofE_mul, mul_sum, sum_mul]
  rw [sum_comm]
  exact sum_congr rfl fun y _ => sum_congr rfl fun j _ => by ring

end Constructions.FlockTyped
