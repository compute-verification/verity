import Proofs.Constructions.FlockTyped.OpeningLastLevel
import Proofs.Constructions.FlockTyped.Counts.Fibers
import Proofs.Constructions.FlockTyped.Counts.Strata
import Proofs.Constructions.FlockTyped.Counts.Vanishing

/-! The queries' count (`Queries`) at a level below the last. After the next table's samples at most one table near the
next word is on the claim, and it is no fold; the queries and their batch move the claim. A table off it is put on it
by one batching coin at most (`queries_block`); the one on it stays on it only where its codeword agrees with the
folded rows at every query, few query coins, or where the consistency coins zero a nonzero mismatch, few of those. -/
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Finset
open Constructions.Common (hits_map hits_congr)

variable {F : Type} [Field F] [CharP F 2] [Extension F]

/-! ## The block of query coins -/

omit [CharP F 2] [Extension F] in
/-- A batch keeps a claim where it was only at a zero coin or where it adds the same number. -/
theorem batch_cancel (A x y : Wide F) (β : F) (h : A + x * β = A + y * β) : β = 0 ∨ x = y := by
  have h0 := congrArg Wide.c0 h
  have h1 := congrArg Wide.c1 h
  simp only [wide_add, wide_smul, add_right_inj] at h0 h1
  by_cases hβ : β = 0
  · exact .inl hβ
  · exact .inr (Wide.ext (mul_right_cancel₀ hβ h0) (mul_right_cancel₀ hβ h1))

omit [CharP F 2] [Extension F] in
/-- **A table off the claim**: its sum differs from the claim by a nonzero number, so one batching coin at most puts it
    on the claim, whatever the number the coin multiplies. -/
theorem hits_batch_off (elements : List F) (nodup : elements.Nodup) (A B u v : Wide F) (off : B ≠ A) :
    hits elements (fun β => A + u * β = B + v * β) ≤ 1 := by
  have hc : A.c0 ≠ B.c0 ∨ A.c1 ≠ B.c1 := by
    by_contra h; push Not at h; exact off (Wide.ext h.1.symm h.2.symm)
  rcases hc with h | h
  · refine (hits.mono _ fun β hβ => ?_).trans (hits_affine elements nodup (u.c0 - v.c0) (A.c0 - B.c0)
      fun z => h (sub_eq_zero.mp z.2))
    have := congrArg Wide.c0 hβ
    simp only [wide_add, wide_smul] at this
    linear_combination this
  · refine (hits.mono _ fun β hβ => ?_).trans (hits_affine elements nodup (u.c1 - v.c1) (A.c1 - B.c1)
      fun z => h (sub_eq_zero.mp z.2))
    have := congrArg Wide.c1 hβ
    simp only [wide_add, wide_smul] at this
    linear_combination this

omit [CharP F 2] [Extension F] in
open Classical in
/-- **The query block**: draws of the Q query coins, the K consistency coins and the batching coin. Of the tables near
    the next word, listed (up to what their sums read) by at most L, the ones on the claim A before the queries all
    read the same after them (`unique`), and keep the claim on at most Z of the query and consistency coins (`few`).
    Then the draws on which some near table is on the claim after the batch number at most
    Z·|elements| + (1 + L)·|elements|^(Q+K): a table on the claim stays on only at those coins or a zero batching coin,
    and each listed table off it is put on it by one batching coin at most. -/
theorem queries_block (elements : List F) (nodup : elements.Nodup) (Q K L Z : ℕ) {T : Type} (near : T → Prop)
    (A : Wide F) (B : T → Wide F) (C : T → (Fin Q → F) → (Fin K → F) → Wide F)
    (e : (Fin Q → F) → (Fin K → F) → Wide F) (Ls : List T) (hL : Ls.length ≤ L)
    (listed : ∀ g, near g → ∃ g' ∈ Ls, B g = B g' ∧ C g = C g')
    (unique : ∀ g g', near g → near g' → B g = A → B g' = A → C g = C g')
    (few : ∀ g, near g → B g = A → hits (draws elements (Q + K)) (fun r =>
      e (fun i => r ⟨i.val, by omega⟩) (fun j => r ⟨Q + j.val, by omega⟩) =
        C g (fun i => r ⟨i.val, by omega⟩) (fun j => r ⟨Q + j.val, by omega⟩)) ≤ Z) :
    hits (draws elements (Q + K + 1)) (fun r => ∃ g, near g ∧
      A + e (fun i => r ⟨i.val, by omega⟩) (fun j => r ⟨Q + j.val, by omega⟩) * r ⟨Q + K, by omega⟩ =
        B g + C g (fun i => r ⟨i.val, by omega⟩) (fun j => r ⟨Q + j.val, by omega⟩) * r ⟨Q + K, by omega⟩) ≤
      Z * elements.length + (1 + L) * elements.length ^ (Q + K) := by
  let q := fun (r : Fin (Q + K + 1) → F) (i : Fin Q) => r ⟨i.val, by omega⟩
  let α := fun (r : Fin (Q + K + 1) → F) (j : Fin K) => r ⟨Q + j.val, by omega⟩
  let β := fun (r : Fin (Q + K + 1) → F) => r ⟨Q + K, by omega⟩
  let OnClaim := fun r => ∃ g, near g ∧ B g = A ∧ e (q r) (α r) = C g (q r) (α r)
  let Off := fun r => ∃ g' ∈ Ls, B g' ≠ A ∧ A + e (q r) (α r) * β r = B g' + C g' (q r) (α r) * β r
  refine (hits.mono _ (b := fun r => OnClaim r ∨ (β r = 0 ∨ Off r)) ?cov).trans
    ((hits.split _ fun r h => h).trans ?_)
  case cov =>
    rintro r ⟨g, hn, h⟩
    by_cases hB : B g = A
    · rw [hB] at h
      rcases batch_cancel _ _ _ _ h with h0 | h0
      · exact .inr (.inl h0)
      · exact .inl ⟨g, hn, hB, h0⟩
    · obtain ⟨g', hg', hb, hc⟩ := listed g hn
      exact .inr (.inr ⟨g', hg', hb ▸ hB, by rw [← hb, ← hc]; exact h⟩)
  refine Nat.add_le_add ?_ ((hits.split _ fun r h => h).trans ?_)
  · by_cases ex : ∃ g₀, near g₀ ∧ B g₀ = A
    · obtain ⟨g₀, hn₀, hb₀⟩ := ex
      refine (hits.mono _ (b := fun r => (fun r' : Fin (Q + K) → F =>
          e (fun i => r' ⟨i.val, by omega⟩) (fun j => r' ⟨Q + j.val, by omega⟩) =
            C g₀ (fun i => r' ⟨i.val, by omega⟩) (fun j => r' ⟨Q + j.val, by omega⟩))
          fun j => r ⟨0 + j.val, by omega⟩) ?sub).trans ?_
      case sub =>
        rintro r ⟨g, hn, hb, h⟩
        simp only [Nat.zero_add]
        rw [← unique g g₀ hn hn₀ hb hb₀]; exact h
      · refine (hits_block elements (Q + K + 1) 0 (Q + K) (by omega) (fun r' : Fin (Q + K) → F =>
          e (fun i => r' ⟨i.val, by omega⟩) (fun j => r' ⟨Q + j.val, by omega⟩) =
            C g₀ (fun i => r' ⟨i.val, by omega⟩) (fun j => r' ⟨Q + j.val, by omega⟩))).trans ?_
        rw [show Q + K + 1 - (Q + K) = 1 by omega, pow_one]
        exact Nat.mul_le_mul_right _ (few g₀ hn₀ hb₀)
    · rw [hits.zero _ fun r _ ⟨g, hn, hb, _⟩ => ex ⟨g, hn, hb⟩]; exact Nat.zero_le _
  · rw [add_mul, one_mul]
    refine Nat.add_le_add ?_ ?_
    · have h := hits_coin elements 1 (Q + K + 1) ⟨Q + K, by omega⟩ (fun _ x => x = 0) (fun _ _ _ => rfl)
        fun _ => (hits.mono _ fun x (hx : x = 0) => by rw [hx]; ring).trans
          (hits_affine elements nodup 1 0 fun z => one_ne_zero z.1)
      simpa using h
    · have h := hits_coin elements L (Q + K + 1) ⟨Q + K, by omega⟩
        (fun r x => ∃ g' ∈ Ls, B g' ≠ A ∧ A + e (q r) (α r) * x = B g' + C g' (q r) (α r) * x)
        (fun r r' agree => by
          have hq : q r = q r' := funext fun i => agree _ (by simp; omega)
          have ha : α r = α r' := funext fun j => agree _ (by simp)
          simp only [hq, ha])
        fun r => (hits.union _ Ls _ (fun _ => 1) fun g' _ => by
            by_cases hb : B g' = A
            · rw [hits.zero _ fun x _ h => h.1 hb]; exact Nat.zero_le _
            · exact (hits.mono _ fun x h => h.2).trans (hits_batch_off elements nodup _ _ _ _ hb)).trans
          (by rw [Verity.sum_const, mul_one]; exact hL)
      rw [Nat.add_sub_cancel] at h; exact h

/-- A sum of K's numbers, word by word. -/
theorem sum_c0 {ι : Type} (s : Finset ι) (f : ι → Wide F) : (∑ i ∈ s, f i).c0 = ∑ i ∈ s, (f i).c0 := by
  classical
  induction s using Finset.induction_on with
  | empty => rfl
  | insert i s hi ih => rw [sum_insert hi, sum_insert hi, wide_add, ih]
theorem sum_c1 {ι : Type} (s : Finset ι) (f : ι → Wide F) : (∑ i ∈ s, f i).c1 = ∑ i ∈ s, (f i).c1 := by
  classical
  induction s using Finset.induction_on with
  | empty => rfl
  | insert i s hi ih => rw [sum_insert hi, sum_insert hi, wide_add, ih]

open Classical in
/-- **The table on the claim, far from the rows**: Q stratified query coins and K consistency coins, Q ≤ 2^K. The
    mismatch a x at the queries x is nonzero at every query whose position is in D; its sum against the consistency
    coins' equality weights is zero on few draws: those whose queries all miss D, at most
    (|elements|·(2^d − |D|))^Q / 2^(d·Q) of the query coins, and those whose consistency coins zero a nonzero
    mismatch, at most K·|elements|^(K−1) of them at each query coins. -/
theorem hits_far (elements : List F) (nodup : elements.Nodup) (low : F → ℕ) (d : ℕ) (strata : List ℕ)
    (hc : ∀ c ∈ strata, c ≤ d) (D : Finset ℕ) (hD : D ⊆ range (2 ^ d))
    (uniform : ∀ t ≤ d, ∀ v < 2 ^ t, hits elements (fun x => low x % 2 ^ t = v) * 2 ^ t = elements.length)
    (slots : List (ℕ × ℕ)) (hs : slots = strata.flatMap fun c => (List.range (2 ^ c)).map fun s => (c, s))
    (K : ℕ) (hK : slots.length ≤ 2 ^ K) (a : (Fin slots.length → F) → ℕ → Wide F) :
    hits (draws elements (slots.length + K)) (fun r =>
      (∀ j : Fin slots.length, slots[j].2 <<< (d - slots[j].1) ||| low (r ⟨j.val, by omega⟩) % 2 ^ (d - slots[j].1) ∈ D →
        a (fun i => r ⟨i.val, by omega⟩) j ≠ 0) ∧
      ∑ u ∈ range (2 ^ K), a (fun i => r ⟨i.val, by omega⟩) u * eqAt (fun j : Fin K => r ⟨slots.length + j.val, by omega⟩) u = 0) ≤
      (elements.length * (2 ^ d - D.card)) ^ slots.length / (2 ^ d) ^ slots.length * elements.length ^ K +
        elements.length ^ slots.length * (K * elements.length ^ (K - 1)) := by
  let Miss := fun x : Fin slots.length → F => ∀ j : Fin slots.length, slots[j].2 <<< (d - slots[j].1) ||| low (x j) % 2 ^ (d - slots[j].1) ∉ D
  let Zero := fun (x : Fin slots.length → F) (y : Fin K → F) => (∃ j < 2 ^ K, a x j ≠ 0) ∧
    ∑ u ∈ range (2 ^ K), a x u * eqAt y u = 0
  refine (hits.mono _ (b := fun r => (fun x => Miss x) (fun j => r ⟨0 + j.val, by omega⟩) ∨
      Zero (fun i => r ⟨i.val, by omega⟩) (fun j => r ⟨slots.length + j.val, by omega⟩)) ?cov).trans
    ((hits.split _ fun r h => h).trans (Nat.add_le_add ?_ ?_))
  case cov =>
    rintro r ⟨hit, sum⟩
    by_cases m : ∀ j : Fin slots.length, slots[j].2 <<< (d - slots[j].1) ||| low (r ⟨j.val, by omega⟩) % 2 ^ (d - slots[j].1) ∉ D
    · exact .inl fun j => by simpa using m j
    · push Not at m
      obtain ⟨j, hj⟩ := m
      exact .inr ⟨⟨j.val, by omega, hit j hj⟩, sum⟩
  · refine (hits_block elements (slots.length + K) 0 slots.length (by omega) Miss).trans ?_
    rw [show slots.length + K - slots.length = K by omega]
    refine Nat.mul_le_mul_right _ ((Nat.le_div_iff_mul_le (pow_pos (Nat.two_pow_pos d) _)).mpr ?_)
    subst hs
    exact hits_strata_miss elements low d strata hc D hD uniform
  · refine hits_fiber elements _ (slots.length + K) slots.length K rfl Zero fun x => ?_
    by_cases nz : ∃ j < 2 ^ K, a x j ≠ 0
    · obtain ⟨j, hj, ha⟩ := nz
      have hc : (a x j).c0 ≠ 0 ∨ (a x j).c1 ≠ 0 := by
        by_contra h; push Not at h; exact ha (Wide.ext h.1 h.2)
      rcases hc with h | h
      · refine (hits.mono _ fun y hy => ?_).trans (hits_eqAt elements nodup K (fun u => (a x u).c0) j hj h)
        have := congrArg Wide.c0 hy.2
        rw [sum_c0] at this
        simpa [mul_comm] using this
      · refine (hits.mono _ fun y hy => ?_).trans (hits_eqAt elements nodup K (fun u => (a x u).c1) j hj h)
        have := congrArg Wide.c1 hy.2
        rw [sum_c1] at this
        simpa [mul_comm] using this
    · rw [hits.zero _ fun y _ hy => nz hy.1]; exact Nat.zero_le _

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
  have hz := zip_levels (lastIndex S.m) r c hr hc
  simp only [carriedAt, hz, ← List.map_take, List.take_range, Nat.min_eq_left (Nat.le_of_lt hk),
    Nat.min_eq_left (Nat.succ_le_of_lt hk), List.range_succ, List.map_append, List.foldl_append]
  rfl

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

end level

/-! ## The queries' sum and the queries' weight -/

/-- A sum along a list with its indices. -/
theorem zipIdx_sum {α R : Type} [AddCommMonoid R] (d : α) (row : List α) (f : α → ℕ → R) :
    row.zipIdx.foldl (fun acc (p : α × ℕ) => acc + f p.1 p.2) 0 = ∑ j ∈ range row.length, f (row.getD j d) j := by
  have h := take_zipIdx d row row.length le_rfl
  rw [List.take_length] at h
  rw [h, List.foldl_map, foldl_range]

/-- **The queries' sum**: each opened row folded at the lane coins, at its consistency coins' weight. -/
theorem enforced_sum (pack : Word → F) (fold : List (Wide F)) (alpha : List F) (rows : List (List Word)) :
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

end Constructions.FlockTyped
