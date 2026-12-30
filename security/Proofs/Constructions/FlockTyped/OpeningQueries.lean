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
    read the same after them (`unique`), and keep the claim, at `good` queries, on at most Z of the query and
    consistency coins (`few`).
    Then the draws on which the queries are `good` and some near table is on the claim after the batch number at most
    Z·|elements| + (1 + L)·|elements|^(Q+K): a table on the claim stays on only at those coins or a zero batching coin,
    and each listed table off it is put on it by one batching coin at most. -/
theorem queries_block (elements : List F) (nodup : elements.Nodup) (Q K L Z : ℕ) {T : Type} (near : T → Prop)
    (A : Wide F) (B : T → Wide F) (C : T → (Fin Q → F) → (Fin K → F) → Wide F)
    (e : (Fin Q → F) → (Fin K → F) → Wide F) (good : (Fin Q → F) → Prop) (Ls : List T) (hL : Ls.length ≤ L)
    (listed : ∀ g, near g → ∃ g' ∈ Ls, B g = B g' ∧ C g = C g')
    (unique : ∀ g g', near g → near g' → B g = A → B g' = A → C g = C g')
    (few : ∀ g, near g → B g = A → hits (draws elements (Q + K)) (fun r =>
      good (fun i => r ⟨i.val, by omega⟩) ∧ e (fun i => r ⟨i.val, by omega⟩) (fun j => r ⟨Q + j.val, by omega⟩) =
        C g (fun i => r ⟨i.val, by omega⟩) (fun j => r ⟨Q + j.val, by omega⟩)) ≤ Z) :
    hits (draws elements (Q + K + 1)) (fun r => good (fun i => r ⟨i.val, by omega⟩) ∧ ∃ g, near g ∧
      A + e (fun i => r ⟨i.val, by omega⟩) (fun j => r ⟨Q + j.val, by omega⟩) * r ⟨Q + K, by omega⟩ =
        B g + C g (fun i => r ⟨i.val, by omega⟩) (fun j => r ⟨Q + j.val, by omega⟩) * r ⟨Q + K, by omega⟩) ≤
      Z * elements.length + (1 + L) * elements.length ^ (Q + K) := by
  let q := fun (r : Fin (Q + K + 1) → F) (i : Fin Q) => r ⟨i.val, by omega⟩
  let α := fun (r : Fin (Q + K + 1) → F) (j : Fin K) => r ⟨Q + j.val, by omega⟩
  let β := fun (r : Fin (Q + K + 1) → F) => r ⟨Q + K, by omega⟩
  let OnClaim := fun r => ∃ g, near g ∧ B g = A ∧ good (q r) ∧ e (q r) (α r) = C g (q r) (α r)
  let Off := fun r => ∃ g' ∈ Ls, B g' ≠ A ∧ A + e (q r) (α r) * β r = B g' + C g' (q r) (α r) * β r
  refine (hits.mono _ (b := fun r => OnClaim r ∨ (β r = 0 ∨ Off r)) ?cov).trans
    ((hits.split _ fun r h => h).trans ?_)
  case cov =>
    rintro r ⟨hgood, g, hn, h⟩
    by_cases hB : B g = A
    · rw [hB] at h
      rcases batch_cancel _ _ _ _ h with h0 | h0
      · exact .inr (.inl h0)
      · exact .inl ⟨g, hn, hB, hgood, h0⟩
    · obtain ⟨g', hg', hb, hc⟩ := listed g hn
      exact .inr (.inr ⟨g', hg', hb ▸ hB, by rw [← hb, ← hc]; exact h⟩)
  refine Nat.add_le_add ?_ ((hits.split _ fun r h => h).trans ?_)
  · by_cases ex : ∃ g₀, near g₀ ∧ B g₀ = A
    · obtain ⟨g₀, hn₀, hb₀⟩ := ex
      refine (hits.mono _ (b := fun r => (fun r' : Fin (Q + K) → F =>
          good (fun i => r' ⟨i.val, by omega⟩) ∧
          e (fun i => r' ⟨i.val, by omega⟩) (fun j => r' ⟨Q + j.val, by omega⟩) =
            C g₀ (fun i => r' ⟨i.val, by omega⟩) (fun j => r' ⟨Q + j.val, by omega⟩))
          fun j => r ⟨0 + j.val, by omega⟩) ?sub).trans ?_
      case sub =>
        rintro r ⟨g, hn, hb, hgood, h⟩
        simp only [Nat.zero_add]
        rw [← unique g g₀ hn hn₀ hb hb₀]; exact ⟨hgood, h⟩
      · refine (hits_block elements (Q + K + 1) 0 (Q + K) (by omega) (fun r' : Fin (Q + K) → F =>
          good (fun i => r' ⟨i.val, by omega⟩) ∧ e (fun i => r' ⟨i.val, by omega⟩) (fun j => r' ⟨Q + j.val, by omega⟩) =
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

omit [CharP F 2] [Extension F] in
theorem sampled_size (samples : List (List F × F)) (f : Front F) : (f.sampled samples).size = f.size := by
  induction samples generalizing f with
  | nil => rfl
  | cons zb zs ih => exact ih _

omit [CharP F 2] in
/-- **The weight's size before level l**, at coins of the schedule's lengths: 2^(lanes + cols) of the level's. -/
theorem weightAt_size (S : Constraints) (b : Batched F F S) (c : OpeningCoins F) (h1 : 22 ≤ S.m) (h2 : S.m ≤ 35)
    (hfit : c.Fit S) : ∀ l ≤ lastIndex S.m,
      (weightAt ω low S b c l).size = 2 ^ ((levelOf S.m l).lanes + (levelOf S.m l).cols)
  | 0, _ => by
    have hs := schedule_shape S.m h1 h2
    rw [show levelOf S.m 0 = levelAt S.m 0 from schedule_getD S.m 0 (by omega)]
    simp only [weightAt, firstFront, Front.tabled_eq, levelAt, ↓reduceIte, Nat.mul_zero, Nat.sub_zero]
    congr 1; omega
  | l + 1, hl => by
    have hs := schedule_shape S.m h1 h2
    have hR : lastIndex S.m = levelsAt S.m - 1 := by simp [lastIndex, schedule]
    have hl' : l < lastIndex S.m := by omega
    have ih := weightAt_size S b c h1 h2 hfit l (by omega)
    have hlen : (foldCoinsAt c l).rounds.length = (levelOf S.m l).lanes := by
      have hc : l < c.folds.length := by rw [hfit.2.1]; simp only [schedule, List.length_map, List.length_range]; omega
      have := (hfit.2.2.1 l hc).1
      simpa [foldCoinsAt, List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hc, levelOf] using this
    rw [show levelOf S.m l = levelAt S.m l from schedule_getD S.m l (by omega)] at ih hlen
    rw [show levelOf S.m (l + 1) = levelAt S.m (l + 1) from schedule_getD S.m (l + 1) (by omega)]
    have hne : (foldCoinsAt c l).rounds ≠ [] := by
      intro h; rw [h] at hlen; simp [levelAt] at hlen; split at hlen <;> omega
    show (((weightAt ω low S b c l).rounds true _).1.sampled _).size = _
    rw [sampled_size, (rounds_halves _ _).2 hne]
    simp only [Front.split, halveAll_size, ih, hlen, pow_add, Nat.mul_div_cancel_left _ (Nat.two_pow_pos _)]
    simp only [levelAt, Nat.add_one_ne_zero, ↓reduceIte]
    rw [← pow_succ', ← pow_add]
    congr 1
    omega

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
/-- A table folded at the last level's lane coins has the last word's size and the folded weight. -/
theorem foldedLast (S : Constraints) (b : Batched F F S) (c : OpeningCoins F) (h1 : 22 ≤ S.m) (h2 : S.m ≤ 35)
    (hfit : c.Fit S) (g : ℕ → F) :
    (foldedAt (weightAt ω low S b c (lastIndex S.m)) c.rounds g).size = 2 ^ (levelOf S.m (lastIndex S.m)).cols ∧
      (foldedAt (weightAt ω low S b c (lastIndex S.m)) c.rounds g).weight =
        ((weightAt ω low S b c (lastIndex S.m)).rounds false c.rounds).1.weight := by
  have hs := schedule_shape S.m h1 h2
  have hR : lastIndex S.m = levelsAt S.m - 1 := by simp [lastIndex, schedule]
  refine ⟨?_, by rw [foldedAt, rounds_weight, rounds_weight]; rfl⟩
  have h := weightAt_size ω low S b c h1 h2 hfit (lastIndex S.m) le_rfl
  rw [show levelOf S.m (lastIndex S.m) = levelAt S.m (lastIndex S.m) from
    schedule_getD S.m _ (by omega)] at h ⊢
  rw [foldedAt, (rounds_halves _ _).1, halveAll_size, hfit.2.2.2.1]
  show (weightAt ω low S b c (lastIndex S.m)).size / 2 ^ 4 = _
  rw [h]
  simp only [levelAt, show lastIndex S.m ≠ 0 by omega, ↓reduceIte, pow_add, Nat.mul_div_cancel_left _ (by norm_num : 0 < 2 ^ 4)]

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
  let slots := lv.strata.flatMap fun c => (List.range (2 ^ c)).map fun s => (c, s)
  let pos := fun q : Fin Q → F => positions low lv (List.ofFn q)
  let e := fun (q : Fin Q → F) (α : Fin K → F) =>
    Wide.lift (A := F) (enforced packing.pack rounds (List.ofFn α) ((pos q).map word))
  have hlift : ∀ a : Wide F, Wide.lift (A := F) a = a := fun a => by ext <;> simp [Wide.lift, Sent.zero]
  let mism := fun p => (word p).length ≠ 2 ^ lv.lanes ∨ rowFold packing rounds (word p) ≠ encodeAt ω lv g p
  classical
  let D := (range (2 ^ lv.d)).filter mism
  have hD : D ⊆ range (2 ^ lv.d) := fun x hx => (mem_filter.mp hx).1
  have hcard : radius + 1 ≤ D.card := by
    have hh := hits_range_card mism (2 ^ lv.d)
    have far' : radius < hits (List.range (2 ^ lv.d)) mism := far
    simp only [D]; omega
  let a := fun (x : Fin Q → F) (u : ℕ) => if h : u < Q then
    rowFold packing rounds (word ((pos x).getD u 0)) - encodeAt ω lv g ((pos x).getD u 0) else 0
  refine le_trans (hits.mono _ ?_) (le_trans (hits_far elements nodup low lv.d lv.strata
    (strataOf_le lv.d lv.queries lv.queries) D hD uniform slots rfl K hK a) ?_)
  · rintro r ⟨hgood, heq⟩
    refine ⟨fun j hj => ?_, ?_⟩
    · rw [← positions_getD low lv (fun i => r ⟨i.val, by omega⟩) j] at hj
      simp only [D, mem_filter, mism] at hj
      rcases hj.2 with h | h
      · exact absurd (hgood j j.isLt) h
      · simp only [a]; simp only [show (j : ℕ) < Q from j.isLt, ↓reduceDIte]
        exact sub_ne_zero.mpr h
    · let x := fun i : Fin Q => r ⟨i.val, by omega⟩
      let α := fun j : Fin K => r ⟨Q + j.val, by omega⟩
      have hQ : (pos x).length = Q := positions_length low lv x
      have he : e x α = ∑ j ∈ range Q, rowFold packing rounds (word ((pos x).getD j 0)) *
          Wide.ofE (eqList (List.ofFn α) j) := by
        simp only [e, hlift, enforced_range, List.length_map, hQ]
        refine sum_congr rfl fun j hj => ?_
        have hj' : j < (pos x).length := by rw [hQ]; exact mem_range.mp hj
        rw [List.getD_eq_getElem?_getD, List.getElem?_map, List.getElem?_eq_getElem hj',
          List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hj']
        rfl
      have hcon : C x α = ∑ j ∈ range Q, encodeAt ω lv g ((pos x).getD j 0) *
          Wide.ofE (eqList (List.ofFn α) j) := by
        rw [hC]
      have hsum : ∑ u ∈ range (2 ^ K), a x u * eqAt α u = ∑ j ∈ range Q,
          (rowFold packing rounds (word ((pos x).getD j 0)) - encodeAt ω lv g ((pos x).getD j 0)) *
            Wide.ofE (eqList (List.ofFn α) j) := by
        rw [← sum_subset (range_mono hK) fun u _ hu => by
          simp only [a, show ¬ u < Q from fun h => hu (mem_range.mpr h), ↓reduceDIte, smul_ofE, zero_mul]]
        refine sum_congr rfl fun u hu => ?_
        simp only [a, show u < Q from mem_range.mp hu, ↓reduceDIte, eqList_ofFn, smul_ofE]
      show ∑ u ∈ range (2 ^ K), a x u * eqAt α u = 0
      rw [hsum]
      simp only [sub_mul, sum_sub_distrib, ← he, ← hcon]
      exact sub_eq_zero.mpr heq
  · exact Nat.add_le_add_right (Nat.mul_le_mul_right _ (Nat.div_le_div_right
      (Nat.pow_le_pow_left (Nat.mul_le_mul_left _ (by omega)) _))) _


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
