import Proofs.Constructions.FlockTyped.SkipSound
import Proofs.Constructions.FlockTyped.LincheckPhase
import Proofs.Constructions.FlockTyped.ZerocheckPhase
import Batteries.Data.Fin.Fold

/-! The zerocheck's other coins for any prover, each counted for messages fixed before it: the outer coins, at which a
constraint that fails on the table vanishes from every weighted sum, or a coordinate is 1; the product, a plain
implication; and the cover, from a false claim in to one of the events. -/
set_option autoImplicit false
namespace Constructions.FlockTyped
open Polynomial Verity Finset

variable {F : Type} [Field F]

/-! ## Counting -/

/-- A nonzero affine form vanishes at no more than one coin. -/
theorem hits_affine (elements : List F) (nodup : elements.Nodup) (u w : F) (nz : ¬ (u = 0 ∧ w = 0)) :
    hits elements (fun e => u * e + w = 0) ≤ 1 := by
  classical
  refine hits_roots elements nodup (C u * X + C w) (fun h => nz ?_) 1 natDegree_linear_le _ fun e h => by simpa using h
  have c0 := congrArg (coeff · 0) h
  have c1 := congrArg (coeff · 1) h
  simp [coeff_X, coeff_C] at c0 c1
  exact ⟨c1, c0⟩

/-- **A multilinear sum.** Φ n r d is the coefficients d against the n coins r, and at the first coin it splits into
the sum on the other coins of the coefficients `d (lo v) + e·(d (lo v) + d (hi v))`. If d is nonzero below 2^n, Φ
vanishes on at most n·|elements|^(n−1) of the draws. -/
theorem hits_multilinear (elements : List F) (nodup : elements.Nodup) (Φ : (n : ℕ) → (Fin n → F) → (ℕ → F) → F)
    (lo hi : ℕ → ℕ → ℕ) (base : ∀ r d, Φ 0 r d = d 0)
    (step : ∀ n e t d, Φ (n + 1) (Fin.cons e t) d = Φ n t fun v => d (lo n v) + e * (d (lo n v) + d (hi n v)))
    (cover : ∀ n j, j < 2 ^ (n + 1) → ∃ v < 2 ^ n, j = lo n v ∨ j = hi n v) :
    ∀ (n : ℕ) (d : ℕ → F) (j₀ : ℕ), j₀ < 2 ^ n → d j₀ ≠ 0 →
      hits (draws elements n) (fun r => Φ n r d = 0) ≤ n * elements.length ^ (n - 1)
  | 0, d, j₀, h, nz => by
    obtain rfl : j₀ = 0 := by simpa using h
    rw [hits.zero _ fun r _ e => nz ((base r d).symm.trans e)]
    exact Nat.zero_le _
  | n + 1, d, j₀, h, nz => by
    obtain ⟨v, hv, hj⟩ := cover n j₀ h
    let d' : F → ℕ → F := fun e v => d (lo n v) + e * (d (lo n v) + d (hi n v))
    let bad : F → Prop := fun e => ∀ v < 2 ^ n, d' e v = 0
    have few : hits elements bad ≤ 1 := by
      refine Nat.le_trans (hits.mono elements fun e h => ?_)
        (hits_affine elements nodup (d (lo n v) + d (hi n v)) (d (lo n v)) ?_)
      · have := h v hv; simp only [d'] at this; linear_combination this
      · rintro ⟨h1, h0⟩
        rcases hj with rfl | rfl
        · exact nz h0
        · exact nz (by linear_combination h1 - h0)
    have each : ∀ e, hits ((draws elements n).map fun t => Fin.cons e t) (fun r => Φ (n + 1) r d = 0) ≤
        n * elements.length ^ (n - 1) + hits (draws elements n) fun _ => bad e := by
      intro e
      rw [hits_map']
      simp only [step]
      by_cases b : bad e
      · rw [hits.all (draws elements n) fun _ _ => b]
        exact Nat.le_trans (by unfold hits; exact List.countP_le_length) (Nat.le_add_left _ _)
      · simp only [bad, not_forall] at b
        obtain ⟨v', hv', ne⟩ := b
        exact Nat.le_trans (hits_multilinear elements nodup Φ lo hi base step cover n (d' e) v' hv' ne)
          (Nat.le_add_right _ _)
    rw [draws, hits.flatMap]
    refine Nat.le_trans (sum_le _ fun e _ => each e) ?_
    rw [Verity.sum_add, sum_const, sum_hits_const, length_draws]
    rcases n with _ | n
    · simpa using few
    · simp only [Nat.add_sub_cancel, pow_succ]
      nlinarith [Nat.zero_le (elements.length ^ n * elements.length)]

/-- The equality weights' sum against d, counted over the draws of the point, the first coordinate the low bit. -/
theorem hits_eqAt (elements : List F) (nodup : elements.Nodup) (n : ℕ) (d : ℕ → F) (j₀ : ℕ) (lt : j₀ < 2 ^ n)
    (nz : d j₀ ≠ 0) :
    hits (draws elements n) (fun r => ∑ u ∈ range (2 ^ n), eqAt r u * d u = 0) ≤ n * elements.length ^ (n - 1) := by
  refine hits_multilinear elements nodup (fun n r d => ∑ u ∈ range (2 ^ n), eqAt r u * d u) (fun _ v => v * 2 + 0)
    (fun _ v => v * 2 + 1) (fun r d => by simp [eqAt_prod]) (fun n e t d => ?_) (fun n j h => ?_) n d j₀ lt nz
  · have split : ∀ u, eqAt (Fin.cons e t : Fin (n + 1) → F) u =
        (if u.testBit 0 then e else 1 + e) * eqAt t (u / 2) := fun u => by
      simp only [eqAt_prod, Fin.prod_univ_succ, Fin.cons_zero, Fin.cons_succ, Fin.val_zero, Fin.val_succ,
        Nat.testBit_succ]
    rw [pow_succ, sum_range_mul]
    refine sum_congr rfl fun v _ => ?_
    simp only [sum_range_succ, sum_range_zero, zero_add, split]
    have h0 : (v * 2 + 0).testBit 0 = false := by simp [Nat.testBit_zero]
    have h1 : (v * 2 + 1).testBit 0 = true := by simp [Nat.testBit_zero]
    have d0 : (v * 2 + 0) / 2 = v := by omega
    have d1 : (v * 2 + 1) / 2 = v := by omega
    rw [h0, h1, d0, d1]
    simp only [Bool.false_eq_true, ↓reduceIte]
    ring
  · exact ⟨j / 2, by rw [pow_succ] at h; omega, by omega⟩

omit [Field F] in
/-- **Coordinates of a draw.** An event that reads only the k coordinates of the draw from a on holds on as many of
the draws of n coins as it does of the draws of k, times |elements|^(n−k) for the coordinates it does not read. -/
theorem hits_block (elements : List F) : ∀ (n a k : ℕ) (h : a + k ≤ n) (P : (Fin k → F) → Prop),
    hits (draws elements n) (fun r => P fun j => r ⟨a + j.val, by omega⟩) ≤
      hits (draws elements k) P * elements.length ^ (n - k)
  | 0, a, k, h, P => by
    obtain ⟨rfl, rfl⟩ : a = 0 ∧ k = 0 := by omega
    exact Nat.le_of_eq (by rw [Nat.pow_zero, Nat.mul_one]; congr 1; funext r; exact congrArg P (funext fun j => j.elim0))
  | n + 1, a + 1, k, h, P => by
    have shift : ∀ (e : F) (t : Fin n → F), (fun j : Fin k => (Fin.cons e t : Fin (n + 1) → F) ⟨a + 1 + j.val, by omega⟩) =
        fun j => t ⟨a + j.val, by omega⟩ := fun e t => funext fun j => by
      rw [show (⟨a + 1 + j.val, _⟩ : Fin (n + 1)) = Fin.succ ⟨a + j.val, by omega⟩ from Fin.ext (by simp; omega),
        Fin.cons_succ]
    rw [draws, hits.flatMap]
    refine Nat.le_trans (sum_le (g := fun _ => hits (draws elements k) P * elements.length ^ (n - k)) _
      fun e _ => ?_) (Nat.le_of_eq ?_)
    swap
    · rw [Verity.sum_const, show n + 1 - k = n - k + 1 by omega, pow_succ]; ring
    rw [hits_map']
    simp only [shift]
    exact hits_block elements n a k (by omega) P
  | n + 1, 0, 0, h, P => by
    have one : ∀ r : Fin (n + 1) → F, (fun j : Fin 0 => r ⟨0 + j.val, by omega⟩) = Fin.elim0 := fun r =>
      funext fun j => j.elim0
    simp only [one]
    by_cases p : P Fin.elim0
    · rw [hits.all _ fun _ _ => p, length_draws]; simp [draws, hits, p]
    · rw [hits.zero _ fun _ _ => p]; exact Nat.zero_le _
  | n + 1, 0, k + 1, h, P => by
    have head : ∀ (e : F) (t : Fin n → F), (fun j : Fin (k + 1) => (Fin.cons e t : Fin (n + 1) → F) ⟨0 + j.val, by omega⟩) =
        Fin.cons e fun j : Fin k => t ⟨0 + j.val, by omega⟩ := fun e t => funext fun j => by
      cases j using Fin.cases with
      | zero => rfl
      | succ j =>
        rw [Fin.cons_succ, show (⟨0 + (j.succ : Fin (k + 1)).val, _⟩ : Fin (n + 1)) = Fin.succ ⟨0 + j.val, by omega⟩ from
          Fin.ext (by simp), Fin.cons_succ]
    rw [draws, hits.flatMap, draws, hits.flatMap, ← List.sum_map_mul_right]
    refine sum_le _ fun e _ => ?_
    rw [hits_map', hits_map']
    simp only [head, show n + 1 - (k + 1) = n - k by omega]
    exact hits_block elements n 0 k (by omega) fun s => P (Fin.cons e s)

/-! ## The outer point -/

omit [Field F] in
/-- The fixed coordinates' 128 equality weights, the first coordinate the low bit, are independent over GF(2). -/
def PinnedIndependent [Add F] [Mul F] [Zero F] [OfNat F 1] (pinned : Fin 7 → F) : Prop :=
  ∀ c : Fin 128 → Bool, (∑ b : Fin 128, (if c b then (1 : F) else 0) * eqAt pinned b.val) = 0 → ∀ b, c b = false

/-- At the outer point, the weight of the entry p + 128·lo is the fixed coordinates' at p times the coins' at lo. -/
theorem eqAt_outer {m : ℕ} (hm : 13 ≤ m) (pinned : Fin 7 → F) (coins : Fin (m - 13) → F) {p : ℕ} (hp : p < 128)
    (lo : ℕ) : eqAt (outerPoint pinned coins) (p + 128 * lo) = eqAt pinned p * eqAt coins lo := by
  rw [show (128 : ℕ) = 2 ^ 7 from rfl, eqAt_add (show m - 6 = 7 + (m - 13) by omega) _ (show p < 2 ^ 7 from hp) lo]
  congr 2 <;> funext j <;> simp only [outerPoint]
  · rw [dite_eq_left_of_eq_true (eq_true j.isLt)]
  · rw [dite_eq_right_of_eq_false (eq_false (by omega))]
    congr 1; ext; simp

/-- **The outer coins.** The fixed coordinates have independent weights (`PinnedIndependent`), and the trace's tables
az, bz, cz hold bits. If some entry has az·bz ≠ cz, then over the draws of the m − 13 outer coins, the weighted sums of
az·bz and of cz agree at every skip index on at most (m − 13)·|elements|^(m−14) draws, a share (m − 13)/|elements|. -/
theorem outer_apart [CharP F 2] (elements : List F) (nodup : elements.Nodup) {m : ℕ} (hm : 13 ≤ m)
    (pinned : Fin 7 → F) (indep : PinnedIndependent pinned) (az bz cz : ℕ → F)
    (bits : ∀ a, (az a = 0 ∨ az a = 1) ∧ (bz a = 0 ∨ bz a = 1) ∧ (cz a = 0 ∨ cz a = 1))
    (fails : ∃ (k : Fin 64) (j : ℕ), j < 2 ^ (m - 6) ∧ az (k + 64 * j) * bz (k + 64 * j) ≠ cz (k + 64 * j)) :
    hits (draws elements (m - 13)) (fun coins => ∀ k : Fin 64,
      (sum (2 ^ (m - 6)) fun j => eqAt (outerPoint pinned coins) j * (az (k + 64 * j) * bz (k + 64 * j))) =
        sum (2 ^ (m - 6)) fun j => eqAt (outerPoint pinned coins) j * cz (k + 64 * j)) ≤
      (m - 13) * elements.length ^ (m - 14) := by
  classical
  have two : (2 : F) = 0 := CharP.cast_eq_zero F 2
  obtain ⟨k₀, j₀, hj₀, ne⟩ := fails
  set N := 2 ^ (m - 13) with hN
  have hpow : 2 ^ (m - 6) = N * 128 := by rw [hN, show m - 6 = (m - 13) + 7 by omega, pow_add]; rfl
  let E : ℕ → F := fun j => az (k₀ + 64 * j) * bz (k₀ + 64 * j) + cz (k₀ + 64 * j)
  let D : ℕ → F := fun lo => ∑ p ∈ range 128, eqAt pinned p * E (p + 128 * lo)
  have split : ∀ coins : Fin (m - 13) → F, ∑ j ∈ range (2 ^ (m - 6)), eqAt (outerPoint pinned coins) j * E j =
      ∑ lo ∈ range N, eqAt coins lo * D lo := by
    intro coins
    rw [hpow, sum_range_mul]
    refine sum_congr rfl fun lo _ => ?_
    rw [mul_sum]
    refine sum_congr rfl fun p hp => ?_
    rw [show lo * 128 + p = p + 128 * lo by ring, eqAt_outer hm pinned coins (mem_range.mp hp)]
    ring
  have bit : ∀ j, E j = if decide (E j = 1) then 1 else 0 := by
    intro j
    obtain ⟨ha, hb, hc⟩ := bits (k₀ + 64 * j)
    have : E j = 0 ∨ E j = 1 := by
      simp only [E]
      rcases ha with ha | ha <;> rcases hb with hb | hb <;> rcases hc with hc | hc <;> simp [ha, hb, hc]
      linear_combination two
    rcases this with h | h <;> simp [h]
  have lo₀ : j₀ / 128 < N := Nat.div_lt_of_lt_mul (by rw [Nat.mul_comm, ← hpow]; exact hj₀)
  have hD : D (j₀ / 128) ≠ 0 := by
    intro h0
    have := indep (fun p => decide (E (p.val + 128 * (j₀ / 128)) = 1)) (by
      refine Eq.trans ?_ h0
      rw [Fin.sum_univ_eq_sum_range (fun p => (if decide (E (p + 128 * (j₀ / 128)) = 1) then (1 : F) else 0) *
        eqAt pinned p)]
      exact sum_congr rfl fun p _ => by rw [← bit, mul_comm]) ⟨j₀ % 128, Nat.mod_lt _ (by decide)⟩
    simp only [Nat.mod_add_div, decide_eq_false_iff_not] at this
    have : E j₀ = 0 := by rw [bit j₀]; simp [this]
    exact ne (by simp only [E] at this; linear_combination this - cz (k₀ + 64 * j₀) * two)
  refine Nat.le_trans (hits.mono _ fun coins h => ?_)
    ((hits_eqAt elements nodup (m - 13) D (j₀ / 128) lo₀ hD).trans
      (by rw [show m - 13 - 1 = m - 14 by omega]))
  rw [← split]
  have := h k₀
  rw [sum_eq, sum_eq] at this
  simp only [E, mul_add, sum_add_distrib, this, ← two_mul, two, zero_mul]

/-- No more than one draw of a coin is 1. -/
theorem hits_one_coin (elements : List F) (nodup : elements.Nodup) : hits elements (fun e => e = 1) ≤ 1 :=
  Nat.le_trans (hits.mono elements fun e h => show 1 * e + -1 = 0 by rw [h]; ring)
    (hits_affine elements nodup 1 (-1) fun h => one_ne_zero h.1)

/-- **A coordinate equal to 1.** With no fixed coordinate 1, the draws of the m − 13 outer coins at which a coordinate
of the outer point is 1 number at most (m − 13)·|elements|^(m−14). -/
theorem outer_one (elements : List F) (nodup : elements.Nodup) {m : ℕ} (pinned : Fin 7 → F)
    (none : ∀ i, pinned i ≠ 1) :
    hits (draws elements (m - 13)) (fun coins => ∃ i, outerPoint pinned coins i = 1) ≤
      (m - 13) * elements.length ^ (m - 14) := by
  refine Nat.le_trans (hits.mono _ fun coins ⟨i, h⟩ => ?_)
    (Nat.le_trans (hits.union _ (List.finRange (m - 13)) (fun i coins => coins i = 1)
      (fun _ => 1 * elements.length ^ (m - 13 - 1))
      fun i _ => hits_coin elements 1 (m - 13) i (fun _ e => e = 1) (fun _ _ _ => rfl)
        fun _ => hits_one_coin elements nodup) (Nat.le_of_eq ?_))
  · simp only [outerPoint] at h
    split_ifs at h with low
    · exact absurd h (none _)
    · exact ⟨_, List.mem_finRange _, h⟩
  · rw [sum_const, List.length_finRange, show m - 13 - 1 = m - 14 by omega, Nat.one_mul]

/-- **The product** is a plain implication, no event: if the rounds' last claim is false and the equation claim = a·b
holds, then a or b is not its true value. -/
theorem product_false (claim a b a' b' : F) (wrong : claim ≠ a' * b') (holds : claim = a * b) : a ≠ a' ∨ b ≠ b' := by
  by_contra h
  simp only [not_or, not_not] at h
  exact wrong (by rw [holds, h.1, h.2])

/-! ## The rounds' claims, and the cover -/

/-- The claim after the first i rounds from c, moved by `next` with the messages g at the coins r. -/
def claims {E A : Type} {n : ℕ} (next : Fin n → A → E × E → E → A) (g : Fin n → E × E) (r : Fin n → E) (c : A)
    (i : ℕ) : A :=
  ((List.finRange n).take i).foldl (fun a j => next j a (g j) (r j)) c

theorem claims_succ {E A : Type} {n : ℕ} (next : Fin n → A → E × E → E → A) (g : Fin n → E × E) (r : Fin n → E)
    (c : A) {i : ℕ} (h : i < n) :
    claims next g r c (i + 1) = next ⟨i, h⟩ (claims next g r c i) (g ⟨i, h⟩) (r ⟨i, h⟩) := by
  simp [claims, List.take_add_one, List.foldl_append, h]

theorem claims_all {E A : Type} {n : ℕ} (next : Fin n → A → E × E → E → A) (g : Fin n → E × E) (r : Fin n → E)
    (c : A) : claims next g r c n = Fin.foldl n (fun a j => next j a (g j) (r j)) c := by
  rw [Fin.foldl_eq_foldl_finRange, claims, List.take_of_length_le (by simp)]

/-- A false start and a true end flip at some step. -/
theorem flip (P : ℕ → Prop) : ∀ n, ¬ P 0 → P n → ∃ i < n, ¬ P i ∧ P (i + 1)
  | 0, h0, hn => absurd hn h0
  | n + 1, h0, hn => by
    by_cases h : P n
    · obtain ⟨i, hi, a, b⟩ := flip P n h0 h
      exact ⟨i, by omega, a, b⟩
    · exact ⟨n, by omega, h, hn⟩

/-- **A zerocheck round's event**, the rounds' own count restated on the claims: with no outer coordinate 1, from a
false claim before round i the claim after it is true at no more than 2 values of the round's coin. -/
theorem zerocheckRound_event [CharP F 2] (elements : List F) (nodup : elements.Nodup) {n : ℕ} (x : Fin n → F)
    (one : ∀ i, x i ≠ 1) (A B : ℕ → F) (l : List F) (i : Fin n) (hl : l.length = i) (claim : F) (g : F × F)
    (ne : claim ≠ zerocheckTruth n x l A B) :
    hits elements (fun e => zerocheckRound (x i) claim g e = zerocheckTruth n x (l ++ [e]) A B) ≤ 2 := by
  obtain ⟨i, hi⟩ := i
  simp only at hl
  subst hl
  refine Nat.le_trans (hits.mono _ fun e h => ?_)
    (zerocheckRound_apart elements nodup (x ⟨l.length, hi⟩) (one _) claim _ g
      ((zerocheckReply n x l A B).getD (0, 0)) ne)
  rwa [zerocheckTruth_law n x one l e A B hi] at h

/-- The zerocheck's cover on fixed tables, for any messages at any coins, with the skip weights w and the skip round's
rows vn and ot at the coin z. If some entry of the trace's tables has az·bz ≠ cz, the round equation holds, and the
claims out (a, b at (z, ρ) and the claim on c at (z, outer)) are true of the tables, then one of the events happened:
an outer coordinate is 1 (`outer_one`), every weighted sum vanishes (`outer_apart`), both skip claims are true
(`skip_apart`), or, with no outer coordinate 1, some round turns a false claim true (`zerocheckRound_event`). -/
theorem zerocheck_cover_tables [CharP F 2] {m : ℕ} (w vn ot : Fin 64 → F) (pinned : Fin 7 → F)
    (coins : Fin (m - 13) → F) (az bz cz : ℕ → F) (ab c : Fin 64 → F) (g : Fin (m - 6) → F × F)
    (ρ : Fin (m - 6) → F) (a b : F)
    (wrong : ∃ (k : Fin 64) (j : ℕ), j < 2 ^ (m - 6) ∧ az (k + 64 * j) * bz (k + 64 * j) ≠ cz (k + 64 * j))
    (holds : zerocheckRounds (outerPoint pinned coins)
      (skipRound rowDot vn ot ab c) g ρ = a * b)
    (outA : a = foldLow (m - 6) ρ (fun j => dot w fun s => az (s + 64 * j)) 0)
    (outB : b = foldLow (m - 6) ρ (fun j => dot w fun s => bz (s + 64 * j)) 0)
    (outC : rowDot ot c = sum (2 ^ (m - 6)) fun j =>
      eqAt (outerPoint pinned coins) j * dot w fun s => cz (s + 64 * j)) :
    let x := outerPoint pinned coins
    let hat := fun (t : ℕ → F) (j : ℕ) => dot w fun s => t (s + 64 * j)
    let start := skipRound rowDot vn ot ab c
    let next := fun (i : Fin (m - 6)) claim (g : F × F) r => zerocheckRound (x i) claim g r
    (∃ i, x i = 1) ∨
    (∃ (k : Fin 64) (j : ℕ), j < 2 ^ (m - 6) ∧ az (k + 64 * j) * bz (k + 64 * j) ≠ cz (k + 64 * j)) ∧ (∀ k : Fin 64, (sum (2 ^ (m - 6)) fun j => eqAt x j * (az (k + 64 * j) * bz (k + 64 * j))) =
      sum (2 ^ (m - 6)) fun j => eqAt x j * cz (k + 64 * j)) ∨
    (start = (sum (2 ^ (m - 6)) fun j => eqAt x j * (hat az j * hat bz j)) ∧
      rowDot ot c = sum (2 ^ (m - 6)) fun j => eqAt x j * hat cz j) ∨
    (∀ i, x i ≠ 1) ∧ ∃ i : Fin (m - 6), claims next g ρ start i ≠ zerocheckTruth (m - 6) x (before ρ i) (hat az) (hat bz) ∧
      claims next g ρ start (i + 1) = zerocheckTruth (m - 6) x (before ρ (i + 1)) (hat az) (hat bz) := by
  intro x hat start next
  have empty : before ρ 0 = [] := by simp [before]
  have truth : ∀ (n : ℕ) (y : Fin n → F) (A B : ℕ → F),
      zerocheckTruth n y [] A B = sum (2 ^ n) fun j => eqAt y j * (A j * B j) := by
    intro n; cases n <;> intros <;> rfl
  by_cases one : ∃ i, x i = 1
  · exact .inl one
  refine .inr ?_
  by_cases vanish : ∀ k : Fin 64, (sum (2 ^ (m - 6)) fun j => eqAt x j * (az (k + 64 * j) * bz (k + 64 * j))) =
      sum (2 ^ (m - 6)) fun j => eqAt x j * cz (k + 64 * j)
  · exact .inl ⟨wrong, vanish⟩
  refine .inr ?_
  by_cases skip : start = (sum (2 ^ (m - 6)) fun j => eqAt x j * (hat az j * hat bz j))
  · exact .inl ⟨skip, outC⟩
  refine .inr ⟨fun i h => one ⟨i, h⟩, ?_⟩
  obtain ⟨i, hi, f, t⟩ := flip (fun i => claims next g ρ start i = zerocheckTruth (m - 6) x (before ρ i) (hat az) (hat bz))
    (m - 6) (fun h => skip (h.trans (by rw [empty, truth]))) (by
      show claims next g ρ start (m - 6) = _
      rw [claims_all, zerocheckTruth_fold]
      exact holds.trans (by rw [outA, outB]))
  exact ⟨⟨i, hi⟩, f, t⟩

/-- **The zerocheck's cover.** For a table whose products fail somewhere, any response and any coins: if the check's
product holds and the claims out are true of the table, then one of the events happened: an outer coordinate is 1
(`outer_one`), every weighted sum vanishes (`outer_apart`), both skip claims are true (`skip_apart`), or, with no outer
coordinate 1, some round turns a false claim true (`zerocheckRound_event`). -/
theorem zerocheck_cover [CharP F 2] (lagrange : F → Fin 64 → F) (skip : SkipDomain F) (pinned : Fin 7 → F)
    (S : Constraints) (z : Table S) (fails : ∃ o i, (apply S.A (z o) i && apply S.B (z o) i) ≠ z o i)
    (m : ZerocheckResponse F S) (c : ZerocheckCoins F S) (holds : (checkZerocheck skip pinned S m c).2.Holds)
    (out : (checkZerocheck skip pinned S m c).1.Holds lagrange z) :
    let x := outerPoint pinned c.outer
    let az : ℕ → F := ones (bit (S := S) fun o => apply S.A (z o))
    let bz : ℕ → F := ones (bit (S := S) fun o => apply S.B (z o))
    let cz : ℕ → F := ones (bit z)
    let hat := fun (t : ℕ → F) (j : ℕ) => dot (lagrange c.z) fun s => t (s + 64 * j)
    let start := skipRound rowDot (skip.vanishing c.z) (skip.other c.z) m.rowAB m.rowC
    let next := fun (i : Fin (S.m - 6)) claim (g : F × F) r => zerocheckRound (x i) claim g r
    (∃ i, x i = 1) ∨
    (∃ (k : Fin 64) (j : ℕ), j < 2 ^ (S.m - 6) ∧ az (k + 64 * j) * bz (k + 64 * j) ≠ cz (k + 64 * j)) ∧
      (∀ k : Fin 64, (sum (2 ^ (S.m - 6)) fun j => eqAt x j * (az (k + 64 * j) * bz (k + 64 * j))) =
        sum (2 ^ (S.m - 6)) fun j => eqAt x j * cz (k + 64 * j)) ∨
    (start = (sum (2 ^ (S.m - 6)) fun j => eqAt x j * (hat az j * hat bz j)) ∧
      rowDot (skip.other c.z) m.rowC = sum (2 ^ (S.m - 6)) fun j => eqAt x j * hat cz j) ∨
    (∀ i, x i ≠ 1) ∧ ∃ i : Fin (S.m - 6),
      claims next m.rounds c.ρ start i ≠ zerocheckTruth (S.m - 6) x (before c.ρ i) (hat az) (hat bz) ∧
      claims next m.rounds c.ρ start (i + 1) = zerocheckTruth (S.m - 6) x (before c.ρ (i + 1)) (hat az) (hat bz) := by
  intro x az bz cz hat start next
  have wrong : ∃ (k : Fin 64) (j : ℕ), j < 2 ^ (S.m - 6) ∧ az (k + 64 * j) * bz (k + 64 * j) ≠ cz (k + 64 * j) := by
    obtain ⟨o, i, h⟩ := fails
    have at_ : ∀ y : Table S, bit y (2 ^ S.kLog * o.val + i.val) = y o i := fun y => by
      have h1 : (2 ^ S.kLog * o.val + i.val) / 2 ^ S.kLog = o.val := by
        rw [Nat.mul_add_div (Nat.two_pow_pos _), Nat.div_eq_of_lt i.isLt, Nat.add_zero]
      have h2 : (2 ^ S.kLog * o.val + i.val) % 2 ^ S.kLog = i.val := by
        rw [Nat.mul_add_mod, Nat.mod_eq_of_lt i.isLt]
      unfold bit
      rw [dite_eq_left_of_eq_true (eq_true (by rw [h1]; exact o.isLt))]
      congr 1 <;> exact Fin.ext (by assumption)
    have lt : 2 ^ S.kLog * o.val + i.val < 64 * 2 ^ (S.m - 6) := by
      rw [Nat.mul_comm 64, ← S.cells, Constraints.m, pow_add]
      have := o.isLt
      have := i.isLt
      calc 2 ^ S.kLog * o.val + i.val < 2 ^ S.kLog * (o.val + 1) := by rw [Nat.mul_succ]; omega
        _ ≤ 2 ^ S.kLog * 2 ^ S.blocksLog := Nat.mul_le_mul_left _ (by omega)
        _ = _ := Nat.mul_comm _ _
    refine ⟨⟨(2 ^ S.kLog * o.val + i.val) % 64, Nat.mod_lt _ (by decide)⟩, (2 ^ S.kLog * o.val + i.val) / 64,
      by omega, ?_⟩
    simp only [az, bz, cz, ones, Nat.mod_add_div, at_]
    revert h
    cases apply S.A (z o) i <;> cases apply S.B (z o) i <;> cases z o i <;> simp
  have oA := out.1
  have oB := out.2.1
  have oC := out.2.2
  simp only [checkZerocheck, Evaluations.cClaim, Claim.Holds, extension_skip] at oA oB oC
  refine zerocheck_cover_tables (lagrange c.z) (skip.vanishing c.z) (skip.other c.z) pinned c.outer az bz cz m.rowAB
    m.rowC m.rounds c.ρ m.a m.b wrong holds ?_ ?_ ?_
  · rw [← oA, foldLow_eq]
    simp only [az, mul_zero, add_zero, dot_fin]
  · rw [← oB, foldLow_eq]
    simp only [bz, mul_zero, add_zero, dot_fin]
  · rw [← oC, sum_eq]
    simp only [cz, dot_fin]

end Constructions.FlockTyped
