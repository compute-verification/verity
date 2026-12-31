module

public import Proofs.Constructions.FlockTyped.SkipSound
public import Proofs.Constructions.FlockTyped.LincheckPhase
public import Proofs.Constructions.FlockTyped.ZerocheckPhase

/-! The zerocheck's other coins for any prover, each counted for messages fixed before it: the outer coins, at which a
constraint that fails on the table vanishes from every weighted sum, or a coordinate is 1; the product, a plain
implication; and the cover, from a false claim in to one of the events. -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Polynomial Verity Finset

variable {F : Type} [Field F]

/-! ## The outer point -/

/-- The fixed coordinates' 128 equality weights, the first coordinate the low bit, are independent over GF(2). -/
def PinnedIndependent (pinned : Fin 7 → F) : Prop :=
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
        fun _ => hits_value elements nodup 1) (Nat.le_of_eq ?_))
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

/-- From two different claims, the zerocheck's next claims at a coordinate other than 1 agree at no more than 2
coins. -/
theorem zerocheckRound_apart [CharP F 2] (elements : List F) (nodup : elements.Nodup) (x : F) (one : x ≠ 1) (b b' : F)
    (g g' : F × F) (ne : b ≠ b') :
    hits elements (fun e => zerocheckRound x b g e = zerocheckRound x b' g' e) ≤ 2 := by
  have two : (2 : F) = 0 := CharP.cast_eq_zero F 2
  have unit : (1 + x) ≠ 0 := fun h => one (by linear_combination h - two)
  refine Nat.le_trans (hits.mono elements fun e h => (show (g.2 - g'.2) * e ^ 2 +
      (((b + g.1 * x) * (1 + x)⁻¹ - (b' + g'.1 * x) * (1 + x)⁻¹) + (g.1 - g'.1) + (g.2 - g'.2)) * e +
      ((b + g.1 * x) * (1 + x)⁻¹ - (b' + g'.1 * x) * (1 + x)⁻¹) = 0 by
    simp only [zerocheckRound] at h; linear_combination h)) (hits_quadratic elements nodup _ _ _ ?_)
  rintro ⟨h2, h1, h0⟩
  have hu := inv_mul_cancel_right₀ unit (b + g.1 * x)
  have hu' := inv_mul_cancel_right₀ unit (b' + g'.1 * x)
  exact ne (by linear_combination -hu + hu' + (1 + x) * h0 - x * (h1 - h0 - h2))

/-- **A zerocheck round's event**, the rounds' own count restated on the claims: with no outer coordinate 1, from a
false claim before round i the claim after it is true at no more than 2 values of the round's coin. -/
theorem zerocheckRound_event [CharP F 2] (elements : List F) (nodup : elements.Nodup) {n : ℕ} (x : Fin n → F)
    (one : ∀ i, x i ≠ 1) (A B : ℕ → F) (l : List F) (i : Fin n) (hl : l.length = i) (claim : F) (g : F × F)
    (ne : claim ≠ zerocheckTruth n x l A B) :
    hits elements (fun e => zerocheckRound (x i) claim g e = zerocheckTruth n x (l ++ [e]) A B) ≤ 2 :=
  zerocheck_moves.few (fun x one => zerocheckRound_apart elements nodup x one) x one A B l i hl claim g ne

/-- **The zerocheck's rounds are sound for any messages that read only the coins before them**, with no outer coordinate
1: over the draws of n coins, a claim that is not Σ eq(x, j)·a(j)·b(j) ends at a·b of the folded tables on at most
n·2·|elements|^(n−1). -/
theorem zerocheck_rounds_sound [CharP F 2] (elements : List F) (nodup : elements.Nodup) {n : ℕ} (x : Fin n → F)
    (one : ∀ i, x i ≠ 1) (a b : ℕ → F) (claim : F) (m : (Fin n → F) → Fin n → F × F)
    (causal : ∀ (i : Fin n) r r', (∀ j : Fin n, j.val < i.val → r j = r' j) → m r i = m r' i)
    (wrong : claim ≠ sum (2 ^ n) fun j => eqAt x j * (a j * b j)) :
    hits (draws elements n) (fun r => zerocheckRounds x claim (m r) r = foldLow n r a 0 * foldLow n r b 0) ≤
      n * (2 * elements.length ^ (n - 1)) := by
  simp only [← zerocheckClaim_zero (fun i => i.elim0)]
  exact zerocheck_moves.sound (fun x one => zerocheckRound_apart elements nodup x one) x one a b claim m causal wrong

/-- **The zerocheck's events**, for the trace's tables az, bz, cz at the outer point x, the skip weights w and the skip
round's rows vn and ot at the coin z, and any messages: an outer coordinate is 1 (`outer_one`), every weighted sum
vanishes though some entry has az·bz ≠ cz (`outer_apart`), both skip claims are true (`skip_apart`), or, with no outer
coordinate 1, some round turns a false claim true (`zerocheckRound_event`). -/
def ZerocheckEvent {n : ℕ} (w vn ot : Fin 64 → F) (x : Fin n → F) (az bz cz : ℕ → F) (ab c : Fin 64 → F)
    (g : Fin n → F × F) (ρ : Fin n → F) : Prop :=
  let hat := fun (t : ℕ → F) (j : ℕ) => dot w fun s => t (s + 64 * j)
  let start := skipRound rowDot vn ot ab c
  let next := fun (i : Fin n) claim (g : F × F) r => zerocheckRound (x i) claim g r
  (∃ i, x i = 1) ∨
  (∃ (k : Fin 64) (j : ℕ), j < 2 ^ n ∧ az (k + 64 * j) * bz (k + 64 * j) ≠ cz (k + 64 * j)) ∧
    (∀ k : Fin 64, (sum (2 ^ n) fun j => eqAt x j * (az (k + 64 * j) * bz (k + 64 * j))) =
      sum (2 ^ n) fun j => eqAt x j * cz (k + 64 * j)) ∨
  (start = (sum (2 ^ n) fun j => eqAt x j * (hat az j * hat bz j)) ∧
    rowDot ot c = sum (2 ^ n) fun j => eqAt x j * hat cz j) ∨
  (∀ i, x i ≠ 1) ∧ ∃ i : Fin n, claims next g ρ start i ≠ zerocheckTruth n x (before ρ i) (hat az) (hat bz) ∧
    claims next g ρ start (i + 1) = zerocheckTruth n x (before ρ (i + 1)) (hat az) (hat bz)

/-- The zerocheck's cover on fixed tables, for any messages at any coins, with the skip weights w and the skip round's
rows vn and ot at the coin z. If some entry of the trace's tables has az·bz ≠ cz, the round equation holds, and the
claims out (a, b at (z, ρ) and the claim on c at (z, outer)) are true of the tables, then one of the events happened. -/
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
    ZerocheckEvent w vn ot (outerPoint pinned coins) az bz cz ab c g ρ := by
  unfold ZerocheckEvent
  intro hat start next
  let x := outerPoint pinned coins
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
  refine rounds_flip (fun _ => halveLow) zerocheckClaim next x (hat az) (hat bz) g ρ start skip ?_
  refine Eq.trans ?_ (zerocheckTruth_fold (m - 6) x ρ (hat az) (hat bz)).symm
  exact holds.trans (by rw [outA, outB])

/-- **The zerocheck's cover.** For a table whose products fail somewhere, any response and any coins: if the check's
product holds and the claims out are true of the table, then one of the events happened. -/
theorem zerocheck_cover [CharP F 2] (lagrange : F → Fin 64 → F) (skip : SkipDomain F) (pinned : Fin 7 → F)
    (S : Constraints) (z : Table S) (fails : ∃ o i, (apply S.A (z o) i && apply S.B (z o) i) ≠ z o i)
    (m : ZerocheckResponse F S) (c : ZerocheckCoins F S) (holds : (checkZerocheck skip pinned S m c).2.Holds)
    (out : (checkZerocheck skip pinned S m c).1.Holds lagrange z) :
    ZerocheckEvent (lagrange c.z) (skip.vanishing c.z) (skip.other c.z) (outerPoint pinned c.outer)
      (ones (bit (S := S) fun o => apply S.A (z o))) (ones (bit (S := S) fun o => apply S.B (z o))) (ones (bit z))
      m.rowAB m.rowC m.rounds c.ρ := by
  let az : ℕ → F := ones (bit (S := S) fun o => apply S.A (z o))
  let bz : ℕ → F := ones (bit (S := S) fun o => apply S.B (z o))
  let cz : ℕ → F := ones (bit z)
  have wrong : ∃ (k : Fin 64) (j : ℕ), j < 2 ^ (S.m - 6) ∧ az (k + 64 * j) * bz (k + 64 * j) ≠ cz (k + 64 * j) := by
    obtain ⟨o, i, h⟩ := fails
    have at_ : ∀ y : Table S, bit y (o.val * 2 ^ S.kLog + i.val) = y o i := fun y => bit_at S y o.isLt i.isLt
    have lt : o.val * 2 ^ S.kLog + i.val < 64 * 2 ^ (S.m - 6) := by
      rw [Nat.mul_comm 64, ← S.cells, Constraints.m, pow_add]
      have := o.isLt
      have := i.isLt
      calc o.val * 2 ^ S.kLog + i.val < (o.val + 1) * 2 ^ S.kLog := by rw [Nat.succ_mul]; omega
        _ ≤ _ := Nat.mul_le_mul_right _ (by omega)
    refine ⟨⟨(o.val * 2 ^ S.kLog + i.val) % 64, Nat.mod_lt _ (by decide)⟩, (o.val * 2 ^ S.kLog + i.val) / 64,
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
