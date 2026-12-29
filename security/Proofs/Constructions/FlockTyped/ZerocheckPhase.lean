import Proofs.Constructions.FlockTyped.ZerocheckLaw
import Proofs.Constructions.FlockTyped.LincheckPhase
import Proofs.Constructions.FlockTyped.MaskedLaw

/-! The zerocheck phase's law, at a field of characteristic 2: the check of the phase's own response returns its
evaluations, its product holds, and the evaluations are true of a table that satisfies its constraints, on the
verifier's coins whose drawn outer coordinates are not 1; and behind the pads the same check reads as in the clear. -/
set_option autoImplicit false
namespace Constructions.FlockTyped
open Finset

variable {F : Type} [Field F] [CharP F 2]

omit [CharP F 2] in
theorem rowDot_eq (u v : Fin 64 → F) : rowDot u v = ∑ i, u i * v i := by
  rw [rowDot, dot_fin]
  exact Finset.sum_congr rfl fun s _ => by simp [s.isLt, mul_comm]

omit [CharP F 2] in
/-- Folded at n coins, the top bit first, a table's entry s is its entries u + s weighted at the coins reversed. -/
theorem fold_one : ∀ (n : ℕ) (r : Fin n → F) (v : ℕ → F) (s : ℕ),
    fold 1 n r v s = ∑ u ∈ range (2 ^ n), eqAt (fun j => r j.rev) u * v (u + s)
  | 0, r, v, s => by simp [fold, eqAt_prod]
  | n + 1, r, v, s => by
    simp only [fold]
    rw [fold_one n, pow_succ, mul_two, Finset.sum_range_add, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun u hu => ?_
    obtain ⟨lo, hi⟩ := eqAt_top (fun j : Fin (n + 1) => r j.rev) (Finset.mem_range.mp hu)
    rw [lo, hi]
    simp only [Fin.rev_castSucc, Fin.rev_last, halve, Nat.one_mul]
    rw [show 2 ^ n + u + s = u + s + 2 ^ n by ring]
    ring

omit [CharP F 2] in
/-- The equality weights with the top bit first are those of the point reversed. -/
theorem eqTable_eq : ∀ (n : ℕ) (x : Fin n → F) (j : ℕ), j < 2 ^ n → eqTable n x j = eqAt (fun i => x i.rev) j
  | 0, x, j, hj => by
    obtain rfl : j = 0 := by simpa using hj
    simp [eqTable, eqAt_prod]
  | n + 1, x, j, hj => by
    by_cases h : j < 2 ^ n
    · simp only [eqTable, h, ↓reduceIte]
      rw [(eqAt_top (fun i : Fin (n + 1) => x i.rev) h).1, eqTable_eq n _ j h]
      simp only [Fin.rev_castSucc, Fin.rev_last]
      ring
    · obtain ⟨u, rfl⟩ : ∃ u, j = 2 ^ n + u := ⟨j - 2 ^ n, by omega⟩
      have hu : u < 2 ^ n := by rw [pow_succ] at hj; omega
      simp only [eqTable, h, ↓reduceIte, Nat.add_sub_cancel_left]
      rw [(eqAt_top (fun i : Fin (n + 1) => x i.rev) hu).2, eqTable_eq n _ u hu]
      simp only [Fin.rev_castSucc, Fin.rev_last]
      ring

theorem Constraints.cells (S : Constraints) : 2 ^ S.m = 2 ^ (S.m - 6) * 64 := by
  rw [show (64 : ℕ) = 2 ^ 6 from rfl, ← pow_add,
    Nat.sub_add_cancel (by have := S.six; unfold Constraints.m; omega)]

omit [CharP F 2] in
/-- A claim's extension, over the addresses s + 64·j. -/
theorem extension_skip (S : Constraints) (w : Fin 64 → F) (p : Fin (S.m - 6) → F) (x : ℕ → Bool) :
    extension (m := S.m) w p x =
      ∑ j ∈ range (2 ^ (S.m - 6)), eqAt p j * ∑ s : Fin 64, w s * ones x (s.val + 64 * j) := by
  have step : ∀ (acc : F) (a : ℕ), (if x a then acc + w ⟨a % 64, Nat.mod_lt _ (by decide)⟩ * eqAt p (a / 64) else acc) =
      acc + if x a then w ⟨a % 64, Nat.mod_lt _ (by decide)⟩ * eqAt p (a / 64) else 0 := fun acc a => by
    split <;> simp
  simp only [extension, step]
  rw [foldl_add_eq, zero_add, list_sum_range, S.cells, sum_range_mul]
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [Finset.mul_sum, ← Fin.sum_univ_eq_sum_range]
  refine Finset.sum_congr rfl fun s _ => ?_
  have hs := s.isLt
  have div : (j * 64 + s.val) / 64 = j := by omega
  have at64 : (⟨(j * 64 + s.val) % 64, Nat.mod_lt _ (by decide)⟩ : Fin 64) = s := Fin.ext (by simp)
  simp only [at64, div, ones, show s.val + 64 * j = j * 64 + s.val by ring]
  split <;> ring

omit [CharP F 2] in
/-- On a table that satisfies its constraints, A·z times B·z is z, address by address. -/
theorem ones_holds (S : Constraints) (z : Table S) (hz : Satisfies S z) :
    ∀ i < 64 * 2 ^ (S.m - 6), ones (E := F) (bit (S := S) fun o => apply S.A (z o)) i *
      ones (bit (S := S) fun o => apply S.B (z o)) i = ones (bit z) i := by
  intro i hi
  rw [Nat.mul_comm, ← S.cells, Constraints.m, pow_add] at hi
  have ho : i / 2 ^ S.kLog < 2 ^ S.blocksLog := Nat.div_lt_of_lt_mul (by rwa [Nat.mul_comm] at hi)
  have key := hz.1 ⟨_, ho⟩ ⟨i % 2 ^ S.kLog, Nat.mod_lt _ (Nat.two_pow_pos _)⟩
  simp only [ones, bit, ho, ↓reduceDIte, ← key]
  cases apply S.A _ _ <;> cases apply S.B _ _ <;> simp

/-- **The zerocheck phase's law**: on the skip domain's facts at every coin z and fixed coordinates that are not 1,
    the check of the phase's own response returns its evaluations, its product holds, and the evaluations are true of
    a table that satisfies its constraints, wherever no drawn outer coordinate is 1. -/
theorem zerocheck_phase_correct (lagrange : F → Fin 64 → F) (skip : SkipDomain F) (pinned : Fin 7 → F)
    (facts : ∀ z, SkipFacts lagrange skip.nodes z (skip.vanishing z) (skip.other z)) (fixed : ∀ i, pinned i ≠ 1) :
    ZerocheckCorrect lagrange skip pinned := by
  intro S z c hz hc
  have key := zerocheck_correct pinned (skip.vanishing c.z) (skip.other c.z) c.outer lagrange skip.nodes c.z c.ρ
    _ _ _ (facts c.z) (ones_holds S z hz) (outerPoint_ne_one pinned c.outer fixed hc)
  simp only [zerocheckCheck] at key
  refine ⟨rfl, ?_, ?_, ?_, ?_⟩
  · simp only [checkZerocheck, zerocheck, Product.Holds]
    convert congrArg Prod.fst key using 3
    funext u v
    exact rowDot_eq u v
  · simp only [zerocheck, zerocheckTables, extension_skip, fold_one, dot_fin, add_zero]
  · simp only [zerocheck, zerocheckTables, extension_skip, fold_one, dot_fin, add_zero]
  · simp only [Evaluations.cClaim, Claim.Holds, zerocheck, zerocheckTables, extension_skip, rowDot_eq, sum_eq, dot_fin]
    simp only [Finset.mul_sum]
    symm
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun j hj => ?_
    rw [Finset.sum_comm, eqTable_eq _ _ _ (Finset.mem_range.mp hj)]
    refine Finset.sum_congr rfl fun s _ => ?_
    rw [← (facts c.z).other_reads s, Finset.sum_mul, Finset.mul_sum]
    exact Finset.sum_congr rfl fun i _ => by ring

/-! ## The zerocheck's check behind the pads -/

section masked
variable {k n : ℕ}

omit [CharP F 2] in
theorem eval_zerocheckRounds (x : Fin n → F) (g : Fin n → Affine F k × Affine F k) (r : Fin n → F) (c : Affine F k)
    (h : Fin k → F) :
    (zerocheckRounds x c g r).eval h = zerocheckRounds x (c.eval h) (fun i => ((g i).1.eval h, (g i).2.eval h)) r := by
  induction n generalizing c with
  | zero => rfl
  | succ n ih =>
    rw [zerocheckRounds_succ, zerocheckRounds_succ]
    exact (ih (fun i => x i.succ) (fun i => g i.succ) (fun i => r i.succ) _).trans (by rw [eval_zerocheckRound])

omit [CharP F 2] in
theorem eval_rowDot (u : Fin 64 → F) (v : Fin 64 → Affine F k) (h : Fin k → F) :
    (rowDot u v).eval h = rowDot u fun s => (v s).eval h := eval_dot _ _ h

omit [CharP F 2] in
theorem eval_skipRound (vanishing other : Fin 64 → F) (ab c : Fin 64 → Affine F k) (h : Fin k → F) :
    (skipRound rowDot vanishing other ab c).eval h =
      skipRound rowDot vanishing other (fun s => (ab s).eval h) (fun s => (c s).eval h) := by
  simp only [skipRound, eval_add, eval_rowDot]

omit [CharP F 2] in
/-- **The zerocheck's check behind the pads.** Run on the forms in the pads, its evaluations and its product's three
    numbers, at the pads, are those of the same check run on the numbers they stand for. The division by 1 + x is by a
    coin, so the claim stays affine in the pads; the product a·b is not, and stays a `Product` for the inner proof. -/
theorem masked_checkZerocheck (skip : SkipDomain F) (pinned : Fin 7 → F) (S : Constraints)
    (m : ZerocheckResponse (Affine F k) S) (c : ZerocheckCoins F S) (h : Fin k → F) :
    let r := checkZerocheck skip pinned S m c
    let r' := checkZerocheck skip pinned S ⟨fun s => (m.rowAB s).eval h, fun s => (m.rowC s).eval h,
      fun i => ((m.rounds i).1.eval h, (m.rounds i).2.eval h), m.a.eval h, m.b.eval h⟩ c
    r.1.z = r'.1.z ∧ r.1.ρ = r'.1.ρ ∧ r.1.outer = r'.1.outer ∧ r.1.a.eval h = r'.1.a ∧ r.1.b.eval h = r'.1.b ∧
      r.1.c.eval h = r'.1.c ∧ r.2.claim.eval h = r'.2.claim ∧ r.2.a.eval h = r'.2.a ∧ r.2.b.eval h = r'.2.b :=
  ⟨rfl, rfl, rfl, rfl, rfl, eval_rowDot _ _ h,
    (eval_zerocheckRounds _ _ _ _ h).trans (congrArg (fun v => zerocheckRounds _ v _ _) (eval_skipRound _ _ _ _ h)),
    rfl, rfl⟩

end masked

end Constructions.FlockTyped
