module

public import Proofs.Constructions.FlockTyped.ZerocheckLaw
public import Proofs.Constructions.FlockTyped.LincheckPhase
public import Proofs.Constructions.FlockTyped.MaskedLaw
public import Mathlib.Algebra.Field.ZMod

/-! The zerocheck phase's law, at a field of characteristic 2: the check of the phase's own response returns its
evaluations, its product holds, and the evaluations are true of a table that satisfies its constraints, on the
verifier's coins whose drawn outer coordinates are not 1; and behind the pads the same check reads as in the clear. -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Finset

variable {F : Type} [Field F]

/-- Folded at n coins, the lowest bit first, a table's entry i is its entries u + 2^n·i weighted at the coins. -/
theorem foldLow_eq {R : Type} [CommRing R] : ∀ (n : ℕ) (r : Fin n → R) (v : ℕ → R) (i : ℕ),
    foldLow n r v i = ∑ u ∈ range (2 ^ n), eqAt r u * v (u + 2 ^ n * i)
  | 0, r, v, i => by simp [foldLow, foldRounds, eqAt_prod]
  | n + 1, r, v, i => by
    change foldLow n _ (halveLow (r 0) v) i = _
    rw [foldLow_eq n, pow_succ', sum_pairs]
    refine Finset.sum_congr rfl fun u _ => ?_
    rw [(eqAt_low r u).1, (eqAt_low r u).2, halveLow, show 2 * (u + 2 ^ n * i) = 2 * u + 2 * 2 ^ n * i by ring,
      show 2 * u + 2 * 2 ^ n * i + 1 = 2 * u + 1 + 2 * 2 ^ n * i by ring]
    ring

theorem Constraints.cells (S : Constraints) : 2 ^ S.m = 2 ^ (S.m - 6) * 64 := by
  rw [show (64 : ℕ) = 2 ^ 6 from rfl, ← pow_add,
    Nat.sub_add_cancel (by have := S.six; unfold Constraints.m; omega)]

/-- A claim's extension, over the addresses s + 64·j. -/
theorem extension_skip (S : Constraints) (w : Fin 64 → F) (p : Fin (S.m - 6) → F) (x : ℕ → Bool) :
    extension (m := S.m) w p x =
      ∑ j ∈ range (2 ^ (S.m - 6)), eqAt p j * ∑ s : Fin 64, w s * ones x (s.val + 64 * j) := by
  rw [extension_sum, S.cells, sum_range_mul]
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [Finset.mul_sum, ← Fin.sum_univ_eq_sum_range]
  refine Finset.sum_congr rfl fun s _ => ?_
  have hs := s.isLt
  have div : (j * 64 + s.val) / 64 = j := by omega
  have at64 : (⟨(j * 64 + s.val) % 64, Nat.mod_lt _ (by decide)⟩ : Fin 64) = s := Fin.ext (by simp)
  simp only [at64, div, ones, show s.val + 64 * j = j * 64 + s.val by ring]
  split <;> ring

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

/-! ## The tables' extensions, a byte at a time -/

theorem byteOf_testBit (x : ℕ → Bool) (b : ℕ) (k : Fin 8) : (byteOf x b).val.testBit k.val = x (8 * b + k.val) := by
  have bits : ∀ (y : Fin 8 → Bool) (k : Fin 8),
      (Fin.ofNat 256 (Fin.foldl 8 (fun acc k => acc + if y k then 2 ^ k.val else 0) 0)).val.testBit k.val = y k := by
    decide +kernel
  exact bits (fun k => x (8 * b + k.val)) k

/-- **The bytes' sum is the bits'**, at the weights the tables were built from. -/
theorem skipSum_eq (w : Fin 64 → F) (x : ℕ → Bool) (j : ℕ) :
    skipSum (skipTable (Vector.ofFn w)) (byteOf x) j = dot w fun s => ones x (s + 64 * j) := by
  have table : ∀ k : Fin 8, (skipTable (Vector.ofFn w))[256 * k.val + (byteOf x (8 * j + k.val)).val] =
      ∑ i : Fin 8, w ⟨8 * k.val + i.val, by omega⟩ * ones x (8 * k.val + i.val + 64 * j) := fun k => by
    have hb := (byteOf x (8 * j + k.val)).isLt
    simp only [skipTable, Vector.getElem_ofFn, show (256 * k.val + (byteOf x (8 * j + k.val)).val) % 256 =
      (byteOf x (8 * j + k.val)).val by omega, show (256 * k.val + (byteOf x (8 * j + k.val)).val) / 256 = k.val by omega,
      byteOf_testBit, Fin.foldl_eq_finRange_foldl]
    have step : ∀ (acc : F) (i : Fin 8), (if x (8 * (8 * j + k.val) + i.val) then acc + w ⟨8 * k.val + i.val, by omega⟩ else acc) =
        acc + w ⟨8 * k.val + i.val, by omega⟩ * ones x (8 * k.val + i.val + 64 * j) := fun acc i => by
      rw [ones, show 8 * k.val + i.val + 64 * j = 8 * (8 * j + k.val) + i.val by ring]
      split <;> simp
    simp only [step]
    rw [finRange_foldl, zero_add]
  simp only [skipSum, table, Fin.foldl_eq_finRange_foldl]
  rw [finRange_foldl, zero_add, dot_fin, ← Fintype.sum_prod_type', ← Equiv.sum_comp (finProdFinEquiv (m := 8) (n := 8))]
  refine Finset.sum_congr rfl fun p _ => ?_
  have at_ : (finProdFinEquiv (m := 8) (n := 8) p) = ⟨8 * p.1.val + p.2.val, by omega⟩ := Fin.ext (Nat.add_comm _ _)
  rw [at_]

/-- Over a field of characteristic two, a row's parity and its matrix's product are one sum. -/
theorem rowParity_sum {K : Type} [Field K] [CharP K 2] {k : ℕ} (rows : Fin (2 ^ k) → List (Fin (2 ^ k)))
    (x : Fin (2 ^ k) → Bool) (i : Fin (2 ^ k)) : (if rowParity (rows i) x then (1 : K) else 0) =
      if apply (fun i j => rowBit (rows i) j) x i then 1 else 0 := by
  have two : (1 : K) + 1 = 0 := CharTwo.add_self_eq_zero 1
  have go : ∀ (row : List (Fin (2 ^ k))) (acc : Bool), (if row.foldl (fun acc j => acc ^^ x j) acc then (1 : K) else 0) =
      (if acc then 1 else 0) + (row.map fun j => if x j then (1 : K) else 0).sum := by
    intro row
    induction row with
    | nil => simp
    | cons j row ih =>
      intro acc
      rw [List.foldl_cons, ih, List.map_cons, List.sum_cons, ← add_assoc]
      congr 1
      cases acc <;> cases x j <;> simp [two]
  rw [rowParity, go, apply_eq]
  simp only [rowBit_sum, Bool.false_eq_true, ↓reduceIte, zero_add]
  generalize rows i = row
  induction row with
  | nil => simp
  | cons c row ih =>
    simp only [List.map_cons, List.sum_cons, ih, add_mul, Finset.sum_add_distrib, ite_mul, one_mul, zero_mul,
      Finset.sum_ite_eq, Finset.mem_univ, ↓reduceIte]

/-- The parity of a row's bits is its matrix's product. -/
theorem rowParity_eq {k : ℕ} (rows : Fin (2 ^ k) → List (Fin (2 ^ k))) (x : Fin (2 ^ k) → Bool) (i : Fin (2 ^ k)) :
    rowParity (rows i) x = apply (fun i j => rowBit (rows i) j) x i := by
  have sums := rowParity_sum (K := ZMod 2) rows x i
  revert sums
  cases rowParity (rows i) x <;> cases apply (fun i j => rowBit (rows i) j) x i <;> simp

/-- A table's bits in order, tabulated, are the table. -/
theorem memo_bit {S : Constraints} (z : Table S) (n : ℕ) : (memo n (bit z)).fin2 = z := by
  rw [memo_fin2]
  funext o j
  rw [Nat.mul_comm]
  exact bit_at S z o.isLt j.isLt

theorem productBytes_fn (S : Constraints) (rows : Fin (2 ^ S.kLog) → List (Fin (2 ^ S.kLog))) (z : Table S) (n : ℕ) :
    (productBytes S rows (memo n (bit z))).fn = byteOf (bit (S := S) fun o => apply (fun i j => rowBit (rows i) j) (z o)) := by
  simp only [productBytes, memo_fn, memo_bit, Fin.getElem_fin, Vector.getElem_ofFn, rowParity_eq]

/-- **The zerocheck phase is `zerocheckTables`** on the tables A·z, B·z and z as numbers. -/
theorem zerocheck_eq (lagrange : F → Fin 64 → F) (skip : SkipDomain F) (pinned : Fin 7 → F) (S : Constraints)
    (z : Table S) (c : ZerocheckCoins F S) : zerocheck lagrange skip pinned S z c =
      let x := outerPoint pinned c.outer
      let t := zerocheckTables lagrange skip.nodes x c.z c.ρ (ones (bit (S := S) fun o => apply S.A (z o)))
        (ones (bit (S := S) fun o => apply S.B (z o))) (ones (bit z))
      (⟨c.z, c.ρ, x, t.1.1, t.1.2, rowDot (skip.other c.z) t.2.1.2⟩, ⟨t.2.1.1, t.2.1.2, t.2.2.1, t.1.1, t.1.2⟩) := by
  unfold zerocheck
  dsimp only
  rw [zerocheckTables]
  rw [zerocheckFrom_eq _ (fun y j => dot (lagrange y) fun s => ones (bit (S := S) fun o => apply S.A (z o)) (s + 64 * j))
    (fun y j => dot (lagrange y) fun s => ones (bit (S := S) fun o => apply S.B (z o)) (s + 64 * j))
    (fun y j => dot (lagrange y) fun s => ones (bit z) (s + 64 * j))
    (fun y => ?_) (fun y => ?_) (fun y => ?_)]
  all_goals
    rw [memo_fn]
    funext j
    first
    | rw [productBytes_fn, skipSum_eq]; rfl
    | rw [memo_fn, memo_fn, skipSum_eq]

/-! ## The zerocheck's check behind the pads -/

section masked
variable {k n : ℕ}

theorem eval_zerocheckRounds (x : Fin n → F) (g : Fin n → Affine F k × Affine F k) (r : Fin n → F) (c : Affine F k)
    (h : Fin k → F) :
    (zerocheckRounds x c g r).eval h = zerocheckRounds x (c.eval h) (fun i => ((g i).1.eval h, (g i).2.eval h)) r :=
  eval_foldl h _ (fun c i => zerocheckRound (x i) c ((g i).1.eval h, (g i).2.eval h) (r i))
    (fun c i => eval_zerocheckRound (x i) c (g i) (r i) h) c

theorem eval_rowDot (u : Fin 64 → F) (v : Fin 64 → Affine F k) (h : Fin k → F) :
    (rowDot u v).eval h = rowDot u fun s => (v s).eval h := eval_dot _ _ h

theorem eval_skipRound (vanishing other : Fin 64 → F) (ab c : Fin 64 → Affine F k) (h : Fin k → F) :
    (skipRound rowDot vanishing other ab c).eval h =
      skipRound rowDot vanishing other (fun s => (ab s).eval h) (fun s => (c s).eval h) := by
  simp only [skipRound, eval_add, eval_rowDot]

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

/-! ## The law -/

variable [CharP F 2]

/-- **The zerocheck phase's law**: on the skip domain's facts at every coin z and fixed coordinates that are not 1,
    the check of the phase's own response returns its evaluations, its product holds, and the evaluations are true of
    a table that satisfies its constraints, wherever no drawn outer coordinate is 1. -/
theorem zerocheck_phase_correct (lagrange : F → Fin 64 → F) (skip : SkipDomain F) (pinned : Fin 7 → F)
    (facts : ∀ z, SkipFacts lagrange skip.nodes z (skip.vanishing z) (skip.other z)) (fixed : ∀ i, pinned i ≠ 1) :
    ZerocheckCorrect lagrange skip pinned := by
  intro S z c hz hc
  rw [zerocheck_eq]
  refine ⟨rfl, zerocheck_correct lagrange skip pinned S c _ _ _ (facts c.z) (ones_holds S z hz)
    (outerPoint_ne_one pinned c.outer fixed hc), ?_, ?_, ?_⟩
  · simp only [zerocheckTables, extension_skip, foldLow_eq, dot_fin, mul_zero, add_zero]
  · simp only [zerocheckTables, extension_skip, foldLow_eq, dot_fin, mul_zero, add_zero]
  · simp only [Evaluations.cClaim, Claim.Holds, zerocheckTables, extension_skip, rowDot_eq, sum_eq, dot_fin]
    simp only [Finset.mul_sum]
    symm
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun s _ => ?_
    rw [← (facts c.z).other_reads s, Finset.sum_mul, Finset.mul_sum]
    exact Finset.sum_congr rfl fun i _ => by ring

end Constructions.FlockTyped
