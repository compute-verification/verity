import Proofs.Constructions.FlockTyped.ZerocheckPhase
import Batteries.Data.Nat.Lemmas
import Mathlib.Algebra.Field.ZMod

/-! The order in which the zerocheck's rounds bind address bits, at any field of characteristic 2. `checkZerocheck`
returns points for rounds that bind the top bit first; `checkZerocheckLow` is the same check with the points in the order
of its coins, for rounds that bind bit 6 first. The honest prover of that order satisfies it (`zerocheck_low_correct`).
The two are apart: no messages and coins give `checkZerocheck` the other's outer point (`no_relabelling`), and on an
honest run of the low order the lincheck that reads `checkZerocheck`'s point fails (`top_order_rejects`). -/
set_option autoImplicit false
namespace Constructions.FlockTyped
open Finset

/-! ## The relabelling -/

section relabel
variable {E A : Type} {S : Constraints}

/-- **The relabelling**: coordinate i of both points, which is address bit 6 + i, becomes coordinate m - 7 - i. -/
def Evaluations.reversed (e : Evaluations E A S) : Evaluations E A S :=
  { e with ρ := fun i => e.ρ i.rev, outer := fun i => e.outer i.rev }

theorem Evaluations.reversed_reversed (e : Evaluations E A S) : e.reversed.reversed = e := by
  simp [Evaluations.reversed]

/-- **The zerocheck's check, bit 6 bound first**: `checkZerocheck` with its points relabelled. -/
def checkZerocheckLow [Add E] [Mul E] [OfNat E 0] [OfNat E 1] [Inv E] (skip : SkipDomain E) (pinned : Fin 7 → E)
    [Sent E A] (S : Constraints) (m : ZerocheckResponse A S) (c : ZerocheckCoins E S) : Evaluations E A S × Product A :=
  let r := checkZerocheck skip pinned S m c
  (r.1.reversed, r.2)

/-- Its points are the round coins and the outer point, in order. -/
theorem checkZerocheckLow_points [Add E] [Mul E] [OfNat E 0] [OfNat E 1] [Inv E] (skip : SkipDomain E)
    (pinned : Fin 7 → E) [Sent E A] (m : ZerocheckResponse A S) (c : ZerocheckCoins E S) :
    (checkZerocheckLow skip pinned S m c).1.ρ = c.ρ ∧
      (checkZerocheckLow skip pinned S m c).1.outer = outerPoint pinned c.outer := by
  simp [checkZerocheckLow, checkZerocheck, Evaluations.reversed]

/-- **No relabelling of messages and coins gives one check the other's claims.** Whatever `checkZerocheck` is given,
    its outer point ends in the first fixed coordinate; in the low order it ends in the last drawn coin. -/
theorem no_relabelling [Add E] [Mul E] [OfNat E 0] [OfNat E 1] [Inv E] (skip : SkipDomain E) (pinned : Fin 7 → E)
    [Sent E A] (hm : 14 ≤ S.m) (m : ZerocheckResponse A S) (c : ZerocheckCoins E S)
    (last : c.outer ⟨S.m - 14, by omega⟩ ≠ pinned 0) (m' : ZerocheckResponse A S) (c' : ZerocheckCoins E S) :
    (checkZerocheck skip pinned S m' c').1.outer ≠ (checkZerocheckLow skip pinned S m c).1.outer := by
  intro h
  have top := congrFun h ⟨S.m - 7, by omega⟩
  rw [(checkZerocheckLow_points skip pinned m c).2] at top
  have zero : (⟨S.m - 7, by omega⟩ : Fin (S.m - 6)).rev = ⟨0, by omega⟩ := Fin.ext (by simp [Fin.val_rev]; omega)
  simp only [checkZerocheck, zero, outerPoint, show ¬ S.m - 7 < 7 by omega, ↓reduceDIte,
    show S.m - 7 - 7 = S.m - 14 by omega, show 0 < 7 by omega] at top
  exact last top.symm

end relabel

/-! ## The relabelling on the table's addresses -/

/-- The low n bits of j, reversed. -/
def flipBits (n j : ℕ) : ℕ := Nat.ofBits fun i : Fin n => j.testBit i.rev

/-- The table's address with bits 6 to n + 5 reversed. -/
def flipAddress (n a : ℕ) : ℕ := a % 64 + 64 * flipBits n (a / 64)

theorem flipBits_lt (n j : ℕ) : flipBits n j < 2 ^ n := Nat.ofBits_lt_two_pow _

theorem flipBits_bit {n : ℕ} (j : ℕ) (i : Fin n) : (flipBits n j).testBit i = j.testBit i.rev :=
  Nat.testBit_ofBits_lt _ _ i.isLt

theorem flipBits_flipBits {n j : ℕ} (hj : j < 2 ^ n) : flipBits n (flipBits n j) = j := by
  refine Nat.eq_of_testBit_eq fun i => ?_
  by_cases hi : i < n
  · exact (flipBits_bit _ ⟨i, hi⟩).trans ((flipBits_bit _ _).trans (by rw [Fin.rev_rev]))
  · have wide : 2 ^ n ≤ 2 ^ i := Nat.pow_le_pow_right (by decide) (by omega)
    rw [Nat.testBit_lt_two_pow ((flipBits_lt _ _).trans_le wide), Nat.testBit_lt_two_pow (hj.trans_le wide)]

theorem flipAddress_at (n j : ℕ) (s : Fin 64) : flipAddress n (s.val + 64 * j) = s.val + 64 * flipBits n j := by
  have hs := s.isLt
  rw [flipAddress, show (s.val + 64 * j) % 64 = s.val by omega, show (s.val + 64 * j) / 64 = j by omega]

variable {F : Type} [Field F]

theorem eqAt_flip {n : ℕ} (p : Fin n → F) (j : ℕ) : eqAt (fun i => p i.rev) (flipBits n j) = eqAt p j := by
  rw [eqAt_prod, eqAt_prod]
  simp only [flipBits_bit]
  exact Fintype.prod_equiv Fin.revPerm _ _ fun i => rfl

/-- **The two orders have the same equality weights**: the top-first weight at j is the lowest-first weight at j's bits
    reversed. So the 2^n weights of a point are independent in one order exactly when they are in the other. -/
theorem eqTable_flip {n : ℕ} (x : Fin n → F) {j : ℕ} (hj : j < 2 ^ n) : eqTable n x j = eqAt x (flipBits n j) := by
  rw [eqTable_eq n x j hj, ← eqAt_flip (fun i => x i.rev) j]
  simp only [Fin.rev_rev]

theorem sum_flip (n : ℕ) (f : ℕ → F) : ∑ j ∈ range (2 ^ n), f (flipBits n j) = ∑ j ∈ range (2 ^ n), f j :=
  Finset.sum_nbij' (flipBits n) (flipBits n) (fun _ _ => Finset.mem_range.mpr (flipBits_lt _ _))
    (fun _ _ => Finset.mem_range.mpr (flipBits_lt _ _)) (fun _ h => flipBits_flipBits (Finset.mem_range.mp h))
    (fun _ h => flipBits_flipBits (Finset.mem_range.mp h)) fun _ _ => rfl

/-- **What a reversed point denotes**: the extension of the table with address bits 6 to m - 1 reversed. -/
theorem extension_reversed (S : Constraints) (w : Fin 64 → F) (p : Fin (S.m - 6) → F) (x : ℕ → Bool) :
    extension (m := S.m) w (fun i => p i.rev) x = extension (m := S.m) w p fun a => x (flipAddress (S.m - 6) a) := by
  rw [extension_skip, extension_skip, ← sum_flip]
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [eqAt_flip]
  simp only [ones, flipAddress_at]

/-! ## The honest prover of the low order -/

/-- A folded table's last entry is the extension of the bits at the round coins reversed. -/
theorem fold_extension (S : Constraints) (w : Fin 64 → F) (ρ : Fin (S.m - 6) → F) (x : ℕ → Bool) :
    fold 1 (S.m - 6) ρ (fun j => dot w fun s => ones x (s + 64 * j)) 0 =
      extension (m := S.m) w (fun i => ρ i.rev) x := by
  simp only [extension_skip, fold_one, dot_fin, add_zero]

/-- The c row at `other`'s weights is the extension at the outer point reversed. -/
theorem row_extension (S : Constraints) (lagrange : F → Fin 64 → F) (nodes : Fin 64 → F) (z : F)
    (vanishing other : Fin 64 → F) (facts : SkipFacts lagrange nodes z vanishing other) (p : Fin (S.m - 6) → F)
    (x : ℕ → Bool) :
    rowDot other (fun i => sum (2 ^ (S.m - 6)) fun j => eqTable (S.m - 6) p j *
        dot (lagrange (nodes i)) fun s => ones x (s + 64 * j)) =
      extension (m := S.m) (lagrange z) (fun i => p i.rev) x := by
  simp only [extension_skip, rowDot_eq, sum_eq, dot_fin, Finset.mul_sum]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun j hj => ?_
  rw [Finset.sum_comm, eqTable_eq _ _ _ (Finset.mem_range.mp hj)]
  refine Finset.sum_congr rfl fun s _ => ?_
  rw [← facts.other_reads s, Finset.sum_mul, Finset.mul_sum]
  exact Finset.sum_congr rfl fun i _ => by ring

/-- **The honest zerocheck, bit 6 bound first**: the top-first computation on the tables with address bits 6 to m - 1
    reversed, its points the outer point and the round coins in order. -/
def zerocheckLow (lagrange : F → Fin 64 → F) (skip : SkipDomain F) (pinned : Fin 7 → F) (S : Constraints) (z : Table S)
    (c : ZerocheckCoins F S) : Evaluations F F S × ZerocheckResponse F S :=
  let x := outerPoint pinned c.outer
  let low (y : ℕ → Bool) : ℕ → F := ones fun a => y (flipAddress (S.m - 6) a)
  let t := zerocheckTables lagrange skip.nodes x c.z c.ρ (low (bit (S := S) fun o => apply S.A (z o)))
    (low (bit (S := S) fun o => apply S.B (z o))) (low (bit z))
  (⟨c.z, c.ρ, x, t.1.1, t.1.2, rowDot (skip.other c.z) t.2.1.2⟩, ⟨t.2.1.1, t.2.1.2, t.2.2.1, t.1.1, t.1.2⟩)

/-- **The law of the low order**, `ZerocheckCorrect`'s statement for `zerocheckLow` and `checkZerocheckLow`. -/
theorem zerocheck_low_correct [CharP F 2] (lagrange : F → Fin 64 → F) (skip : SkipDomain F) (pinned : Fin 7 → F)
    (facts : ∀ z, SkipFacts lagrange skip.nodes z (skip.vanishing z) (skip.other z)) (fixed : ∀ i, pinned i ≠ 1)
    (S : Constraints) (z : Table S) (c : ZerocheckCoins F S) (hz : Satisfies S z) (hc : ∀ i, c.outer i ≠ 1) :
    let r := zerocheckLow lagrange skip pinned S z c
    (checkZerocheckLow skip pinned S r.2 c).1 = r.1 ∧ (checkZerocheckLow skip pinned S r.2 c).2.Holds ∧
      r.1.Holds lagrange z := by
  have flipped : ∀ i < 64 * 2 ^ (S.m - 6), flipAddress (S.m - 6) i < 64 * 2 ^ (S.m - 6) := fun i _ => by
    have := flipBits_lt (S.m - 6) (i / 64)
    unfold flipAddress
    omega
  have key := zerocheck_correct pinned (skip.vanishing c.z) (skip.other c.z) c.outer lagrange skip.nodes c.z c.ρ
    (ones fun a => bit (S := S) (fun o => apply S.A (z o)) (flipAddress (S.m - 6) a))
    (ones fun a => bit (S := S) (fun o => apply S.B (z o)) (flipAddress (S.m - 6) a))
    (ones fun a => bit z (flipAddress (S.m - 6) a)) (facts c.z) (fun i hi => ones_holds S z hz _ (flipped i hi))
    (outerPoint_ne_one pinned c.outer fixed hc)
  simp only [zerocheckCheck] at key
  have back : ∀ (w : Fin 64 → F) (p : Fin (S.m - 6) → F) (y : ℕ → Bool),
      extension (m := S.m) w (fun i => p i.rev) (fun a => y (flipAddress (S.m - 6) a)) = extension (m := S.m) w p y :=
    fun w p y => by
      rw [← extension_reversed S w (fun i => p i.rev) y]
      simp only [Fin.rev_rev]
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · simp [checkZerocheckLow, checkZerocheck, Evaluations.reversed, zerocheckLow]
  · simp only [checkZerocheckLow, checkZerocheck, zerocheckLow, Product.Holds]
    convert congrArg Prod.fst key using 3
    funext u v
    exact rowDot_eq u v
  · exact ((fold_extension S _ _ _).trans (back _ _ _)).symm
  · exact ((fold_extension S _ _ _).trans (back _ _ _)).symm
  · exact ((row_extension S lagrange skip.nodes c.z _ _ (facts c.z) _ _).trans (back _ _ _)).symm

/-! ## A run the top order rejects -/

/-- 2^b blocks of 128 bits, A and B the identity and bit 0 pinned, so that a table is satisfying when bit 0 of every
    block is one. -/
def identityConstraints (b : ℕ) : Constraints where
  kLog := 7
  blocksLog := b
  six := by decide
  A i j := decide (i = j)
  B i j := decide (i = j)
  pin := 0
  regions := []

/-- The table with bit 0 of every block set, and no other. -/
def firstBits (b : ℕ) : Table (identityConstraints b) := fun _ i => decide (i.val = 0)

theorem firstBits_satisfies (b : ℕ) : Satisfies (identityConstraints b) (firstBits b) := by
  have same : ∀ x : Fin (2 ^ 7) → Bool, apply (fun i j => decide (i = j)) x = x := by
    intro x
    funext i
    have h := apply_eq (F := ZMod 2) (fun i j => decide (i = j)) x i
    simp only [decide_eq_true_eq, ite_mul, one_mul, zero_mul, Finset.sum_ite_eq, Finset.mem_univ, ↓reduceIte] at h
    cases h₁ : apply (fun i j => decide (i = j)) x i <;> cases h₂ : x i <;> simp [h₁, h₂] at h ⊢
  refine ⟨fun o i => ?_, fun _ => rfl, fun _ h => absurd h List.not_mem_nil⟩
  exact (congrArg (fun y : Fin (2 ^ 7) → Bool => y i && y i) (same (firstBits b o))).trans (Bool.and_self _)

variable [CharP F 2]

/-- The witness's columns: one at bit 0 of the block, zero elsewhere. -/
theorem firstBits_witness (b : ℕ) (ρ : Fin ((identityConstraints b).m - 6) → F) {c : ℕ} (hc : c < 2 ^ 7) :
    lincheckWitness (identityConstraints b) ρ (firstBits b) c = if c = 0 then 1 else 0 := by
  refine (witness_at (identityConstraints b) ρ (firstBits b) ⟨c, hc⟩).trans ?_
  by_cases h : c = 0
  · simp only [firstBits, h, decide_true, ↓reduceIte, one_mul]
    exact (Fin.sum_univ_eq_sum_range (fun o => eqAt ((identityConstraints b).outer ρ) o) (2 ^ b)).trans (eqAt_sum b _)
  · simp [firstBits, h]

omit [CharP F 2] in
/-- The circuit's table for the identity: (α + 1)·L(c mod 64)·eq(ρ₀, bit 6 of c), plus β at bit 0. -/
theorem identity_circuit (b : ℕ) (lagrange : F → Fin 64 → F) (z : F) (ρ : Fin ((identityConstraints b).m - 6) → F)
    (α β : F) (c : Fin (2 ^ 7)) :
    lincheckCircuit lagrange (identityConstraints b) z ρ α β c =
      lagrange z ⟨c.val % 64, Nat.mod_lt _ (by decide)⟩ * eqAt ((identityConstraints b).inner ρ) (c.val / 64) * (α + 1) +
        if c.val = 0 then β else 0 := by
  refine (circuit_at lagrange (identityConstraints b) z ρ α β c).trans ?_
  have entry : ∀ i : Fin (2 ^ 7), ((if (identityConstraints b).A i c then (1 : F) else 0) * α +
      if (identityConstraints b).B i c then 1 else 0) = if i = c then α + 1 else 0 := fun i => by
    by_cases h : i = c <;> simp [identityConstraints, h]
  have pin : (if c.val = 0 then β else 0) = if c = (0 : Fin (2 ^ 7)) then β else 0 := by
    by_cases h : c = (0 : Fin (2 ^ 7))
    · subst h; rfl
    · rw [ite_eq_right h, ite_eq_right (show ¬ c.val = 0 from fun e => h (Fin.ext e))]
  refine congrArg₂ (· + ·) ?_ pin.symm
  refine (Finset.sum_congr rfl fun i _ => congrArg _ (entry i)).trans ?_
  simp only [mul_ite, mul_zero]
  exact (Finset.sum_ite_eq' Finset.univ c _).trans (ite_eq_left (Finset.mem_univ c))

/-- The row's equation for the identity's blocks reads the circuit's table at bits 0 and 64 alone. -/
theorem firstBits_row (b : ℕ) (lagrange : F → Fin 64 → F) (z : F) (ρ ρ' : Fin ((identityConstraints b).m - 6) → F)
    (α β : F) (r : Fin 1 → F) :
    dot (fun s : Fin 64 => fold 64 1 r (lincheckWitness (identityConstraints b) ρ (firstBits b)) s.val)
        (fold 64 1 r (lincheckCircuit lagrange (identityConstraints b) z ρ' α β)) =
      (1 + r 0) * (lagrange z 0 * (α + 1) * (1 + ρ' (0 : Fin (b + 1))) + β + β * r 0 + lagrange z 0 * (α + 1) * r 0) := by
  have two : (2 : F) = 0 := CharP.cast_eq_zero F 2
  have row : ∀ s : Fin 64, fold 64 1 r (lincheckWitness (identityConstraints b) ρ (firstBits b)) s.val =
      if s = 0 then 1 + r 0 else 0 := by
    intro s
    have hs := s.isLt
    change lincheckWitness (identityConstraints b) ρ (firstBits b) s.val + r 0 *
      (lincheckWitness (identityConstraints b) ρ (firstBits b) (s.val + 64) +
        lincheckWitness (identityConstraints b) ρ (firstBits b) s.val) = _
    rw [firstBits_witness b ρ (by omega), firstBits_witness b ρ (by omega), ite_eq_right (show ¬ s.val + 64 = 0 by omega)]
    by_cases h : s = 0
    · subst h; simp
    · rw [ite_eq_right (show ¬ s.val = 0 from fun e => h (Fin.ext e)), ite_eq_right h]; simp
  have at0 : eqAt ((identityConstraints b).inner ρ') 0 = 1 + ρ' (0 : Fin (b + 1)) := by
    rw [eqAt_prod]
    exact (Fin.prod_univ_one (M := F) _).trans (by simp; rfl)
  have at1 : eqAt ((identityConstraints b).inner ρ') 1 = ρ' (0 : Fin (b + 1)) := by
    rw [eqAt_prod]
    exact (Fin.prod_univ_one (M := F) _).trans (by simp; rfl)
  have c0 : lincheckCircuit lagrange (identityConstraints b) z ρ' α β 0 =
      lagrange z 0 * (1 + ρ' (0 : Fin (b + 1))) * (α + 1) + β :=
    (identity_circuit b lagrange z ρ' α β 0).trans
      (congrArg₂ (· + ·) (congrArg (fun y => lagrange z 0 * y * (α + 1)) at0) (ite_eq_left rfl))
  have c1 : lincheckCircuit lagrange (identityConstraints b) z ρ' α β 64 =
      lagrange z 0 * ρ' (0 : Fin (b + 1)) * (α + 1) :=
    ((identity_circuit b lagrange z ρ' α β 64).trans
      (congrArg₂ (· + ·) (congrArg (fun y => lagrange z 0 * y * (α + 1)) at1) (ite_eq_right (by decide)))).trans
        (add_zero _)
  rw [dot_fin]
  simp only [row, ite_mul, zero_mul, Finset.sum_ite_eq', Finset.mem_univ, ↓reduceIte]
  change (1 + r 0) * (lincheckCircuit lagrange (identityConstraints b) z ρ' α β 0 + r 0 *
    (lincheckCircuit lagrange (identityConstraints b) z ρ' α β 64 +
      lincheckCircuit lagrange (identityConstraints b) z ρ' α β 0)) = _
  rw [c0, c1]
  linear_combination ((1 + r 0) * r 0 * lagrange z 0 * (α + 1) * ρ' (0 : Fin (b + 1))) * two

/-- **The top order rejects an honest run of the low order.** On the identity's 2^b blocks of 128 bits, take the honest
    lincheck's response from any evaluations `ev`. The lincheck's check accepts it from `ev`, and from the same
    evaluations with their points reversed it accepts only where (1 + r)·L₀(z)·(α + 1)·(ρ₀ + ρ_last) is 0. -/
theorem top_order_rejects (b : ℕ) (lagrange : F → Fin 64 → F) (ev : Evaluations F F (identityConstraints b))
    (l : LincheckCoins F (identityConstraints b)) (true_ : ev.Holds lagrange (firstBits b)) :
    let q := (lincheck lagrange (identityConstraints b) (firstBits b) ev l).2
    Hold (checkLincheck lagrange (identityConstraints b) ev q l).2 ∧
      (Hold (checkLincheck lagrange (identityConstraints b) ev.reversed q l).2 ↔
        (1 + l.rounds (0 : Fin 1)) * (lagrange ev.z 0 * (l.α + 1) *
          (ev.ρ (0 : Fin (b + 1)) + ev.ρ (Fin.last b))) = 0) := by
  intro q
  have two : (2 : F) = 0 := CharP.cast_eq_zero F 2
  have accepted : Hold (checkLincheck lagrange (identityConstraints b) ev q l).2 :=
    (lincheck_phase_correct lagrange (identityConstraints b) (firstBits b) ev l (firstBits_satisfies b) true_).2.1
  refine ⟨accepted, ?_⟩
  have low := accepted _ (List.mem_singleton.mpr rfl)
  have rowAt := fun ρ' => firstBits_row b lagrange ev.z ev.ρ ρ' l.α l.β l.rounds
  have last : ev.reversed.ρ (0 : Fin (b + 1)) = ev.ρ (Fin.last b) := congrArg ev.ρ (Fin.rev_zero b)
  have left := (rowAt ev.ρ).symm.trans low
  have right := rowAt ev.reversed.ρ
  rw [last] at right
  constructor
  · intro h
    have top := right.symm.trans (h _ (List.mem_singleton.mpr rfl))
    have both := left.trans top.symm
    linear_combination both + ((1 + l.rounds (0 : Fin 1)) * lagrange ev.z 0 * (l.α + 1) * ev.ρ (Fin.last b)) * two
  · intro h e he
    obtain rfl := List.mem_singleton.mp he
    refine right.trans (Eq.trans ?_ left)
    linear_combination -h + ((1 + l.rounds (0 : Fin 1)) * lagrange ev.z 0 * (l.α + 1) * ev.ρ (Fin.last b)) * two

end Constructions.FlockTyped
