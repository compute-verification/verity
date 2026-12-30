import Proofs.Constructions.FlockTyped.LincheckPhase

/-! The ring switch's law, at a field of characteristic 2 whose 128 bits add as bits: the check of the phase's own
response returns its batched claim, each claim's equation holds where the claim is true, and the batched claim is true
of the table. -/
set_option autoImplicit false
namespace Constructions.FlockTyped
open Finset

variable {F : Type} [Field F]

/-- The facts of `Packing`: bits add as bits, packing and reading the bits are inverse. -/
structure PackingFacts (p : Packing F) : Prop where
  bit_add : ∀ a b u, p.bit (a + b) u = (p.bit a u ^^ p.bit b u)
  bit_pack : ∀ b u, p.bit (p.pack b) u = b u
  pack_bit : ∀ e, p.pack (p.bit e) = e

/-! ## Folds as sums -/

theorem finRange_foldl {n : ℕ} (g : Fin n → F) (acc : F) :
    (List.finRange n).foldl (fun acc i => acc + g i) acc = acc + ∑ i, g i := by
  rw [foldl_add_eq, Fin.sum_univ_def]

theorem finRange_foldl_ite {n : ℕ} (b : Fin n → Bool) (g : Fin n → F) (acc : F) :
    (List.finRange n).foldl (fun acc i => if b i then acc + g i else acc) acc = acc + ∑ i, if b i then g i else 0 := by
  have : (fun acc i => if b i then acc + g i else acc) = fun acc i => acc + if b i then g i else 0 := by
    funext acc i; split <;> simp
  rw [this, finRange_foldl]

theorem list_range_foldl_ite (N : ℕ) (b : ℕ → Bool) (g : ℕ → F) :
    (List.range N).foldl (fun acc a => if b a then acc + g a else acc) 0 = ∑ a ∈ range N, if b a then g a else 0 := by
  have : (fun acc a => if b a then acc + g a else acc) = fun acc a => acc + if b a then g a else 0 := by
    funext acc a; split <;> simp
  rw [this, foldl_add_eq, zero_add, list_sum_range]

theorem sent_zero : (Sent.zero F : F) = 0 := rfl

theorem pack_eq (p : Packing F) (b : Fin 128 → Bool) : p.pack b = ∑ v, if b v then p.basis v else 0 := by
  rw [Packing.pack, finRange_foldl_ite, zero_add]

/-! ## Bits as elements -/

section bits
variable [CharP F 2] (p : Packing F) (facts : PackingFacts p)
include facts

theorem bit_zero (u : Fin 128) : p.bit 0 u = false := by
  have h := facts.bit_add 0 0 u
  rw [add_zero] at h
  cases e : p.bit 0 u <;> simp_all

/-- Bit u, as an element, is additive. -/
def coordinateHom (u : Fin 128) : F →+ F where
  toFun := p.coordinate u
  map_zero' := by simp [Packing.coordinate, bit_zero p facts]
  map_add' a b := by
    have two : (1 : F) + 1 = 0 := by rw [← two_mul, mul_one]; exact CharP.cast_eq_zero F 2
    simp only [Packing.coordinate, facts.bit_add]
    cases p.bit a u <;> cases p.bit b u <;> simp [two]

theorem coordinate_sum {ι : Type} (s : Finset ι) (g : ι → F) (u : Fin 128) :
    p.coordinate u (∑ i ∈ s, g i) = ∑ i ∈ s, p.coordinate u (g i) :=
  map_sum (coordinateHom p facts u) g s

theorem coordinate_ite (c : Bool) (e : F) (u : Fin 128) :
    p.coordinate u (if c then e else 0) = if c then p.coordinate u e else 0 := by
  cases c
  · exact map_zero (coordinateHom p facts u)
  · rfl

/-- **The transposition**: the slices' column u is Σ_y (bit u of eq(x₁…, y))·f(y), f(y) the packed element y. -/
theorem column_eq {N : ℕ} (f : Fin N → Fin 128 → Bool) (e : Fin N → F) (u : Fin 128) :
    ∑ v, p.coordinate u (∑ y, if f y v then e y else 0) * p.basis v =
      ∑ y, p.coordinate u (e y) * p.pack (f y) := by
  simp only [coordinate_sum p facts, coordinate_ite p facts, pack_eq, Finset.sum_mul, Finset.mul_sum]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun y _ => Finset.sum_congr rfl fun v _ => ?_
  split <;> simp

end bits

/-! ## The equation -/

theorem eqAt_two (k t : ℕ) (ht : t + 1 = k) (q : Fin k → F) (y b : ℕ) (hb : b < 2) :
    eqAt q (2 * y + b) = (if b = 1 then q ⟨0, by omega⟩ else 1 + q ⟨0, by omega⟩) *
      eqAt (fun j : Fin t => q ⟨j.val + 1, by omega⟩) y := by
  subst ht
  rw [eqAt_prod, eqAt_prod, Fin.prod_univ_succ]
  congr 1
  · have : (2 * y + b).testBit 0 = decide (b = 1) := by
      rw [Nat.testBit_zero]; exact decide_eq_decide.mpr (by omega)
    simp only [Fin.val_zero, this]
    split <;> simp_all
  · refine Finset.prod_congr rfl fun j _ => ?_
    have : (2 * y + b).testBit (j.val + 1) = y.testBit j.val := by
      rw [Nat.testBit_succ]; congr 1; omega
    simp only [Fin.val_succ, this]
    rfl

theorem eqAt_none {k : ℕ} (hk : k = 0) (q : Fin k → F) (u : ℕ) : eqAt q u = 1 := by
  rw [eqAt_prod]
  exact Finset.prod_eq_one fun j _ => absurd j.isLt (by omega)

/-- **A claim's value from its slices**: on bits past 2^m false, Σ_v s(v)·w(v) is the extension, s(v) the slice
    Σ_y bit(128·y + v)·eq(x₁…, y). -/
theorem slices_extension (S : Constraints) (cl : Claim F F S) (x : ℕ → Bool) (past : ∀ a, 2 ^ S.m ≤ a → x a = false) :
    ∑ v : Fin 128, (∑ y : Fin (2 ^ (S.m - 7)), if x (128 * y.val + v.val) then eqAt cl.tail y.val else 0) *
      switchWeight cl v = extension (m := S.m) cl.skip cl.point x := by
  have six : 6 ≤ S.m := by have := S.six; unfold Constraints.m; omega
  let G : ℕ → F := fun a => if x a then cl.skip ⟨a % 64, Nat.mod_lt _ (by decide)⟩ * eqAt cl.point (a / 64) else 0
  have ext : extension (m := S.m) cl.skip cl.point x = ∑ a ∈ range (2 ^ S.m), G a := by
    unfold extension
    exact list_range_foldl_ite _ x _
  have room : 2 ^ S.m ≤ 2 ^ (S.m - 7) * 128 := by
    rcases Nat.lt_or_ge S.m 7 with h | h
    · rw [show S.m = 6 by omega]; norm_num
    · rw [show 128 = 2 ^ 7 by rfl, ← pow_add, Nat.sub_add_cancel h]
  have wide : ∑ a ∈ range (2 ^ S.m), G a = ∑ a ∈ range (2 ^ (S.m - 7) * 128), G a := by
    refine Finset.sum_subset (Finset.range_subset_range.mpr room) fun a _ ha => ?_
    simp [G, past a (by simpa using ha)]
  rw [ext, wide, sum_range_mul]
  simp only [Finset.sum_mul]
  rw [Finset.sum_comm, ← Fin.sum_univ_eq_sum_range]
  refine Finset.sum_congr rfl fun y _ => ?_
  rw [← Fin.sum_univ_eq_sum_range]
  refine Finset.sum_congr rfl fun v _ => ?_
  have hv := v.isLt
  have hy := y.isLt
  simp only [G, show y.val * 128 + v.val = 128 * y.val + v.val by ring]
  cases hx : x (128 * y.val + v.val)
  · simp
  have lt : 128 * y.val + v.val < 2 ^ S.m := by
    by_contra h
    rw [past _ (by omega)] at hx
    exact absurd hx (by simp)
  simp only [↓reduceIte, switchWeight]
  have mod : (⟨(128 * y.val + v.val) % 64, Nat.mod_lt _ (by decide)⟩ : Fin 64) = ⟨v.val % 64, Nat.mod_lt _ (by decide)⟩ :=
    Fin.ext (by simp only; omega)
  rw [mod, show (128 * y.val + v.val) / 64 = 2 * y.val + v.val / 64 by omega]
  rcases Nat.lt_or_ge S.m 7 with h | h
  · have m6 : S.m = 6 := by omega
    have low : cl.low = 0 := by unfold Claim.low; rw [dif_neg (by omega)]
    have v64 : v.val < 64 := by
      have : (2 : ℕ) ^ S.m = 64 := by rw [m6]; norm_num
      omega
    rw [eqAt_none (by omega), eqAt_none (by omega), low, if_neg (by omega)]
    ring
  · rw [eqAt_two (S.m - 6) (S.m - 7) (by omega) cl.point y.val (v.val / 64) (by omega)]
    have low : cl.low = cl.point ⟨0, by omega⟩ := by unfold Claim.low; rw [dif_pos (by omega)]
    rw [low]
    have tail : (fun j : Fin (S.m - 7) => cl.point ⟨j.val + 1, by omega⟩) = cl.tail := rfl
    rw [tail]
    ring

/-! ## The law -/

/-- A table's bits past its 2^m addresses are false. -/
theorem bit_past (S : Constraints) (z : Table S) (a : ℕ) (ha : 2 ^ S.m ≤ a) : bit z a = false := by
  unfold bit; rw [dif_neg]; unfold Constraints.m at ha
  rw [Nat.div_lt_iff_lt_mul (Nat.two_pow_pos _), ← pow_add]; omega

/-- The honest slices at a claim's weights are the table's extension at the claim. -/
theorem honest_equation (p : Packing F) (S : Constraints) (z : Table S) (cs : Fin S.claims → Claim F F S)
    (c : RingSwitchCoins F S) (k : Fin S.claims) :
    (switchEquation (cs k) ((ringSwitch p S z cs c).2.slices k)).1 =
      extension (m := S.m) (cs k).skip (cs k).point (bit z) := by
  simp only [switchEquation, ringSwitch]
  rw [sent_zero, zero_add, finRange_foldl, zero_add, ← slices_extension S (cs k) (bit z) (bit_past S z)]
  refine Finset.sum_congr rfl fun v _ => ?_
  rw [finRange_foldl_ite, zero_add]

/-- Bits of an element against weights, as a sum. -/
theorem weigh_eq (p : Packing F) (w : Vector F 128) (e : F) : p.weigh w e = ∑ u : Fin 128, w[u] * p.coordinate u e := by
  have step : ∀ (acc : F) (u : Fin 128), (if p.bit e u then acc + w[u] else acc) = acc + w[u] * p.coordinate u e :=
    fun acc u => by unfold Packing.coordinate; split <;> simp
  simp only [Packing.weigh, step, Fin.foldl_eq_finRange_foldl]
  rw [finRange_foldl, zero_add]

/-- **The basis at y**: Σ_k Σ_u eq(r_k, u)·(bit u of eq(x₁…, y))·γ_k. -/
theorem switchBasis_get (p : Packing F) {A : Type} (S : Constraints) (cs : Fin S.claims → Claim F A S)
    (c : RingSwitchCoins F S) (y : ℕ) (hy : y < 2 ^ (S.m - 7)) : (switchBasis p S cs c)[y] =
      ∑ k, (∑ u : Fin 128, eqAt (c.points k) u.val * p.coordinate u (eqAt (cs k).tail y)) * c.batch k := by
  have go : ∀ (l : List (Fin S.claims)) (table : Vector F (2 ^ (S.m - 7))),
      (l.foldl (fun (table : Vector F (2 ^ (S.m - 7))) k => table.zipWith
        (fun acc e => acc + p.weigh (eqTable (c.points k)) e * c.batch k) (eqTable (cs k).tail)) table)[y] =
        l.foldl (fun acc k => acc + p.weigh (eqTable (c.points k)) (eqAt (cs k).tail y) * c.batch k) table[y] := by
    intro l
    induction l with
    | nil => intro _; rfl
    | cons k l ih => intro table; rw [List.foldl_cons, List.foldl_cons, ih, Vector.getElem_zipWith, eqTable_get]
  simp only [switchBasis, Fin.foldl_eq_finRange_foldl]
  rw [go, finRange_foldl, Vector.getElem_replicate, zero_add]
  simp only [weigh_eq]
  exact Finset.sum_congr rfl fun k _ => congrArg (· * _) (Finset.sum_congr rfl fun u _ =>
    congrArg (· * _) (eqTable_get (c.points k) u.val u.isLt))

/-- The honest batched claim is true of the table, whatever the claims in. -/
theorem ringSwitch_holds [CharP F 2] (p : Packing F) (facts : PackingFacts p) (S : Constraints) (z : Table S)
    (cs : Fin S.claims → Claim F F S) (c : RingSwitchCoins F S) : (ringSwitch p S z cs c).1.Holds p.pack z := by
  simp only [Batched.Holds, ringSwitch, switchTotal, Fin.getElem_fin, switchBasis_get, finRange_foldl, finRange_foldl_ite,
    zero_add, column_eq p facts]
  simp only [Finset.mul_sum, Finset.sum_mul]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun k _ => ?_
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun u _ => Finset.sum_congr rfl fun y _ => ?_
  ring

/-- **The ring switch's law**: the check of the phase's own response returns its batched claim, each claim's equation
    holds, and the batched claim is true of the table. -/
theorem ringSwitch_correct [CharP F 2] (p : Packing F) (facts : PackingFacts p) : RingSwitchCorrect p := by
  intro S z cs c hcs
  refine ⟨?_, ?_, ringSwitch_holds p facts S z cs c⟩
  · simp only [checkRingSwitch_eq, ringSwitch, sent_zero, zero_add]
  · intro e he
    simp only [checkRingSwitch_eq, List.mem_map, List.mem_finRange, true_and] at he
    obtain ⟨k, rfl⟩ := he
    exact (honest_equation p S z cs c k).trans (hcs k)

end Constructions.FlockTyped
