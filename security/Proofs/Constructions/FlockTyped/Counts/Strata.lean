module

public import Proofs.Constructions.FlockTyped.Counts.Draws
public import Mathlib.Analysis.MeanInequalities

/-! Stratified queries missing a set of positions: stratum c's 2^c slots each read the low d − c bits of a coin within
their block of 2^(d − c) positions, and the draws on which every slot misses a set D of positions number at most
(|elements|·(2^d − |D|))^Q / 2^(d·Q) (`hits_strata_miss`), at coins whose low bits are uniform. -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Finset
open Constructions.Common (hits_map hits_congr sum_two)

variable {E : Type}

/-- **Independent coins.** The draws whose every coin j satisfies its own event number the product of the events'
    counts. -/
theorem hits_draws_forall (elements : List E) : ∀ (n : ℕ) (A : Fin n → E → Prop),
    hits (draws elements n) (fun r => ∀ j, A j (r j)) = ∏ j, hits elements (A j)
  | 0, A => by
    classical simp [draws, hits]
  | n + 1, A => by
    classical
    rw [draws, hits.flatMap, Fin.prod_univ_succ]
    have each : ∀ e, hits ((draws elements n).map fun t => Fin.cons e t) (fun r => ∀ j, A j (r j)) =
        if A 0 e then ∏ j : Fin n, hits elements (A j.succ) else 0 := by
      intro e
      rw [hits_map, ← hits_draws_forall elements n fun j => A j.succ]
      by_cases h : A 0 e
      · simp only [h, ite_true]
        exact hits_congr _ fun t _ => by simp [Fin.forall_fin_succ, h]
      · simp only [h, ite_false]
        exact hits.zero _ fun t _ ht => h (by simpa using ht 0)
    rw [List.map_congr_left fun e _ => each e, sum_two (A 0) _ (∏ j : Fin n, hits elements (A j.succ)) 0 elements (fun e _ h => by simp [h])
      (fun e _ h => by simp [h])]
    ring

/-- **AM–GM in counts**: N^N times a product of N numbers is at most their sum to the N. -/
theorem pow_mul_prod_le (N : ℕ) (x : ℕ → ℕ) : N ^ N * ∏ s ∈ range N, x s ≤ (∑ s ∈ range N, x s) ^ N := by
  rcases Nat.eq_zero_or_pos N with rfl | hN
  · simp
  have h := Real.geom_mean_le_arith_mean (range N) (fun _ => (1 : ℝ)) (fun s => (x s : ℝ))
    (fun _ _ => zero_le_one) (by simp [hN]) fun _ _ => Nat.cast_nonneg _
  simp only [Real.rpow_one, one_mul] at h
  rw [Finset.sum_const, Finset.card_range, nsmul_eq_mul, mul_one] at h
  have hP : (0 : ℝ) ≤ ∏ s ∈ range N, (x s : ℝ) := prod_nonneg fun _ _ => Nat.cast_nonneg _
  have hle : ∏ s ∈ range N, (x s : ℝ) ≤ ((∑ s ∈ range N, (x s : ℝ)) / N) ^ N := by
    calc ∏ s ∈ range N, (x s : ℝ) = ((∏ s ∈ range N, (x s : ℝ)) ^ ((N : ℝ)⁻¹)) ^ N := by
          rw [Real.rpow_inv_natCast_pow hP hN.ne']
      _ ≤ _ := pow_le_pow_left₀ (Real.rpow_nonneg hP _) h N
  have hN' : (0 : ℝ) < N := by exact_mod_cast hN
  rw [div_pow, le_div_iff₀ (pow_pos hN' N)] at hle
  exact_mod_cast (by linarith [hle] : (N : ℝ) ^ N * ∏ s ∈ range N, (x s : ℝ) ≤ (∑ s ∈ range N, (x s : ℝ)) ^ N)

open Classical in
/-- A count split by the value of a function below N. -/
theorem hits_by_value (l : List E) (g : E → ℕ) (N : ℕ) (lt : ∀ x ∈ l, g x < N) (P : ℕ → Prop) :
    hits l (fun x => P (g x)) = ∑ v ∈ range N, if P v then hits l (fun x => g x = v) else 0 := by
  classical
  induction l with
  | nil => simp [hits]
  | cons a l ih =>
    rw [hits.cons, ih fun x hx => lt x (List.mem_cons_of_mem _ hx)]
    have each : ∀ v ∈ range N, (if P v then hits (a :: l) (fun x => g x = v) else 0) =
        (if g a = v ∧ P v then 1 else 0) + if P v then hits l (fun x => g x = v) else 0 := by
      intro v _
      rw [hits.cons]
      by_cases hp : P v <;> by_cases hv : g a = v <;> simp [hp, hv, hits]
    rw [sum_congr rfl each, sum_add_distrib]
    congr 1
    have ga := lt a List.mem_cons_self
    rw [sum_ite, sum_const_zero, add_zero, Finset.sum_const, smul_eq_mul, mul_one]
    by_cases hp : P (g a)
    · rw [show (range N).filter (fun v => g a = v ∧ P v) = {g a} from by
        ext v; simp only [mem_filter, mem_range, mem_singleton]; constructor
        · rintro ⟨-, rfl, -⟩; rfl
        · rintro rfl; exact ⟨ga, rfl, hp⟩]
      simp [hits, hp]
    · rw [show (range N).filter (fun v => g a = v ∧ P v) = ∅ from by
        ext v; simp only [mem_filter, mem_range, Finset.notMem_empty, iff_false]; rintro ⟨-, rfl, h⟩; exact hp h]
      simp [hits, hp]

/-- Block s of 2^t positions, read at a coin's low t bits: s·2^t plus them. -/
theorem slot_add (s t v : ℕ) (hv : v < 2 ^ t) : s <<< t ||| v = s * 2 ^ t + v := by
  rw [Nat.shiftLeft_eq, Nat.mul_comm s, ← Nat.two_pow_add_eq_or_of_lt hv, Nat.mul_comm]

/-- **One slot**: at coins whose low t bits are uniform, the coins whose position in block s misses D, times 2^t,
    are |elements| times the block's positions outside D. -/
theorem hits_slot (elements : List E) (low : E → ℕ) (t s : ℕ) (D : Finset ℕ)
    (uniform : ∀ v < 2 ^ t, hits elements (fun x => low x % 2 ^ t = v) * 2 ^ t = elements.length) :
    hits elements (fun x => s <<< t ||| low x % 2 ^ t ∉ D) * 2 ^ t =
      elements.length * ((range (2 ^ t)).filter fun v => s * 2 ^ t + v ∉ D).card := by
  classical
  have h := hits_by_value elements (fun x => low x % 2 ^ t) (2 ^ t) (fun x _ => Nat.mod_lt _ (Nat.two_pow_pos _))
    (fun v => s <<< t ||| v ∉ D)
  rw [h, sum_mul, card_filter, mul_sum]
  refine sum_congr rfl fun v hv => ?_
  rw [slot_add s t v (mem_range.mp hv)]
  by_cases hD : s * 2 ^ t + v ∈ D
  · simp [hD]
  · simp only [hD, not_false_eq_true, ite_true, mul_one]; exact uniform v (mem_range.mp hv)

/-- Blocks of B consecutive positions: the positions outside D below M·B, block by block. -/
theorem sum_blocks_outside (B : ℕ) (D : Finset ℕ) : ∀ M : ℕ,
    ∑ s ∈ range M, ((range B).filter fun v => s * B + v ∉ D).card = ((range (M * B)).filter fun q => q ∉ D).card
  | 0 => by simp
  | M + 1 => by
    rw [sum_range_succ, sum_blocks_outside B D M, card_filter, card_filter, card_filter,
      show (M + 1) * B = M * B + B by ring, sum_range_add]

/-- **One stratum**: its 2^c slots, c ≤ d, at coins whose low d − c bits are uniform. -/
theorem stratum_miss (elements : List E) (low : E → ℕ) (d c : ℕ) (hc : c ≤ d) (D : Finset ℕ)
    (hD : D ⊆ range (2 ^ d))
    (uniform : ∀ v < 2 ^ (d - c), hits elements (fun x => low x % 2 ^ (d - c) = v) * 2 ^ (d - c) = elements.length) :
    (∏ s ∈ range (2 ^ c), hits elements (fun x => s <<< (d - c) ||| low x % 2 ^ (d - c) ∉ D)) * (2 ^ d) ^ 2 ^ c ≤
      (elements.length * (2 ^ d - D.card)) ^ 2 ^ c := by
  classical
  set t := d - c
  set N := 2 ^ c
  have hd : 2 ^ d = N * 2 ^ t := by rw [← pow_add]; congr 1; omega
  let miss := fun s => ((range (2 ^ t)).filter fun v => s * 2 ^ t + v ∉ D).card
  have each := fun s => hits_slot elements low t s D uniform
  have hsum : ∑ s ∈ range N, miss s = 2 ^ d - D.card := by
    rw [sum_blocks_outside, ← hd, filter_not, filter_mem_eq_inter, inter_eq_right.2 hD, card_sdiff_of_subset hD,
      card_range]
  have amgm := pow_mul_prod_le N miss
  rw [hsum] at amgm
  have key : (∏ s ∈ range N, hits elements (fun x => s <<< t ||| low x % 2 ^ t ∉ D)) * (2 ^ t) ^ N =
      elements.length ^ N * ∏ s ∈ range N, miss s := by
    rw [show (2 ^ t) ^ N = ∏ _s ∈ range N, 2 ^ t by rw [prod_const, card_range], ← prod_mul_distrib,
      prod_congr rfl fun s _ => each s, prod_mul_distrib, prod_const, card_range]
  calc (∏ s ∈ range N, hits elements (fun x => s <<< t ||| low x % 2 ^ t ∉ D)) * (2 ^ d) ^ N
      = elements.length ^ N * (N ^ N * ∏ s ∈ range N, miss s) := by
        rw [hd, mul_pow, mul_comm (N ^ N), ← mul_assoc, key]; ring
    _ ≤ elements.length ^ N * (2 ^ d - D.card) ^ N := Nat.mul_le_mul_left _ amgm
    _ = _ := (mul_pow _ _ _).symm

/-- **Stratified queries miss few times.** For strata each at most d and coins whose low bits are uniform below 2^d,
    the draws on which every slot's position misses D, a set of the 2^d positions, times 2^(d·Q), are at most
    (|elements|·(2^d − |D|))^Q, Q the slots' number. -/
theorem hits_strata_miss (elements : List E) (low : E → ℕ) (d : ℕ) (strata : List ℕ) (hc : ∀ c ∈ strata, c ≤ d)
    (D : Finset ℕ) (hD : D ⊆ range (2 ^ d))
    (uniform : ∀ t ≤ d, ∀ v < 2 ^ t, hits elements (fun x => low x % 2 ^ t = v) * 2 ^ t = elements.length) :
    let slots := strata.flatMap fun c => (List.range (2 ^ c)).map fun s => (c, s)
    hits (draws elements slots.length) (fun r => ∀ j : Fin slots.length,
        slots[j].2 <<< (d - slots[j].1) ||| low (r j) % 2 ^ (d - slots[j].1) ∉ D) * (2 ^ d) ^ slots.length ≤
      (elements.length * (2 ^ d - D.card)) ^ slots.length := by
  intro slots
  rw [hits_draws_forall elements slots.length fun j x =>
    slots[j].2 <<< (d - slots[j].1) ||| low x % 2 ^ (d - slots[j].1) ∉ D]
  let f := fun (cs : ℕ × ℕ) => hits elements (fun x => cs.2 <<< (d - cs.1) ||| low x % 2 ^ (d - cs.1) ∉ D)
  have hprod : ∏ j : Fin slots.length, hits elements (fun x => slots[j].2 <<< (d - slots[j].1) |||
      low x % 2 ^ (d - slots[j].1) ∉ D) = (slots.map f).prod := by
    rw [← List.ofFn_getElem_eq_map, List.prod_ofFn]; rfl
  rw [hprod]
  clear hprod
  induction strata with
  | nil => simp [slots]
  | cons c cs ih =>
    have ih' := ih fun c' h => hc c' (List.mem_cons_of_mem _ h)
    simp only [slots, List.flatMap_cons, List.map_append, List.prod_append, List.length_append, List.length_map,
      List.length_range, pow_add] at ih' ⊢
    have hstr := stratum_miss elements low d c (hc c List.mem_cons_self) D hD
      (uniform (d - c) (Nat.sub_le _ _))
    have hl : ((List.range (2 ^ c)).map (fun s => (c, s))).map f = (List.range (2 ^ c)).map
        fun s => hits elements (fun x => s <<< (d - c) ||| low x % 2 ^ (d - c) ∉ D) := by
      rw [List.map_map]; rfl
    have hl' : (((List.range (2 ^ c)).map (fun s => (c, s))).map f).prod = ∏ s ∈ range (2 ^ c),
        hits elements (fun x => s <<< (d - c) ||| low x % 2 ^ (d - c) ∉ D) := by rw [hl]; rfl
    rw [hl']
    calc _ = ((∏ s ∈ range (2 ^ c), hits elements (fun x => s <<< (d - c) ||| low x % 2 ^ (d - c) ∉ D)) *
          (2 ^ d) ^ 2 ^ c) *
          (((cs.flatMap fun c => (List.range (2 ^ c)).map fun s => (c, s)).map f).prod *
            (2 ^ d) ^ (cs.flatMap fun c => (List.range (2 ^ c)).map fun s => (c, s)).length) := by ring
      _ ≤ _ := Nat.mul_le_mul hstr ih'

end Constructions.FlockTyped
