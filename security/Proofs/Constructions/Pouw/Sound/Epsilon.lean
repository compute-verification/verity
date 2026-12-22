module

public import PouwPearlPlus.Credit
public import Definitions.Pouw.Game.Defs
public import Proofs.Pouw.Sampling
public import Mathlib.Algebra.BigOperators.Field

/-!
# PoUW, the published ε is a confidence bound

`epsilon t x δ` is the share the credit takes off when `x` of `t` samples land on uncredited tiles. It is the
Clopper–Pearson bound on a 10⁻⁹ grid: a set of tiles holds more than it with probability at most `δ` over the sample
(`epsilon_missBound`), and it grows with `x` (`epsilon_mono`).
-/

@[expose] public section

namespace Verity.Constructions.Pouw

open Finset PouwVerifier.PearlPlus

/-- `∑_{i ≤ x} C(t, i)·a^i·b^(t − i)`: at `a + b = 1`, the chance of at most `x` hits in `t` tries of chance `a`. -/
def tail (t x : ℕ) (a b : ℝ) : ℝ := ∑ i ∈ range (x + 1), (t.choose i : ℝ) * a ^ i * b ^ (t - i)

theorem tail_zero (t : ℕ) (a b : ℝ) : tail (t + 1) 0 a b = b * tail t 0 a b := by
  simp [tail, pow_succ, mul_comm]

theorem tail_succ (t x : ℕ) (a b : ℝ) :
    tail (t + 1) (x + 1) a b = a * tail t x a b + b * tail t (x + 1) a b := by
  unfold tail
  rw [sum_range_succ', sum_range_succ' (fun i => (t.choose i : ℝ) * a ^ i * b ^ (t - i)) (x + 1), mul_add, mul_sum,
    mul_sum, ← add_assoc, ← sum_add_distrib]
  congr 1
  · refine sum_congr rfl fun i _ => ?_
    rw [Nat.choose_succ_succ, Nat.add_sub_add_right]
    rcases Nat.lt_or_ge i t with h | h
    · rw [show t - i = t - (i + 1) + 1 by omega]
      push_cast
      ring
    · rw [Nat.choose_eq_zero_of_lt (show t < i + 1 by omega)]
      push_cast
      ring
  · simp [pow_succ, mul_comm]

theorem tail_step (t x : ℕ) {a b : ℝ} (ha : 0 ≤ a) (hb : 0 ≤ b) : tail t x a b ≤ tail t (x + 1) a b := by
  unfold tail
  rw [sum_range_succ _ (x + 1)]
  exact le_add_of_nonneg_right (by positivity)

/-- More weight on the set, fewer samples outside it: the tail falls in the chance of a hit. -/
theorem tail_anti {p q : ℝ} (h0 : 0 ≤ p) (hpq : p ≤ q) (h1 : q ≤ 1) :
    ∀ t x, tail t x q (1 - q) ≤ tail t x p (1 - p)
  | 0, x => by
    have h : ∀ a b, tail 0 x a b = 1 := fun a b => by
      unfold tail
      rw [sum_range_succ', sum_eq_zero fun i _ => by simp]
      simp
    rw [h, h]
  | t + 1, 0 => by
    have h := tail_anti h0 hpq h1 t 0
    have hn : 0 ≤ tail t 0 q (1 - q) := by simpa [tail] using pow_nonneg (sub_nonneg.2 h1) t
    rw [tail_zero, tail_zero]
    exact mul_le_mul (by linarith) h hn (by linarith)
  | t + 1, x + 1 => by
    have h := tail_anti h0 hpq h1 t x
    have h' := tail_anti h0 hpq h1 t (x + 1)
    have hs := tail_step t x h0 (show 0 ≤ 1 - p by linarith)
    rw [tail_succ, tail_succ]
    nlinarith [mul_le_mul_of_nonneg_left h (h0.trans hpq), mul_le_mul_of_nonneg_left h' (sub_nonneg.2 h1)]

/-! ## The sample -/

/-- The chance that at most `x` of `t` uniform tickets fall in `S` is the tail at `S`'s share. -/
theorem pr_drawsIn {N : ℕ} {w : ℕ → ℕ} {S : Finset ℕ} (hS : S ⊆ range N) (hW : 0 < ∑ g ∈ range N, w g) (t x : ℕ) :
    Pouw.pr (fun c : Fin t → Pouw.Ticket w N => Pouw.drawsIn S c ≤ x) =
      tail t x ((∑ g ∈ S, (w g : ℝ)) / ∑ g ∈ range N, (w g : ℝ))
        (1 - (∑ g ∈ S, (w g : ℝ)) / ∑ g ∈ range N, (w g : ℝ)) := by
  classical
  set A := ∑ g ∈ S, w g with hA
  set W := ∑ g ∈ range N, w g with hWd
  have hAW : A ≤ W := sum_le_sum_of_subset hS
  have hK : ∀ T : Finset (Fin t), Fintype.card {c : Fin t → Pouw.Ticket w N // (univ.filter fun i => ((c i).1 : ℕ) ∈ S) = T} =
      A ^ #T * (W - A) ^ (t - #T) := fun T => by
    have hin : #((univ : Finset (Pouw.Ticket w N)).filter fun τ => ((τ.1 : ℕ) ∈ S)) = A := by
      rw [Pouw.Proofs.card_good_tickets, sum_ite_mem, inter_eq_right.2 hS]
    have hout : #((univ : Finset (Pouw.Ticket w N)).filter fun τ => ¬ ((τ.1 : ℕ) ∈ S)) = W - A := by
      have h := card_filter_add_card_filter_not (s := (univ : Finset (Pouw.Ticket w N))) fun τ => ((τ.1 : ℕ) ∈ S)
      rw [hin, card_univ, Pouw.Proofs.card_ticket] at h
      omega
    rw [Fintype.card_subtype, show (univ.filter fun c : Fin t → Pouw.Ticket w N =>
        (univ.filter fun i => ((c i).1 : ℕ) ∈ S) = T) = Fintype.piFinset fun i =>
          if i ∈ T then univ.filter fun τ : Pouw.Ticket w N => ((τ.1 : ℕ) ∈ S)
          else univ.filter fun τ : Pouw.Ticket w N => ¬ ((τ.1 : ℕ) ∈ S) by
      ext c
      simp only [mem_filter, mem_univ, true_and, Fintype.mem_piFinset, Finset.ext_iff]
      exact forall_congr' fun i => by split_ifs with h <;> simp [h], Fintype.card_piFinset]
    simp only [apply_ite Finset.card, hin, hout, prod_ite, prod_const]
    congr 2
    · simp
    · rw [filter_not, card_sdiff_of_subset (filter_subset _ _)]; simp
  have hcount : #(univ.filter fun c : Fin t → Pouw.Ticket w N => Pouw.drawsIn S c ≤ x) =
      ∑ i ∈ range (x + 1), t.choose i * (A ^ i * (W - A) ^ (t - i)) := by
    rw [card_eq_sum_card_fiberwise (f := fun c => univ.filter fun i => ((c i).1 : ℕ) ∈ S) (t := univ.powerset)
      fun _ _ => mem_coe.2 (mem_powerset.2 (subset_univ _))]
    have hT : ∀ T ∈ (univ : Finset (Fin t)).powerset,
        #((univ.filter fun c : Fin t → Pouw.Ticket w N => Pouw.drawsIn S c ≤ x).filter fun c =>
          (univ.filter fun i => ((c i).1 : ℕ) ∈ S) = T) = if #T ≤ x then A ^ #T * (W - A) ^ (t - #T) else 0 := by
      intro T _
      rw [filter_filter]
      split_ifs with h
      · rw [← hK T, Fintype.card_subtype]
        congr 1
        ext c
        simp only [mem_filter, mem_univ, true_and, and_iff_right_iff_imp]
        rintro rfl
        exact h
      · rw [card_eq_zero, filter_eq_empty_iff]
        rintro c - ⟨h1, rfl⟩
        exact h h1
    rw [sum_congr rfl hT, sum_powerset_apply_card (fun m => if m ≤ x then A ^ m * (W - A) ^ (t - m) else 0), card_univ,
      Fintype.card_fin]
    simp only [smul_eq_mul, mul_ite, mul_zero]
    rw [← sum_filter]
    refine sum_subset_zero_on_sdiff (fun i hi => ?_) (fun i hi => ?_) fun _ _ => rfl
    · simp only [mem_filter, mem_range] at hi ⊢; omega
    · simp only [mem_sdiff, mem_filter, mem_range, not_and] at hi
      rw [Nat.choose_eq_zero_of_lt (by omega), Nat.zero_mul]
  have hWr : (W : ℝ) ≠ 0 := by exact_mod_cast hW.ne'
  have hcast : (∑ g ∈ S, (w g : ℝ)) = A := by rw [hA]; push_cast; rfl
  have hcast' : (∑ g ∈ range N, (w g : ℝ)) = W := by rw [hWd]; push_cast; rfl
  have hc : ((#(univ.filter fun c : Fin t → Pouw.Ticket w N => Pouw.drawsIn S c ≤ x) : ℕ) : ℝ) =
      ∑ i ∈ range (x + 1), (t.choose i : ℝ) * ((A : ℝ) ^ i * ((W : ℝ) - A) ^ (t - i)) := by
    rw [hcount]
    push_cast [Nat.cast_sub hAW]
    rfl
  rw [Pouw.pr_eq_card _ (univ.filter fun c : Fin t → Pouw.Ticket w N => Pouw.drawsIn S c ≤ x) (by simp), hc,
    Fintype.card_fun, Fintype.card_fin, Pouw.Proofs.card_ticket, ← hWd, hcast, hcast', Nat.cast_pow]
  unfold tail
  rw [sum_div]
  refine sum_congr rfl fun i _ => ?_
  rcases Nat.lt_or_ge t i with h | h
  · simp [Nat.choose_eq_zero_of_lt h]
  · rw [one_sub_div hWr, div_pow, div_pow]
    rw [show (W : ℝ) ^ t = W ^ i * W ^ (t - i) by rw [← pow_add, Nat.add_sub_cancel' h]]
    field_simp

/-! ## The grid search -/

/-- An invariant of a loop over `0, …, n − 1` whose every step yields on. -/
theorem range_inv {σ : Type} (I : ℕ → σ → Prop) (f : ℕ → σ → Id (ForInStep σ)) (n : ℕ)
    (hf : ∀ i s, i < n → I i s → ∃ s', f i s = .yield s' ∧ I (i + 1) s') :
    ∀ (m a : ℕ) (s : σ), a + m = n → I a s → I n (forIn (m := Id) (List.range' a m) s f)
  | 0, a, s, h, hI => by rw [← h]; exact hI
  | m + 1, a, s, h, hI => by
    obtain ⟨s', hs, h'⟩ := hf a s (by omega) hI
    rw [List.range'_succ, List.forIn_cons, hs]
    exact range_inv I f n hf m (a + 1) s' (by omega) h'

theorem missMass_eq (t x k g : ℕ) :
    missMass t x k g = ∑ i ∈ range (min x t + 1), t.choose i * k ^ i * (g - k) ^ (t - i) := by
  unfold missMass
  simp only [Std.Legacy.Range.forIn_eq_forIn_range', Std.Legacy.Range.size, Nat.sub_zero, Nat.add_sub_cancel, Nat.div_one]
  have h := range_inv (σ := ℕ × ℕ)
    (fun i s => s.1 = t.choose i ∧ s.2 = ∑ j ∈ range i, t.choose j * k ^ j * (g - k) ^ (t - j))
    (fun i r => .yield (r.1 * (t - i) / (i + 1), r.2 + r.1 * k ^ i * (g - k) ^ (t - i))) (min x t + 1)
    (fun i s _ hs => ⟨_, rfl, by
      refine ⟨?_, ?_⟩
      · dsimp only
        rw [hs.1, ← Nat.choose_succ_right_eq, Nat.mul_div_cancel _ (Nat.succ_pos i)]
      · dsimp only
        rw [hs.1, hs.2, sum_range_succ]⟩) (min x t + 1) 0 (1, 0) (Nat.zero_add _) (by simp)
  exact h.2

theorem missMass_tail (t x : ℕ) {k g : ℕ} (hg : 0 < g) (hk : k ≤ g) :
    (missMass t x k g : ℝ) = g ^ t * tail t x ((k : ℝ) / g) (1 - (k : ℝ) / g) := by
  have hgr : (g : ℝ) ≠ 0 := by exact_mod_cast hg.ne'
  rw [missMass_eq, tail, mul_sum]
  push_cast [Nat.cast_sub hk]
  have hterm : ∀ i ∈ range (min x t + 1), (t.choose i : ℝ) * (k : ℝ) ^ i * ((g : ℝ) - k) ^ (t - i) =
      g ^ t * (t.choose i * ((k : ℝ) / g) ^ i * (1 - (k : ℝ) / g) ^ (t - i)) := fun i hi => by
    have h : i ≤ t := by rw [mem_range] at hi; omega
    rw [one_sub_div hgr, div_pow, div_pow]
    rw [show (g : ℝ) ^ t = g ^ i * g ^ (t - i) by rw [← pow_add, Nat.add_sub_cancel' h]]
    field_simp
  rw [sum_congr rfl hterm]
  refine sum_subset (fun i hi => by rw [mem_range] at hi ⊢; omega) fun i hi hn => ?_
  rw [mem_range] at hi hn
  simp [Nat.choose_eq_zero_of_lt (show t < i by omega)]

/-- Grid point `k` passes the search at `x` samples and miss chance `δ`. -/
def GridOk (t x : ℕ) (δ : ℚ) (k : ℕ) : Prop := tail t x ((k : ℝ) / (10 ^ 9 : ℕ)) (1 - (k : ℝ) / (10 ^ 9 : ℕ)) ≤ (δ : ℝ)

theorem ok_iff (t x : ℕ) (δ : ℚ) {k : ℕ} (hk : k ≤ 10 ^ 9) :
    ((missMass t x k (10 ^ 9) : ℤ) * δ.den ≤ δ.num * ((10 ^ 9 : ℕ) : ℤ) ^ t) ↔ GridOk t x δ k := by
  have hd : (0 : ℝ) < δ.den := by exact_mod_cast δ.den_pos
  have hg : (0 : ℝ) < ((10 ^ 9 : ℕ) : ℝ) ^ t := by positivity
  have hδ : (δ : ℝ) = δ.num / δ.den := Rat.cast_def δ
  rw [GridOk, hδ, le_div_iff₀ hd, ← mul_le_mul_iff_right₀ hg, ← mul_assoc, ← missMass_tail t x (by norm_num) hk,
    mul_comm _ (δ.num : ℝ)]
  exact_mod_cast Iff.rfl

theorem gridOk_mono {t x : ℕ} {δ : ℚ} {j k : ℕ} (hjk : j ≤ k) (hk : k ≤ 10 ^ 9) (h : GridOk t x δ j) :
    GridOk t x δ k := by
  have hg : (0 : ℝ) < ((10 ^ 9 : ℕ) : ℝ) := by norm_num
  exact (tail_anti (by positivity) (div_le_div_of_nonneg_right (by exact_mod_cast hjk) hg.le)
    ((div_le_one hg).2 (by exact_mod_cast hk)) t x).trans h

/-- **The search finds the least grid point**: `epsilon` is one step above the least `k` that passes, or above the last. -/
theorem epsilon_spec (t x : ℕ) (δ : ℚ) : ∃ k ≤ 10 ^ 9, epsilon t x δ = (k + 1 : ℕ) / (10 ^ 9 : ℕ) ∧
    (GridOk t x δ k ∨ k = 10 ^ 9) ∧ ∀ j < k, ¬ GridOk t x δ j := by
  have h := range_inv (σ := ℕ × ℕ)
    (fun n s => s.1 ≤ s.2 ∧ s.2 ≤ 10 ^ 9 ∧ 2 ^ n * (s.2 - s.1) ≤ 10 ^ 9 ∧ (GridOk t x δ s.2 ∨ s.2 = 10 ^ 9) ∧
      ∀ j < s.1, ¬ GridOk t x δ j)
    (fun _ s => if s.1 < s.2 then
        if (missMass t x ((s.1 + s.2) / 2) (10 ^ 9) : ℤ) * δ.den ≤ δ.num * ((10 ^ 9 : ℕ) : ℤ) ^ t then
          .yield (s.1, (s.1 + s.2) / 2)
        else .yield ((s.1 + s.2) / 2 + 1, s.2)
      else .yield (s.1, s.2)) 31 (fun n s _ hs => ?_) 31 0 (0, 10 ^ 9) rfl (by simp)
  · obtain ⟨h1, h2, h3, h4, h5⟩ := h
    generalize hr : forIn (m := Id) (List.range' 0 31) (0, 10 ^ 9) _ = r at h1 h2 h3 h4 h5
    have h12 : r.1 = r.2 := by omega
    refine ⟨r.1, h1.trans h2, ?_, by rw [h12]; exact h4, h5⟩
    unfold epsilon
    simp only [Std.Legacy.Range.forIn_eq_forIn_range', Std.Legacy.Range.size, Nat.sub_zero, Nat.add_sub_cancel,
      Nat.div_one, decide_eq_true_eq]
    rw [← hr]
    change mkRat ((_ + 1 : ℕ) : ℤ) (10 ^ 9) = _
    rw [Rat.mkRat_eq_div, Int.cast_natCast]
    rfl
  · obtain ⟨h1, h2, h3, h4, h5⟩ := hs
    have hp : 2 ^ (n + 1) = 2 * 2 ^ n := by rw [Nat.pow_succ, Nat.mul_comm]
    have hhalf : ∀ d, 2 * d ≤ s.2 - s.1 → 2 ^ (n + 1) * d ≤ 10 ^ 9 := fun d hd =>
      le_trans (by rw [hp, Nat.mul_comm 2, Nat.mul_assoc]; exact Nat.mul_le_mul_left _ hd) h3
    split_ifs with hlt hok
    · rw [ok_iff t x δ (by omega)] at hok
      exact ⟨_, rfl, by dsimp only; omega, by dsimp only; omega, hhalf _ (by dsimp only; omega), .inl hok, h5⟩
    · rw [ok_iff t x δ (by omega)] at hok
      exact ⟨_, rfl, by dsimp only; omega, h2, hhalf _ (by dsimp only; omega), h4,
        fun j hj hjk => hok (gridOk_mono (by dsimp only at hj; omega) (by omega) hjk)⟩
    · exact ⟨_, rfl, h1, h2, hhalf _ (by omega), h4, h5⟩

/-- ε grows with the number of samples on uncredited tiles. -/
theorem epsilon_mono (t : ℕ) (δ : ℚ) {x y : ℕ} (h : x ≤ y) : epsilon t x δ ≤ epsilon t y δ := by
  obtain ⟨j, hj9, hj, -, hmin⟩ := epsilon_spec t x δ
  obtain ⟨k, hk, hk', hok, -⟩ := epsilon_spec t y δ
  have hjk : j ≤ k := by
    by_contra hlt
    rcases hok with hok | hok
    · refine hmin k (by omega) (le_trans ?_ hok)
      have hg : (0 : ℝ) < ((10 ^ 9 : ℕ) : ℝ) := by norm_num
      have h1 : (k : ℝ) / (10 ^ 9 : ℕ) ≤ 1 := (div_le_one hg).2 (by exact_mod_cast hk)
      exact monotone_nat_of_le_succ (f := fun x => tail t x ((k : ℝ) / (10 ^ 9 : ℕ)) (1 - (k : ℝ) / (10 ^ 9 : ℕ)))
        (fun x => tail_step t x (by positivity) (sub_nonneg.2 h1)) h
    · omega
  rw [hj, hk']
  gcongr

/-- **The published ε is a miss bound at δ**: whatever set of tiles, the chance over `t` uniform tickets that its share of
the tickets exceeds `epsilon` at the number of samples it caught is at most `δ`. -/
theorem epsilon_missBound (t : ℕ) (δ : ℚ) (hδ : 0 ≤ δ) :
    Pouw.MissBound t (fun x => ((epsilon t x δ : ℚ) : ℝ)) (δ : ℝ) := by
  classical
  intro N w S hS
  have hδ' : (0 : ℝ) ≤ δ := by exact_mod_cast hδ
  rcases Nat.eq_zero_or_pos (∑ g ∈ range N, w g) with hW | hW
  · refine (Pouw.pr_mono (P' := fun _ => False) fun c hc => ?_).trans (by rw [Pouw.pr_eq_zero fun _ h => h]; exact hδ')
    have h0 : ∑ g ∈ range N, (w g : ℝ) = 0 := by exact_mod_cast hW
    have hS0 : ∑ g ∈ S, (w g : ℝ) ≤ ∑ g ∈ range N, (w g : ℝ) :=
      sum_le_sum_of_subset_of_nonneg hS fun _ _ _ => by positivity
    dsimp only at hc
    rw [h0, mul_zero] at hc
    linarith
  have hWr : (0 : ℝ) < ∑ g ∈ range N, (w g : ℝ) := by exact_mod_cast hW
  have hle : ∑ g ∈ S, (w g : ℝ) ≤ ∑ g ∈ range N, (w g : ℝ) :=
    sum_le_sum_of_subset_of_nonneg hS fun _ _ _ => by positivity
  set p := (∑ g ∈ S, (w g : ℝ)) / ∑ g ∈ range N, (w g : ℝ) with hp
  have hp1 : p ≤ 1 := (div_le_one hWr).2 hle
  by_cases hE : ∃ c : Fin t → Pouw.Ticket w N, ((epsilon t (Pouw.drawsIn S c) δ : ℚ) : ℝ) < p
  · let F := (univ : Finset (Fin t → Pouw.Ticket w N)).filter fun c =>
      ((epsilon t (Pouw.drawsIn S c) δ : ℚ) : ℝ) < p
    obtain ⟨c₀, hc₀, hmax⟩ := F.exists_max_image (fun c => Pouw.drawsIn S c)
      (by obtain ⟨c, hc⟩ := hE; exact ⟨c, by simpa [F] using hc⟩)
    have hc₀' : ((epsilon t (Pouw.drawsIn S c₀) δ : ℚ) : ℝ) < p := by simpa [F] using hc₀
    obtain ⟨k, hk, hek, hok, -⟩ := epsilon_spec t (Pouw.drawsIn S c₀) δ
    have hg : (0 : ℝ) < ((10 ^ 9 : ℕ) : ℝ) := by norm_num
    have hkp : (k : ℝ) / (10 ^ 9 : ℕ) ≤ p := by
      refine le_trans ?_ hc₀'.le
      rw [hek, Rat.cast_div, Rat.cast_natCast, Rat.cast_natCast]
      exact div_le_div_of_nonneg_right (by push_cast; linarith) hg.le
    refine (Pouw.pr_mono (P' := fun c => Pouw.drawsIn S c ≤ Pouw.drawsIn S c₀) fun c hc => hmax c ?_).trans ?_
    · simp only [F, mem_filter, mem_univ, true_and]
      rw [hp, lt_div_iff₀ hWr]
      exact hc
    · rw [pr_drawsIn hS hW, ← hp]
      refine (tail_anti (by positivity) hkp hp1 t _).trans ?_
      rcases hok with hok | rfl
      · exact hok
      · exfalso
        rw [hek, Rat.cast_div, Rat.cast_natCast, Rat.cast_natCast, div_lt_iff₀ hg] at hc₀'
        push_cast at hc₀'
        nlinarith
  · refine (Pouw.pr_mono (P' := fun _ => False) fun c hc => hE ⟨c, ?_⟩).trans
      (by rw [Pouw.pr_eq_zero fun _ h => h]; exact hδ')
    rw [hp, lt_div_iff₀ hWr]
    exact hc

end Verity.Constructions.Pouw
