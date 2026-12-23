module

public import PouwPearlPlus.Credit
public import Definitions.Pouw.Game.Defs
public import Proofs.Pouw.Sampling
public import Proofs.Pous.Graded.Tail
public import Mathlib.Algebra.BigOperators.Field

/-!
# PoUW, the published ε is a confidence bound

`epsilon t x δ` is the share the credit takes off when `x` of `t` samples land on uncredited tiles. It is the
Clopper–Pearson bound on a 10⁻⁹ grid: a set of tiles holds more than it with probability at most `δ` over the sample
(`epsilon_missBound`), and it grows with `x` (`epsilon_mono`). The binomial tail is the deployed `PousGraded.binTail`.
-/

@[expose] public section

namespace Verity.Constructions.Pouw

open Finset PouwVerifier.PearlPlus PousGraded
open scoped ENNReal

/-! ## Loops whose every step yields on -/

theorem forIn_fold {α σ : Type} (f : α → σ → Id (ForInStep σ)) (g : σ → α → σ) (h : ∀ a s, f a s = .yield (g s a)) :
    ∀ (l : List α) (s : σ), forIn (m := Id) l s f = l.foldl g s
  | [], _ => rfl
  | a :: l, s => by rw [List.forIn_cons, h]; exact forIn_fold f g h l _

/-- An invariant of a loop over `0, …, n − 1`. -/
theorem range_inv {σ : Type} (I : ℕ → σ → Prop) {f : ℕ → σ → Id (ForInStep σ)} (g : σ → ℕ → σ)
    (h : ∀ i s, f i s = .yield (g s i)) {s : σ} (h0 : I 0 s) (hs : ∀ i s, I i s → I (i + 1) (g s i)) (n : ℕ) :
    I n (forIn (m := Id) (List.range' 0 n) s f) := by
  rw [forIn_fold f g h]
  induction n with
  | zero => exact h0
  | succ n ih => rw [List.range'_concat, List.foldl_append]; simpa using hs _ _ ih

/-! ## The miss mass is a binomial tail -/

theorem missMass_eq (t x k g : ℕ) :
    missMass t x k g = ∑ i ∈ range (min x t + 1), t.choose i * k ^ i * (g - k) ^ (t - i) := by
  unfold missMass
  simp only [Std.Legacy.Range.forIn_eq_forIn_range', Std.Legacy.Range.size, Nat.sub_zero, Nat.add_sub_cancel, Nat.div_one]
  exact (range_inv (σ := ℕ × ℕ)
    (fun i s => s.1 = t.choose i ∧ s.2 = ∑ j ∈ range i, t.choose j * k ^ j * (g - k) ^ (t - j))
    (fun r i => (r.1 * (t - i) / (i + 1), r.2 + r.1 * k ^ i * (g - k) ^ (t - i))) (fun _ _ => rfl) (by simp)
    (fun i s hs => by
      dsimp only
      rw [hs.1, hs.2, sum_range_succ, ← Nat.choose_succ_right_eq, Nat.mul_div_cancel _ (Nat.succ_pos i)]
      exact ⟨rfl, rfl⟩) _).2

/-- `missMass` is `g^t` times the chance of at most `x` hits in `t` tries of chance `k / g`. -/
theorem missMass_tail (t x : ℕ) {k g : ℕ} (hg : 0 < g) (hk : k ≤ g) :
    (missMass t x k g : ℝ≥0∞) = g ^ t * binTail t x (1 - k / g) := by
  have hg0 : (g : ℝ≥0∞) ≠ 0 := by exact_mod_cast hg.ne'
  have hgt := ENNReal.natCast_ne_top g
  have h1 : (k : ℝ≥0∞) / g ≤ 1 := ENNReal.div_le_of_le_mul (by simpa using hk)
  have e1 : (g : ℝ≥0∞) * (k / g) = k := ENNReal.mul_div_cancel hg0 hgt
  have e2 : (g : ℝ≥0∞) * (1 - k / g) = g - k := by
    rw [ENNReal.mul_sub fun _ _ => hgt, mul_one, e1]
  rw [missMass_eq, binTail, ENNReal.sub_sub_cancel ENNReal.one_ne_top h1, mul_sum, Nat.cast_sum]
  refine (sum_congr rfl fun i hi => ?_).trans (sum_subset (range_mono (by omega)) fun i hi hn => ?_)
  · have h : i ≤ t := by rw [mem_range] at hi; omega
    rw [← Nat.add_sub_cancel' h, pow_add, Nat.add_sub_cancel' h]
    push_cast
    rw [← e2]
    nth_rw 1 [← e1]
    ring
  · rw [mem_range] at hi hn
    simp [Nat.choose_eq_zero_of_lt (show t < i by omega)]

/-- Core's uniform probability in ℝ. -/
theorem pr_toReal {α : Type} [Fintype α] (P : α → Prop) : Pouw.pr P = (Pous.pr P).toReal := by
  classical
  rw [Pouw.pr_eq_card P (univ.filter P) (by simp), Pous.pr_def, ENNReal.toReal_div]
  simp

/-- The rounds that fail, where no round reads another, are the draws in the set. -/
theorem misses_eq {B : ℕ} (P : Fin B → Prop) [DecidablePred P] : ∀ (t j : ℕ) (I : Fin t → Fin B),
    misses (X := Unit) (fun _ _ _ => ()) (fun _ _ i => ¬ P i) j (List.ofFn I) () = #{i | P (I i)}
  | 0, _, _ => by simp [misses]
  | t + 1, j, I => by
    rw [List.ofFn_succ, misses, misses_eq P t, Fin.card_filter_univ_succ]
    split_ifs <;> simp_all [add_comm]

/-- Where `S` holds at least `k / g` of the tickets, at most `x` of `t` uniform tickets fall in it with chance at most
`missMass t x k g / g^t`. -/
theorem pr_drawsIn_le {N : ℕ} {w : ℕ → ℕ} {S : Finset ℕ} (hS : S ⊆ range N) (hW : 0 < ∑ u ∈ range N, w u) {k g : ℕ}
    (hg : 0 < g) (hk : k ≤ g) (hp : k * ∑ u ∈ range N, w u ≤ g * ∑ u ∈ S, w u) (t x : ℕ) :
    Pouw.pr (fun c : Fin t → Pouw.Ticket w N => Pouw.drawsIn S c ≤ x) ≤ missMass t x k g / (g : ℝ) ^ t := by
  classical
  let e : Pouw.Ticket w N ≃ Fin (∑ u ∈ range N, w u) := Fintype.equivFinOfCardEq (Pouw.Proofs.card_ticket w N)
  have : NeZero (∑ u ∈ range N, w u) := ⟨hW.ne'⟩
  have : Nonempty (Pouw.Ticket w N) := ⟨e.symm ⟨0, hW⟩⟩
  have hin : (k : ℝ≥0∞) / g ≤ Pous.pr fun τ : Pouw.Ticket w N => ((τ.1 : ℕ) ∈ S) := by
    rw [Pous.pr_def, Pouw.Proofs.card_good_tickets, sum_ite_mem, inter_eq_right.2 hS, Pouw.Proofs.card_ticket,
      ENNReal.le_div_iff_mul_le (.inl (by exact_mod_cast hW.ne')) (.inl (ENNReal.natCast_ne_top _)), mul_comm,
      ← mul_div_assoc]
    refine ENNReal.div_le_of_le_mul ?_
    rw [mul_comm, mul_comm _ (g : ℝ≥0∞)]
    exact_mod_cast hp
  have h := pr_hits_ge_le_binomial (X := Unit) (fun _ _ _ => ()) (fun _ _ i => ¬ ((e.symm i).1 : ℕ) ∈ S)
    (1 - k / g) tsub_le_self t x 0 () fun _ _ => by
      rw [PousThm1.pr_equiv e.symm fun τ : Pouw.Ticket w N => ¬ ((τ.1 : ℕ) ∈ S), pr_not]
      exact tsub_le_tsub_left hin 1
  simp only [misses_eq] at h
  rw [← Pouw.pr_equiv (Equiv.piCongrRight fun _ => e.symm), pr_toReal]
  refine (ENNReal.toReal_mono ?_ h).trans_eq ?_
  · exact ne_top_of_le_ne_top ENNReal.one_ne_top ((binTail_mono tsub_le_self le_rfl t x).trans (by simp [binTail, sum_range_succ']))
  · have := congrArg ENNReal.toReal (missMass_tail t x hg hk)
    rw [ENNReal.toReal_mul, ENNReal.toReal_natCast, ENNReal.toReal_pow, ENNReal.toReal_natCast] at this
    rw [this, mul_div_cancel_left₀ _ (pow_ne_zero _ (by exact_mod_cast hg.ne'))]

/-! ## The grid search -/

/-- Grid point `k` passes the search at `x` samples and miss chance `δ`. -/
def GridOk (t x : ℕ) (δ : ℚ) (k : ℕ) : Prop :=
  (missMass t x k (10 ^ 9) : ℤ) * δ.den ≤ δ.num * ((10 ^ 9 : ℕ) : ℤ) ^ t

theorem gridOk_mono {t x : ℕ} {δ : ℚ} {j k : ℕ} (hjk : j ≤ k) (hk : k ≤ 10 ^ 9) (h : GridOk t x δ j) :
    GridOk t x δ k := by
  have hm : missMass t x k (10 ^ 9) ≤ missMass t x j (10 ^ 9) := by
    rw [← Nat.cast_le (α := ℝ≥0∞), missMass_tail t x (by norm_num) hk, missMass_tail t x (by norm_num) (hjk.trans hk)]
    exact mul_le_mul_right (binTail_mono (tsub_le_tsub_left (by gcongr) 1) tsub_le_self t x) _
  exact le_trans (by gcongr) h

/-- **The search finds the least grid point**: `epsilon` is one step above the least `k` that passes, or above the last. -/
theorem epsilon_spec (t x : ℕ) (δ : ℚ) : ∃ k ≤ 10 ^ 9, epsilon t x δ = (k + 1 : ℕ) / (10 ^ 9 : ℕ) ∧
    (GridOk t x δ k ∨ k = 10 ^ 9) ∧ ∀ j < k, ¬ GridOk t x δ j := by
  have h := range_inv (σ := ℕ × ℕ)
    (fun n s => s.1 ≤ s.2 ∧ s.2 ≤ 10 ^ 9 ∧ 2 ^ n * (s.2 - s.1) ≤ 10 ^ 9 ∧ (GridOk t x δ s.2 ∨ s.2 = 10 ^ 9) ∧
      ∀ j < s.1, ¬ GridOk t x δ j)
    (f := fun _ s => if s.1 < s.2 then
        if (missMass t x ((s.1 + s.2) / 2) (10 ^ 9) : ℤ) * δ.den ≤ δ.num * ((10 ^ 9 : ℕ) : ℤ) ^ t then
          .yield (s.1, (s.1 + s.2) / 2)
        else .yield ((s.1 + s.2) / 2 + 1, s.2)
      else .yield (s.1, s.2))
    (fun s _ => if s.1 < s.2 then
      if (missMass t x ((s.1 + s.2) / 2) (10 ^ 9) : ℤ) * δ.den ≤ δ.num * ((10 ^ 9 : ℕ) : ℤ) ^ t then
        (s.1, (s.1 + s.2) / 2) else ((s.1 + s.2) / 2 + 1, s.2) else s)
    (fun _ s => by split_ifs <;> rfl) (s := (0, 10 ^ 9)) (by simp) (fun n s hs => ?_) 31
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
    have hhalf : ∀ d, 2 * d ≤ s.2 - s.1 → 2 ^ (n + 1) * d ≤ 10 ^ 9 := fun d hd =>
      le_trans (by rw [Nat.pow_succ, Nat.mul_assoc]; exact Nat.mul_le_mul_left _ hd) h3
    split_ifs with hlt hok
    · exact ⟨by dsimp only; omega, by dsimp only; omega, hhalf _ (by dsimp only; omega), .inl hok, h5⟩
    · exact ⟨by dsimp only; omega, h2, hhalf _ (by dsimp only; omega), h4,
        fun j hj hjk => hok (gridOk_mono (by dsimp only at hj; omega) (by omega) hjk)⟩
    · exact ⟨h1, h2, hhalf _ (by omega), h4, h5⟩

/-- ε grows with the number of samples on uncredited tiles. -/
theorem epsilon_mono (t : ℕ) (δ : ℚ) {x y : ℕ} (h : x ≤ y) : epsilon t x δ ≤ epsilon t y δ := by
  obtain ⟨j, hj9, hj, -, hmin⟩ := epsilon_spec t x δ
  obtain ⟨k, hk, hk', hok, -⟩ := epsilon_spec t y δ
  have hm : missMass t x k (10 ^ 9) ≤ missMass t y k (10 ^ 9) := by
    rw [missMass_eq, missMass_eq]; exact sum_le_sum_of_subset (range_mono (by omega))
  have hjk : j ≤ k := by
    by_contra hlt
    exact hok.elim (fun hok => hmin k (by omega) (le_trans (by gcongr) hok)) (by omega)
  rw [hj, hk']
  gcongr

/-- **The published ε is a miss bound at δ**: whatever set of tiles, the chance over `t` uniform tickets that its share of
the tickets exceeds `epsilon` at the number of samples it caught is at most `δ`. -/
theorem epsilon_missBound (t : ℕ) (δ : ℚ) (hδ : 0 ≤ δ) :
    Pouw.MissBound t (fun x => ((epsilon t x δ : ℚ) : ℝ)) (δ : ℝ) := by
  classical
  intro N w S hS
  let F := (univ : Finset (Fin t → Pouw.Ticket w N)).filter fun c =>
    ((epsilon t (Pouw.drawsIn S c) δ : ℚ) : ℝ) * ∑ g ∈ range N, (w g : ℝ) < ∑ g ∈ S, (w g : ℝ)
  rcases F.eq_empty_or_nonempty with hF | hF
  · rw [Pouw.pr_eq_card _ F (by simp [F]), hF]
    simpa using hδ
  obtain ⟨c₀, hc₀, hmax⟩ := F.exists_max_image (fun c => Pouw.drawsIn S c) hF
  obtain ⟨k, hk, hek, hok, -⟩ := epsilon_spec t (Pouw.drawsIn S c₀) δ
  have hlt : k * ∑ u ∈ range N, w u + ∑ u ∈ range N, w u < 10 ^ 9 * ∑ u ∈ S, w u := by
    have h := (mem_filter.1 hc₀).2
    rw [hek, Rat.cast_div, Rat.cast_natCast, Rat.cast_natCast, div_mul_eq_mul_div, div_lt_iff₀ (by norm_num),
      mul_comm (∑ g ∈ S, _)] at h
    push_cast [add_mul, one_mul] at h
    norm_num
    exact_mod_cast h
  have hAW : ∑ u ∈ S, w u ≤ ∑ u ∈ range N, w u := sum_le_sum_of_subset hS
  have hok : GridOk t (Pouw.drawsIn S c₀) δ k := hok.resolve_right (by rintro rfl; omega)
  refine (Pouw.pr_mono fun c hc => hmax c (by simpa [F] using hc)).trans
    ((pr_drawsIn_le hS (by omega) (by norm_num) hk (by omega) t _).trans ?_)
  rw [div_le_iff₀ (by positivity), Rat.cast_def, div_mul_eq_mul_div, le_div_iff₀ (by exact_mod_cast δ.den_pos)]
  exact_mod_cast hok

end Verity.Constructions.Pouw
