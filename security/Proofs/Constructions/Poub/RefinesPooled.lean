import Proofs.Constructions.Poub.RefinesCount
import Proofs.Poub.RemoteHeld.Sample

/-!
# PoUB: the pooled count, and what the deployed check credits

`headline` pays the whole error at the first window with more than its share wrong. `pooled_count` charges every window:
over the attester's coins, for any one strategy of the library's graph, the runs accepted while the product over the
windows of their miss shares is at most `ε` are at most `ε` of all. The proof weighs each window that passes by the
inverse of its miss share; a window's coin comes after its roots, so on average over it the weight grows by at most one.

`credited_point` reads the deployed credit through it (`P2Session.credit`, which subtracts the pooled bound at `2^-40`):
over the attester's coins, for any deployed prover, the runs the deployed check accepts while it credits more than 8,224
bytes for each answered receipt are at most `2^-40` of all.
-/

set_option autoImplicit false

namespace Verity.Constructions.Poub.Library

open _root_.Poub _root_.Poub.P2 _root_.Poub.Session Properties.Poub
open _root_.Constructions

/-! ## A weighted count along the coins -/

/-- The sum of `f` over a list. -/
def total {α : Type} (l : List α) (f : α → ℝ) : ℝ := (l.map f).sum

theorem total_mono {α : Type} {l : List α} {f g : α → ℝ} (h : ∀ a ∈ l, f a ≤ g a) : total l f ≤ total l g :=
  List.sum_le_sum h

theorem total_flatMap {α β : Type} (l : List α) (g : α → List β) (f : β → ℝ) :
    total (l.flatMap g) f = total l fun a => total (g a) f := by
  induction l with
  | nil => rfl
  | cons a l ih => simp only [total, List.flatMap_cons, List.map_append, List.sum_append, List.map_cons, List.sum_cons] at ih ⊢; rw [ih]

theorem total_map {α β : Type} (l : List α) (g : α → β) (f : β → ℝ) : total (l.map g) f = total l fun a => f (g a) := by
  simp [total, Function.comp_def]

theorem total_swap {α β : Type} (l : List α) (m : List β) (f : α → β → ℝ) :
    (total l fun a => total m (f a)) = total m fun b => total l fun a => f a b := by
  have := Multiset.sum_map_sum_map (l : Multiset α) (m : Multiset β) (f := f)
  simpa [total] using this

theorem total_mul {α : Type} (l : List α) (f : α → ℝ) (r : ℝ) : total l (fun a => r * f a) = r * total l f := by
  simp [total, List.sum_map_mul_left]

open Classical in
theorem total_ite {α : Type} (l : List α) (Q : α → Prop) (r : ℝ) :
    total l (fun a => if Q a then r else 0) = r * Verity.hits l Q := by
  induction l with
  | nil => simp [total, Verity.hits]
  | cons a l ih =>
    rw [Verity.hits.cons]
    simp only [total, List.map_cons, List.sum_cons] at ih ⊢
    rw [ih]
    by_cases q : Q a <;> simp only [Verity.hits, List.countP_singleton, q, decide_true, decide_false, if_true, if_false, Bool.false_eq_true] <;> push_cast <;> ring

/-- A sum over the coin sequences, compared one coin at a time. -/
theorem total_slice : ∀ (Cs : List (List ℕ)) (i : ℕ) (f g : List ℕ → ℝ), i < Cs.length →
    (∀ v ∈ Common.vectors Cs, total (Cs.getD i []) (fun c => f (v.set i c)) ≤ total (Cs.getD i []) fun c => g (v.set i c)) →
    total (Common.vectors Cs) f ≤ total (Common.vectors Cs) g
  | [], _, _, _, lt, _ => by simp at lt
  | C :: Cs, 0, f, g, _, h => by
    simp only [Common.vectors, total_flatMap, total_map]
    rw [total_swap C (Common.vectors Cs) (fun c w => f (c :: w)), total_swap C (Common.vectors Cs) (fun c w => g (c :: w))]
    refine total_mono fun w hw => ?_
    cases C with
    | nil => exact le_refl _
    | cons c C =>
      have := h (c :: w) (Common.mem_vectors_cons.mpr ⟨List.mem_cons_self, hw⟩)
      simpa using this
  | C :: Cs, j + 1, f, g, lt, h => by
    simp only [Common.vectors, total_flatMap, total_map]
    refine total_mono fun c hc => ?_
    exact total_slice Cs j _ _ (by simpa using lt) fun w hw => by simpa using h (c :: w) (Common.mem_vectors_cons.mpr ⟨hc, hw⟩)

/-! ## The pooled count in the library -/

section

variable (S : PoUB.Scheme) (D : PoUB.Params) (σ : Rounds.Execution.Strategy) (Cs : List (List ℕ)) (μ : ℕ → ℕ → ℝ)

/-- **The sampler's miss share on the coins `C`**: a set of `w` of a window's `U` receipts, and every number from `U` on,
is missed at no more than `μ U w` of them. -/
def Misses (C : List ℕ) : Prop :=
  ∀ U ≤ D.cap, ∀ bad : ℕ → Prop, (∀ u, U ≤ u → bad u) →
    (Verity.hits C (fun c => ∀ u ∈ S.sample (PoUB.read S c) U D.samples, ¬ bad u) : ℝ) ≤
      μ U (Verity.hits (List.range U) bad) * C.length

/-- Window `t` of a run passes, on the coin the attester drew. -/
def Passes (v : List ℕ) (t : ℕ) : Prop :=
  PoUB.windowOk S D t (PoUB.windowOf S D σ v t) = true ∧
    (PoUB.windowOf S D σ v t).coin = PoUB.read S (PoUB.coinsOf v (2 * t + 2))

/-- The miss share of window `t` of a run. -/
noncomputable def shareOf (v : List ℕ) (t : ℕ) : ℝ := μ (PoUB.receiptsOf S D σ v t) (PoUB.wrong S D σ Cs v t)

open Classical in
/-- The weight of a run's first `k` windows. -/
noncomputable def weight (k : ℕ) (v : List ℕ) : ℝ :=
  ∏ t ∈ Finset.range k, if Passes S D σ v t then (shareOf S D σ Cs μ v t)⁻¹ else 0

variable {S D σ Cs μ}

theorem share_set (v : List ℕ) (c : ℕ) {s t : ℕ} (le : s ≤ t) :
    shareOf S D σ Cs μ (v.set (2 * t + 2) c) s = shareOf S D σ Cs μ v s := by
  unfold shareOf
  rw [(PoUB.wrong_set S D σ Cs v c le).1, (PoUB.wrong_set S D σ Cs v c le).2]

theorem weight_set (v : List ℕ) (c k : ℕ) : weight S D σ Cs μ k (v.set (2 * k + 2) c) = weight S D σ Cs μ k v := by
  unfold weight
  refine Finset.prod_congr rfl fun t ht => ?_
  have lt := Finset.mem_range.1 ht
  rw [share_set v c lt.le]
  unfold Passes
  rw [PoUB.windowOf_set S D σ v c lt, PoUB.coinsOf_set_ne v c (by omega)]

theorem weight_zero : weight S D σ Cs μ 0 = fun _ => 1 := by
  funext v; simp [weight]

theorem weight_nonneg (pos : ∀ U w, 0 ≤ μ U w) (k : ℕ) (v : List ℕ) : 0 ≤ weight S D σ Cs μ k v := by
  refine Finset.prod_nonneg fun t _ => ?_
  split
  · exact inv_nonneg.2 (pos _ _)
  · exact le_rfl

/-- A window passes at no more of its closing coins than its miss share. -/
theorem passes_le {t : ℕ} (hC : Misses S D μ (Cs.getD (2 * t + 2) [])) {v : List ℕ} (len : 2 * t + 2 < v.length)
    (pos : ∀ U w, 0 ≤ μ U w) :
    (Verity.hits (Cs.getD (2 * t + 2) []) (fun c => Passes S D σ (v.set (2 * t + 2) c) t) : ℝ) ≤
      shareOf S D σ Cs μ v t * (Cs.getD (2 * t + 2) []).length := by
  by_cases some : ∃ c ∈ Cs.getD (2 * t + 2) [], Passes S D σ (v.set (2 * t + 2) c) t
  swap
  · rw [Verity.hits.zero _ fun c m ok => some ⟨c, m, ok⟩, Nat.cast_zero]
    exact mul_nonneg (pos _ _) (Nat.cast_nonneg _)
  obtain ⟨c₀, -, ok₀, -⟩ := some
  have cap : PoUB.receiptsOf S D σ v t ≤ D.cap := by
    have := (PoUB.window_holds ok₀).2.1
    rwa [PoUB.roots_set S D σ v c₀ (Nat.le_refl t)] at this
  refine le_trans ?_ (hC _ cap (fun u => ¬ PoUB.Shown S D σ (Cs.getD (2 * t + 2) []) v t u)
    fun _ le h => Nat.lt_irrefl _ (Nat.lt_of_lt_of_le (PoUB.shown_lt h) le))
  refine Nat.cast_le.2 (Verity.hits.mono_mem _ fun c mc ok u mu => not_not_intro ⟨c, mc, ok.1, ?_⟩)
  have coin : PoUB.coinsOf (v.set (2 * t + 2) c) (2 * t + 2) = c := by
    simp [PoUB.coinsOf, List.getD_eq_getElem?_getD, len]
  unfold PoUB.sampled
  rw [ok.2, coin, PoUB.roots_set S D σ v c (Nat.le_refl t)]
  exact mu

/-- **The weight grows by at most one a window**, summed over the coins. -/
theorem weight_step (pos : ∀ U w, 0 ≤ μ U w) {k : ℕ} (lt : 2 * k + 2 < Cs.length)
    (hC : Misses S D μ (Cs.getD (2 * k + 2) [])) :
    total (Common.vectors Cs) (weight S D σ Cs μ (k + 1)) ≤ total (Common.vectors Cs) (weight S D σ Cs μ k) := by
  classical
  refine total_slice Cs (2 * k + 2) _ _ lt fun v hv => ?_
  have len : 2 * k + 2 < v.length := by rw [Common.length_of_mem_vectors hv]; exact lt
  have e : ∀ c, weight S D σ Cs μ (k + 1) (v.set (2 * k + 2) c) = weight S D σ Cs μ k v *
      if Passes S D σ (v.set (2 * k + 2) c) k then (shareOf S D σ Cs μ v k)⁻¹ else 0 := by
    intro c
    have := weight_set (S := S) (D := D) (σ := σ) (Cs := Cs) (μ := μ) v c k
    unfold weight at this ⊢
    rw [Finset.prod_range_succ, this, share_set v c le_rfl]
  simp only [e, weight_set, total_mul, total_ite]
  have c1 : total (Cs.getD (2 * k + 2) []) (fun _ => weight S D σ Cs μ k v) =
      weight S D σ Cs μ k v * (Cs.getD (2 * k + 2) []).length := by
    simp [total, List.map_const', List.sum_replicate, mul_comm]
  rw [c1]
  refine mul_le_mul_of_nonneg_left ?_ (weight_nonneg pos k v)
  have h := passes_le hC len pos (σ := σ)
  rcases (pos (PoUB.receiptsOf S D σ v k) (PoUB.wrong S D σ Cs v k)).eq_or_lt with h0 | h0
  · have : shareOf S D σ Cs μ v k = 0 := h0.symm
    rw [this]; simp
  · have h0 : 0 < shareOf S D σ Cs μ v k := h0
    rw [inv_mul_le_iff₀ h0]
    exact h

theorem weight_total (pos : ∀ U w, 0 ≤ μ U w) (long : Cs.length = 2 * D.windows + 1)
    (hC : ∀ t < D.windows, Misses S D μ (Cs.getD (2 * t + 2) [])) :
    ∀ k ≤ D.windows, total (Common.vectors Cs) (weight S D σ Cs μ k) ≤ (Common.vectors Cs).length
  | 0, _ => by
    rw [weight_zero]
    simp [total, List.map_const', List.sum_replicate]
  | k + 1, le => (weight_step pos (by omega) (hC k (by omega))).trans (weight_total pos long hC k (by omega))

/-- **The pooled count.** COUNT over the attester's coins, for any ONE strategy and any sizes of windows up to the cap: the
runs accepted while the product over the windows of their miss shares is at most `ε` are at most `ε` of the runs. It
charges every window, so many windows each a little wrong are caught too. Hypothesis: `Misses`, of the sampler. -/
theorem pooled_count (pos : ∀ U w, 0 ≤ μ U w) (long : Cs.length = 2 * D.windows + 1)
    (hC : ∀ t < D.windows, Misses S D μ (Cs.getD (2 * t + 2) [])) {ε : ℝ} (hε : 0 < ε) :
    (Verity.hits (Common.vectors Cs) (fun v => PoUB.verdict S D σ (PoUB.coinsOf v) = some [true] ∧
      ∏ t ∈ Finset.range D.windows, μ (PoUB.receiptsOf S D σ v t) (PoUB.wrong S D σ Cs v t) ≤ ε) : ℝ) ≤
        ε * (Common.vectors Cs).length := by
  classical
  rw [← div_le_iff₀' hε]
  refine le_trans ?_ (weight_total (σ := σ) pos long hC D.windows le_rfl)
  rw [div_eq_inv_mul, ← total_ite]
  refine total_mono fun v hv => ?_
  split
  swap
  · exact weight_nonneg pos _ v
  rename_i h
  obtain ⟨ok, small⟩ := h
  have len := Common.length_of_mem_vectors hv
  have pass : ∀ t < D.windows, Passes S D σ v t := fun t lt =>
    ⟨PoUB.accepts_window (PoUB.accepted S D σ _ ok).2 lt, PoUB.closing_coin S D σ _ ok lt⟩
  have positive : ∀ t < D.windows, 0 < shareOf S D σ Cs μ v t := by
    intro t lt
    refine lt_of_le_of_ne (pos _ _) fun h0 => ?_
    have h := passes_le (σ := σ) (hC t lt) (v := v) (by omega) pos
    rw [← h0, zero_mul] at h
    have h : Verity.hits (Cs.getD (2 * t + 2) []) (fun c => Passes S D σ (v.set (2 * t + 2) c) t) = 0 := by
      exact_mod_cast le_antisymm h (Nat.cast_nonneg _)
    unfold Verity.hits at h
    have mem : v.getD (2 * t + 2) 0 ∈ Cs.getD (2 * t + 2) [] := ((mem_vectors_iff Cs v).1 hv).2 _ (by omega)
    have := List.countP_eq_zero.1 h _ mem
    have self : v.set (2 * t + 2) (v.getD (2 * t + 2) 0) = v := by
      rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem (by omega : 2 * t + 2 < v.length), Option.getD_some,
        List.set_getElem_self]
    simp only [decide_eq_true_eq, self] at this
    exact this (pass t lt)
  have e : weight S D σ Cs μ D.windows v = (∏ t ∈ Finset.range D.windows, shareOf S D σ Cs μ v t)⁻¹ := by
    unfold weight
    rw [← Finset.prod_inv_distrib]
    exact Finset.prod_congr rfl fun t ht => ite_eq_left (pass t (Finset.mem_range.1 ht))
  rw [e]
  exact inv_anti₀ (Finset.prod_pos fun t ht => positive t (Finset.mem_range.1 ht)) small

end

/-! ## The deployed sampler's miss share -/

/-- The miss share of the deployed draw: `d = min(1024, U)` distinct receipts, each of the `U - w` right ones. -/
noncomputable def missShare (U w : ℕ) : ℝ :=
  if min 1024 U ≤ U - w then (((U - w : ℕ) : ℝ) / U) ^ min 1024 U else 0

theorem missShare_nonneg (U w : ℕ) : 0 ≤ missShare U w := by
  unfold missShare
  split <;> positivity

theorem choose_le_share {U w : ℕ} (le : w ≤ U) :
    ((U - w).choose (min 1024 U) : ℝ) / (U.choose (min 1024 U) : ℝ) ≤ missShare U w := by
  unfold missShare
  split
  · rename_i h
    rcases Nat.eq_zero_or_pos U with rfl | hU
    · simp
    · exact_mod_cast NNReal.coe_le_coe.2
        (Spot.Sampling.SamplingDesign.choose_div_le_pow (n := U) (m := w) (k := min 1024 U) (min_le_right _ _) hU)
  · rename_i h
    rw [Nat.choose_eq_zero_of_lt (by omega)]
    simp

/-- **The deployed draw misses a set at no more than its miss share.** COUNT over the closing words; no assumption. -/
theorem sampler_misses (reg : P2.Registration) (plan : Plan) (width : ℕ) (D : PoUB.Params)
    (samples : D.samples = 1024) :
    Misses (scheme reg plan width) D missShare closingWords := by
  classical
  intro U _ bad out
  set W := (Finset.range U).filter bad with hW
  rw [hits_range U, ← hW]
  have hsub : W ⊆ Finset.range U := Finset.filter_subset _ _
  have hle : W.card ≤ U := by simpa using Finset.card_le_card hsub
  have hword : (2 : ℕ) ^ (8 * COIN) = 256 ^ COIN := by rw [pow_mul]; norm_num
  let Q : ByteArray → Prop := fun b => ∃ us read,
    Spot.Draw.sampleUnits (.subset (min 1024 U)) U b = .ok (us, read) ∧ ∀ u ∈ W, u ∉ us
  have hmiss : Verity.hits closingWords
      (fun n => ∀ u ∈ (scheme reg plan width).sample (PoUB.read (scheme reg plan width) n) U D.samples, ¬ bad u) ≤
      Verity.hits (List.range (256 ^ COIN)) fun n => Q (coinOf n) := by
    unfold closingWords
    rw [hword]
    refine Verity.hits.mono_mem _ fun n hn h => ?_
    have hr : PoUB.read (scheme reg plan width) n = n :=
      Common.unword_word (hword ▸ List.mem_range.1 hn)
    rw [hr, scheme_sample, samples] at h
    cases hd : Spot.Draw.sampleUnits (.subset (min 1024 U)) U (coinOf n) with
    | error w =>
      have : draws n U 1024 = [U] := by unfold draws; rw [hd]
      rw [this] at h
      exact absurd (out U le_rfl) (h U (by simp))
    | ok x =>
      obtain ⟨us, read⟩ := x
      rw [draws_ok hd] at h
      exact ⟨us, read, hd, fun u hu hm => h u (by simpa using hm) (Finset.mem_filter.1 hu).2⟩
  have hp : Claims.Pr (fun src : Fin COIN → Fin 256 => Q (Properties.Spot.bytesOf src)) ≤ missShare U W.card :=
    ((Properties.Spot.SecurityProofs.one_bound U W hsub COIN).1 _ (min_le_right _ _)).trans (choose_le_share hle)
  have hlen : closingWords.length = 256 ^ COIN := by unfold closingWords; rw [List.length_range, hword]
  rw [hlen]
  refine (Nat.cast_le.2 hmiss).trans ?_
  rw [hits_words]
  exact mul_le_mul_of_nonneg_right hp (Nat.cast_nonneg _)

/-! ## The deployed credit -/

variable {c : P2Protocol.Commitment} {P : Prover} {κ : Coins}

/-- The answered receipts of the session. -/
noncomputable def answers (c : P2Protocol.Commitment) (n : ℕ) (P : Prover) (κ : Coins) (s : State) : ℕ :=
  ∑ t : Fin 6, (received s t - unanswered c n P κ s t)

/-- **The deployed run on `κ` accepts and credits more than a unit's 8,224 bytes for each answered receipt.** -/
def Overcredits (p : P2Protocol.Params) (c : P2Protocol.Commitment) (P : Prover) (κ : Coins) : Prop :=
  ∃ x, drive c.held p.notBeforeNs P κ order = .ok x ∧ ∃ e out prof, Kept e x ∧ verify p c e = .accept out prof ∧
    P2.UNIT_BYTES * answers c p.notBeforeNs P κ x.state < out.qBytes

/-- **What the check credits is no more than the receipts the pooled bound leaves.** ONE execution: for any numbers `w` of
wrong receipts whose sum is within the pooled bound of the windows' sizes, the credit is at most 8,224 bytes for each of
the others. -/
theorem credit_le {p : P2Protocol.Params} {e : P2Protocol.Evidence} {out : P2Protocol.Public} {prof : Lean.Json} {s : State}
    (ok : verify p c e = .accept out prof) (hs : P2Protocol.replay p c e = .ok s) (w : Fin 6 → ℕ)
    (hw : ∀ t : Fin 6, w t ≤ received s t)
    (le : ((∑ t, w t : ℕ) : ℝ) ≤ ResourceAccounting.Remote.Sample.pooled 6 (fun t : Fin 6 => received s t)
      (fun t : Fin 6 => min 1024 (received s t)) (P2Session.DELTA : ℚ)) :
    out.qBytes ≤ P2.UNIT_BYTES * ∑ t : Fin 6, (received s t - w t) := by
  obtain ⟨s', sm, hs', rfl, hws⟩ := windows_of_accept ok
  rw [hs] at hs'; cases hs'
  have hws : sm.windows.map (fun w => (w.lengths.toList.sum, w.drawn)) =
      Array.ofFn fun t : Fin 6 => (received s t, min 1024 (received s t)) := hws
  have hus : ((Array.ofFn fun t : Fin 6 => (received s t, min 1024 (received s t))).map (·.1)).toList.sum =
      ∑ t : Fin 6, received s t := by
    rw [Array.map_ofFn, Array.toList_ofFn, List.sum_ofFn]; rfl
  have hsum : ∑ t : Fin 6, received s t = ∑ t : Fin 6, (received s t - w t) + ∑ t, w t := by
    rw [← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl fun t _ => by have := hw t; omega
  show (P2Session.credit sm).qBytes ≤ _
  unfold P2Session.credit
  dsimp only
  rw [hws, hus]
  cases hb : Pooled.pooled (Array.ofFn fun t : Fin 6 => (received s t, min 1024 (received s t))) P2Session.DELTA with
  | error w => simp
  | ok b =>
    have hle := le.trans (Properties.Poub.pooledCovers 6 _ _ _ b hb)
    have hle : ((∑ t, w t : ℕ) : ℚ) ≤ b.wrong := by exact_mod_cast hle
    have hceil : ∑ t, w t ≤ (b.wrong.num.toNat + b.wrong.den - 1) / b.wrong.den := by
      have h1 : ((∑ t, w t : ℕ) : ℚ) * b.wrong.den ≤ b.wrong.num := by
        rw [← Rat.num_div_den b.wrong] at hle
        exact (le_div_iff₀ (by exact_mod_cast b.wrong.den_pos)).1 hle
      have h2 : ((∑ t, w t : ℕ) : ℤ) * b.wrong.den ≤ b.wrong.num := by exact_mod_cast h1
      have h3 := b.wrong.den_pos
      rw [Nat.le_div_iff_mul_le h3]
      zify at h2 ⊢
      omega
    dsimp only
    rw [Nat.mul_comm P2.UNIT_BYTES]
    exact Nat.mul_le_mul_right _ (by omega)

theorem overcredits_congr {p : P2Protocol.Params} {κ' : Coins} (h : κ.Agree 6 6 κ') :
    Overcredits p c P κ ↔ Overcredits p c P κ' := by
  have hd : drive c.held p.notBeforeNs P κ order = drive c.held p.notBeforeNs P κ' order :=
    order_blind h
  have hm : ∀ s, answers c p.notBeforeNs P κ s = answers c p.notBeforeNs P κ' s := by
    intro s
    unfold answers
    refine Finset.sum_congr rfl fun t _ => ?_
    unfold unanswered
    exact congrArg _ (congrArg (Verity.hits _) (funext fun u => propext (not_congr (answered_congr h t.isLt))))
  unfold Overcredits
  constructor
  · rintro ⟨x, h1, e, out, prof, h2, h3, h4⟩; exact ⟨x, hd.symm.trans h1, e, out, prof, h2, h3, by rwa [← hm]⟩
  · rintro ⟨x, h1, e, out, prof, h2, h3, h4⟩; exact ⟨x, hd.trans h1, e, out, prof, h2, h3, by rwa [hm]⟩

theorem pooled_words {b : ByteArray} (decoded : P2Protocol.decodeCommitment b = .ok c) (p : P2Protocol.Params)
    (P : Prover) (extra : ℕ → ByteArray) :
    Verity.hits (Common.vectors coinLists) (fun v => Overcredits p c P (coinsOfWords extra (PoUB.coinsOf v))) * 2 ^ 40 ≤
      (Common.vectors coinLists).length := by
  obtain ⟨width, hw, fits⟩ := fits_all c.held p.notBeforeNs P extra
  have hδ : ((P2Session.DELTA : ℚ) : ℝ) = 1 / 2 ^ 40 := by unfold P2Session.DELTA; push_cast; norm_num
  have count := pooled_count (S := schemeOf c width) (D := session c) (σ := strategyOf c p.notBeforeNs P extra width)
    (Cs := coinLists) (μ := missShare) missShare_nonneg rfl
    (fun t lt => by rw [lists_closing t lt]; exact sampler_misses _ _ _ _ rfl) (ε := 1 / 2 ^ 40) (by positivity)
  have : (Verity.hits (Common.vectors coinLists) (fun v => Overcredits p c P (coinsOfWords extra (PoUB.coinsOf v))) : ℝ) ≤
      1 / 2 ^ 40 * (Common.vectors coinLists).length := by
    refine le_trans (Nat.cast_le.2 (Verity.hits.mono_mem _ fun v m h => ?_)) count
    obtain ⟨x, hx, e, out, prof, hk, ok, hover⟩ := h
    obtain ⟨yes, each⟩ := wrong_of_deployed decoded hw ((mem_vectors_iff _ _).1 m).1 lists_closing (coined_of_mem m)
      (fits v m) (fun t lt w hw => fits _ (mem_set m lt hw)) ⟨hx, e, out, prof, hk, ok⟩
    refine ⟨yes, ?_⟩
    obtain ⟨s, -, -, hs, -⟩ := relation_of_accept ok
    obtain rfl := replay_kept hx hk hs
    have wle : ∀ t : Fin 6, unanswered c p.notBeforeNs P (coinsOfWords extra (PoUB.coinsOf v)) x.state t ≤ received x.state t :=
      fun t => (List.countP_le_length).trans (by simp)
    have wle' : ∀ t : Fin 6, PoUB.wrong (schemeOf c width) (session c) (strategyOf c p.notBeforeNs P extra width)
        coinLists v t ≤ received x.state t := fun t => by
      rw [← (each t t.isLt).1]; exact (List.countP_le_length).trans (by simp)
    have big : ResourceAccounting.Remote.Sample.pooled 6 (fun t : Fin 6 => received x.state t)
        (fun t : Fin 6 => min 1024 (received x.state t)) (P2Session.DELTA : ℚ) <
        ((∑ t : Fin 6, unanswered c p.notBeforeNs P (coinsOfWords extra (PoUB.coinsOf v)) x.state t : ℕ) : ℝ) :=
      not_le.1 fun le => absurd (credit_le ok hs _ wle le) (not_le.2 hover)
    have key := ResourceAccounting.SecurityProofs.Remote.Sample.prod_le_of_pooled_lt (fun t : Fin 6 => received x.state t)
      (fun t : Fin 6 => received x.state t -
        PoUB.wrong (schemeOf c width) (session c) (strategyOf c p.notBeforeNs P extra width) coinLists v t)
      (fun t : Fin 6 => min 1024 (received x.state t)) (δ := (P2Session.DELTA : ℚ)) (by rw [hδ]; positivity)
      (fun t => Nat.sub_le _ _) (lt_of_lt_of_le big (by
        push_cast
        refine Finset.sum_le_sum fun t _ => ?_
        have h1 := wle' t
        have h2 := (each t t.isLt).2
        rw [Nat.sub_sub_self h1]
        exact_mod_cast h2))
    rw [hδ] at key
    refine le_trans (le_of_eq ?_) key
    show ∏ t ∈ Finset.range 6, _ = _
    rw [← Fin.prod_univ_eq_prod_range]
    refine Finset.prod_congr rfl fun t _ => ?_
    rw [(each t t.isLt).1]
    rfl
  have pos : (0 : ℝ) < 2 ^ 40 := by positivity
  rw [div_mul_eq_mul_div, one_mul, le_div_iff₀ pos] at this
  exact_mod_cast this

open Classical in
/-- **The deployed credit, for any deployed prover.** COUNT over the attester's coins, every string of six 64-byte
challenges and six closes, for any one prover: the strings on which the deployed check accepts the interaction's log
while it credits more than 8,224 bytes for each answered receipt are at most `2^-40` of all, once for the six windows.
Its one hypothesis is of the input: the commitment is one the verifier decoded. -/
theorem credited_point {b : ByteArray} (decoded : P2Protocol.decodeCommitment b = .ok c) (p : P2Protocol.Params)
    (P : Prover) :
    (Finset.univ.filter fun κ : CoinString => Overcredits p c P κ.coins).card * 2 ^ 40 ≤ Fintype.card CoinString :=
  count_strings _ (fun _ _ h => overcredits_congr h) _ fun extra => pooled_words decoded p P extra

set_option linter.constructorNameAsVariable false in
open Classical in
/-- **The deployed credit on the evidence the prover relays.** COUNT over the attester's coins, for any one prover and any
evidence `e κ` it relays: the strings on which the deployed check accepts it, its close is not broken, and it credits
more than 8,224 bytes for each answered receipt of the session it replays to, are at most `2^-40` of all. `Signs`: the
attester's device signs its own log and nothing else under the session's key. -/
theorem relayed_credited_point {b : ByteArray} (decoded : P2Protocol.decodeCommitment b = .ok c) (p : P2Protocol.Params)
    (P : Prover) (e : CoinString → P2Protocol.Evidence) (S : CoinString → Closes)
    (hd : ∀ κ, Verity.Constructions.Poub.Decoded (e κ).log) (hS : ∀ κ : CoinString, Signs p c P κ.coins (S κ)) :
    (Finset.univ.filter fun κ : CoinString => ¬ CloseBreak p c (S κ) (e κ) ∧ ∃ out prof s,
      verify p c (e κ) = .accept out prof ∧ P2Protocol.replay p c (e κ) = .ok s ∧
        P2.UNIT_BYTES * answers c p.notBeforeNs P κ.coins s < out.qBytes).card * 2 ^ 40 ≤ Fintype.card CoinString := by
  refine le_trans (Nat.mul_le_mul_right _ (Finset.card_le_card fun κ h => ?_)) (credited_point decoded p P)
  rw [Finset.mem_filter] at h ⊢
  refine ⟨@Finset.mem_univ _ _ κ, ?_⟩
  obtain ⟨-, hb, out, prof, s, ok, hs, over'⟩ := h
  obtain ⟨x, acc, hk⟩ := kept_of_close (hS κ) (hd κ) ok hb
  obtain rfl := replay_kept acc.1 hk hs
  exact ⟨x, acc.1, e κ, out, prof, hk, ok, over'⟩

end Verity.Constructions.Poub.Library
