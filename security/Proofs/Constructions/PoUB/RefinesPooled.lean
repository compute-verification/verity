module

public import Proofs.Constructions.PoUB.RefinesCount
public import Proofs.Constructions.PoUB.Numbers
public import Proofs.Poub.RemoteHeld.Sample

/-!
# PoUB: the pooled count, and what the deployed check credits

`headline` pays the whole error at the first window with more than its share wrong. `pooled_count` charges every window:
over the attester's coins, for any one prover of the library's graph, the runs accepted while the product over the
windows of their miss shares is at most `ε` are at most `ε` of all. The proof weighs each window that passes by the
inverse of its miss share; a window's coin comes after its roots, so on average over it the weight grows by at most one.

`credited_point` reads the deployed credit through it (`P2Session.credit`, which subtracts the pooled bound at `2^-40`):
over the attester's coins, for any deployed prover, the runs the deployed check accepts while it credits more than 8,224
bytes for each answered receipt are at most `2^-40` of all. `exceeds_point` is the count it rests on, of the runs with more
receipts unanswered than that pooled bound: at most 2.71% of the session's at any sizes (`deployed_point`), and 0.4502511% at
six windows of one size (`deployed_point_even`). `relayed_point`, `relayed_credited_point`: the same for evidence the prover
relays, but where the close is broken: a forged signature, or a returned SHA-512 collision (`CloseBreak`).
-/

@[expose] public section

set_option autoImplicit false

namespace Verity.Constructions.PoUB.Library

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

/-- Window `t` of a run passes, on the coin the attester drew. -/
def Passes (v : List ℕ) (t : ℕ) : Prop :=
  PoUB.windowOk S D t (PoUB.windowOf S D σ v t) = true ∧
    (PoUB.windowOf S D σ v t).coin = PoUB.read S (_root_.Constructions.PoUB.coinsOf v (2 * t + 2))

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
    have := (PoUB.Window.accepts_holds ok₀).2.1
    rwa [PoUB.roots_set S D σ v c₀ (Nat.le_refl t)] at this
  refine le_trans ?_ (hC _ cap (fun u => ¬ _root_.Constructions.PoUB.Shown S D σ (Cs.getD (2 * t + 2) []) v t u)
    fun _ le h => Nat.lt_irrefl _ (Nat.lt_of_lt_of_le (PoUB.shown_lt h) le))
  refine Nat.cast_le.2 (Verity.hits.mono_mem _ fun c mc ok u mu => not_not_intro ⟨c, mc, ok.1, ?_⟩)
  have coin : _root_.Constructions.PoUB.coinsOf (v.set (2 * t + 2) c) (2 * t + 2) = c := by
    simp [_root_.Constructions.PoUB.coinsOf, List.getD_eq_getElem?_getD, len]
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

/-- **The pooled count.** COUNT over the attester's coins, for any ONE prover and any sizes of windows up to the cap: the
runs accepted while the product over the windows of their miss shares is at most `ε` are at most `ε` of the runs. It
charges every window, so many windows each a little wrong are caught too. Hypothesis: `Misses`, of the sampler. -/
theorem pooled_count (pos : ∀ U w, 0 ≤ μ U w) (long : Cs.length = 2 * D.windows + 1)
    (hC : ∀ t < D.windows, Misses S D μ (Cs.getD (2 * t + 2) [])) {ε : ℝ} (hε : 0 < ε) :
    (Verity.hits (Common.vectors Cs) (fun v => PoUB.verdict S D σ (_root_.Constructions.PoUB.coinsOf v) = some [true] ∧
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

/-! ## The deployed credit -/

variable {c : P2Protocol.Commitment} {P : LineProver} {κ : Coins}

/-- The answered receipts of the session. -/
noncomputable def answers (c : P2Protocol.Commitment) (n : ℕ) (P : LineProver) (κ : Coins) (s : State) : ℕ :=
  ∑ t : Fin 6, (received s t - unanswered c n P κ s t)

/-- **The deployed run on `κ` accepts and credits more than a unit's 8,224 bytes for each answered receipt.** -/
def Overcredits (p : P2Protocol.Params) (c : P2Protocol.Commitment) (P : LineProver) (κ : Coins) : Prop :=
  ∃ x, drive c.held p.notBeforeNs P κ order = .ok x ∧ ∃ e out prof, Kept e x ∧ verify p c e = .accept out prof ∧
    P2.UNIT_BYTES * answers c p.notBeforeNs P κ x.state < out.qBytes

theorem deltaR : ((P2Session.DELTA : ℚ) : ℝ) = Numbers.DELTA := by
  unfold P2Session.DELTA Numbers.DELTA; push_cast; norm_num

/-- **The deployed run on `κ` accepts with more receipts unanswered than the pooled bound at `2^-40` of its windows' sizes.** -/
def Exceeds (p : P2Protocol.Params) (c : P2Protocol.Commitment) (P : LineProver) (κ : Coins) : Prop :=
  ∃ x, Accepts p c P κ x ∧ ResourceAccounting.Remote.Sample.pooled 6 (fun t : Fin 6 => received x.state t)
    (fun t : Fin 6 => min 1024 (received x.state t)) (P2Session.DELTA : ℚ) <
      ((∑ t : Fin 6, unanswered c p.notBeforeNs P κ x.state t : ℕ) : ℝ)

theorem unanswered_le (n : ℕ) (s : State) (t : ℕ) : unanswered c n P κ s t ≤ received s t :=
  (List.countP_le_length).trans (by simp)

/-- A run credited more than 8,224 bytes for each answered receipt exceeds the pooled bound (`credit_le`). -/
theorem exceeds_of_overcredits {p : P2Protocol.Params} : Overcredits p c P κ → Exceeds p c P κ := by
  rintro ⟨x, hx, e, out, prof, hk, ok, hover⟩
  obtain ⟨s, -, -, hs, -⟩ := relation_of_accept ok
  obtain rfl := replay_kept hx hk hs
  exact ⟨x, ⟨hx, e, out, prof, hk, ok⟩, not_le.1 fun le =>
    absurd (credit_le ok hs _ (fun t => unanswered_le _ _ t) le) (not_le.2 hover)⟩

theorem exceeds_congr {p : P2Protocol.Params} {κ' : Coins} (h : κ.Agree 6 6 κ') :
    Exceeds p c P κ ↔ Exceeds p c P κ' := by
  have hd : drive c.held p.notBeforeNs P κ order = drive c.held p.notBeforeNs P κ' order := order_blind h
  have hm : ∀ (s : State) (t : Fin 6), unanswered c p.notBeforeNs P κ s t = unanswered c p.notBeforeNs P κ' s t :=
    fun s t => congrArg (Verity.hits _) (funext fun u => propext (not_congr (answered_congr h t.isLt)))
  simp only [Exceeds, Accepts, hd, hm]

theorem pooled_words {b : ByteArray} (decoded : P2Protocol.decodeCommitment b = .ok c) (p : P2Protocol.Params)
    (P : LineProver) (extra : ℕ → ByteArray) :
    Verity.hits (Common.vectors coinLists) (fun v => Exceeds p c P (coinsOfWords extra (_root_.Constructions.PoUB.coinsOf v))) * 2 ^ 40 ≤
      (Common.vectors coinLists).length := by
  obtain ⟨width, hw, fits⟩ := fits_all c.held p.notBeforeNs P extra
  have hδ : ((P2Session.DELTA : ℚ) : ℝ) = 1 / 2 ^ 40 := by unfold P2Session.DELTA; push_cast; norm_num
  have count := pooled_count (S := schemeOf c width) (D := session c) (σ := strategyOf c p.notBeforeNs P extra width)
    (Cs := coinLists) (μ := missShare) missShare_nonneg rfl
    (fun t lt => by rw [lists_closing t lt]; exact sampler_misses _ _ _ _ rfl) (ε := 1 / 2 ^ 40) (by positivity)
  have : (Verity.hits (Common.vectors coinLists) (fun v => Exceeds p c P (coinsOfWords extra (_root_.Constructions.PoUB.coinsOf v))) : ℝ) ≤
      1 / 2 ^ 40 * (Common.vectors coinLists).length := by
    refine le_trans (Nat.cast_le.2 (Verity.hits.mono_mem _ fun v m h => ?_)) count
    obtain ⟨x, acc, big⟩ := h
    obtain ⟨yes, each⟩ := wrong_of_deployed decoded hw ((mem_vectors_iff _ _).1 m).1 lists_closing (coined_of_mem m)
      (fits v m) (fun t lt w hw => fits _ (mem_set m lt hw)) acc
    refine ⟨yes, ?_⟩
    have wle' : ∀ t : Fin 6, PoUB.wrong (schemeOf c width) (session c) (strategyOf c p.notBeforeNs P extra width)
        coinLists v t ≤ received x.state t := fun t => by
      rw [← (each t t.isLt).1]; exact (List.countP_le_length).trans (by simp)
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
/-- **The pooled bound, for any deployed prover.** COUNT over the attester's coins, for any one prover: the strings on which
the deployed check accepts the interaction's log while more receipts are unanswered than the pooled bound at `2^-40` of the
windows' sizes, are at most `2^-40` of all, once for the six windows. Its one hypothesis is of the input: the commitment is
one the verifier decoded. -/
theorem exceeds_point {b : ByteArray} (decoded : P2Protocol.decodeCommitment b = .ok c) (p : P2Protocol.Params)
    (P : LineProver) :
    (Finset.univ.filter fun κ : CoinString => Exceeds p c P κ.coins).card * 2 ^ 40 ≤ Fintype.card CoinString :=
  count_strings _ (fun _ _ h => exceeds_congr h) _ fun extra => pooled_words decoded p P extra

open Classical in
/-- **Equal windows, for any deployed prover.** COUNT over the attester's coins, for any one prover: the strings on which the
deployed check accepts the interaction's log, its six windows of one size `U ≥ 1,024`, while more than 0.4502511% of the
session's receipts are unanswered, are at most `2^-40` of all. Its one hypothesis is of the input: the commitment is one the
verifier decoded. -/
theorem deployed_point_even {b : ByteArray} (decoded : P2Protocol.decodeCommitment b = .ok c) (p : P2Protocol.Params)
    (P : LineProver) {U : ℕ} (hU : 1024 ≤ U) :
    (Finset.univ.filter fun κ : CoinString => ∃ x, Accepts p c P κ.coins x ∧ (∀ t : Fin 6, received x.state t = U) ∧
      4502511 / 1000000000 * ((∑ t : Fin 6, received x.state t : ℕ) : ℝ) <
        ((∑ t : Fin 6, unanswered c p.notBeforeNs P κ.coins x.state t : ℕ) : ℝ)).card * 2 ^ 40 ≤
      Fintype.card CoinString := by
  refine count_mono (fun κ => ?_) (exceeds_point decoded p P)
  rintro ⟨x, acc, even, many⟩
  refine ⟨x, acc, lt_of_le_of_lt ?_ many⟩
  simp only [even, min_eq_left hU, deltaR]
  simpa using Numbers.pooled_even_deployed U

open Classical in
/-- **The deployed point, for any deployed prover.** COUNT over the attester's coins, every string of six 64-byte
challenges and six closes, for any one prover: a function from the lines it has been sent to its next line, and to when
it sends it. The strings on which the deployed check accepts the interaction's log, while more than 2.71% of the
session's receipts are unanswered, are at most `2^-40` of all, once for the six windows. Its one hypothesis is of the
input: the commitment is one the verifier decoded. -/
theorem deployed_point {b : ByteArray} (decoded : P2Protocol.decodeCommitment b = .ok c) (p : P2Protocol.Params)
    (P : LineProver) :
    (Finset.univ.filter fun κ : CoinString => Cheats p c P 271 10000 κ.coins).card * 2 ^ 40 ≤ Fintype.card CoinString := by
  refine count_mono (fun κ => ?_) (exceeds_point decoded p P)
  rintro ⟨x, acc, many⟩
  refine ⟨x, acc, (Numbers.pooled_le_log 6 1024 _ (by norm_num) (deltaR ▸ Numbers.delta_pos)
    (deltaR ▸ Numbers.delta_le_one)).trans_lt ?_⟩
  rw [deltaR]
  refine (mul_le_mul_of_nonneg_right Numbers.anyShare_deployed.2.2 (by positivity)).trans_lt ?_
  have sum : ∀ f : ℕ → ℕ, ∑ t : Fin 6, f t = ((List.range 6).map f).sum := fun f => by
    rw [Fin.sum_univ_eq_sum_range f 6]; rfl
  rw [← Nat.cast_sum, sum, sum]
  have : (271 * ((List.range 6).map (received x.state)).sum : ℝ) <
    10000 * ((List.range 6).map (unanswered c p.notBeforeNs P κ.coins x.state)).sum := by exact_mod_cast many
  linarith

open Classical in
/-- **The deployed point on the evidence the prover relays.** COUNT over the attester's coins, for any one prover and any
evidence `e κ` it relays: the strings on which the deployed check accepts it, its close is not broken, and more than
2.71% of the receipts of the session it replays to are unanswered, are at most `2^-40` of all. `Signs`: the attester's
device signs its own log and nothing else under the session's key. -/
theorem relayed_point {b : ByteArray} (decoded : P2Protocol.decodeCommitment b = .ok c) (p : P2Protocol.Params)
    (P : LineProver) (e : CoinString → P2Protocol.Evidence) (S : CoinString → Closes)
    (hd : ∀ κ, Verity.Constructions.PoUB.Decoded (e κ).log) (hS : ∀ κ : CoinString, Signs p c P κ.coins (S κ)) :
    (Finset.univ.filter fun κ : CoinString => (∃ out prof, verify p c (e κ) = .accept out prof) ∧
      ¬ CloseBreak p c (S κ) (e κ) ∧ ∃ s, P2Protocol.replay p c (e κ) = .ok s ∧
        ManyWrong c p.notBeforeNs P κ.coins s 271 10000).card * 2 ^ 40 ≤ Fintype.card CoinString := by
  refine count_mono (fun κ => ?_) (deployed_point decoded p P)
  rintro ⟨⟨out, prof, ok⟩, hb, s, hs, many⟩
  obtain ⟨x, acc, hk⟩ := kept_of_close (hS κ) (hd κ) ok hb
  obtain rfl := replay_kept acc.1 hk hs
  exact ⟨x, acc, many⟩

open Classical in
/-- **The deployed credit, for any deployed prover.** COUNT over the attester's coins, every string of six 64-byte
challenges and six closes, for any one prover: the strings on which the deployed check accepts the interaction's log
while it credits more than 8,224 bytes for each answered receipt are at most `2^-40` of all, once for the six windows.
Its one hypothesis is of the input: the commitment is one the verifier decoded. -/
theorem credited_point {b : ByteArray} (decoded : P2Protocol.decodeCommitment b = .ok c) (p : P2Protocol.Params)
    (P : LineProver) :
    (Finset.univ.filter fun κ : CoinString => Overcredits p c P κ.coins).card * 2 ^ 40 ≤ Fintype.card CoinString :=
  count_mono (fun _ => exceeds_of_overcredits) (exceeds_point decoded p P)

open Classical in
/-- **The deployed credit on the evidence the prover relays.** COUNT over the attester's coins, for any one prover and any
evidence `e κ` it relays: the strings on which the deployed check accepts it, its close is not broken, and it credits
more than 8,224 bytes for each answered receipt of the session it replays to, are at most `2^-40` of all. `Signs`: the
attester's device signs its own log and nothing else under the session's key. -/
theorem relayed_credited_point {b : ByteArray} (decoded : P2Protocol.decodeCommitment b = .ok c) (p : P2Protocol.Params)
    (P : LineProver) (e : CoinString → P2Protocol.Evidence) (S : CoinString → Closes)
    (hd : ∀ κ, Verity.Constructions.PoUB.Decoded (e κ).log) (hS : ∀ κ : CoinString, Signs p c P κ.coins (S κ)) :
    (Finset.univ.filter fun κ : CoinString => ¬ CloseBreak p c (S κ) (e κ) ∧ ∃ out prof s,
      verify p c (e κ) = .accept out prof ∧ P2Protocol.replay p c (e κ) = .ok s ∧
        P2.UNIT_BYTES * answers c p.notBeforeNs P κ.coins s < out.qBytes).card * 2 ^ 40 ≤ Fintype.card CoinString := by
  refine count_mono (fun κ => ?_) (credited_point decoded p P)
  rintro ⟨hb, out, prof, s, ok, hs, over'⟩
  obtain ⟨x, acc, hk⟩ := kept_of_close (hS κ) (hd κ) ok hb
  obtain rfl := replay_kept acc.1 hk hs
  exact ⟨x, acc.1, e κ, out, prof, hk, ok, over'⟩

end Verity.Constructions.PoUB.Library
