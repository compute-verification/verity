module

public import Proofs.Veil.Code
public import Mathlib.Data.Fin.VecNotation
import Proofs.Core.Game.Basic
import Proofs.Core.Game.Coins
import Proofs.Core.Game.Prob

/-!
# VEIL's inner proof

VEIL commits to its pads `h` before the first masked value, with a Reed–Solomon code (`PadCode`) over `(h ‖ pad_h)` and
`(mu ‖ pad_mu)`. Every check the verifier would make on the masked transcript becomes an affine form in `h` (`Lin`), and
the inner proof shows they all vanish:

1. `ε` ← V; P sends `ρ, σ` (the sacrifice's two openings);
2. `γ` ← V (one coin per row); both sides form the batch `(c, t)`; P sends `τ = ⟨c, mu⟩`;
3. `β` ← V; P sends `y = (h ‖ pad_h) + β·(mu ‖ pad_mu)`;
4. `q` query words ← V, each read as a position; V accepts iff `⟨c, y[..s]⟩ = t + βτ` and
   `C(y)_j = C_h[j] + β·C_mu[j]` at every queried `j`.

`inner_sound`: unless some message within relative distance `δ` of `C_h` has every row vanish at its pads and
`h_ab = h_fa·h_fb` (`InnerGood`), the verifier accepts with probability at most `C.error δ = (N + 3)/|F| + (1 − δ)^q`:

* if `C_h, C_mu` are jointly `δ`-close to the code, the decoded pads fail some row; the sacrifice (`ε`), the batch (`γ`)
  and `β` each miss with probability at most `1/|F|`, and then any `y` but the decoded one disagrees with
  `C_h + β·C_mu` on more than a `δ` fraction of positions;
* if not, BCIKS20 makes `C_h + β·C_mu` `δ`-far from the code except with probability `N/|F|`, and then every `y` fails a
  query with probability at least `δ`.
-/

@[expose] public section

namespace Veil

open Verity Verity.Game
open scoped ENNReal NNReal

variable {F : Type} [Field F]

/-! ## The rows and the batch -/

/-- An affine form `Σ_i coef_i·h_i + const` in the pads. -/
structure Lin (F : Type) (s : ℕ) where
  coef : Fin s → F
  const : F

/-- The form's value at the pads `h`. -/
def Lin.eval {s : ℕ} (ℓ : Lin F s) (h : Fin s → F) : F := ∑ i, ℓ.coef i * h i + ℓ.const

/-- The pad indices the sacrifice reads: the product `h_ab = h_fa·h_fb` it binds and the sacrificed triple
`x, y, w = x·y`. -/
structure Triple (s : ℕ) where
  fa : Fin s
  fb : Fin s
  ab : Fin s
  tx : Fin s
  ty : Fin s
  tw : Fin s

/-- The sacrifice's three rows at the coin `ε` and the prover's `ρ, σ`:
`ε h_fa + h_tx + ρ`, `h_fb + h_ty + σ`, `ε h_ab + h_tw + σ h_tx + ρ h_ty + ρσ`. -/
def tripleRows {s : ℕ} (tr : Triple s) (ε ρ σ : F) : Fin 3 → Lin F s :=
  ![⟨Pi.single tr.fa ε + Pi.single tr.tx 1, ρ⟩,
    ⟨Pi.single tr.fb 1 + Pi.single tr.ty 1, σ⟩,
    ⟨Pi.single tr.ab ε + Pi.single tr.tw 1 + Pi.single tr.tx σ + Pi.single tr.ty ρ, ρ * σ⟩]

/-- The batch's coefficient vector `c = Σ_k γ_k·coef_k`. -/
def batchCoef {s n : ℕ} (γ : Fin n → F) (R : Fin n → Lin F s) : Fin s → F :=
  fun i => ∑ k, γ k * (R k).coef i

/-- The batch's target `t = −Σ_k γ_k·const_k`, so that `⟨c, h⟩ = t` iff `Σ_k γ_k·R_k(h) = 0`. -/
def batchT {s n : ℕ} (γ : Fin n → F) (R : Fin n → Lin F s) : F := -∑ k, γ k * (R k).const

/-! ## The pads code -/

/-- The pads commitment: a Reed–Solomon code of length `N` over `dom` on `s` pads and `nP` random padding symbols, with
`q` queries at positions `pos`. -/
structure PadCode (F : Type) (s : ℕ) where
  N : ℕ
  dom : Fin N ↪ F
  nP : ℕ
  q : ℕ
  pos : F → Fin N

/-- Query positions are no likelier than uniform, the code fits, and the analysis radius `δ` is within the
unique-decoding radius, so the inner proof names one pad vector. -/
structure PadCode.Valid [Fintype F] [DecidableEq F] {s : ℕ} (C : PadCode F s) (δ : ℝ≥0) : Prop where
  uniform : ∀ D : Finset (Fin C.N), prCoin (fun x => C.pos x ∈ D) ≤ (D.card : ℝ≥0∞) / C.N
  fits : s + C.nP ≤ C.N
  unique : δ ≤ Code.relativeUniqueDecodingRadius (ReedSolomon.code C.dom (s + C.nP) : Set (Fin C.N → F))

/-- The inner proof's soundness error at radius `δ`, for pads words of length `N` and `q` queries: BCIKS20's `N/|F|`
(or the sacrifice, the batch and `β`, `1/|F|` each) plus `q` queries at distance `δ`. -/
noncomputable def εInner (N : ℕ) (F : Type) [Fintype F] (q : ℕ) (δ : ℝ≥0) : ℝ≥0∞ :=
  (N + 3 : ℝ≥0∞) / Fintype.card F + ((1 - δ : ℝ≥0) : ℝ≥0∞) ^ q

/-- The inner proof's soundness error over the pads code `C`. -/
noncomputable def PadCode.error [Fintype F] {s : ℕ} (C : PadCode F s) (δ : ℝ≥0) : ℝ≥0∞ := εInner C.N F C.q δ

/-! ## The inner proof -/

/-- The verifier's final check: the batched constraint on `y`'s pads, and `C(y)_j = C_h[j] + β·C_mu[j]` at
every queried position. -/
def innerCheck {N : ℕ} (dom : Fin N ↪ F) {s nP q : ℕ} (pos : F → Fin N) {nA : ℕ} (rows : Fin nA → Lin F s)
    (tr : Triple s) (Ch Cμ : Fin N → F) (ε : F) (ρσ : F × F) (γ : Fin (nA + 3) → F) (τ β : F)
    (y : Fin (s + nP) → F) (w : Fin q → F) : Prop :=
  let R := Fin.append rows (tripleRows tr ε ρσ.1 ρσ.2)
  (∑ i, batchCoef γ R i * head y i = batchT γ R + β * τ) ∧
    ∀ j, enc dom y (pos (w j)) = Ch (pos (w j)) + β * Cμ (pos (w j))

instance instDecidableInnerCheckOfDecidableEq [DecidableEq F] {N : ℕ} (dom : Fin N ↪ F) {s nP q : ℕ} (pos : F → Fin N) {nA : ℕ}
    (rows : Fin nA → Lin F s) (tr : Triple s) (Ch Cμ : Fin N → F) (ε : F) (ρσ : F × F) (γ : Fin (nA + 3) → F)
    (τ β : F) (y : Fin (s + nP) → F) (w : Fin q → F) :
    Decidable (innerCheck dom pos rows tr Ch Cμ ε ρσ γ τ β y w) := by
  unfold innerCheck
  infer_instance

/-- **The inner proof** on the rows `rows` (every row but the sacrifice's three, fixed by the transcript before it)
and the sacrifice's indices `tr`, against the committed pads words `Ch, Cμ`. -/
def innerGame [Fintype F] [DecidableEq F] {s : ℕ} (C : PadCode F s) {nA : ℕ} (rows : Fin nA → Lin F s)
    (tr : Triple s) (Ch Cμ : Fin C.N → F) : Game Bool := do
  let ε ← draw F
  let ρσ ← recv (F × F)
  let γ ← draw (Fin (nA + 3) → F)
  let τ ← recv F
  let β ← draw F
  let y ← recv (Fin (s + C.nP) → F)
  let w ← draw (Fin C.q → F)
  pure (decide (innerCheck C.dom C.pos rows tr Ch Cμ ε ρσ γ τ β y w))

/-- What the inner proof establishes: some pads message within relative distance `δ` of the committed word `Ch` has
pads at which every row vanishes, and its product pad is the product, `h_ab = h_fa·h_fb`. -/
def InnerGood [DecidableEq F] {s : ℕ} (C : PadCode F s) {nA : ℕ} (rows : Fin nA → Lin F s) (tr : Triple s)
    (δ : ℝ≥0) (Ch : Fin C.N → F) : Prop :=
  ∃ m : Fin (s + C.nP) → F, Agree δ Ch (enc C.dom m) ∧ (∀ k, (rows k).eval (head m) = 0) ∧
    head m tr.ab = head m tr.fa * head m tr.fb

/-! ## Rows -/

theorem sum_single_mul {s : ℕ} (i : Fin s) (a : F) (h : Fin s → F) :
    ∑ j, (Pi.single i a : Fin s → F) j * h j = a * h i := by
  rw [Finset.sum_eq_single i (fun j _ hj => by simp [hj]) (by simp)]
  simp

theorem tripleRows_eval_zero {s : ℕ} (tr : Triple s) (ε ρ σ : F) (h : Fin s → F) :
    (tripleRows tr ε ρ σ 0).eval h = ε * h tr.fa + h tr.tx + ρ := by
  simp only [tripleRows, Lin.eval, Matrix.cons_val_zero, Pi.add_apply, add_mul,
    Finset.sum_add_distrib, sum_single_mul, one_mul]

theorem tripleRows_eval_one {s : ℕ} (tr : Triple s) (ε ρ σ : F) (h : Fin s → F) :
    (tripleRows tr ε ρ σ 1).eval h = h tr.fb + h tr.ty + σ := by
  simp only [tripleRows, Lin.eval, Matrix.cons_val_one, Matrix.cons_val_zero, Pi.add_apply,
    add_mul, Finset.sum_add_distrib, sum_single_mul, one_mul]

theorem tripleRows_eval_two {s : ℕ} (tr : Triple s) (ε ρ σ : F) (h : Fin s → F) :
    (tripleRows tr ε ρ σ 2).eval h =
      ε * h tr.ab + h tr.tw + σ * h tr.tx + ρ * h tr.ty + ρ * σ := by
  simp [tripleRows, Lin.eval, add_mul, Finset.sum_add_distrib, sum_single_mul]

/-- **The sacrifice.** Where the `ρ` and `σ` rows vanish, the sacrifice row is `ε·(h_ab + h_fa h_fb) + (h_tw − h_tx h_ty)`
(in characteristic 2, `ε·δ₁ + δ₂` for the two products' errors). -/
theorem sacrifice_eq {s : ℕ} (tr : Triple s) (ε ρ σ : F) (h : Fin s → F)
    (h0 : (tripleRows tr ε ρ σ 0).eval h = 0) (h1 : (tripleRows tr ε ρ σ 1).eval h = 0) :
    (tripleRows tr ε ρ σ 2).eval h =
      ε * (h tr.ab + h tr.fa * h tr.fb) + (h tr.tw - h tr.tx * h tr.ty) := by
  rw [tripleRows_eval_zero] at h0
  rw [tripleRows_eval_one] at h1
  rw [tripleRows_eval_two]
  linear_combination (h tr.ty + σ) * h0 - ε * h tr.fa * h1

/-- The batched check at the pads `h` is the `γ`-combination of the rows at `h`. -/
theorem batch_eval {s n : ℕ} (γ : Fin n → F) (R : Fin n → Lin F s) (h : Fin s → F) :
    ∑ i, batchCoef γ R i * h i - batchT γ R = ∑ k, γ k * (R k).eval h := by
  simp only [batchCoef, batchT, Lin.eval, Finset.sum_mul, sub_neg_eq_add, mul_add,
    Finset.sum_add_distrib, Finset.mul_sum]
  rw [Finset.sum_comm]
  congr 1
  refine Finset.sum_congr rfl fun k _ => Finset.sum_congr rfl fun i _ => ?_
  ring

/-! ## Soundness -/

section Sound

variable [Fintype F] [DecidableEq F]

open Code ProximityGap

omit [Field F] [DecidableEq F] in
/-- `q` independent query words land in the positions satisfying `P` with probability at most `(|P|/N)^q`. -/
theorem prCoin_queries_le {N q : ℕ} (pos : F → Fin N)
    (hpos : ∀ D : Finset (Fin N), prCoin (fun x => pos x ∈ D) ≤ (D.card : ℝ≥0∞) / N)
    (P : Fin N → Prop) [DecidablePred P] :
    prCoin (fun w : Fin q → F => ∀ j, P (pos (w j))) ≤
      (((Finset.univ.filter P).card : ℝ≥0∞) / N) ^ q := by
  rw [prCoin_forall_fin q (fun _ x => P (pos x))]
  calc ∏ _j : Fin q, prCoin (fun x => P (pos x))
      ≤ ∏ _j : Fin q, (((Finset.univ.filter P).card : ℝ≥0∞) / N) :=
        Finset.prod_le_prod fun _ _ =>
          (prCoin_mono (q := fun x => pos x ∈ Finset.univ.filter P)
            fun x hx => Finset.mem_filter.2 ⟨Finset.mem_univ _, hx⟩).trans (hpos (Finset.univ.filter P))
    _ = _ := by rw [Finset.prod_const, Finset.card_univ, Fintype.card_fin]

omit [DecidableEq F] in
/-- **The queries.** If `C(y)` agrees with `Ch + β·Cμ` on at most `(1 − δ)·N` positions, a check that needs every query
to land on an agreeing position passes with probability at most `(1 − δ)^q`. -/
theorem value_queries_le {N L q : ℕ} [NeZero N] (dom : Fin N ↪ F) (pos : F → Fin N)
    (hpos : ∀ D : Finset (Fin N), prCoin (fun x => pos x ∈ D) ≤ (D.card : ℝ≥0∞) / N) (δ : ℝ≥0)
    (y : Fin L → F) (Ch Cμ : Fin N → F) (β : F) (acc : (Fin q → F) → Prop) [DecidablePred acc]
    (hacc : ∀ w, acc w → ∀ j, enc dom y (pos (w j)) = Ch (pos (w j)) + β * Cμ (pos (w j)))
    [DecidableEq F]
    (hfar : (((Finset.univ.filter fun j => enc dom y j = Ch j + β * Cμ j).card : ℕ) : ℝ≥0) ≤ (1 - δ) * N) :
    value (· = true) (Game.coin (Fin q → F) fun w => .ret (decide (acc w))) ≤
      ((1 - δ : ℝ≥0) : ℝ≥0∞) ^ q := by
  rw [value_coin_ret]
  refine (prCoin_mono fun w hw => hacc w (of_decide_eq_true hw)).trans ?_
  refine (prCoin_queries_le pos hpos (fun j => enc dom y j = Ch j + β * Cμ j)).trans ?_
  gcongr
  rw [ENNReal.div_le_iff (by simp [NeZero.ne N]) (by simp)]
  exact_mod_cast hfar

/-- A check that never passes. -/
theorem value_coin_ret_false {C : Type} [Fintype C] [Nonempty C] (acc : C → Prop) [DecidablePred acc]
    (h : ∀ c, ¬ acc c) : value (· = true) (Game.coin C fun c => .ret (decide (acc c))) ≤ 0 := by
  rw [value_coin_ret]
  refine (prCoin_mono fun c hc => h c (of_decide_eq_true hc)).trans (le_of_eq prCoin_false)

omit [Field F] [DecidableEq F] in
theorem εInner_caseA {s : ℕ} (C : PadCode F s) (δ : ℝ≥0) :
    1 / (Fintype.card F : ℝ≥0∞) + (1 / Fintype.card F + (1 / Fintype.card F + ((1 - δ : ℝ≥0) : ℝ≥0∞) ^ C.q)) ≤
      C.error δ := by
  unfold PadCode.error εInner
  rw [← add_assoc, ← add_assoc, ENNReal.div_add_div_same, ENNReal.div_add_div_same]
  refine add_le_add_left (ENNReal.div_le_div_right ?_ _) _
  calc (1 + 1 + 1 : ℝ≥0∞) = 3 := by norm_num
    _ ≤ (C.N : ℝ≥0∞) + 3 := le_add_self

omit [Field F] [DecidableEq F] in
theorem εInner_caseB {s : ℕ} (C : PadCode F s) (δ : ℝ≥0) :
    0 + (0 + ((C.N : ℝ≥0∞) / Fintype.card F + ((1 - δ : ℝ≥0) : ℝ≥0∞) ^ C.q)) ≤ C.error δ := by
  unfold PadCode.error εInner
  rw [zero_add, zero_add]
  gcongr
  exact le_self_add

theorem innerGame_eq {s : ℕ} (C : PadCode F s) {nA : ℕ} (rows : Fin nA → Lin F s) (tr : Triple s)
    (Ch Cμ : Fin C.N → F) :
    innerGame C rows tr Ch Cμ =
      .coin F fun ε => .send (F × F) fun ρσ => .coin (Fin (nA + 3) → F) fun γ => .send F fun τ =>
        .coin F fun β => .send (Fin (s + C.nP) → F) fun y => .coin (Fin C.q → F) fun w =>
          .ret (decide (innerCheck C.dom C.pos rows tr Ch Cμ ε ρσ γ τ β y w)) := rfl

/-- **The coin `β` and the queries, decoded case.** The words `Ch, Cμ` agree with the codewords `C(mh), C(mμ)` on `S`, and
the batch at `mh`'s pads is nonzero (`hD`). Except for one `β`, the decoded answer `mh + β·mμ` fails the batched check,
and every other `y` disagrees with `Ch + β·Cμ` on more than `δN` positions. -/
theorem step_beta_close [CharP F 2] {s : ℕ} (C : PadCode F s) [NeZero C.N]
    (hpos : ∀ D : Finset (Fin C.N), prCoin (fun x => C.pos x ∈ D) ≤ (D.card : ℝ≥0∞) / C.N)
    {nA : ℕ} (rows : Fin nA → Lin F s) (tr : Triple s) (Ch Cμ : Fin C.N → F) (δ : ℝ≥0) (hL : s + C.nP ≤ C.N)
    (hδ1 : δ ≤ 1) (hud : 2 * (δ : ℝ) * C.N ≤ C.N - (s + C.nP : ℕ))
    (S : Finset (Fin C.N)) (hSr : (1 - (δ : ℝ)) * C.N ≤ S.card) (mh mμ : Fin (s + C.nP) → F)
    (hSh : ∀ j ∈ S, enc C.dom mh j = Ch j) (hSμ : ∀ j ∈ S, enc C.dom mμ j = Cμ j)
    (ε : F) (ρσ : F × F) (γ : Fin (nA + 3) → F)
    (hD : ∑ i, batchCoef γ (Fin.append rows (tripleRows tr ε ρσ.1 ρσ.2)) i * head mh i -
      batchT γ (Fin.append rows (tripleRows tr ε ρσ.1 ρσ.2)) ≠ 0) :
    value (· = true) (.send F fun τ => .coin F fun β => .send (Fin (s + C.nP) → F) fun y =>
        .coin (Fin C.q → F) fun w => .ret (decide (innerCheck C.dom C.pos rows tr Ch Cμ ε ρσ γ τ β y w))) ≤
      1 / Fintype.card F + ((1 - δ : ℝ≥0) : ℝ≥0∞) ^ C.q := by
  obtain ⟨N, dom, nP, q, pos⟩ := C
  dsimp only at *
  classical
  rw [value_send]
  refine iSup_le fun τ => ?_
  set R := Fin.append rows (tripleRows tr ε ρσ.1 ρσ.2) with hR
  set c := batchCoef γ R with hc
  set t := batchT γ R with ht
  refine value_coin_le (· = true) F _
    (fun β => (∑ i, c i * head mh i - t) + β * (∑ i, c i * head mμ i - τ) = 0) _ _ ?_ ?_
  · by_cases he : ∑ i, c i * head mμ i - τ = 0
    · refine ((prCoin_mono fun β hβ => hD ?_).trans (le_of_eq prCoin_false)).trans zero_le
      rw [he, mul_zero, add_zero] at hβ
      exact hβ
    · exact (prCoin_mono (q := fun β => (∑ i, c i * head mμ i - τ) * β + (∑ i, c i * head mh i - t) = 0)
        fun β hβ => by linear_combination hβ).trans (prCoin_linear_le _ _ he)
  intro β hβ
  rw [value_send]
  refine iSup_le fun y => ?_
  by_cases hB : ∑ i, c i * head y i = t + β * τ
  · -- `y` passes the batched check, so it is not the decoded `mh + β·mμ`.
    have hne : y ≠ fun i => mh i + β * mμ i := by
      rintro rfl
      apply hβ
      have : ∑ i, c i * (head mh i + β * head mμ i) = t + β * τ := hB
      simp only [mul_add, Finset.sum_add_distrib] at this
      rw [show ∑ i, c i * (β * head mμ i) = β * ∑ i, c i * head mμ i by
        rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun i _ => by ring] at this
      linear_combination this
    refine value_queries_le dom pos hpos δ y Ch Cμ β _ (fun w hw => hw.2) ?_
    set P := Finset.univ.filter fun j => enc dom y j = Ch j + β * Cμ j with hP
    have hPS : (P ∩ S).card < s + nP := by
      by_contra hge
      push Not at hge
      apply hne
      apply enc_injective dom hL
      rw [enc_add_mul]
      refine ReedSolomon.eq_of_agree_of_card_le (enc_mem dom y)
        ((ReedSolomon.code dom (s + nP)).add_mem (enc_mem dom mh)
          ((ReedSolomon.code dom (s + nP)).smul_mem β (enc_mem dom mμ))) hge fun j hj => ?_
      obtain ⟨hjP, hjS⟩ := Finset.mem_inter.1 hj
      rw [(Finset.mem_filter.1 hjP).2]
      simp [hSh j hjS, hSμ j hjS]
    have hPd : (P \ S).card ≤ N - S.card := by
      calc (P \ S).card ≤ (Finset.univ \ S).card :=
            Finset.card_le_card (Finset.sdiff_subset_sdiff (Finset.subset_univ _) le_rfl)
        _ = N - S.card := by
            rw [Finset.card_sdiff_of_subset (Finset.subset_univ _), Finset.card_univ, Fintype.card_fin]
    have hSN : S.card ≤ N := by simpa using Finset.card_le_univ S
    have hsum := Finset.card_inter_add_card_sdiff P S
    apply card_le_of_real hδ1
    have h1 : (P.card : ℝ) + 1 ≤ (s + nP : ℕ) + (N - S.card : ℝ) := by
      have : P.card + 1 ≤ (s + nP) + (N - S.card) := by omega
      have h' : ((P.card + 1 : ℕ) : ℝ) ≤ ((s + nP + (N - S.card) : ℕ) : ℝ) := by exact_mod_cast this
      push_cast [Nat.cast_sub hSN] at h'
      push_cast
      linarith
    nlinarith
  · exact (value_coin_ret_false _ fun w hw => hB hw.1).trans zero_le

/-- **Decoded case.** The words are jointly `δ`-close to the code, so the decoded pads fail a row or the product: the
sacrifice's `ε`, the batch's `γ` and `β` each leave that visible except with probability `1/|F|`. -/
theorem inner_close [CharP F 2] {s : ℕ} (C : PadCode F s) [NeZero C.N]
    (hpos : ∀ D : Finset (Fin C.N), prCoin (fun x => C.pos x ∈ D) ≤ (D.card : ℝ≥0∞) / C.N)
    {nA : ℕ} (rows : Fin nA → Lin F s) (tr : Triple s) (Ch Cμ : Fin C.N → F) (δ : ℝ≥0) (hL : s + C.nP ≤ C.N)
    (hδ1 : δ ≤ 1) (hud : 2 * (δ : ℝ) * C.N ≤ C.N - (s + C.nP : ℕ))
    (hJ : jointAgreement (ReedSolomon.code C.dom (s + C.nP) : Set (Fin C.N → F)) δ ![Ch, Cμ])
    (h : ¬ InnerGood C rows tr δ Ch) :
    value (· = true) (innerGame C rows tr Ch Cμ) ≤ C.error δ := by
  obtain ⟨N, dom, nP, q, pos⟩ := C
  dsimp only at *
  classical
  rw [innerGame_eq]
  obtain ⟨S, hS, v, hv⟩ := hJ
  obtain ⟨mh, hmh⟩ := exists_enc dom (hv 0).1
  obtain ⟨mμ, hmμ⟩ := exists_enc dom (hv 1).1
  have hSh : ∀ j ∈ S, enc dom mh j = Ch j := fun j hj => by
    have := (Finset.mem_filter.1 ((hv 0).2 hj)).2
    rw [hmh]
    simpa using this
  have hSμ : ∀ j ∈ S, enc dom mμ j = Cμ j := fun j hj => by
    have := (Finset.mem_filter.1 ((hv 1).2 hj)).2
    rw [hmμ]
    simpa using this
  have hS' : (1 - δ) * (N : ℝ≥0) ≤ S.card := by simpa using hS
  have hSr := real_le_of_card hδ1 hS'
  set hh := head mh with hhh
  have hfail : ¬ ((∀ k, (rows k).eval hh = 0) ∧ hh tr.ab = hh tr.fa * hh tr.fb) := fun hg =>
    h ⟨mh, ⟨S, hS', fun j hj => (hSh j hj).symm⟩, hg⟩
  refine le_trans ?_ (εInner_caseA ⟨N, dom, nP, q, pos⟩ δ)
  -- The sacrifice's coin `ε`.
  refine value_coin_le (· = true) F _ (fun ε => (∀ k, (rows k).eval hh = 0) ∧
      hh tr.ab ≠ hh tr.fa * hh tr.fb ∧
      (hh tr.ab + hh tr.fa * hh tr.fb) * ε + (hh tr.tw - hh tr.tx * hh tr.ty) = 0) _ _ ?_ ?_
  · by_cases hc : (∀ k, (rows k).eval hh = 0) ∧ hh tr.ab ≠ hh tr.fa * hh tr.fb
    · have ha : hh tr.ab + hh tr.fa * hh tr.fb ≠ 0 := fun h0 =>
        hc.2 (by rw [eq_neg_of_add_eq_zero_left h0, CharTwo.neg_eq])
      exact (prCoin_mono fun ε hε => hε.2.2).trans (prCoin_linear_le _ _ ha)
    · exact ((prCoin_mono fun ε hε => hc ⟨hε.1, hε.2.1⟩).trans (le_of_eq prCoin_false)).trans zero_le
  intro ε hε
  rw [value_send]
  refine iSup_le fun ρσ => ?_
  have hrow : ∃ k, (Fin.append rows (tripleRows tr ε ρσ.1 ρσ.2) k).eval hh ≠ 0 := by
    by_contra hall
    push Not at hall
    have h1 : ∀ k, (rows k).eval hh = 0 := fun k => by
      simpa [Fin.append_left] using hall (Fin.castAdd 3 k)
    have ht : ∀ i : Fin 3, (tripleRows tr ε ρσ.1 ρσ.2 i).eval hh = 0 := fun i => by
      simpa [Fin.append_right] using hall (Fin.natAdd nA i)
    have hsac := sacrifice_eq tr ε ρσ.1 ρσ.2 hh (ht 0) (ht 1)
    rw [ht 2] at hsac
    have hab : hh tr.ab ≠ hh tr.fa * hh tr.fb := fun hab => hfail ⟨h1, hab⟩
    exact hε ⟨h1, hab, by linear_combination -hsac⟩
  obtain ⟨k₀, hk₀⟩ := hrow
  -- The batch's coins `γ`.
  refine value_coin_le (· = true) (Fin (nA + 3) → F) _
    (fun γ => ∑ k, γ k * (Fin.append rows (tripleRows tr ε ρσ.1 ρσ.2) k).eval hh = 0)
    (1 / Fintype.card F) _
    (prCoin_batch_le (fun k => (Fin.append rows (tripleRows tr ε ρσ.1 ρσ.2) k).eval hh) k₀ hk₀)
    fun γ hγ => ?_
  refine step_beta_close ⟨N, dom, nP, q, pos⟩ hpos rows tr Ch Cμ δ hL hδ1 hud S hSr mh mμ hSh hSμ ε ρσ γ ?_
  rw [batch_eval]
  exact hγ

/-- **Far case.** The words are not jointly `δ`-close to the code: by BCIKS20, `Ch + β·Cμ` is `δ`-far from it except
with probability `N/|F|`, and then every `y` fails a query with probability at least `δ`. -/
theorem inner_far {s : ℕ} (C : PadCode F s) [NeZero C.N]
    (hpos : ∀ D : Finset (Fin C.N), prCoin (fun x => C.pos x ∈ D) ≤ (D.card : ℝ≥0∞) / C.N)
    {nA : ℕ} (rows : Fin nA → Lin F s) (tr : Triple s) (Ch Cμ : Fin C.N → F) (δ : ℝ≥0)
    (hδ : δ ≤ relativeUniqueDecodingRadius (ReedSolomon.code C.dom (s + C.nP) : Set (Fin C.N → F)))
    (hJ : ¬ jointAgreement (ReedSolomon.code C.dom (s + C.nP) : Set (Fin C.N → F)) δ ![Ch, Cμ]) :
    value (· = true) (innerGame C rows tr Ch Cμ) ≤ C.error δ := by
  obtain ⟨N, dom, nP, q, pos⟩ := C
  dsimp only at *
  classical
  rw [innerGame_eq]
  refine le_trans ?_ (εInner_caseB ⟨N, dom, nP, q, pos⟩ δ)
  refine value_coin_le (· = true) F _ (fun _ => False) 0 _ (le_of_eq prCoin_false) fun ε _ => ?_
  rw [value_send]
  refine iSup_le fun ρσ => ?_
  refine value_coin_le (· = true) (Fin (nA + 3) → F) _ (fun _ => False) 0 _ (le_of_eq prCoin_false)
    fun γ _ => ?_
  rw [value_send]
  refine iSup_le fun τ => ?_
  refine value_coin_le (· = true) F _
    (fun β => ∃ v ∈ ReedSolomon.code dom (s + nP), Agree δ (fun j => Ch j + β * Cμ j) v) _ _
    (prCoin_close_le dom δ hδ ![Ch, Cμ] hJ) ?_
  intro β hβ
  rw [value_send]
  refine iSup_le fun y => ?_
  refine value_queries_le dom pos hpos δ y Ch Cμ β _ (fun w hw => hw.2) ?_
  by_contra hlt
  push Not at hlt
  exact hβ ⟨enc dom y, enc_mem dom y, _, hlt.le, fun j hj => ((Finset.mem_filter.1 hj).2).symm⟩

/-- **The inner proof is sound.** Against committed pads words `Ch, Cμ`, unless some pads message within relative
distance `δ` of `Ch` has every row vanish at its pads and `h_ab = h_fa·h_fb`, the verifier accepts with probability at
most `C.error δ`. -/
theorem inner_sound [CharP F 2] {s : ℕ} (C : PadCode F s) [NeZero (s + C.nP)] (δ : ℝ≥0) (hC : C.Valid δ)
    {nA : ℕ} (rows : Fin nA → Lin F s) (tr : Triple s) (Ch Cμ : Fin C.N → F) (h : ¬ InnerGood C rows tr δ Ch) :
    value (· = true) (innerGame C rows tr Ch Cμ) ≤ C.error δ := by
  obtain ⟨hpos, hL, hδ⟩ := hC
  have : NeZero C.N := ⟨by have := NeZero.ne (s + C.nP); omega⟩
  have hud := udr_bound C.dom hL δ hδ
  have hNpos : (0 : ℝ) < C.N := by exact_mod_cast Nat.pos_of_ne_zero (NeZero.ne C.N)
  have hδ1 : δ ≤ 1 := by
    rw [← NNReal.coe_le_coe, NNReal.coe_one]
    nlinarith
  by_cases hJ : jointAgreement (ReedSolomon.code C.dom (s + C.nP) : Set (Fin C.N → F)) δ ![Ch, Cμ]
  · exact inner_close C hpos rows tr Ch Cμ δ hL hδ1 (by exact_mod_cast hud) hJ h
  · exact inner_far C hpos rows tr Ch Cμ δ hδ hJ

end Sound

end Veil
