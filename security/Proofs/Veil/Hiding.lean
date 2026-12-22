module

public import Proofs.Veil.Sound
public import Mathlib.Probability.ProbabilityMassFunction.Constructions
public import Mathlib.Probability.Distributions.Uniform
public import Mathlib.LinearAlgebra.Lagrange

/-!
# VEIL hides: special honest-verifier zero knowledge of one masked repetition

The observations are what the verifier of one masked repetition sees, at verifier coins fixed in advance:

* the masked phase's messages (`msgs`, each algebraic message `v + h` under its pad);
* the inner proof's messages: the sacrifice's openings `ρ, σ`, the batch's `τ`, the combined word `y`;
* the pads words `Ch = enc(h ‖ pad_h)` and `Cμ = enc(mu ‖ pad_mu)` at the queried positions only. `veil` sends the words
  whole, the oracle idealization of their commitment that soundness analyzes; a verifier reads only the queried entries.

At `β = 0`, `y = (h ‖ pad_h)` would carry the pads in the clear, so the honest prover refuses: it sends `ρ, σ, τ` and
nothing after `β` (`InnerView`'s `none`). That coin is public, so the simulator refuses at exactly that coin.

* `innerProver`, `innerSim`: the honest inner proof's view and the simulator's, as functions of a uniform tape. The
  simulator reads the public rows, the sacrifice's indices, the code and the coins; never the pads.
* `inner_shvzk`: at **every** coin vector, the two views have the same distribution.
* `innerProver_accepts`: the honest messages pass the verifier's check at every coin.
* `veil_shvzk`: the whole masked repetition, given the masked phase's own hiding (`hmsgs`), its obligation as `Coupled` is
  soundness's. `otp` discharges it for a phase that sends `v + h` on freely drawn pads.
* `veil_real_eq`: the real view is the simulator's kernel (`innerSimK`) on the real masked messages, so the inner proof
  adds no distance: `veil_shvzk_close` carries any total-variation distance `ε` of the masked messages (`Close`) to the
  whole view, through `Close.bind`.
* `PadCode.Hiding`: `q ≤ nP` and no evaluation point is `0`; then every coin's queries hide (`PadCode.hides`).
-/

@[expose] public section

namespace Veil

open scoped ENNReal

variable {F : Type} [Field F]

/-! ## Uniform distributions under bijections -/

/-- A bijection of a finite type keeps the uniform distribution. -/
theorem uniform_map_bijective {α : Type} [Fintype α] [Nonempty α] (e : α → α) (he : Function.Bijective e) :
    (PMF.uniformOfFintype α).map e = PMF.uniformOfFintype α := by
  classical
  set E := Equiv.ofBijective e he
  ext b
  rw [PMF.map_apply, tsum_eq_single (E.symm b)]
  · have hb : e (E.symm b) = b := E.apply_symm_apply b
    simp [hb]
  · intro a ha
    have : b ≠ e a := fun hb => ha (by
      rw [hb]
      exact (E.symm_apply_apply a).symm)
    simp [this]

/-- Binds that agree on the support are equal. -/
theorem bind_congr_support {α β : Type} (p : PMF α) {f g : α → PMF β} (h : ∀ a ∈ p.support, f a = g a) :
    p.bind f = p.bind g := by
  ext b
  simp only [PMF.bind_apply]
  refine tsum_congr fun a => ?_
  by_cases ha : a ∈ p.support
  · rw [h a ha]
  · rw [(PMF.apply_eq_zero_iff p a).2 ha, zero_mul, zero_mul]

/-- Two views that are one function of a uniform tape up to a bijection of the tape have the same distribution. -/
theorem uniform_map_eq_of_comp {α V : Type} [Fintype α] [Nonempty α] (real sim : α → V) (e : α → α)
    (he : Function.Injective e) (h : ∀ t, real t = sim (e t)) :
    (PMF.uniformOfFintype α).map real = (PMF.uniformOfFintype α).map sim := by
  rw [show real = sim ∘ e from funext h, ← PMF.map_comp,
    uniform_map_bijective e (Finite.injective_iff_bijective.1 he)]

/-- **A one-time pad.** Pads drawn uniformly make `v + h` uniform, whatever `v`. -/
theorem otp {ι : Type} [Fintype ι] [DecidableEq ι] [Fintype F] [DecidableEq F] (v : ι → F) :
    (PMF.uniformOfFintype (ι → F)).map (v + ·) = PMF.uniformOfFintype (ι → F) :=
  uniform_map_bijective _ (add_right_injective v).bijective_of_finite

/-! ## The sacrifice's pads -/

/-- The sacrifice's three pads are distinct, and distinct from the product's three. -/
structure Triple.Apart {s : ℕ} (tr : Triple s) : Prop where
  tx_ty : tr.tx ≠ tr.ty
  tx_tw : tr.tx ≠ tr.tw
  ty_tw : tr.ty ≠ tr.tw
  fa : tr.fa ≠ tr.tx ∧ tr.fa ≠ tr.ty ∧ tr.fa ≠ tr.tw
  fb : tr.fb ≠ tr.tx ∧ tr.fb ≠ tr.ty ∧ tr.fb ≠ tr.tw
  ab : tr.ab ≠ tr.tx ∧ tr.ab ≠ tr.ty ∧ tr.ab ≠ tr.tw

/-- The pads `b` with the sacrificed triple `x, y, x·y` in place. -/
def Triple.set {s : ℕ} (tr : Triple s) (b : Fin s → F) (x y : F) : Fin s → F :=
  Function.update (Function.update (Function.update b tr.tx x) tr.ty y) tr.tw (x * y)

namespace Triple

variable {s : ℕ} {tr : Triple s} (b : Fin s → F) (x y : F)

theorem set_tx (htr : tr.Apart) : tr.set b x y tr.tx = x := by
  simp [Triple.set, Function.update_of_ne htr.tx_tw, Function.update_of_ne htr.tx_ty]

theorem set_ty (htr : tr.Apart) : tr.set b x y tr.ty = y := by
  simp [Triple.set, Function.update_of_ne htr.ty_tw]

theorem set_tw : tr.set b x y tr.tw = x * y := by simp [Triple.set]

theorem set_other {i : Fin s} (hx : i ≠ tr.tx) (hy : i ≠ tr.ty) (hw : i ≠ tr.tw) : tr.set b x y i = b i := by
  simp [Triple.set, Function.update_of_ne hx, Function.update_of_ne hy, Function.update_of_ne hw]

end Triple

/-! ## The code's linearity -/

theorem enc_add {N L : ℕ} (dom : Fin N ↪ F) (m m' : Fin L → F) : enc dom (m + m') = enc dom m + enc dom m' := by
  funext j
  simp only [enc, Pi.add_apply, add_mul, Finset.sum_add_distrib]

theorem enc_smul {N L : ℕ} (dom : Fin N ↪ F) (β : F) (m : Fin L → F) : enc dom (β • m) = β • enc dom m := by
  funext j
  simp only [enc, Pi.smul_apply, smul_eq_mul, Finset.mul_sum, mul_assoc]

omit [Field F] in
theorem head_append {s nP : ℕ} (m : Fin s → F) (p : Fin nP → F) : head (Fin.append m p) = m := by
  funext i
  simp [head]

/-! ## The queries hide the pads -/

/-- At the query words `w`, every message's first `s` coefficients are cancelled at the queried positions by some
padding: the queried entries of a pads word say nothing of its pads. -/
def PadCode.Hides {s : ℕ} (C : PadCode F s) (w : Fin C.q → F) : Prop :=
  ∀ m : Fin s → F, ∃ p : Fin C.nP → F, ∀ j, enc C.dom (Fin.append m p) (C.pos (w j)) = 0

/-- The code's parameters hide the pads at every coin: no more queries than padding symbols, and no evaluation point
`0` (whose entry is the first pad itself). -/
structure PadCode.Hiding {s : ℕ} (C : PadCode F s) : Prop where
  queries : C.q ≤ C.nP
  nonzero : ∀ i, C.dom i ≠ 0

open Polynomial in
/-- **Every coin's queries hide** under `PadCode.Hiding`: at the at most `q ≤ nP` queried points, Lagrange interpolation
of `−(Σ_i m_i X^i)/X^s` gives the padding. -/
theorem PadCode.hides [DecidableEq F] {s : ℕ} (C : PadCode F s) (hC : C.Hiding) (w : Fin C.q → F) : C.Hides w := by
  classical
  intro m
  set S : Finset (Fin C.N) := Finset.univ.image fun j => C.pos (w j)
  have hS : S.card ≤ C.nP := (Finset.card_image_le.trans (by simp)).trans hC.queries
  set val : Fin C.N → F := fun i => -(∑ k, m k * C.dom i ^ (k : ℕ)) / C.dom i ^ s
  set P : F[X] := Lagrange.interpolate S (fun i => C.dom i) val
  have hdeg : P.degree < C.nP :=
    (Lagrange.degree_interpolate_lt _ (fun _ _ _ _ h => C.dom.injective h)).trans_le (by exact_mod_cast hS)
  refine ⟨fun k => P.coeff k, fun j => ?_⟩
  have hi : C.pos (w j) ∈ S := Finset.mem_image_of_mem _ (Finset.mem_univ j)
  have hP : P.eval (C.dom (C.pos (w j))) = val (C.pos (w j)) :=
    Lagrange.eval_interpolate_at_node _ (fun _ _ _ _ h => C.dom.injective h) hi
  have hPsum : P.eval (C.dom (C.pos (w j))) = ∑ k : Fin C.nP, P.coeff k * C.dom (C.pos (w j)) ^ (k : ℕ) := by
    rw [eval_eq_sum_range' (n := C.nP) (by
      rcases eq_or_ne P 0 with h0 | h0
      · simp [h0]
        exact Nat.pos_of_ne_zero fun h => by simp_all
      · exact (natDegree_lt_iff_degree_lt h0).2 hdeg), Finset.sum_range]
  have hx0 : C.dom (C.pos (w j)) ≠ 0 := hC.nonzero _
  simp only [enc, Fin.sum_univ_add, Fin.append_left, Fin.append_right, Fin.val_castAdd, Fin.val_natAdd, pow_add]
  have : ∑ k : Fin C.nP, P.coeff k * (C.dom (C.pos (w j)) ^ s * C.dom (C.pos (w j)) ^ (k : ℕ)) =
      C.dom (C.pos (w j)) ^ s * val (C.pos (w j)) := by
    rw [← hP, hPsum, Finset.mul_sum]
    exact Finset.sum_congr rfl fun k _ => by ring
  rw [this]
  simp only [val]
  field_simp
  ring

/-! ## The inner proof's view -/

/-- The verifier's coins in the inner proof: the sacrifice's `ε`, the batch's `γ`, `β`, and the query words. -/
structure InnerCoins (F : Type) (nA q : ℕ) where
  ε : F
  γ : Fin (nA + 3) → F
  β : F
  w : Fin q → F

/-- The honest prover's tape in the inner proof: the sacrificed `h_tx, h_ty`, the padding `pad_h`, and
`(mu ‖ pad_mu)`. The simulator's tape has the same type. -/
abbrev Tape (F : Type) (s nP : ℕ) := F × F × (Fin nP → F) × (Fin (s + nP) → F)

/-- What the verifier sees of the inner proof: `(ρ, σ)`, `τ`, and, unless the prover refused at `β = 0`, `y` with the
queried entries of `Ch` and `Cμ`. -/
abbrev InnerView (F : Type) (s nP q : ℕ) := (F × F) × F × Option ((Fin (s + nP) → F) × (Fin q → F) × (Fin q → F))

variable {s nA : ℕ}

/-- The rows the inner proof batches: the masked phase's and the sacrifice's three. -/
def allRows (rows : Fin nA → Lin F s) (tr : Triple s) (ε ρ σ : F) : Fin (nA + 3) → Lin F s :=
  Fin.append rows (tripleRows tr ε ρ σ)

/-- **The honest inner proof's view** on pads `tr.set b x y` (`x, y` from the tape). It sends the sacrifice's openings
`ρ, σ` that make its first two rows vanish, `τ = ⟨c, mu⟩` for the batch's coefficients `c`, and, unless `β = 0`,
`y = (h ‖ pad_h) + β·(mu ‖ pad_mu)`; the verifier reads `Ch = enc(h ‖ pad_h)` and `Cμ = enc(mu ‖ pad_mu)` at its queries.
-/
def innerProver [DecidableEq F] (C : PadCode F s) (rows : Fin nA → Lin F s) (tr : Triple s) (b : Fin s → F)
    (c : InnerCoins F nA C.q) (t : Tape F s C.nP) : InnerView F s C.nP C.q :=
  let h := tr.set b t.1 t.2.1
  let mh : Fin (s + C.nP) → F := Fin.append h t.2.2.1
  let mμ := t.2.2.2
  let ρ := -(c.ε * h tr.fa + h tr.tx)
  let σ := -(h tr.fb + h tr.ty)
  let R := allRows rows tr c.ε ρ σ
  ((ρ, σ), ∑ i, batchCoef c.γ R i * head mμ i,
    if c.β = 0 then none else
      some (mh + c.β • mμ, fun j => enc C.dom mh (C.pos (c.w j)), fun j => enc C.dom mμ (C.pos (c.w j))))

/-- **The simulator.** From the public rows, the sacrifice's indices, the code and the coins, and a uniform tape
`(ρ, σ, p, u)`: `ρ, σ` as drawn; unless `β = 0`, `y = u`, `Ch`'s queried entries those of `enc(0 ‖ p)`, and `τ`, `Cμ`
the values the verifier's check forces; at `β = 0`, `τ = ⟨c, u⟩` and a refusal. -/
def innerSim [DecidableEq F] (C : PadCode F s) (rows : Fin nA → Lin F s) (tr : Triple s) (c : InnerCoins F nA C.q)
    (t : Tape F s C.nP) : InnerView F s C.nP C.q :=
  let ρ := t.1
  let σ := t.2.1
  let u := t.2.2.2
  let R := allRows rows tr c.ε ρ σ
  if c.β = 0 then ((ρ, σ), ∑ i, batchCoef c.γ R i * head u i, none) else
    let ch : Fin C.q → F := fun j => enc C.dom (Fin.append (0 : Fin s → F) t.2.2.1) (C.pos (c.w j))
    ((ρ, σ), (∑ i, batchCoef c.γ R i * head u i - batchT c.γ R) / c.β,
      some (u, ch, fun j => (enc C.dom u (C.pos (c.w j)) - ch j) / c.β))

/-! ## The honest pads make every row vanish -/

/-- At pads with both products in place and every row vanishing, the sacrifice's three rows vanish too at the openings
the honest prover sends, so the batch's left side is `batchT`. -/
theorem batch_honest [CharP F 2] (rows : Fin nA → Lin F s) (tr : Triple s) (h : Fin s → F)
    (hab : h tr.ab = h tr.fa * h tr.fb) (htw : h tr.tw = h tr.tx * h tr.ty) (hrows : ∀ k, (rows k).eval h = 0)
    (ε : F) (γ : Fin (nA + 3) → F) :
    ∑ i, batchCoef γ (allRows rows tr ε (-(ε * h tr.fa + h tr.tx)) (-(h tr.fb + h tr.ty))) i * h i =
      batchT γ (allRows rows tr ε (-(ε * h tr.fa + h tr.tx)) (-(h tr.fb + h tr.ty))) := by
  rw [← sub_eq_zero, batch_eval, Fin.sum_univ_add]
  have h0 : (tripleRows tr ε (-(ε * h tr.fa + h tr.tx)) (-(h tr.fb + h tr.ty)) 0).eval h = 0 := by
    rw [tripleRows_eval_zero]; ring
  have h1 : (tripleRows tr ε (-(ε * h tr.fa + h tr.tx)) (-(h tr.fb + h tr.ty)) 1).eval h = 0 := by
    rw [tripleRows_eval_one]; ring
  have hr : ∀ k : Fin 3, (tripleRows tr ε (-(ε * h tr.fa + h tr.tx)) (-(h tr.fb + h tr.ty)) k).eval h = 0 := by
    intro k
    fin_cases k
    · exact h0
    · exact h1
    · show (tripleRows tr ε _ _ 2).eval h = 0
      rw [sacrifice_eq tr ε _ _ h h0 h1, hab, htw, CharTwo.add_self_eq_zero, sub_self, mul_zero, add_zero]
  simp only [allRows, Fin.append_left, Fin.append_right]
  rw [Finset.sum_eq_zero fun k _ => by rw [hrows k, mul_zero], Finset.sum_eq_zero fun k _ => by rw [hr k, mul_zero],
    add_zero]

/-- Honest pads keep both products: the base pads' (`Admissible`) and the sacrificed triple's. -/
theorem Triple.set_products {s : ℕ} {tr : Triple s} (htr : tr.Apart) {b : Fin s → F} (hadm : Admissible tr b)
    (x y : F) : tr.set b x y tr.ab = tr.set b x y tr.fa * tr.set b x y tr.fb ∧
      tr.set b x y tr.tw = tr.set b x y tr.tx * tr.set b x y tr.ty := by
  rw [Triple.set_other b x y htr.ab.1 htr.ab.2.1 htr.ab.2.2, Triple.set_other b x y htr.fa.1 htr.fa.2.1 htr.fa.2.2,
    Triple.set_other b x y htr.fb.1 htr.fb.2.1 htr.fb.2.2, Triple.set_tw, Triple.set_tx b x y htr,
    Triple.set_ty b x y htr]
  exact ⟨hadm, rfl⟩

/-- The batch's left side on `(h ‖ pad) + β·u` splits into the pads' and `β` times `u`'s. -/
theorem batch_split {nP : ℕ} (c : Fin s → F) (h : Fin s → F) (pad : Fin nP → F) (β : F) (u : Fin (s + nP) → F) :
    ∑ i, c i * head (Fin.append h pad + β • u) i = ∑ i, c i * h i + β * ∑ i, c i * head u i := by
  rw [Finset.mul_sum, ← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun i _ => ?_
  simp only [head, Pi.add_apply, Pi.smul_apply, smul_eq_mul, Fin.append_left]
  ring

/-- **The honest inner proof passes** at every coin vector (at `β = 0` it refuses all the same): the batched constraint on `y`'s pads and
every queried position agree. -/
theorem innerProver_accepts [DecidableEq F] [CharP F 2] (C : PadCode F s) (rows : Fin nA → Lin F s) (tr : Triple s) (htr : tr.Apart)
    (b : Fin s → F) (hadm : Admissible tr b) (c : InnerCoins F nA C.q) (t : Tape F s C.nP)
    (hrows : ∀ k, (rows k).eval (tr.set b t.1 t.2.1) = 0) :
    let h := tr.set b t.1 t.2.1
    let mh : Fin (s + C.nP) → F := Fin.append h t.2.2.1
    let ρ := -(c.ε * h tr.fa + h tr.tx)
    let σ := -(h tr.fb + h tr.ty)
    let R := allRows rows tr c.ε ρ σ
    innerCheck C.dom C.pos rows tr (enc C.dom mh) (enc C.dom t.2.2.2) c.ε (ρ, σ) c.γ
      (∑ i, batchCoef c.γ R i * head t.2.2.2 i) c.β (mh + c.β • t.2.2.2) c.w := by
  intro h mh ρ σ R
  obtain ⟨hab, htw⟩ := Triple.set_products htr hadm t.1 t.2.1
  have hb : ∑ i, batchCoef c.γ R i * h i = batchT c.γ R := batch_honest rows tr h hab htw hrows c.ε c.γ
  refine ⟨?_, fun j => ?_⟩
  · show ∑ i, batchCoef c.γ R i * head (Fin.append h t.2.2.1 + c.β • t.2.2.2) i =
      batchT c.γ R + c.β * ∑ i, batchCoef c.γ R i * head t.2.2.2 i
    rw [batch_split, hb]
  · rw [enc_add, enc_smul]
    rfl

/-! ## Special honest-verifier zero knowledge -/

/-- **The inner proof is SHVZK at every coin vector.** On honest pads (`Admissible`, every row vanishing), with the
queries hiding at `w`, the honest view and the simulator's have the same distribution over uniform tapes, at every
`ε`, `γ`, `w` and every `β`, the refused `β = 0` included. -/
theorem inner_shvzk [Fintype F] [DecidableEq F] [CharP F 2] (C : PadCode F s) (rows : Fin nA → Lin F s)
    (tr : Triple s) (htr : tr.Apart) (b : Fin s → F) (hadm : Admissible tr b)
    (hrows : ∀ x y k, (rows k).eval (tr.set b x y) = 0) (c : InnerCoins F nA C.q) (hhide : C.Hides c.w) :
    (PMF.uniformOfFintype (Tape F s C.nP)).map (innerProver C rows tr b c) =
      (PMF.uniformOfFintype (Tape F s C.nP)).map (innerSim C rows tr c) := by
  classical
  have hfa : ∀ x y, tr.set b x y tr.fa = b tr.fa := fun x y => Triple.set_other b x y htr.fa.1 htr.fa.2.1 htr.fa.2.2
  have hfb : ∀ x y, tr.set b x y tr.fb = b tr.fb := fun x y => Triple.set_other b x y htr.fb.1 htr.fb.2.1 htr.fb.2.2
  -- `ρ, σ` determine `x, y`.
  have hxy : ∀ x y x' y' : F, -(c.ε * tr.set b x y tr.fa + tr.set b x y tr.tx) =
      -(c.ε * tr.set b x' y' tr.fa + tr.set b x' y' tr.tx) →
      -(tr.set b x y tr.fb + tr.set b x y tr.ty) = -(tr.set b x' y' tr.fb + tr.set b x' y' tr.ty) → x = x' ∧ y = y' := by
    intro x y x' y' h1 h2
    rw [hfa, hfa, Triple.set_tx _ _ _ htr, Triple.set_tx _ _ _ htr] at h1
    rw [hfb, hfb, Triple.set_ty _ _ _ htr, Triple.set_ty _ _ _ htr] at h2
    exact ⟨add_left_cancel (neg_inj.1 h1), add_left_cancel (neg_inj.1 h2)⟩
  by_cases hβ : c.β = 0
  · -- refused: the tape `(x, y, pad_h, mu)` maps to `(ρ, σ, pad_h, mu)`.
    refine uniform_map_eq_of_comp _ _ (fun t => (-(c.ε * tr.set b t.1 t.2.1 tr.fa + tr.set b t.1 t.2.1 tr.tx),
      -(tr.set b t.1 t.2.1 tr.fb + tr.set b t.1 t.2.1 tr.ty), t.2.2.1, t.2.2.2)) ?_ fun t => ?_
    · rintro ⟨x, y, ph, mu⟩ ⟨x', y', ph', mu'⟩ he
      simp only [Prod.mk.injEq] at he
      obtain ⟨h1, h2, rfl, rfl⟩ := he
      obtain ⟨rfl, rfl⟩ := hxy _ _ _ _ h1 h2
      rfl
    · simp [innerProver, innerSim, hβ]
  · -- not refused: `(x, y, pad_h, mu)` maps to `(ρ, σ, pad_h − p(h), (h ‖ pad_h) + β·mu)`, where `p(h)` cancels `h` at
    -- the queried positions.
    choose p hp using hhide
    refine uniform_map_eq_of_comp _ _ (fun t => (-(c.ε * tr.set b t.1 t.2.1 tr.fa + tr.set b t.1 t.2.1 tr.tx),
      -(tr.set b t.1 t.2.1 tr.fb + tr.set b t.1 t.2.1 tr.ty), t.2.2.1 - p (tr.set b t.1 t.2.1),
      Fin.append (tr.set b t.1 t.2.1) t.2.2.1 + c.β • t.2.2.2)) ?_ fun t => ?_
    · rintro ⟨x, y, ph, mu⟩ ⟨x', y', ph', mu'⟩ he
      simp only [Prod.mk.injEq] at he
      obtain ⟨h1, h2, h3, h4⟩ := he
      obtain ⟨rfl, rfl⟩ := hxy _ _ _ _ h1 h2
      obtain rfl : ph = ph' := sub_left_injective h3
      rw [smul_right_injective _ hβ (add_left_cancel h4)]
    · obtain ⟨x, y, ph, mu⟩ := t
      simp only [innerProver, innerSim, hβ, ite_false]
      set h := tr.set b x y
      obtain ⟨hab, htw⟩ := Triple.set_products htr hadm x y
      have hb := batch_honest rows tr h hab htw (hrows x y) c.ε c.γ
      refine Prod.ext rfl (Prod.ext ?_ ?_)
      · -- `τ`: the verifier's check forces it.
        show _ = (_ - _) / c.β
        rw [eq_div_iff hβ, batch_split, hb, add_sub_cancel_left, mul_comm]
      · -- `y`, and the queried entries of `Ch` and `Cμ`.
        have hch : ∀ j, enc C.dom (Fin.append (0 : Fin s → F) (ph - p h)) (C.pos (c.w j)) =
            enc C.dom (Fin.append h ph) (C.pos (c.w j)) := by
          intro j
          have hsplit : Fin.append h ph = Fin.append (0 : Fin s → F) (ph - p h) + Fin.append h (p h) := by
            funext i
            refine Fin.addCases (fun i => ?_) (fun i => ?_) i <;> simp
          rw [hsplit, enc_add, Pi.add_apply, hp h j, add_zero]
        show some _ = some _
        congr 1
        refine Prod.ext rfl (Prod.ext (funext fun j => (hch j).symm) (funext fun j => ?_))
        dsimp only
        rw [hch j, enc_add, enc_smul, Pi.add_apply, Pi.smul_apply, smul_eq_mul, add_sub_cancel_left,
          mul_div_cancel_left₀ _ hβ]

/-- The inner proof's relation: base pads `b` honest for the rows `x`, every row vanishing whatever the sacrificed triple. -/
def InnerRel {s nA : ℕ} (tr : Triple s) (x : Fin nA → Lin F s) (b : Fin s → F) : Prop :=
  Admissible tr b ∧ ∀ u v k, (x k).eval (tr.set b u v) = 0

/-- **SHVZK of the inner proof, in the shape of `Verity.Security.SHVZK`** (`Dist = PMF`, `close = Eq`, the disclosure
`(statement, coins)`): one simulator, reading the rows and the coins, for every honest pair and every coin vector. -/
theorem inner_shvzk_sim [Fintype F] [DecidableEq F] [CharP F 2] (C : PadCode F s) (hC : C.Hiding) (tr : Triple s)
    (htr : tr.Apart) :
    ∃ sim : (Fin nA → Lin F s) × InnerCoins F nA C.q → PMF (InnerView F s C.nP C.q),
      ∀ x b, InnerRel tr x b → ∀ c,
        (PMF.uniformOfFintype (Tape F s C.nP)).map (innerProver C x tr b c) = sim (x, c) :=
  ⟨fun xc => (PMF.uniformOfFintype (Tape F s C.nP)).map (innerSim C xc.1 tr xc.2), fun x b hxb c =>
    inner_shvzk C x tr htr b hxb.1 hxb.2 c (C.hides hC c.w)⟩

/-! ## One masked repetition -/

/-- The simulator's kernel on masked messages `m`: the inner proof's simulated view on the rows `m` determines. -/
noncomputable def innerSimK [Fintype F] [DecidableEq F] {M : Type} (C : PadCode F s) (tr : Triple s)
    (rowsOf : M → Fin nA → Lin F s) (c : InnerCoins F nA C.q) (m : M) : PMF (M × InnerView F s C.nP C.q) :=
  (PMF.uniformOfFintype (Tape F s C.nP)).map fun t => (m, innerSim C (rowsOf m) tr c t)

/-- **The real view of one masked repetition is the simulator's kernel on the real masked messages**: on honest pads,
the inner proof's view given the masked messages is `innerSimK`, at every coin vector where the queries hide. -/
theorem veil_real_eq [Fintype F] [DecidableEq F] [CharP F 2] {M : Type} (C : PadCode F s) (tr : Triple s)
    (htr : tr.Apart) (base : PMF (Fin s → F)) (msgs : (Fin s → F) → M) (rowsOf : M → Fin nA → Lin F s)
    (hhonest : ∀ b ∈ base.support, Admissible tr b ∧ ∀ x y k, (rowsOf (msgs b) k).eval (tr.set b x y) = 0)
    (c : InnerCoins F nA C.q) (hhide : C.Hides c.w) :
    (base.bind fun b => (PMF.uniformOfFintype (Tape F s C.nP)).map
        fun t => (msgs b, innerProver C (rowsOf (msgs b)) tr b c t)) =
      (base.map msgs).bind (innerSimK C tr rowsOf c) := by
  have step : ∀ b ∈ base.support, (PMF.uniformOfFintype (Tape F s C.nP)).map
      (fun t => (msgs b, innerProver C (rowsOf (msgs b)) tr b c t)) = innerSimK C tr rowsOf c (msgs b) := by
    intro b hb
    obtain ⟨hadm, hrows⟩ := hhonest b hb
    have := inner_shvzk C (rowsOf (msgs b)) tr htr b hadm hrows c hhide
    rw [innerSimK, show (fun t => (msgs b, innerProver C (rowsOf (msgs b)) tr b c t)) =
        (fun v => (msgs b, v)) ∘ innerProver C (rowsOf (msgs b)) tr b c from rfl,
      show (fun t => (msgs b, innerSim C (rowsOf (msgs b)) tr c t)) =
        (fun v => (msgs b, v)) ∘ innerSim C (rowsOf (msgs b)) tr c from rfl, ← PMF.map_comp, ← PMF.map_comp, this]
  rw [bind_congr_support base step, PMF.bind_map]
  rfl

/-- **One masked repetition under VEIL is SHVZK at every coin vector**, given its masked phase's own hiding.

The honest prover draws base pads `b ~ base` (admissible), sends the masked phase's messages `msgs b` (which the
sacrifice's pads don't enter), and runs the inner proof on the rows the transcript determines (`rowsOf`), all
vanishing at its pads. If the masked messages' distribution is a witness-free `simMsgs` (`hmsgs`, the masked phase's
obligation: `otp` for messages `v + h` on freely drawn pads), the whole view is the simulator's: `simMsgs`, then
`innerSim` on the rows of the simulated messages. -/
theorem veil_shvzk [Fintype F] [DecidableEq F] [CharP F 2] {M : Type} (C : PadCode F s) (tr : Triple s)
    (htr : tr.Apart) (base : PMF (Fin s → F)) (msgs : (Fin s → F) → M) (rowsOf : M → Fin nA → Lin F s)
    (hhonest : ∀ b ∈ base.support, Admissible tr b ∧ ∀ x y k, (rowsOf (msgs b) k).eval (tr.set b x y) = 0)
    (simMsgs : PMF M) (hmsgs : base.map msgs = simMsgs) (c : InnerCoins F nA C.q) (hhide : C.Hides c.w) :
    (base.bind fun b => (PMF.uniformOfFintype (Tape F s C.nP)).map
        fun t => (msgs b, innerProver C (rowsOf (msgs b)) tr b c t)) =
      simMsgs.bind (innerSimK C tr rowsOf c) := by
  rw [veil_real_eq C tr htr base msgs rowsOf hhonest c hhide, hmsgs]

/-! ## Statistical closeness -/

/-- `P` and `Q` are within `ε` in total variation: every event's probabilities differ by at most `ε`, either way. -/
def Close {α : Type} (ε : ℝ≥0∞) (P Q : PMF α) : Prop :=
  ∀ E : Set α, P.toOuterMeasure E ≤ Q.toOuterMeasure E + ε ∧ Q.toOuterMeasure E ≤ P.toOuterMeasure E + ε

theorem Close.of_eq {α : Type} {P Q : PMF α} (h : P = Q) : Close 0 P Q := fun E => by simp [h]

theorem toOuterMeasure_le_one {α : Type} (P : PMF α) (E : Set α) : P.toOuterMeasure E ≤ 1 := by
  rw [PMF.toOuterMeasure_apply, ← P.tsum_coe]
  exact ENNReal.tsum_le_tsum fun x => Set.indicator_le_self E P x

/-- One direction of `Close`, through a kernel: an event of `P.bind g` exceeds `Q.bind g`'s by at most what `P`'s
events exceed `Q`'s. -/
theorem bind_le {α β : Type} {ε : ℝ≥0∞} {P Q : PMF α}
    (h : ∀ E, P.toOuterMeasure E ≤ Q.toOuterMeasure E + ε) (g : α → PMF β) (E : Set β) :
    (P.bind g).toOuterMeasure E ≤ (Q.bind g).toOuterMeasure E + ε := by
  classical
  simp only [PMF.toOuterMeasure_bind_apply]
  set A : Set α := {a | Q a < P a}
  have hpt : ∀ a, P a * (g a).toOuterMeasure E ≤
      Q a * (g a).toOuterMeasure E + A.indicator (fun a => P a - Q a) a := by
    intro a
    have hf := toOuterMeasure_le_one (g a) E
    by_cases ha : Q a < P a
    · rw [Set.indicator_of_mem (show a ∈ A from ha)]
      calc P a * (g a).toOuterMeasure E = (Q a + (P a - Q a)) * (g a).toOuterMeasure E := by
              rw [add_tsub_cancel_of_le ha.le]
        _ = Q a * (g a).toOuterMeasure E + (P a - Q a) * (g a).toOuterMeasure E := add_mul _ _ _
        _ ≤ Q a * (g a).toOuterMeasure E + (P a - Q a) := by
              gcongr
              exact mul_le_of_le_one_right zero_le hf
    · rw [Set.indicator_of_notMem (show a ∉ A from ha), add_zero]
      gcongr
      exact not_lt.1 ha
  have hA : ∑' a, A.indicator (fun a => P a - Q a) a ≤ ε := by
    have h1 := h A
    rw [PMF.toOuterMeasure_apply, PMF.toOuterMeasure_apply] at h1
    have hsum : ∑' a, A.indicator (fun a => P a - Q a) a + ∑' a, A.indicator Q a = ∑' a, A.indicator P a := by
      rw [← ENNReal.tsum_add]
      refine tsum_congr fun a => ?_
      by_cases ha : a ∈ A
      · simp only [Set.indicator_of_mem ha]
        exact tsub_add_cancel_of_le (le_of_lt ha)
      · simp [Set.indicator_of_notMem ha]
    have hQ : ∑' a, A.indicator Q a ≠ ⊤ := by
      have := toOuterMeasure_le_one Q A
      rw [PMF.toOuterMeasure_apply] at this
      exact ne_top_of_le_ne_top ENNReal.one_ne_top this
    rw [← hsum, add_comm _ ε] at h1
    exact (ENNReal.add_le_add_iff_right hQ).1 h1
  calc ∑' a, P a * (g a).toOuterMeasure E
      ≤ ∑' a, (Q a * (g a).toOuterMeasure E + A.indicator (fun a => P a - Q a) a) := ENNReal.tsum_le_tsum hpt
    _ = ∑' a, Q a * (g a).toOuterMeasure E + ∑' a, A.indicator (fun a => P a - Q a) a := ENNReal.tsum_add
    _ ≤ ∑' a, Q a * (g a).toOuterMeasure E + ε := by gcongr

/-- **A kernel keeps closeness**: `P` and `Q` within `ε` give `P.bind g` and `Q.bind g` within `ε`. -/
theorem Close.bind {α β : Type} {ε : ℝ≥0∞} {P Q : PMF α} (h : Close ε P Q) (g : α → PMF β) :
    Close ε (P.bind g) (Q.bind g) :=
  fun E => ⟨bind_le (fun E => (h E).1) g E, bind_le (fun E => (h E).2) g E⟩

/-- **One masked repetition under VEIL is within `ε` of the simulator** at every coin vector where its masked messages
are within `ε` of `simMsgs` (`hclose`): the inner proof adds nothing. `ε = 0` at the coins where the masked phase is
exact (`veil_shvzk`); at a coin where the masked phase is only statistically hidden, its distance enters as `ε`. -/
theorem veil_shvzk_close [Fintype F] [DecidableEq F] [CharP F 2] {M : Type} (C : PadCode F s) (tr : Triple s)
    (htr : tr.Apart) (base : PMF (Fin s → F)) (msgs : (Fin s → F) → M) (rowsOf : M → Fin nA → Lin F s)
    (hhonest : ∀ b ∈ base.support, Admissible tr b ∧ ∀ x y k, (rowsOf (msgs b) k).eval (tr.set b x y) = 0)
    (simMsgs : PMF M) (ε : ℝ≥0∞) (hclose : Close ε (base.map msgs) simMsgs) (c : InnerCoins F nA C.q)
    (hhide : C.Hides c.w) :
    Close ε (base.bind fun b => (PMF.uniformOfFintype (Tape F s C.nP)).map
        fun t => (msgs b, innerProver C (rowsOf (msgs b)) tr b c t))
      (simMsgs.bind (innerSimK C tr rowsOf c)) := by
  rw [veil_real_eq C tr htr base msgs rowsOf hhonest c hhide]
  exact hclose.bind _

end Veil
