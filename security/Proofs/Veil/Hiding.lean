import Proofs.Veil.Sound
import Proofs.Core.Game.StatClose
import Mathlib.LinearAlgebra.Lagrange
import security.Definitions.Argument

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
* `innerProver_eq_innerSim`: at **every** coin vector, the two views have the same distribution.
* `innerProver_accepts`: the honest messages pass the verifier's check at every coin.
* `MaskedRun`, `InnerViews`: what hiding needs of `veil`'s two inputs, the honest masked phase and the inner
  argument's two views, with `InnerViews.SHVZK`. `PadCode.views` and `PadCode.views_shvzk` are the pads code's.
* `veil_real_eq`: the real view is the simulator's kernel (`InnerViews.simK`) on the real masked messages, so the inner
  argument adds no distance. `MaskedRun.real_statClose` carries any total-variation distance `η` of the masked messages (`StatClose`) to
  the whole view, through `StatClose.bind`.
* `MaskedRun.shvzk`, `inner_SHVZK`: a family of masked runs and the inner argument as instances of
  `Verity.Security.SHVZK`.
* `PadCode.HidingParams`: `q ≤ nP` and no evaluation point is `0`; then every coin's queries hide (`PadCode.queriesHide`).
-/

set_option autoImplicit false

namespace Veil

open Verity
open scoped ENNReal

variable {F : Type} [Field F]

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
def PadCode.QueriesHide {s : ℕ} (C : PadCode F s) (w : Fin C.q → F) : Prop :=
  ∀ m : Fin s → F, ∃ p : Fin C.nP → F, ∀ j, enc C.dom (Fin.append m p) (C.pos (w j)) = 0

/-- The code's parameters hide the pads at every coin: no more queries than padding symbols, and no evaluation point
`0` (whose entry is the first pad itself). -/
structure PadCode.HidingParams {s : ℕ} (C : PadCode F s) : Prop where
  queries : C.q ≤ C.nP
  nonzero : ∀ i, C.dom i ≠ 0

open Polynomial in
/-- **Every coin's queries hide** under `PadCode.HidingParams`: at the at most `q ≤ nP` queried points, Lagrange interpolation
of `−(Σ_i m_i X^i)/X^s` gives the padding. -/
theorem PadCode.queriesHide [DecidableEq F] {s : ℕ} (C : PadCode F s) (hC : C.HidingParams) (w : Fin C.q → F) :
    C.QueriesHide w := by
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
abbrev PadTape (F : Type) (s nP : ℕ) := F × F × (Fin nP → F) × (Fin (s + nP) → F)

/-- What the verifier sees of the inner proof: `(ρ, σ)`, `τ`, and, unless the prover refused at `β = 0`, `y` with the
queried entries of `Ch` and `Cμ`. -/
abbrev InnerView (F : Type) (s nP q : ℕ) := (F × F) × F × Option ((Fin (s + nP) → F) × (Fin q → F) × (Fin q → F))

variable {s nA : ℕ}

/-- **The honest inner proof's view** on pads `tr.set b x y` (`x, y` from the tape). It sends the sacrifice's openings
`ρ, σ` that make its first two rows vanish, `τ = ⟨c, mu⟩` for the batch's coefficients `c`, and, unless `β = 0`,
`y = (h ‖ pad_h) + β·(mu ‖ pad_mu)`; the verifier reads `Ch = enc(h ‖ pad_h)` and `Cμ = enc(mu ‖ pad_mu)` at its queries.
-/
def innerProver [DecidableEq F] (C : PadCode F s) (rows : Fin nA → Lin F s) (tr : Triple s) (b : Fin s → F)
    (c : InnerCoins F nA C.q) (t : PadTape F s C.nP) : InnerView F s C.nP C.q :=
  let h := tr.set b t.1 t.2.1
  let mh : Fin (s + C.nP) → F := Fin.append h t.2.2.1
  let mμ := t.2.2.2
  let ρ := -(c.ε * h tr.fa + h tr.tx)
  let σ := -(h tr.fb + h tr.ty)
  let R := Fin.append rows (tripleRows tr c.ε ρ σ)
  ((ρ, σ), ∑ i, batchCoef c.γ R i * head mμ i,
    if c.β = 0 then none else
      some (mh + c.β • mμ, fun j => enc C.dom mh (C.pos (c.w j)), fun j => enc C.dom mμ (C.pos (c.w j))))

/-- **The simulator.** From the public rows, the sacrifice's indices, the code and the coins, and a uniform tape
`(ρ, σ, p, u)`: `ρ, σ` as drawn; unless `β = 0`, `y = u`, `Ch`'s queried entries those of `enc(0 ‖ p)`, and `τ`, `Cμ`
the values the verifier's check forces; at `β = 0`, `τ = ⟨c, u⟩` and a refusal. -/
def innerSim [DecidableEq F] (C : PadCode F s) (rows : Fin nA → Lin F s) (tr : Triple s) (c : InnerCoins F nA C.q)
    (t : PadTape F s C.nP) : InnerView F s C.nP C.q :=
  let ρ := t.1
  let σ := t.2.1
  let u := t.2.2.2
  let R := Fin.append rows (tripleRows tr c.ε ρ σ)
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
    ∑ i, batchCoef γ (Fin.append rows (tripleRows tr ε (-(ε * h tr.fa + h tr.tx)) (-(h tr.fb + h tr.ty)))) i * h i =
      batchT γ (Fin.append rows (tripleRows tr ε (-(ε * h tr.fa + h tr.tx)) (-(h tr.fb + h tr.ty)))) := by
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
  simp only [Fin.append_left, Fin.append_right]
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
    (b : Fin s → F) (hadm : Admissible tr b) (c : InnerCoins F nA C.q) (t : PadTape F s C.nP)
    (hrows : ∀ k, (rows k).eval (tr.set b t.1 t.2.1) = 0) :
    let h := tr.set b t.1 t.2.1
    let mh : Fin (s + C.nP) → F := Fin.append h t.2.2.1
    let ρ := -(c.ε * h tr.fa + h tr.tx)
    let σ := -(h tr.fb + h tr.ty)
    let R := Fin.append rows (tripleRows tr c.ε ρ σ)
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

/-- The inner proof's relation: base pads `b` honest for the rows `x`, admissible and with every row vanishing whatever
the sacrificed triple. -/
def InnerRel {s nA : ℕ} (tr : Triple s) (x : Fin nA → Lin F s) (b : Fin s → F) : Prop :=
  Admissible tr b ∧ ∀ u v k, (x k).eval (tr.set b u v) = 0

/-- **The inner proof's two views have one distribution at every coin vector.** On honest pads (`InnerRel`), with the
queries hiding at `w`, the honest view and the simulator's have the same distribution over uniform tapes, at every
`ε`, `γ`, `w` and every `β`, the refused `β = 0` included. -/
theorem innerProver_eq_innerSim [Fintype F] [DecidableEq F] [CharP F 2] (C : PadCode F s) (rows : Fin nA → Lin F s)
    (tr : Triple s) (htr : tr.Apart) (b : Fin s → F) (hb : InnerRel tr rows b) (c : InnerCoins F nA C.q)
    (hhide : C.QueriesHide c.w) :
    (PMF.uniformOfFintype (PadTape F s C.nP)).map (innerProver C rows tr b c) =
      (PMF.uniformOfFintype (PadTape F s C.nP)).map (innerSim C rows tr c) := by
  obtain ⟨hadm, hrows⟩ := hb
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

/-! ## One masked repetition -/

/-- **The honest masked phase at fixed verifier coins**: the law of its base pads, the masked messages they give (which
the sacrifice's pads don't enter), and the rows those messages determine. -/
structure MaskedRun (F : Type) (s n : ℕ) (M : Type) where
  base : PMF (Fin s → F)
  msgs : (Fin s → F) → M
  rowsOf : M → Fin n → Lin F s

/-- **The inner argument's two views at fixed verifier coins**, each a function of a uniform tape: the honest prover's,
on rows and base pads in `rel`, and the simulator's, which reads the rows and never the pads. -/
structure InnerViews (F : Type) (s n : ℕ) (Tp V : Type) where
  rel : (Fin n → Lin F s) → (Fin s → F) → Prop
  prover : (Fin n → Lin F s) → (Fin s → F) → Tp → V
  sim : (Fin n → Lin F s) → Tp → V

section Run

variable {M Tp V : Type} [Fintype Tp] [Nonempty Tp]

/-- **What hiding needs of the inner argument**: on related rows and pads, its two views have one distribution. -/
def InnerViews.SHVZK (J : InnerViews F s nA Tp V) : Prop :=
  ∀ x b, J.rel x b → (PMF.uniformOfFintype Tp).map (J.prover x b) = (PMF.uniformOfFintype Tp).map (J.sim x)

omit [Field F] [Fintype Tp] [Nonempty Tp] in
/-- The honest prover's base pads are related to the rows its masked messages determine. -/
def MaskedRun.Honest (R : MaskedRun F s nA M) (J : InnerViews F s nA Tp V) : Prop :=
  ∀ b ∈ R.base.support, J.rel (R.rowsOf (R.msgs b)) b

/-- **The real view of one masked repetition**: the masked messages, then the inner argument's view on their rows. -/
noncomputable def MaskedRun.real (R : MaskedRun F s nA M) (J : InnerViews F s nA Tp V) : PMF (M × V) :=
  R.base.bind fun b => (PMF.uniformOfFintype Tp).map fun t => (R.msgs b, J.prover (R.rowsOf (R.msgs b)) b t)

/-- **The simulator's kernel** on masked messages `m`: the inner argument's simulated view on the rows `m` determines.
-/
noncomputable def InnerViews.simK (J : InnerViews F s nA Tp V) (rowsOf : M → Fin nA → Lin F s) (m : M) : PMF (M × V) :=
  (PMF.uniformOfFintype Tp).map fun t => (m, J.sim (rowsOf m) t)

omit [Field F] in
/-- **The real view is the simulator's kernel on the real masked messages**: the inner argument adds no distance. -/
theorem veil_real_eq (R : MaskedRun F s nA M) (J : InnerViews F s nA Tp V) (hJ : J.SHVZK) (hR : R.Honest J) :
    R.real J = (R.base.map R.msgs).bind (J.simK R.rowsOf) := by
  have step : ∀ b ∈ R.base.support, (PMF.uniformOfFintype Tp).map
      (fun t => (R.msgs b, J.prover (R.rowsOf (R.msgs b)) b t)) = J.simK R.rowsOf (R.msgs b) := by
    intro b hb
    have := hJ _ b (hR b hb)
    rw [InnerViews.simK, show (fun t => (R.msgs b, J.prover (R.rowsOf (R.msgs b)) b t)) =
        (fun v => (R.msgs b, v)) ∘ J.prover (R.rowsOf (R.msgs b)) b from rfl,
      show (fun t => (R.msgs b, J.sim (R.rowsOf (R.msgs b)) t)) =
        (fun v => (R.msgs b, v)) ∘ J.sim (R.rowsOf (R.msgs b)) from rfl, ← PMF.map_comp, ← PMF.map_comp, this]
  rw [MaskedRun.real, bind_congr_support R.base step, PMF.bind_map]
  rfl

omit [Field F] in
/-- **The composition lemma for one masked repetition**: an honest masked run followed by an SHVZK inner argument is as
close to its simulator as its masked messages are to theirs. If the masked messages are within `η` of a witness-free
`simMsgs`, the whole view is within `η` of `simMsgs` followed by the inner argument's simulator on the rows of the
simulated messages. It is a statement about views: a `MaskedRun` is not tied to a game here, and the construction that
supplies one proves that its run is its masked phase's honest play. -/
theorem MaskedRun.real_statClose (R : MaskedRun F s nA M) (J : InnerViews F s nA Tp V) (hJ : J.SHVZK) (hR : R.Honest J)
    (simMsgs : PMF M) (η : ℝ≥0∞) (hclose : StatClose η (R.base.map R.msgs) simMsgs) :
    StatClose η (R.real J) (simMsgs.bind (J.simK R.rowsOf)) := by
  rw [veil_real_eq R J hJ hR]
  exact hclose.bind _

omit [Field F] in
open Verity.Security in
/-- **A family of honest masked runs is SHVZK, in the generic definition.** The witness `w` and the verifier's coins
`c` fix the masked messages `msgs w c b` of base pads `b ~ base`; the prover's tape is the base pads and the inner
argument's tape; a prover is its view at each coin vector. With the inner argument SHVZK at every coin vector and the
masked messages within `η` of a witness-free `simMsgs c`, the simulator draws `simMsgs c` and runs the inner
argument's simulator on their rows. Efficiency of the simulator is not modelled: `efficient` is any predicate that
accepts this simulator. -/
theorem MaskedRun.shvzk {W Cn : Type} (valid : W → Prop) (base : PMF (Fin s → F)) (msgs : W → Cn → (Fin s → F) → M)
    (rowsOf : Cn → M → Fin nA → Lin F s) (J : Cn → InnerViews F s nA Tp V) (hJ : ∀ c, (J c).SHVZK)
    (hR : ∀ w, valid w → ∀ c, (⟨base, msgs w c, rowsOf c⟩ : MaskedRun F s nA M).Honest (J c))
    (simMsgs : Cn → PMF M) (η : ℝ≥0∞)
    (hclose : ∀ w, valid w → ∀ c, StatClose η (base.map (msgs w c)) (simMsgs c))
    (efficient : (Unit × Cn → PMF (M × V)) → Prop)
    (heff : efficient fun xc => (simMsgs xc.2).bind ((J xc.2).simK (rowsOf xc.2))) :
    SHVZK (Dist := PMF) (fun (_ : Unit) w => valid w)
      (fun _ w (ρ : (Fin s → F) × Tp) c => (msgs w c ρ.1, (J c).prover (rowsOf c (msgs w c ρ.1)) ρ.1 ρ.2)) id
      (fun P c _ => P c) (base.bind fun b => (PMF.uniformOfFintype Tp).map fun t => (b, t)) efficient
      (StatClose η) := by
  intro _
  refine ⟨_, heff, fun r => ?_⟩
  obtain ⟨⟨⟨x, w⟩, hw⟩, c⟩ := r
  have e : ((base.bind fun b => (PMF.uniformOfFintype Tp).map fun t => (b, t)).map
      fun ρ : (Fin s → F) × Tp => (msgs w c ρ.1, (J c).prover (rowsOf c (msgs w c ρ.1)) ρ.1 ρ.2)) =
      (⟨base, msgs w c, rowsOf c⟩ : MaskedRun F s nA M).real (J c) := by
    rw [PMF.map_bind]
    refine congrArg _ (funext fun b => ?_)
    rw [PMF.map_comp]
    rfl
  show StatClose η ((base.bind fun b => (PMF.uniformOfFintype Tp).map fun t => (b, t)).map
      fun ρ : (Fin s → F) × Tp => (msgs w c ρ.1, (J c).prover (rowsOf c (msgs w c ρ.1)) ρ.1 ρ.2))
    ((PMF.pure ((), c)).bind fun xc => (simMsgs xc.2).bind ((J xc.2).simK (rowsOf xc.2)))
  rw [PMF.pure_bind, e]
  exact MaskedRun.real_statClose ⟨base, msgs w c, rowsOf c⟩ (J c) (hJ c) (hR w hw c) (simMsgs c) η (hclose w hw c)

end Run

/-! ## The inner argument's views over the pads code -/

/-- **VEIL's inner argument's views** at the coins `c`: `innerProver` on base pads in `InnerRel`, and `innerSim`. -/
def PadCode.views [DecidableEq F] (C : PadCode F s) (tr : Triple s) (c : InnerCoins F nA C.q) :
    InnerViews F s nA (PadTape F s C.nP) (InnerView F s C.nP C.q) :=
  ⟨InnerRel tr, fun x b => innerProver C x tr b c, fun x => innerSim C x tr c⟩

/-- **The inner argument over the pads code is SHVZK at every coin vector**, for a hiding code. -/
theorem PadCode.views_shvzk [Fintype F] [DecidableEq F] [CharP F 2] (C : PadCode F s) (hC : C.HidingParams) (tr : Triple s)
    (htr : tr.Apart) (c : InnerCoins F nA C.q) : (C.views tr c).SHVZK :=
  fun x b hxb => innerProver_eq_innerSim C x tr htr b hxb c (C.queriesHide hC c.w)

open Verity.Security in
/-- **The inner argument over the pads code is SHVZK, in the generic definition**, at every coin vector, with error
zero. The statement is the rows (public, fixed by the masked transcript), the witness the base pads (`InnerRel`), and a
prover is its view at each coin vector. The simulator reads the rows and the coins: no pads, no witness, no verdict.
Efficiency of the simulator is not modelled: `efficient` is any predicate that accepts `innerSim` over a uniform tape.
-/
theorem inner_SHVZK [Fintype F] [DecidableEq F] [CharP F 2] (C : PadCode F s) (hC : C.HidingParams) (tr : Triple s)
    (htr : tr.Apart)
    (efficient : ((Fin nA → Lin F s) × InnerCoins F nA C.q → PMF (InnerView F s C.nP C.q)) → Prop)
    (heff : efficient fun xc => (PMF.uniformOfFintype (PadTape F s C.nP)).map (innerSim C xc.1 tr xc.2)) :
    SHVZK (Dist := PMF) (InnerRel tr) (fun x b t c => innerProver C x tr b c t) id (fun P c _ => P c)
      (PMF.uniformOfFintype (PadTape F s C.nP)) efficient Eq := by
  intro _
  refine ⟨_, heff, fun r => ?_⟩
  obtain ⟨⟨⟨x, b⟩, hxb⟩, c⟩ := r
  show (PMF.uniformOfFintype (PadTape F s C.nP)).map (innerProver C x tr b c) =
    (PMF.pure (x, c)).bind fun xc => (PMF.uniformOfFintype (PadTape F s C.nP)).map (innerSim C xc.1 tr xc.2)
  rw [PMF.pure_bind]
  exact C.views_shvzk hC tr htr c x b hxb

end Veil
