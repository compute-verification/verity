import Proofs.Flock.Masked.RepetitionHiding
import Proofs.Flock.Soundness.Discharge.Composed.Coined

/-!
# A reading of a table's repetition as a VEIL masked run

`RepAsMaskedRun` (`RepetitionHiding`) states what reading a repetition of a masked table as a `Veil.MaskedRun` takes.
This module builds a reading for every table whose replay of the inner proof's constraint is a batch over a pads code
(`BatchedReplay`), and states that property at the executable's table (`Composed.coinedOf`).

* `BatchedReplay T r N nA`: the table's `lam` and `theta` for repetition `r` are `batchCoef` and `batchT` of rows that
  read the masked claims, the repetition's masked values and its levels ≥ 1 messages, followed by the sacrifice's
  three rows; its pads columns are the monomials of a Reed–Solomon code of length `N` at the queried points.
* `BatchedReplay.real_point`: at such a table the honest inner prover's view on the repetition's pads and tape is the
  repetition's part of `Table.view`, pointwise.
* `BatchedReplay.reading`: the reading, given `RowsVanish` (each row vanishes at the honest pads; `Table.InnerHolds`
  states only their batch) and the table model's Lemma B.
-/

set_option autoImplicit false

namespace FlockChain.Masked

open FlockSoundness.ZK FlockSoundness.ZK.Table Veil Verity

/-! ## Uniform draws -/

section Uniform

variable {A Xt V : Type} [Fintype A] [Nonempty A] [Fintype Xt] [Nonempty Xt]

/-- A uniform pair is a uniform first entry, then a uniform second. -/
theorem uniform_prod : (PMF.uniformOfFintype (A × Xt)) =
    (PMF.uniformOfFintype A).bind fun a => (PMF.uniformOfFintype Xt).map (Prod.mk a) := by
  classical
  ext ⟨a0, x0⟩
  rw [PMF.bind_apply, tsum_eq_single a0, PMF.map_apply, tsum_eq_single x0]
  · simp [Fintype.card_prod, ENNReal.mul_inv]
  · intro x hx
    simp [Ne.symm hx]
  · intro a ha
    rw [PMF.map_apply]
    simp [Ne.symm ha]

/-- **Resampling a coordinate keeps a uniform draw uniform**: `subst a x` replaces the coordinate `proj a` of `a` by
`x`. -/
theorem uniform_resample (subst : A → Xt → A) (proj : A → Xt) (h1 : ∀ a, subst a (proj a) = a)
    (h2 : ∀ a x, proj (subst a x) = x) (h3 : ∀ a x x', subst (subst a x) x' = subst a x') :
    ((PMF.uniformOfFintype A).bind fun a => (PMF.uniformOfFintype Xt).map (subst a)) = PMF.uniformOfFintype A := by
  have hφ : Function.Bijective fun p : A × Xt => (subst p.1 p.2, proj p.1) := by
    refine Function.Involutive.bijective fun p => ?_
    simp only [h3, h1, h2]
  have e1 : ((PMF.uniformOfFintype A).bind fun a => (PMF.uniformOfFintype Xt).map (subst a)) =
      ((PMF.uniformOfFintype (A × Xt)).map fun p : A × Xt => (subst p.1 p.2, proj p.1)).map Prod.fst := by
    rw [PMF.map_comp, uniform_prod, PMF.map_bind]
    refine congrArg _ (funext fun a => ?_)
    rw [PMF.map_comp]
    rfl
  rw [e1, uniform_map_bijective _ hφ, uniform_prod, PMF.map_bind]
  have : ∀ a : A, ((PMF.uniformOfFintype Xt).map (Prod.mk a)).map Prod.fst = PMF.pure a := fun a => by
    rw [PMF.map_comp]
    exact PMF.map_const _ a
  simp only [this, PMF.bind_pure]

/-- Two functions with the same fiber counts have the same law over uniform draws. -/
theorem SameDist.map_eq {f : A → V} {g : Xt → V} (h : SameDist f g) :
    (PMF.uniformOfFintype A).map f = (PMF.uniformOfFintype Xt).map g := by
  classical
  ext v
  have hf : ∀ {Ω : Type} [Fintype Ω] [Nonempty Ω] (k : Ω → V), (PMF.uniformOfFintype Ω).map k v =
      (Finset.univ.filter fun ω => k ω = v).card / (Fintype.card Ω : ENNReal) := by
    intro Ω _ _ k
    rw [PMF.map_apply, tsum_fintype]
    simp only [PMF.uniformOfFintype_apply, eq_comm (a := v)]
    rw [← Finset.sum_filter, Finset.sum_const, nsmul_eq_mul, div_eq_mul_inv]
  rw [hf, hf, ENNReal.div_eq_div_iff (by simp) (by simp) (by simp) (by simp)]
  have h' : Fintype.card Xt * (Finset.univ.filter fun ω => f ω = v).card =
      Fintype.card A * (Finset.univ.filter fun ω => g ω = v).card := by rw [mul_comm, h v, mul_comm]
  exact_mod_cast h'

end Uniform

set_option synthInstance.maxSize 100000
set_option synthInstance.maxHeartbeats 1000000 -- instance search over the view's and the randomness's product types

variable {F K W Salt Seed D Hi VL : Type} [Field F] [Field K] [CharP F 2] [AddCommGroup Salt] [AddCommGroup Seed]
  [AddCommGroup Hi] [Fintype F] [DecidableEq F] [Fintype Salt] [Fintype Seed] [Fintype Hi]

/-! ## A table whose replay is a batch over a pads code -/

/-- What the rows of repetition `r` read: the masked claims' `ŝ`, the repetition's masked values and its levels ≥ 1
messages. -/
abbrev RepMsgs (T : Table F K W Salt Seed D Hi VL) := (Fin T.nC → Fin 128 → F) × (Fin T.nE → F) × VL

/-- **Repetition `r`'s replay is a batch over a pads code**: the pads sit at the indices `e` of `T.nE + 4` slots, the
sacrifice's indices `tr` among them; `lam` and `theta` are `batchCoef` and `batchT`, at the coefficients `γ`, of `nA`
rows that read `RepMsgs` followed by the sacrifice's three rows at the coin `T.ζ r` and the prover's `(ρ, σ)`; and the
pads columns are the monomials of the code of length `N` on `dom` at the queried points `dom (pos (wq k))`. -/
structure BatchedReplay (T : Table F K W Salt Seed D Hi VL) (r : Fin 2) (N nA : ℕ) where
  dom : Fin N ↪ F
  pos : F → Fin N
  wq : Fin T.nQ → F
  e : PadIdx T.nE ≃ Fin (T.nE + 4)
  tr : Triple (T.nE + 4)
  γ : Fin (nA + 3) → F
  rows : RepMsgs T → Fin nA → Lin F (T.nE + 4)
  fa : tr.fa = e (.inl T.ia)
  fb : tr.fb = e (.inl T.ib)
  tx : tr.tx = e (.inr 0)
  ty : tr.ty = e (.inr 1)
  ab : tr.ab = e (.inr 2)
  tw : tr.tw = e (.inr 3)
  lam : ∀ pre i, T.lam r pre i = batchCoef γ (Fin.append (rows (pre.1, pre.2.1 r, pre.2.2.2.2.2 r))
    (tripleRows tr (T.ζ r) (pre.2.2.2.2.1 r).1 (pre.2.2.2.2.1 r).2)) (e i)
  theta : ∀ pre, T.theta r pre = batchT γ (Fin.append (rows (pre.1, pre.2.1 r, pre.2.2.2.2.2 r))
    (tripleRows tr (T.ζ r) (pre.2.2.2.2.1 r).1 (pre.2.2.2.2.1 r).2))
  Ch : ∀ k i, T.Ch r k i = dom (pos (wq k)) ^ (e i).val
  Cp : ∀ k j, T.Cp r k j = dom (pos (wq k)) ^ (T.nE + 4 + j.val)

namespace BatchedReplay

variable {T : Table F K W Salt Seed D Hi VL} {r : Fin 2} {N nA : ℕ} (B : BatchedReplay T r N nA)

/-- The pads code: `T.nPad` padding symbols and `T.nQ` queries. -/
abbrev code : PadCode F (T.nE + 4) := ⟨N, B.dom, T.nPad, T.nQ, B.pos⟩

/-- The inner proof's coins at the table's. -/
abbrev coins : InnerCoins F nA B.code.q := ⟨T.ζ r, B.γ, T.β r, B.wq⟩

/-- The base pads from the exposed pads `h1`: the product `h_ab` in place, the sacrifice's three slots zero. -/
def pads (h1 : Fin T.nE → F) : Fin (T.nE + 4) → F := fun j => T.hFull (h1, 0, 0) (B.e.symm j)

theorem apart : B.tr.Apart := by
  constructor <;> simp [B.fa, B.fb, B.tx, B.ty, B.ab, B.tw]

theorem set_pads (h1 : Fin T.nE → F) (x y : F) :
    B.tr.set (B.pads h1) x y = fun j => T.hFull (h1, x, y) (B.e.symm j) := by
  funext j
  obtain ⟨i, rfl⟩ := B.e.surjective j
  rcases i with i | i
  · rw [Triple.set_other] <;> simp [pads, hFull, B.tx, B.ty, B.tw]
  · fin_cases i
    · have := Triple.set_tx (B.pads h1) x y B.apart
      rw [B.tx] at this
      simpa [hFull] using this
    · have := Triple.set_ty (B.pads h1) x y B.apart
      rw [B.ty] at this
      simpa [hFull] using this
    · rw [Triple.set_other] <;> simp [pads, hFull, B.tx, B.ty, B.tw]
    · have := Triple.set_tw (tr := B.tr) (B.pads h1) x y
      rw [B.tw] at this
      simpa [hFull] using this

/-- The masked messages the rows read, on the randomness `ω` outside the repetition's pads and the base pads `b`. -/
noncomputable def msgs (w : W) (ω : T.Rand) (b : Fin (T.nE + 4) → F) : RepMsgs T :=
  ((T.view w ω).sHat, (fun i => T.vals r w ω.1 (T.visOf ω) i + b (B.e (.inl i))), (T.view w ω).lig r)

/-- The repetition's part of a view from the masked messages and the inner proof's view. -/
def read (p : RepMsgs T × InnerView F (T.nE + 4) T.nPad T.nQ) : RepAlg T :=
  match p.2.2.2 with
  | some y => (p.1.2.1, p.2.1, (fun i => y.1 (Fin.castAdd _ (B.e i))), (fun j => y.1 (Fin.natAdd _ j)), p.2.2.1,
      y.2.1, y.2.2)
  | none => (p.1.2.1, p.2.1, 0, 0, p.2.2.1, 0, 0)

/-- The randomness with repetition `r`'s inner tape replaced: `h_tx, h_ty`, `pad_h`, and `(μ ‖ pad_μ)`. -/
def substT (ω : T.Rand) (t : PadTape F (T.nE + 4) T.nPad) : T.Rand :=
  (ω.1, ω.2.1, Function.update ω.2.2.1 r ((ω.2.2.1 r).1, t.1, t.2.1),
    Function.update ω.2.2.2.1 r t.2.2.1,
    Function.update ω.2.2.2.2.1 r (fun j => t.2.2.2 (Fin.natAdd _ j)),
    Function.update ω.2.2.2.2.2.1 r (fun i => t.2.2.2 (Fin.castAdd _ (B.e i))),
    ω.2.2.2.2.2.2)

/-- Repetition `r`'s inner tape in the randomness. -/
def projT (ω : T.Rand) : PadTape F (T.nE + 4) T.nPad :=
  ((ω.2.2.1 r).2.1, (ω.2.2.1 r).2.2, ω.2.2.2.1 r,
    Fin.append (fun j => ω.2.2.2.2.2.1 r (B.e.symm j)) (ω.2.2.2.2.1 r))

/-- The randomness with repetition `r`'s exposed pads replaced. -/
def substH (ω : T.Rand) (h1 : Fin T.nE → F) : T.Rand :=
  (ω.1, ω.2.1, Function.update ω.2.2.1 r (h1, (ω.2.2.1 r).2), ω.2.2.2)

theorem resample_tape : ((PMF.uniformOfFintype T.Rand).bind fun ω =>
    (PMF.uniformOfFintype (PadTape F (T.nE + 4) T.nPad)).map (B.substT ω)) = PMF.uniformOfFintype T.Rand := by
  refine uniform_resample B.substT B.projT (fun ω => ?_) (fun ω t => ?_) (fun ω t t' => ?_)
  · simp [substT, projT]
  · have : Fin.append (fun j : Fin (T.nE + 4) => t.2.2.2 (Fin.castAdd T.nPad j))
        (fun j : Fin T.nPad => t.2.2.2 (Fin.natAdd (T.nE + 4) j)) = t.2.2.2 := by
      funext i
      refine Fin.addCases (fun i => ?_) (fun i => ?_) i <;> simp
    simp [substT, projT, this]
  · simp [substT]

theorem resample_pads : ((PMF.uniformOfFintype T.Rand).bind fun ω =>
    (PMF.uniformOfFintype (Fin T.nE → F)).map (substH (r := r) ω)) = PMF.uniformOfFintype T.Rand := by
  refine uniform_resample substH (fun ω => (ω.2.2.1 r).1) (fun ω => ?_) (fun ω t => ?_) (fun ω t t' => ?_) <;>
    simp [substH]

/-- **The honest inner prover's view is the repetition's part of the table's view**, pointwise: on the base pads of
the randomness `ω` and the tape `t`, at a coin vector with `β ≠ 0`. -/
theorem real_point (hβ : T.β r ≠ 0) (w : W) (ω : T.Rand) (t : PadTape F (T.nE + 4) T.nPad) :
    B.read (B.msgs w ω (B.pads (ω.2.2.1 r).1),
      innerProver B.code (B.rows (B.msgs w ω (B.pads (ω.2.2.1 r).1))) B.tr (B.pads (ω.2.2.1 r).1) B.coins t) =
      repAlgOf T r (T.view w (B.substT ω t)) := by
  have hset := B.set_pads (ω.2.2.1 r).1 t.1 t.2.1
  have hm : ((T.view w (B.substT ω t)).pre.1, (T.view w (B.substT ω t)).pre.2.1 r,
      (T.view w (B.substT ω t)).pre.2.2.2.2.2 r) = B.msgs w ω (B.pads (ω.2.2.1 r).1) := by
    refine Prod.ext rfl (Prod.ext (funext fun i => ?_) rfl)
    simp [msgs, pads, View.pre, view, substT, hFull, visOf]
  have hin : (T.view w (B.substT ω t)).pre.2.2.2.2.1 r =
      (-(T.ζ r * B.tr.set (B.pads (ω.2.2.1 r).1) t.1 t.2.1 B.tr.fa + B.tr.set (B.pads (ω.2.2.1 r).1) t.1 t.2.1 B.tr.tx),
        -(B.tr.set (B.pads (ω.2.2.1 r).1) t.1 t.2.1 B.tr.fb + B.tr.set (B.pads (ω.2.2.1 r).1) t.1 t.2.1 B.tr.ty)) := by
    simp [hset, View.pre, view, substT, hFull, innerMsg, B.fa, B.fb, B.tx, B.ty, CharTwo.neg_eq]
  simp only [innerProver, read, hβ, ↓reduceIte]
  refine Prod.ext ?_ (Prod.ext ?_ (Prod.ext ?_ (Prod.ext ?_ (Prod.ext ?_ (Prod.ext ?_ ?_)))))
  · exact (congrArg (fun m => m.2.1) hm).symm
  · exact hin.symm
  · funext i
    simp [hset, repAlgOf, view, substT]
  · funext j
    simp [repAlgOf, view, substT]
  · show _ = ∑ i, T.lam r (T.view w (B.substT ω t)).pre i * _
    simp only [B.lam, hm, hin]
    rw [← Equiv.sum_comp B.e]
    refine Finset.sum_congr rfl fun i _ => ?_
    simp [substT, head]
  · funext k
    show _ = ∑ i, T.Ch r k i * _ + ∑ j, T.Cp r k j * _
    simp only [enc]
    rw [Fin.sum_univ_add]
    congr 1
    · rw [← Equiv.sum_comp B.e]
      refine Finset.sum_congr rfl fun i _ => ?_
      simp [hset, B.Ch, substT, mul_comm]
    · refine Finset.sum_congr rfl fun j _ => ?_
      simp [B.Cp, substT, mul_comm]
  · funext k
    show _ = ∑ i, T.Ch r k i * _ + ∑ j, T.Cp r k j * _
    simp only [enc]
    rw [Fin.sum_univ_add]
    congr 1
    · rw [← Equiv.sum_comp B.e]
      refine Finset.sum_congr rfl fun i _ => ?_
      simp [B.Ch, substT, mul_comm]
    · refine Finset.sum_congr rfl fun j _ => ?_
      simp [B.Cp, substT, mul_comm]

/-! ## The reading -/

/-- The part of a view repetition `r`'s rows read. -/
def repMsgsOf (T : Table F K W Salt Seed D Hi VL) (r : Fin 2) (v : T.View) : RepMsgs T := (v.sHat, v.masked r, v.lig r)

/-- **Each row vanishes at the honest pads**, in every run on the witness `w`, whatever the sacrificed triple.
`Table.InnerHolds` states their batch at the table's `γ` only. -/
def RowsVanish (w : W) : Prop :=
  ∀ (ω : T.Rand) (k : Fin nA),
    (B.rows (B.msgs w ω (B.pads (ω.2.2.1 r).1)) k).eval (fun j => T.hFull (ω.2.2.1 r) (B.e.symm j)) = 0

theorem msgs_pads (w : W) (ω : T.Rand) (h1 : Fin T.nE → F) :
    B.msgs w ω (B.pads h1) = repMsgsOf T r (T.view w (substH (r := r) ω h1)) := by
  refine Prod.ext rfl (Prod.ext (funext fun i => ?_) rfl)
  simp [msgs, pads, repMsgsOf, view, substH, hFull, visOf]

/-- The run on the randomness `ω` outside repetition `r`'s pads: uniform exposed pads, the masked messages on them, and
the rows. -/
noncomputable abbrev run (w : W) (ω : T.Rand) : MaskedRun F (T.nE + 4) nA (RepMsgs T) :=
  ⟨(PMF.uniformOfFintype (Fin T.nE → F)).map B.pads, B.msgs w ω, B.rows⟩

theorem honest (w : W) (hrows : B.RowsVanish w) (ω : T.Rand) : (B.run w ω).Honest (B.code.views B.tr B.coins) := by
  intro b hb
  rw [PMF.mem_support_map_iff] at hb
  obtain ⟨h1, -, rfl⟩ := hb
  refine ⟨by simp [Admissible, pads, hFull, B.ab, B.fa, B.fb], fun u v k => ?_⟩
  rw [B.set_pads]
  have hω : (Function.update ω.2.2.1 r (h1, u, v)) r = (h1, u, v) := Function.update_self ..
  have h := hrows (ω.1, ω.2.1, Function.update ω.2.2.1 r (h1, u, v), ω.2.2.2) k
  dsimp only at h
  rw [hω] at h
  exact h

/-- **The real repetition is the run followed by the honest inner argument.** -/
theorem real_law (hβ : T.β r ≠ 0) (w : W) :
    (PMF.uniformOfFintype T.Rand).map (fun ω => repAlgOf T r (T.view w ω)) =
      (PMF.uniformOfFintype T.Rand).bind fun o => ((B.run w o).real (B.code.views B.tr B.coins)).map B.read := by
  have key : ∀ ω h1, (fun t => B.read (B.msgs w ω (B.pads h1),
      innerProver B.code (B.rows (B.msgs w ω (B.pads h1))) B.tr (B.pads h1) B.coins t)) =
      fun t => repAlgOf T r (T.view w (B.substT (substH (r := r) ω h1) t)) := by
    intro ω h1
    funext t
    have h := B.real_point hβ w (substH (r := r) ω h1) t
    have e : ((substH (r := r) ω h1).2.2.1 r).1 = h1 := by simp [substH]
    rw [e] at h
    exact h
  conv_lhs => rw [← B.resample_tape, ← resample_pads (r := r)]
  simp only [MaskedRun.real, PadCode.views, PMF.map_bind, PMF.bind_bind, PMF.bind_map, PMF.map_comp,
    Function.comp_def, key]

end BatchedReplay

end FlockChain.Masked
