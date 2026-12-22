import Proofs.Flock.Masked.RepetitionHiding
import Proofs.Flock.Soundness.Discharge.Composed.Setup
import Proofs.Flock.Soundness.ZK.Abort
import Proofs.Flock.Soundness.ZK.Complete
import Proofs.Flock.Soundness.ZK.PadNonvanishing40

/-!
# A reading of a table's repetition as a VEIL masked run

`RepAsMaskedRun` (`RepetitionHiding`) states what reading a repetition of a masked table as a `Veil.MaskedRun` takes.
This module builds a reading for every table whose replay of the inner proof's constraint is a batch over a pads code
(`BatchedReplay`), and shows the executable's table (`Composed.coinedOf`) is one.

* `BatchedReplay T r N nA`: the table's `lam` and `theta` for repetition `r` are `batchCoef` and `batchT` of `nA` rows
  that read the masked claims, the repetition's masked values and its levels ≥ 1 messages, followed by the sacrifice's
  three rows; its pads columns are the monomials of a Reed–Solomon code of length `N` at the queried points.
* `BatchedReplay.real_point`, `sim_point`: at such a table the honest inner prover's view on the repetition's pads and
  tape is the repetition's part of `Table.view`, and the inner simulator's view is that part of `Table.sim`, pointwise
  at `β ≠ 0`. `real_law` and `sim_law` are the two laws: the prover's randomness resampled at the repetition's pads and
  tape is uniform, and the simulator's fresh `C_h` is the padding's columns of a uniform padding (`Table.PadsOnto`).
* `BatchedReplay.reading`: the reading. Its `hidden` is the projection of the table model's Lemma B (`table_shvzk`)
  onto the masked messages; its `honest` takes `RowsVanish`, that each of the `nA` rows vanishes at the honest pads.
  `Table.InnerHolds` states only their batch at the table's `γ`.
* `BatchedReplay.rep_simulated`: the repetition's simulation through `Veil.veil_real_eq`, for a hiding pads code.
* `Composed.coinedReplay`: the executable's table is a `BatchedReplay` at `padEquiv`, `trOf`, the replay's first seven
  rows and the pads code on the points `p + 1` (`padDom`), which hides. `coined_rows`, `coinedReplay_rowsVanish`: its
  rows vanish at the honest pads. `coinedReading`, `coined_rep_simulated`: so its repetitions have a reading and are
  simulated, from the setup's premises. `coined_card_pre` counts its pre-final leaves.

## What a table must supply

`BatchedReplay` asks three things of a table: its pads sit at indices `e : PadIdx nE ≃ Fin (nE + 4)` with the
sacrifice's six among them; its `lam` and `theta` are `batchCoef` and `batchT`, at some `γ`, of rows that read only the
masked claims, the repetition's masked values and its levels ≥ 1 messages, followed by the sacrifice's three rows at
`ζ` and the prover's `(ρ, σ)`; and its pads columns `Ch`, `Cp` are the monomials of one Reed–Solomon code at the queried
points. `RowsVanish` is the one hypothesis beyond the table model's own (`ZkParams`, the public region values,
`InnerHolds`): VEIL's inner relation is on each row, and `InnerHolds` is the single equation `⟨λ, h⟩ = θ`, the rows'
combination at the table's one `γ`, from which no row's vanishing follows. At `coinedOf` it holds row by row, by
construction (`coinedReplay_rowsVanish`): at a setup's table whose statement has a mask slot, a coin vector whose
outer zerocheck coins aren't `1`, and a witness satisfying the statement whose registered values are the public ones.
At an outer coin `1` the honest pads miss the constraint, and the honest prover refuses that coin vector.
-/

set_option autoImplicit false

namespace FlockArgument.Masked

open FlockSoundness.ZK FlockSoundness.ZK.Table Veil Verity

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

omit [CharP F 2] [AddCommGroup Salt] [AddCommGroup Seed] [AddCommGroup Hi] [Fintype F] [DecidableEq F] [Fintype Salt]
  [Fintype Seed] [Fintype Hi] in
theorem apart : B.tr.Apart := by
  constructor <;> simp [B.fa, B.fb, B.tx, B.ty, B.ab, B.tw]

omit [CharP F 2] [AddCommGroup Salt] [AddCommGroup Seed] [AddCommGroup Hi] [Fintype F] [DecidableEq F] [Fintype Salt]
  [Fintype Seed] [Fintype Hi] in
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

omit [CharP F 2] [DecidableEq F] in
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

omit [CharP F 2] [DecidableEq F] in
theorem resample_pads : ((PMF.uniformOfFintype T.Rand).bind fun ω =>
    (PMF.uniformOfFintype (Fin T.nE → F)).map (substH (r := r) ω)) = PMF.uniformOfFintype T.Rand := by
  refine uniform_resample substH (fun ω => (ω.2.2.1 r).1) (fun ω => ?_) (fun ω t => ?_) (fun ω t t' => ?_) <;>
    simp [substH]

omit [AddCommGroup Salt] [AddCommGroup Seed] [AddCommGroup Hi] [Fintype F] [Fintype Salt] [Fintype Seed] [Fintype Hi] in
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

omit [AddCommGroup Salt] [AddCommGroup Seed] [AddCommGroup Hi] [Fintype F] [DecidableEq F] [Fintype Salt] [Fintype Seed]
  [Fintype Hi] in
theorem msgs_pads (w : W) (ω : T.Rand) (h1 : Fin T.nE → F) :
    B.msgs w ω (B.pads h1) = repMsgsOf T r (T.view w (substH (r := r) ω h1)) := by
  refine Prod.ext rfl (Prod.ext (funext fun i => ?_) rfl)
  simp [msgs, pads, repMsgsOf, view, substH, hFull, visOf]

omit [AddCommGroup Salt] [AddCommGroup Seed] [AddCommGroup Hi] [Fintype F] [DecidableEq F] [Fintype Salt] [Fintype Seed]
  [Fintype Hi] in
theorem msgs_self (w : W) (ω : T.Rand) : B.msgs w ω (B.pads (ω.2.2.1 r).1) = repMsgsOf T r (T.view w ω) := by
  refine Prod.ext rfl (Prod.ext (funext fun i => ?_) rfl)
  simp [msgs, pads, repMsgsOf, view, hFull, visOf]

/-- The run on the randomness `ω` outside repetition `r`'s pads: uniform exposed pads, the masked messages on them, and
the rows. -/
noncomputable abbrev run (w : W) (ω : T.Rand) : MaskedRun F (T.nE + 4) nA (RepMsgs T) :=
  ⟨(PMF.uniformOfFintype (Fin T.nE → F)).map B.pads, B.msgs w ω, B.rows⟩

omit [AddCommGroup Salt] [AddCommGroup Seed] [AddCommGroup Hi] [Fintype Salt] [Fintype Seed] [Fintype Hi] in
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

variable [Fintype K] [DecidableEq K] [DecidableEq Salt] [DecidableEq Seed] [DecidableEq Hi]

/-- **The masked messages' law is witness-free**: it is the simulator's, by the table model's Lemma B. -/
theorem hidden_law (hP : ZkParams T) (w : W) (hreg : T.sReg w = T.pubReg) (hinner : T.InnerHolds w) (w0 : W) :
    ((PMF.uniformOfFintype T.Rand).bind fun o => ((B.run w o).base).map (B.run w o).msgs) =
      (PMF.uniformOfFintype T.SimRand).map fun σ => repMsgsOf T r (T.sim w0 σ) := by
  classical
  have hs := (T.table_shvzk hP.rank hP.padOnto hP.wr hP.padsOnto hP.beta w hreg hinner w0).comp (repMsgsOf T r)
  have h := uniform_map_eq_of_card (f := fun ω => repMsgsOf T r (T.view w ω))
    (g := fun σ => repMsgsOf T r (T.sim w0 σ)) fun v => by convert hs v
  rw [← h]
  conv_rhs => rw [← resample_pads (r := r)]
  simp only [PMF.map_bind, PMF.map_comp, Function.comp_def, B.msgs_pads]

/-! ### The simulator -/

/-- What `S_shvzk` draws afresh for repetition `r`'s inner proof: `(ρ, σ)`, the opened `C_h`, `Y₂` and `Y₁`. -/
abbrev SimDraw (T : Table F K W Salt Seed D Hi VL) :=
  (F × F) × (Fin T.nQ → F) × (Fin T.nPad → F) × (PadIdx T.nE → F)

/-- `S_shvzk`'s randomness with repetition `r`'s fresh inner draws replaced. -/
def substS (σ : T.SimRand) (x : SimDraw T) : T.SimRand :=
  (σ.1, σ.2.1, (σ.2.2.1.1, Function.update σ.2.2.1.2 r ((σ.2.2.1.2 r).1, x.1)),
    (σ.2.2.2.1, Function.update σ.2.2.2.2.1 r x.2.1, Function.update σ.2.2.2.2.2.1 r x.2.2.1,
      Function.update σ.2.2.2.2.2.2 r x.2.2.2))

omit [CharP F 2] [DecidableEq F] [Fintype K] [DecidableEq K] [DecidableEq Salt] [DecidableEq Seed] [DecidableEq Hi] in
theorem resample_sim : ((PMF.uniformOfFintype T.SimRand).bind fun σ =>
    (PMF.uniformOfFintype (SimDraw T)).map (substS (r := r) σ)) = PMF.uniformOfFintype T.SimRand := by
  refine uniform_resample substS
    (fun σ => ((σ.2.2.1.2 r).2, σ.2.2.2.2.1 r, σ.2.2.2.2.2.1 r, σ.2.2.2.2.2.2 r))
    (fun σ => ?_) (fun σ t => ?_) (fun σ t t' => ?_) <;> simp [substS]

/-- **The inner simulator's tape as `S_shvzk`'s fresh draws**: `(ρ, σ)` as drawn, `C_h` the padding's columns, and
`Y₂`, `Y₁` the two parts of `y`. -/
def simTape : PadTape F (T.nE + 4) T.nPad →+ SimDraw T where
  toFun t := ((t.1, t.2.1), (fun k => ∑ j, T.Cp r k j * t.2.2.1 j), (fun j => t.2.2.2 (Fin.natAdd _ j)),
    (fun i => t.2.2.2 (Fin.castAdd _ (B.e i))))
  map_zero' := by
    refine Prod.ext rfl (Prod.ext (funext fun k => ?_) (Prod.ext rfl rfl))
    simp
  map_add' a b := by
    refine Prod.ext rfl (Prod.ext (funext fun k => ?_) (Prod.ext rfl rfl))
    simp [mul_add, Finset.sum_add_distrib]

omit [CharP F 2] [AddCommGroup Salt] [AddCommGroup Seed] [AddCommGroup Hi] [Fintype F] [DecidableEq F] [Fintype Salt]
  [Fintype Seed] [Fintype Hi] [Fintype K] [DecidableEq K] [DecidableEq Salt] [DecidableEq Seed] [DecidableEq Hi] in
theorem simTape_surjective (hpads : T.PadsOnto) : Function.Surjective B.simTape := by
  intro x
  obtain ⟨p, hp⟩ := hpads r x.2.1
  refine ⟨(x.1.1, x.1.2, p, Fin.append (fun j => x.2.2.2 (B.e.symm j)) x.2.2.1), ?_⟩
  refine Prod.ext rfl (Prod.ext hp (Prod.ext ?_ ?_)) <;> funext i <;> simp [simTape]

omit [AddCommGroup Salt] [AddCommGroup Seed] [AddCommGroup Hi] [Fintype F] [Fintype Salt] [Fintype Seed] [Fintype Hi]
  [Fintype K] [DecidableEq K] [DecidableEq Salt] [DecidableEq Seed] [DecidableEq Hi] in
/-- **The inner simulator's view is the repetition's part of `S_shvzk`'s view**, pointwise: on the simulated masked
messages and the tape `t`, at a coin vector with `β ≠ 0`. -/
theorem sim_point (hβ : T.β r ≠ 0) (w0 : W) (σ : T.SimRand) (t : PadTape F (T.nE + 4) T.nPad) :
    B.read (repMsgsOf T r (T.sim w0 σ), innerSim B.code (B.rows (repMsgsOf T r (T.sim w0 σ))) B.tr B.coins t) =
      repAlgOf T r (T.sim w0 (substS (r := r) σ (B.simTape t))) := by
  have hm : ((T.sim w0 (substS (r := r) σ (B.simTape t))).pre.1, (T.sim w0 (substS (r := r) σ (B.simTape t))).pre.2.1 r,
      (T.sim w0 (substS (r := r) σ (B.simTape t))).pre.2.2.2.2.2 r) = repMsgsOf T r (T.sim w0 σ) := by
    refine Prod.ext rfl (Prod.ext ?_ rfl)
    simp [repMsgsOf, View.pre, sim, substS]
  have hin : (T.sim w0 (substS (r := r) σ (B.simTape t))).pre.2.2.2.2.1 r = (t.1, t.2.1) := by
    simp [View.pre, sim, substS, simTape]
  simp only [innerSim, read, hβ, ↓reduceIte]
  refine Prod.ext ?_ (Prod.ext ?_ (Prod.ext ?_ (Prod.ext ?_ (Prod.ext ?_ (Prod.ext ?_ ?_)))))
  · exact (congrArg (fun m => m.2.1) hm).symm
  · exact hin.symm
  · funext i
    simp [repAlgOf, sim, substS, simTape]
  · funext j
    simp [repAlgOf, sim, substS, simTape]
  · show _ = (∑ i, T.lam r (T.sim w0 (substS (r := r) σ (B.simTape t))).pre i * _ -
      T.theta r (T.sim w0 (substS (r := r) σ (B.simTape t))).pre) / T.β r
    simp only [B.lam, B.theta, hm, hin]
    congr 2
    rw [← Equiv.sum_comp B.e]
    refine Finset.sum_congr rfl fun i _ => ?_
    simp [substS, simTape, head]
  · funext k
    show _ = (substS (r := r) σ (B.simTape t)).2.2.2.2.1 r k
    simp only [enc]
    rw [Fin.sum_univ_add]
    simp [substS, simTape, B.Cp, mul_comm]
  · funext k
    show _ = (∑ i, T.Ch r k i * _ + ∑ j, T.Cp r k j * _ - (substS (r := r) σ (B.simTape t)).2.2.2.2.1 r k) / T.β r
    simp only [enc]
    rw [Fin.sum_univ_add (fun i : Fin (T.nE + 4 + T.nPad) => t.2.2.2 i * B.dom (B.pos (B.wq k)) ^ (i : ℕ)),
      Fin.sum_univ_add (fun i : Fin (T.nE + 4 + T.nPad) =>
        Fin.append (0 : Fin (T.nE + 4) → F) t.2.2.1 i * B.dom (B.pos (B.wq k)) ^ (i : ℕ))]
    congr 2
    · congr 1
      · rw [← Equiv.sum_comp B.e]
        refine Finset.sum_congr rfl fun i _ => ?_
        simp [B.Ch, substS, simTape, mul_comm]
      · refine Finset.sum_congr rfl fun j _ => ?_
        simp [B.Cp, substS, simTape, mul_comm]
    · simp [substS, simTape, B.Cp, mul_comm]

omit [Fintype K] [DecidableEq K] [DecidableEq Salt] [DecidableEq Seed] [DecidableEq Hi] in
/-- **The simulated repetition is the simulated messages followed by the inner argument's simulator.** -/
theorem sim_law (hβ : T.β r ≠ 0) (hpads : T.PadsOnto) (w0 : W) :
    (PMF.uniformOfFintype T.SimRand).map (fun σ => repAlgOf T r (T.sim w0 σ)) =
      (((PMF.uniformOfFintype T.SimRand).map fun σ => repMsgsOf T r (T.sim w0 σ)).bind
        ((B.code.views B.tr B.coins).simK B.rows)).map B.read := by
  have key : ∀ σ, (fun t => B.read (repMsgsOf T r (T.sim w0 σ),
      innerSim B.code (B.rows (repMsgsOf T r (T.sim w0 σ))) B.tr B.coins t)) =
      fun t => repAlgOf T r (T.sim w0 (substS (r := r) σ (B.simTape t))) := fun σ =>
    funext fun t => B.sim_point hβ w0 σ t
  have hφ := uniform_map_addHom B.simTape (B.simTape_surjective hpads)
  conv_lhs => rw [← resample_sim (r := r), ← hφ]
  simp only [InnerViews.simK, PadCode.views, PMF.map_bind, PMF.bind_map, PMF.map_comp, Function.comp_def, key]

/-- **The reading**: repetition `r` of a table whose replay is a batch over a pads code, as a VEIL masked run. The
outer randomness is the prover's whole randomness, of which the run redraws the repetition's exposed pads and the inner
argument its tape. -/
noncomputable def reading (hP : ZkParams T) (w : W) (hreg : T.sReg w = T.pubReg) (hinner : T.InnerHolds w)
    (hrows : B.RowsVanish w) (w0 : W) : RepAsMaskedRun T r B.code B.tr B.coins (RepMsgs T) T.Rand w w0 where
  outer := PMF.uniformOfFintype T.Rand
  base := fun o => (B.run w o).base
  msgs := B.msgs w
  rowsOf := B.rows
  honest := B.honest w hrows
  simMsgs := (PMF.uniformOfFintype T.SimRand).map fun σ => repMsgsOf T r (T.sim w0 σ)
  hidden := B.hidden_law hP w hreg hinner w0
  read := B.read
  real := B.real_law (hP.beta r) w
  sim := B.sim_law (hP.beta r) hP.padsOnto w0

/-- **A repetition of a table whose replay is a batch over a hiding pads code is simulated, by VEIL's result**: its
real view on `w` and `S_shvzk`'s on `w0` have one law, through `Veil.veil_real_eq` on the reading. -/
theorem rep_simulated (hP : ZkParams T) (w : W) (hreg : T.sReg w = T.pubReg) (hinner : T.InnerHolds w)
    (hrows : B.RowsVanish w) (w0 : W) (hC : B.code.HidingParams) :
    (PMF.uniformOfFintype T.Rand).map (fun ω => repAlgOf T r (T.view w ω)) =
      (PMF.uniformOfFintype T.SimRand).map (fun σ => repAlgOf T r (T.sim w0 σ)) :=
  (B.reading hP w hreg hinner hrows w0).rep_simulated hC B.apart

end BatchedReplay

end FlockArgument.Masked

/-! ## The executable's table -/

namespace FlockSoundness.Discharge.Composed

open Game Spot.Sampling Exec Refine Flock Model ZkSession ZkLink ZkExec DecodeZL FlockLevel3 ZkView
open FlockArgument.Masked Veil

local notation "𝔽" => FlockLevel3.GF128

set_option synthInstance.maxSize 100000
set_option synthInstance.maxHeartbeats 1000000 -- instance search over the view's and the randomness's product types

variable {mPts : ℕ} (P : LigProver) (Tz : TabZK 𝔽 mPts) (st : Stmt) (c : CoinsZK (RestOf Tz st)) (r : Fin 2)

/-- The pads code's points `p + 1`, at the positions below `2^63`. -/
def padDom : Fin (2 ^ 63) ↪ 𝔽 :=
  ⟨fun j => fOf (⟨(j.val + 1).toUInt64, 0⟩ : F128), fun a b h => Fin.ext (pt_injective a.isLt b.isLt h)⟩

open Classical in
/-- A point's position in `padDom` (`0` off it). -/
noncomputable def padPosOf (x : 𝔽) : Fin (2 ^ 63) := if h : ∃ j, padDom j = x then h.choose else ⟨0, by positivity⟩

theorem padDom_padPosOf (j : Fin (2 ^ 63)) : padDom (padPosOf (padDom j)) = padDom j := by
  have h : ∃ i, padDom i = padDom j := ⟨j, rfl⟩
  simp only [padPosOf, h, ↓reduceDIte]
  exact h.choose_spec

theorem padEquiv_val {nE : ℕ} (i : ZK.PadIdx nE) : (padEquiv nE i).val = padIdx i := by
  rcases i with i | j
  · simp [padEquiv, padIdx]
  · fin_cases j <;> simp [padEquiv, padIdx, tailPerm]

theorem ix_inl {nE k : ℕ} (hk : k < nE) : ix nE k = padEquiv nE (.inl ⟨k, hk⟩) :=
  Fin.ext (by simp [padEquiv, ix, Nat.mod_eq_of_lt (by omega : k < nE + 4)])

theorem ix_inr {nE : ℕ} (j : Fin 4) : ix nE (nE + (tailPerm j).val) = padEquiv nE (.inr j) := by
  have := (tailPerm j).isLt
  exact Fin.ext (by simp [padEquiv, ix, Nat.mod_eq_of_lt (by omega : nE + (tailPerm j).val < nE + 4)])

/-- The replay's ten rows are its first seven, which the triple's `(ρ, σ)` doesn't enter, then the triple's three. -/
theorem rowsOf_split {nE nC : ℕ} (v : Fin nE → 𝔽) (sh : Fin nC → Fin 128 → 𝔽) (T' : FlockLevel3.GF256) (ρσ : 𝔽 × 𝔽) :
    rowsOf Tz st c r v sh T' ρσ = Fin.append (fun k : Fin 7 => rowsOf Tz st c r v sh T' (0, 0) (Fin.castAdd 3 k))
      (tripleRows (trOf nE (layOf Tz st)) (innerEps Tz st c r) ρσ.1 ρσ.2) := by
  funext k
  refine Fin.addCases (fun k => ?_) (fun k => ?_) k <;> simp [rowsOf, Fin.append_left, Fin.append_right]

/-- The opened pads positions' points are on `padDom`. -/
theorem padPt_on (L : ℕ) (qs : List ℕ) (k : Fin Zk.Q) :
    padDom (padPosOf (fOf (⟨(padPos (max (min L (2 ^ 63)) Zk.Q) Zk.Q qs k + 1).toUInt64, 0⟩ : F128))) =
      fOf (⟨(padPos (max (min L (2 ^ 63)) Zk.Q) Zk.Q qs k + 1).toUInt64, 0⟩ : F128) := by
  have hQ : Zk.Q ≤ max (min L (2 ^ 63)) Zk.Q := le_max_right _ _
  have hL : max (min L (2 ^ 63)) Zk.Q ≤ 2 ^ 63 := max_le (min_le_right _ _) (by decide)
  exact padDom_padPosOf ⟨_, lt_of_lt_of_le (padPos_lt qs hQ k) hL⟩

theorem hab_eq : (layOf Tz st).hab = padLenOf Tz st - 4 := by
  simp only [padLenOf, layOf, Zk.PadLayout.len, Zk.PadLayout.tw]
  omega

theorem padLen_eq : padLenOf Tz st = padLenOf Tz st - 4 + 4 := by
  simp only [padLenOf, Zk.PadLayout.len, Zk.PadLayout.tw]
  omega

/-- **The executable's table replays a batch over the pads code**: repetition `r` of `coinedOf`'s table at the coins
`c`, with the pads at their layout indices (`padEquiv`), the layout's triple (`trOf`), the replay's first seven rows
and its `γ`, and the pads code on the points `p + 1` at the opened pads positions. -/
noncomputable def coinedReplay : BatchedReplay ((coinedOf P Tz st).T c).tab r (2 ^ 63) 7 where
  dom := padDom
  pos := padPosOf
  wq := fun k => fOf (⟨(padPos (max (min (bodyOf Tz st).padN (2 ^ 63)) Zk.Q) Zk.Q
    ((bodyOf Tz st).padQueries r c.rest) k + 1).toUInt64, 0⟩ : F128)
  e := padEquiv _
  tr := trOf _ (layOf Tz st)
  γ := innerGamma Tz st c r
  rows := fun m k => rowsOf Tz st c r m.2.1 m.1 m.2.2.1 (0, 0) (Fin.castAdd 3 k)
  fa := ix_inl _
  fb := ix_inl _
  tx := (congrArg (ix (padLenOf Tz st - 4)) (lay_triple Tz st (hab_eq Tz st)).2.2.1).trans (ix_inr 0)
  ty := (congrArg (ix (padLenOf Tz st - 4)) (lay_triple Tz st (hab_eq Tz st)).2.2.2.1).trans (ix_inr 1)
  ab := (congrArg (ix (padLenOf Tz st - 4)) (hab_eq Tz st)).trans (ix_inr 2)
  tw := (congrArg (ix (padLenOf Tz st - 4)) (lay_triple Tz st (hab_eq Tz st)).2.2.2.2).trans (ix_inr 3)
  lam := fun pre i => by
    show batchCoef _ (rowsOf Tz st c r (pre.2.1 r) pre.1 (pre.2.2.2.2.2 r).1 (pre.2.2.2.2.1 r)) _ = _
    rw [rowsOf_split]
    rfl
  theta := fun pre => by
    show batchT _ (rowsOf Tz st c r (pre.2.1 r) pre.1 (pre.2.2.2.2.2 r).1 (pre.2.2.2.2.1 r)) = _
    rw [rowsOf_split]
    rfl
  Ch := fun k i =>
    (congrArg₂ (· ^ ·) (padPt_on (bodyOf Tz st).padN ((bodyOf Tz st).padQueries r c.rest) k)
      (padEquiv_val (nE := padLenOf Tz st - 4) i)).symm
  Cp := fun k j =>
    (congrArg₂ (· ^ ·) (padPt_on (bodyOf Tz st).padN ((bodyOf Tz st).padQueries r c.rest) k)
      (congrArg (· + j.val) (padLen_eq Tz st).symm)).symm

theorem coinedReplay_hiding : (coinedReplay P Tz st c r).code.HidingParams :=
  ⟨show Zk.Q ≤ Zk.K_PAD by decide, fun i => pt_ne_zero i.isLt⟩

/-
The proof of `coined_rows` below, after its `intro`, is the text of `innerOf_holds_rep_of`'s proof in
`Composed/Inner/Holds.lean` from the line after its `intro k` to its end: that theorem establishes the bridges
`rows_honest` reads, applies it per row, and exports only the batch (`batch_of_rows`). Once it is split into a per-row
theorem followed by `batch_of_rows`, `coined_rows` is that per-row theorem and this copy goes.
-/
/-- **Each of repetition `r`'s ten replayed rows vanishes at the honest pads**, at a `--zk` table of a setup: at every
coin vector whose repetition-`r` outer coins aren't `1`, every valid witness whose registered values are the public
ones, and every run. The proof is `innerOf_holds_rep_of`'s, which batches these rows and states their batch. -/
theorem coined_rows (hwf : StmtWF st) (hS : Tz.S = stmtOf st hwf (regionsOf st)) (M : MaskSetup st)
    (hdm : avoidsMask st = true) :
    let C := coinedOf P Tz st
    ∀ c (r : Fin 2), (∀ x ∈ C.rOuter c r, x ≠ 1) → ∀ w, C.Valid w → (C.T c).tab.sReg w = (C.T c).tab.pubReg →
      ∀ ω (k : Fin (7 + 3)),
        (rowsOf Tz st c r ((ZK.Table.View.pre (C.T c).tab ((C.T c).tab.view w ω)).2.1 r)
          (ZK.Table.View.pre (C.T c).tab ((C.T c).tab.view w ω)).1
          ((ZK.Table.View.pre (C.T c).tab ((C.T c).tab.view w ω)).2.2.2.2.2 r).1
          ((ZK.Table.View.pre (C.T c).tab ((C.T c).tab.view w ω)).2.2.2.2.1 r) k).eval
          ((C.T c).tab.hFull (ω.2.2.1 r) ∘ (padEquiv (C.T c).tab.nE).symm) = 0 := by
  intro C c r hr w hw hreg ω k
  have hE : (layOf (Tz) st).hab = (C.T c).tab.nE := by
    show _ = padLenOf _ _ - 4
    simp only [padLenOf, layOf, Zk.PadLayout.len, Zk.PadLayout.tw]
    omega
  obtain ⟨hfa, hfb, htx, hty, htw⟩ := lay_triple _ _ hE
  have hv : (ZK.Table.View.pre (C.T c).tab ((C.T c).tab.view w ω)).2.1 r =
      honestMasked (Tz) st c r (zWith st w ω.1) (ω.2.1.2.1 r)
        ((C.T c).tab.hFull (ω.2.2.1 r) ∘ (padEquiv (C.T c).tab.nE).symm) := funext fun i => by
    show _ + _ = _ + _
    refine congrArg (_ + ·) ?_
    rw [Function.comp_apply, show (padEquiv (C.T c).tab.nE).symm (Fin.castAdd 4 i) = .inl i from
      (Equiv.symm_apply_eq _).2 (Fin.ext (by simp [padEquiv]))]
    rfl
  have hinner : (ZK.Table.View.pre (C.T c).tab ((C.T c).tab.view w ω)).2.2.2.2.1 r =
      (innerEps (Tz) st c r *
          ((C.T c).tab.hFull (ω.2.2.1 r) ∘ (padEquiv (C.T c).tab.nE).symm)
            (ix (C.T c).tab.nE (layOf (Tz) st).fa) +
        ((C.T c).tab.hFull (ω.2.2.1 r) ∘ (padEquiv (C.T c).tab.nE).symm)
          (ix (C.T c).tab.nE (layOf (Tz) st).tx),
       ((C.T c).tab.hFull (ω.2.2.1 r) ∘ (padEquiv (C.T c).tab.nE).symm)
          (ix (C.T c).tab.nE (layOf (Tz) st).fb) +
        ((C.T c).tab.hFull (ω.2.2.1 r) ∘ (padEquiv (C.T c).tab.nE).symm)
          (ix (C.T c).tab.nE (layOf (Tz) st).ty)) := by
    rw [comp_symm_lt _ _ hfa, comp_symm_lt _ _ hfb, htx, hty, comp_symm_tail _ 1 (by omega),
      comp_symm_tail _ 2 (by omega)]
    rfl
  have hab : ((C.T c).tab.hFull (ω.2.2.1 r) ∘ (padEquiv (C.T c).tab.nE).symm)
        (ix (C.T c).tab.nE (layOf (Tz) st).hab) =
      ((C.T c).tab.hFull (ω.2.2.1 r) ∘ (padEquiv (C.T c).tab.nE).symm)
          (ix (C.T c).tab.nE (layOf (Tz) st).fa) *
        ((C.T c).tab.hFull (ω.2.2.1 r) ∘ (padEquiv (C.T c).tab.nE).symm)
          (ix (C.T c).tab.nE (layOf (Tz) st).fb) := by
    rw [comp_symm_lt _ _ hfa, comp_symm_lt _ _ hfb,
      show ix (C.T c).tab.nE (layOf (Tz) st).hab = ix (C.T c).tab.nE ((C.T c).tab.nE + 0) from
        congrArg _ hE, comp_symm_tail _ 0 (by omega)]
    rfl
  have htw' : ((C.T c).tab.hFull (ω.2.2.1 r) ∘ (padEquiv (C.T c).tab.nE).symm)
        (ix (C.T c).tab.nE (layOf (Tz) st).tw) =
      ((C.T c).tab.hFull (ω.2.2.1 r) ∘ (padEquiv (C.T c).tab.nE).symm)
          (ix (C.T c).tab.nE (layOf (Tz) st).tx) *
        ((C.T c).tab.hFull (ω.2.2.1 r) ∘ (padEquiv (C.T c).tab.nE).symm)
          (ix (C.T c).tab.nE (layOf (Tz) st).ty) := by
    rw [htw, htx, hty, comp_symm_tail _ 1 (by omega), comp_symm_tail _ 2 (by omega), comp_symm_tail _ 3 (by omega)]
    rfl
  have hmS : st.m = (Tz).S.m := by rw [hS]; rfl
  have hkS : st.c.kLog = (Tz).S.kLog := by rw [hS]; rfl
  have hm7 : 7 ≤ (Tz).S.m := by have := (Tz).hm; omega
  obtain ⟨hnd, hlt⟩ := maskWordsOf_ok st M.m M.mask
  rw [hmS] at hlt
  have hs0 : ∀ v : Fin 128, fOf (shArr (ZK.Table.View.pre (C.T c).tab ((C.T c).tab.view w ω)).1 (2 * r.val))[v.val]! = shat hm7
      (RingSwitch.claimOf (Tz).S.m (Lincheck.lcAbClaim (Tz).S.m (Tz).S.kLog
        (rhoF (Tz) st c r) (tsF (Tz) st c r) (c.rest.rPrime r))) (zWith st w ω.1) v := by
    intro v
    have h2r : 2 * r.val < Zk.RANK_POINTS := by have := r.isLt; simp only [Zk.RANK_POINTS]; omega
    have hcl : Lincheck.lcAbClaim (Tz).S.m (Tz).S.kLog
        (rhoF (Tz) st c r) (tsF (Tz) st c r) (c.rest.rPrime r) =
        (claimsOf c.rest r)[0]! := by
      rw [← hmS, ← hkS]; rfl
    have hpt : pointsOf c.rest ⟨2 * r.val, h2r⟩ = ((claimsOf c.rest r)[0]!).x.toList.drop 1 := by
      show ((claimsOf c.rest (if 2 * r.val < 2 then 0 else 1))[2 * r.val % 2]!).x.toList.drop 1 = _
      rw [show 2 * r.val % 2 = 0 by omega, rep_of_lt r (2 * r.val) (by omega)]
    have hx : (Lincheck.lcAbClaim (Tz).S.m (Tz).S.kLog
        (rhoF (Tz) st c r) (tsF (Tz) st c r) (c.rest.rPrime r)).x.size =
        (Tz).S.m - 6 := by
      have := (Tz).S.hk
      simp only [Lincheck.lcAbClaim, rhoF, tsF, Array.size_append, Array.size_reverse, Array.size_ofFn,
        Array.size_extract]
      omega
    rw [RingSwitch.shat_eqWord _ _ hx, hcl, extract_one_toList, ← hpt]
    refine Eq.trans ?_ (sHat_shat st hm7 w rfl ω.1 hnd hlt
      (fun x => fOf (eqWord (pointsOf c.rest ⟨2 * r.val, h2r⟩) x)) v)
    rw [shArr, getElem!_pos _ v.val (by simp), Array.getElem_ofFn]
    unfold sHatAt
    split
    · rfl
    · exact absurd h2r ‹_›
  have hs1 : ∀ v : Fin 128, fOf (shArr (ZK.Table.View.pre (C.T c).tab ((C.T c).tab.view w ω)).1 (2 * r.val + 1))[v.val]! = shat hm7
      (RingSwitch.claimOf (Tz).S.m (cClaim (Tz) st c r)) (zWith st w ω.1) v := by
    intro v
    have h2r : 2 * r.val + 1 < Zk.RANK_POINTS := by have := r.isLt; simp only [Zk.RANK_POINTS]; omega
    have hcl : cClaim (Tz) st c r = (claimsOf c.rest r)[1]! := rfl
    have hpt : pointsOf c.rest ⟨2 * r.val + 1, h2r⟩ = ((claimsOf c.rest r)[1]!).x.toList.drop 1 := by
      show ((claimsOf c.rest (if 2 * r.val + 1 < 2 then 0 else 1))[(2 * r.val + 1) % 2]!).x.toList.drop 1 = _
      rw [show (2 * r.val + 1) % 2 = 1 by omega, rep_of_lt r (2 * r.val + 1) (by omega)]
    have hx : (cClaim (Tz) st c r).x.size = (Tz).S.m - 6 := by
      have := (Tz).hm
      simp only [cClaim, rF, Array.size_append, FlockLevel3.pinned_size, Array.size_ofFn]
      omega
    rw [RingSwitch.shat_eqWord _ _ hx, hcl, extract_one_toList, ← hpt]
    refine Eq.trans ?_ (sHat_shat st hm7 w rfl ω.1 hnd hlt
      (fun x => fOf (eqWord (pointsOf c.rest ⟨2 * r.val + 1, h2r⟩) x)) v)
    rw [shArr, getElem!_pos _ v.val (by simp), Array.getElem_ofFn]
    unfold sHatAt
    split
    · rfl
    · exact absurd h2r ‹_›
  rw [hv, hinner]
  refine rows_honest (Tz) st c r (zWith st w ω.1) (ω.2.1.2.1 r) _ hE hmS hkS ?hw
    (rF_ne_one _ _ c r hr) ?hA ?hB _ hs0 hs1 ?hk0 ?hL ?hT ((C.T c).tab.y1' w ω.1 ω.2.1.2.1 r)
    (fun _ => rfl) hab htw' k
  -- the executable statement's sizes are the table's, and the schedule's lane split
  case hk0 =>
    have := (Tz).hshape.2.2.1
    have := (Tz).hmsch
    omega
  case hL =>
    show 2 ^ (Tz).sch.level₀.logCols = _
    have := (Tz).hshape.2.2.1
    have := (Tz).hmsch
    rw [Accounting.Schedule.level₀]
    congr 1
    omega
  -- the prover's table `z = (w, u)` satisfies the statement
  case hw =>
    have key : ∀ (S' : Statement) (_ : S' = stmtOf st hwf (regionsOf st)) (w : Witness S'.m), S'.Satisfies w →
        S'.Satisfies (zWith st w ω.1) := by
      intro S' hS' w hw
      subst hS'
      exact satisfies_zWith st hwf (regionsOf st) M.m M.mask (maskIsolated_of_layout st hwf (maskLayout_of M hdm))
        w hw ω.1 rfl
    exact key _ hS w hw
  -- the clear `final_a`, `final_b` are the `a`, `b` claims at the zerocheck's coins
  case hA =>
    exact finalA_holds _ (six_le _) _ _ _ _ (fun i => by rw [aT, dite_eq_left i.isLt]) _ _ _
  case hB =>
    exact finalB_holds _ (six_le _) _ _ _ _ (fun i => by rw [bT, dite_eq_left i.isLt]) _ _ _
  -- the masked claims' `ŝ` is the honest `shat` at the replay's claims, and the opening's target is `Σ_y f(y)·b(y)`
  -- the opening's target is `Σ_y f(y)·b(y)`: ring switching claim by claim (`recombine_sum`)
  case hT =>
    have hrec : ∀ k : Fin (2 + 2 * st.regions.size),
        recombine execArith (swAt (Tz) st c r (ZK.Table.View.pre (C.T c).tab ((C.T c).tab.view w ω)).1 k.val) (fun i => fOf (c.rest.rpp r k i)) =
        ∑ y' : Fin (2 ^ ((Tz).S.m - 7)), wordOf (zWith st w ω.1) y'.val *
          Model.phi execArith (fun i => fOf (c.rest.rpp r k i)) (Model.eqAt (claimX (Tz) st c r k.val) y'.val) := by
      intro k
      refine recombine_sum execArith execArith_correct hm7 _ _ (wordOf_bits hm7 (zWith st w ω.1)) _ _
        (fun v => ?_) _
      rcases k with ⟨k, hk⟩
      by_cases h0 : k = 0
      · subst h0
        have h := hs0 v
        rw [shArr, getElem!_pos _ v.val (by simp), Array.getElem_ofFn] at h
        unfold swAt
        rw [ite_eq_left rfl]
        refine h.trans (Finset.sum_congr rfl fun y' _ => ?_)
        congr 2
        funext j
        unfold claimX
        rw [ite_eq_left rfl]
        exact abTail _ _ c r hmS hkS (j.val + 1) (by omega)
      by_cases h1 : k = 1
      · subst h1
        have h := hs1 v
        rw [shArr, getElem!_pos _ v.val (by simp), Array.getElem_ofFn] at h
        unfold swAt
        rw [ite_eq_right h0, ite_eq_left rfl]
        refine h.trans (Finset.sum_congr rfl fun y' _ => ?_)
        congr 2
        funext j
        unfold claimX
        rw [ite_eq_right h0, ite_eq_left rfl]
        exact cTail _ _ c r hmS (j.val + 1) (by omega)
      have h2 : k - 2 < 2 * st.regions.size := by omega
      unfold swAt
      rw [ite_eq_right h0, ite_eq_right h1]
      show dite _ _ _ = _
      rw [dite_eq_left h2]
      refine (congrFun (congrFun hreg ⟨k - 2, h2⟩) v).symm.trans ?_
      show (∑ x : Fin (2 ^ ((Tz).S.m - 7)), _) = _
      refine Finset.sum_congr rfl fun x _ => ?_
      rw [claimX_region _ _ c r k (by omega) h2 hmS]
      by_cases hx : x.val ∈ maskWordsOf st
      · have h0 := regions_off_of_words M.m (avoidsMask_words hdm) c.rest.link ⟨k - 2, h2⟩ x.val hx
        rw [h0, fOf_zero, zero_mul]
        show fOf (eqWord (regionPtOf st c.rest.link ⟨k - 2, h2⟩) x.val) * _ = 0
        rw [h0, fOf_zero, zero_mul]
      · refine congrArg (fOf (eqWord (regionPtOf st c.rest.link ⟨k - 2, h2⟩) x.val) * ·) ?_
        have hz := zWith_off st hm7 w rfl ω.1 x v hx
        rw [castF_eq]
        unfold wordBit
        rw [dite_eq_left (show 128 * x.val + v.val < 2 ^ _ from (addr128 hm7 x v).isLt)]
        exact congrArg (fun b : ZMod 2 => ((b.val : ℕ) : FlockLevel3.GF128)) hz.symm
    unfold openT
    refine (Finset.sum_congr rfl fun k _ => congrArg (fOf (c.rest.rsGamma r k) * ·) (hrec k)).trans ?_
    exact sum_swap_mul (fun k => fOf (c.rest.rsGamma r k)) (wordOf (zWith st w ω.1))
      (fun k y' => Model.phi execArith (fun i => fOf (c.rest.rpp r k i))
        (Model.eqAt (claimX (Tz) st c r k.val) y'))

/-- **`RowsVanish` at the executable's table**: at a setup's table, a coin vector whose repetition-`r` outer coins
aren't `1` and a valid witness whose registered values are the public ones. -/
theorem coinedReplay_rowsVanish (hwf : StmtWF st) (hS : Tz.S = stmtOf st hwf (regionsOf st)) (M : MaskSetup st)
    (hdm : avoidsMask st = true) (hr : ∀ x ∈ (coinedOf P Tz st).rOuter c r, x ≠ 1) (w : Witness Tz.S.m)
    (hw : (coinedOf P Tz st).Valid w)
    (hreg : ((coinedOf P Tz st).T c).tab.sReg w = ((coinedOf P Tz st).T c).tab.pubReg) :
    (coinedReplay P Tz st c r).RowsVanish w := by
  intro ω k
  have h := coined_rows P Tz st hwf hS M hdm c r hr w hw hreg ω (Fin.castAdd 3 k)
  rw [rowsOf_split, Fin.append_left] at h
  rw [(coinedReplay P Tz st c r).msgs_self w ω]
  exact h

/-- **The table's parameter conditions at the executable's table**, at a setup's table and a coin vector the honest
prover doesn't refuse (`coinedOf_setup_of`, with Flock ZK's level-0 padding onto by `padOnto_M1`). -/
theorem coinedOf_zkParams (hwf : StmtWF st) (hS : Tz.S = stmtOf st hwf (regionsOf st)) (M : MaskSetup st)
    (hdm : avoidsMask st = true) (hc : (coinedOf P Tz st).Admits c) : ZkParams ((coinedOf P Tz st).T c).tab := by
  obtain ⟨-, -, -, -, -, hL, ht, hSz, hT⟩ := coinedOf_setup_of P Tz st hwf hS M hdm
  obtain ⟨⟨hpos, hlt⟩, -, hrank, hGp, hW, hpads, hβ, -⟩ := hT c hc
  exact ⟨hrank, FlockSoundness.ZK.padOnto_M1 _ execArith execArith_correct _ hL ht hSz (fOf Zk.PAD_C) _ hpos hlt hGp
    (ZK.padNonvanishing40 _ hL), hW, hpads, hβ⟩

/-- **Repetition `r` of the executable's table, read as a VEIL masked run**: at a setup's table (`hS`, `M`, `hdm`), a
coin vector the honest prover doesn't refuse, and a valid witness `w` whose registered values are the public ones. -/
noncomputable def coinedReading (hwf : StmtWF st) (hS : Tz.S = stmtOf st hwf (regionsOf st)) (M : MaskSetup st)
    (hdm : avoidsMask st = true) (hc : (coinedOf P Tz st).Admits c) (w : Witness Tz.S.m)
    (hw : (coinedOf P Tz st).Valid w)
    (hreg : ((coinedOf P Tz st).T c).tab.sReg w = ((coinedOf P Tz st).T c).tab.pubReg) (w0 : Witness Tz.S.m) :
    RepAsMaskedRun ((coinedOf P Tz st).T c).tab r (coinedReplay P Tz st c r).code (coinedReplay P Tz st c r).tr
      (coinedReplay P Tz st c r).coins (RepMsgs ((coinedOf P Tz st).T c).tab) ((coinedOf P Tz st).T c).tab.Rand w w0 :=
  (coinedReplay P Tz st c r).reading (coinedOf_zkParams P Tz st c hwf hS M hdm hc) w hreg
    (fun ω r' => innerOf_holds_rep_of P Tz st hwf hS M hdm c r' (hc.2.2.2 r') w hw hreg ω)
    (coinedReplay_rowsVanish P Tz st c r hwf hS M hdm (hc.2.2.2 r) w hw hreg) w0

/-- **Repetition `r` of the executable's table is simulated, by VEIL's result**: under `coinedReading`'s premises, its
real view on the valid witness `w` and `S_shvzk`'s on any `w0` have one law. -/
theorem coined_rep_simulated (hwf : StmtWF st) (hS : Tz.S = stmtOf st hwf (regionsOf st)) (M : MaskSetup st)
    (hdm : avoidsMask st = true) (hc : (coinedOf P Tz st).Admits c) (w : Witness Tz.S.m)
    (hw : (coinedOf P Tz st).Valid w)
    (hreg : ((coinedOf P Tz st).T c).tab.sReg w = ((coinedOf P Tz st).T c).tab.pubReg) (w0 : Witness Tz.S.m) :
    (PMF.uniformOfFintype ((coinedOf P Tz st).T c).tab.Rand).map
        (fun ω => repAlgOf ((coinedOf P Tz st).T c).tab r (((coinedOf P Tz st).T c).tab.view w ω)) =
      (PMF.uniformOfFintype ((coinedOf P Tz st).T c).tab.SimRand).map
        (fun σ => repAlgOf ((coinedOf P Tz st).T c).tab r (((coinedOf P Tz st).T c).tab.sim w0 σ)) :=
  (coinedReading P Tz st c r hwf hS M hdm hc w hw hreg w0).rep_simulated (coinedReplay_hiding P Tz st c r)
    (coinedReplay P Tz st c r).apart

/-- **The pre-final leaves of the executable's table**: level 0's `2^logLen₀` leaves, each repetition's `padN` pads
leaves and its commitment to `τ`, where at most `2^logLen₀` level-0 positions and at most `padN` pads positions are
opened. -/
theorem coined_card_pre (ht : Tz.t ≤ 2 ^ Tz.sch.level₀.logLen) (hN : Zk.Q ≤ padNOf Tz st) :
    Fintype.card ((coinedOf P Tz st).T c).tab.Pre = 2 ^ Tz.sch.level₀.logLen + 2 * padNOf Tz st + 2 := by
  simp only [Fintype.card_sum, Fintype.card_prod, Fintype.card_fin]
  show Tz.t + (2 * Zk.Q + 2) + (2 ^ Tz.sch.level₀.logLen - Tz.t + 2 * (padNOf Tz st - Zk.Q)) = _
  omega

end FlockSoundness.Discharge.Composed
