import Proofs.Flock.Masked.IdealLeaves
import Proofs.Veil.Hiding

/-!
# Flock's masked repetition as a VEIL masked run

`rep_shvzk` proves that one repetition's view is simulated, as a projection of the table model's Lemma B
(`ZK.Table.table_shvzk`), which treats the pads, the inner proof and level 0 in one argument. VEIL's hiding result,
`Veil.veil_real_eq`, is about a `Veil.MaskedRun` and the pads code's inner views. This module states what reading the
repetition as such a run takes, and derives the repetition's simulation from VEIL's result under it.

* `repAlgOf`: the part of a repetition's view VEIL speaks of: the masked values, `(ρ, σ)`, `Y₁`, `Y₂`, `τ` and the
  opened pads columns. The rest of `repOf` (`τ`'s salt and commitment, the pads tree's salts and leaves) is drawn from
  randomness no masked run holds.
* `RepAsMaskedRun T r C tr c M Outer w w0`: **the reading**. The prover's randomness outside the repetition's pads
  and inner tape (`outer`: the mask slot, level 0's hiding, the other repetition) fixes a masked run; the masked
  messages hold everything the rows read (the masked values, the masked claims, the restart's `T'`), and their law
  over the outer randomness and the pads is witness-free (`hidden`); `read` gives the repetition's view. Its two law
  equations, `real` and `sim`, are the gap.
* `RepAsMaskedRun.rep_simulated`: under a reading, with a hiding pads code, the repetition's real view and the
  simulator's have one law, by `Veil.veil_real_eq`. This is `rep_shvzk`'s conclusion on `repAlgOf`, through VEIL.

## Where a reading could be proved

The table model keeps the verifier's replay of the inner proof's batched constraint abstract (`Table.lam`,
`Table.theta`), so `real` and `sim` hold only of a table whose replay is the batch of a masked run's rows. One such
table exists in the tree: the executable's, `Composed.coinedOf` (`Composed/Inner.lean`), where
`lam = batchCoef γ (Fin.append rows (tripleRows tr ε ρ σ))` through `padEquiv : PadIdx nE ≃ Fin (nE + 4)`,
`theta = batchT γ` of the same ten rows, and the pads code's rows are the monomials at the opened positions. No reading
is proved there. It takes: the masked messages `M` as the masked values with the masked claims' `ŝ` and `T'`;
`hidden` from the projection of `table_shvzk` onto those; and `real`, `sim` by unfolding `Table.view` and `Table.sim`
against `innerProver` and `innerSim` at `γ`, `ε`, `β` and the queries of that table's coins.

A reading says nothing of the game: it neither proves nor reduces the two premises of `zkFlock_properties` that tie the
table model to the masked table game, `Premises.valid` and the honest prover's `realizes`. What it would replace is
inside the model: the part of Lemma B that treats the pads and the inner proof.
-/

set_option autoImplicit false

namespace FlockChain.Masked

open FlockSoundness.ZK FlockSoundness.ZK.Table Veil

set_option synthInstance.maxSize 100000
set_option synthInstance.maxHeartbeats 1000000 -- instance search over the view's and the randomness's product types

variable {F K W Salt Seed D Hi VL : Type} [Field F] [Field K] [CharP F 2] [AddCommGroup Salt] [AddCommGroup Seed]
  [AddCommGroup Hi] [Fintype F] [DecidableEq F] [Fintype Salt] [Fintype Seed] [Fintype Hi]

/-- The part of a repetition's view VEIL speaks of: its masked values, `(ρ, σ)`, `Y₁`, `Y₂`, `τ` and the opened
pads columns. -/
abbrev RepAlg (T : Table F K W Salt Seed D Hi VL) :=
  (Fin T.nE → F) × (F × F) × (PadIdx T.nE → F) × (Fin T.nPad → F) × F × (Fin T.nQ → F) × (Fin T.nQ → F)

/-- That part of a view, for repetition `r`. -/
def repAlgOf (T : Table F K W Salt Seed D Hi VL) (r : Fin 2) (v : T.View) : RepAlg T :=
  (v.masked r, v.inner r, v.Y1 r, v.Y2 r, v.tau r, v.ch r, v.cm r)

/-- **Repetition `r` of a masked table, read as a VEIL masked run** at the pads code `C`, the sacrifice's indices `tr`
and the inner proof's coins `c`, for the witness `w` and the simulator's dummy witness `w0`. -/
structure RepAsMaskedRun (T : Table F K W Salt Seed D Hi VL) (r : Fin 2) {s nA : ℕ} (C : PadCode F s)
    (tr : Triple s) (c : InnerCoins F nA C.q) (M Outer : Type) (w w0 : W) where
  /-- The prover's randomness outside the repetition's pads and inner tape. -/
  outer : PMF Outer
  /-- The repetition's base pads and its masked messages, at each outer randomness. -/
  base : Outer → PMF (Fin s → F)
  msgs : Outer → (Fin s → F) → M
  /-- The rows the masked messages determine. -/
  rowsOf : M → Fin nA → Lin F s
  /-- The base pads are admissible and make every row vanish, whatever the sacrificed triple. -/
  honest : ∀ o, (⟨base o, msgs o, rowsOf⟩ : MaskedRun F s nA M).Honest (C.views tr c)
  /-- The simulator's masked messages, which read no witness. -/
  simMsgs : PMF M
  /-- The masked messages' law, over the outer randomness and the pads, is the simulator's. -/
  hidden : (outer.bind fun o => (base o).map (msgs o)) = simMsgs
  /-- The repetition's view, read off the masked messages and the inner argument's view. -/
  read : M × InnerView F s C.nP C.q → RepAlg T
  /-- The real repetition is the run followed by the honest inner argument. -/
  real : (PMF.uniformOfFintype T.Rand).map (fun ω => repAlgOf T r (T.view w ω)) =
    outer.bind fun o => ((⟨base o, msgs o, rowsOf⟩ : MaskedRun F s nA M).real (C.views tr c)).map read
  /-- The simulated repetition is the simulated messages followed by the inner argument's simulator. -/
  sim : (PMF.uniformOfFintype T.SimRand).map (fun σ => repAlgOf T r (T.sim w0 σ)) =
    (simMsgs.bind ((C.views tr c).simK rowsOf)).map read

/-- **Under a reading, the repetition is simulated, by VEIL's result**: with a hiding pads code, the repetition's real
view on `w` and the simulator's on `w0` have one law. -/
theorem RepAsMaskedRun.rep_simulated {T : Table F K W Salt Seed D Hi VL} {r : Fin 2} {s nA : ℕ} {C : PadCode F s}
    {tr : Triple s} {c : InnerCoins F nA C.q} {M Outer : Type} {w w0 : W}
    (Rd : RepAsMaskedRun T r C tr c M Outer w w0) (hC : C.HidingParams) (htr : tr.Apart) :
    (PMF.uniformOfFintype T.Rand).map (fun ω => repAlgOf T r (T.view w ω)) =
      (PMF.uniformOfFintype T.SimRand).map (fun σ => repAlgOf T r (T.sim w0 σ)) := by
  have hrun : ∀ o, ((⟨Rd.base o, Rd.msgs o, Rd.rowsOf⟩ : MaskedRun F s nA M).real (C.views tr c)).map Rd.read =
      (((Rd.base o).map (Rd.msgs o)).bind ((C.views tr c).simK Rd.rowsOf)).map Rd.read := fun o =>
    congrArg _ (veil_real_eq ⟨Rd.base o, Rd.msgs o, Rd.rowsOf⟩ _ (C.views_shvzk hC tr htr c) (Rd.honest o))
  rw [Rd.real, Rd.sim, ← Rd.hidden, PMF.bind_bind, PMF.map_bind]
  exact congrArg _ (funext hrun)

end FlockChain.Masked
