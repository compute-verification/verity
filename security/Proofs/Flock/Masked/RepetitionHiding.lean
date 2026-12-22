import Proofs.Flock.Masked.IdealLeaves
import Proofs.Veil.Hiding

/-!
# Flock's masked repetition as a VEIL masked run

`rep_shvzk` proves that one repetition's view is simulated, as a projection of the table model's Lemma B
(`ZK.Table.table_shvzk`), which treats the pads, the inner proof and level 0 in one argument. VEIL's hiding result,
`Veil.veil_real_eq`, is about a `Veil.MaskedRun` and the pads code's inner views. This module states what reading the
repetition as such a run takes, and derives the repetition's simulation from VEIL's result under it.

* `RepAsMaskedRun T r C tr c M w w0`: **the reading**. A masked run whose base pads are honest for the inner
  argument and whose masked messages have a witness-free law, with a function `read` such that the repetition's real
  view on `w` is `read` of the run's real view, and the simulator's on `w0` is `read` of the simulated masked messages
  followed by the inner argument's simulator. Its two law equations, `real` and `sim`, are the gap: nothing in the
  tree proves them. The table model keeps the verifier's replay of the inner proof's batched constraint abstract
  (`Table.lam`, `Table.theta`), so they need a table whose replay is the batch of the run's rows,
  `lam r pre = batchCoef γ (Fin.append (rowsOf pre) (tripleRows tr ζ ρ σ))` and `theta r pre = batchT γ` of the same
  rows, read through `PadIdx T.nE ≃ Fin s`, and whose `Ch`, `Cp` are the rows of `enc C.dom` at the queried positions.
* `RepAsMaskedRun.rep_simulated`: under a reading, with a hiding pads code, the repetition's real view and the
  simulator's have one law, by `Veil.veil_real_eq`. This is `rep_shvzk`'s conclusion, reached through VEIL.

A reading says nothing of the game: it neither proves nor reduces the two premises of `zkFlock_properties` that tie the
table model to the masked table game, `Premises.valid` (the model's conditions at each coin vector) and the honest
prover's `realizes` (the honest transcript is a reading of the model's output). What it would replace is inside the
model: the part of Lemma B that treats the pads and the inner proof.
-/

set_option autoImplicit false

namespace FlockChain.Masked

open FlockSoundness.ZK FlockSoundness.ZK.Table Veil

set_option synthInstance.maxSize 100000
set_option synthInstance.maxHeartbeats 1000000 -- instance search over the view's and the randomness's product types

variable {F K W Salt Seed D Hi VL : Type} [Field F] [Field K] [CharP F 2] [AddCommGroup Salt] [AddCommGroup Seed]
  [AddCommGroup Hi] [Fintype F] [DecidableEq F] [Fintype Salt] [Fintype Seed] [Fintype Hi]

/-- **Repetition `r` of a masked table, read as a VEIL masked run** at the pads code `C`, the sacrifice's indices `tr`
and the inner proof's coins `c`, for the witness `w` and the simulator's dummy witness `w0`. -/
structure RepAsMaskedRun (T : Table F K W Salt Seed D Hi VL) (r : Fin 2) {s nA : ℕ} (C : PadCode F s)
    (tr : Triple s) (c : InnerCoins F nA C.q) (M : Type) (w w0 : W) where
  /-- The repetition's base pads, its masked messages and the rows they determine. -/
  run : MaskedRun F s nA M
  /-- The base pads are admissible and make every row vanish, whatever the sacrificed triple. -/
  honest : run.Honest (C.views tr c)
  /-- The simulator's masked messages, which read no witness. -/
  simMsgs : PMF M
  /-- The masked messages' law is the simulator's (for Flock's masked values, `masked_hides`). -/
  hidden : run.base.map run.msgs = simMsgs
  /-- The repetition's view, read off the masked messages and the inner argument's view. -/
  read : M × InnerView F s C.nP C.q → RepView T
  /-- The real repetition is the run followed by the honest inner argument. -/
  real : (PMF.uniformOfFintype T.Rand).map (fun ω => repOf T r (T.view w ω)) = (run.real (C.views tr c)).map read
  /-- The simulated repetition is the simulated messages followed by the inner argument's simulator. -/
  sim : (PMF.uniformOfFintype T.SimRand).map (fun σ => repOf T r (T.sim w0 σ)) =
    (simMsgs.bind ((C.views tr c).simK run.rowsOf)).map read

/-- **Under a reading, the repetition is simulated, by VEIL's result**: with a hiding pads code, the repetition's real
view on `w` and the simulator's on `w0` have one law. -/
theorem RepAsMaskedRun.rep_simulated {T : Table F K W Salt Seed D Hi VL} {r : Fin 2} {s nA : ℕ} {C : PadCode F s}
    {tr : Triple s} {c : InnerCoins F nA C.q} {M : Type} {w w0 : W} (Rd : RepAsMaskedRun T r C tr c M w w0)
    (hC : C.HidingParams) (htr : tr.Apart) :
    (PMF.uniformOfFintype T.Rand).map (fun ω => repOf T r (T.view w ω)) =
      (PMF.uniformOfFintype T.SimRand).map (fun σ => repOf T r (T.sim w0 σ)) := by
  rw [Rd.real, Rd.sim, veil_real_eq Rd.run _ (C.views_shvzk hC tr htr c) Rd.honest, Rd.hidden]

end FlockChain.Masked
