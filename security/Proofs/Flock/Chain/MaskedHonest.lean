import Proofs.Flock.Chain.Honest
import Proofs.Flock.Masked.Properties
import Proofs.Flock.Soundness.Discharge.ZkLink.One
import Proofs.Flock.Soundness.Discharge.ZkLink.Inh

/-!
# The honest prover of the masked table game

The masked table `maskedTable A Hs T` is the deployed `modelTable` at the masked reps (`sessionZC_one`), so the
deployed simulation of one table's live session plays it: `maskedSim`. Its honest prover is the simulated
strategy at the honest live prover, `(maskedSim …).strategy (live z x)`.

* `ViewModel.through`: a view model of the live session, read through a simulation, is a view model of the
  game: the same masked table at every coin vector, the transcript read by `Sim.read`. `Valid` is unchanged
  (`valid_through`).
* `ViewModel.realizes_through`: **the refinement transfers.** If the honest live prover realizes a view model
  of the live session at the live coins the simulation reads the game's coins as, the simulated prover
  realizes the model read through the simulation. So `ViewModel.Realizes` is asked of the live session alone:
  at every coin vector `c` and valid witness `z`, the law over the prover's tape of the bytes the honest live
  prover sends against the coins `d.coins (coins c)` is the model's reading of its real output.
* `MaskedLiveProver`: a `LiveProver` with that refinement as a field, what remains to be proved of the honest
  masked prover of the live session; `MaskedLiveProver.realizes_game` is the game's `Realizes`.
* `complete_maskedTable`: `Verity.Security.Complete` of `maskedTable` for the simulated honest prover.
-/

set_option autoImplicit false

namespace FlockChain.Masked

open Verity Verity.Game FlockSoundness FlockSoundness.Game FlockChain

section Through

variable {α β : Type} {pL : β → Prop} {pg : α → Prop} {L : Game β} {g : Game α}
variable {Cv F K Wit Salt B Dg Hi VL Cc : Type} [Field F] [Field K] [AddCommGroup B]

/-- **A view model of the live session, read through a simulation**: at the game's coins `coins c`, the
game's transcript is the simulation's reading of the live transcript. -/
noncomputable def ViewModel.through (Mo : ViewModel L Cv F K Wit Salt B Dg Hi VL Cc) (d : Sim pL pg L g)
    (coins : Cv → Coins g) : ViewModel g Cv F K Wit Salt B Dg Hi VL Cc :=
  ⟨Mo.tab, Mo.hm, Mo.digT, Mo.sent, Mo.full, fun c v => d.read (coins c) (Mo.read c v)⟩

variable [CharP F 2] [AddCommGroup Salt] [AddCommGroup Hi] [Fintype F] [DecidableEq F] [Fintype K] [DecidableEq K]
  [Fintype Salt] [DecidableEq Salt] [Fintype B] [DecidableEq B] [Fintype Hi] [DecidableEq Hi]

omit [AddCommGroup Salt] [AddCommGroup Hi] [Fintype F] [DecidableEq F] [Fintype K] [DecidableEq K] [DecidableEq Salt]
  [DecidableEq B] [Fintype Hi] [DecidableEq Hi] in
open scoped ENNReal in
/-- The model's conditions read no transcript. -/
theorem ViewModel.valid_through {Mo : ViewModel L Cv F K Wit Salt B Dg Hi VL Cc} {valid : Wit → Prop}
    {δ₁ : ℝ≥0∞} {nPre : ℕ} (hV : Mo.Valid valid δ₁ nPre) (d : Sim pL pg L g) (coins : Cv → Coins g) :
    (Mo.through d coins).Valid valid δ₁ nPre :=
  ⟨hV.leafT, hV.hides, hV.admits, hV.params, hV.reg, hV.inner, hV.pre⟩

omit [DecidableEq F] [Fintype K] [DecidableEq K] [DecidableEq Salt] [DecidableEq B] [DecidableEq Hi] in
/-- **The refinement transfers through a simulation.** If the honest live prover realizes `Mo` at the live
coins `d.coins (coins c)`, the simulated prover realizes `Mo.through d coins` at the game's coins. -/
theorem ViewModel.realizes_through {Tp : Type} [Fintype Tp] [Nonempty Tp]
    (Mo : ViewModel L Cv F K Wit Salt B Dg Hi VL Cc) (d : Sim pL pg L g) (coins : Cv → Coins g)
    (live : Wit → Tp → Strategy L) (valid : Wit → Prop)
    (hlive : Mo.Realizes (fun c => d.coins (coins c)) live valid) :
    (Mo.through d coins).Realizes coins (fun w x => d.strategy (live w x)) valid :=
  fun c w hw => path_law_of_live d (live w) (coins c) (Mo.real c w) (Mo.read c) (hlive c w hw)

/-- **An honest prover of a live session, with what completeness and zero knowledge need of it**: a
`LiveProver` that realizes the live view model `Mo` at the live coins the simulation `d` reads the game's
coins as. -/
structure MaskedLiveProver {Tp : Type} [Fintype Tp] [Nonempty Tp] (Mo : ViewModel L Cv F K Wit Salt B Dg Hi VL Cc)
    (d : Sim pL pg L g) (coins : Cv → Coins g) (valid : Wit → Prop) (δ : ℝ)
    extends LiveProver L pL Wit Tp valid δ where
  realizes : Mo.Realizes (fun c => d.coins (coins c)) prover valid

omit [DecidableEq F] [Fintype K] [DecidableEq K] [DecidableEq Salt] [DecidableEq B] [DecidableEq Hi] in
/-- The simulated prover realizes the model read through the simulation. -/
theorem MaskedLiveProver.realizes_game {Tp : Type} [Fintype Tp] [Nonempty Tp]
    {Mo : ViewModel L Cv F K Wit Salt B Dg Hi VL Cc} {d : Sim pL pg L g} {coins : Cv → Coins g}
    {valid : Wit → Prop} {δ : ℝ} (P : MaskedLiveProver (Tp := Tp) Mo d coins valid δ) :
    (Mo.through d coins).Realizes coins (fun w x => d.strategy (P.prover w x)) valid :=
  Mo.realizes_through d coins P.prover valid P.realizes

end Through

/-! ## The masked table -/

open FlockSoundness.Model FlockSoundness.Refine FlockSoundness.Discharge.ZkLink FlockSoundness.Discharge.ZkSession

local notation "𝔽" => FlockLevel3.GF128

variable {K D Sl : Type} [Field K] [Fintype K] [DecidableEq K] [Inhabited D] [Inhabited Sl] {mPts : ℕ}

section Table

variable (A : Arith 𝔽 K) (Hs : Hashes 𝔽 D Sl) (T : TabZK 𝔽 mPts) (pL : LiveOut mPts → Prop)
  (opn : Array ByteArray → OpensZ 𝔽 D Sl) (dg : ByteArray → ByteArray) (dec : ℕ → ByteArray → List Msg)
  (one : ℕ → Bool) (fin : Fin 2 → Array ByteArray → List Msg) (capOf : ByteArray → Fin 1 → Cap D) (N : ℕ)
  (hdec : Decodes (fun (caps : Fin 1 → Cap D) pend os => [outZC Hs T (caps 0) pend os]) pL
    (fun outs => (outs.getD 0 dfltOutZC).accepted = true) opn dec one fin capOf (repZCAt A Hs T))

/-- **The simulation of one table's live session by the masked table game** (`simTable` at `maskedTable`). -/
noncomputable def maskedSim :
    Sim pL (fun outs : List (OutZC 𝔽 D Sl) => (outs.getD 0 dfltOutZC).accepted = true)
      (liveTable dg mPts N) (maskedTable A Hs T) :=
  cast (congrArg (Sim pL _ (liveTable dg mPts N)) ((sessionZC_one A Hs T).trans (maskedSession_single A Hs T)))
    (simTable (fun (caps : Fin 1 → Cap D) pend os => [outZC Hs T (caps 0) pend os]) pL
      (fun outs => (outs.getD 0 dfltOutZC).accepted = true) opn dg dec one fin capOf N (repZCAt A Hs T)
      (allInh_repZCAt A Hs T) hdec)

/-- **Completeness of one masked Flock table** for the simulated honest prover: on a witness `z` satisfying
the table's statement, the game rejects `(maskedSim …).strategy (P.prover z x)` with probability at most `δ`
at every tape `x`. -/
theorem complete_maskedTable {Tp : Type} {δ : ℝ}
    (P : LiveProver (liveTable dg mPts N) pL (Witness T.S.m) Tp T.S.Satisfies δ) :
    Security.Complete (fun (_ : Unit) z => T.S.Satisfies z)
      (fun _ z x => (maskedSim A Hs T pL opn dg dec one fin capOf N hdec).strategy (P.prover z x))
      id (fun σ c _ => play (maskedTable A Hs T) σ c) (fun _ outs => (outs.getD 0 dfltOutZC).accepted = true)
      (fun _ z ev => ∀ x, mean (fun t : Tape (maskedTable A Hs T)
          ((maskedSim A Hs T pL opn dg dec one fin capOf N hdec).strategy (P.prover z x)) =>
        ind ev (x, embed _ _ t)) ≤ δ) :=
  P.complete _

end Table

end FlockChain.Masked
