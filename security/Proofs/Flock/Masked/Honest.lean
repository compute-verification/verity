import Proofs.Flock.Chain.Honest
import Proofs.Flock.Masked.Properties
import Proofs.Flock.Soundness.Discharge.ZkLink.One
import Proofs.Flock.Soundness.Discharge.ZkLink.Inh

/-!
# The honest prover of the masked table game, and the table's three properties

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
* `complete_maskedTable`: `Verity.Security.Complete` of `maskedTable` for the simulated honest prover.
* `LiveProver`: **what remains to be proved about the live session**: an honest live prover, the probability that the
  code's verdict holds of it, and the refinement of a view model of the live session at the live coins.
* `zkFlock_properties`: the masked table is knowledge sound, and complete and SHVZK for the prover a `LiveProver`
  gives through the simulation.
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

open Classical in
/-- **What remains to be proved about the live session**, for a view model `Mo` of it, a simulation `d` of it by the
game and the game's coins of each coin vector: an honest live prover; the code's verdict `pL` holds of it with
probability at least `1 − δ` on every valid witness and tape; and it realizes `Mo` at the live coins the simulation
reads the game's coins as. -/
structure LiveProver (Mo : ViewModel L Cv F K Wit Salt B Dg Hi VL Cc) (d : Sim pL pg L g) (coins : Cv → Coins g)
    (valid : Wit → Prop) (Tp : Type) [Fintype Tp] [Nonempty Tp] (δ : ℝ) where
  live : Wit → Tp → Strategy L
  verdict : ∀ w, valid w → ∀ x, 1 - δ ≤ expect (ind pL) L (live w x)
  realizes : Mo.Realizes (fun c => d.coins (coins c)) live valid

omit [CharP F 2] [AddCommGroup Salt] [AddCommGroup Hi] [Fintype F] [DecidableEq F] [Fintype K] [DecidableEq K]
  [Fintype Salt] [DecidableEq Salt] [Fintype B] [DecidableEq B] [Fintype Hi] [DecidableEq Hi] in
/-- The game's honest prover: the simulated strategy at the honest live prover. -/
noncomputable def LiveProver.prover {Mo : ViewModel L Cv F K Wit Salt B Dg Hi VL Cc} {d : Sim pL pg L g}
    {coins : Cv → Coins g} {valid : Wit → Prop} {Tp : Type} [Fintype Tp] [Nonempty Tp] {δ : ℝ}
    (P : LiveProver Mo d coins valid Tp δ) (w : Wit) (x : Tp) : Strategy g :=
  d.strategy (P.live w x)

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
the table's statement, the game rejects `(maskedSim …).strategy (live z x)` with probability at most `δ` at
every tape `x`, when the code's verdict `pL` holds of the honest live prover with probability at least
`1 − δ`. -/
theorem complete_maskedTable {Tp : Type} (live : Witness T.S.m → Tp → Strategy (liveTable dg mPts N)) (δ : ℝ)
    (hlive : ∀ z, T.S.Satisfies z → ∀ x, 1 - δ ≤ expect (ind pL) (liveTable dg mPts N) (live z x)) :
    Security.Complete (fun (_ : Unit) z => T.S.Satisfies z)
      (fun _ z x => (maskedSim A Hs T pL opn dg dec one fin capOf N hdec).strategy (live z x))
      id (fun σ c _ => play (maskedTable A Hs T) σ c) (fun _ outs => (outs.getD 0 dfltOutZC).accepted = true)
      (fun _ z ev => ∀ x, mean (fun t : Tape (maskedTable A Hs T)
          ((maskedSim A Hs T pL opn dg dec one fin capOf N hdec).strategy (live z x)) =>
        ind ev (x, embed _ _ t)) ≤ δ) :=
  complete_of_live _ _ live δ hlive

set_option synthInstance.maxSize 100000 in
set_option synthInstance.maxHeartbeats 1000000 in
open Classical in
open scoped ENNReal in
/-- **`zk_flock` for one Flock table: knowledge sound, complete and SHVZK**, for the table's statement `T.S`, one game
and one prover type. Knowledge soundness is for the named extractor and needs `A.Correct` alone. Completeness (within
`δ`) and SHVZK (within `2·nPre·δ₁`, for the named simulator of the model read through the simulation) are for the
simulated honest prover of a `LiveProver`, with the view model's conditions `hV`. -/
theorem zkFlock_properties {Cv Salt B Dg Hi VL Cc : Type} [AddCommGroup B] [AddCommGroup Salt] [AddCommGroup Hi]
    [Fintype Salt] [DecidableEq Salt] [Fintype B] [DecidableEq B] [Fintype Hi] [DecidableEq Hi] [CharP 𝔽 2]
    (hA : A.Correct)
    (runs : ℕ) (hK : 1 ≤ runs) {Mo : ViewModel (liveTable dg mPts N) Cv 𝔽 K (Witness T.S.m) Salt B Dg Hi VL Cc}
    {δ₁ : ℝ≥0∞} {nPre : ℕ} (hV : Mo.Valid T.S.Satisfies δ₁ nPre) {coins : Cv → Coins (maskedTable A Hs T)}
    {Tp : Type} [Fintype Tp] [Nonempty Tp] {δ : ℝ}
    (P : LiveProver Mo (maskedSim A Hs T pL opn dg dec one fin capOf N hdec) coins T.S.Satisfies Tp δ)
    (z₀ : Witness T.S.m) :
    RerunSound (maskedTable A Hs T) (fun outs => (outs.getD 0 dfltOutZC).accepted = true) T.S.Satisfies
        (answer A Hs T id) runs (knowledgeError A Hs T runs) ∧
      Security.Complete (fun (_ : Unit) z => T.S.Satisfies z) (fun _ z x => P.prover z x) id
        (fun σ c _ => play (maskedTable A Hs T) σ c) (fun _ outs => (outs.getD 0 dfltOutZC).accepted = true)
        (fun _ z ev => ∀ x, mean (fun t : Tape (maskedTable A Hs T) (P.prover z x) =>
          ind ev (x, embed (maskedTable A Hs T) (P.prover z x) t)) ≤ δ) ∧
      Security.SHVZK (Dist := PMF) (fun (_ : Unit) z => T.S.Satisfies z) (fun _ z x => P.prover z x) coins
        (fun σ c _ => path (maskedTable A Hs T) σ c) (PMF.uniformOfFintype Tp)
        (· = (Mo.through (maskedSim A Hs T pL opn dg dec one fin capOf N hdec) coins).simulator z₀)
        (StatClose (2 * nPre * δ₁)) :=
  ⟨rerun_sound A hA Hs T _ id (fun _ h => h) runs hK,
    complete_maskedTable A Hs T pL opn dg dec one fin capOf N hdec P.live δ P.verdict,
    shvzk _ (ViewModel.valid_through hV _ coins) coins _
      (ViewModel.realizes_through Mo _ coins P.live T.S.Satisfies P.realizes) z₀⟩

end Table

end FlockChain.Masked
