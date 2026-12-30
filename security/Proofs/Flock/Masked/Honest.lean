module

public import Proofs.Constructions.Flock.Complete.Run
public import Proofs.Flock.Masked.Properties
public import Proofs.Core.Game.StatCloseness
public import Proofs.Flock.Soundness.Discharge.ZkLink.One
public import Proofs.Flock.Soundness.Discharge.ZkLink.Inh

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
* `MaskedLiveProver`: a `LiveProver` with that refinement as a field, what remains to be proved of the honest
  masked prover of the live session; `MaskedLiveProver.realizes_game` is the game's `Realizes`.
* `Premises`, `zkFlock_properties`: the masked table is knowledge sound, and, conditional on `Premises`, complete and
  SHVZK for the simulated honest prover.
* `complete_maskedTable`: `Verity.Security.Complete` of `maskedTable` for the simulated honest prover.
-/

@[expose] public section

set_option autoImplicit false

namespace FlockArgument.Masked

open Verity Verity.Game FlockSoundness FlockSoundness.Game FlockArgument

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
      (fun _ z ev => ∀ x, prPlay (maskedTable A Hs T)
          ((maskedSim A Hs T pL opn dg dec one fin capOf N hdec).strategy (P.prover z x)) (fun c => ev (x, c)) ≤ δ) :=
  P.complete _

/-- **The premises of `zkFlock_properties`**, for a view model `Mo` of the live session and the game's coins of each
coin vector. None is discharged in this tree for a concrete table. They stand beside the two the simulation
`maskedSim` already takes: the live verdict `pL`, and `hdec : Decodes …`, that the live session's bytes decode to the
game's messages with `pL` implying the game's acceptance. `pL` is any predicate here; for the properties to be about
the masked executable it must be that executable's verdict on the live outputs, which nothing in this file fixes. -/
structure Premises {Cv Salt B Dg Hi VL Cc : Type} [AddCommGroup B] [AddCommGroup Salt] [AddCommGroup Hi]
    [Fintype Salt] [DecidableEq Salt] [Fintype B] [DecidableEq B] [Fintype Hi] [DecidableEq Hi] [CharP 𝔽 2]
    (Mo : ViewModel (liveTable dg mPts N) Cv 𝔽 K (Witness T.S.m) Salt B Dg Hi VL Cc)
    (coins : Cv → Coins (maskedTable A Hs T)) (Tp : Type) [Fintype Tp] [Nonempty Tp] (δ : ℝ) (δ₁ : ENNReal)
    (nPre : ℕ) where
  /-- The arithmetic's code facts. `execArith_correct` proves them of the executable's arithmetic. -/
  arith : A.Correct
  /-- The view model's conditions at every coin vector. The deployed `CoinedOK` proves each of the executable's tables
  at its own coin vectors (`Composed.coinedOf`); no view model over `Cv` is built from it here. -/
  valid : Mo.Valid T.S.Satisfies δ₁ nPre
  /-- The honest live prover: the live verdict `pL` holds of it with probability at least `1 − δ`, and it realizes
  `Mo` at the live coins. Nothing proves either for a masked table: `RunComplete.liveProver` gives the first for the
  plain verdict `Verified s t` only. -/
  prover : MaskedLiveProver (Tp := Tp) Mo (maskedSim A Hs T pL opn dg dec one fin capOf N hdec) coins T.S.Satisfies δ

set_option synthInstance.maxSize 100000 in
set_option synthInstance.maxHeartbeats 1000000 in
open Classical in
open scoped ENNReal in
/-- **CONDITIONAL on `Premises` and on `hdec`: `zk_flock` for one Flock table is knowledge sound, complete and
SHVZK**, for the table's statement `T.S`, one game and one prover type. Knowledge soundness is for the named extractor, within
`knowledgeError`, and uses `Premises.arith` alone. Completeness (within `δ`) and SHVZK (within `2·nPre·δ₁` in total
variation, for the named simulator of the model read through the simulation) are for the simulated honest prover and
use `Premises.prover` and `Premises.valid`. At `δ₁ = 2^-193` and at most `2^64` pre-final leaves the SHVZK bound is at
most `2^-128` (`two_mul_leaves_le`).

For a composition over several statements (SPOT's privacy clause), the statement with one simulator and one transcript
type is `family_statClose`; it needs these premises at every statement, and a common transcript type, which is not
built. Reading the repetition as a VEIL masked run (`RepAsMaskedRun`) discharges none of the premises. -/
theorem zkFlock_properties {Cv Salt B Dg Hi VL Cc : Type} [AddCommGroup B] [AddCommGroup Salt] [AddCommGroup Hi]
    [Fintype Salt] [DecidableEq Salt] [Fintype B] [DecidableEq B] [Fintype Hi] [DecidableEq Hi] [CharP 𝔽 2]
    {Mo : ViewModel (liveTable dg mPts N) Cv 𝔽 K (Witness T.S.m) Salt B Dg Hi VL Cc}
    {coins : Cv → Coins (maskedTable A Hs T)} {Tp : Type} [Fintype Tp] [Nonempty Tp] {δ : ℝ} {δ₁ : ℝ≥0∞} {nPre : ℕ}
    (h : Premises A Hs T pL opn dg dec one fin capOf N hdec Mo coins Tp δ δ₁ nPre) (runs : ℕ) (hK : 1 ≤ runs)
    (z₀ : Witness T.S.m) :
    RerunSound (maskedTable A Hs T) (fun outs => (outs.getD 0 dfltOutZC).accepted = true) T.S.Satisfies
        (answer A Hs T id) runs (knowledgeError A Hs T runs) ∧
      Security.Complete (fun (_ : Unit) z => T.S.Satisfies z)
        (fun _ z x => (maskedSim A Hs T pL opn dg dec one fin capOf N hdec).strategy (h.prover.prover z x)) id
        (fun σ c _ => play (maskedTable A Hs T) σ c) (fun _ outs => (outs.getD 0 dfltOutZC).accepted = true)
        (fun _ z ev => ∀ x, prPlay (maskedTable A Hs T)
          ((maskedSim A Hs T pL opn dg dec one fin capOf N hdec).strategy (h.prover.prover z x))
          (fun c => ev (x, c)) ≤ δ) ∧
      Security.SHVZK (Dist := PMF) (fun (_ : Unit) z => T.S.Satisfies z)
        (fun _ z x => (maskedSim A Hs T pL opn dg dec one fin capOf N hdec).strategy (h.prover.prover z x)) coins
        (fun σ c _ => path (maskedTable A Hs T) σ c) (PMF.uniformOfFintype Tp)
        (· = (Mo.through (maskedSim A Hs T pL opn dg dec one fin capOf N hdec) coins).simulator z₀)
        (StatClose (2 * nPre * δ₁)) :=
  ⟨rerun_sound A h.arith Hs T _ id (fun _ hz => hz) runs hK,
    complete_maskedTable A Hs T pL opn dg dec one fin capOf N hdec h.prover.toLiveProver,
    shvzk _ (ViewModel.valid_through h.valid _ coins) coins _ h.prover.realizes_game z₀⟩

end Table

end FlockArgument.Masked
