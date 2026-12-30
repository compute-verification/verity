module

public import Proofs.Flock.Masked.KnowledgeSound
public import Proofs.Flock.Masked.Repetition
public import Proofs.Flock.Masked.HashedLeaves
public import Proofs.Constructions.Flock.Table.Path
public import Proofs.Core.Game.StatCloseness

/-!
# `zk_flock = veil(mask(flock), inner)` for one Flock table, and its three properties

## The object

* `zkRep`: one repetition, `veil` of Flock's masked phase (`repMaskedZK`) and the inner argument over the table's
  pads code (`code`).
* `zkFlock`: the table after its level-0 commitment, both repetitions concurrently. It is the deployed
  interactive-oracle table `TabZK.after` (`zkFlock_eq_after`, through `Veil.Flock.veil_eq_repZK`).
* `maskedTable A Hs T` is that table as run, every oracle a hash commitment (the witness cap, each repetition's pads root
  and `τ`'s commitment, the openings after the last coin). The three properties below are stated for this one game,
  with one prover type, `Strategy (maskedTable A Hs T)`, and one relation, the lowered circuit statement's `Holds`.

## The properties

For the game `maskedTable A Hs T` and the table's statement `T.S`, with one prover type `Strategy (maskedTable A Hs T)`:

* **Knowledge sound** (`rerun_sound`, `knowledge_sound`): for the named extractor (`answer` on `runs ≥ 1` reruns),
  within `knowledgeError = ε_c⁻(σ) + runs·adv₀(σ) + 2^{logLen₀}/(e·runs)`, for any relation a map carries the
  witnesses of `T.S` into. It rests on `A.Correct` alone.
* **SHVZK** (`transcript_statClose`, `shvzk`) within `2·nPre·δ₁` in total variation at every coin vector of the honest
  verifier (`Cv`, read as the game's coins by `coins`). The transcript is the play's `Path`: every message and coin.
  The simulator is named (`ViewModel.simulator`): it reads the coin vector and a fixed dummy witness, draws
  `ViewModel.sim` (the model's `simulatorOutputs`) and reads the transcript off it.
* **Complete**, and the three together for the game's honest prover: `Proofs/Flock/Masked/Honest.lean`.

## What zero knowledge rests on

It is about an honest prover and takes a **view model** (`ViewModel`: at each coin vector one masked table of
`FlockSoundness.ZK`, its hashed leaves, the guarded messages it sent, whether the prover refuses nothing, and the
reading of a transcript off the prover's output), with two premises:

* `ViewModel.Valid`: the model's own conditions at every coin vector, which `proverSends_statClose` reads: `τ`'s commitment
  is an hm96 leaf, hm96 hides at `δ₁` per leaf, the sent messages' checks passed, the table's parameter conditions and
  the honest pads' constraint hold where the prover refuses nothing, a valid witness's region claims send the public
  values, and at most `nPre` pre-final leaves. The deployed `CoinedOK` proves these of the executable's tables
  (`Composed.coinedOf`) at its own coin vectors `CoinsZK`: `leafT` is `leafT_hm96`, `hides` the hash-derived key's
  bound, `admits` `Session.sent_admits`, `params` and `inner` the premises of `zkViewAtReg_of_ok`, and `nPre` the
  number of leaf positions. No instance is built over a game's coin vectors here.
* `ViewModel.Realizes`: **the refinement**, the one premise that ties the model to the game: on a valid witness and at
  every coin vector, the honest transcript's law is the reading of the model's real output.

`Cv` is the honest verifier's coin vectors, fixed before the prover's first message. A member of `Coins g` that reads
the prover's messages is a verifier that chooses its coins, which a model at fixed coins does not cover.

## What the verifier learns

By `proverSends_statClose` behind `shvzk`, up to `2·nPre·δ₁`: the public region values, whether the coins are refused (a
function of the coins), and nothing else of the witness. The masked values `v + h` are fresh uniform values
(`masked_hides`). A pads tree shows its opened columns `(C_h[k], C_μ[k])`, where `C_h[k]` is uniform (the code's
padding reaches every vector at the opened positions) and `C_μ[k] = (Code(Y)_k − C_h[k])/β` is fixed by the check;
its other leaves are hm96 leaves, each within `δ₁` of a leaf of a fresh value. The inner argument's `ρ, σ` and `Y`
are uniform (the sacrificed triple and `μ`), and `τ = (⟨λ, Y₁⟩ − θ)/β` is fixed by the batched constraint the
verifier replays. At `β = 0` the prover sends no `Y`.
-/

@[expose] public section

set_option autoImplicit false

namespace FlockArgument.Masked

open Verity Verity.Game FlockSoundness FlockSoundness.Game Model Accounting FlockSoundness.Discharge.ZkSession

variable {F K : Type} [Field F] [Fintype F] [DecidableEq F] [Field K] [Fintype K] [DecidableEq K] {mPts : ℕ}

/-- The table's pads code. -/
def code (T : TabZK F mPts) : Veil.PadCode F T.np := ⟨T.N, T.dom, T.nP, T.q, T.pos⟩

/-- **One repetition of `zk_flock`**: `veil` of Flock's masked phase and the inner argument over the pads code. -/
noncomputable def zkRep (A : Arith F K) (T : TabZK F mPts) (r : ℕ) (C₀ : Oracle F) (extra : List (Claim F T.S.m)) :
    Game Bool :=
  Veil.veil ((code T).inner T.tr) (repMaskedZK A T.pads T.padsA T.tr T.S T.sch T.hm T.t T.c₀ r C₀ extra)

/-- **`zk_flock` for one table after its level-0 commitment `C₀`**, at the link points `pts`: both repetitions
concurrently, accepted when both accept. -/
noncomputable def zkFlock (A : Arith F K) (T : TabZK F mPts) (C₀ : Oracle F) (pts : Fin 2 → Fin mPts → F) :
    Game (Bool × Oracle F) :=
  (interleave (zkRep A T 0 C₀ (extraClaims T.S T.ptLocal mPts pts))
    (zkRep A T 1 C₀ (extraClaims T.S T.ptLocal mPts pts))).bind fun a => pure (a.1 && a.2, C₀)

omit [Fintype K] in
/-- **`zk_flock` is the deployed interactive-oracle table**, game for game. -/
theorem zkFlock_eq_after (A : Arith F K) (T : TabZK F mPts) (C₀ : Oracle F) (pts : Fin 2 → Fin mPts → F) :
    zkFlock A T C₀ pts = T.after A C₀ pts := by
  unfold zkFlock zkRep
  rw [Veil.Flock.veil_eq_repZK, Veil.Flock.veil_eq_repZK]
  rfl

end FlockArgument.Masked

namespace FlockArgument.Masked

open FlockSoundness FlockSoundness.Model FlockSoundness.Accounting FlockSoundness.Discharge.ZkLink
  FlockSoundness.Discharge.ZkSession Verity Verity.Game FlockArgument Spot.Sampling
open scoped ENNReal

set_option synthInstance.maxSize 100000
set_option synthInstance.maxHeartbeats 1000000 -- instance search over the view's and the randomness's product types

variable {α : Type} {Cv F K Wit Salt B Dg Hi VL Cc : Type} [Field F] [Field K] [AddCommGroup B]

/-- **A view model for a game**: at every coin vector of the honest verifier (`Cv`), one masked table with hashed
leaves, `τ`'s digest, the guarded messages the table sent there, whether the prover refuses nothing there, and the
transcript read off the prover's output. -/
structure ViewModel (g : Game α) (Cv F K Wit Salt B Dg Hi VL Cc : Type) [Field F] [Field K] [AddCommGroup B] where
  tab : Cv → ZK.Table F K Wit Salt (B × Salt) Dg Hi VL
  hm : ∀ c, (tab c).Hm96 Cc
  digT : Cv → F → B
  sent : ∀ c, (tab c).Sent
  full : Cv → Prop
  read : ∀ c, (tab c).View ⊕ (tab c).Cut → Path g

variable [CharP F 2] [AddCommGroup Salt] [AddCommGroup Hi] [Fintype F] [DecidableEq F] [Fintype K] [DecidableEq K]
  [Fintype Salt] [DecidableEq Salt] [Fintype B] [DecidableEq B] [Fintype Hi] [DecidableEq Hi]

namespace ViewModel

variable {g : Game α} (Mo : ViewModel g Cv F K Wit Salt B Dg Hi VL Cc)

/-- **The model's conditions at every coin vector**, for the witnesses in `valid`, at `δ₁` per leaf and at most `nPre`
pre-final leaves. -/
structure Valid (valid : Wit → Prop) (δ₁ : ℝ≥0∞) (nPre : ℕ) : Prop where
  leafT : ∀ c t y, (Mo.tab c).leafT t y = (Mo.hm c).H (Mo.digT c t + (Mo.hm c).My y, (Mo.hm c).cs y)
  hides : ∀ c, Claims.Hm96Hiding (Mo.hm c).My (Mo.hm c).cs δ₁
  admits : ∀ c, (Mo.tab c).Admits (Mo.sent c)
  params : ∀ c, Mo.full c → ZkParams (Mo.tab c)
  reg : ∀ c w, valid w → (Mo.tab c).sReg w = (Mo.tab c).pubReg
  inner : ∀ c w, valid w → Mo.full c → (Mo.tab c).InnerHolds w
  pre : ∀ c, Fintype.card (Mo.tab c).Pre ≤ nPre

/-- What the model's honest prover sends at the coins `c` on the witness `w`, over its uniform randomness. -/
noncomputable def real (c : Cv) (w : Wit) : PMF ((Mo.tab c).View ⊕ (Mo.tab c).Cut) :=
  (PMF.uniformOfFintype ((Mo.tab c).Rand × ((Mo.tab c).Hid → Salt))).map
    (proverSends (Mo.hm c) (Mo.sent c) (Mo.full c) w)

/-- **The simulator's view** at the coins `c`, on the dummy witness `w0`, over its uniform randomness. -/
noncomputable def sim (w0 : Wit) (c : Cv) : PMF ((Mo.tab c).View ⊕ (Mo.tab c).Cut) :=
  (PMF.uniformOfFintype ((Mo.tab c).SimRand × ((Mo.tab c).Hid → Salt))).map
    (simulatorOutputs (Mo.hm c) (Mo.sent c) (Mo.full c) w0)

/-- **The model at every coin vector**: the honest output and the simulator's are within `2·nPre·δ₁`. -/
theorem close {valid : Wit → Prop} {δ₁ : ℝ≥0∞} {nPre : ℕ} (hV : Mo.Valid valid δ₁ nPre) (c : Cv) (w : Wit)
    (hw : valid w) (w0 : Wit) : StatClose (2 * nPre * δ₁) (Mo.real c w) (Mo.sim w0 c) :=
  (proverSends_statClose (Mo.hm c) (Mo.digT c) (hV.leafT c) (hV.hides c) (Mo.sent c) (hV.admits c) (Mo.full c) (hV.params c) w
    (hV.reg c w hw) (hV.inner c w hw) w0).mono (by gcongr; exact_mod_cast hV.pre c)

/-- **The refinement**: on a valid witness and at every coin vector of the honest verifier, read as the game's coins by
`coins`, the law of the honest prover's transcript over its uniform tape is the reading of the model's real output. -/
def Realizes {Tp : Type} [Fintype Tp] [Nonempty Tp] (coins : Cv → Coins g) (honest : Wit → Tp → Strategy g)
    (valid : Wit → Prop) : Prop :=
  ∀ c w, valid w →
    (PMF.uniformOfFintype Tp).map (fun x => path g (honest w x) (coins c)) = (Mo.real c w).map (Mo.read c)

end ViewModel

/-- **The simulator**: given the honest verifier's coin vector, the model's simulated view on the dummy witness `w0`,
read as a transcript. It reads no witness of the statement. -/
noncomputable def ViewModel.simulator {g : Game α} (Mo : ViewModel g Cv F K Wit Salt B Dg Hi VL Cc) (w0 : Wit)
    (xc : Unit × Cv) : PMF (Path g) :=
  (Mo.sim w0 xc.2).map (Mo.read xc.2)

/-- **The honest transcript is within `2·nPre·δ₁` of the simulator's**, at every coin vector of the honest verifier
and every valid witness, for a valid view model the honest prover realizes. -/
theorem transcript_statClose {g : Game α} (Mo : ViewModel g Cv F K Wit Salt B Dg Hi VL Cc) {valid : Wit → Prop}
    {δ₁ : ℝ≥0∞} {nPre : ℕ} (hV : Mo.Valid valid δ₁ nPre) {Tp : Type} [Fintype Tp] [Nonempty Tp]
    (coins : Cv → Coins g) (prover : Wit → Tp → Strategy g) (hreal : Mo.Realizes coins prover valid) (w0 : Wit)
    (c : Cv) (w : Wit) (hw : valid w) :
    StatClose (2 * nPre * δ₁) ((PMF.uniformOfFintype Tp).map fun x => path g (prover w x) (coins c))
      (Mo.simulator w0 ((), c)) := by
  rw [hreal c w hw]
  exact (Mo.close hV c w hw w0).map _

/-- **SHVZK of a game with a valid view model its honest prover realizes**, as `Verity.Security.SHVZK`, for the named
simulator. -/
theorem shvzk {g : Game α} (Mo : ViewModel g Cv F K Wit Salt B Dg Hi VL Cc) {valid : Wit → Prop} {δ₁ : ℝ≥0∞}
    {nPre : ℕ} (hV : Mo.Valid valid δ₁ nPre) {Tp : Type} [Fintype Tp] [Nonempty Tp] (coins : Cv → Coins g)
    (prover : Wit → Tp → Strategy g) (hreal : Mo.Realizes coins prover valid) (w0 : Wit) :
    Security.SHVZK (Dist := PMF) (fun (_ : Unit) w => valid w) (fun _ w x => prover w x) coins
      (fun σ c _ => path g σ c) (PMF.uniformOfFintype Tp) (· = Mo.simulator w0) (StatClose (2 * nPre * δ₁)) :=
  shvzk_of_views g valid prover coins Mo.real (Mo.sim w0) Mo.read _ hreal (fun c w hw => Mo.close hV c w hw w0) _ rfl

/-! ## A family of statements, one simulator

A composition that proves several statements (SPOT's selected blocks) reads one closeness (`statCloseness δ₁`), one
transcript type and one simulator across them. For games `g j` with a view model each, and readings `readT j` of each
game's `Path` into one type `Tr`, `family_statClose` is that statement, from `transcript_statClose` at each `j`. The
uniform transcript type and its readings are the composition's to choose; nothing here builds them for the masked
table. -/

/-- **The one simulator of a family**: at the statement `j` and the coin vector `c`, statement `j`'s simulator, read
into the common transcript type. It reads no witness. -/
noncomputable def familySimulator {J : Type} {α : J → Type} {g : ∀ j, Game (α j)} {Wit : J → Type}
    (Mo : ∀ j, ViewModel (g j) Cv F K (Wit j) Salt B Dg Hi VL Cc) (z₀ : ∀ j, Wit j) {Tr : Type}
    (readT : ∀ j, Path (g j) → Tr) (jc : J × Cv) : PMF Tr :=
  ((Mo jc.1).simulator (z₀ jc.1) ((), jc.2)).map (readT jc.1)

/-- **SHVZK of a family of statements with one simulator**, in the closeness a composition reads: at every statement
`j`, coin vector `c` and valid witness, the honest transcript read into `Tr` is within grade `2·nPre` of
`familySimulator`, in the unit `δ₁`. -/
theorem family_statClose {J : Type} {α : J → Type} {g : ∀ j, Game (α j)} {Wit Tp : J → Type}
    [∀ j, Fintype (Tp j)] [∀ j, Nonempty (Tp j)] (Mo : ∀ j, ViewModel (g j) Cv F K (Wit j) Salt B Dg Hi VL Cc)
    {valid : ∀ j, Wit j → Prop} {δ₁ : ℝ≥0∞} {nPre : ℕ} (hV : ∀ j, (Mo j).Valid (valid j) δ₁ nPre)
    (coins : ∀ j, Cv → Coins (g j)) (prover : ∀ j, Wit j → Tp j → Strategy (g j))
    (hreal : ∀ j, (Mo j).Realizes (coins j) (prover j) (valid j)) (z₀ : ∀ j, Wit j) {Tr : Type}
    (readT : ∀ j, Path (g j) → Tr) (j : J) (c : Cv) (w : Wit j) (hw : valid j w) :
    (statCloseness δ₁).close (2 * nPre)
      (((PMF.uniformOfFintype (Tp j)).map fun x => path (g j) (prover j w x) (coins j c)).map (readT j))
      (familySimulator Mo z₀ readT (j, c)) := by
  show StatClose (((2 * nPre : ℕ) : ℝ≥0∞) * δ₁) _ _
  rw [Nat.cast_mul, Nat.cast_ofNat]
  exact (transcript_statClose (Mo j) (hV j) (coins j) (prover j) (hreal j) (z₀ j) c w hw).map _

end FlockArgument.Masked
