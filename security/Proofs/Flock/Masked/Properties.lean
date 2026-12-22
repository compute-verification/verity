import Proofs.Flock.Masked.KnowledgeSound
import Proofs.Flock.Masked.Repetition
import Proofs.Flock.Masked.HashedLeaves
import Proofs.Flock.Chain.Path

/-!
# `zk_flock = veil(mask(flock), inner)` for one Flock table, and its three properties

## The object

* `zkRep`: one repetition, `veil` of Flock's masked phase (`Veil.Flock.mask`) and the inner argument over the table's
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
* **Complete** (`HonestProver.complete`) within `ηc`, for an honest prover given as a `HonestProver`.
* **SHVZK** (`transcript_statClose`, `shvzk`) within `2·nPre·δ₁` in total variation at every coin vector of the honest
  verifier (`Cv`, read as the game's coins by `coins`). The transcript is the play's `Path`: every message and coin.
  The simulator is named (`ViewModel.simulator`): it reads the coin vector and a fixed dummy witness, draws
  `ViewModel.sim` (the model's `Hm96.simOut`) and reads the transcript off it.

`zkFlock_properties` is the three together.

## What completeness and zero knowledge rest on

They are about an honest prover, and the tree holds none as a strategy of this game. Completeness takes one as a
`HonestProver`, whose two proof fields (accepted on every coin vector it does not refuse; refused with probability at
most `ηc`) carry the whole claim. Zero knowledge takes a **view model** for the game (`ViewModel`: at each coin vector
one masked table of `FlockSoundness.ZK`, its hashed leaves, the guarded messages it sent, whether the prover refuses
nothing, and the reading of a transcript off the prover's output), and:

* `ViewModel.Valid`: the model's own conditions at every coin vector, which `Hm96.out_close` reads: `τ`'s commitment
  is an hm96 leaf, hm96 hides at `δ₁` per leaf, the sent messages' checks passed, the table's parameter conditions and
  the honest pads' constraint hold where the prover refuses nothing, a valid witness's region claims send the public
  values, and at most `nPre` pre-final leaves.
* `ViewModel.Realizes`: **the refinement**, the one premise that ties the model to the game: on a valid witness and at
  every coin vector, the honest transcript's law is the reading of the model's real output.

## What the verifier learns

By `Hm96.out_close` behind `shvzk`, up to `2·nPre·δ₁`: the public region values, whether the coins are refused (a
function of the coins), and nothing else of the witness. The masked values `v + h` are fresh uniform values
(`Table.masked_hides`). A pads tree shows its opened columns `(C_h[k], C_μ[k])`, where `C_h[k]` is uniform (the code's
padding reaches every vector at the opened positions) and `C_μ[k] = (Code(Y)_k − C_h[k])/β` is fixed by the check;
its other leaves are hm96 leaves, each within `δ₁` of a leaf of a fresh value. The inner argument's `ρ, σ` and `Y`
are uniform (the sacrificed triple and `μ`), and `τ = (⟨λ, Y₁⟩ − θ)/β` is fixed by the batched constraint the
verifier replays. At `β = 0` the prover sends no `Y`.
-/

set_option autoImplicit false

namespace FlockChain.Masked

open Verity Verity.Game FlockSoundness FlockSoundness.Game Model Accounting FlockSoundness.Discharge.ZkSession

variable {F K : Type} [Field F] [Fintype F] [DecidableEq F] [Field K] [Fintype K] [DecidableEq K] {mPts : ℕ}

/-- The table's pads code. -/
def code (T : TabZK F mPts) : Veil.PadCode F T.np := ⟨T.N, T.dom, T.nP, T.q, T.pos⟩

/-- **One repetition of `zk_flock`**: `veil` of Flock's masked phase and the inner argument over the pads code. -/
noncomputable def zkRep (A : Arith F K) (T : TabZK F mPts) (r : ℕ) (C₀ : Oracle F) (extra : List (Claim F T.S.m)) :
    Game Bool :=
  Veil.veil ((code T).inner (Veil.Flock.triple T.tr))
    (Veil.Flock.mask A T.pads T.padsA T.tr T.S T.sch T.hm T.t T.c₀ r C₀ extra)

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
  unfold zkFlock zkRep Veil.Flock.mask
  rw [Veil.Flock.veil_eq_repZK, Veil.Flock.veil_eq_repZK]
  rfl

end FlockChain.Masked

namespace FlockChain.Masked

open FlockSoundness FlockSoundness.Model FlockSoundness.Accounting FlockSoundness.Discharge.ZkLink
  FlockSoundness.Discharge.ZkSession Verity Verity.Game FlockChain Spot.Sampling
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
  params : ∀ c, Mo.full c → (Mo.tab c).ZkParams
  reg : ∀ c w, valid w → (Mo.tab c).sReg w = (Mo.tab c).pubReg
  inner : ∀ c w, valid w → Mo.full c → (Mo.tab c).InnerHolds w
  pre : ∀ c, Fintype.card (Mo.tab c).Pre ≤ nPre

/-- What the model's honest prover sends at the coins `c` on the witness `w`, over its uniform randomness. -/
noncomputable def real (c : Cv) (w : Wit) : PMF ((Mo.tab c).View ⊕ (Mo.tab c).Cut) :=
  (PMF.uniformOfFintype ((Mo.tab c).Rand × ((Mo.tab c).Hid → Salt))).map
    ((Mo.hm c).out (Mo.sent c) (Mo.full c) w)

/-- **The simulator's view** at the coins `c`, on the dummy witness `w0`, over its uniform randomness. -/
noncomputable def sim (w0 : Wit) (c : Cv) : PMF ((Mo.tab c).View ⊕ (Mo.tab c).Cut) :=
  (PMF.uniformOfFintype ((Mo.tab c).SimRand × ((Mo.tab c).Hid → Salt))).map
    ((Mo.hm c).simOut (Mo.sent c) (Mo.full c) w0)

/-- **The model at every coin vector**: the honest output and the simulator's are within `2·nPre·δ₁`. -/
theorem close {valid : Wit → Prop} {δ₁ : ℝ≥0∞} {nPre : ℕ} (hV : Mo.Valid valid δ₁ nPre) (c : Cv) (w : Wit)
    (hw : valid w) (w0 : Wit) : StatClose (2 * nPre * δ₁) (Mo.real c w) (Mo.sim w0 c) :=
  ((Mo.hm c).out_close (Mo.digT c) (hV.leafT c) (hV.hides c) (Mo.sent c) (hV.admits c) (Mo.full c) (hV.params c) w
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

/-! ## The three together -/

variable {mPts : ℕ} {D Sl : Type} [Inhabited D] [Inhabited Sl]

open Classical in
/-- **`zk_flock` for one Flock table: knowledge sound, complete and SHVZK**, for the table's statement `T.S`, one game
and one prover type. Knowledge soundness needs `A.Correct` alone. Completeness is the honest prover `H`'s. SHVZK is
for the same honest prover, from the view model `Mo`, its conditions `hV` and the refinement `hreal`. -/
theorem zkFlock_properties (A : Arith F K) (hA : A.Correct) (Hs : Hashes F D Sl) (T : TabZK F mPts) (runs : ℕ)
    (hK : 1 ≤ runs) {Tp : Type} [Fintype Tp] [Nonempty Tp] {ηc : ℝ}
    (H : HonestProver (maskedTable A Hs T) (Witness T.S.m) Tp T.S.Satisfies
      (fun outs => (outs.getD 0 dfltOutZC).accepted = true) ηc)
    (Mo : ViewModel (maskedTable A Hs T) Cv F K (Witness T.S.m) Salt B Dg Hi VL Cc) {δ₁ : ℝ≥0∞} {nPre : ℕ}
    (hV : Mo.Valid T.S.Satisfies δ₁ nPre) (coins : Cv → Coins (maskedTable A Hs T))
    (hreal : Mo.Realizes coins H.prover T.S.Satisfies) (z₀ : Witness T.S.m) :
    RerunSound (maskedTable A Hs T) (fun outs => (outs.getD 0 dfltOutZC).accepted = true) T.S.Satisfies
        (answer A Hs T id) runs (knowledgeError A Hs T runs) ∧
      Security.Complete (fun (_ : Unit) z => T.S.Satisfies z) (fun _ z x => H.prover z x) id
        (fun σ c _ => play (maskedTable A Hs T) σ c) (fun _ outs => (outs.getD 0 dfltOutZC).accepted = true)
        (fun _ z ev => ∀ x, mean (fun t : Tape (maskedTable A Hs T) (H.prover z x) =>
          ind ev (x, embed (maskedTable A Hs T) (H.prover z x) t)) ≤ ηc) ∧
      Security.SHVZK (Dist := PMF) (fun (_ : Unit) z => T.S.Satisfies z) (fun _ z x => H.prover z x) coins
        (fun σ c _ => path (maskedTable A Hs T) σ c) (PMF.uniformOfFintype Tp) (· = Mo.simulator z₀)
        (StatClose (2 * nPre * δ₁)) :=
  ⟨rerun_sound A hA Hs T _ id (fun _ h => h) runs hK, H.complete, shvzk Mo hV coins H.prover hreal z₀⟩

end FlockChain.Masked
