import Proofs.Flock.Masked.CircuitRelation
import Proofs.Flock.Masked.HashedLeaves
import Proofs.Flock.Chain.Path

/-!
# `zk_flock = veil(mask(flock), inner)` for one Flock table: complete, knowledge sound and SHVZK

## The object

* `zkRep`: one repetition, `veil` of Flock's masked phase (`mask`) with the inner argument over the table's pads code
  (`code`). `veil`, `mask` and `PadCode` here are `Proofs/Veil.lean`'s and `Proofs/Flock/Veil.lean`'s, which the
  deployed table is built on. `Proofs/Veil/Sound.lean` and `Proofs/Flock/Masked/Repetition.lean` declare the same
  names for the standalone `veil` over an inner argument, so the two cannot be imported together;
  `Veil.Flock.veil_eq_repZK` there identifies the standalone `veil (C.inner (triple tr)) (mask …)` with the same
  game, `ZkSession.repZK`.
* `zkFlock`: the table after its level-0 commitment, both repetitions concurrently. It is the deployed
  interactive-oracle table `TabZK.after` (`zkFlock_eq_after`).
* `maskedTable A Hs T` is that table as run, every oracle a hash commitment (the witness cap, each repetition's pads root
  and `τ`'s commitment, the openings after the last coin). The three properties below are stated for this one game,
  with one prover type, `Strategy (maskedTable A Hs T)`, and one relation, the lowered circuit statement's `Holds`.

## The theorem

`FlockChain.Masked.zkFlock_secure`, for an honest prover `prover : Witness T.S.m → Tp → Strategy (maskedTable A Hs T)` run
on the witness a circuit witness compiles to (`toWit`):

* **Complete**, within `ηc`, at every tape of the prover.
* **Knowledge sound** (`knowledge_sound_circuit`), within `ε_c⁻(σ) + K·adv₀(σ) + 2^{logLen₀}/(e·K)` for `K ≥ 1` reruns.
* **SHVZK** (`shvzk`), within `2·nPre·δ₁` in total variation at every coin vector of the honest verifier (`Cv`, read
  as the game's coins by `coins`). The transcript is the play's `Path`: every message and coin. The simulator reads
  the coin vector and a fixed dummy witness `z₀`, draws `ViewModel.sim` (the model's `Hm96.simOut`) and reads the
  transcript off it (`ViewModel.read`).

## What it rests on

Knowledge soundness: `A.Correct`, the layout and port conditions of the circuit relation, and a decoder meeting
`DecodesPadded`. Nothing else.

Completeness and zero knowledge are about an honest prover, and the tree holds none as a strategy of this game. The
theorem takes one, with a **view model** for the game (`ViewModel`: at each coin vector one masked table of
`FlockSoundness.ZK`, its hashed leaves, the guarded messages it sent, whether the prover refuses nothing, and the
reading of a transcript off the prover's output), and these premises:

* `hcomp`: a circuit witness compiles to a witness of the table's statement.
* `ViewModel.Valid`: the model's own conditions at every coin vector, which `Hm96.out_close` reads: `τ`'s commitment is
  an hm96 leaf, hm96 hides at `δ₁` per leaf, the sent messages' checks passed, the table's parameter conditions and the
  honest pads' constraint hold where the prover refuses nothing, a valid witness's region claims send the public
  values, and at most `nPre` pre-final leaves.
* `ViewModel.Realizes`: **the refinement**, the one premise that ties the model to the game: on a valid witness and at
  every coin vector, the honest transcript's law is the reading of the model's real output.
* `hacc`, `hrefuse`: the honest prover is accepted on every coin vector it does not refuse (`admitted`), and a play's
  coins are refused with probability at most `ηc`.

## What the verifier learns

By `Hm96.out_close` behind `shvzk`, up to `2·nPre·δ₁`: the public region values, whether the coins are refused (a
function of the coins), and nothing else of the witness. The masked values `v + h` are fresh uniform values
(`Table.masked_hides`). A pads tree shows its opened columns `(C_h[k], C_μ[k])`, where `C_h[k]` is uniform (the code's
padding reaches every vector at the opened positions) and `C_μ[k] = (Code(Y)_k − C_h[k])/β` is fixed by the check; its
other leaves are hm96 leaves, each within `δ₁` of a leaf of a fresh value. The inner argument's `ρ, σ` and `Y` are
uniform (the sacrificed triple and `μ`), and `τ = (⟨λ, Y₁⟩ − θ)/β` is fixed by the batched constraint the verifier
replays. At `β = 0` the prover sends no `Y`.
-/

set_option autoImplicit false

namespace FlockChain.Masked

open Verity Verity.Game FlockSoundness FlockSoundness.Game Model Accounting FlockSoundness.Discharge.ZkSession

variable {F K : Type} [Field F] [Fintype F] [DecidableEq F] [Field K] [Fintype K] [DecidableEq K] {mPts : ℕ}

/-- The table's pads code. -/
def code (T : TabZK F mPts) : Veil.PadCode F T.np := ⟨T.N, T.dom, T.nP, T.q, T.pos⟩

/-- **One repetition of `zk_flock`**: `veil` of Flock's masked phase, with the inner argument over the pads code. -/
noncomputable def zkRep (A : Arith F K) (T : TabZK F mPts) (r : ℕ) (C₀ : Oracle F) (extra : List (Claim F T.S.m)) :
    Game Bool :=
  Veil.veil (code T) T.tr (Veil.Flock.mask A T.pads T.padsA T.tr T.S T.sch T.hm T.t T.c₀ r C₀ extra)

/-- **`zk_flock` for one table after its level-0 commitment `C₀`**, at the link points `pts`: both repetitions
concurrently, accepted when both accept. -/
noncomputable def zkFlock (A : Arith F K) (T : TabZK F mPts) (C₀ : Oracle F) (pts : Fin 2 → Fin mPts → F) :
    Game (Bool × Oracle F) :=
  (interleave (zkRep A T 0 C₀ (extraClaims T.S T.ptLocal mPts pts))
    (zkRep A T 1 C₀ (extraClaims T.S T.ptLocal mPts pts))).bind fun a => pure (a.1 && a.2, C₀)

omit [Fintype K] in
/-- **`zk_flock` is the deployed interactive-oracle table**, game for game. -/
theorem zkFlock_eq_after (A : Arith F K) (T : TabZK F mPts) (C₀ : Oracle F) (pts : Fin 2 → Fin mPts → F) :
    zkFlock A T C₀ pts = T.after A C₀ pts :=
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

/-- **SHVZK of a game with a valid view model its honest prover realizes**, within `2·nPre·δ₁` at every coin vector
of the honest verifier. The simulator reads the coin vector and the dummy witness `w0`. -/
theorem shvzk {g : Game α} (Mo : ViewModel g Cv F K Wit Salt B Dg Hi VL Cc) (valid : Wit → Prop) (δ₁ : ℝ≥0∞)
    (nPre : ℕ) (hV : Mo.Valid valid δ₁ nPre) {Tp : Type} [Fintype Tp] [Nonempty Tp] (coins : Cv → Coins g)
    (honest : Wit → Tp → Strategy g) (hreal : Mo.Realizes coins honest valid) (w0 : Wit)
    (efficient : (Unit × Cv → PMF (Path g)) → Prop)
    (heff : efficient fun xc => (Mo.sim w0 xc.2).map (Mo.read xc.2)) :
    Security.SHVZK (Dist := PMF) (fun (_ : Unit) w => valid w) (fun _ w x => honest w x) coins
      (fun σ c _ => path g σ c) (PMF.uniformOfFintype Tp) efficient (StatClose (2 * nPre * δ₁)) :=
  shvzk_of_views g valid honest coins Mo.real (Mo.sim w0) Mo.read _ hreal (fun c w hw => Mo.close hV c w hw w0)
    efficient heff

/-! ## The summary -/

variable {mPts : ℕ} {D Sl : Type} [Inhabited D] [Inhabited Sl]
variable {C : Boolean.Circuit} {n : ℕ} {P : Partition C n} {Blind : Type} {width : ℕ}

open Classical in
/-- **`zk_flock` for one Flock table is complete, knowledge sound and SHVZK for the circuit relation.** One game,
`maskedTable A Hs T`; one relation, the lowered circuit statement's `Holds`; the honest prover `prover` on the witness a
circuit witness compiles to.

* Complete within `ηc` at every tape, from `hacc` and `hrefuse`.
* Knowledge sound with exactly `runs ≥ 1` reruns, within `ε_c⁻(σ) + runs·adv₀(σ) + 2^{logLen₀}/(e·runs)`.
* SHVZK on the play's `Path` within `2·nPre·δ₁` in total variation at every coin vector of the honest verifier, from
  the view model `Mo`, its conditions `hV` and the refinement `hreal`. -/
theorem zkFlock_secure (A : Arith F K) (hA : A.Correct) (Hs : Hashes F D Sl) (T : TabZK F mPts)
    (L : Layout T.S P) (Q : PortGates C Blind width) (commit : Security.Commitment Blind width)
    (hC : CommitComputed Q commit) (hpub : Published L Q) (hout : ∀ i k, Q.digest i k ∈ C.outputs)
    (dec : Oracle F → List (Message F T.sch.k0 T.sch.level₀.logCols)) (hdec : DecodesPadded A T dec)
    {Tp : Type} [Fintype Tp] [Nonempty Tp] (prover : Witness T.S.m → Tp → Strategy (maskedTable A Hs T))
    (toWit : (statement Q commit).Witness → Witness T.S.m)
    (hcomp : ∀ w, (statement Q commit).Holds BoolOp.eval w → T.S.Satisfies (toWit w))
    (admitted : Coins (maskedTable A Hs T) → Prop) (ηc : ℝ)
    (hacc : ∀ z, T.S.Satisfies z → ∀ x c, admitted c →
      ((play (maskedTable A Hs T) (prover z x) c).getD 0 dfltOutZC).accepted = true)
    (hrefuse : ∀ z, T.S.Satisfies z → ∀ x, mean (fun t : Tape (maskedTable A Hs T) (prover z x) =>
      ind (fun c => ¬ admitted c) (embed (maskedTable A Hs T) (prover z x) t)) ≤ ηc)
    (Mo : ViewModel (maskedTable A Hs T) Cv F K (Witness T.S.m) Salt B Dg Hi VL Cc) (δ₁ : ℝ≥0∞) (nPre : ℕ)
    (hV : Mo.Valid T.S.Satisfies δ₁ nPre) (coins : Cv → Coins (maskedTable A Hs T))
    (hreal : Mo.Realizes coins prover T.S.Satisfies) (z₀ : Witness T.S.m)
    (efficient : (Unit × Cv → PMF (Path (maskedTable A Hs T))) → Prop)
    (heff : efficient fun xc => (Mo.sim z₀ xc.2).map (Mo.read xc.2)) (runs : ℕ) (hK : 1 ≤ runs) :
    Security.Complete (fun (_ : Unit) w => (statement Q commit).Holds BoolOp.eval w)
        (fun _ w x => prover (toWit w) x) id (fun σ c _ => play (maskedTable A Hs T) σ c)
        (fun _ outs => (outs.getD 0 dfltOutZC).accepted = true)
        (fun _ w ev => ∀ x, mean (fun t : Tape (maskedTable A Hs T) (prover (toWit w) x) =>
          ind ev (x, embed (maskedTable A Hs T) (prover (toWit w) x) t)) ≤ ηc) ∧
      Security.KnowledgeSound (Statement := Unit) (Prover := Strategy (maskedTable A Hs T))
        (Seed := Fin runs → Coins (maskedTable A Hs T))
        (fun _ w => (statement Q commit).Holds BoolOp.eval w) id
        (fun σ c _ => play (maskedTable A Hs T) σ c)
        (fun _ outs => (outs.getD 0 dfltOutZC).accepted = true)
        (fun Ex => ∀ x seed oracle, (Ex x seed).reruns oracle = runs)
        (fun σ _ ev => mean (fun r : Tape (maskedTable A Hs T) σ × (Fin runs → Tape (maskedTable A Hs T) σ) =>
            ind ev (embed _ σ r.1, fun i => embed _ σ (r.2 i))) ≤
          epsSZ A Hs T [] [] (σ.1 0) σ.2 +
            (runs * adv₀SZ A Hs T [] [] (σ.1 0) σ.2 + 2 ^ (lvOf T.sch 0).logLen / (Real.exp 1 * runs))) ∧
      Security.SHVZK (Dist := PMF) (fun (_ : Unit) w => (statement Q commit).Holds BoolOp.eval w)
        (fun _ w x => prover (toWit w) x) coins (fun σ c _ => path (maskedTable A Hs T) σ c)
        (PMF.uniformOfFintype Tp) efficient (StatClose (2 * nPre * δ₁)) :=
  ⟨complete_of_admitted _ _ (fun w x => prover (toWit w) x) _ admitted ηc (fun w hw => hacc _ (hcomp w hw))
      (fun w hw => hrefuse _ (hcomp w hw)),
    knowledge_sound_circuit A hA Hs T L Q commit hC hpub hout dec hdec _ id (fun _ h => h) runs hK,
    shvzk_of_views _ _ (fun w x => prover (toWit w) x) coins (fun c w => Mo.real c (toWit w)) (Mo.sim z₀) Mo.read _
      (fun c w hw => hreal c _ (hcomp w hw)) (fun c w hw => Mo.close hV c _ (hcomp w hw) z₀) efficient heff⟩

end FlockChain.Masked
