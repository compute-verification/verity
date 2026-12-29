import evidence.Constructions.Flock.Prover.RingSwitchGraph
import Proofs.Flock.Argument.Prover.Reduce
import Proofs.Flock.Claims.ZK.CutSession
import Flock.ZkServer.Finish

/-!
# The ring-switch phase is the deployed prover models'

`switchPhase` (`evidence/Constructions/Flock/Prover/RingSwitch.lean`) at `clear` is Flock's honest ring switch
(`FlockComplete.ringSwitchP`), and at `behind lay h` masked Flock's rank check then the same ring switch (`rankCheckP`,
`ringSwitchP`), each run on a channel's answers.
-/

set_option autoImplicit false

namespace FlockArgument.Prover

open Flock Transcript
open Verity.Flock.Argument.Prover
open Verity.Flock.Argument.Verifier (Reducing maskedReducing absorbSlices transposed)

variable {C : Type} (ch : Channel C)

/-- The masked prover's rank test: the mask slot's `words` have full rank at the points. -/
@[reducible] def deployedTest (words : List Nat) : RankTest := some fun points =>
  FlockComplete.MaskRank.maskRankOk points words

theorem rankCheckP_eq (st : Reducing) (prior : Array (List F128)) (words : List Nat) :
    (FlockComplete.rankCheckP st.m st.kLog prior words : PM C Unit) = (do
      let t ← get
      liftM (rankCheck (deployedTest words) prior (roundPoints st.m st.kLog t.rounds))) := by
  unfold FlockComplete.rankCheckP rankCheck
  refine bind_congr fun t => ?_
  change (if FlockComplete.MaskRank.maskRankOk (prior ++ roundPoints st.m st.kLog t.rounds) words = true
    then _ else _) = _
  dsimp only
  split <;> rfl

/-- The models' ring switch sends vectors it is given, as the program does where its sends make them so. -/
theorem ringSwitchCut_eq (send : Sends) (sv : Nat → Array F128) (tr : Trace) (claims : Array Claim)
    (same : ∀ k, send.vector k (switchVec tr claims[k]!) = sv k) :
    FlockComplete.ringSwitchCut ch sv claims = Verity.Flock.Argument.Prover.ringSwitch ch send tr claims := by
  unfold FlockComplete.ringSwitchCut Verity.Flock.Argument.Prover.ringSwitch
  refine bind_congr fun _ => ?_
  refine (forIn_follow_bind (fun s => s) _ (#[],#[],#[]) _
    (switchClaim ch send tr claims) _ fun k s _ => ?_).trans ?_
  · simp only [switchClaim, switchCoins, absorbSlices, same, map_eq_pure_bind, bind_assoc, pure_bind]
    rfl
  · rfl

/-- The honest ring switch is that text at the trace's own vectors, plain or masked. -/
theorem ringSwitchP_eq (send : Sends) (tr : Trace) (claims : Array Claim)
    (own : ∀ k v, send.vector k v = v) :
    FlockComplete.ringSwitchP ch tr claims =
      Verity.Flock.Argument.Prover.ringSwitch ch send tr claims :=
  ringSwitchCut_eq ch send (fun k => FlockComplete.switchVec tr claims[k]!) tr claims fun k => own k _

theorem switchPhase_none (send : Sends) (st : Reducing) (prior : Array (List F128)) (tr : Trace) (r : Reduced)
    (extras : Array Claim) :
    switchPhase ch send st none prior tr r extras =
      Verity.Flock.Argument.Prover.ringSwitch ch send tr (claimsOf st r extras) := rfl

section Graphs
variable (truth : Verity.Local.Val (Kind.type C) → Option Bool) (st : Reducing) (prior : Array (List F128))
  (r : Reduced) (extras : Array Claim) (s : Talk C) (x : SwitchWire → Verity.Local.Val (Kind.type C))
  (hp : x .prior = ⟨.points, prior⟩) (hr : x .reduced = ⟨.reduced, r⟩) (he : x .extras = ⟨.claims, extras⟩)
  (hs : x .talk = ⟨.talk, s⟩)
include hp hr he hs

end Graphs

end FlockArgument.Prover
