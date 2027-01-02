module

public import constructions.Flock.Prover.RingSwitch
public import constructions.Flock.Verifier.SumchecksEqual
public import Proofs.Constructions.Flock.Prover.Reduce
public import Proofs.Flock.Claims.Complete.Zk.Session

/-!
# The ring-switch phase is the deployed prover models'

`switchPhase` (`constructions/Flock/Prover/RingSwitch.lean`) at `clear` is Flock's honest ring switch
(`FlockComplete.ringSwitchP`), and at `behind lay h` masked Flock's rank check then the same ring switch (`rankCheckP`,
`ringSwitchP`), each run on a channel's answers.
-/

@[expose] public section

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

/-- **The honest ring switch is the program**, plain or masked: both send the trace's own vectors. -/
theorem ringSwitchP_eq (send : Sends) (tr : Trace) (claims : Array Claim) (own : ∀ k v, send.vector k v = v) :
    FlockComplete.ringSwitchP ch tr claims = Verity.Flock.Argument.Prover.ringSwitch ch send tr claims := by
  unfold FlockComplete.ringSwitchP Verity.Flock.Argument.Prover.ringSwitch
  refine bind_congr fun _ => ?_
  refine (forIn_follow_bind (fun s => s) _ (#[],#[],#[]) _
    (switchClaim ch send tr claims) _ fun k s _ => ?_).trans ?_
  · simp only [switchClaim, switchCoins, absorbSlices, own, map_eq_pure_bind, bind_assoc, pure_bind]
    rfl
  · rfl

theorem switchPhase_none (send : Sends) (st : Reducing) (prior : Array (List F128)) (tr : Trace) (r : Reduced)
    (extras : Array Claim) :
    switchPhase ch send st none prior tr r extras =
      Verity.Flock.Argument.Prover.ringSwitch ch send tr (claimsOf st r extras) := rfl

end FlockArgument.Prover
