import evidence.Constructions.Flock.Prover.Reduce
import evidence.Constructions.Flock.Verifier.RingSwitchGraph

/-! The honest prover's ring switch, with the rank check before it, as one
    program for plain and masked Flock. A claim's vector is computed on the
    trace and sent as `send.vector` says; what follows from it is the
    verifier's own arithmetic (`transposed`, `switchedBy`). -/
set_option autoImplicit false
namespace Verity.Flock.Argument.Prover
open _root_.Flock
open _root_.Flock.Transcript
open Verity.Local
open Verity.Flock.Argument.Verifier (Reducing absorbSlices transposed switchedBy)

variable {C : Type} (ch : Channel C) (send : Sends)

/-- The word coordinates of a repetition's two claims, read off the coins of
    its rounds: the lincheck's in reverse then the zerocheck's last ones, and
    the outer point. -/
def roundPoints (m kLog : Nat) (rounds : Array Round) : Array (List F128) :=
  let coin := fun j e => (rounds[j]!.coins).getD e 0
  let rho := (Array.range (m - 6)).map fun j => coin (3 + j) 0
  let ts := (Array.range (kLog - 6)).map fun j => coin (5 + (m - 6) + j) 0
  #[(ts.reverse ++ rho.extract (kLog - 6) (m - 6)).toList.drop 1,
    (pinned ++ (Array.range (m - 13)).map (coin 1)).toList.drop 1]

/-- The test that the mask slot's weights have full rank at the points.
    Plain Flock has no mask slot and no test. -/
abbrev RankTest := Option (Array (List F128) → Bool)

/-- Refuse the coins at which the vectors sent next would not be hidden. -/
def rankCheck (full : RankTest) (prior own : Array (List F128)) : V Unit :=
  match full with
  | none => pure ()
  | some full =>
    if full (prior ++ own) then pure () else throw "degenerate coins: the mask slot's weights are rank-deficient"

/-- The two claims the reduce phase leaves, then the statement's own. -/
def claimsOf (st : Reducing) (r : Reduced) (extras : Array Claim) : Array Claim :=
  abcClaims st.m st.kLog r.zc r.lc ++ extras

/-- A claim's vector: `s[v] = Σ_y eq(x[1..], y)·z[128y + v]`. -/
def switchVec (tr : Table) (c : Claim) : Array F128 :=
  let eY := eqTable (c.x.extract 1 c.x.size)
  (Array.range 128).map fun v => sumF eY.size fun y => if tr.z[128 * y + v]! then eY[y]! else 0

/-- Send a vector, then draw its seven coins. -/
def switchCoins (s : Array F128) : PM C (Array F128) := do
  liftTM (absorbSlices s)
  sampleVec ch 7

/-- What the claims pass on: the vectors sent, their values, their points. -/
abbrev Switches := Array (Array F128) × Array F128 × Array (Array F128 × Array F128)

/-- One claim, on what the claims before it left. -/
def switchClaim (tr : Table) (claims : Array Claim) (k : Nat) (now : Switches) : PM C Switches := do
  let c := claims[k]!
  let s := send.vector k (switchVec tr c)
  let coins ← switchCoins ch s
  return (now.1.push s,now.2.1.push (transposed coins s),now.2.2.push (coins,c.x.extract 1 c.x.size))

/-- The ring switch: the vectors as sent, the batched claim, and what it is about. -/
def ringSwitch (tr : Table) (claims : Array Claim) : PM C (Array (Array F128) × F128 × Array Switched) := do
  liftTM (label "flock-pcs-open-batch-v0")
  let now ← steps (switchClaim ch send tr claims) claims.size (#[],#[],#[])
  let gamma ← sampleVec ch claims.size
  return (now.1,switchedBy claims.size gamma now.2.1 now.2.2)

/-- **The ring-switch phase**: the rank check on the coins so far, then the
    ring switch on the reduce phase's claims and the statement's. -/
def switchPhase (st : Reducing) (full : RankTest) (prior : Array (List F128)) (tr : Table) (r : Reduced)
    (extras : Array Claim) : PM C (Array (Array F128) × F128 × Array Switched) := do
  let t ← get
  liftM (rankCheck full prior (roundPoints st.m st.kLog t.rounds))
  ringSwitch ch send tr (claimsOf st r extras)

end Verity.Flock.Argument.Prover
