import evidence.Constructions.Flock.Prover.ReduceCheck
import evidence.Constructions.Flock.Prover.RingSwitchGraph

/-! The reduce phase's graph then the ring-switch phase's, against the
    verifier's. The size is m = 14, one up from the reduce phase's check: at
    13 the outer point has no coin of its own, so it is no round, and the
    rank check counts its rounds. The statement adds one claim of its own. -/
set_option autoImplicit false
namespace Verity.Flock.Argument.Prover.SwitchCheck
open _root_.Flock
open _root_.Flock.Transcript
open Verity.Flock.Argument.Verifier (Reducing)
open Check (coins kLog pin cap dom root proofOf holds)

def st : Reducing := { Check.st with m := 14 }

def honest : Table :=
  let bits := (Array.range (2 ^ st.m)).map fun a => a % (2 ^ kLog) == pin || (a * 2654435761) % 7 < 3
  ⟨bits,bits,bits⟩

/-- The trace with one bit of `c` flipped. -/
def flipped : Table := { honest with z := honest.z.modify 300 (!·) }

def lay : _root_.Flock.Zk.PadLayout := .new st.m kLog 0

/-- Pads, with `h_ab = h_a·h_b` as the masked product reads. -/
def pads : Array F128 :=
  let h := (Array.range lay.len).map fun i => (⟨0x51afd7ed558ccd * (i.toUInt64 + 1),0x4cf5ad432745937f + i.toUInt64⟩ : F128)
  h.set! lay.hab (h[lay.fa]! * h[lay.fb]!)

/-- The statement's own claim: the trace's value at a point it fixes. -/
def linkClaim (tr : Table) : Claim :=
  let c : Claim := { value := 0, skip := skipWeights ⟨5,3⟩, x := (Array.range 8).map fun i => ⟨i.toUInt64 + 11,7⟩ }
  { c with value := _root_.Flock.Zk.claimCheck c (switchVec tr c) }

/-- The rank test at this size, whose slot is too small for the deployed one:
    the points it is asked about are those the ring switch opens. -/
def sees (r : Reduced) : RankTest := some fun points =>
  points == ((claimsOf st r #[]).map fun c => c.x.toList.drop 1)

/-- **The prover's graphs**: the reduce phase on `tr`, then the ring switch on `tr'`. -/
def switchP (send : Sends) (pads : Option ByteArray) (full : Reduced → RankTest) (tr tr' : Table) :
    V (_root_.Flock.Proof × Transcript) := do
  let out ← Verity.Local.Flow.eval (fun _ => none) (reduceFlow coins send st pads cap) fun
    | .table => ⟨.table,tr⟩
    | .talk => ⟨.talk,(Transcript.init #[] dom,0)⟩
    | _ => ⟨.element,0⟩
  let r ← (out .reduced).as Kind.reduced
  let t ← (out .talk).as Kind.talk
  let out ← Verity.Local.Flow.eval (fun _ => none) (switchFlow coins send st (full r) 1) fun
    | .table => ⟨.table,tr'⟩
    | .reduced => ⟨.reduced,r⟩
    | .extras => ⟨.claims,#[linkClaim honest]⟩
    | .prior => ⟨.points,#[]⟩
    | .talk => ⟨.talk,t⟩
    | _ => ⟨.element,0⟩
  let s ← (out .switched).as Kind.switched
  let t' ← (out .talk).as Kind.talk
  pure ({ proofOf r with ringSwitches := s.1 },t'.1)

open Verity.Flock.Argument.Verifier in
/-- **The verifier's graphs** on a proof and the recorded rounds: what its
    sumchecks leave, once its ring switch accepts and every round is read. -/
def switchV (v : Variant) (h : Held v.Value) (p : v.Proof) (t : Transcript) :
    V (Verity.Flock.Argument.Verifier.Reduced v.Value) := do
  let out ← Verity.Local.Flow.eval (truth v) (sumcheckFlow v h st) fun
    | .proof => ⟨.proof,p⟩
    | .transcript => ⟨.transcript,Transcript.init t.rounds dom⟩
    | _ => ⟨.element,0⟩
  let r ← (out .reduced).as Verity.Flock.Argument.Verifier.Kind.reduced
  let t' ← (out .transcript).as Verity.Flock.Argument.Verifier.Kind.transcript
  let own := sumcheckClaims v { (default : Setup) with m := st.m, kLog := st.kLog } p r
  let out ← Verity.Local.Flow.eval (truth v) (ringSwitchFlow v 3) fun
    | .claims => ⟨.claims,own.push (linkClaim honest)⟩
    | .proof => ⟨.proof,p⟩
    | .transcript => ⟨.transcript,t'⟩
    | _ => ⟨.element,0⟩
  let s ← (out ()).as Verity.Flock.Argument.Verifier.Kind.switched
  if s.2.k == t.rounds.size then pure r else throw "rounds left unread"

def clearSwitches (tr' : Table) : Bool :=
  match switchP clear none (fun _ => none) honest tr' with
  | .error _ => false
  | .ok (p,t) => (switchV Verity.Flock.Argument.Verifier.plain Verity.Flock.Argument.Verifier.clear p t).toBool

/-- Behind the pads the sumchecks' two claims are constraints, the statement's an equation. -/
def maskedSwitches (full : Reduced → RankTest) (tr' : Table) : Bool :=
  match switchP (behind lay pads) (some root) full honest tr' with
  | .error _ => false
  | .ok (proof,t) =>
    let p : _root_.Flock.Zk.ZkProof :=
      { proof, level0 := default, inner := { (default : _root_.Flock.Zk.InnerProof) with root } }
    match switchV Verity.Flock.Argument.Verifier.masked (Verity.Flock.Argument.Verifier.behind lay) p t with
    | .error _ => false
    | .ok red =>
      let claims := (red.replayed st.m st.kLog).claims
      red.constraints.all (holds pads ·.2) &&
        holds pads (red.w.addConst (_root_.Flock.Zk.claimCheck claims[0]! proof.ringSwitches[0]!)) &&
        holds pads (red.c.addConst (_root_.Flock.Zk.claimCheck claims[1]! proof.ringSwitches[1]!))

#guard clearSwitches honest
#guard !clearSwitches flipped
#guard maskedSwitches sees honest
#guard !maskedSwitches sees flipped
-- at coins the rank test refuses, the prover stops
#guard !maskedSwitches (fun _ => some fun _ => false) honest

end Verity.Flock.Argument.Prover.SwitchCheck
