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

def honest : Trace :=
  let bits := (Array.range (2 ^ st.m)).map fun a => a % (2 ^ kLog) == pin || (a * 2654435761) % 7 < 3
  ⟨bits,bits,bits⟩

/-- The trace with one bit of `c` flipped. -/
def flipped : Trace := { honest with z := honest.z.modify 300 (!·) }

def lay : _root_.Flock.Zk.PadLayout := .new st.m kLog 0

/-- Pads, with `h_ab = h_a·h_b` as the masked product reads. -/
def pads : Array F128 :=
  let h := (Array.range lay.len).map fun i => (⟨0x51afd7ed558ccd * (i.toUInt64 + 1),0x4cf5ad432745937f + i.toUInt64⟩ : F128)
  h.set! lay.hab (h[lay.fa]! * h[lay.fb]!)

/-- The statement's own claim: the trace's value at a point it fixes. -/
def linkClaim (tr : Trace) : Claim :=
  let c : Claim := { value := 0, skip := skipWeights ⟨5,3⟩, x := (Array.range 8).map fun i => ⟨i.toUInt64 + 11,7⟩ }
  { c with value := _root_.Flock.Zk.claimCheck c (switchVec tr c) }

/-- The rank test at this size, whose slot is too small for the deployed one:
    the points it is asked about are those the ring switch opens. -/
def sees (r : Reduced) : RankTest := some fun points =>
  points == ((claimsOf st r #[]).map fun c => c.x.toList.drop 1)

/-- **The reduce phase's graph** on the honest trace. -/
def reduceP (send : Sends) (pads : Option ByteArray) : V (Reduced × Talk Nat) := do
  let out ← Verity.Local.Flow.eval (fun _ => none) (reduceFlow coins send st pads.isSome) fun
    | .cap => ⟨.bytes,cap⟩
    | .root => ⟨.bytes,pads.getD ByteArray.empty⟩
    | .table => ⟨.table,honest⟩
    | .talk => ⟨.talk,(Transcript.init #[] dom,0)⟩
    | _ => ⟨.element,0⟩
  pure (← (out .reduced).as Kind.reduced,← (out .talk).as Kind.talk)

/-- **The ring-switch phase's graph** on what the reduce phase left, and the trace `tr`. -/
def switchP (send : Sends) (full : RankTest) (tr : Trace) (r : Reduced) (s : Talk Nat) :
    V (_root_.Flock.Proof × Transcript) := do
  let out ← Verity.Local.Flow.eval (fun _ => none) (switchFlow coins send st full 1) fun
    | .table => ⟨.table,tr⟩
    | .reduced => ⟨.reduced,r⟩
    | .extras => ⟨.claims,#[linkClaim honest]⟩
    | .prior => ⟨.points,#[]⟩
    | .talk => ⟨.talk,s⟩
    | _ => ⟨.element,0⟩
  let sw ← (out .switched).as Kind.switched
  let t ← (out .talk).as Kind.talk
  pure ({ proofOf r with ringSwitches := sw.1 },t.1)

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

def clearAccepts (p : _root_.Flock.Proof) (t : Transcript) : V Unit :=
  discard (switchV Verity.Flock.Argument.Verifier.plain Verity.Flock.Argument.Verifier.clear p t)

/-- Behind the pads the sumchecks' two claims are constraints, the statement's an equation. -/
def maskedAccepts (proof : _root_.Flock.Proof) (t : Transcript) : V Unit := do
  let p : _root_.Flock.Zk.ZkProof :=
    { proof, level0 := default, inner := { (default : _root_.Flock.Zk.InnerProof) with root } }
  let red ← switchV Verity.Flock.Argument.Verifier.masked (Verity.Flock.Argument.Verifier.behind lay) p t
  let claims := (red.replayed st.m st.kLog).claims
  let sums := red.constraints.map (·.2) ++
    #[red.w.addConst (_root_.Flock.Zk.claimCheck claims[0]! proof.ringSwitches[0]!),
      red.c.addConst (_root_.Flock.Zk.claimCheck claims[1]! proof.ringSwitches[1]!)]
  if sums.all (holds pads) then pure () else throw "a constraint fails on the pads"

/-- On one run of the reduce phase: the honest vectors are accepted, and
    those of a trace with one bit flipped refused. -/
def tells (send : Sends) (root : Option ByteArray) (full : Reduced → RankTest)
    (accepts : _root_.Flock.Proof → Transcript → V Unit) : Bool :=
  match reduceP send root with
  | .error _ => false
  | .ok (r,s) =>
    let run := fun tr => switchP send (full r) tr r s >>= fun (p,t) => accepts p t
    (run honest).toBool && !(run flipped).toBool

#guard tells clear none (fun _ => none) clearAccepts
#guard tells (behind lay pads) (some root) sees maskedAccepts
-- at points the rank test refuses, the prover stops at that step
#guard match reduceP (behind lay pads) (some root) with
  | .error _ => false
  | .ok (r,s) => match switchP (behind lay pads) (some fun _ => false) honest r s with
    | .ok _ => false
    | .error e => e == "degenerate coins: the mask slot's weights are rank-deficient"

end Verity.Flock.Argument.Prover.SwitchCheck
