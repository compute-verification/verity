import Base.Field
import constructions.FlockTyped.LincheckChecked
import constructions.FlockTyped.PlainVerifier
import verity.circuits.Serialization
import verity.circuits.Traversal
import verity.runtime.Endpoint

/-! Exercise only the persisted program, including its call tags and both
projected endpoints. All values here are deterministic test inputs. -/
set_option autoImplicit false
namespace FlockTest
open Verity Verity.Circuit Constructions.FlockTyped Linear Arithmetic
open Flock (F128)

local instance : Zero F128 := ⟨F128.zero⟩
local instance : Inv F128 := ⟨F128.inv⟩

def tokenOp {n} (g : Gate n) (x : Fin n → Bool ⊕ F128) : Bool ⊕ F128 :=
  .inr (eval g fun i => match x i with | .inr e => e | .inl _ => panic! "flag as scalar")

-- Refuse every field delivery once and resume from the returned endpoints.
def checkDeliveries {A : Nat → Type} (peers : ∀ l, Endpoint Nat F128 (A l))
    (expected : List (Nat × F128)) : IO (A prover × A verifier) := do
  let mut waiting := peers
  for (sender,value) in expected do
    let (refused,stopped) := Endpoint.executePrefix waiting [sender] (fun _ => false)
    unless refused.isEmpty do throw (.userError "refused delivery crossed")
    let some (e,next) := Endpoint.step? stopped sender | throw (.userError "failed to resume")
    unless e.src == sender && e.dst == (if sender == prover then verifier else prover) && e.value == value do
      throw (.userError "unexpected delivery")
    waiting := next
  let ([],some (a,b)) := Endpoint.connect prover verifier (waiting prover) (waiting verifier)
    | throw (.userError "phase endpoints did not finish")
  return (a,b)

def roundMessages {n : Nat} (q : Fin n → F128 × F128) (r : Fin n → F128) :=
  (List.finRange n).flatMap fun i => [(prover,(q i).1),(prover,(q i).2),(verifier,r i)]

def replay {I O : Shape} (src : Arithmetic.Circuit I O) (x : I.Pos → F128) (want : O.Pos → F128)
    (tags : List Nat) (use : Arithmetic.Circuit I O → IO Unit := fun _ => pure ()) : IO Unit := do
  let bytes := src.serialize
  let some p := Program.deserialize (Op := Gate) (I := I) (O := O) bytes
    | throw (.userError "invalid program")
  let ports := List.ofFn O.order.name
  let some t := p.execute tokenOp ports (Sum.inr ∘ x)
    | throw (.userError "execution failed")
  let some ⟨d,_⟩ := p.unroll ports [] | throw (.userError "unrolling failed")
  unless t.advice? == some [] && d.calls == t.circuit.calls && d.calls.map (·.tag) == tags &&
      List.ofFn (t.trace ∘ t.circuit.output) == ports.map (Sum.inr ∘ want) do
    throw (.userError "trace, call order or output mismatch")
  IO.println s!"Replayed {bytes.size} bytes, {d.size} gates and inputs."
  (← IO.getStdout).flush
  use p

def calls (n : Nat) := (List.replicate n [prover,verifier,prover]).flatten

def check (n : Nat) (connect : Bool) : IO Unit := do
  let output := (Tables 64).sum Scalar
  let c := fun i : Nat => F128.mk (i+7).toUInt64 19
  let z := fun i : Nat => F128.mk (i*i+3).toUInt64 (i+2).toUInt64
  let claim : F128 := ⟨29,11⟩
  let r := fun i : Fin n => F128.mk (31+i.val).toUInt64 13
  let x := Linear.input n c z claim r
  let (messages,row) := lincheckTables r c z
  let y := lincheckRounds r claim messages
  let want : output.Pos → F128 := Sum.elim
    (Sum.elim (fun i => lincheckFold n r c i.val) row) (fun _ => y)
  replay (Linear.rounds n) x want (calls n) fun p => do
    let some net := p.project? some (source n) target | throw (.userError "placement failed")
    unless connect do return
    let peers := Dataflow.Projection.start net (Program.interpret Arithmetic.eval) (fun _ => false) x
    let (a,b) ← checkDeliveries peers (roundMessages messages r)
    unless b ⟨.inr 0,rfl⟩ == y &&
        (List.ofFn (Tables 64).order.name).all (fun i => a ⟨.inl i,rfl⟩ == want (.inl i)) do
      throw (.userError "projected outputs differ")
    IO.println s!"rounds={n}, delivery prefixes passed"

-- A sparse 128-column, two-block instance. Column 3 occurs twice, and
-- column 0 is both a matrix entry and the pin.
def instanceS : Constraints :=
  ⟨7,1,by decide,fun i => if i.val == 0 then [0,3,3] else [],
    fun i => if i.val == 65 then [4,127] else [],0,[]⟩

def nodes (i : Fin 64) := Flock.phi8 i.val

-- Independent quadratic evaluation, including challenges at the nodes.
def directWeights (scale x : F128) (i : Fin 64) :=
  (List.finRange 64).foldl (fun t j => if i == j then t else t * (x + nodes j)) scale

-- Verifier-only replay. The supplied weights exercise the interface, with
-- no security claim about this small instance or its challenge choices.
def checkVerifier : IO Unit := do
  let S := instanceS
  let skip : SkipDomain F128 := ⟨nodes,fun x i => x + nodes i,fun x i => x * nodes i⟩
  let pinned : Fin 7 → F128 := fun i => ⟨4+i.val.toUInt64,13⟩
  let cz : ZerocheckCoins F128 S := ⟨fun _ => 0,⟨7,2⟩,fun i => ⟨5,i.val.toUInt64⟩⟩
  let cl : LincheckCoins F128 S := ⟨⟨3,1⟩,0,⟨7,4⟩,fun _ => ⟨23,5⟩⟩
  let lagrange := skip.other
  let fold := foldedRow lagrange S
  let zero : ZerocheckResponse F128 S := ⟨fun _ => 0,fun _ => 0,fun _ => (0,0),0,0⟩
  let empty : LincheckResponse F128 S := ⟨fun _ => (0,0),fun _ => 0⟩
  let test (z : ZerocheckResponse F128 S) (l : LincheckResponse F128 S) : IO (Bool × Bool) := do
    let (ev,p) := checkZerocheck skip pinned S z cz
    let (ab,[(lhs,rhs)]) := checkLincheck lagrange S ev l cl fold
      | throw (.userError "wrong equation count")
    let want := Sum.elim (pair p.claim (p.a*p.b)) (Sum.elim (pair lhs rhs) (pair ab.value ev.c))
    let x := Plain.inputs lagrange skip pinned S z l cz cl fold
    let _ ← replay (Plain.sumchecks S) x want []
    return (p.claim == p.a*p.b, lhs == rhs)
  unless (← test zero empty) == (true,true) do throw (.userError "zero equations failed")
  unless (← test {zero with b := 1} empty) == (true,false) do throw (.userError "changed b passed")
  let z := {zero with a := 1, b := 1}
  unless !(← test z empty).1 do throw (.userError "changed product passed")
  let _ ← test {z with rowAB := nodes, rowC := nodes ∘ Fin.rev, rounds := fun _ => (1,1)}
    ⟨fun _ => (⟨3,4⟩,⟨5,6⟩),nodes⟩
  IO.println "Both sumcheck equations and both outgoing values matched on four transcripts."

def checkPhase : IO Unit := do
  let S := instanceS
  let scale := ((List.finRange 64).foldl (fun t i => if i.val == 0 then t else t * nodes i) (1 : F128)).inv
  let z : Table S := fun o c => (o.val + c.val) % 3 == 1
  let pe : Evaluations F128 F128 S :=
    ⟨⟨7,11⟩,fun i => ⟨13,i.val.toUInt64⟩,fun _ => 0,⟨21,0⟩,⟨9,10⟩,0⟩
  let ve := {pe with a := ⟨19,3⟩, z := ⟨9,7⟩}
  let ch : LincheckCoins F128 S := ⟨⟨3,1⟩,⟨11,0⟩,⟨27,13⟩,fun _ => ⟨23,5⟩⟩
  let lagrange := directWeights scale
  let (pc,msg) := lincheck lagrange S z pe ch
  let (vc,[(lhs,rhs)]) := checkLincheck lagrange S ve msg ch
    | throw (.userError "wrong equation count")
  let want : Final.Pos → F128 :=
    Sum.elim (Sum.elim (scalar pc.value) pc.skip)
      (Sum.elim (Sum.elim (scalar vc.value) vc.skip) (pair lhs rhs))
  let tables := tabulate nodes scale S pe ve ch (foldedRow lagrange S)
  let x := inputsFor nodes scale S ve z ch tables
  replay (checked S) x want ([prover,verifier] ++ calls (S.kLog-6) ++ [verifier,prover]) fun p => do
    let some net := p.project? some (sessionSource _) sessionTarget
      | throw (.userError "phase did not project")
    let peers := Dataflow.Projection.start net (Program.interpret Arithmetic.eval) (fun _ => false) x
    let expected := [(verifier,ch.α),(verifier,ch.β)] ++
      roundMessages msg.rounds ch.rounds ++
      (List.ofFn fun i => (prover,msg.row i)) ++ [(verifier,ch.last)]
    let (a,b) ← checkDeliveries peers expected
    unless (List.ofFn Reading.order.name).all (fun i => a ⟨.inl i,rfl⟩ == want (.inl i)) &&
        (List.ofFn (Reading.sum Pair).order.name).all (fun i => b ⟨.inr i,rfl⟩ == want (.inr i)) do
      throw (.userError "phase peer outputs differ")
    IO.println s!"phase delivered {expected.length} field elements, every refusal and resumption passed"

end FlockTest

def main (args : List String) : IO Unit := do
  FlockTest.checkVerifier
  for n in [0,1,2] do FlockTest.check n (n < 2 || args.contains "--extended")
  if args.contains "--extended" then FlockTest.checkPhase
