import Base.Field
import constructions.FlockTyped.LincheckResult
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

def tokenOp {n} (g : Gate n) (x : Fin n → Bool ⊕ F128) : Bool ⊕ F128 :=
  .inr (eval g fun i => match x i with | .inr e => e | .inl _ => panic! "flag as scalar")

def check (n : Nat) (connect : Bool) : IO Unit := do
  let inputs := Inputs n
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
  let bytes := (Linear.rounds n).serialize
  let some p := Program.deserialize (Op := Gate) (I := inputs) (O := output) bytes
    | throw (.userError "invalid program")
  let ports := List.ofFn output.order.name
  let some t := p.execute tokenOp ports (Sum.inr ∘ x)
    | throw (.userError "execution failed")
  let some ⟨d,_⟩ := p.unroll ports [] | throw (.userError "unrolling failed")
  unless t.advice? == some [] && d.calls == t.circuit.calls &&
      d.calls.map (·.tag) == (List.replicate n [prover,verifier,prover]).flatten &&
      List.ofFn (t.trace ∘ t.circuit.output) == ports.map (Sum.inr ∘ want) do
    throw (.userError "trace, call order or output mismatch")
  IO.println s!"Replayed {n} rounds. Checking projection."
  (← IO.getStdout).flush
  let some net := p.project? some (source n) target | throw (.userError "placement failed")
  unless connect do return
  let peers := Dataflow.Projection.start net fieldOp (fun _ => false) x
  -- Refuse each field delivery once, then continue from the returned
  -- endpoints. A single pass visits every cut, including the empty one.
  let mut waiting := peers
  for i in List.finRange n do
    for (sender,value) in [(prover,(messages i).1),(prover,(messages i).2),(verifier,r i)] do
      let (refused,stopped) := Endpoint.executePrefix waiting [sender] (fun _ => false)
      unless refused.isEmpty do throw (.userError "refused delivery crossed")
      let some (e,next) := Endpoint.step? stopped sender | throw (.userError "failed to resume")
      unless e.src == sender && e.dst == (if sender == prover then verifier else prover) && e.value == value do
        throw (.userError "unexpected delivery")
      waiting := next
  let ([],some (a,b)) := Endpoint.connect prover verifier (waiting prover) (waiting verifier)
    | throw (.userError "extra delivery or stuck endpoint")
  unless b ⟨.inr 0,rfl⟩ == y &&
      (List.ofFn (Tables 64).order.name).all (fun i => a ⟨.inl i,rfl⟩ == want (.inl i)) do
    throw (.userError "projected outputs differ")
  IO.println s!"rounds={n}, bytes={bytes.size}, gates and inputs={d.size}, delivery prefixes passed"

end FlockTest

def main (args : List String) : IO Unit := do
  for n in [0,1,2] do FlockTest.check n (n < 2 || args.contains "--extended")
