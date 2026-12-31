module

public import verity.circuits.Query
public import Lean.Data.Json

@[expose] public section
set_option backward.privateInPublic true
set_option backward.privateInPublic.warn false

/- Canonical arrays of naturals. The construction supplies stable operation
   codes and their arities. Gate IDs are positions, independent of Lean names. -/
namespace Verity.CircuitDescription
open Lean
variable {Op : Nat → Type}

private def tree {n : Nat} : Subcircuits (Fin n) → Json
  | .empty => .null
  | .leaf ops outputs => .arr #[toJson (ops.map Fin.val),toJson (outputs.map Fin.val)]
  | .group children => .arr #[.arr (Array.ofFn fun i => tree (children i))]

private def callJson (c : Call) : Json :=
  .arr #[toJson c.tag, toJson c.path, toJson c.start, toJson c.stop, toJson c.inputs.toList, toJson c.outputs.toList]

def encodeJson (code : ∀ {k}, Op k → Nat) (d : CircuitDescription Op) : Json :=
  let gates := Array.ofFn fun i => match d.gate i with
    | .input => Json.null
    | .apply op src => .arr #[toJson (code op),toJson (Array.ofFn fun j => (src j).val)]
  let outs := toJson (Array.ofFn fun i => (d.output i).val)
  if !d.calls.isEmpty then
    .arr #[toJson 3,.arr gates,outs,tree d.parts,toJson (d.tests.map Fin.val),.arr (d.calls.toArray.map callJson)]
  else if d.tests.isEmpty then .arr #[toJson 1,.arr gates,outs,tree d.parts]
  else .arr #[toJson 2,.arr gates,outs,tree d.parts,toJson (d.tests.map Fin.val)]

def encode (code : ∀ {k}, Op k → Nat) (d : CircuitDescription Op) : String :=
  (d.encodeJson code).compress

private def indices (n : Nat) (j : Json) : Option (Array (Fin n)) := do
  (← j.getArr?.toOption).mapM fun x => do
    let i ← x.getNat?.toOption
    if h : i < n then some ⟨i,h⟩ else none

private def readCall (size : Nat) : Json → Option Call
  | .arr #[tag,path,start,stop,ins,outs] => do
    let t ← tag.getNat?.toOption
    let p ← (path.getArr?.toOption >>= (·.mapM fun x => x.getNat?.toOption))
    let a ← start.getNat?.toOption
    let b ← stop.getNat?.toOption
    guard (a ≤ b && b ≤ size)
    return ⟨t, p.toList, a, b, (Family.ofArray (← indices a ins)).map Fin.val,
      (Family.ofArray (← indices b outs)).map Fin.val⟩
  | _ => none

private def partsAt (n : Nat) : Nat → Json → Option (Subcircuits (Fin n))
  | 0, _ => none
  | _+1, .null => some .empty
  | depth+1, .arr #[.arr children] => do
    let xs ← children.mapM (partsAt n depth)
    return .group fun i : Fin xs.size => xs[i]
  | _+1, .arr #[ops,outputs] => do
    return .leaf (← indices n ops).toList (← indices n outputs).toList
  | _, _ => none

private def readGate (op : ∀ k, Nat → Option (Op k)) (i : Nat) : Json → Option (Verity.Gate Op i)
  | .null => some .input
  | .arr #[tag,wires] => do
    let src ← indices i wires
    return .apply (← op src.size (← tag.getNat?.toOption)) (fun j => src[j])
  | _ => none

def decode (op : ∀ k, Nat → Option (Op k)) (code : ∀ {k}, Op k → Nat)
    (text : String) : Except String (CircuitDescription Op) := do
  let (gates,outputs,parts,tests,calls) ← match ← Json.parse text with
    | .arr #[v,.arr gates,outputs,parts] =>
      unless v == toJson 1 do throw "circuit version"
      pure (gates,outputs,parts,Json.arr #[],[])
    | .arr #[v,.arr gates,outputs,parts,tests] =>
      unless v == toJson 2 do throw "circuit version"
      pure (gates,outputs,parts,tests,[])
    | .arr #[v,.arr gates,outputs,parts,tests,.arr calls] =>
      unless v == toJson 3 do throw "circuit version"
      let some xs := calls.mapM (readCall gates.size) | throw "call layout"
      pure (gates,outputs,parts,tests,xs.toList)
    | _ => throw "circuit layout"
  let some wires := indices gates.size tests | throw "test address"
  let some outs := indices gates.size outputs | throw "output address"
  let some groups := partsAt gates.size text.utf8ByteSize parts | throw "subcircuit layout"
  let read := fun i : Fin gates.size => readGate op i.val gates[i]
  if h : ∀ i, (read i).isSome = true then
    let d : CircuitDescription Op := ⟨gates.size,fun i => (read i).get (h i),outs.size,fun i => outs[i],groups,wires.toList,calls⟩
    unless d.encode code == text do throw "noncanonical circuit"
    return d
  else throw "unknown operation, arity or forward wire"

end Verity.CircuitDescription
