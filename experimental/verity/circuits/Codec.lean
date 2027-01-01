module

public import verity.circuits.Query
public import verity.circuits.Wiring
public import Lean.Data.Json

@[expose] public section
set_option backward.privateInPublic true
set_option backward.privateInPublic.warn false

/- Canonical arrays of naturals. The construction supplies stable operation
   codes and their arities. Gate IDs are positions, independent of Lean names. -/
namespace Verity.CircuitDescription
open Lean
variable {Op : Nat → Type}

private def tree {n : Nat} : SelectionTree (Fin n) → Json
  | .empty => .null
  | .leaf ops outputs => .arr #[toJson (ops.map Fin.val),toJson (outputs.map Fin.val)]
  | .group children => .arr #[.arr (Array.ofFn fun i => tree (children i))]

open Verity.Program.Wiring (Blocks)

/-- Explicit references by default. A compact replacement must denote
    exactly the same ordered family, including repeated wires. -/
abbrev Packing (w : Family Nat) := Option {b : Blocks // b.wires = w}

def operands {i : Nat} : Verity.Gate Op i → Family Nat
  | .input => .empty
  | .apply _ src => ⟨_, fun j => (src j).val⟩

/-- A choice of representation for one circuit. No search for patterns
    in opaque Lean functions, even for the leading run of inputs. -/
structure Compact (d : CircuitDescription Op) where
  inputCount : Nat
  size : inputCount ≤ d.size
  inputs : ∀ i : d.Gate, i.val < inputCount → d.gate i = .input
  sources : ∀ i, Packing (operands (d.gate i)) := fun _ => none
  outputs : Packing ⟨d.outputCount, fun i => (d.output i).val⟩ := none
  calls : ∀ c ∈ d.calls, Packing c.inputs × Packing c.outputs := fun _ _ => (none, none)

private def refs (w : Family Nat) : Packing w → Json
  | none => toJson (Array.ofFn w.get)
  | some ⟨b,_⟩ => .arr #[toJson b.width, toJson b.starts]

private def callJson (c : Call) (p : Packing c.inputs × Packing c.outputs) : Json :=
  .arr #[toJson c.tag, toJson c.path, toJson c.start, toJson c.stop,
    refs _ p.1, refs _ p.2]

private def gateJson (code : ∀ {k}, Op k → Nat) {i} (g : Verity.Gate Op i)
    (p : Packing (operands g)) : Json :=
  match g with
  | .input => .null
  | .apply op _ => .arr #[toJson (code op), refs _ p]

def encodeJson (code : ∀ {k}, Op k → Nat) (d : CircuitDescription Op)
    (compact : Option (Compact d) := none) : Json :=
  let tests := toJson (d.tests.map Fin.val)
  match compact with
  | some p =>
    let gates := Array.ofFn fun i : Fin (d.size - p.inputCount) =>
      let j : d.Gate := ⟨p.inputCount + i.val, by have := i.isLt; omega⟩
      gateJson code (d.gate j) (p.sources j)
    let calls := d.calls.attach.toArray.map fun c => callJson c.val (p.calls c.val c.property)
    .arr #[toJson 4, toJson p.inputCount, .arr gates, refs _ p.outputs, tree d.parts, tests, .arr calls]
  | none =>
    let gates := Array.ofFn fun i => gateJson code (d.gate i) none
    let outs := toJson (Array.ofFn fun i => (d.output i).val)
    if !d.calls.isEmpty then
      let calls := d.calls.toArray.map fun c => callJson c (none, none)
      .arr #[toJson 3, .arr gates, outs, tree d.parts, tests, .arr calls]
    else if d.tests.isEmpty then .arr #[toJson 1,.arr gates,outs,tree d.parts]
    else .arr #[toJson 2,.arr gates,outs,tree d.parts,tests]

def encode (code : ∀ {k}, Op k → Nat) (d : CircuitDescription Op)
    (compact : Option (Compact d) := none) : String :=
  (d.encodeJson code compact).compress

private def indices (n : Nat) (j : Json) : Option (Array (Fin n)) := do
  (← j.getArr?.toOption).mapM fun x => do
    let i ← x.getNat?.toOption
    if h : i < n then some ⟨i,h⟩ else none

-- Compact references are data. Reading a circuit never executes an
-- address program or enumerates the wires inside a block.
private def readRefs (limit : Nat) (compact : Bool) (j : Json) : Option (Family (Fin limit)) := do
  if compact then
    if let .arr #[width,.arr starts] := j then
      let w ← width.getNat?.toOption
      let xs ← starts.mapM fun x => x.getNat?.toOption
      if pos : 0 < w then
        let b : Blocks := ⟨w,xs,pos⟩
        if ok : b.fits limit then
          return ⟨b.wires.count, fun i => ⟨b.wires.get i, b.bound ok i⟩⟩
      failure
  return Family.ofArray (← indices limit j)

private def readCall (size : Nat) (compact : Bool) : Json → Option Call
  | .arr #[tag,path,start,stop,ins,outs] => do
    let t ← tag.getNat?.toOption
    let p ← (path.getArr?.toOption >>= (·.mapM fun x => x.getNat?.toOption))
    let a ← start.getNat?.toOption
    let b ← stop.getNat?.toOption
    guard (a ≤ b && b ≤ size)
    return ⟨t, p.toList, a, b, (← readRefs a compact ins).map Fin.val,
      (← readRefs b compact outs).map Fin.val⟩
  | _ => none

private def partsAt (n : Nat) : Nat → Json → Option (SelectionTree (Fin n))
  | 0, _ => none
  | _+1, .null => some .empty
  | depth+1, .arr #[.arr children] => do
    let xs ← children.mapM (partsAt n depth)
    return .group fun i : Fin xs.size => xs[i]
  | _+1, .arr #[ops,outputs] => do
    return .leaf (← indices n ops).toList (← indices n outputs).toList
  | _, _ => none

private def readGate (op : ∀ k, Nat → Option (Op k)) (code : ∀ {k}, Op k → Nat)
    (compact : Bool) (i : Nat) : Json → Option (Verity.Gate Op i)
  | .null => some .input
  | .arr #[tag,wires] => do
    let src ← readRefs i compact wires
    let g ← op src.count (← tag.getNat?.toOption)
    guard (toJson (code g) == tag)
    return .apply g src.get
  | _ => none

def decode (op : ∀ k, Nat → Option (Op k)) (code : ∀ {k}, Op k → Nat)
    (text : String) : Except String (CircuitDescription Op) := do
  let json ← Json.parse text
  let (compact,inputCount,gates,outputs,parts,tests,calls) ← match json with
    | .arr #[v,.arr gates,outputs,parts] =>
      unless v == toJson 1 do throw "circuit version"
      pure (false,0,gates,outputs,parts,Json.arr #[],#[])
    | .arr #[v,.arr gates,outputs,parts,tests] =>
      unless v == toJson 2 do throw "circuit version"
      pure (false,0,gates,outputs,parts,tests,#[])
    | .arr #[v,.arr gates,outputs,parts,tests,.arr calls] =>
      unless v == toJson 3 do throw "circuit version"
      pure (false,0,gates,outputs,parts,tests,calls)
    | .arr #[v,n,.arr gates,outputs,parts,tests,.arr calls] =>
      unless v == toJson 4 do throw "circuit version"
      pure (true,← n.getNat?,gates,outputs,parts,tests,calls)
    | _ => throw "circuit layout"
  let size := inputCount + gates.size
  let some xs := calls.mapM (readCall size compact) | throw "call layout"
  let some wires := indices size tests | throw "test address"
  let some outs := readRefs size compact outputs | throw "output address"
  let some groups := partsAt size text.utf8ByteSize parts | throw "subcircuit layout"
  let read := fun i : Fin gates.size => readGate op code compact (inputCount + i.val) gates[i]
  if ok : ∀ i, (read i).isSome = true then
    let gate := fun i : Fin size =>
      if h : i.val < inputCount then (Verity.Gate.input : Verity.Gate Op i.val)
      else
        let j : Fin gates.size := ⟨i.val - inputCount, by unfold size at i; omega⟩
        have e : inputCount + j.val = i.val := Nat.add_sub_of_le (Nat.le_of_not_gt h)
        cast (congrArg (Verity.Gate Op) e) ((read j).get (ok j))
    let d : CircuitDescription Op := ⟨size,gate,outs.count,outs.get,groups,wires.toList,xs.toList⟩
    unless (if compact then json.compress else d.encode code) == text do
      throw "noncanonical circuit"
    return d
  else throw "unknown operation, arity or forward wire"

end Verity.CircuitDescription
