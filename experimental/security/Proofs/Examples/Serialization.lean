module

public import verity.circuits.Serialization
meta import verity.circuits.Serialization

/-! One program file, several paths. The file contains neither the
    values nor the decisions needed to select any one path. -/
@[expose] public section
set_option autoImplicit false
namespace Verity.Program.Example.Serialization

inductive Op : Nat → Type where
  | next : Op 1

def basis : File.Basis Op := ⟨17, fun
  | 1, 0 => some .next
  | _, _ => none⟩

-- Carry one value. Each item is a Boolean deciding whether to advance it.
def advance (n : Nat) : List File.Def :=
  [ .prim 1 0,
    .annotate 7 0,
    .ret 3 [⟨2,1,1⟩],
    .let 1 [⟨0,1,1⟩] 2,
    .ret 2 [⟨0,1,1⟩],
    .branch 1 3 4,
    .scan n 1 5,
    .annotate 9 6 ]

def save (ds : List File.Def) : ByteArray :=
  match File.build basis ds with
  | some p => serialize p
  | none => .empty

def eval : ∀ {n}, Op n → (Fin n → Bool ⊕ Nat) → Bool ⊕ Nat
  | _, .next, x => Sum.map id Nat.succ (x 0)

def check (b : ByteArray) (flags : Word) : Bool := Id.run do
  let some p := deserialize basis b | return false
  if h : 0 < p.root.outputs then
    let g := p.program [⟨0,h⟩]
    let some c := g.execute eval (fun i =>
      if i.val = 0 then .inr 42 else .inl (flags[i.val-1]?.getD false)) | return false
    let some ⟨d,_⟩ := g.unroll flags | return false
    let n := flags.count true
    return p.defs == advance flags.length && p.root.inputs == flags.length + 1 &&
      p.root.outputs == 1 && c.advice? == some flags &&
      List.ofFn (c.trace ∘ c.circuit.output) == [.inr (42+n)] &&
      d.size == flags.length + 1 + n &&
      d.tests.map Fin.val == List.range' 1 flags.length &&
      d.calls == c.circuit.calls && d.calls.map (·.tag) == 9 :: List.replicate n 7 &&
      (d.calls.map (·.path)).eraseDups.length == n+1
  else return false

#guard
  let b := save (advance 3)
  b.data == #[233,114,17,173,34,37,75,150,72,150,69,82,82,206,41,105,173,243,0] &&
  (List.range 8).all fun i => check b ((List.range 3).map i.testBit)
#guard check (save (advance 0)) []

-- File size tracks the encoded count. Loading never executes the body.
#guard Id.run do
  let n := 10^12
  let b := save (advance n)
  let some p := deserialize basis b | return false
  return b.size == 28 && p.root.inputs == n+1 && p.defs == advance n

-- Two calls to the same definition, then two uses of the second result.
#guard Id.run do
  let b := save [.prim 1 0, .annotate 7 0, .ret 3 [⟨2,1,1⟩],
    .let 1 [⟨1,1,1⟩] 2, .let 1 [⟨0,1,1⟩] 3]
  let some p := deserialize basis b | return false
  let ports := List.finRange p.root.outputs
  let some c := (p.program (ports ++ ports)).execute eval (fun _ => .inr 12) | return false
  return c.circuit.calls.map (·.tag) == [7,7] && c.circuit.size == 3 &&
    List.ofFn (Fin.val ∘ c.circuit.output) == [2,2] &&
    List.ofFn (c.trace ∘ c.circuit.output) == [.inr 14,.inr 14]

-- A zero-carry scan collects its two outputs per step in row-major order.
#guard Id.run do
  let some p := deserialize basis (save [.ret 2 [⟨1,1,1⟩,⟨0,1,1⟩], .scan 2 0 0]) | return false
  let some ⟨d,_⟩ := (p.program (List.finRange p.root.outputs)).unroll [] | return false
  return List.ofFn (Fin.val ∘ d.output) == [1,0,3,2]

-- The cache is rotated one request at a time. Inspect the wraparound
-- without enumerating the interface or generating an input trace.
def rotate : List File.Def :=
  let width := 131072 * 80
  [.ret (256*width) [⟨width,255*width,1⟩,⟨0,width,1⟩], .annotate 4 0]

#guard Id.run do
  let b := save rotate
  let some p := deserialize basis b | return false
  let some ⟨d,_⟩ := (p.program []).unroll [] | return false
  let [call] := d.calls | return false
  let w := 131072 * 80
  return b.size == 33 && call.inputs.count == 256*w && call.outputs.count == 256*w &&
    call.outputs.get? 0 == some w && call.outputs.get? (255*w-1) == some (256*w-1) &&
    call.outputs.get? (255*w) == some 0 && call.outputs.get? (256*w-1) == some (w-1)

-- Duplicates, strided wires and broadcasts preserve source order.
#guard Id.run do
  let some p := deserialize basis (save [.ret 6 [⟨1,3,2⟩,⟨0,2,0⟩],.annotate 0 0]) | return false
  let some ⟨d,_⟩ := (p.program []).unroll [] | return false
  let [call] := d.calls | return false
  return call.outputs.toList == [1,3,5,0,0]

#guard
  let b := save (advance 3)
  (deserialize { basis with id := 18 } b).isNone &&
  (deserialize basis (b.extract 0 (b.size-1))).isNone &&
  (deserialize basis (b.push 0)).isNone && (deserialize basis .empty).isNone

-- Version 1, basis 17, one identity wire. The top bit is padding.
#guard
  let identity := save [.ret 1 [⟨0,1,1⟩]]
  let invalid : List (Array UInt8) := [
    #[235,146,36,18],    -- wrong version
    #[233,146,36,146],   -- nonzero padding
    #[233,146,151,0],    -- unknown form
    #[233,18,9],         -- unknown operation
    #[233,18,0],         -- wrong arity
    #[233,146,22],       -- self-reference
    #[233,146,148,40,3], -- last source out of bounds
    #[233,82,68,162,16]] -- different result counts on a branch
  identity.data == #[233,146,36,18] &&
    invalid.all fun data => (deserialize basis ⟨data⟩).isNone

#guard
  let bad : List (List File.Def) := [
    [], [.prim 1 7], [.prim 2 0], [.annotate 1 0], [.scan 2 0 1,.ret 0 []],
    [.ret 3 [⟨0,0,1⟩]], [.ret 3 [⟨0,3,2⟩]], [.ret 3 [⟨3,1,0⟩]],
    [.prim 1 0,.ret 2 [],.let 0 [] 1], [.prim 1 0,.ret 0 [],.let 0 [⟨0,1,1⟩] 1],
    [.ret 1 [],.branch 1 0 0], [.ret 1 [],.ret 2 [],.branch 0 0 1],
    [.prim 1 0,.ret 1 [],.branch 0 0 1], [.ret 1 [],.scan 3 1 0] ]
  bad.all fun ds => (File.build basis ds).isNone

end Verity.Program.Example.Serialization
