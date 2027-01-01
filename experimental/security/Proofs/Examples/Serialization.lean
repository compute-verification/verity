module

import all verity.circuits.Structured
meta import verity.circuits.Combinators
meta import verity.circuits.Query
meta import verity.circuits.Partition
public import verity.circuits.Serialization
public import security.Proofs.Structured
meta import verity.circuits.Serialization
meta import verity.circuits.Traversal

/-! A finite program goes through the wire format before each test. -/
@[expose] public section
set_option autoImplicit false
namespace Verity.Circuit.Example
open Verity.Program (Word BitOp)
open scoped Verity.Circuit.Program
open Shape (axis sum prod batch)
abbrev One := axis 1
abbrev Zero := axis 0
abbrev Pair := sum One One

def readBack {Op : Nat → Type} [GateCodec Op] {I O : Shape}
    (p : Program Op I O) : Option (Program Op I O) := Program.deserialize p.serialize

inductive Op : Nat → Type where
  | next : Op 1

instance : GateCodec Op where
  id := 17
  encode _ := 0
  decode
    | 1, 0 => some .next
    | _, _ => none
  decode_encode := by intro n g; cases g; rfl

def eval : ∀ {n}, Op n → (Fin n → Bool ⊕ Nat) → Bool ⊕ Nat
  | _, .next, x => Sum.map id Nat.succ (x 0)

-- Advance the carry only on a true flag.
def advance (n : Nat) : Program Op (batch n One One) (batch n One Zero) :=
  let next : Program Op Pair One :=
    program (x, flag) do
      let y ← Program.annotate 7 (.prim Op.next) x
      return y
  let step : Program Op Pair (.sum One Zero) :=
    .let (.branch (Sum.inr 0) next (.ret (.left One (.id One)))) (.id Pair)
      (.ret (.append (.right Pair (.id One)) (.ofFn fun z => Fin.elim0 z)))
  .annotate 9 (.scan n step)

def check (flags : Word) : Bool := Id.run do
  let some p := readBack (advance flags.length) | return false
  let some c := p.execute eval [.inl 0] (Sum.elim (fun _ => .inr 42)
    fun (i,_) => .inl (flags.get i)) | return false
  let some d := p.unroll [.inl 0] flags | return false
  let n := flags.count true
  return c.decisionBits? == some flags &&
    List.ofFn (c.trace ∘ c.circuit.output) == [.inr (42+n)] &&
    d.size == flags.length + 1 + n &&
    d.tests.map Fin.val == List.range' 1 flags.length &&
    d.calls == c.circuit.calls && d.calls.map (·.tag) == 9 :: List.replicate n 7 &&
    (d.calls.map (·.path)).eraseDups.length == n+1

#guard (List.range 8).all fun i => check ((List.range 3).map i.testBit)
#guard check []
#guard (advance 3).serialize.data == #[235,242,17,173,34,37,34,146,37,75,36,75,34,18,73,
  73,57,41,17,73,200,146,181,88,222,41,149,214,185,0]
#guard (advance (10^12)).serialize.size == 39 && (readBack (advance (10^12))).isSome

def identity : Program Op One One := .ret (.id One)
#guard identity.serialize.data == #[235,146,136,68,2]

def repeated {I : Shape} (p : Program Op I I) : Program Op I I :=
  program x do
    let y ← p x
    let z ← p y
    return z

def shared {I : Shape} (p : Program Op I I) : Program Op I (.sum I I) :=
  program x do
    let y ← p x
    return (y,y)

def increment : Program Op One One := .annotate 7 (.prim .next)

#guard Id.run do
  let some p := readBack (repeated increment) | return false
  let some c := p.execute eval [0,0] (fun _ => .inr 12) | return false
  return p.definitions == 5 && c.circuit.calls.map (·.tag) == [7,7] &&
    c.circuit.size == 3 && List.ofFn (Fin.val ∘ c.circuit.output) == [2,2] &&
    List.ofFn (c.trace ∘ c.circuit.output) == [.inr 14,.inr 14]

#guard Id.run do
  let some p := readBack (shared increment) | return false
  let some c := p.execute eval [.inl 0,.inr 0] (fun _ => .inr 12) | return false
  return c.circuit.calls.map (·.tag) == [7] && c.circuit.size == 2 &&
    List.ofFn (Fin.val ∘ c.circuit.output) == [1,1]

-- A value law for an unannotated call works unchanged under nested placement tags.
example {x y : One.Pos → Bool ⊕ Nat} (p : Program Op One One)
    (h : p.run eval (fun _ => false) x = y) :
    (shared (.annotate 3 (.annotate 7 p))).run eval (fun _ => false) x = Sum.elim y y := by
  unfold shared
  refine Program.run_call h ?_
  rw [Program.run_ret]
  simp only [Program.inputs_pair, Program.inputs_right, Program.inputs_id, Sum.elim_inr]

-- Report the original parameter, the current item and the previous state.
def report : Program Op (sum One Pair) (sum One (sum Pair One)) :=
  program (param, state, x) do
    let next ← increment state
    return (next, (param, x), state)

#guard Id.run do
  let some p := readBack (report.scanWith 2) | return false
  let ports := List.ofFn (batch 2 One (sum Pair One)).order.name
  let some d := p.unroll ports [] | return false
  let some c := p.execute eval ports
    (Sum.elim (fun _ => .inr 10) (Sum.elim (fun _ => .inr 20) (fun (i,_) => .inr (30+i.val)))) | return false
  return List.ofFn (Fin.val ∘ d.output) == [5,0,2,1,0,3,4] &&
    List.ofFn (c.trace ∘ c.circuit.output) == [22,10,30,20,10,31,21].map Sum.inr &&
    d.calls == c.circuit.calls && d.calls.map (·.tag) == [7,7]

#guard Id.run do
  let some p := readBack (report.scanWith 0) | return false
  let some d := p.unroll [.inl 0] [] | return false
  return d.calls.isEmpty && List.ofFn (Fin.val ∘ d.output) == [1]

-- The step transposes two wires. There is no carry.
def swap : Program Op (.sum Zero Pair) (.sum Zero Pair) :=
  program (state, a, b) do return (state, b, a)

#guard Id.run do
  let some p := readBack (Program.scan 2 swap) | return false
  let some d := p.unroll (List.ofFn (batch 2 Zero Pair).order.name) [] | return false
  return List.ofFn (Fin.val ∘ d.output) == [1,0,3,2]

abbrev Cache := prod (axis 256) (prod (axis 80) (axis 131072))
def shift : Program BitOp Cache Cache := .annotate 4 (.ret (.rotate 255 _))

def nested : Nat → Program BitOp Cache Cache
  | 0 => shift
  | n+1 =>
    let child := nested n
    .branch (0,0,0) child child

#guard shift.serialize.size == 42
#guard (nested 64).serialize.size == 242

#guard Id.run do
  let some p := readBack shift | return false
  let some d := p.unroll [] [] | return false
  let [c] := d.calls | return false
  let w := 80 * 131072
  return c.inputs.count == 256*w && c.outputs.count == 256*w &&
    c.outputs.get? 0 == some w && c.outputs.get? (255*w-1) == some (256*w-1) &&
    c.outputs.get? (255*w) == some 0 && c.outputs.get? (256*w-1) == some (w-1)

def deep (b : Bool) : Bool := Id.run do
  let some p := readBack (nested 64) | return false
  let some d := p.unroll [(255,0,0)] (List.replicate 64 b) | return false
  let some c := p.execute BitOp.eval [(255,0,0)] (fun _ => b) | return false
  let [call] := d.calls | return false
  return p.definitions == 66 && d.tests.length == 64 && c.circuit.calls.map (·.path) == d.calls.map (·.path) &&
    call.path == List.replicate 64 (if b then 0 else 1) && List.ofFn (Fin.val ∘ d.output) == [0]

#guard deep true && deep false

-- Test every prefix of the versioned fixture, including the empty file.
#guard Id.run do
  let b := (advance 3).serialize
  let load := Program.deserialize (Op := Op) (I := batch 3 One One) (O := batch 3 One Zero)
  return (List.range b.size).all (fun n => (load (b.extract 0 n)).isNone) &&
    (load (b.push 0)).isNone && (load (b.set! (b.size-1) 128)).isNone &&
    (load (b.set! 0 233)).isNone

-- The interface, operation family and every entry in the table are checked.
#guard (Program.deserialize identity.serialize : Option (Program BitOp One One)).isNone
#guard (Program.deserialize shift.serialize :
  Option (Program BitOp (axis (256*80*131072)) Cache)).isNone
#guard (Program.deserialize (Program.ret (Op := Op) (.id Pair)).serialize :
  Option (Program Op (axis 2) Pair)).isNone

#guard
  let bad : List (Array Program.Internal.Row) := [
    #[], #[.prim 1 7], #[.prim 2 0], #[.annotate 1 0], #[.scan 2 1,.ret One One [.run 0 1 1]],
    #[.ret One One [.run 0 0 1]], #[.ret One One [.run 0 2 0]], #[.ret One One [.run 1 1 0]],
    #[.prim 1 0,.ret Pair One [.run 0 1 1],.let 0 [] 1],
    #[.ret One One [.run 0 1 1],.branch 1 0 0],
    #[.ret One Pair [.run 0 2 0],.ret One (axis 2) [.run 0 2 0],.branch 0 0 1,.ret One One [.run 0 1 1]],
    #[.ret Pair (.sum (axis 2) Zero) [.run 0 2 1],.scan 3 0,.ret One One [.run 0 1 1]] ]
  bad.all fun ds => (Program.fromRows (Op := Op) (I := One) (O := One) ds).isNone

-- A zero stride broadcasts. The preceding strided slice selects the odd inputs.
#guard Id.run do
  let w : Wiring (axis 6) (axis 5) := ⟨[.run 1 3 2,.run 0 2 0],by decide,by decide⟩
  let some p := readBack (Program.annotate 0 (Program.ret (Op := Op) w)) | return false
  let some d := p.unroll [] [] | return false
  let [c] := d.calls | return false
  return c.outputs.toList == [1,3,5,0,0]

-- Two heads stored separately, read together at each cache position.
def scores (n : Nat) : Program BitOp (prod (axis 2) (axis n)) (prod (axis n) (axis 2)) :=
  .ret (.transpose _ _)

#guard Id.run do
  let some p := readBack (scores 131072) | return false
  let ports := [(0,0),(0,1),(131071,0),(131071,1),(0,0)]
  let some d := p.unroll ports [] | return false
  let some c := p.execute BitOp.eval ports (fun (h,i) => (h == 1) != (i == 0)) | return false
  return p.serialize.size == 22 && d.size == 262144 && d.tests.isEmpty && d.calls.isEmpty &&
    List.ofFn (Fin.val ∘ d.output) == [0,131072,131071,262143,0] &&
    List.ofFn (c.trace ∘ c.circuit.output) == [true,false,false,true,true]

#guard (readBack (scores 0)).isSome && (readBack (scores 1)).isSome
#guard (scores (10^12)).serialize.size == 44 && (readBack (scores (10^12))).isSome

-- A non-unit row stride, a repeated row and a plain run in one wire list.
#guard Id.run do
  let w : Wiring (axis 9) (axis 9) :=
    ⟨[⟨1,2,2,2,5⟩,⟨2,2,1,2,0⟩,.run 0 1 1], by decide, by decide⟩
  let some p := readBack (Program.ret (Op := Op) w) | return false
  let some d := p.unroll (List.ofFn id) [] | return false
  return List.ofFn (Fin.val ∘ d.output) == [1,3,6,8,2,3,2,3,0]

-- An empty dimension is represented by no slices. Reject zero-sized rows,
-- mismatched areas and a last source outside the input.
#guard (Wiring.read One Zero [⟨0,1,1,0,0⟩]).isNone
#guard (Wiring.read One Zero [⟨0,0,1,3,0⟩]).isNone
#guard (Wiring.read Pair Pair [⟨0,2,1,2,0⟩]).isNone
#guard (Wiring.read (axis 8) (axis 4) [⟨1,2,2,2,5⟩]).isNone

def invert : Program BoolGate One One :=
  .annotate 7 (.prim .not)

def scanStep : Program BoolGate Pair Pair :=
  program (x, y) do
    let z ← invert x
    return (z, y)

-- Inspect a large scan by its final call without executing the scan.
#guard Id.run do
  let n := 10^12
  let some p := readBack (Program.scan n scanStep) | return false
  let .ok index := p.buildIndex | return false
  let some last := index.calls.get? (n-1) | return false
  return index.gates.count == n && index.calls.count == n && last.tag == 7 &&
    last.start == n-1 && last.stop == n && last.path[0]? == some (n-1)

#guard Id.run do
  let some p := readBack (Program.scan 3 scanStep) | return false
  let some c := p.execute BoolGate.eval (List.ofFn (batch 3 One One).order.name)
    (Sum.elim (fun _ => true) (fun (i,_) => i.val == 1)) | return false
  let .ok tags := p.calls 7 | return false
  return List.ofFn (c.trace ∘ c.circuit.output) == [false,false,true,false] &&
    tags.toList.map (·.path) == c.circuit.calls.map (·.path) &&
    (c.circuit.calls.map (·.path)).eraseDups.length == 3

#guard Id.run do
  let some p := readBack (nested 64) | return false
  let .error .branch := p.buildIndex | return false
  let bits := true :: List.replicate 63 false
  let some d := p.unroll [] bits | return false
  return (Verity.Program.Unroll.assign d.tests bits).isNone &&
    (p.unroll [] (List.replicate 63 false)).isNone &&
    (p.unroll [] (List.replicate 65 false)).isNone

-- Numeric tags get their placement meaning at projection. An unrelated
-- name can be ignored without deleting the inner placement.
#guard Id.run do
  let some p := readBack (Program.annotate 8 invert) | return false
  let src := fun _ : Fin 1 => false
  let dst := fun _ : Fin 1 => true
  return (p.project? (fun t => if t == 7 then some true else none) src dst).isSome &&
    (p.project? (fun t => some (t == 7)) src dst).isNone &&
    (p.project? (fun _ => none) src dst).isNone

-- The operation family can change during expansion. Each use still
-- executes, while the rule and every stored definition remain shared.
def invertNext : ∀ {n}, Op n → Program BoolGate (axis n) One
  | _, .next => invert

#guard Id.run do
  let some p := readBack ((advance 3).expand invertNext) | return false
  let some c := p.execute BoolGate.eval [.inl 0] (Sum.elim (fun _ => true)
    fun (i,_) => i.val == 1) | return false
  return c.decisionBits? == some [false,true,false] &&
    List.ofFn (c.trace ∘ c.circuit.output) == [false] && c.circuit.size == 5

def doubled : Nat → Program Op One One
  | 0 => increment
  | n+1 =>
    let p := doubled n
    p ≫ p

-- Many gates, no deep source expressions. Keep duplicate outputs and call order.
#guard Id.run do
  let some p := readBack (doubled 12) | return false
  let some c := p.execute eval [0,0] (fun _ => .inr 11) | return false
  let some d := p.unroll [0,0] [] | return false
  return d.size == 4097 && c.circuit.size == d.size &&
    List.ofFn (Fin.val ∘ d.output) == [4096,4096] &&
    List.ofFn (c.trace ∘ c.circuit.output) == [.inr 4107,.inr 4107] &&
    d.calls.length == 4096 && d.calls == c.circuit.calls

-- An exponentially large static graph. The final call has its own
-- path, and the definition for the gate is stored just once.
#guard Id.run do
  let some p := readBack ((doubled 40).expand invertNext) | return false
  let .ok l := p.buildIndex | return false
  let some last := l.calls.get? (l.calls.count-1) | return false
  let some first := l.calls.get? 0 | return false
  return p.definitions < 100 && l.gates.count == 2^40 && l.calls.count == 2^41 &&
    first.path != last.path && last.start == 2^40-1 && last.stop == 2^40

-- A constant, a unary gate and two binary gates. All four applications
-- survive serialization. External reads retain duplicates and port order.
def mixed : Program BoolGate Pair One :=
  .annotate 11 <| .let (.prim (.const true)) (.ofFn Fin.elim0) <|
    program ((x,y),one) do
      let z ← invert x
      let a ← Program.binary BoolGate.and (z,y)
      let b ← Program.binary BoolGate.xor (a,one)
      return b

#guard Id.run do
  let some p := readBack mixed | return false
  let .ok l := p.buildIndex | return false
  let ops := l.gates.toList.map fun g => (g.arity, GateCodec.encode g.op)
  unless ops == [(0,1),(1,2),(2,3),(2,4)] && l.reads? 0 == some [.inl (.inl 0),.inl (.inr 0)] do
    return false
  let some d := p.unroll [0] [] | return false
  for a in [false,true] do
    for b in [false,true] do
      let some c := p.execute BoolGate.eval [0] (Sum.elim (fun _ => a) (fun _ => b)) | return false
      unless d.computedGates.length == 4 && d.unitWork == 4 && d.calls == c.circuit.calls &&
          List.ofFn (c.trace ∘ c.circuit.output) == [!(!a && b)] do return false
  return true

#guard (GateCodec.decode (Op := BoolGate) 3 3).isNone
#guard (GateCodec.decode (Op := BoolGate) 0 2).isNone
#guard (GateCodec.decode (Op := BoolGate) 2 1).isNone

-- Reuse a wire explicitly. Sharing a serialized definition alone never
-- turns two applications into one.
#guard Id.run do
  let zero : Program BoolGate Zero One := .prim (.const false)
  let once : Program BoolGate Zero Pair := program x do
    let a ← zero x
    return (a, a)
  let twice : Program BoolGate Zero Pair := program x do
    let a ← zero x
    let b ← zero x
    return (a, b)
  for (p,n) in [(once,1),(twice,2)] do
    let some q := readBack p | return false
    let .ok l := q.buildIndex | return false
    let some d := q.unroll [.inl 0,.inr 0] [] | return false
    unless l.gates.count == n && d.computedGates.length == n && d.unitWork == n &&
        List.ofFn (Fin.val ∘ d.output) == [0,n-1] do return false
  return true

-- A gate can be used twice and its result returned twice. Each belongs
-- to the minimal boundary once, even in a part containing an input.
#guard Id.run do
  let twice : Program BoolGate One Pair := program x do
    let y ← Program.binary BoolGate.and (x,x)
    return (y,y)
  let some p := readBack twice | return false
  let some d := p.unroll [.inl 0,.inr 0] [] | return false
  let [g] := d.computedGates | return false
  let π := Verity.Partition.byKey (fun _ : d.Gate => ())
  letI : DecidableRel π.r := fun _ _ => .isTrue rfl
  let s := d.part π g
  return d.unitWork == 1 && (d.sources g).length == 2 &&
    List.ofFn (Fin.val ∘ d.output) == [1,1] &&
    s.gates.map Fin.val == [1] && s.inputs.map Fin.val == [0] && s.outputs.map Fin.val == [1]

-- Both arms share one serialized definition. Only the input gate belongs
-- to the common prefix, even though the two results share an index.
#guard Id.run do
  let some p := readBack (Program.branch 0 invert invert) | return false
  let some ⟨a,left⟩ := p.gateNames [0] [false] | return false
  let some ⟨b,right⟩ := p.gateNames [0] [true] | return false
  return (List.finRange a.size).map left == [([],0),([false],1)] &&
    (List.finRange b.size).map right == [([],0),([true],1)]

-- Twelve records per row. Every bit, including the flag, stays with its record.
abbrev Fields := sum One (axis 32)
def records : Program BoolGate (prod (prod (axis 2) (axis 12)) Fields)
    (prod (prod (axis 12) (axis 2)) Fields) :=
  Program.bundles (.transpose _ _) Fields

#guard Id.run do
  let some p := readBack records | return false
  let .ok l := p.buildIndex | return false
  let ports := List.ofFn (prod (prod (axis 12) (axis 2)) Fields).order.name
  let some d := p.unroll ports [] | return false
  let source := fun ((i,j),b) => ((j,i),b)
  let order := (prod (prod (axis 2) (axis 12)) Fields).order
  return l.gates.count == 0 && d.tests.isEmpty &&
    (ports.all fun o => l.output o == .inl (source o)) &&
    List.ofFn (Fin.val ∘ d.output) == ports.map (fun o => (order.index (source o)).val)

-- Resolve call boundaries as well as final outputs. Expanding either the
-- iterations or the 2,684,354,560-bit carry would make this check infeasible.
def rotateStep : Program BoolGate (sum Cache Zero) (sum Cache Zero) :=
  .annotate 6 (.ret (((Wiring.rotate 255 _).left Zero).append (.right Cache (.id Zero))))

#guard Id.run do
  let n := 10^12 + 37
  let some p := readBack (Program.scan n rotateStep) | return false
  let .ok l := p.buildIndex | return false
  let some c := l.calls.get? (n-1) | return false
  let i := Cache.width-1
  let .inl (.inl out) := l.output (.inl (255,79,131071)) | return false
  let some (.inl (.inl before)) := c.inputs.get? i | return false
  let some (.inl (.inl after)) := c.outputs.get? i | return false
  return l.calls.count == n && l.gates.count == 0 && before == (35,79,131071) &&
    out == (36,79,131071) && after == out

-- A non-injective carry map goes through the bounded table of powers.
def shuffle : Program BoolGate (sum (axis 4) One) (sum (axis 4) One) :=
  .ret (.ofFn (Sum.map (fun i => #v[1,2,0,1][i]) id))

#guard Id.run do
  let n := 10^12
  let some p := readBack (Program.scan n shuffle) | return false
  let .ok l := p.buildIndex | return false
  let .inl (.inl a) := l.output (.inl 3) | return false
  let .inl (.inr (i,_)) := l.output (.inr (999,0)) | return false
  return a.val == 1 && i.val == 999

end Verity.Circuit.Example
