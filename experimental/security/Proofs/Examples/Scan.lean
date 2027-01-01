module

public import security.Proofs.Unroll
meta import security.Proofs.Unroll
meta import verity.circuits.Codec

/-! Compare the binary interpreter's outputs and work with the circuit
    and branch decisions recorded by the same graph executor. -/

@[expose] public section
set_option backward.privateInPublic true
set_option backward.privateInPublic.warn false
set_option autoImplicit false
namespace Verity.Program.Example
open Description (encode)

def exitCode := Body.result []

def applyOnce (f : Nat) (xs : List Nat) (k : Body) := Body.scan 1 f xs 0 k

def observed (p : Description) (x : Word) : Option (Word × Nat) :=
  (U (encode p) x).map fun t => (t.2.sent, t.2.work)

def invert := Body.nand 0 0 (.result [1])

-- Two uses of one result versus two evaluations of the same definition.
def once : Description :=
  ⟨[(1,invert)], .input (applyOnce 0 [2] (.nand 3 3 (.output 4 exitCode)))⟩

def twice : Description :=
  ⟨[(1,invert)], .input (applyOnce 0 [2] (applyOnce 0 [2] (.nand 3 4 (.output 5 exitCode))))⟩

-- All three stream programs retain the same weight bit, read one
-- item per iteration, then output NAND(weight, item).
def item := Body.input (.nand 0 1 (.output 2 (.result [0])))

def looped (n : Nat) : Description :=
  ⟨[(1,item)], .input (.scan n 0 [2] 0 exitCode)⟩

def explicitCalls (n : Nat) : Description :=
  ⟨[(1,item)], .input (Nat.repeat (applyOnce 0 [2]) n exitCode)⟩

-- At depth d the most recent definition runs item 2^d times.
def doubled (d : Nat) : Description :=
  let two := applyOnce 0 [0] (applyOnce 0 [1] (.result [2]))
  ⟨(1,item) :: List.replicate d (1,two), .input (applyOnce 0 [2] exitCode)⟩

-- Three scans. Collect consecutive inputs. Keep one weight as carry
-- and return the entire array. Finally emit the array using empty carry.
def array (n : Nat) : Description :=
  ⟨[(0, .input (.result [0])), (2, .nand 0 1 (.result [0,2])), (1, .output 0 exitCode)],
   .input (.scan n 2 [] 0 (.scan n 1 [2] 3 (.scan n 0 [] (4+n) exitCode)))⟩

-- One bit of state. Each input bit decides whether to invert it.
def parity (n : Nat) : Description :=
  ⟨[(1, invert), (1, .result [0]), (1, .input (.cond 1 1 0 [0] (.result [2])))],
   .scan n 0 [0] 0 (.output 2 exitCode)⟩

-- The same predicate selects n wires at once. The conditional chooses
-- one wiring. The fixed circuit performs a separate mux per bit.
def chooseMany (n : Nat) : Description :=
  ⟨[(0, .input (.result [0])), (2*n, .result (List.range n)),
    (2*n, .result (List.range' n n)), (1, .output 0 exitCode)],
   .input (.scan (2*n) 3 [] 0
     (.cond 2 2 1 (List.range' 3 (2*n)) (.scan n 0 [] (3+2*n) exitCode)))⟩

-- if b then 1 else 0. The branch returns an existing wire.
private def selectConstant : Description :=
  ⟨[(2,.result [0]),(2,.result [1])],
    .input (.cond 2 0 1 [0,1] (.output 3 exitCode))⟩

private def selected (F : Description) (x : Word) := do
  let C ← F.execute x
  return (C.inputs, C.circuit.tests.map Fin.val, C.decisions,
    C.circuit.computedGates.length, List.ofFn (Fin.val ∘ C.circuit.output), C.circuit.unitWork)

#guard selected selectConstant [false] == some ([false,true,false],[2],[false],0,[0],1)
#guard selected selectConstant [true] == some ([false,true,true],[2],[true],0,[1],1)

-- The NAND decides whether to read and test a second input.
-- The three possible decision sequences are 0, 10 and 11.
private def nested : Description :=
  ⟨[(2,.result [0]),(2,.result [1]),(2,.input (.cond 2 0 1 [0,1] (.result [3])))],
    .input (.nand 2 2 (.cond 3 0 2 [0,1] (.output 4 exitCode)))⟩

#guard selected nested [true] == some ([false,true,true],[3],[false],1,[0],2)
#guard [false,true].all fun b =>
  selected nested [false,b] == some ([false,true,false,b],[3,4],[true,b],1,[b.toNat],3)
#guard (nested.execute [false]).isNone && (nested.execute [true,false]).isNone

-- Share the inverted selector across all three-NAND muxes.
def muxMany (n : Nat) : Description :=
  let base := 3+2*n
  let emit := (List.range n).foldr (fun i k => Body.output (base+3+3*i) k) exitCode
  let ops := (List.range n).foldr (fun i k =>
    let j := base+1+3*i
    Body.nand 2 (3+i) (.nand base (3+n+i) (.nand j (j+1) k))) emit
  ⟨[(0, .input (.result [0]))], .input (.scan (2*n) 0 [] 0 (.nand 2 2 ops))⟩

private def words : Nat → List Word
  | 0 => [[]]
  | n+1 => (words n).flatMap fun x => [true :: x,false :: x]

-- Changing just the source of a test changes the possible wirings.
private def selectBits (shared : Bool) (n : Nat) : Description :=
  let test := if shared then 0 else 3
  let step := Body.input (.cond test 0 1 [1,2] (.output 4 (.result [0,1,2])))
  ⟨[(2, .result [0]), (2, .result [1]), (3, step)],
   .input (.scan n 0 [2,0,1] 0 (.result []))⟩

private def circuits (shared : Bool) :=
  let runs := (words 9).filterMap (selectBits shared 8).execute
  let signatures := runs.map fun c =>
    (c.circuit.tests.map Fin.val, List.ofFn (Fin.val ∘ c.circuit.output))
  let ok := runs.all fun c => c.circuit.size == 11 &&
    c.circuit.computedGates.isEmpty && c.circuit.tests.length == 8 &&
    c.circuit.outputCount == 8 && c.circuit.unitWork == 8
  (runs.length, ok, signatures.eraseDups.length)

#guard circuits true == (512, true, 2)
#guard circuits false == (512, true, 256)
#guard (nested.unroll []).isNone && (nested.unroll [true]).isNone &&
  (nested.unroll [false,true]).isNone && (nested.unroll [true,false]).isSome
#guard ((looped 0).unroll []).isSome && ((looped 0).unroll [false]).isNone
#guard (Description.unroll ⟨[],.output 2 exitCode⟩ []).isNone

-- Both branches return zero on [true,false]. Only one computes the second NAND.
private def sameOutput : Description :=
  ⟨[(2,.result [1]), (2,.nand 0 0 (.result [2]))],
   .input (.input (.nand 2 3 (.cond 4 0 1 [2,3] (.output 5 exitCode))))⟩

#guard selected sameOutput [true,false] == some ([false,true,true,false],[4],[true],2,[5],3)
#guard Id.run do
  let some d := sameOutput.unroll [false] | return false
  let some f := Unroll.assign d.tests [false] | return false
  let τ := d.evaluate BitOp.eval fun i => i.val == 1 || i.val == 2
  return d.unitWork == 2 && List.ofFn (τ ∘ d.output) == [false] && d.decisions τ == [true] && d.tests.map f == [some false]

-- One tested wire cannot consistently take two different values.
#guard Id.run do
  let p := selectBits true 2
  let some d := p.unroll [true,true] | return false
  let some f := Unroll.assign d.tests [true,true] | return false
  let some a := p.unroll [true,false] | return false
  let some b := p.unroll [false,true] | return false
  return (Unroll.assign a.tests [true,false]).isNone && (Unroll.assign b.tests [false,true]).isNone &&
    d.tests.map Fin.val == [2,2] && d.tests.map f == [some true,some true] &&
    ((List.finRange d.size).filterMap f) == [true]

namespace Routing
variable {n i o : Nat}

-- The call may forward, repeat, permute or ignore any of its inputs.
def graph (args : Fin i → Fin n) (out : Fin o → Fin i) : Program BitOp n :=
  let p : Dataflow.Program (Instruction BitOp GatesOnly) String (Fin i) (Fin o) :=
    .annotate "route" (.ret out)
  .let (recordAnnotations (fun _ => 1) p) args (.ret Fin.elim0)

def expected (args : Fin i → Fin n) (out : Fin o → Fin i) : Call :=
  ⟨1, [], n, n, ⟨i, Fin.val ∘ args⟩, ⟨o, Fin.val ∘ args ∘ out⟩⟩

theorem unrolled (args : Fin i → Fin n) (out : Fin o → Fin i) :
    ((graph args out).unroll []).map (fun d => d.calls) = some [expected args out] := by
  rfl

theorem executed (args : Fin i → Fin n) (out : Fin o → Fin i) (x : Fin n → Bool) :
    ((graph args out).execute BitOp.eval x).map (fun d => d.circuit.calls) =
      some [expected args out] := by
  rfl

-- Check two distant positions and the bound. Comparing entire calls
-- would ask for every wire, defeating the purpose of this test.
private def wide (n : Nat) : Bool := Id.run do
  let p := graph (id : Fin n → Fin n) id
  let some d := p.unroll [] | return false
  let some v := p.execute BitOp.eval (fun i => i.val == 0) | return false
  let [a] := d.calls | return false
  let [b] := v.circuit.calls | return false
  for c in [a,b] do
    if c.start != n || c.stop != n then return false
    for f in [c.inputs,c.outputs] do
      if f.count != n || (f.get? n).isSome then return false
      if n > 0 && (f.get? 0 != some 0 || f.get? (n-1) != some (n-1)) then return false
  return true

#guard wide 0
#guard wide (256 * 80 * 131072)
end Routing

-- Both arms forward their first argument. Only one arm enters the
-- inner region. Its three inputs include an alias and an unused wire.
private def tagged : Description :=
  ⟨[(3,.result [0,0]), (2,.annotate 7 0 [0,0,1] (.result [2])),
    (2,.result [0]), (2,.cond 0 1 0 [0,1] (.result [2]))],
    .input (.annotate 7 0 [2,1] (.output 3 exitCode))⟩

#guard Id.run do
  let outer : Call := ⟨7,[0],3,3,.ofArray #[2,1],.ofArray #[2]⟩
  let inner : Call := ⟨7,[0,0,0,0],3,3,.ofArray #[2,2,1],.ofArray #[2,2]⟩
  let some c := tagged.unroll [true] | return false
  let some f := Unroll.assign c.tests [true] | return false
  let some d := tagged.unroll [false] | return false
  let some ran := tagged.execute [true] | return false
  let some raw := U tagged.encode [true] | return false
  let op : ∀ k, Nat → Option (BitOp k)
    | 2, 0 => some .nand
    | _, _ => none
  let code : ∀ {k}, BitOp k → Nat := fun _ => 0
  let .ok restored := CircuitDescription.decode op code (c.encode code) | return false
  return c.calls == [outer,inner] && d.calls == [outer] && ran.circuit.calls == c.calls &&
    raw.2.circuit.calls == c.calls && restored.calls == c.calls &&
    (List.finRange c.size).map f == [none,none,some true] &&
    c.unitWork == 1 && d.unitWork == 1

-- Identical arms refer to the same definition. Their occurrences must
-- remain distinct, and neither choice changes the subsequent path.
#guard Id.run do
  let p : Description := ⟨[(1,.result [0]), (1,.annotate 5 0 [0] (.result [1]))],
    .input (.cond 2 0 0 [2] (.annotate 5 1 [3] exitCode))⟩
  let some d := p.unroll [true] | return false
  let some e := p.unroll [false] | return false
  return d.calls.map Call.path == [[0,0,0],[1]] && e.calls.map Call.path == [[0,1,0],[1]]

-- All three calls share a tag. The carry names the prior result.
private def steps (n : Nat) : Description :=
  ⟨[(1,invert),(1,.annotate 3 0 [0] (.result [1]))],
    .input (.scan n 0 [2] 0 (.output 3 exitCode))⟩

#guard Id.run do
  let some d := (steps 3).unroll [] | return false
  let some f := Unroll.assign d.tests [] | return false
  let some z := (steps 0).unroll [] | return false
  return z.calls.isEmpty && d.calls == (List.range 3).map (fun i =>
    ⟨3,[0,i,0],i+3,i+4,.one (i+2),.one (i+3)⟩) && ((List.finRange d.size).filterMap f).isEmpty

-- Circuits without tests retain their encoding. Repeated tests round trip.
#guard Id.run do
  let op : ∀ k, Nat → Option (BitOp k)
    | 2, 0 => some .nand
    | _, _ => none
  let tag : ∀ {k}, BitOp k → Nat := fun _ => 0
  let decode := CircuitDescription.decode op tag
  let some d := sameOutput.unroll [true] | return false
  let repeated := { d with tests := d.tests ++ d.tests }
  let .ok t := decode (repeated.encode tag) | return false
  let .ok plain := decode "[1,[null],[0],null]" | return false
  return t.tests.map Fin.val == [4,4] && t.unitWork == 4 &&
    plain.tests.isEmpty && plain.encode tag == "[1,[null],[0],null]" &&
    (decode "[2,[null],[0],null,[1]]").toOption.isNone &&
    (decode "[2,[null],[0],null,[]]").toOption.isNone

private def checkStreams (n : Nat) (w : Bool) (xs : Word) : Bool :=
  let y := xs.map fun x => !(w && x)
  let programs := [looped n, explicitCalls n, array n]
  programs.all fun p => observed p (w :: xs) == some (y,n)

#guard [true,false].all fun x => observed once [x] == some ([x],2) &&
  observed twice [x] == some ([x],3)
#guard (List.range 6).all fun n => (words n).all fun xs =>
  (checkStreams n true xs && checkStreams n false xs) &&
  observed (parity n) xs == some ([xs.count true % 2 == 1], n + xs.count true)
#guard (words 5).all fun x => observed (doubled 2) x == observed (looped 4) x
#guard (words 7).all fun x =>
  selected (chooseMany 3) x == some (false :: true :: x, [2], [x.head!], 0,
    (if x.head! then [3,4,5] else [6,7,8]), 1)
#guard (words 7).all fun x =>
  let want := if x.head! then (x.drop 1).take 3 else x.drop 4
  observed (chooseMany 3) x == some (want,1) && observed (muxMany 3) x == some (want,10)
#guard observed (looped 3) [true,false] == none
#guard observed (looped 0) [true,false] == none
#guard observed ⟨[], .output 2 exitCode⟩ [] == none
#guard observed ⟨[], applyOnce 0 [] exitCode⟩ [] == none
#guard observed ⟨[(0,applyOnce 0 [] exitCode)],exitCode⟩ [] == none
#guard observed ⟨[(1,.result [0])], .scan 3 0 [] 0 exitCode⟩ [] == none
#guard observed ⟨[(1,.result [0]), (1,exitCode)], .cond 1 0 1 [0] exitCode⟩ [] == none
#guard (U ((encode once) ++ [true]) [true]).isNone
#guard (U [false,false] []).isNone

-- Increasing the count changes only the encoded integer.
#guard (looped 64).encode.length < (explicitCalls 64).encode.length
#guard (doubled 6).encode.length < (explicitCalls 64).encode.length
#guard observed (looped 64) (List.replicate 65 true) == some (List.replicate 64 false,64)

-- Each scan iteration must transmit before it can read the next item.
private def interactive (es : List Event) : Option (Word × Nat) := do
  let some p := (looped 2).link | none
  let h ← executeEvents BitOp.eval true p (fun i => (.constant,i == 1)) es
  return (h.2.sent,h.2.work)

#guard
  let bit := Event.deliver .external
  interactive [bit true,bit false,.transmit,bit true,.transmit] == some ([true,false],2) &&
  interactive [bit true,bit false,bit true,.transmit,.transmit] == none &&
  interactive [bit true,bit false,.transmit] == none &&
  interactive [bit true,bit false,.transmit,.deliver .challenge true,.transmit] == none


namespace Values
open Verity.Dataflow.Program

-- A Boolean flag and data can share a graph. The kernel has no
-- implementation until execution supplies one.
private inductive Op : Nat → Type where
  | constant (b : Bool) : Op 0
  | kernel : Op 1
  | isEOS : Op 1

private def eval {α : Type} (kernel : α → α) (isEOS : α → Bool) :
    ∀ {n}, Op n → (Fin n → Bool ⊕ α) → Bool ⊕ α
  | _, .constant b, _ => .inl b
  | _, .kernel, x => Sum.map id kernel (x 0)
  | _, .isEOS, x => .inl (Sum.elim id isEOS (x 0))

-- Input 0 is the arrival flag. Input 1 is a vector. Write the flag
-- again in either arm, then branch on the new wire.
private def arrival : Program Op 2 :=
  let yes : Code Op (Fin 2) (Fin 2) :=
    .step (.gate (.constant true)) #v[] <|
    .step (.gate .kernel) #v[1] (.ret fun i => if i == 0 then 2 else 3)
  let no : Code Op (Fin 2) (Fin 2) :=
    .step (.gate (.constant false)) #v[] (.ret fun i => if i == 0 then 2 else 1)
  let again : Program Op 2 :=
    .branch 0 (.step (.gate .kernel) #v[1] (output 2 done)) (output 1 done)
  (Dataflow.Program.branch 0 yes no) ≫ again

#guard [false,true].all fun b => Id.run do
  let v : Vector UInt16 2 := #v[9,12]
  let x := fun i : Fin 2 => if i == 0 then Sum.inl b else Sum.inr v
  let some c := arrival.execute (eval (Vector.map (· + 1)) (fun _ => false)) x | return false
  let some d := arrival.unroll [b,b] | return false
  let some f := Unroll.assign d.tests [b,b] | return false
  let want := if b then v.map (· + 2) else v
  return c.decisionBits? == some [b,b] && d.tests.map Fin.val == [0,2] &&
    (List.finRange d.size).filterMap f == [b,b] &&
    List.ofFn (c.trace ∘ c.circuit.output) == [.inr want]

-- EOS is a separate gate. Only its result is tested. The same advice
-- applies to many tokens, including 2 and 3 in this toy example.
private def generate : Program Op 1 :=
  .step (.gate .kernel) #v[0] <|
  .step (.gate .isEOS) #v[1] <|
  .branch 2 (output 1 done) (.step (.gate .kernel) #v[1] (output 3 done))

#guard [0,1,2].all fun x : UInt16 => Id.run do
  let some c := generate.execute (eval (· + 1) (· == 1)) (fun _ => .inr x) | return false
  let some a := c.decisionBits? | return false
  let some d := generate.unroll a | return false
  let some f := Unroll.assign d.tests a | return false
  let stop := x == 0
  return a == [stop] && d.size == (if stop then 3 else 4) &&
    (List.finRange d.size).map f == [none,none,some stop] ++ (if stop then [] else [none]) &&
    List.ofFn (c.trace ∘ c.circuit.output) == [.inr (if stop then 1 else x + 2)]

-- A token, even one with numeric value 1, cannot serve as a flag.
#guard
  let p : Program Op 1 := .branch 0 done done
  (p.execute (eval id (· == (1 : UInt16))) (fun _ => .inr 1)).isNone

end Values

end Verity.Program.Example
