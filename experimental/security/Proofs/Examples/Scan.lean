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
  return (C.inputBits, C.circuit.tests.map Fin.val, C.decisions,
    C.circuit.computedGates.length, List.ofFn (Fin.val ∘ C.circuit.output), C.circuit.unitWork)

#guard selected selectConstant [false] == some ([false,true,false],[2],[false],0,[0],2)
#guard selected selectConstant [true] == some ([false,true,true],[2],[true],0,[1],2)

-- The NAND decides whether to read and test a second input.
-- The three possible decision sequences are 0, 10 and 11.
private def nested : Description :=
  ⟨[(2,.result [0]),(2,.result [1]),(2,.input (.cond 2 0 1 [0,1] (.result [3])))],
    .input (.nand 2 2 (.cond 3 0 2 [0,1] (.output 4 exitCode)))⟩

#guard selected nested [true] == some ([false,true,true],[3],[false],1,[0],3)
#guard [false,true].all fun b =>
  selected nested [false,b] == some ([false,true,false,b],[3,4],[true,b],1,[b.toNat],4)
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
    c.circuit.outputCount == 8 && c.circuit.unitWork == 16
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

#guard selected sameOutput [true,false] == some ([false,true,true,false],[4],[true],2,[5],4)
#guard Id.run do
  let some ⟨d,f⟩ := sameOutput.unroll [false] | return false
  let τ := d.evaluate BitOp.eval fun i => i.val == 1 || i.val == 2
  return d.unitWork == 3 && List.ofFn (τ ∘ d.output) == [false] && d.decisions τ == [true] && d.tests.map f == [some false]

-- One tested wire cannot consistently take two different values.
#guard Id.run do
  let p := selectBits true 2
  let some ⟨d,f⟩ := p.unroll [true,true] | return false
  return (p.unroll [true,false]).isNone && (p.unroll [false,true]).isNone &&
    d.tests.map Fin.val == [2,2] && d.tests.map f == [some true,some true] &&
    ((List.finRange d.size).filterMap f) == [true]

-- Both arms forward their first argument. Only one arm enters the
-- inner region. Its three inputs include an alias and an unused wire.
private def tagged : Description :=
  ⟨[(3,.result [0,0]), (2,.annotate 7 0 [0,0,1] (.result [2])),
    (2,.result [0]), (2,.cond 0 1 0 [0,1] (.result [2]))],
    .input (.annotate 7 0 [2,1] (.output 3 exitCode))⟩

#guard Id.run do
  let outer : Call := ⟨7,[0],3,3,[2,1],[2]⟩
  let inner : Call := ⟨7,[0,0,0,0],3,3,[2,2,1],[2,2]⟩
  let some ⟨c,f⟩ := tagged.unroll [true] | return false
  let some ⟨d,_⟩ := tagged.unroll [false] | return false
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
    c.unitWork == 2 && d.unitWork == 2

-- Identical arms refer to the same definition. Their occurrences must
-- remain distinct, and neither choice changes the subsequent path.
#guard Id.run do
  let p : Description := ⟨[(1,.result [0]), (1,.annotate 5 0 [0] (.result [1]))],
    .input (.cond 2 0 0 [2] (.annotate 5 1 [3] exitCode))⟩
  let some ⟨d,_⟩ := p.unroll [true] | return false
  let some ⟨e,_⟩ := p.unroll [false] | return false
  return d.calls.map Call.path == [[0,0,0],[1]] && e.calls.map Call.path == [[0,1,0],[1]]

-- All three calls share a tag. The carry names the prior result.
private def steps (n : Nat) : Description :=
  ⟨[(1,invert),(1,.annotate 3 0 [0] (.result [1]))],
    .input (.scan n 0 [2] 0 (.output 3 exitCode))⟩

#guard Id.run do
  let some ⟨d,f⟩ := (steps 3).unroll [] | return false
  let some ⟨z,_⟩ := (steps 0).unroll [] | return false
  return z.calls.isEmpty && d.calls == (List.range 3).map (fun i =>
    ⟨3,[0,i,0],i+3,i+4,[i+2],[i+3]⟩) && ((List.finRange d.size).filterMap f).isEmpty

-- Circuits without tests retain their encoding. Repeated tests round trip.
#guard Id.run do
  let op : ∀ k, Nat → Option (BitOp k)
    | 2, 0 => some .nand
    | _, _ => none
  let tag : ∀ {k}, BitOp k → Nat := fun _ => 0
  let decode := CircuitDescription.decode op tag
  let some ⟨d,_⟩ := sameOutput.unroll [true] | return false
  let repeated := { d with tests := d.tests ++ d.tests }
  let .ok t := decode (repeated.encode tag) | return false
  let .ok plain := decode "[1,[null],[0],null]" | return false
  return t.tests.map Fin.val == [4,4] && t.unitWork == 5 &&
    plain.tests.isEmpty && plain.encode tag == "[1,[null],[0],null]" &&
    (decode "[2,[null],[0],null,[1]]").toOption.isNone &&
    (decode "[2,[null],[0],null,[]]").toOption.isNone

private def checkStreams (n : Nat) (w : Bool) (xs : Word) : Bool :=
  let y := xs.map fun x => !(w && x)
  let programs := [looped n, explicitCalls n, array n]
  programs.all fun p => observed p (w :: xs) == some (y,2*n)

#guard [true,false].all fun x => observed once [x] == some ([x],3) &&
  observed twice [x] == some ([x],4)
#guard (List.range 6).all fun n => (words n).all fun xs =>
  (checkStreams n true xs && checkStreams n false xs) &&
  observed (parity n) xs == some ([xs.count true % 2 == 1], n + xs.count true + 1)
#guard (words 5).all fun x => observed (doubled 2) x == observed (looped 4) x
#guard (words 7).all fun x =>
  selected (chooseMany 3) x == some (false :: true :: x, [2], [x.head!], 0,
    (if x.head! then [3,4,5] else [6,7,8]), 4)
#guard (words 7).all fun x =>
  let want := if x.head! then (x.drop 1).take 3 else x.drop 4
  observed (chooseMany 3) x == some (want,4) && observed (muxMany 3) x == some (want,13)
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
#guard observed (looped 64) (List.replicate 65 true) == some (List.replicate 64 false,128)

-- Each scan iteration must transmit before it can read the next item.
private def interactive (es : List Event) : Option (Word × Nat) := do
  let some p := (looped 2).link | none
  let h ← execute BitOp.eval true p (fun i => (.constant,i == 1)) es
  return (h.2.sent,h.2.work)

#guard
  let bit := Event.deliver .external
  interactive [bit true,bit false,.transmit,bit true,.transmit] == some ([true,false],4) &&
  interactive [bit true,bit false,bit true,.transmit,.transmit] == none &&
  interactive [bit true,bit false,.transmit] == none &&
  interactive [bit true,bit false,.transmit,.deliver .challenge true,.transmit] == none

end Verity.Program.Example
