import verity.protocols.proof.SPOT
import verity.protocols.accounting.compute.PoUW
import verity.protocols.accounting.compute.Compute
import evidence.Examples.Matrix.Run
import evidence.Constructions.Flock.Frames


/- Transparent arithmetic and proof frames for one two-by-two matrix product. -/
namespace Rounds.Examples.Matrix
open Verity.Matrix
open Verity hiding Message

def bits (x : UInt8) : Bits 8 := fun j => x.toBitVec.getLsbD j.val
def data : Store.Data := fun i => bits (UInt8.ofNat (i.val+1))

def unpack (n : Nat) (xs : Message) : Option (Bits n) :=
  let a := xs.toArray
  if h : a.size = n then some (fun i => a[Fin.cast h.symm i]) else none

private def encode (x : UInt8) : Rows.Row 8 8 := ⟨bits x,fun _ => false⟩

private def rows {n} (x : Fin n → UInt8) : Message :=
  List.ofFn (Rows.publish Rows.encode (encode ∘ x)).get

private def value (x : Bits 16) := byte (Rows.decode (w := 8) (r := 8) x).value

private def operands (d : Bits 192) : Store.Data :=
  fun i => bits (value (Verity.word (n := 12) d (i.castAdd 4)))

private def tile (x : Store.Data) (i : Fin 4) := (byte ∘ x) ∘ Pearl.inputs i

private def result (x : Store.Data) (i : Fin 4) :=
  let t := tile x i
  Pearl.dot (t 0,t 1) (t 2,t 3)

def roots (x : Store.Data) : Message :=
  rows (Fin.addCases (m := 8) (n := 4) (byte ∘ x) (result x))

/-- Requests in this example. The type fixes both who can ask and
    exactly what a successful answer contains. -/
inductive Input : Inputs where
  | witness : Input "P" Store.Data
  | registration : Input "V" Registration
  | stageOne : Input "V" Message
  | stageTwo : Input "V" Message
  | salt : Input "V" Message
  | tile : Input "V" Message
  | stored : Input "A" Registration
  | address (i : Fin 2) : Input "A" Message
  | read (i : Fin 2) : Input "A" (Store.Data × Nat)
  | seed : Input "A" Message
  | position : Input "A" (Bits 1)
  | pass : Input "A" (Store.Data × Nat × Nat × Nat)
  | traffic : Input "N" (Link.Observation 12)

def permitted (d : Message) : Bool :=
  d.length == 192 && policy 4 2

-- Nominate the low result bit of each tile. This is a test of routing
-- and sampling. The example does not justify a cost for producing it.
def batch : Compute.Batch (Fin 4) (Fin 4) :=
  ⟨List.finRange 4, fun i => [i], 2⟩

-- Each of the four first-stage samples selects one tile, then one of
-- the two multiply-adds. Both sides read the same row of the design.
private def selected (a : Message) : Option (Fin 4) := do
  let [i] ← batch.stageOne[(first (← unpack 2 a)).val]? | none
  return i

private def right (reg : Registration) : Message :=
  (List.finRange 4).flatMap fun i => List.ofFn (reg i)

/-- Compare the same four registered rows at the verifier and the memory
    attester. The attester receives just those rows. -/
def registration : Protocol Input :=
  [⟨"V",[],.ask .registration,fun reg _ => some (right reg),false⟩,
   ⟨"A",[1],.ask .stored,fun reg xs => some [xs == [right reg]],false⟩,
   verdict "V" [0,1,2] fun xs => match xs with
    | [d,b,[true]] => d.length == 192 && (d.drop 64).take 64 == b
    | _ => false]

private def middle (x : Store.Data) (i : Fin 4) := tile x i 0 * tile x i 2

private def intermediate (x : Store.Data) (a : Message) : Option Message := do
  let i ← selected a
  return List.ofFn (Rows.encode (encode (middle x i))).get

private def block (x : Store.Data) (i : Fin 4) (last : Bool) (mid y : UInt8) : ByteArray :=
  let t := tile x i
  if last then ⟨#[t 1,t 3,mid,y]⟩ else ⟨#[t 0,t 2,0,mid]⟩

private def frame (j : Fin 2) (x : Store.Data) (samples : List Message) : Option Message := do
  let [a,[b]] := samples | none
  let i ← selected a
  let payload := block x i b (middle x i) (result x i)
  return List.ofFn (← Flock.encodeProof 32 "mac" j.val payload)

-- The two frames carry the same four clear bytes. This test only exercises
-- framing, statement selection and local arithmetic.
def checkFrames (args : List Message) (u w : Message) : Bool := Id.run do
  let [d,a,m,[b]] := args | return false
  let some (root,i,mid) := (do
    return (← unpack 192 d, ← selected a, ← unpack 16 m) : Option _) | return false
  let y := Verity.word (n := 12) (w := 16) root (Fin.natAdd 8 i)
  let expected := block (operands root) i b (value mid) (value y)
  let decode := fun j msg => (unpack 256 msg).bind fun f => (Flock.decodeProof 32 "mac" j f).toOption
  return decode 0 u == some expected && decode 1 w == some expected &&
    expected[0]! * expected[1]! + expected[2]! == expected[3]!

-- This two-frame encoding belongs to the transparent example alone.
def frames (next : Nat) (samples statement : List Nat) : Protocol Input :=
  [⟨"P", samples, .ask .witness, frame 0, false⟩,
   ⟨"P", samples, .ask .witness, frame 1, false⟩,
   verdict "V" (next :: (next+1) :: statement) fun xs => match xs with
      | a :: b :: args => checkFrames args a b
      | _ => false]

def proof : Protocol Input :=
  spot "P" "V" .witness .stageOne .stageTwo intermediate frames

private def form (x : Store.Data) (s : Message) : Option Message := do
  let salt ← unpack 8 s
  return rows (fun i : Fin 4 => (Pearl.honest salt (byte ∘ x) i).1)

private def opening (tiles : List (Fin 4)) (x : Store.Data) (s a : Message) : Option Message := do
  let salt ← unpack 8 s
  let i ← tiles[(first (← unpack 2 a)).val]?
  let pair := Pearl.honest salt (byte ∘ x) i
  return rows (Fin.addCases (m := 4) (n := 2) (tile x i) (fun j => if j == 0 then pair.1 else pair.2))

private def checkWork (tiles : List (Fin 4)) (args : List Message) : Bool := Id.run do
  let [d,s,f,a,r] := args | return false
  let some (root,salt,formed,i,reply) := (do
    return (← unpack 192 d, ← unpack 8 s, ← unpack 64 f, ← tiles[(first (← unpack 2 a)).val]?,
      ← unpack 96 r) : Option _) | return false
  let expected : Fin 6 → Bits 16 := Fin.addCases (m := 4) (n := 2)
    (fun j => Verity.word (n := 12) (w := 16) root ((Pearl.inputs i j).castAdd 4))
    (fun j => if j == 0 then Verity.word (n := 4) (w := 16) formed i else Verity.word (n := 12) (w := 16) root (Fin.natAdd 8 i))
  let read := fun j => Verity.word (n := 6) (w := 16) reply j
  return (List.finRange 6).all (fun j => List.ofFn (expected j) == List.ofFn (read j)) &&
    Pearl.checkTile salt i (value ∘ read)

def work (tiles : List (Fin 4)) : Protocol Input :=
  pouw "P" "V" .witness .salt .tile form (opening tiles) (checkWork tiles)

def recognise (d : Message) (b : Compute.Batch (Fin 4) (Fin 4)) : Bool :=
  d.length == 192 && validTiles b.positions && b.positions == batch.positions &&
    b.stageOne == batch.stageOne && b.children == 2

-- At least three of four candidates must survive. Losing two forces
-- detection on at least two of the eight SPOT sample pairs.
def target : Compute.Target := ⟨3,6⟩

def compute := computeAccounting "V" work recognise batch target

-- Six undetected pairs are possible. A requested maximum of five fails.
#guard
  let build := computeAccounting "V" work recognise
  compute.toOption.isSome &&
    !(build batch {target with maxUndetected := 5}).toOption.isSome &&
    !(build batch {target with minSurvivors := 0}).toOption.isSome &&
    !(build batch ⟨5,7⟩).toOption.isSome &&
    !(build {batch with positions := []} target).toOption.isSome &&
    !(build {batch with positions := [0,0,2,3]} target).toOption.isSome &&
    !(build {batch with needs := fun _ => []} target).toOption.isSome &&
    !(computeAccounting (I := Input) "V" (fun _ => []) recognise batch target).toOption.isSome

end Rounds.Examples.Matrix
