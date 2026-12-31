module

public import evidence.Reference.Schedule
public import verity.protocols.proof.SPOT
public import verity.protocols.accounting.compute.Ticket
public import verity.protocols.accounting.compute.Compute
public import evidence.Examples.Matrix.Run
public import evidence.Constructions.Flock.Frames
meta import evidence.Reference.Schedule
meta import verity.protocols.proof.SPOT
meta import verity.protocols.accounting.compute.Ticket
meta import verity.protocols.accounting.compute.Compute
meta import evidence.Examples.Matrix.Run
meta import evidence.Constructions.Flock.Frames

@[expose] public section
set_option backward.privateInPublic true
set_option backward.privateInPublic.warn false


/- Transparent arithmetic and proof frames for one two-by-two matrix product. -/
namespace Rounds.Examples.Matrix
open Verity.Matrix
open Verity

def bits (x : UInt8) : Bits 8 := fun j => x.toBitVec.getLsbD j.val
def data : Store.Data := fun i => bits (UInt8.ofNat (i.val+1))

def unpack (n : Nat) (xs : Message) : Option (Bits n) :=
  let a := xs.toArray
  if h : a.size = n then some (fun i => a[Fin.cast h.symm i]) else none

private def encode (x : UInt8) : Rows.Row 8 8 := ⟨bits x,fun _ => false⟩

private def rows {n} (x : Fin n → UInt8) : Message :=
  List.ofFn (Rows.publish Rows.encode (encode ∘ x)).get

def value (x : Bits 16) := byte (Rows.decode (w := 8) (r := 8) x).value

/-- Eight operand commitments and four results. The formed products
    occupy gates 8–11 and are fixed only after the salt. -/
abbrev Commitments := Bits (12*16)

def readCommitments := unpack (12*16)

def inputRoot (d : Commitments) (i : Fin 8) : Bits 16 :=
  word (n := 12) d (i.castAdd 4)

def outputRoot (d : Commitments) (i : Fin 4) : Bits 16 :=
  word (n := 12) d (Fin.natAdd 8 i)

private def selectRows {n : Nat} (select : Fin n → Fin 8) (d : Commitments) : Message :=
  List.ofFn (pack fun i => Vector.ofFn (inputRoot d (select i))).get

def storeRoots := selectRows id
def registered := selectRows (n := 4) (Fin.natAdd 4)

def operands (d : Commitments) : Store.Data :=
  fun i => (Rows.decode (w := 8) (r := 8) (inputRoot d i)).value

def store (x : Store.Data) := rows (byte ∘ x)

def readStore (msg : Message) : Option Store.Data := do
  let roots ← unpack 128 msg
  return fun i => (Rows.decode (w := 8) (r := 8) (word (n := 8) roots i)).value

theorem unpack_ofFn {n : Nat} (x : Bits n) : unpack n (List.ofFn x) = some x := by
  simp [unpack]

theorem same_store (d : Commitments) : readStore (storeRoots d) = some (operands d) := by
  unfold readStore storeRoots selectRows
  rw [unpack_ofFn]
  simp only [bind,Option.bind,pure,Option.some.injEq,word_pack,get_ofFn]
  rfl

def tile (x : Store.Data) (i : Fin 4) := (byte ∘ x) ∘ Pearl.inputs i

def result (x : Store.Data) (i : Fin 4) :=
  let t := tile x i
  Pearl.dot (t 0,t 1) (t 2,t 3)

def roots (x : Store.Data) : Message :=
  rows (Fin.addCases (m := 8) (n := 4) (byte ∘ x) (result x))

/-- Requests in this example. The type fixes both who can ask and
    exactly what a successful answer contains. -/
inductive Input : Inputs where
  | blind (i : Nat) : Input "P" Message
  | witness : Input "P" Store.Data
  | registration : Input "V" Registration
  | stageOne : Input "V" Message
  | stageTwo : Input "V" Message
  | salt : Input "V" Message
  | tile : Input "V" Message
  | stored : Input "A" Store.Data
  | address (i : Fin 2) : Input "A" Message
  | read (i : Fin 2) : Input "A" Nat
  | seed : Input "A" Message
  | position : Input "A" (Bits 1)
  | pass : Input "A" (Nat × Nat × Nat)
  | traffic : Input "N" (Link.Observation 12)

def permitted (d : Message) : Bool :=
  (readCommitments d).isSome && policy 4 2

-- Nominate the low result bit of each tile. This is a test of routing
-- and sampling. The example does not justify a cost for producing it.
def batch : Compute.Batch (Fin 4) (Fin 4) :=
  ⟨List.finRange 4, fun i => [i]⟩

def design := batch.uniform 2

-- The separate product tile request uses Matrix.sampleBits in network order.
def firstBits (i : Fin 4) : Message := (List.ofFn (sampleBits i)).reverse

-- Each of the four first-stage samples selects one tile, then one of
-- the two multiply-adds. Both sides read the same row of the design.
def selected (a : Message) : Option (Fin 4) := do
  let bits ← unpack 2 a
  let entry ← SPOT.Table.lookup design.first (List.ofFn bits)
  let [i] := design.stageOne entry | none
  return i

-- This design selects exactly one child. Use the whole selection,
-- including its parent, so a larger sample cannot be silently truncated.
private def lastChild (i : Fin 4) (b : Bool) : Bool :=
  let sample := design.selected (i, if b then 1 else 0)
  have single : sample.length = 1 := by cases b <;> rfl
  (sample[0]'(by omega)).2.val == 1

def right (reg : Registration) : Message :=
  List.ofFn (pack fun i => Vector.ofFn (reg i)).get

def registration : Protocol (Local Input) (Fin 1) Unit :=
  .step (.source "V" .registration right) #v[] <|
  .step (.test "V" (onStatement readCommitments fun d xs => xs == [registered d]))
    #v[0,1] (.ret fun _ => 2)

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
  let payload := block x i (lastChild i b) (middle x i) (result x i)
  return List.ofFn (← Flock.encodeProof 32 "mac" j.val payload)

-- The two frames carry the same four clear bytes. This test only exercises
-- framing, statement selection and local arithmetic.
def checkFrames (root : Commitments) (args : List Message) : Bool := Id.run do
  let [a,m,[b],u,w] := args | return false
  let some (i,mid) := (do return (← selected a, ← unpack 16 m)) | return false
  let expected := block (operands root) i (lastChild i b) (value mid) (value (outputRoot root i))
  let decode := fun j msg => (unpack 256 msg).bind fun f => (Flock.decodeProof 32 "mac" j f).toOption
  return decode 0 u == some expected && decode 1 w == some expected &&
    expected[0]! * expected[1]! + expected[2]! == expected[3]!

-- This two-frame encoding belongs to the transparent example alone.
def proofBody : Protocol (Send Input "P" "V") (Fin 1) (Fin 6) :=
  let stages := spotStages (Op := Send Input "P" "V") (.verifier (.stageOne,2))
    (.prover 16 .witness fun x xs => intermediate x (xs 1)) (.verifier (.stageTwo,1))
  let frames : Protocol (Send Input "P" "V") (Fin 4) (Fin 6) :=
    .step (.prover 256 .witness fun x xs => frame 0 x (List.ofFn xs)) #v[1,3] <|
    .step (.prover 256 .witness fun x xs => frame 1 x (List.ofFn xs)) #v[1,3] (.ret id)
  frames.comp stages

def proofGraph : Protocol (Local Input) (Fin 1) Unit :=
  Verity.Dataflow.Program.comp (.prim (.action (.test "V" (onStatement readCommitments checkFrames))))
    (Protocol.direct proofBody)

def proof : RoundList Input := (lower proofGraph).toOption.get (by rfl)

private def form (x : Store.Data) (s : Message) : Option Message := do
  let salt ← unpack 8 s
  return rows (fun i : Fin 4 => (Pearl.honest salt (byte ∘ x) i).1)

private def opening (tiles : List (Fin 4)) (x : Store.Data) (s a : Message) : Option Message := do
  let salt ← unpack 8 s
  let i ← tiles[(first (← unpack 2 a)).val]?
  let pair := Pearl.honest salt (byte ∘ x) i
  return rows (Fin.addCases (m := 4) (n := 2) (tile x i) (fun j => if j == 0 then pair.1 else pair.2))

def checkWork (tiles : List (Fin 4)) (root : Commitments) (args : List Message) : Bool := Id.run do
  let [s,f,a,r] := args | return false
  let some (salt,formed,i,reply) := (do
    return (← unpack 8 s, ← unpack 64 f, ← tiles[(first (← unpack 2 a)).val]?,
      ← unpack 96 r) : Option _) | return false
  let expected : Fin 6 → Bits 16 := Fin.addCases (m := 4) (n := 2)
    (inputRoot root ∘ Pearl.inputs i)
    (fun j => if j == 0 then Verity.word (n := 4) (w := 16) formed i else outputRoot root i)
  let read := fun j => Verity.word (n := 6) (w := 16) reply j
  return (List.finRange 6).all (fun j => List.ofFn (expected j) == List.ofFn (read j)) &&
    Pearl.checkTile salt i (value ∘ read)

def work (tiles : List (Fin 4)) : Protocol (Local Input) (Fin 1) Unit :=
  liveTicketAndOpening "P" "V" .witness (.salt,8) (.tile,2) form (opening tiles) (onStatement readCommitments (checkWork tiles))

def recognise (d : Message) (s : SPOT.Table (Fin 4) (Fin 2) (Fin 4)) : Bool :=
  (readCommitments d).isSome && validTiles s.first && s.first == design.first &&
    s.second == design.second && s.first.all fun i =>
      s.stageOne i == [i] && s.children i == 2 && s.second.all fun r =>
        (s.perParent i r i).map Fin.val == (design.perParent i r i).map Fin.val

-- Three survivors. Two lost positions force detection on two of eight pairs.
def threshold : Compute.Threshold := ⟨3,⟨3,4⟩⟩

def compute := computeAccounting "V" work recognise design threshold

#guard
  let build := computeAccounting "V" work recognise
  compute.toOption.isSome &&
    !(build design {threshold with error := ⟨5,8⟩}).toOption.isSome &&
    !(build design {threshold with error := ⟨1,0⟩}).toOption.isSome &&
    !(build design {threshold with error := ⟨1,1⟩}).toOption.isSome &&
    !(build design {threshold with minSurvivors := 0}).toOption.isSome &&
    !(build design {threshold with minSurvivors := 5}).toOption.isSome &&
    !(build {design with first := []} threshold).toOption.isSome &&
    !(build {design with second := []} threshold).toOption.isSome &&
    !(build {design with first := [0,0,2,3]} threshold).toOption.isSome &&
    !(build {design with stageOne := fun _ => []} threshold).toOption.isSome &&
    !(build {design with children := fun _ => 2, perParent := fun _ _ _ => [0,0]} threshold).toOption.isSome &&
    !(computeAccounting (I := Input) "V" (fun _ => .ret fun _ => 0) recognise design threshold).toOption.isSome

end Rounds.Examples.Matrix
