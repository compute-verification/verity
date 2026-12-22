import rounds.Protocols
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

structure Samples where
  stageOne : Fin 4
  stageTwo : Bool
  salt : Bits 8
  work : Fin 4

structure MemoryCoins where
  address : Fin 2 → Bits 3
  seed : Bits 8
  position : Bits 1

structure Monitor where
  registered : Store.Data
  clocks : Store.Clocks

def Input : Inputs
  | "P" => Store.Data
  | "V" => Registration
  | "A" => Monitor
  | "N" => Link.Observation 12
  | _ => Unit

def Tape : Inputs
  | "V" => Samples
  | "A" => MemoryCoins
  | _ => Unit

def inputs (x : Store.Data) (reg : Registration) (a : Monitor) (net : Link.Observation 12)
    (p : Party) : Input p := by
  unfold Input
  split <;> first | exact x | exact reg | exact a | exact net | exact ()

def tapes (v : Samples) (a : MemoryCoins) (p : Party) : Tape p := by
  unfold Tape
  split <;> first | exact v | exact a | exact ()

def permitted (_ : Registration) (d : Message) : Bool :=
  d.length == 192 && policy 4 2 && validTiles (List.finRange 4)

private def right (reg : Registration) : Message :=
  (List.finRange 4).flatMap fun i => List.ofFn (reg i)

/-- Compare the same four registered rows at the verifier and the memory
    attester. The attester receives just those rows. -/
def registration : Protocol Input Tape :=
  [⟨"V",[],fun reg _ _ => some (right reg),false⟩,
   ⟨"A",[1],fun a _ xs => some [xs == [right (register a.registered)]],false⟩,
   test "V" [0,1,2] fun _ xs => match xs with
    | [d,b,[true]] => d.length == 192 && (d.drop 64).take 64 == b
    | _ => false]

private def middle (x : Store.Data) (i : Fin 4) := tile x i 0 * tile x i 2

private def intermediate (x : Store.Data) (a : Message) : Option Message := do
  let i := first (← unpack 2 a)
  return List.ofFn (Rows.encode (encode (middle x i))).get

private def block (x : Store.Data) (i : Fin 4) (last : Bool) (mid y : UInt8) : ByteArray :=
  let t := tile x i
  if last then ⟨#[t 1,t 3,mid,y]⟩ else ⟨#[t 0,t 2,0,mid]⟩

private def frame (j : Fin 2) (x : Store.Data) (_ : Unit) (samples : List Message) : Option Message := do
  let [a,[b]] := samples | none
  let i := first (← unpack 2 a)
  let payload := block x i b (middle x i) (result x i)
  return List.ofFn (← Flock.encodeProof 32 "mac" j.val payload)

-- The two frames carry the same four clear bytes. This test only exercises
-- framing, statement selection and local arithmetic.
def checkFrames (_ : Registration) (args : List Message) (u w : Message) : Bool := Id.run do
  let [d,a,m,[b]] := args | return false
  let some (root,i,mid) := (do
    return (← unpack 192 d, first (← unpack 2 a), ← unpack 16 m) : Option _) | return false
  let y := Verity.word (n := 12) (w := 16) root (Fin.natAdd 8 i)
  let expected := block (operands root) i b (value mid) (value y)
  let decode := fun j msg => (unpack 256 msg).bind fun f => (Flock.decodeProof 32 "mac" j f).toOption
  return decode 0 u == some expected && decode 1 w == some expected &&
    expected[0]! * expected[1]! + expected[2]! == expected[3]!

def proof : Protocol Input Tape :=
  spot "P" "V" (fun s => List.ofFn (sampleBits s.stageOne)) (fun s => [s.stageTwo])
    (fun x _ => intermediate x) (flock "P" "V" frame checkFrames)

private def form (x : Store.Data) (s : Message) : Option Message := do
  let salt ← unpack 8 s
  return rows (fun i : Fin 4 => (Pearl.honest salt (byte ∘ x) i).1)

private def opening (x : Store.Data) (s a : Message) : Option Message := do
  let salt ← unpack 8 s
  let i := first (← unpack 2 a)
  let pair := Pearl.honest salt (byte ∘ x) i
  return rows (Fin.addCases (m := 4) (n := 2) (tile x i) (fun j => if j == 0 then pair.1 else pair.2))

private def checkWork (_ : Registration) (args : List Message) : Bool := Id.run do
  let [d,s,f,a,r] := args | return false
  let some (root,salt,formed,i,reply) := (do
    return (← unpack 192 d, ← unpack 8 s, ← unpack 64 f, first (← unpack 2 a),
      ← unpack 96 r) : Option _) | return false
  let expected : Fin 6 → Bits 16 := Fin.addCases (m := 4) (n := 2)
    (fun j => Verity.word (n := 12) (w := 16) root ((Pearl.inputs i j).castAdd 4))
    (fun j => if j == 0 then Verity.word (n := 4) (w := 16) formed i else Verity.word (n := 12) (w := 16) root (Fin.natAdd 8 i))
  let read := fun j => Verity.word (n := 6) (w := 16) reply j
  return (List.finRange 6).all (fun j => List.ofFn (expected j) == List.ofFn (read j)) &&
    Pearl.checkTile salt i (value ∘ read)

def work : Protocol Input Tape :=
  pouw "P" "V" (fun s => List.ofFn s.salt) (fun s => List.ofFn (sampleBits s.work))
    (fun x _ => form x) (fun x _ => opening x) checkWork

end Rounds.Examples.Matrix
