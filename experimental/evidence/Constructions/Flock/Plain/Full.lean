module

public import constructions.Flock.Plain.Protocol

/- A fixed test stream, never for deployment. Each block constrains wire
   3 to (wire 1 XOR wire 4) AND wire 2. A link fixes the constant wire. -/
@[expose] public section
set_option autoImplicit false
set_option synthInstance.maxSize 2048
namespace FlockTest.Full
open Constructions.Flock.Plain Constructions.FlockTyped Verity.Dataflow Layout

/-- Word i of a fixed stream (splitmix64). -/
def stream (i : Nat) : UInt64 :=
  let z := (i.toUInt64 + 1) * 0x9e3779b97f4a7c15
  let z := (z ^^^ (z >>> 30)) * 0xbf58476d1ce4e5b9
  let z := (z ^^^ (z >>> 27)) * 0x94d049bb133111eb
  z ^^^ (z >>> 31)

def challenge (tag i : Nat) : E :=
  let j := 2 * (tag * 2^20 + i)
  ⟨stream j, stream (j+1)⟩

def wide (tag : Nat) {n : Nat} (i : Fin n) : K :=
  ⟨challenge tag (2*i.val),challenge tag (2*i.val+1)⟩

def salts (tag : Nat) (a : Level) : PCS.Salts a := fun i j =>
  (stream (tag * 2^26 + i.val * saltBits + j.val)).toNat.testBit 0

def tape (tag : Nat) : ∀ (a : Level) (ls : List Level), PCS.Tape a ls
  | _, [] => Fin.elim0
  | _, b :: rest => (salts (tag+rest.length) b,tape tag b rest)

def query (tag : Nat) (a : Level) : PCS.QueryDraws a :=
  ((fun i => challenge tag i.val,fun i => challenge (tag+1) i.val),challenge (tag+2) 0)

def levels (tag : Nat) : ∀ (a : Level) (ls : List Level), PCS.Challenges a ls
  | a, [] => (wide tag,query (tag+1) a)
  | a, b :: rest =>
    let r := tag + 10 * (rest.length+1)
    ((wide r,(fun i => challenge (r+1) i.val,challenge (r+2) 0),
      (fun i => challenge (r+3) i.val,challenge (r+4) 0),query (r+5) a),levels tag b rest)

def repetition (S : Constraints) (tag : Nat) : Challenges S :=
  let c := fun n => challenge (tag+n)
  ((fun i => c 0 i.val,c 1 0,fun i => c 2 i.val),
   (c 3 0,c 3 1,fun i => c 4 i.val,c 3 2),
   (fun j i => c 5 (7*j.val+i.val),fun i => c 6 i.val),
   fun i => c 7 i.val,c 8 0,levels (tag+100) (PCS.top S) (PCS.rest S))

def shape (b : Nat) : Constraints :=
  ⟨10,b,by decide,fun i => if i.val == 3 then [1,4] else [i],
    fun i => if i.val == 3 then [2] else [0],0,[⟨[],0,fun _ _ => true,by decide,by decide⟩]⟩

def table (S : Constraints) : Table S := fun o j =>
  let bit := fun i => (o.val+i)%5 < 2
  if j.val == 0 then true else if j.val == 3 then (bit 1 ^^ bit 4) && bit 2 else bit j.val

def inputs (S : Constraints) : InputsFor S :=
  let a := PCS.top S
  let rest := PCS.rest S
  (table S,(salts 0 a,tape 10 a rest,tape 20 a rest),fun i j => challenge i.val j.val,
    repetition S 1000,repetition S 2000)

/-- Change one bit of the first salt, keeping every width and all
    the other rows, paths, challenges and commitments fixed. -/
def changeSalt (a : Level) (xs : PCS.Answers a) : PCS.Answers a :=
  Vector.ofFn fun i =>
    let (row,salt,path) := xs[i]
    (row,(fun j => if i.val == 0 && j.val == 0 then !(salt j) else salt j),path)

def corrupt (a : Level) : ∀ (ls : List Level), PCS.Proofs a ls → PCS.Proofs a ls
  | [], xs => changeSalt a xs
  | _ :: _, (xs,rest) => (changeSalt a xs,rest)

/-- Use the same verifier a second time on a modified answer. -/
def checkBoth (S : Constraints) (x : PCS.Root S × PCS.Pending S × PCS.Answer S) : Bool :=
  let (cap,state,answer) := x
  PCS.verify S x && !PCS.verify S (cap,state,corrupt (PCS.top S) (PCS.rest S) answer)

def check : IO Unit := do
  let S := shape 12
  IO.println s!"Running plain Flock with 2^{S.m} bits and {(schedule S.m).length} levels"
  (← IO.getStdout).flush
  let g := withOpeningCheck S (checkBoth S)
  let y ← g.run (m := IO) (fun op x => pure (op x).get) id (encode (inputs S))
  unless y () do throw (.userError "plain Flock verdict or salt corruption check failed")
  IO.println "Both repetitions passed and each modified opening was rejected."

end FlockTest.Full
