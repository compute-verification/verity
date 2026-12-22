import verity.protocols.Verity
import verity.protocols.proof.SPOT
import verity.runtime.Runtime
import verity.circuits.Codec
import Lean.Data.Json
import evidence.Constructions.Subset
import evidence.Constructions.Flock.Row

/- A test-only transparent proof for the integration's Toy kernel.
   Each row holds q, two cache rows and o, each 48 little-endian words.
   The first call has just one cache row, so the unused slot is zero. -/
open Verity

abbrev Row := Rows.Row 3072 1536
abbrev Epoch := Fin 2 → Fin 2 → Row
abbrev Coins := Bits (8 * SPOT.challengeBytes 2 1)

def pick (c : Coins) : Option (Fin 2) := do
  let #[i] ← SPOT.subset 2 1 (bytesOfBits c) | none
  if h : i < 2 then some ⟨i,h⟩ else none

def correct (i : Fin 2) (row : Row) : Bool :=
  let data := bytesOfBits row.value
  let atWord := fun j => data[2*j]!.toNat + 256*data[2*j+1]!.toNat
  (List.range 48).all fun j =>
    (i != 0 || atWord (96+j) == 0) &&
    (atWord j + atWord (48+j)) % 65536 == atWord (144+j)

-- Each stage-one block contains two calls, each a stage-two block.
-- Commit to both calls before the stage-two challenge selects one to open.
structure Replay where
  fixed : Epoch
  opened : Epoch

abbrev Inputs := Exchange.roles Replay Unit Unit Unit

structure Selection (k : Nat) where
  stageOneBlock : Fin 2
  stageTwoBlock : Fin 2
  roots : Bits (2*k)

def audit {k : Nat} (commit : Rows.Commit 3072 1536 k) : Exchange.Script Inputs Unit := do
  let width := 8 * SPOT.challengeBytes 2 1
  let request ← Exchange.spot Exchange.prover width width
    (pure fun first w => Rows.publish commit (w.fixed ((pick first).getD 0)))
    (pure fun first roots second => do
      return (⟨← pick first,← pick second,roots⟩ : Selection k))
  let opening ← Exchange.message? Exchange.prover [Exchange.verifier]
    ((fun st w => st.bind fun s => some (Rows.encode (w.opened s.stageOneBlock s.stageTwoBlock)).get) <$> request)
  let verify := fun (st : Option (Selection k)) msg (_ : Unit) => st.any fun s =>
    let row : Row := Rows.decode msg
    Rows.check commit (word s.roots) (fun _ : Fin 1 => s.stageTwoBlock) (fun _ => row) &&
      correct s.stageTwoBlock row
  Exchange.check (verify <$> request <*> opening)

def check {k : Nat} (commit : Rows.Commit 3072 1536 k) (rows : Epoch) : IO Unit := do
  -- Cover every challenge pair deterministically. No claim about randomness.
  let coins := fun (i : Fin 2) => (fun j => i == 1 && j.val % 8 == 0 : Coins)
  for g in List.finRange 2 do
    for i in List.finRange 2 do
      unless pick (coins g) == some g && pick (coins i) == some i do
        throw (IO.userError "unexpected selection")
      let s := Exchange.build (audit commit)
      let tape ← IO.ofExcept (s.tape [⟨_,coins g⟩,⟨_,coins i⟩])
      let run := fun (fixed opened : Epoch) =>
        let x := Exchange.assign (⟨fixed,opened⟩ : Replay) () () ()
        (s.simulate [Exchange.prover,Exchange.verifier] (fun p _ => x p) (fun _ => tape)).toOption.any
          fun r => r.verdict == some true
      unless run rows rows do throw (IO.userError s!"incorrect replay {g.val}/{i.val}")
      let change := fun (stageOneBlock stageTwoBlock a b : Fin 2) =>
        let row := rows a b
        {row with value := fun j =>
          if a == stageOneBlock && b == stageTwoBlock && j.val == 3*48*16 then !row.value j else row.value j}
      -- Change the first output and bind it again. Only arithmetic can catch this.
      let bad := change g i
      if run bad bad then throw (IO.userError "incorrect output passed")
      -- Sampling makes no assertion about the other call or the other stage-one block.
      unless run rows (change g (i+1)) && run rows (change (g+1) i) do
        throw (IO.userError "unselected opening influenced the verdict")
      -- Change only the blind. Arithmetic still holds, but the commitment must fail.
      let other : Epoch := fun a b =>
        let row := rows a b
        {row with blind := fun j => !row.blind j}
      if run rows other then throw (IO.userError "changed opening passed")

-- Stable codes for the toy's word operations. Attention reads whole cache
-- rows. Its wrapping sum uses row zero even when there are two rows.
inductive Op : Nat → Type where
  | table : Op 1
  | cache : Op 1
  | attend : Op 2
  | attendPair : Op 3

def code : ∀ {n}, Op n → Nat
  | _, .table => 1
  | _, .cache => 2
  | _, .attend | _, .attendPair => 3

def operation : ∀ n, Nat → Option (Op n)
  | 1, 1 => some .table
  | 1, 2 => some .cache
  | 2, 3 => some .attend
  | 3, 3 => some .attendPair
  | _, _ => none

abbrev Requests := Array (Array (Array Nat))

/-- Every call is a leaf containing one gate per result word. Check all
    source IDs by lane. Equal values cannot hide a substituted wire. -/
def requests (d : CircuitDescription Op) : Except String Requests := do
  let .group (n := n) children := d.parts | throw "root layout"
  let calls := (Array.range n).filter fun i =>
    match d.locate [i] with | some _ => true | none => false
  for i in Array.finRange n do
    if let .group _ := children i then throw "expected direct calls"
  unless calls.size == 12 do throw "expected four attention steps"
  let row := fun (i tag width : Nat) => do
    let some (ops,outs) := d.locate [i] | throw "missing call"
    let some part := d.query [i] | throw "invalid call"
    unless ops == outs && outs.length == width do throw "call width"
    for g in ops do
      let .apply op _ := d.gate g | throw "input in call"
      unless code op == tag do throw "unexpected operation"
    return (part.inputs.toArray,part.outputs.toArray)
  let mut groups := #[]
  let mut outputs := #[]
  let mut used := #[]
  for g in [:2] do
    let mut history := #[]
    let mut group := #[]
    for s in [:2] do
      let j := 6*g+3*s
      let ids := calls.extract j (j+3)
      let #[rope,cache,attend] := ids | throw "call count"
      let (table,qk) ← row rope 1 96
      let (key,write) ← row cache 2 48
      let (inputs,out) ← row attend 3 48
      unless table.size == 96 && (Array.range 96).all (fun i =>
        (table[i]?).any (fun a => !d.computed a && some a == table[(i+i/48)%16]?)) do throw "rotation table"
      unless key == qk.extract 48 96 do throw "cache reads incorrect source"
      history := history.push write
      let expected := (Array.range 48).flatMap fun i =>
        #[qk[i]?] ++ history.map fun w => w[i]?
      unless inputs.map some == expected do throw "query or cache address"
      used := used ++ qk ++ write ++ out
      outputs := outputs ++ out
      group := group.push ids
    groups := groups.push group
  unless used == (Array.finRange d.size).filter d.computed &&
      outputs == Array.ofFn d.output do throw "gate or output order"
  return groups

structure Step where
  nodes : Array Nat
  key : Array Nat
  query : Array Nat
  write : Array Nat
  q : Array Nat
  kv : Array Nat
  out : Array Nat
  deriving Lean.FromJson

def replay (expected : Requests) (groups : Array (Array Step)) : Except String ByteArray := do
  unless groups.size == 2 do throw "expected two blocks"
  let mut data := ByteArray.empty
  for group in groups, calls in expected do
    unless group.size == 2 do throw "expected two calls"
    let mut cache := #[]
    for s in group, ids in calls do
      unless s.nodes == ids do throw "unexpected replay path"
      unless s.key == s.write do throw "cache write differs from key"
      cache := cache ++ s.write
      unless s.q == s.query && s.kv == cache do throw "replay differs from producer"
      unless [s.query,s.write,s.out].all (·.size == 48) do throw "row width"
      for x in s.q ++ cache ++ Array.replicate (96-cache.size) 0 ++ s.out do
        unless x < 65536 do throw "word width"
        data := (data.push x.toUInt8).push (x / 256).toUInt8
  return data

def main (args : List String) : IO Unit := do
  let [declaration,file] := args | throw (IO.userError "expected declaration and replay")
  let p ← IO.ofExcept (CircuitDescription.decode operation code (← IO.FS.readFile declaration))
  let expected ← IO.ofExcept (requests p)
  if file == "--request" then return ← IO.println (Lean.toJson expected).compress
  let json ← IO.ofExcept (Lean.Json.parse (← IO.FS.readFile file))
  let data ← IO.ofExcept (replay expected (← IO.ofExcept (Lean.fromJson? json)))
  let blind ← IO.getRandomBytes (4*192)
  let .isTrue h := decEq data.size (4*384) | throw (IO.userError "epoch size")
  let .isTrue hb := decEq blind.size (4*192) | throw (IO.userError "blind size")
  let rows : Epoch := fun g i =>
    let n := 2*g.val+i.val
    ⟨fun j => bitsOfBytes data ⟨3072*n+j.val,by omega⟩,
     fun j => bitsOfBytes blind ⟨1536*n+j.val,by omega⟩⟩
  check (Rows.hm96 192) rows
  check Rows.encode rows
  IO.println "SPOT passed all four selections with HM96 and transparent rows. Changed openings and incorrect outputs refused."
