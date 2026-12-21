import Lean.Data.Json
import SPOT
import Constructions.Subset
import Constructions.Flock.Row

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

-- The first challenge requests a replay block. Fix its two calls before
-- seeing the second challenge. Only the selected opening goes to the check.
def audit {k : Nat} (commit : Rows.Commit 3072 1536 k) :=
  let proof : Protocol Done (Parties (Fin 2 × Fin 2 × Bits (2*k)) Row) Done :=
    (Parties.publish _ fun _ row => .pure (Rows.encode row).get).conclude fun (msg,_,i,roots) =>
      let row : Row := Rows.decode msg
      Rows.check commit (word roots) (fun _ : Fin 1 => i) (fun _ => row) && correct i row
  SPOT.audit (8 * SPOT.challengeBytes 2 1) (2*k) (8 * SPOT.challengeBytes 2 1)
    (fun (_ : Unit) first (w : Epoch × Epoch) => Rows.publish commit (w.1 ((pick first).getD 0)))
    (fun _ first roots second => do
      let group ← pick first
      return (group,← pick second,roots))
    (fun (group,i,_) w => w.2 group i)
    proof

def check {k : Nat} (commit : Rows.Commit 3072 1536 k) (rows : Epoch) : IO Unit := do
  -- Cover every challenge pair deterministically. No claim about randomness.
  let coins := fun (i : Fin 2) => (fun j => i == 1 && j.val % 8 == 0 : Coins)
  for g in List.finRange 2 do
    for i in List.finRange 2 do
      unless pick (coins g) == some g && pick (coins i) == some i do
        throw (IO.userError "unexpected selection")
      let run := fun (fixed opened : Epoch) => (audit commit).run
        (Parties.inputs () (fixed,opened)) ((coins g,(),coins i),())
      unless run rows rows do throw (IO.userError s!"incorrect replay {g.val}/{i.val}")
      let change := fun (group index a b : Fin 2) =>
        let row := rows a b
        {row with value := fun j =>
          if a == group && b == index && j.val == 3*48*16 then !row.value j else row.value j}
      -- Change the first output and bind it again. Only arithmetic can catch this.
      let bad := change g i
      if run bad bad then throw (IO.userError "incorrect output passed")
      -- Sampling makes no assertion about the other call or the other group.
      unless run rows (change g (i+1)) && run rows (change (g+1) i) do
        throw (IO.userError "unselected opening influenced the verdict")
      -- Change only the blind. Arithmetic still holds, but the commitment must fail.
      let other : Epoch := fun a b =>
        let row := rows a b
        {row with blind := fun j => !row.blind j}
      if run rows other then throw (IO.userError "changed opening passed")

/-- One step of the CPU fixture. Node numbers refer to the emitted root. -/
structure Step where
  rope : Nat
  cache : Nat
  attend : Nat
  sources : Array (Array Nat)
  query : Array Nat
  write : Array Nat
  q : Array Nat
  kv : Array Nat
  out : Array Nat
  deriving Lean.FromJson

def replay (groups : Array (Array Step)) : Except String ByteArray := do
  unless groups.size == 2 do throw "expected two blocks"
  let mut data := ByteArray.empty
  let mut nextNode := 0
  for group in groups do
    unless group.size == 2 do throw "expected two calls"
    let mut writes := #[]
    let mut cache := #[]
    for s in group do
      unless nextNode ≤ s.rope && s.rope < s.cache && s.cache < s.attend do throw "call order"
      nextNode := s.attend + 1
      writes := writes.push s.cache
      cache := cache ++ s.write
      unless s.sources == #[#[s.rope], writes] do throw "query or cache address"
      unless s.q == s.query && s.kv == cache do throw "replay differs from producer"
      unless [s.query,s.write,s.out].all (·.size == 48) do throw "row width"
      for x in s.q ++ cache ++ Array.replicate (96-cache.size) 0 ++ s.out do
        unless x < 65536 do throw "word width"
        data := (data.push x.toUInt8).push (x / 256).toUInt8
  return data

def main (args : List String) : IO Unit := do
  let [file] := args | throw (IO.userError "expected epoch file")
  let json ← IO.ofExcept (Lean.Json.parse (← IO.FS.readFile file))
  let data ← IO.ofExcept (replay (← IO.ofExcept (Lean.fromJson? json)))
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
