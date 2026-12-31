module

import constructions.ForcedReads.Snapshot
import constructions.ForcedReads.Honest
meta import constructions.ForcedReads.Snapshot
meta import constructions.ForcedReads.Honest

/-! Executable checks on both the reference graph and arbitrary delivered messages. -/

set_option autoImplicit false
namespace Constructions.ForcedReads.Synchronous
open Common Rounds Rounds.Execution

private def workload : Schedule :=
  ⟨2, [[.read, .write 0, .read, .read], [.read, .read]]⟩

#guard workload.events ==
  [[.write 0, .write 1, .rekey 0, .rekey 1, .read, .write 0, .read, .read],
   [.rekey 0, .rekey 1, .read, .read]]

private def examplePlan : Witness := {Toy.plan with index := fun i => if i == 1 then 1 else 0}

private def trial (d : Schedule) (plan : Witness) (coin : Nat) : Option Message :=
  let draw (w : Nat) : StateM Nat (Option Message) :=
    fun i => (some (word w i), i+1)
  let (out, final) := (run Toy.scheme d d.distinctSlotBits plan draw).run coin
  if out.isSome && final != coin + (closed d.events).length then none else out

#guard (List.range 6).all fun c =>
  trial workload examplePlan c == some [true, true,true, true,true]

#guard workload.eligible [0,1,0,0,0] == some [[0,1],[0,0]]
#guard workload.eligible [1,1,1,1,0] == some [[1,1,1],[1,0]]
#guard workload.eligible [0,0,0] == none
#guard workload.eligible [0,0,0,0,0,0] == none
#guard workload.eligible [0,0,0,0,2] == none
#guard trial ⟨1,[[.write 0, .read], [], [.read]]⟩ examplePlan 5 == some [true, false,false,true]
#guard trial ⟨1,[[.read, .read]]⟩ examplePlan 0 == none
#guard Id.run (run (m := Id) Toy.scheme workload workload.distinctSlotBits examplePlan (fun _ => none)) == none
#guard Id.run (run (m := Id) Toy.scheme workload workload.distinctSlotBits examplePlan (fun _ => some [])) == none

-- The graph can preserve every eligible occurrence or count distinct slots.
#guard (do
  let repeatPlan := {examplePlan with index := fun _ => 1}
  let draw := fun n => some (word n 0)
  let occurrences := fun rs : List (List Nat) => rs.flatten.map (· == 1)
  let each ← Id.run (run (m := Id) Toy.scheme workload occurrences repeatPlan draw)
  let once ← Id.run (run (m := Id) Toy.scheme workload workload.distinctSlotBits repeatPlan draw)
  return each == List.replicate 6 true && once == [true, false,true, false,true]) == some true

#guard [⟨0,[]⟩, ⟨1,[[.rekey 0]]⟩, ⟨1,[[.write 1]]⟩].all fun d =>
  Id.run (run (m := Id) Toy.scheme d d.distinctSlotBits examplePlan (fun _ => none)) == some [false]

-- Replace the prover on the accounting graph. A bad opening even in
-- the final cycle withholds the entire result.
private def tampered : Strategy := fun history => do
  let m ← honestPasses Toy.scheme workload.events examplePlan history
  if history.length == ((passTurns workload.events).filter id).length then
    let b :: bs := m | none
    return (!b) :: bs
  return m

#guard outcome tampered "prover" (coins (fun i => 10+i)) []
  (graph Toy.scheme workload workload.distinctSlotBits "prover" "verifier") == some [false]

-- Single read. Reject malformed frames even if the missing high bit was zero.
#guard (do
  let d : Schedule := ⟨1,[[.read]]⟩
  let g := graph Toy.scheme d d.distinctSlotBits "prover" "verifier"
  let strategy := honestPasses Toy.scheme d.events examplePlan
  let (_, log) := (strategy.play "prover" (coins (fun i => i)) g (fun _ => some [])).run []
  let ms ← (said log).dropLast.mapM id
  let bad := fun m => (eligibleReadsAfterCheck Toy.scheme d m).isNone
  let noSample := {Toy.scheme with sample := fun _ _ => []}
  return eligibleReadsAfterCheck Toy.scheme d ms == some [[0]] &&
    bad ms.dropLast && bad (ms ++ [[]]) && bad (ms.modify 3 List.dropLast) &&
    bad (ms.modify 5 (fun m => (!m.headD false) :: m.tail)) &&
    bad (ms.modify 7 List.dropLast) &&
    (eligibleReadsAfterCheck noSample d (ms.set 7 [])).isNone) == some true

-- Three fixed blocks, one shared seed, three live challenges. Compute
-- the prefix of XOR receipts and wire through the remaining challenges.
-- Open every read. Flipping the first receipt must cause rejection.
open Verity Verity.Transfer in
private def snapshotTrial (B : Bits 3) (k : Fin 4) (σ : Bool) (s : Bits 3)
    (corrupt : Bool) : Bool :=
  let a := SharedSeed.plan B k.val 3 (by decide) (by omega) σ
  let w := max (SharedSeed.cost B k.val 3 false) (SharedSeed.cost B k.val 3 true)
  let slots := List.finRange 3
  let init := slots.flatMap (fun i => [[B i],[false]]) ++ List.replicate 3 [σ]
  let messages := (List.finRange 3).flatMap fun j =>
    let y := if j.val < w then s j ^^ (B (a j) ^^ σ) else s j
    [word 2 (a j).val,[s j],[y ^^ (corrupt && j.val == 0)]]
  let opened := (List.finRange 3).flatMap fun j => [B (a j),false,B (a j) ^^ σ]
  let d := Snapshot.schedule 3 3
  let result := verdict (Snapshot.scheme 2) d d.distinctSlotBits (init ++ messages ++ [[false],opened])
  if corrupt then result == [false]
  else result == true :: slots.map (Chosen.touched a) && k.val ≤ result.tail.countP id

#guard
  let inputs := (List.range 8).map fun t => (fun j : Fin 3 => t.testBit j.val)
  inputs.all fun B => (List.finRange 4).all fun k =>
    [false,true].all fun σ => inputs.all fun s =>
      [false,true].all fun corrupt => snapshotTrial B k σ s corrupt

end Constructions.ForcedReads.Synchronous
