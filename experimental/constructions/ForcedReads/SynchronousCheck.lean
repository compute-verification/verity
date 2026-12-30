module

import constructions.ForcedReads.Synchronous
import constructions.ForcedReads.Honest
meta import constructions.ForcedReads.Synchronous
meta import constructions.ForcedReads.Honest

/-! Executable checks on both the reference graph and arbitrary delivered messages. -/

set_option autoImplicit false
namespace Constructions.ForcedReads.Synchronous
open Common Rounds Rounds.Execution

private def workload : Schedule :=
  ⟨2, 2, [[.read, .write 0, .read, .read], [.read, .read], [.read, .read]]⟩

-- All initial commitments precede the first full reseal. The verifier
-- names both renewals before the first read in the next period.
#guard workload.passes ==
  [[.write 0, .write 1, .rekey 0, .rekey 1, .read, .write 0, .read, .read],
   [.read, .read], [.rekey 0, .rekey 1, .read, .read]]

-- Read 0 before and after changing block 0. Only the earlier version
-- counts. In the second pass 0 is still dirty. In the third it is clean.
private def examplePlan : Witness := {Toy.plan with index := fun i => if i == 1 then 1 else 0}

private def trial (d : Schedule) (plan : Witness) (coin : Nat) : Option Message :=
  let draw (w : Nat) : StateM Nat (Option Message) :=
    fun i => (some (word w i), i+1)
  let (out, final) := (run Toy.scheme d plan draw).run coin
  if out.isSome && final != coin + (closed d.passes).length then none else out

#guard (List.range 6).all fun c =>
  trial workload examplePlan c == some [true, true,true, false,true, true,true] &&
  trial {workload with period := 1} examplePlan c == some (List.replicate 7 true)

#guard score workload.passes [0,0,0,0,0,0,0] == some [[0],[],[0]]
#guard score workload.passes [0,0,0] == none
#guard trial ⟨1,2,[[.write 0, .read], [], [.read]]⟩ examplePlan 5 == some [true, false,false,true]
#guard trial ⟨1,1,[[.read, .read]]⟩ examplePlan 0 == none
#guard Id.run (run (m := Id) Toy.scheme workload examplePlan (fun _ => none)) == none
#guard Id.run (run (m := Id) Toy.scheme workload examplePlan (fun _ => some [])) == none

-- The caller cannot arrange a partial reseal or introduce another slot.
#guard [⟨0,1,[]⟩, ⟨1,0,[]⟩, ⟨1,2,[[.rekey 0]]⟩, ⟨1,2,[[.write 1]]⟩].all fun d =>
  Id.run (run (m := Id) Toy.scheme d examplePlan (fun _ => none)) == some [false]

-- Replace the prover on the accounting graph. A bad opening even in
-- the final pass withholds the entire result.
private def tampered : Strategy := fun history => do
  let m ← honestPasses Toy.scheme workload.passes examplePlan history
  if history.length == ((passTurns workload.passes).filter id).length then
    let b :: bs := m | none
    return (!b) :: bs
  return m

#guard outcome tampered "prover" (coins (fun i => 10+i)) []
  (graph Toy.scheme workload "prover" "verifier") == some [false]

-- Single read. Reject malformed frames even if the missing high bit was zero.
#guard (do
  let d : Schedule := ⟨1,1,[[.read]]⟩
  let g := graph Toy.scheme d "prover" "verifier"
  let strategy := honestPasses Toy.scheme d.passes examplePlan
  let (_, log) := (strategy.play "prover" (coins (fun i => i)) g (fun _ => some [])).run []
  let ms ← (said log).dropLast.mapM id
  let bad := fun m => (credits Toy.scheme d m).isNone
  let noSample := {Toy.scheme with sample := fun _ _ => []}
  return credits Toy.scheme d ms == some [[0]] &&
    bad ms.dropLast && bad (ms ++ [[]]) && bad (ms.modify 3 List.dropLast) &&
    bad (ms.modify 5 (fun m => (!m.headD false) :: m.tail)) &&
    bad (ms.modify 7 List.dropLast) &&
    (credits noSample d (ms.set 7 [])).isNone) == some true

end Constructions.ForcedReads.Synchronous
