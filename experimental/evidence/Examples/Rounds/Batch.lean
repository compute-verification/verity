import evidence.Examples.Rounds.Composition
import verity.protocols.proof.SPOT
import verity.protocols.proof.Normalize
import verity.runtime.Dataflow
import verity.protocols.accounting.Attestation

/-! Control-flow test. A second sample selects one or two statements.
    The first takes one step and the second two. Each step must flip its
    carry. This is a transparent argument for testing, with no Flock imports. -/
set_option autoImplicit false
namespace Rounds.Examples.Batch
open Verity

inductive Input : Inputs where
  | blind (i : Nat) : Input "P" Message
  | report : Input "A" Message
  | start : Input "P" Message
  | middle : Input "P" Unit
  | first : Input "V" Message
  | second : Input "V" Message
  | value (i j : Nat) : Input "P" Bool
  | coin (i j : Nat) : Input "V" Message

private abbrev Argument := Interaction Input "P" "V"

private def turn (i j : Nat) : Argument (Fin 1 ⊕ Empty) (Fin 2) :=
  .apply (n := 1) (.reply 1 (.value i j) fun flip xs =>
    some (if flip then (xs 0).map (!·) else xs 0)) (fun _ => .inl 0) <|
  .apply (n := 1) (.challenge (.coin i j,1)) (fun _ => .inr ()) <|
  .ret fun k => if k.val == 0 then .inl (.inr ()) else .inr ()

private def argument (i : Fin 2) : Argument (Fin 1) (Fin 1) :=
  let steps := Move.scan 2 (fun _ : Fin 1 => (0 : Fin 1))
    (fun xs => some (if xs 0 == [true] then 2 else 1))
    (fun _ => 0) (fun _ => Empty.elim) (fun j => turn i j) []
  steps.plug <| .apply (n := 1) (.compute fun xs => [xs 0 == [true]])
    (fun _ => .inr 0) (.ret fun _ => .inr ())

private def select (xs : Fin 4 → Message) : Option (List Message) := do
  guard (xs 0 == [true] && xs 1 == xs 2)
  let [a,b] := xs 3 | none
  return [[false],[true],[true]].take (a.toNat + 2*b.toNat)

private def proof : Argument (Fin 1) Unit :=
  spotMap .middle (.first,1) (.second,2) 1 (fun _ x => some x) 2 select argument

private def graph : Argument (Fin 0) Unit :=
  .step (n := 0) (.reply 1 .start fun x _ => some x) #v[] proof

private def withReport (arg : Graph Input 1) : Except String (Graph Input 0) :=
  period "V" (Graph.source "P" .start id) (· == [true]) arg
    [network "A" "V" .report id some (· == ·)]

private def fixed := normalize graph
private abbrev Log := List (Nat × Nat)
private abbrev Test := StateT (Log × Log) (Except String)

private def provider (size : Nat) (changed : Option (Nat × Nat)) : Provider Input Test :=
  fun {_ _} request => match request with
    | .report | .start => pure (some [true])
    | .first => pure (some [false])
    | .blind _ => pure (some [])
    | .middle => pure (some ())
    | .second => pure (some [size.testBit 0, size.testBit 1])
    | .value i j => do
      modify fun (xs,ys) => (xs ++ [(i,j)],ys)
      return some (changed != some (i,j))
    | .coin i j => do
      modify fun (xs,ys) => (xs,ys ++ [(i,j)])
      return some [i == j]

private def run (size : Nat) (changed : Option (Nat × Nat)) : Except String Unit := do
  let provide : Provider Input Test := provider size changed
  let (out, (direct,coins)) ← (runFlow graph Move.action provide (fun _ _ => pure ()) Fin.elim0).run ([],[])
  -- Embed the live argument in a multi-party graph. The attester
  -- never learns which arm ran. Only the argument needs normalization.
  let .ok live := withReport (proof.mapOps Move.action) | throw "live period"
  if (lower live).toOption.isSome then throw "scheduled an unresolved branch"
  let deliver := fun (parties : List Party) (_ : Option Bool) => (do
    if parties.contains "A" then throw "attester learned a sampling decision" : Test Unit)
  let (answer,inputs) ← (runFlow live (fun op => op) provide deliver Fin.elim0).run ([],[])
  unless answer () == out () && inputs == (direct,coins) do throw "live period disagreed"
  let .ok prepared := Graph.ofRounds 1 (normalize proof).protocol | throw "fixed argument"
  let .ok scheduled := (withReport prepared).bind lower | throw "fixed period"
  let (periodResult,requests) ← (scheduled.results provide).run ([],[])
  let (hist, (replies,issued)) ← (fixed.protocol.run provide).run ([],[])
  let ys := fixed.protocol.outputs.map fun i => hist[i]?.join
  unless periodResult == ys && requests == (replies,issued) do throw "fixed period disagreed"
  let .ok a := conceal "P" "V" fixed.protocol (fixed.verifierRounds (by decide)) .blind (fun _ m _ => m) | throw "concealment"
  let .ok wrapped := recurse a (disclose "P" "V") | throw "recursion"
  let (recursive,log) ← (wrapped.results provide).run ([],[])
  unless recursive == ys && log == (replies,issued) do throw "recursive batch disagreed"
  let used := match size with
    | 1 => [(0,0)]
    | 2 => [(0,0),(1,0),(1,1)]
    | _ => []
  unless direct == used && replies == used && coins == used &&
      issued == [(0,0),(0,1),(1,0),(1,1)] do throw "incorrect requests"
  let some msgs := hist.toList.dropLast.mapM id | throw "incomplete transcript"
  let projected := fixed.project msgs
  let selected := projected.filterMap fun (tag,_) => match tag with
    | some (.coin i j,_) => some (i,j)
    | _ => none
  unless projected.length == 4 + 2*used.length && selected == coins do
    throw "projection disagreed with live argument"
  let expected := !used.isEmpty && !(changed.any used.contains)
  unless (out () == some [true]) == expected && (ys == [some [true]]) == expected do
    throw "different batch verdict"

def exercise : IO Unit := do
  for size in [:4] do
    for changed in [none, some (0,0), some (0,1), some (1,0), some (1,1)] do
      IO.ofExcept (run size changed)
  let wire := fixed.protocol
  unless wire.length == 13 && fixed.challenges.map Prod.snd == [1,2,1,1,1,1] do
    throw (IO.userError "variable schedule")
  -- The first item stops after one step. Replace its second (padding)
  -- reply, even though neither verifier uses that value in its arithmetic.
  let forged : Protocol Input := wire.modify 6 (fun r => {r with function := fun _ _ => some [true]})
  unless ((forged.results (provider 1 none)).run ([],[])).toOption.map Prod.fst == some [some [false]] do
    throw (IO.userError "forged padding")
  IO.println "SPOT map and scan passed 20 cases inside live and fixed periods plus a forged inactive reply"

end Rounds.Examples.Batch
