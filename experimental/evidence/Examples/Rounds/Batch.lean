module

public import Std.Sync.Mutex
public import evidence.Examples.Rounds.Parties
public import evidence.Examples.Rounds.Disclosure
public import evidence.Examples.Rounds.Composition
public import verity.protocols.proof.SPOT
public import verity.circuits.Repeat
public import verity.protocols.accounting.compute.Compute
public import verity.protocols.proof.Normalize
public import verity.runtime.Runtime
public import evidence.Reference.Fixed
public import verity.protocols.accounting.Attestation
meta import evidence.Examples.Rounds.Parties
meta import evidence.Examples.Rounds.Disclosure
meta import evidence.Examples.Rounds.Composition
meta import verity.protocols.proof.SPOT
meta import verity.circuits.Repeat
meta import verity.protocols.accounting.compute.Compute
meta import verity.protocols.proof.Normalize
meta import verity.runtime.Runtime
meta import evidence.Reference.Fixed
meta import verity.protocols.accounting.Attestation

/-! Control-flow test. A second sample selects one or two statements.
    The first takes one step and the second two. Each step must flip its
    carry. This is a transparent argument for testing, with no Flock imports. -/

@[expose] public section
set_option backward.privateInPublic true
set_option backward.privateInPublic.warn false
set_option autoImplicit false
namespace Rounds.Examples.Batch
open Verity Verity.Dataflow

inductive Input : Inputs where
  | blind (i : Nat) : Input "P" Message
  | report : Input "A" Message
  | start : Input "P" Message
  | middle : Input "P" Unit
  | first : Input "V" Message
  | second : Input "V" Message
  | value (i j : Nat) : Input "P" Bool
  | coin (i j : Nat) : Input "V" Message

private abbrev Argument (X Y : Type) := Protocol (Send Input "P" "V") X Y

private def turn (i j : Nat) : Argument (Fin 1 ⊕ Empty) (Fin 2) :=
  .letOp (.action (n := 1) (.prover 1 (.value i j) fun flip xs =>
    some (if flip then (xs 0).map (!·) else xs 0))) (fun _ => .inl 0) <|
  .letOp (.action (n := 1) (.verifier (.coin i j,1))) (fun _ => .inr ()) <|
  .ret fun k => if k.val == 0 then .inl (.inr ()) else .inr ()

private def argument (i : Fin 2) : Argument (Fin 1) (Fin 1) :=
  let steps := Protocol.scanActive 2 (fun _ : Fin 1 => (0 : Fin 1))
    (fun xs => some (if xs 0 == [true] then 2 else 1))
    (fun _ => 0) (fun _ => Empty.elim) (fun j => turn i j) []
  Verity.Dataflow.Program.comp (.letOp (.compute (n := 1) (WireFn.single fun xs => [xs 0 == [true]]))
    (fun _ => .inr 0) (.ret fun _ => .inr ())) steps.withInput

-- The four raw second challenges request 0, 1, 2 or 3 children.
-- The empty group is legitimate. Three children exceed capacity two.
private def design : SPOT.Table Bool Nat Unit :=
  ⟨[false,true],List.range 4,fun _ => [()],fun _ => 3,
    fun _ n _ => (List.finRange 3).take n⟩

private def commit (_ : Unit) (a : Bool) (parents : List Unit) : Option Message :=
  if parents == [()] then some [a] else none

private def encode (_ t : Message) (a : Bool) (_ : Unit) (k : Nat) : Option Message :=
  if t == [a] then some [k != 0] else none

private def proof : Argument (Fin 1) Unit :=
  spot .middle (.first,1) (.second,2) 1 commit
    (fun d => if d == [true] then some design.sampler else none)
    (SPOT.Table.lookup design.first) (SPOT.Table.lookup design.second) encode 2 argument

private def graph : Argument (Fin 0) Unit :=
  .step (n := 0) (.prover 1 .start fun x _ => some x) #v[] proof

-- The period requires a decision from V. The inner check is a pure
-- expression on the shared transcript, so give its result to V here.
open scoped Verity.Dataflow.Program in
private def liveProof : Protocol (Local Input) (Fin 1) Unit :=
  Protocol.direct proof ≫ .letOp (.action (n := 1) (.all "V")) (fun _ => ()) (.ret Sum.inr)

private def withReport (arg : Protocol (Local Input) (Fin 1) Unit) : Except String (Protocol (Local Input) (Fin 0) Unit) :=
  period "V" (Protocol.source "P" .start id) (· == [true]) arg
    [network "A" "V" .report id some (· == ·)]

private def fixed := Normalize.schedule graph
private abbrev Log := List (Nat × Nat)
private abbrev Test := StateT (Log × Log) (Except String)

private def provider (size : Nat) (changed : Option (Nat × Nat)) (first := false) : Provider Input Test :=
  fun {_ _} request => match request with
    | .report | .start => pure (some [true])
    | .first => pure (some [first])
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
  let provide : Provider Input Test := provider size changed false
  let (out, (direct,coins)) ← (runFlow (Protocol.direct graph) provide (fun _ _ => pure ()) Fin.elim0).run ([],[])
  -- Embed the live argument in a multi-party graph. The attester
  -- never learns which arm ran. Only the argument needs normalization.
  let .ok live := withReport liveProof | throw "live period"
  if (lower live).toOption.isSome then throw "scheduled an unresolved branch"
  let deliver := fun (parties : List Party) (_ : Option Bool) => (do
    if parties.contains "A" then throw "attester learned a sampling decision" : Test Unit)
  let (answer,inputs) ← (runFlow live provide deliver Fin.elim0).run ([],[])
  unless answer () == out () && inputs == (direct,coins) do throw "live period disagreed"
  let prepared := normalize proof
  let .ok outer := proof |> recurse Input.blind (fun i m _ => (i == 0) :: m) (discloseGraph "P" "V")
    | throw "graph recursion"
  let (hist, (replies,issued)) ← (runFixed graph provide Fin.elim0).run ([],[])
  let reference ← (fixed.protocol.run provide).run ([],[])
  unless reference == (hist,replies,issued) do throw "incremental history or request changed"
  let ys := fixed.protocol.outputs.map fun i => hist[i]?.join
  for child in [prepared,outer] do
    let .ok combined := withReport child | throw "fixed period"
    let (actual,requests) ← (runFlow combined provide
      (fun _ _ => throw "unresolved branch") Fin.elim0).run ([],[])
    unless [actual ()] == ys && requests == (replies,issued) do throw "fixed period disagreed"
  let .ok a := conceal "P" "V" fixed.protocol (fixed.verifierRounds (by decide)) .blind (fun _ m _ => m) | throw "concealment"
  let .ok wrapped := recurseList a (disclose "P" "V") | throw "recursion"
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
  let expected := size ≤ 2 && !(changed.any used.contains)
  unless (out () == some [true]) == expected && (ys == [some [true]]) == expected do
    throw "different batch verdict"

-- Both positions need the same parent. Its second child is incorrect.
-- The table reverses the first bit, so echoing raw coins fails the check.
-- Change just the second weights and enumerate both raw challenges.
private def weighted (weights : List Nat) (expected : Nat) : Except String Unit := do
  let s : SPOT.Table Bool Nat Unit :=
    ⟨[true,false],weights,fun _ => [()],fun _ => 2,fun _ n _ => (List.finRange 2).take n⟩
  -- Isolate sampling. The work check here tests only the nomination list.
  let build := fun error width (n : Nat) (arg : Fin n → Argument (Fin 1) (Fin 1)) =>
    computeWithSpot (I := Input) (p := "P") (v := "V") s ⟨1,⟨error,8⟩⟩
      (fun ps => policyCheck "V" (fun _ => ps == [true,false]))
      (fun d chosen => d == [true] && chosen.second == weights)
      Input.middle (.first,1) (.second,width) 1 commit encode n arg
  let .ok (proof,work) := build expected 2 2 argument | throw "weighted pair"
  if (build (expected-1) 2 2 argument).toOption.isSome || (build expected 1 2 argument).toOption.isSome then
    throw "accepted an unattainable target or mismatched challenge width"
  if (build expected 2 0 Fin.elim0).toOption.isSome ||
      (build expected 2 1 (fun _ => argument 0)).toOption.isSome then
    throw "accepted a schedule too short for a possible sample"
  let scheduled := normalize proof
  let .ok fixed := period (I := Input) "V" (Protocol.source "P" .start id) (· == [true]) scheduled [work]
    | throw "weighted period"
  let mut accepted := 0
  for a in [false,true] do
    for r in [:4] do
      let provide : Provider Input Test := provider r (some (1,0)) a
      let (out,_) ← (runFlow (Protocol.direct proof) provide (fun _ _ => pure ())
        (fun _ => some [true])).run ([],[])
      let (result,_) ← (runFlow fixed provide (fun _ _ => pure ())
        Fin.elim0).run ([],[])
      unless result () == out () do throw "weighted replay"
      if result () == some [true] then accepted := accepted + 1
  unless accepted == expected && accepted == Compute.maxUndetected s 1 do throw "weighted coverage"

-- Distinct parents, a repeated child, and a missing encoding.
#guard
  let s : SPOT.Table Unit Unit Bool :=
    ⟨[()],[()],fun _ => [true,false],fun _ => 2,
      fun _ _ b => if b then [1,1] else [0]⟩
  let ask := fun x y encode => spotRequests (fun _ => some s.sampler)
    (SPOT.Table.lookup s.first) (SPOT.Table.lookup s.second) encode none [] x [] y
  let encode := fun _ _ _ b k => some [b,k == 1]
  !s.fits 2 && s.fits 3 && ask [] [] encode == some [[true,true],[true,true],[false,false]] &&
    (ask [] [] fun _ _ _ b _ => if b then some [] else none).isNone &&
    (ask [false] [] encode).isNone && (ask [] [true] encode).isNone

-- The last child of a million groups reads the preceding scan result.
-- Both the partition and the query use arithmetic on the selected indices.
#guard
  let p := Repeat.grouped 1 1000000 2
  let d := Repeat.scan (Op := fun _ => Unit) (a := 1) (u := 1) (count := 1000000 * 2)
    (fun _ => ()) (fun j _ => ⟨j.val,by omega⟩)
  let s : SPOT.SamplingDesign (Fin 1000000) (Fin 2) p.children :=
    .joint (fun b => [b]) (fun b k => some [⟨b,k⟩])
  let ms := s.statements 999999 1 fun b k => do
    let leaf ← d.query [(SPOT.Partition.index b (width := 2) k).val]
    return [leaf.inputs.map Fin.val == [1999999],leaf.outputs.map Fin.val == [2000000]]
  ms == some [[true,true]]

-- A child of an unselected parent must refuse. In particular, a bad
-- selection must never become a successful empty sample.
#guard
  let s : SPOT.SamplingDesign Bool Bool (fun _ : Bool => 1) :=
    .joint (fun b => [b]) (fun _ r => some [⟨r,0⟩])
  (s.stageTwo false true).isNone && (s.stageTwo true true).isSome &&
    SPOT.batch 2 [[true,false],[false,true]] == some [true,false,false,true] &&
    (SPOT.batch 2 [[true],[false,true]]).isNone && (SPOT.batch 0 [[]]).isNone

-- An outer verifier must not read an opening, even via a local expression.
private def readOpening (indirect : Bool) : Protocol.Outer Input := fun s w _ =>
  if indirect then
    .letOp (.compute (n := w) (K := Fin w) (fun xs => .pure xs)) Sum.inr <|
      .letOp (.action (n := s+w) (.test "V" fun _ => true))
        (Fin.addCases (fun i => .inl (.inl i)) Sum.inr) (.ret Sum.inr)
  else
    .letOp (.action (n := s+w) (.test "V" fun _ => true)) (Fin.addCases Sum.inl Sum.inr) (.ret Sum.inr)

private def openings : Except String Unit := do
  let .ok a := fixed.conceal .blind (fun i m coins => (i == 0) :: (m ++ coins))
    | throw "concealing fixed argument"
  let detached : Protocol.Outer Input := fun _ _ _ =>
    .letOp (.action (n := 0) (.test "V" fun _ => true)) Fin.elim0 (.ret Sum.inr)
  for bad in [readOpening false, readOpening true, detached] do
    if (a.recurse bad).toOption.isSome then throw "unscoped outer verifier"
  let (out,_) ← (runFlow a.body (provider 2 none false)
    (fun _ _ => throw "unresolved branch") Fin.elim0).run ([],[])
  let some s := (List.ofFn fun i => out (.inl i)).mapM id | throw "missing statement"
  let some w := (List.ofFn fun i => out (.inr i)).mapM id | throw "missing opening"
  unless a.check s w && !a.check s.dropLast w && !a.check s w.dropLast &&
      !a.check (s.set 0 []) w && !a.check s (w.set 0 [false]) && !a.check s (w.set 1 [true]) do
    throw "outer statement, reply or blinding changed"

  -- The first active child aborts. Its commitment and the next challenge
  -- are unavailable, but a later independent report must still be requested.
  let .ok wrapped := a.recurse (discloseGraph "P" "V") | throw "outer argument"
  let observed := Verity.Dataflow.Program.comp (.letOp (.action (.source "A" .report id)) Fin.elim0
    (.ret (O := Bool) fun b => if b then .inr () else .inl (.inr ()))) wrapped.withInput
  let abort : Provider Input Test := fun {_ _} req => match req with
    | .value 0 0 => pure none
    | .blind i => do
      if i ≥ 2 then throw "blinding after abort"
      return some []
    | other => provider 2 none false other
  let (answers,(_,coins)) ← (runFlow observed abort
    (fun _ _ => throw "unresolved branch") Fin.elim0).run ([],[])
  unless (answers false).isNone && answers true == some [true] && coins.isEmpty do
    throw "abort crossed graph scopes"

-- The same actor code handles dynamic choices, padding and an outer map.
private def projected : IO Unit := do
  let .ok outer := proof |> recurse Input.blind (fun _ m _ => m) (discloseGraph "P" "V")
    | throw (IO.userError "graph recursion")
  for child in [liveProof,outer] do
    let .ok g := withReport child | throw (IO.userError "period")
    for size in [:4] do
      for changed in [none,some (0,0),some (1,1)] do
        let log ← Std.Mutex.new ([],[])
        let provide : Provider Input IO := fun {_ _} req => log.atomically do
          let (x,events) ← IO.ofExcept ((provider size changed false req).run (← get))
          set events
          return x
        let (out,expected) ← IO.ofExcept ((runFlow g
          (provider size changed false) (fun _ _ => pure ()) Fin.elim0).run ([],[]))
        let actual ← separate g "V" ["P"] provide Fin.elim0
        unless actual () == out () && (← log.atomically get) == expected do
          throw (IO.userError "projected steps changed the verdict or request order")

def exercise : IO Unit := do
  projected
  IO.ofExcept openings
  IO.ofExcept (weighted [1,1,1,2] 6)
  IO.ofExcept (weighted [1,2,2,2] 2)
  IO.println "SPOT weighted groups: 6/8 and 2/8 positive, matching both coverage bounds"
  for size in [:4] do
    for changed in [none, some (0,0), some (0,1), some (1,0), some (1,1)] do
      IO.ofExcept (run size changed)
  let wire := fixed.protocol
  unless wire.length == 13 && fixed.challenges.map Prod.snd == [1,2,1,1,1,1] do
    throw (IO.userError "variable schedule")
  -- The first item stops after one step. Replace its second (padding)
  -- reply, even though neither verifier uses that value in its arithmetic.
  -- The same prefix can precede distinct replies. The function supplied
  -- by the caller can also abort, leaving all later positions absent.
  for answer in [none, some [true]] do
    let reply := fun (i : Nat) (r : Round Input) xs =>
      if i == 6 then pure answer else r.respond (provider 1 none false) xs
    let actual ← IO.ofExcept ((interactFixed graph Fin.elim0 reply).run ([],[]))
    let expected ← IO.ofExcept ((wire.interact reply).run ([],[]))
    unless actual == expected do throw (IO.userError "overridden reply changed")
  let forged : RoundList Input := wire.modify 6 (fun r => {r with function := fun _ _ => some [true]})
  unless ((forged.results (provider 1 none false)).run ([],[])).toOption.map Prod.fst == some [some [false]] do
    throw (IO.userError "forged padding")
  IO.println "SPOT map and scan passed 20 cases inside live and fixed periods plus a forged inactive reply"

end Rounds.Examples.Batch
