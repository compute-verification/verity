module

public import evidence.Examples.Rounds.Batch
public import evidence.Examples.Rounds.Dataflow
public import evidence.Examples.Rounds.Period
public import evidence.Examples.Rounds.Private

/-! Exercise the direct and recursive matrix period with the same recorded
    inputs. No round receives the whole recording. -/

@[expose] public section
set_option backward.privateInPublic true
set_option backward.privateInPublic.warn false
namespace Rounds.Examples.Matrix
open Verity Verity.Matrix

private def payload : Bits 192 := (unpack 192 (roots data)).getD (fun _ => false)

private structure Recording where
  stageOne : Fin 4 := 0
  stageTwo : Bool := false
  salt : Bits 8 := bits 173
  tile : Fin 4 := 3
  reg : Registration := register data
  memory : Store.Audit := Store.audit data
  clock : Store.Clocks := Store.onTime
  network : Link.Observation 12 := Link.expected payload

-- The same provider runs any interleaving, including recursive SPOT.
private def supply (x : Recording) : Provider Input (Except String) :=
  fun {_ _} request => match request with
    | .blind _ => pure (some [])
    | .witness => pure <| some data
    | .registration => pure <| some x.reg
    | .stageOne => pure <| some (firstBits x.stageOne)
    | .stageTwo => pure <| some [x.stageTwo]
    | .salt => pure <| some (List.ofFn x.salt)
    | .tile => pure <| some (List.ofFn (sampleBits x.tile))
    | .stored => pure <| some x.memory.registered
    | .address i => pure <| some (List.ofFn (x.memory.addressChallenge i))
    | .read i => pure <| some (x.clock.elapsed i)
    | .seed => pure <| some (List.ofFn x.memory.seed)
    | .position => pure <| some x.memory.position
    | .pass => pure <| some (x.clock.released,x.clock.boundary,x.clock.receiptTime)
    | .traffic => pure <| some x.network

private def resultIs (g : RoundList Input) (x : Recording) (b : Bool) :=
  (g.results (supply x)).toOption == some [some [b]]

private def evaluate (graph : Protocol (Local Input) (Fin 0) Unit) (x : Recording) :=
  (runFlow graph (supply x) (fun _ _ => throw "unexpected choice") Fin.elim0).map (· ())

-- The parties produce replies online. Neither path needs a history.
private def projects (graph : Protocol (Local Input) (Fin 0) Unit) (x : Recording) : IO Bool := do
  let out ← separate graph "V" [] (fun request => IO.ofExcept (supply x request)) Fin.elim0
  return (evaluate graph x).toOption == some (out ())

private def samples (ok : Recording → Bool) : Bool :=
  (List.finRange 4).all fun i => [false,true].all fun b =>
    (List.finRange 4).all fun j => [0,173].all fun salt =>
      ok {stageOne := i, stageTwo := b, salt := bits salt, tile := j}

-- An identical static request can receive a new measurement each period.
private def twoPeriods : Provider Input (StateT Bool (Except String)) :=
  fun {_ _} request => match request with
    | .pass => do
      let second ← get
      set true
      liftM (supply (if second then {clock := Store.lateReceipt} else {}) Input.pass)
    | other => liftM (supply {} other)

private def check (label : String) (ok : Bool) : IO Unit := do
  unless ok do throw (IO.userError label)

private def changedOutput (x : Store.Data) := (roots x).modify 128 (!·)

private def exercise (label : String) (argument : Protocol (Local Input) (Fin 1) Unit) : IO Unit := do
  let .ok graph := combinedGraph argument | throw (IO.userError "period graph")
  for x in [{}, {clock := Store.lateRead}, {network := fun _ => []}] do
    check s!"{label} projection" (← projects graph x)
  check s!"{label} honest samples" (samples fun x => (evaluate graph x).toOption == some (some [true]))
  -- Change Y[0] and the corresponding network recording. Either sample
  -- can catch the change. An unsampled change can survive.
  let .ok altered := combinedGraph argument changedOutput | throw (IO.userError "changed output build")
  let d := (unpack 192 (changedOutput data)).getD (fun _ => false)
  check s!"{label} changed result" (samples fun x =>
    let checked := x.tile == 0 || (x.stageOne == 0 && x.stageTwo)
    (evaluate altered {x with network := Link.expected d}).toOption == some (some [!checked]))
  IO.println s!"Round {label} passed projection, 64 honest runs and 64 changed-result cases"

def runChecks : IO Unit := do
  Rounds.Examples.Flow.exercise
  Rounds.Examples.Batch.exercise
  Rounds.Examples.Declaration.exercise
  Rounds.Examples.Private.exercise
  let .ok g := combined | throw (IO.userError "direct build")
  let .ok recursive := wrapped | throw (IO.userError "recursive graph")
  exercise "direct" proofGraph
  exercise "recursive" recursive

  -- Same proof and product checks. A changed dependency map alone
  -- invalidates accounting, even when it names the same set of tiles.
  let shifted := { design with stageOne := fun i => [i + 1] }
  let .ok c := computeAccounting "V" work recognise shifted threshold | throw (IO.userError "shifted batch")
  let .ok moved := (period (I := Input) "V" (Protocol.source "P" .witness roots) permitted proofGraph [c]).bind lower
    | throw (IO.userError "shifted period")
  check "changed dependencies" (resultIs moved {} false)

  -- Pin when the verifier and each attester learn each input.
  check "message visibility" (
    g.outputs == [36] && (g.known "N" g.length) == [6] &&
    [2,4].all (fun i => g[i]?.any (fun r => r.party == "V" && r.dependencies == [0])) &&
    [10,14,26].all (fun i => g[i]?.any (fun r => r.party == "A" && r.dependencies == [5])) &&
    g[12]?.any (fun r => r.dependencies == [7]) && g[13]?.any (fun r => r.dependencies == [9]) &&
    g[25]?.any (fun r => r.dependencies == [14,20]) &&
    g[29]?.any (fun r => r.dependencies == [5,14,20,25,27]) &&
    [10,14,17,20,25,26,27,28].all (fun i => !(g.known "V" g.length).contains i) &&
    !(g.known "P" g.length).contains 5 && !(g.known "A" g.length).contains 0)

  check "late memory reply" ([Store.lateRead,Store.lateReceipt].all (fun clock => resultIs g {clock} false))
  check "late, overflowing or absent traffic" (
    [Link.late payload, Link.overflow payload, fun _ => []].all fun network => resultIs g {network} false)

  -- Changing only the second elapsed time leaves every prior message unchanged.
  let a ← IO.ofExcept (g.run (supply {}))
  let b ← IO.ofExcept (g.run (supply {clock := Store.lateRead}))
  check "second read" (a.extract 0 30 == b.extract 0 30 &&
    a[30]?.join == some [true] && b[30]?.join == some [false])

  -- Neither probe sees address zero and the bandwidth sample opens the
  -- second half. The public store must still match the first operand.
  let changed : Store.Data := fun i => if i == 0 then bits 99 else data i
  let h ← IO.ofExcept (g.run (supply {memory := Store.audit changed}))
  check "unsampled store byte" ([8,31,33].all (fun i => h[i]?.join == some [true]) &&
    [34,35,36].all (fun i => h[i]?.join == some [false]))
  check "registration" (resultIs g {reg := register (fun i => if i == 4 then bits 99 else data i)} false)

  -- Change Y[0] and Y[1] and hold the separate product sample at tile 3.
  -- Two of eight SPOT pairs see an error.
  let changeTwo := fun x => (changedOutput x).modify 144 (!·)
  let .ok accounting := compute | throw (IO.userError "compute accounting")
  let .ok run := (period (I := Input) "V" (Protocol.source "P" .witness changeTwo) permitted proofGraph [accounting]).bind lower
    | throw (IO.userError "sampling period")
  let pairs := (List.finRange 4).flatMap fun i => [false,true].map fun k =>
    ({stageOne := i, stageTwo := k, tile := 3} : Recording)
  check "sampling bound" (pairs.countP (fun x => resultIs run x true) == threshold.error.allowance pairs.length &&
    pairs.all (fun x => resultIs run x (!(x.stageOne.val < 2 && x.stageTwo))))

  -- The first proof frame is malformed or absent. All other branches finish.
  for frame in [some [true],none] do
    let broken := proof.modify 3 (fun _ => ⟨"P",[1,3],.none,fun _ _ => frame,false⟩)
    let .ok graph := (Protocol.ofRounds 1 broken).bind (fun a => combinedGraph a) | throw (IO.userError "broken proof graph")
    let .ok branch := lower graph | throw (IO.userError "broken proof schedule")
    check "aborted graph" (← projects graph {})
    let replies ← IO.ofExcept (branch.run (supply {}))
    let verdict := frame.map fun _ => [false]
    check "independent branches" (
      (evaluate graph {}).toOption == some verdict &&
      [1,8,11,19,22,24,31,33,34,35].all (fun i => replies[i]?.join == some [true]) &&
      replies[21]? == some verdict && replies[36]? == some verdict)

  let .ok first := combinedGraph | throw (IO.userError "period one")
  let .ok second := combinedGraph recursive | throw (IO.userError "period two")
  let both := (Verity.Dataflow.Program.ret fun b : Bool => if b then .inr () else .inl (.inr ())).comp
    ((second.rewire Sum.inl).withInput.comp first.withInput)
  let run := runFlow both twoPeriods (fun _ _ => throw "unexpected choice") Fin.elim0
  let .ok (answers,true) := run.run false | throw (IO.userError "missing observation")
  check "fresh measurement each period" (answers false == some [true] && answers true == some [false])
  IO.println "Round passed routing, accounting, sampling, abort and two-period checks"

end Rounds.Examples.Matrix
