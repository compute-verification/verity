import evidence.Examples.Rounds.Matrix
import evidence.Examples.Rounds.Composition
import verity.protocols.accounting.Attestation
import verity.protocols.accounting.memory.PoUS
import verity.protocols.accounting.memory.PoUB

namespace Rounds.Examples.Matrix
open Verity
open Verity.Matrix

def checkRead (i : Fin 2) (elapsed : Nat) (rows : Store.Data) (xs : List Message) :=
  (do
    let [q,r] := xs | none
    let clock : Store.Clocks := ⟨fun _ => elapsed,0,0,0⟩
    return Store.checkRead (Store.audit rows) clock i (← unpack 3 q) (← unpack 8 r) : Option Bool).getD false

def space : Protocol Input :=
  pous "P" "A" "V" 2 .witness .address .read
    (fun x q => do return List.ofFn (x (Store.address (← unpack 3 q))))
    (fun i elapsed => onStatement readStore (checkRead i elapsed))

def checkPass (times : Nat × Nat × Nat) (rows : Store.Data) (xs : List Message) :=
  (do
    let (start,boundary,received) := times
    let clock : Store.Clocks := ⟨fun _ => 0,start,boundary,received⟩
    let [s,r,q,o] := xs | none
    return Store.checkPass (Store.audit rows) clock (← unpack 8 s) (← unpack 146 r)
      (← unpack 1 q) (← unpack 32 o) : Option Bool).getD false

def bandwidth : Protocol Input :=
  poub "P" "A" "V" .witness .seed .position .pass
    (fun x s => do return List.ofFn (Store.receipts x (← unpack 8 s)).get)
    (fun q _ _ => some (List.ofFn q))
    (fun x s q => do
      let i := Store.plan (← unpack 8 s) (Store.position (← unpack 1 q))
      return List.ofFn (Store.opening x i).get)
    (fun times => onStatement readStore (checkPass times))

/-- The attester supplies one public table before either challenge.
    Both checks use that table. Only the verifier compares it with the declaration. -/
def memory : Except String (Protocol Input) := do
  let tests ← interleave [space,bandwidth] 1
  let probes ← (source "A" .stored store).connect 1 tests
  let same := verdict (I := Input) "V" [0,1] (onStatement readCommitments fun d xs => xs == [storeRoots d])
  (probes.under 1 ++ [same]).conjunction "V" 1

def checkTraffic (d : Commitments) (msg : Message) :=
  (unpack (Link.slots.length * 13 + 1) msg).any (Link.check (k := 12) d)

def traffic : Protocol Input :=
  network "N" "V" .traffic (fun obs => List.ofFn (Link.report obs).get) readCommitments
    checkTraffic

def combined (argument := proof) (publish := roots) := do
  period (I := Input) "V" (source "P" .witness publish) permitted argument
    [registration,← compute,← memory,traffic]

def coins (request : Input "V" Message) : Prop :=
  request = .stageOne ∨ request = .stageTwo

theorem issued : Challenges proof "V" coins := by
  simp [Challenges,proof,spot,frames,challenge,verdict,coins]

-- Forwarding registered rows is a distinct action from forwarding coins.
example : ¬Challenges registration "V" coins := by
  intro h
  simp [Challenges,registration,verdict] at h
  obtain ⟨k,hk,bad⟩ := h
  let isReg : Round Input → Bool
    | ⟨_,_,.ask .registration,_,_⟩ => true
    | _ => false
  have eq := congrArg isReg bad
  rcases hk with rfl | rfl <;> contradiction

def wrapped :=
  hide "P" "V" proof issued (fun i m => (i == 0) :: m) (disclose "P") 1

-- Everything below is a recorded example. No round receives this record.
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
    | .witness => pure <| some data
    | .registration => pure <| some x.reg
    | .stageOne => pure <| some (List.ofFn (sampleBits x.stageOne))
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

private def resultIs (g : Protocol Input) (x : Recording) (b : Bool) :=
  (g.results (supply x)).toOption == some [some [b]]

-- Execute each party's projection and compare the complete history.
private def projects (g : Protocol Input) : Bool := Id.run do
  let actions := ["P","V","A","N"].flatMap g.project
  let mut h : History := #[]
  for (r,i) in actions.mergeSort (fun a b => a.2 ≤ b.2) do
    if i != h.size then return false
    let .ok msg := r.run (supply {}) (fun j => h[j]?.join) | return false
    h := h.push msg
  return (g.run (supply {})).toOption == some h

private def samples (ok : Recording → Bool) : Bool :=
  (List.finRange 4).all fun i => [false,true].all fun b =>
    (List.finRange 4).all fun j => [0,173].all fun salt =>
      ok {stageOne := i, stageTwo := b, salt := bits salt, tile := j}

#guard
  wrapped.toOption.any fun f =>
    combined.toOption.any fun g =>
      (combined f).toOption.any fun q =>
        projects g && projects q &&
        samples fun x => resultIs g x true && resultIs q x true

-- Same proof and PoUW checks. A changed dependency map alone
-- invalidates accounting, even when it names the same set of tiles.
#guard
  let shifted := { batch with needs := fun i => [i + 1] }
  let run := do
    let c ← computeAccounting "V" work recognise shifted target
    period (I := Input) "V" (source "P" .witness roots) permitted proof [c]
  run.toOption.any fun g => resultIs g {} false

-- Pin when the verifier and each attester learn each input.
#guard
  combined.toOption.any fun g =>
    g.outputs == [36] && (g.known "N" g.length) == [6] &&
    [2,4].all (fun i => g[i]?.any (fun r => r.party == "V" && r.dependencies == [0])) &&
    [10,14,26].all (fun i => g[i]?.any (fun r => r.party == "A" && r.dependencies == [5])) &&
    g[12]?.any (fun r => r.dependencies == [7]) && g[13]?.any (fun r => r.dependencies == [9]) &&
    g[25]?.any (fun r => r.dependencies == [14,20]) &&
    g[29]?.any (fun r => r.dependencies == [5,14,20,25,27]) &&
    [10,14,17,20,25,26,27,28].all (fun i => !(g.known "V" g.length).contains i) &&
    !(g.known "P" g.length).contains 5 && !(g.known "A" g.length).contains 0

#guard
  combined.toOption.any fun g =>
    [Store.lateRead,Store.lateReceipt].all (fun clock => resultIs g {clock} false) &&
    [Link.late payload, Link.overflow payload, fun _ => []].all
      (fun network => resultIs g {network} false)

-- Changing only the second elapsed time leaves every prior message
-- unchanged. The second read is checked at index 30.
#guard
  combined.toOption.any fun g =>
    (g.run (supply {})).toOption.any fun a =>
      (g.run (supply {clock := Store.lateRead})).toOption.any fun b =>
        a.extract 0 30 == b.extract 0 30 &&
        a[30]?.join == some [true] && b[30]?.join == some [false]

-- Neither probe sees address zero and the bandwidth sample opens the
-- second half. The public store must still match the first operand.
#guard
  let changed : Store.Data := fun i => if i == 0 then bits 99 else data i
  let x : Recording := { memory := Store.audit changed }
  combined.toOption.any fun g =>
    (g.run (supply x)).toOption.any fun h =>
      [8,31,33].all (fun i => h[i]?.join == some [true]) &&
      [34,35,36].all (fun i => h[i]?.join == some [false]) &&
      resultIs g {reg := register (fun i => if i == 4 then bits 99 else data i)} false

-- Change Y[0] and the corresponding network recording. Either sample
-- can catch the change. An unsampled change can survive.
private def changedOutput (x : Store.Data) := (roots x).modify 128 (!·)

#guard
  let d := (unpack 192 (changedOutput data)).getD (fun _ => false)
  (combined proof changedOutput).toOption.any fun g =>
    samples fun x =>
      let checked := x.tile == 0 || (x.stageOne == 0 && x.stageTwo)
      resultIs g {x with network := Link.expected d} (!checked)

-- The bound is tight here. Change Y[0] and Y[1] and hold PoUW's
-- separate sample at tile 3. Two of eight SPOT pairs see an error.
#guard
  let changed := fun x => (changedOutput x).modify 144 (!·)
  let run := do
    period (I := Input) "V" (source "P" .witness changed) permitted proof [← compute]
  run.toOption.any fun g =>
    let pairs := (List.finRange 4).flatMap fun i => [false,true].map fun k =>
      ({stageOne := i, stageTwo := k, tile := 3} : Recording)
    pairs.countP (fun x => resultIs g x true) == target.maxUndetected &&
    pairs.all (fun x => resultIs g x (!(x.stageOne.val < 2 && x.stageTwo)))

-- The first proof frame is malformed or absent. All other branches finish.
#guard
  [some [true],none].all fun frame =>
    let broken := proof.modify 3 (fun _ => ⟨"P",[1,3],.none,fun _ _ => frame,false⟩)
    (combined broken).toOption.any fun g =>
      (g.run (supply {})).toOption.any fun h =>
        let verdict := frame.map fun _ => [false]
        [1,8,11,19,22,24,31,33,34,35].all (fun i => h[i]?.join == some [true]) &&
          h[21]? == some verdict && h[36]? == some verdict

-- An identical static request can receive a new measurement each period.
private def twoPeriods : Provider Input (StateT Bool (Except String)) :=
  fun {_ _} request => match request with
    | .pass => do
      let second ← get
      set true
      liftM (supply (if second then {clock := Store.lateReceipt} else {}) Input.pass)
    | other => liftM (supply {} other)

#guard
  wrapped.toOption.any fun f =>
    combined.toOption.any fun a => (combined f).toOption.any fun b =>
      (a.followedBy b).toOption.any fun q =>
        ((q.results twoPeriods).run false).toOption == some ([some [true],some [false]],true)

end Rounds.Examples.Matrix
