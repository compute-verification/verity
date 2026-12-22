import evidence.Examples.Rounds.Matrix
import evidence.Examples.Rounds.Composition
import verity.protocols.accounting.memory.PoUS
import verity.protocols.accounting.memory.PoUB

namespace Rounds.Examples.Matrix
open Verity hiding Message
open Verity.Matrix

def space : Protocol Input :=
  pous "P" "A" "V" 2 .witness .address .read
    (fun x q => do return List.ofFn (x (Store.address (← unpack 3 q))))
    (fun i (rows,elapsed) q r => (do
      let clock : Store.Clocks := ⟨fun _ => elapsed,0,0,0⟩
      return Store.checkRead (Store.audit rows) clock i (← unpack 3 q) (← unpack 8 r) : Option Bool).getD false)

def bandwidth : Protocol Input :=
  poub "P" "A" "V" .witness .seed .position .pass
    (fun x s => do return List.ofFn (Store.receipts x (← unpack 8 s)).get)
    (fun q _ _ => some (List.ofFn q))
    (fun x s q => do
      let i := Store.plan (← unpack 8 s) (Store.position (← unpack 1 q))
      return List.ofFn (Store.opening x i).get)
    (fun (rows,start,boundary,received) xs => (do
      let clock : Store.Clocks := ⟨fun _ => 0,start,boundary,received⟩
      let [s,r,q,o] := xs | none
      return Store.checkPass (Store.audit rows) clock (← unpack 8 s) (← unpack 146 r)
        (← unpack 1 q) (← unpack 32 o) : Option Bool).getD false)

def traffic : Protocol Input :=
  network "N" "V" .traffic (fun obs => List.ofFn (Link.report obs).get)
    (fun d msg => (do
      return Link.check (k := 12) (← unpack 192 d)
        (← unpack (Link.slots.length * 13 + 1) msg) : Option Bool).getD false)

def combined (argument := proof) (publish := roots) := do
  period (I := Input) "V" (source "P" .witness publish) permitted argument
    [registration,← compute,space.under 1,bandwidth.under 1,traffic]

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
    | .stored => pure <| some (register x.memory.registered)
    | .address i => pure <| some (List.ofFn (x.memory.addressChallenge i))
    | .read i => pure <| some (x.memory.registered,x.clock.elapsed i)
    | .seed => pure <| some (List.ofFn x.memory.seed)
    | .position => pure <| some x.memory.position
    | .pass => pure <| some (x.memory.registered,x.clock.released,x.clock.boundary,x.clock.receiptTime)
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
    g.outputs == [34] && (g.known "N" g.length) == [7] &&
    [2,4].all (fun i => g[i]?.any (fun r => r.party == "V" && r.dependencies == [0])) &&
    g[14]?.any (fun r => r.dependencies == [8]) && g[16]?.any (fun r => r.dependencies == [10]) &&
    g[18]?.any (fun r => r.dependencies == [6,12]) &&
    g[24]?.any (fun r => r.dependencies == [0,4,10,16,20]) &&
    g[31]?.any (fun r => r.dependencies == [24,28]) &&
    [5,6,11,12,18,21,22,25].all (fun i => !(g.known "V" g.length).contains i)

#guard
  combined.toOption.any fun g =>
    [Store.lateRead,Store.lateReceipt].all (fun clock => resultIs g {clock} false) &&
    [Link.late payload, Link.overflow payload, fun _ => []].all
      (fun network => resultIs g {network} false)

-- Changing only the second elapsed time leaves every prior message
-- unchanged. The second read is checked at index 29.
#guard
  combined.toOption.any fun g =>
    (g.run (supply {})).toOption.any fun a =>
      (g.run (supply {clock := Store.lateRead})).toOption.any fun b =>
        a.extract 0 29 == b.extract 0 29 &&
        a[29]?.join == some [true] && b[29]?.join == some [false]

-- A different registration can survive both memory samples. Comparing
-- the registered rows catches the difference at address 4.
#guard
  let changed : Store.Data := fun i => if i == 4 then bits 99 else data i
  let x : Recording := { memory := { Store.audit changed with position := fun _ => true } }
  combined.toOption.any fun g =>
    (g.run (supply x)).toOption.any fun h =>
      h[30]?.join == some [true] && h[33]?.join == some [true] && h[15]?.join == some [false] &&
      h[34]?.join == some [false] && resultIs g {reg := register changed} false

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
        [1,13,15,24,28,30,31,33].all (fun i => h[i]?.join == some [true]) &&
          h[27]? == some verdict && h[34]? == some verdict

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
