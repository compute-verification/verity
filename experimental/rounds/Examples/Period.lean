import rounds.Examples.Matrix
import rounds.Examples.Composition

namespace Rounds.Examples.Matrix
open Verity hiding Message
open Verity.Matrix

def space : Protocol Input :=
  pous "P" "A" "V" 2
    (fun _ x => do
      let .address q := x | none
      return List.ofFn q)
    (fun x q => do return List.ofFn (x (Store.address (← unpack 3 q))))
    (fun i x q r => (do
      let .read rows elapsed := x | none
      let clock : Store.Clocks := ⟨fun _ => elapsed,0,0,0⟩
      return Store.checkRead (Store.audit rows) clock i (← unpack 3 q) (← unpack 8 r) : Option Bool).getD false)

def bandwidth : Protocol Input :=
  poub "P" "A" "V" (fun x => do
      let .seed s := x | none
      return List.ofFn s)
    (fun x s => do return List.ofFn (Store.receipts x (← unpack 8 s)).get)
    (fun x _ _ => do
      let .position q := x | none
      return List.ofFn q)
    (fun x s q => do
      let i := Store.plan (← unpack 8 s) (Store.position (← unpack 1 q))
      return List.ofFn (Store.opening x i).get)
    (fun x xs => (do
      let .pass rows start boundary received := x | none
      let clock : Store.Clocks := ⟨fun _ => 0,start,boundary,received⟩
      let [s,r,q,o] := xs | none
      return Store.checkPass (Store.audit rows) clock (← unpack 8 s) (← unpack 146 r)
        (← unpack 1 q) (← unpack 32 o) : Option Bool).getD false)

def traffic : Protocol Input :=
  network "N" "V" (fun obs => List.ofFn (Link.report obs).get)
    (fun _ d msg => (do
      return Link.check (k := 12) (← unpack 192 d)
        (← unpack (Link.slots.length * 13 + 1) msg) : Option Bool).getD false)

def combined (argument := proof) (publish := roots) :=
  period (I := Input) "V" (source "P" publish) permitted argument
    [registration,work,space.under 1,bandwidth.under 1,traffic]

theorem issued : Challenges proof "V" coins := by
  simp [Challenges,proof,spot,flock,challenge,test]

-- Forwarding registered rows is a distinct action from forwarding coins.
example : ¬Challenges registration "V" coins := by
  intro h
  simp [Challenges,registration,test] at h
  have bad := h (VerifierInput.registration (register data))
  contradiction

def wrapped :=
  hide "P" "V" proof issued (fun i m => (i == 0) :: m) (disclose "P" "V") 1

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

-- Align a party's values with its own rounds inside one child. Gaps
-- preserve the child's order when we weave several children together.
private def turns (p : Party) (g : Protocol Input) (values : List (Input p)) :=
  let indices := (g.project p).map Prod.snd
  if indices.length != values.length then [] else
  let pairs := indices.zip values
  (List.range g.length).map fun i => pairs.lookup i

private def verifier (f : Protocol Input) (x : Recording) : List VerifierInput :=
  let first := List.ofFn (sampleBits x.stageOne)
  let pick := List.ofFn (sampleBits x.tile)
  (weave [
    [some .unit],
    turns "V" f [.challenge first,.challenge [x.stageTwo],.unit],
    turns "V" registration [.registration x.reg,.unit],
    turns "V" work [.challenge (List.ofFn x.salt),.challenge pick,.unit],
    turns "V" space [.unit], turns "V" bandwidth [.unit], turns "V" traffic [.unit]
  ]).reduceOption ++ [.unit]

private def reads (x : Recording) : List MemoryInput :=
  (List.finRange 2).flatMap (fun i =>
    [.address (x.memory.addressChallenge i),.read x.memory.registered (x.clock.elapsed i)]) ++ [.unit]

private def pass (x : Recording) : List MemoryInput :=
  [.seed x.memory.seed,.position x.memory.position,
   .pass x.memory.registered x.clock.released x.clock.boundary x.clock.receiptTime]

private def memory (x : Recording) : List MemoryInput :=
  (weave [
    turns "A" registration [.registration x.memory.registered],
    turns "A" space (reads x), turns "A" bandwidth (pass x)
  ]).reduceOption

private def supply (g f : Protocol Input) (x : Recording) (p : Party) : List (Input p) := by
  unfold Input
  split
  · exact List.replicate (g.project "P").length data
  · exact verifier f x
  · exact memory x
  · exact [x.network]
  · exact []

private def resultIs (g f : Protocol Input) (x : Recording) (b : Bool) :=
  (g.results (supply g f x)).toOption == some [some [b]]

-- Run each projection on its own inputs and compare every result.
private def projects (g : Protocol Input) (inputs : ∀ p, List (Input p)) : Bool := Id.run do
  let actions := ["P","V","A","N"].flatMap fun p =>
    ((g.project p).zip (inputs p)).map fun ((r,i),x) => (i,r.eval x)
  let mut h : History := #[]
  for (i,act) in actions.mergeSort (fun a b => a.1 ≤ b.1) do
    if i != h.size then return false
    h := h.push (act fun j => h[j]?.join)
  return (g.run inputs).toOption == some h

private def samples (ok : Recording → Bool) : Bool :=
  (List.finRange 4).all fun i => [false,true].all fun b =>
    (List.finRange 4).all fun j => [0,173].all fun salt =>
      ok {stageOne := i, stageTwo := b, salt := bits salt, tile := j}

#guard
  wrapped.toOption.any fun f =>
    combined.toOption.any fun g =>
      (combined f).toOption.any fun q =>
        projects g (supply g proof {}) && projects q (supply q f {}) &&
        samples fun x => resultIs g proof x true && resultIs q f x true

-- Pin when the verifier and each attester learn each input.
#guard
  combined.toOption.any fun g =>
    g.outputs == [32] && (g.known "N" g.length) == [7] &&
    [2,4].all (fun i => g[i]?.any (fun r => r.party == "V" && r.inputs == [0])) &&
    g[14]?.any (fun r => r.inputs == [8]) && g[16]?.any (fun r => r.inputs == [10]) &&
    g[18]?.any (fun r => r.inputs == [6,12]) &&
    [5,6,11,12,18,21,22,25].all (fun i => !(g.known "V" g.length).contains i)

#guard
  combined.toOption.any fun g =>
    [Store.lateRead,Store.lateReceipt].all (fun clock => resultIs g proof {clock} false) &&
    [Link.late payload, Link.overflow payload, fun _ => []].all
      (fun network => resultIs g proof {network} false)

-- Changing only the second elapsed time leaves every prior message
-- unchanged. The second read is checked at index 28.
#guard
  combined.toOption.any fun g =>
    (g.run (supply g proof {})).toOption.any fun a =>
      (g.run (supply g proof {clock := Store.lateRead})).toOption.any fun b =>
        a.extract 0 28 == b.extract 0 28 &&
        a[28]?.join == some [true] && b[28]?.join == some [false]

-- A different registration can survive both memory samples. Comparing
-- the registered rows catches the difference at address 4.
#guard
  let changed : Store.Data := fun i => if i == 4 then bits 99 else data i
  let x : Recording := { memory := { Store.audit changed with position := fun _ => true } }
  combined.toOption.any fun g =>
    (g.run (supply g proof x)).toOption.any fun h =>
      h[29]?.join == some [true] && h[31]?.join == some [true] && h[15]?.join == some [false] &&
      h[32]?.join == some [false] && resultIs g proof {reg := register changed} false

-- Change Y[0] and the corresponding network recording. Either sample
-- can catch the change. An unsampled change can survive.
private def changedOutput (x : Store.Data) := (roots x).modify 128 (!·)

#guard
  let d := (unpack 192 (changedOutput data)).getD (fun _ => false)
  (combined proof changedOutput).toOption.any fun g =>
    samples fun x =>
      let checked := x.tile == 0 || (x.stageOne == 0 && x.stageTwo)
      resultIs g proof {x with network := Link.expected d} (!checked)

-- The first proof frame is malformed or absent. All other branches finish.
#guard
  [some [true],none].all fun frame =>
    let broken := proof.modify 3 (fun _ => ⟨"P",[1,3],fun _ _ => frame,false⟩)
    (combined broken).toOption.any fun g =>
      (g.run (supply g broken {})).toOption.any fun h =>
        let verdict := frame.map fun _ => [false]
        [1,13,15,24,29,31].all (fun i => h[i]?.join == some [true]) &&
          h[27]? == some verdict && h[32]? == some verdict

-- Two periods can use different proof structures and different readings.
#guard
  wrapped.toOption.any fun f =>
    combined.toOption.any fun a => (combined f).toOption.any fun b =>
      (a.followedBy b).toOption.any fun q =>
        let inputs := fun p => supply a proof {} p ++ supply b f {stageOne := 3,clock := Store.lateReceipt} p
        (q.results inputs).toOption == some [some [true],some [false]]

end Rounds.Examples.Matrix
