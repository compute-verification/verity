import rounds.Examples.Matrix
import rounds.Examples.Composition

namespace Rounds.Examples.Matrix
open Verity hiding Message
open Verity.Matrix

def space : Protocol Input :=
  pous "P" "A" "V" 2
    (fun i a => some (List.ofFn (a.audit.addressChallenge i)))
    (fun x q => do return List.ofFn (x (Store.address (← unpack 3 q))))
    (fun i a q r => (do
      return Store.checkRead a.audit a.clocks i (← unpack 3 q) (← unpack 8 r) : Option Bool).getD false)

def bandwidth : Protocol Input :=
  poub "P" "A" "V" (fun a => List.ofFn a.audit.seed)
    (fun x s => do return List.ofFn (Store.receipts x (← unpack 8 s)).get)
    (fun a _ _ => some (List.ofFn a.audit.position))
    (fun x s q => do
      let i := Store.plan (← unpack 8 s) (Store.position (← unpack 1 q))
      return List.ofFn (Store.opening x i).get)
    (fun a xs => (do
      let [s,r,q,o] := xs | none
      return Store.checkPass a.audit a.clocks (← unpack 8 s) (← unpack 146 r)
        (← unpack 1 q) (← unpack 32 o) : Option Bool).getD false)

def traffic : Protocol Input :=
  network "N" "V" (fun obs => List.ofFn (Link.report obs).get)
    (fun _ d msg => (do
      return Link.check (k := 12) (← unpack 192 d)
        (← unpack (Link.slots.length * 13 + 1) msg) : Option Bool).getD false)

def combined (argument := proof) (publish := roots) :=
  period (I := Input) "V" (source "P" publish) permitted argument
    [registration, work, space.under 1, bandwidth.under 1, traffic]

private def payload : Bits 192 := (unpack 192 (roots data)).getD (fun _ => false)
private def normal : Link.Observation 12 := Link.expected payload
private def sample : Samples := ⟨register data,0,false,bits 173,3⟩
private def runWith (s := sample) (clock := Store.onTime) (net := normal) :=
  supply data s ⟨Store.audit data,clock⟩ net

private def resultIs (g : Protocol Input) (inputs : Supply Input) (b : Bool) :=
  (g.results inputs).toOption == some [some [b]]

-- Both direct and wrapped SPOT consume the parent's first commitments.
private theorem independent : ChallengesIgnoreContents proof "V" := by
  simp [ChallengesIgnoreContents,proof,spot,flock,challenge,test]

private def wrapped :=
  hide "P" "V" proof independent (fun i m => (i == 0) :: m) (disclose "P" "V") 1

-- Reassemble four projections. Each gets its own private input. There
-- must be exactly one computation at each global index.
private def projects (g : Protocol Input) (inputs : Supply Input) : Bool := Id.run do
  let actions := ["P","V","A","N"].flatMap fun p =>
    (g.project p).map fun (r,i) => (i, r.eval (inputs p i))
  let mut h : History := #[]
  for (i,act) in actions.mergeSort (fun a b => a.1 ≤ b.1) do
    if i != h.size then return false
    h := h.push (act fun j => h[j]?.join)
  return (g.run inputs).toOption == some h

-- Four choices at each tile selection, both second-stage blocks and two salts.
private def samples (ok : Samples → Bool) : Bool :=
  (List.finRange 4).all fun i => [false,true].all fun b =>
    (List.finRange 4).all fun j => [0,173].all fun salt =>
      ok ⟨register data,i,b,bits salt,j⟩

#guard
  (combined).toOption.any fun g =>
    (wrapped >>= fun f => combined f).toOption.any fun q =>
      projects g (runWith sample) && projects q (runWith sample) &&
      samples fun s => resultIs g (runWith s) true && resultIs q (runWith s) true

-- Pin when the verifier and each attester learn each input.
#guard
  (combined).toOption.any fun g =>
    g.outputs == [32] && (g.known "N" g.length) == [7] &&
    [2,4].all (fun i => g[i]?.any (fun r => r.party == "V" && r.inputs == [0])) &&
    g[14]?.any (fun r => r.inputs == [8]) && g[16]?.any (fun r => r.inputs == [10]) &&
    g[18]?.any (fun r => r.inputs == [6,12]) &&
    [5,6,11,12,18,21,22,25].all (fun i => !(g.known "V" g.length).contains i)

#guard
  (combined).toOption.any fun g =>
    [Store.lateRead,Store.lateReceipt].all (fun t => resultIs g (runWith sample t) false) &&
    [Link.late payload, Link.overflow payload, fun _ => []].all
      (fun net => resultIs g (runWith sample Store.onTime net) false)

-- The memory samples concern other bytes. Comparing registered rows
-- catches the different byte at address 4.
#guard
  let changed : Store.Data := fun i => if i == 4 then bits 99 else data i
  let audit := { Store.audit changed with position := fun _ => true }
  let inputs := supply data sample ⟨audit, Store.onTime⟩ normal
  (combined).toOption.any fun g =>
    resultIs space inputs true && resultIs bandwidth inputs true &&
    resultIs g inputs false &&
    resultIs g (runWith {sample with registered := register changed}) false

-- Change Y[0] and its corresponding network recording. Either sample
-- can catch the change. An unsampled change can survive.
private def changedOutput (x : Store.Data) := (roots x).modify 128 (!·)

#guard
  let d := (unpack 192 (changedOutput data)).getD (fun _ => false)
  (combined proof changedOutput).toOption.any fun g =>
    samples fun s =>
      let checked := s.work == 0 || (s.stageOne == 0 && s.stageTwo)
      resultIs g (runWith s Store.onTime (Link.expected d)) (!checked)

-- The first proof frame is malformed or absent. All other branches finish.
#guard
  [some [true],none].all fun frame =>
    let broken := proof.modify 3 (fun _ => ⟨"P",[1,3],fun _ _ => frame,false⟩)
    (combined broken).toOption.any fun g =>
      (g.run (runWith sample)).toOption.any fun h =>
        let verdict := frame.map fun _ => [false]
        [1,13,15,24,29,31].all (fun i => h[i]?.join == some [true]) &&
          h[27]? == some verdict && h[32]? == some verdict

#guard
  (combined).toOption.any fun g =>
    (g.followedBy g).toOption.any fun q =>
      let two : Supply Input := fun p i =>
        runWith sample (if i < g.length then Store.onTime else Store.lateReceipt) normal p i
      projects q two && (q.results two).toOption == some [some [true],some [false]]

end Rounds.Examples.Matrix
