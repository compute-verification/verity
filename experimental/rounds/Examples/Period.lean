import rounds.Examples.Matrix
import rounds.Examples.Composition

namespace Rounds.Examples.Matrix
open Verity hiding Message
open Verity.Matrix

def space : Protocol Input Tape :=
  pous "P" "A" "V" 2
    (fun i t => some (List.ofFn (t.address i)))
    (fun x q => do return List.ofFn (x (Store.address (← unpack 3 q))))
    (fun i a q r => (do
      return Store.checkRead (Store.audit a.registered) a.clocks i (← unpack 3 q) (← unpack 8 r) : Option Bool).getD false)

def bandwidth : Protocol Input Tape :=
  poub "P" "A" "V" (fun t => List.ofFn t.seed)
    (fun x s => do return List.ofFn (Store.receipts x (← unpack 8 s)).get)
    (fun t _ _ => some (List.ofFn t.position))
    (fun x s q => do
      let i := Store.plan (← unpack 8 s) (Store.position (← unpack 1 q))
      return List.ofFn (Store.opening x i).get)
    (fun a xs => (do
      let [s,r,q,o] := xs | none
      return Store.checkPass (Store.audit a.registered) a.clocks (← unpack 8 s) (← unpack 146 r)
        (← unpack 1 q) (← unpack 32 o) : Option Bool).getD false)

def traffic : Protocol Input Tape :=
  network "N" "V" (fun obs => List.ofFn (Link.report obs).get)
    (fun _ d msg => (do
      return Link.check (k := 12) (← unpack 192 d)
        (← unpack (Link.slots.length * 13 + 1) msg) : Option Bool).getD false)

def combined (argument := proof) (publish := roots) :=
  period (I := Input) "V" (source "P" publish) permitted argument
    [registration, work, space.under 1, bandwidth.under 1, traffic]

private def payload : Bits 192 := (unpack 192 (roots data)).getD (fun _ => false)
private def normal : Link.Observation 12 := Link.expected payload
private def sample : Samples := ⟨0,false,bits 173,3⟩
private def memory : MemoryCoins :=
  let a := Store.audit data
  ⟨a.addressChallenge,a.seed,a.position⟩

private def setup (clock := Store.onTime) (net := normal) :=
  inputs data (register data) ⟨data,clock⟩ net

private def resultIs (g : Protocol Input Tape) (x : ∀ p, Input p) (s : Samples) (b : Bool)
    (a := memory) :=
  (g.results x (tapes s a)).toOption == some [some [b]]

-- Both direct and wrapped SPOT consume the parent's first commitments.
private theorem fromTape : ChallengesFromTape proof "V" := by
  simp [ChallengesFromTape,proof,spot,flock,challenge,test]

private def wrapped :=
  hide "P" "V" proof fromTape (fun i m => (i == 0) :: m) (disclose "P" "V") 1

-- Reassemble four projections. Each gets its own private input. There
-- must be exactly one computation at each global index.
private def projects (g : Protocol Input Tape) (x : ∀ p, Input p) (t : ∀ p, Tape p) : Bool := Id.run do
  let actions := ["P","V","A","N"].flatMap fun p =>
    (g.project p (x p) (t p)).map fun (r,i) => (i, r.eval)
  let mut h : History := #[]
  for (i,act) in actions.mergeSort (fun a b => a.1 ≤ b.1) do
    if i != h.size then return false
    h := h.push (act fun j => h[j]?.join)
  return (g.run x t).toOption == some h

-- Four choices at each tile selection, both second-stage blocks and two salts.
private def samples (ok : Samples → Bool) : Bool :=
  (List.finRange 4).all fun i => [false,true].all fun b =>
    (List.finRange 4).all fun j => [0,173].all fun salt =>
      ok ⟨i,b,bits salt,j⟩

#guard
  (combined).toOption.any fun g =>
    (wrapped >>= fun f => combined f).toOption.any fun q =>
      projects g setup (tapes sample memory) && projects q setup (tapes sample memory) &&
      samples fun s => resultIs g setup s true && resultIs q setup s true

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
    [Store.lateRead,Store.lateReceipt].all (fun t => resultIs g (setup t) sample false) &&
    [Link.late payload, Link.overflow payload, fun _ => []].all
      (fun net => resultIs g (setup Store.onTime net) sample false)

-- The memory samples concern other bytes. Comparing registered rows
-- catches the different byte at address 4.
#guard
  let changed : Store.Data := fun i => if i == 4 then bits 99 else data i
  let a := { memory with position := fun _ => true }
  let x := inputs data (register data) ⟨changed, Store.onTime⟩ normal
  let y := inputs data (register changed) ⟨data, Store.onTime⟩ normal
  (combined).toOption.any fun g =>
    resultIs space x sample true a && resultIs bandwidth x sample true a &&
    resultIs g x sample false a && resultIs g y sample false a

-- Change Y[0] and its corresponding network recording. Either sample
-- can catch the change. An unsampled change can survive.
private def changedOutput (x : Store.Data) := (roots x).modify 128 (!·)

#guard
  let d := (unpack 192 (changedOutput data)).getD (fun _ => false)
  (combined proof changedOutput).toOption.any fun g =>
    samples fun s =>
      let checked := s.work == 0 || (s.stageOne == 0 && s.stageTwo)
      resultIs g (setup Store.onTime (Link.expected d)) s (!checked)

-- The first proof frame is malformed or absent. All other branches finish.
#guard
  [some [true],none].all fun frame =>
    let broken := proof.modify 3 (fun _ => ⟨"P",[1,3],fun _ _ _ => frame,false⟩)
    (combined broken).toOption.any fun g =>
      (g.run setup (tapes sample memory)).toOption.any fun h =>
        let verdict := frame.map fun _ => [false]
        [1,13,15,24,29,31].all (fun i => h[i]?.join == some [true]) &&
          h[27]? == some verdict && h[32]? == some verdict

-- Two fixed sets of measurements and coins. Neither choice depends on
-- the length of the period, which changes when recursion is enabled.
private def twice (g : Protocol Input Tape) :=
  let first := g.precompose (J := fun p => Input p × Input p) (U := fun p => Tape p × Tape p)
    (fun _ => Prod.fst) (fun _ => Prod.fst)
  let second := g.precompose (J := fun p => Input p × Input p) (U := fun p => Tape p × Tape p)
    (fun _ => Prod.snd) (fun _ => Prod.snd)
  first.followedBy second

#guard
  let x := fun p => (setup Store.onTime normal p, setup Store.lateReceipt normal p)
  let t := fun p => (tapes sample memory p, tapes {sample with stageOne := 3} memory p)
  [combined,wrapped >>= fun f => combined f].all fun plan =>
    (plan >>= twice).toOption.any fun q =>
      (q.results x t).toOption == some [some [true],some [false]]

end Rounds.Examples.Matrix
