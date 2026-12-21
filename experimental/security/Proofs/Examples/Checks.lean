import security.Proofs.Examples.Nested
import security.Proofs.Examples.Link
namespace Verity.Example
open Party Salted

/- No secrecy in the local check. The optional checkout probe uses real
   HM96 commitments and the same protocol, with different word widths. -/
private def plain : Commit 1 2 := Opening.encode
private def direct := Opening.disclose (O := Obs 2) (relation plain)
private def x : Opening 1 := ⟨true,fun _ => true⟩
private def w : Witness 1 := prover x (fun i => i != 2) (fun g _ => g.val % 2 == 1)
private def reg := some (plain x).get
private def good := Memory.clocks true
private def coins (s a b : Bool) := choices s (index a b) Fin.elim0
private def data (s : Bool) := (declare plain s w).get
private def flip {n : Nat} (m : Bits n) (i : Nat) : Bits n := fun j => if j.val == i then !(m j) else m j

-- All eight choices of salt and both levels of sampling.
#guard [true,false].all fun s => [true,false].all fun a => [true,false].all fun b =>
  run plain direct reg w (coins s a b) (data s) good
private def allOnes := coins true true true
private def observed := data true
#guard !run plain direct none w allOnes observed good
#guard !run plain direct (some (flip (plain x).get 0)) w allOnes observed good
#guard !run plain direct reg w allOnes (flip observed 1) good
#guard !run plain direct reg w allOnes observed {good with elapsed := fun _ => 854001}
#guard !run plain direct reg w allOnes observed {good with rootReceived := 21000000001}
#guard !run plain direct reg w allOnes observed good (products := [[0],[1],[2],[2]])
#guard !run plain direct reg w allOnes observed good (products := [])
#guard !run plain direct reg w allOnes observed good (dev := fun
  | .prover => fun _ => true
  | p => Memory.inputs p)

-- Noisy gate 6 is shared. The selected product is 3. A change confined
-- to product 2 is deliberately missed, even with honest network records.
private def tamper (gate : Fin 19) :=
  let bad : Witness 1 := fun s g => if g == gate then {w s g with value := !(w s g).value} else w s g
  run plain direct reg bad allOnes (declare plain true bad).get good
#guard !tamper noisy && !tamper (witness 3) && !tamper (mask 3) && !tamper (resultGate 3)
#guard tamper (witness 2) && tamper (mask 2) && tamper (resultGate 2)

-- Gate exemptions depend only on membership. Actual values must also open.
#guard !circuit.policy (fun _ => false) (fun _ => (0 : Fin 1)) 13 5
#guard !circuit.policy (fun g => g.val == 0) (fun _ => (0 : Fin 1)) 12 5

-- Exercise a full 105-query memory schedule and isolate its timeout.
private def storage (n : Nat) (ok : Bool) :=
  let p := Memory.storage (Net := Bits (13*2)) n
  p.run Memory.inputs (Memory.tape observed (Memory.clocks ok) p.order (fun _ => true))
#guard storage 105 true && !storage 105 false && !storage 0 true
#guard (system plain direct 2).order.rounds == 12
#guard !Recursion.eligible (system plain direct 2).order

-- A single attested payload cannot count for two identical slot identities.
#guard !Traffic.check [⟨0,0,0⟩,⟨0,0,0⟩] 1 (fun _ => true) (fun _ => true)

-- Both inner replies must refer to the actual issued challenge and each
-- commitment must be at its designated position. The outer reply contains
-- only the two raw messages. A changed challenge alters the inner check.
private def recursive : Bool :=
  let p := nested (O := Obs 2) (relation plain)
  let d : Declaration 2 := ⟨(plain x).get,true,observed⟩
  let a := fun _ : Fin 1 => true
  match derive d a (interior plain d a w).get a with
  | none => false
  | some s =>
    let m := p.play (Parties.inputs s (project s w)) (Memory.tape observed good p.order (fun _ => true))
    let (Nested.rounds first coin second,reply) := p.order.visible verifier m
    let verify := fun l c r b => p.verify s (Nested.rounds l c r,b)
    verify first coin second reply && !verify second coin first reply &&
      !verify first (flip coin 0) second reply && !verify first coin second (flip reply 7)
#guard recursive

-- Output 3 and output 0 both carry a one but have different blindings.
private def again (j : Fin 4) (rerandomize : Bool) (t : Memory.Clocks) :=
  let prior := w true (resultGate 3)
  let w' := prover (if rerandomize then {prior with blind := flip prior.blind 0} else prior)
    (fun _ => true) (fun _ _ => false)
  runLinked plain direct j reg w w' allOnes (coins false false false)
    observed (declare plain false w').get t good
#guard again 3 false good && !again 0 false good && !again 3 true good
#guard !again 3 false (Memory.clocks false)

-- A commitment may faithfully carry an incorrect result. Product 2
-- should be zero. The next period uses the committed one correctly.
private def propagated (pair member : Bool) :=
  let bad : Witness 1 := fun s g => if g == resultGate 2 then {w s g with value := !(w s g).value} else w s g
  let later := prover (bad true (resultGate 2)) (fun _ => true) (fun _ _ => false)
  runLinked plain direct 2 reg bad later (coins true pair member) (coins false false false)
    (declare plain true bad).get
    (declare plain false later).get good good

#guard !propagated true false && propagated true true &&
  propagated false true && propagated false false

-- Dropping the proof check lets even a sampled error pass. The device
-- reports match the declaration in both runs.
private def unchecked : ProductProof (Obs 2) 1 2 := Protocol.pure (fun _ _ => ())
#guard
  let bad : Witness 1 := fun s g => if g == resultGate 3 then {w s g with value := !(w s g).value} else w s g
  let frame := (declare plain true bad).get
  !run plain direct reg bad allOnes frame good && run plain unchecked reg bad allOnes frame good

theorem unsupported :
    ¬ establishes unchecked.verify (hasWitness (relation plain))
      (some ⟨0,false,fun i _ => i == 5⟩) () := by
  intro sound
  obtain ⟨z,h⟩ := sound _ rfl rfl
  obtain ⟨opens,eq⟩ := checked plain _ z h
  have prod := eq.product
  have left : (z 0).value = false := congrFun (opens 0) 0
  have out : (z 5).value = true := congrFun (opens 5) 0
  simp [left,out] at prod

end Verity.Example
