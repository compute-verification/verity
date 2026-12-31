module

public import constructions.Flock.Plain.Opening
public import constructions.Flock.Plain.Session

/- Plain Flock for a public constraint system. The witness table and salt
   tape belong to the prover. The verifier supplies all challenges. -/
@[expose] public section
set_option autoImplicit false
set_option synthInstance.maxSize 2048
namespace Constructions.Flock.Plain
open Verity.Dataflow FlockTyped Party
open scoped Verity.Dataflow.Named
local infixr:25 " ⟶ " => Flow

namespace PCS
variable (S : Constraints)
abbrev top := levelAt S.m 0
abbrev rest := (schedule S.m).drop 1
abbrev Point := Vec (S.m-7) E
abbrev Randomness := Point S × E × Challenges (top S) (rest S)
abbrev Private := Tree (top S) × Tape (top S) (rest S)
abbrev Root := Cap (top S)
abbrev Answer := Proofs (top S) (rest S)
abbrev Pending := Batch S × Randomness S × E × Said E × Messages (top S) (rest S)
abbrev Blinds := Salts (top S) × Tape (top S) (rest S) × Tape (top S) (rest S)

def packedTable (t : Table S) := memo (2^(S.m-7)) (packed packing.pack (S := S) ⟨t,[]⟩)

def bind (x : Table S × Blinds S) : Table S × Private S × Private S × Root S :=
  let (t,initial,left,right) := x
  let table := memo (2^S.m) (bit t)
  let (tree,cap) := commit (top S) (packedTable S table.fin2).fn initial
  (table.fin2,(tree,left),(tree,right),cap)

abbrev Initial := State ((top S).cols + (top S).lanes)

/-- Before the first batching challenge, send the value of the sample. -/
def initial (x : Table S × Batch S × Point S) : Initial S × Vector K (2^((top S).cols + (top S).lanes)) × E :=
  let (t,b,z) := x
  let g := packedTable S t
  let (more,y) := sample g.fn (List.ofFn z)
  let n := (top S).cols + (top S).lanes
  let f : Front E := ⟨2^n, Wide.ofE ∘ g.fn, Wide.ofE ∘ entryOr 0 b.2⟩
  (save n f, Vector.ofFn (fun i => more i.val),y)

def start : (Table S × Batch S × Point S × E) ⟶ (Initial S × E × Said E) :=
  program (table, basis, point, batch) do
    let (base, aux, value) ← atParty prover (compute (initial S)) (table, basis, point)
    let sent ← receive E value
    let s ← addWeight ((top S).cols+(top S).lanes) (base, aux, batch)
    let message ← atParty prover (compute (A := Initial S) fun f => (read f).message) s
    let first ← receive (Said E) message
    return (s, sent, first)

def opening : (Table S × Private S × Root S × Batch S × Batch S × Randomness S) ⟶
    (Answer S × Pending S × Bool) :=
  named "opening" <|
  program (table, secret, cap, pb, vb, point, batch, challenges) do
    let (tree, tape) ← (.ret id : Private S ⟶ Private S) secret
    let (s, value, first) ← start S (table, pb, point, batch)
    let (proof, transcript) ← levels (top S) (rest S) (s, tree, tape, challenges)
    let draws ← (.ret id : Randomness S ⟶ Randomness S) (point, batch, challenges)
    let ok ← atParty verifier (compute (A := Root S) fun _ => decide (22 ≤ S.m ∧ S.m ≤ 35)) cap
    let pending ← (.ret id : Pending S ⟶ Pending S) (vb, draws, value, first, transcript)
    return (proof, pending, ok)

def verify (x : Root S × Pending S × Answer S) : Bool :=
  let (cap,(b,(point,batch,c),value,first,packets),paths) := x
  let (fs,last,q) := draws (top S) (rest S) c
  let (folds,ms,word) := messages (top S) (rest S) packets
  let (eqs,valid) := checkOpening domain packing.pack low node leaf saltBits S cap.toList
    ⟨b.1,b.2⟩ ⟨value,first,folds,ms,word⟩ ⟨List.ofFn point,batch,fs,last,q⟩
    (answers (top S) (rest S) paths)
  valid && equationsHold eqs
end PCS

abbrev Challenges (S : Constraints) := ZeroDraws S × Draws E S × SwitchDraws S × PCS.Randomness S
abbrev InputsFor (S : Constraints) :=
  Table S × PCS.Blinds S × LinkPoints E S × Challenges S × Challenges S

def repeatProof (S : Constraints) :=
  repetition (zerocheck S) (lincheck weights S) (ringSwitch S) (PCS.opening S)

def links (S : Constraints) (p : LinkPoints E S) : Links S :=
  let points := cell (Vector.ofFn fun i => Vector.ofFn (p i))
  Vector.ofFn fun k =>
    let c := link S points k
    {c with skip := entry (Vector.ofFn c.skip), point := entry (Vector.ofFn c.point)}

/-- The two answers stay local until the end of the second repetition. -/
def withOpeningCheck (S : Constraints) (check : PCS.Root S × PCS.Pending S × PCS.Answer S → Bool) :
    InputsFor S ⟶ Bool :=
  plain (PCS.bind S) (links S)
    (repeatProof S) (fun x => x.2.2) check

def flock (S : Constraints) : InputsFor S ⟶ Bool :=
  withOpeningCheck S (PCS.verify S)

end Constructions.Flock.Plain
