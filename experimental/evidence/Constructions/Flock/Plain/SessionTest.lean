module

public import constructions.Flock.Plain.Session
public import verity.runtime.Endpoint

@[expose] public section

/- Small messages make it possible to exercise the actual projected peers
   at every stopping point. These operations only test session wiring. -/
set_option autoImplicit false
namespace FlockTest.Session
open Verity Verity.Dataflow Constructions.Flock.Plain Party
open scoped Verity.Dataflow.Named

abbrev Inputs := Bool × Bool × Bool × Bool × Bool

def one : Flow (Bool × Bool × Bool × Bool × Bool × Bool) (Bool × Bool × Bool) :=
  program (table, salt, root, pl, vl, challenge) do
    let (request, reply) ← atParty prover
      (compute (A := Bool × Bool × Bool) fun (s,p,r) => (r, (s ^^ p ^^ r))) (salt, pl, challenge)
    let (pending, ok) ← atParty verifier
      (compute (A := Bool × Bool × Bool) fun (c,v,y) => (v ^^ y, c)) (root, vl, reply)
    return (request, pending, ok)

def test (corrupt : Bool) : Flow Inputs Bool :=
  plain (fun (w,t) => (w,t,!t,w)) id one
    (fun (w,s,q) => w ^^ s ^^ q ^^ (corrupt && s))
    (fun (c,p,a) => (c ^^ p) == a)

def inputs := owners (Witness := Bool) (Tape := Bool) (Points := Bool) (Challenges := Bool)

def check (corrupt : Bool) : IO Unit := do
  let some net := project? inputs verdict (placed (test corrupt))
    | throw (.userError "session failed to project")
  let x := Layout.encode (true,false,true,true,false)
  let peers := Projection.start net eval id x
  let (sent, some (_,output)) := Endpoint.connect prover verifier (peers prover) (peers verifier)
    | throw (.userError "session stuck")
  let want := [(prover,true), (verifier,true), (verifier,true), (prover,false),
               (verifier,false), (prover,false), (prover,false), (prover,corrupt)]
  unless sent == want && output ⟨(),rfl⟩ == !corrupt do
    throw (.userError s!"session mismatch {repr sent}")
  for k in [:want.length+1] do
    let t := Endpoint.executePrefix peers ((want.take k).map Prod.fst)
    unless t.1.map (fun e => (e.src,e.value)) == want.take k do
      throw (.userError s!"prefix mismatch {k}")
  IO.println s!"session wiring, 9 cuts, corrupt second answer={corrupt}, verdict={!corrupt}"

end FlockTest.Session
