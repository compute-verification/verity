module

public import constructions.FlockTyped.Phase
public import verity.runtime.Endpoint

/-! Run a phase over a channel carrying one whole message per delivery.
The verifier drives the schedule. Only the delivered replies enter its
parser, even when the peer stops early or keeps sending after the end. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Phase
open Verity Rounds

/-- The verifier's communication, before parsing the replies. The
result says whether there was a challenge for every draw. -/
def request : List Move → List Message → Endpoint Party Message Bool
  | [], _ => .done true
  | .send :: ts, ds => .recv prover fun _ => request ts ds
  | .draw _ :: ts, d :: ds => .send prover d (request ts ds)
  | .draw _ :: _, [] => .done false

/-- A turn function sees the public input followed by the transcript so
far, in the same order as `Strategy.turns`. Returning none ends the peer. -/
def serve (f : Nat → List Message → Option Message) :
    List Move → Nat → List Message → Endpoint Party Message Unit
  | [], _, _ => .done ()
  | .send :: ts, k, xs =>
    match f k xs with
    | none => .done ()
    | some m => .send verifier m (serve f ts (k+1) (xs ++ [m]))
  | .draw _ :: ts, k, xs => .recv verifier fun d => serve f ts k (xs ++ [d])

/-- Start at the public empty input, before the first reply. -/
def peer {R C : Type} (phase : Phase R C) (f : Nat → List Message → Option Message) :=
  serve f phase.turns 0 [[]]

/-- Core stops at the first failed rendezvous. A later challenge cannot
cross an unanswered request. -/
def replies {A : Type} (ts : List Move) (p : Endpoint Party Message A) (ds : List Message) : List Message :=
  (Endpoint.connect prover verifier p (request ts ds)).1.filterMap fun (l,m) =>
    if l = prover then some m else none

/-- Parse exactly the messages the verifier received. -/
def exchange {R C A : Type} (phase : Phase R C) (p : Endpoint Party Message A) (c : C) : Option R :=
  phase.reply.all (replies phase.turns p (phase.draws c))

end Constructions.FlockTyped.Phase
