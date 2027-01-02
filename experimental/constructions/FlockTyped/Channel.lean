module

public import constructions.FlockTyped.Phase
public import verity.runtime.Transmission

/-! Run a phase over a channel carrying one whole message per delivery.
The verifier drives the schedule. Only the delivered replies enter its
parser, even when the peer stops early or keeps sending after the end. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Phase
open Verity Rounds

/-- For each send retain the reader's unused suffix. No widths, digest
sizes or list lengths have to be restated here. -/
def readers {R C : Type} : Phase R C → List (Message → Option Message)
  | .send f => [fun xs => (f.read xs).map Prod.snd]
  | .draw .. => []
  | .append p q => p.readers ++ q.readers
  | .each n p => (List.replicate n p.readers).flatten
  | .list xs p => xs.flatMap fun x => (p x).readers
  | .via p .. => p.readers

/-- The verifier's communication, before parsing the replies. The
result says whether there was a challenge for every draw. -/
def request {V : Type} : List Move → List V → Endpoint Party V Bool
  | [], _ => .done true
  | .send :: ts, ds => .recv prover fun _ => request ts ds
  | .draw _ :: ts, d :: ds => .send prover d (request ts ds)
  | .draw _ :: _, [] => .done false

/-- Core stops at the first failed rendezvous. A later challenge cannot
cross an unanswered request. -/
def replies {A : Type} (ts : List Move) (p : Endpoint Party Message A) (ds : List Message) : List Message :=
  Endpoint.sentValues prover (Endpoint.connect prover verifier p (request ts ds)).1

/-- Parse exactly the messages the verifier received. -/
def exchange {R C A : Type} (phase : Phase R C) (p : Endpoint Party Message A) (c : C) : Option R :=
  phase.reply.all (replies phase.turns p (phase.draws c))

end Constructions.FlockTyped.Phase
