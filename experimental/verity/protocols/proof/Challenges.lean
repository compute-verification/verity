module

public import verity.runtime.Transmission

/-! Open previously committed challenges over a bit channel. A zero requests
one reply bit. A one introduces a challenge bit and a fixed-width opening.
Only challenges advance the slot index. -/
@[expose] public section
set_option autoImplicit false
namespace Verity.Endpoint
variable {L X Y : Type}

/-- The verifier sends each challenge with its opening and requests each
reply bit. The verifier returns as soon as its original endpoint returns. -/
def openChallenges (opening : Nat → List Bool) (verifier : Endpoint L Bool Y)
    (slot : Nat := 0) : Endpoint L Bool Y :=
  match verifier with
  | .done y => .done y
  | .recv l f => .send l false (.recv l fun x => openChallenges opening (f x) slot)
  | .send l x q => .send l true (.send l x
      (sendAll l (opening slot) >>= fun _ => openChallenges opening q (slot+1)))

namespace checkChallenges
variable (verifier : L)

/-- After the first bit, buffer the whole opening before checking it.
A request for a reply has no payload. -/
def readRequest (width : Nat) : Bool → Endpoint L Bool (Option (Bool × List Bool))
  | false => .done none
  | true => .recv verifier fun v => receiveFixed verifier (fun w => some (v,w)) width

def handleRequest {W : Type} [DecidableEq L]
    (read : Bool → Endpoint L Bool (Option (Bool × W))) (check : Nat → Bool → W → Bool) :
    Endpoint L Bool X → Nat → Option (Bool × W) → Endpoint L Bool Unit
  | .send l x p, n, none => .send l x (.recv verifier fun v => (read v).bind (handleRequest read check p n))
  | .recv l k, n, some (x,w) =>
    if l = verifier ∧ check n x w then
      .recv verifier fun v => (read v).bind (handleRequest read check (k x) (n+1))
    else .done ()
  | _, _, _ => .done ()

end checkChallenges

/-- The prover receives a challenge only after its opening passes the check.
Read the request before inspecting the prover, even if it has finished.
A bad opening or unexpected direction stops the exchange. -/
def checkChallenges [DecidableEq L] (verifier : L) (width : Nat)
    (check : Nat → Bool → List Bool → Bool) (prover : Endpoint L Bool X)
    (slot : Nat := 0) : Endpoint L Bool Unit :=
  let read := checkChallenges.readRequest verifier width
  .recv verifier fun v =>
    (read v).bind (checkChallenges.handleRequest verifier read check prover slot)

end Verity.Endpoint
