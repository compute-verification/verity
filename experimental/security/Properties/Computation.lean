import security.Definitions.Computation
import security.Properties.Execution

/-! Reconstruct the unrolled prover circuit at a decision. The runtime
    executes the other parties. A single program must explain the prover's
    replies using only the inputs available when each one was due. -/
set_option autoImplicit false
namespace Verity.Program
open Rounds (Party)

inductive Fresh where
  | external (bit : Bool)
  | coin (bit : Bool)

def Fresh.event : Fresh → Event
  | .external b => .deliver .external b
  | .coin b => .deliver .randomness b

/-- Encode one reply for the bit program. End markers prevent two adjacent
    replies from being repartitioned using later information. This is an
    encoding for replay, independent of the transport. -/
def frame : Option Rounds.Message → List Bool
  | none => [false]
  | some xs => true :: (xs.flatMap fun b => [true,b]) ++ [false]

/-- A projected router event. An abort is a framed reply, a skip has none. -/
structure Turn where
  incoming : List Event
  outgoing : List Bool

/-- Replay the local interface. Branch decisions go only to the selected
    audience. Argument deliveries describe logical inputs, not network traffic.
    Global times are never supplied to the program. -/
def turn (p : Party) : Rounds.Delivery → Turn
  | .choice ps b =>
    if p ∈ ps then ⟨(match b with | none => [false] | some v => [true,v]).map
      (Event.deliver .control),[]⟩ else ⟨[],[]⟩
  | .turn _ q args y =>
    if p ≠ q then ⟨[],[]⟩ else
    match args with
    | none => ⟨[.deliver .control false],[]⟩
    | some xs => ⟨.deliver .control true ::
        xs.flatMap (fun x => (frame (some x)).map (Event.deliver .routed)), frame y⟩

def turns (p : Party) (log : Rounds.Log) := log.map (turn p)

def events (rs : List Turn) (fresh : Nat → List Fresh) :=
  rs.zipIdx.flatMap fun (r,i) =>
    if r.outgoing.isEmpty then r.incoming
    else r.incoming ++ (fresh i).map Fresh.event ++ List.replicate r.outgoing.length Event.transmit

variable {Op : Nat → Type} {n : Nat} (eval : ∀ {k}, Op k → Bits k → Bool)
    (P : Program Op n) (initial : Fin n → Initial × Bool) (fresh : Nat → List Fresh)
    (rs : List Turn)

/-- At a decision P may be waiting to send or receive. A complete replay
    additionally requires P to halt. A send never supplies the answer. -/
def replay (before : Option Nat := none) : Option (Σ k, History Op k) :=
  let cut := before.getD rs.length
  if cut ≤ rs.length then
    let rs := rs.take cut
    (execute eval before.isNone P (.start initial) (events rs fresh)).filter fun h =>
      h.2.sent == rs.flatMap Turn.outgoing
  else none

def Realizes (cut : Nat) (h : Σ k, History Op k) : Prop :=
  replay eval P initial fresh rs (some cut) = some h

end Verity.Program
