module

public import security.Definitions.Computation
public import security.Properties.Execution

/-! Reconstruct the unrolled prover circuit at a decision. The runtime
    executes the other parties. A single program must explain the prover's
    replies using only the inputs available when each one was due. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Program
open Rounds (Party)

/-- Encode one reply for the bit program. End markers prevent two adjacent
    replies from being repartitioned using later information. This is an
    encoding for replay, independent of the transport. -/
def frame : Option Rounds.Message → List Bool
  | none => [false]
  | some xs => true :: (xs.flatMap fun b => [true,b]) ++ [false]

/-- A projected reference event. An abort is a framed reply, a skip has none. -/
structure Turn where
  incoming : List Event
  outgoing : List Bool

/-- Encode one event from the party's own history. -/
def Turn.encode : Rounds.LocalEvent → Turn
  | .choice b => ⟨(match b with | none => [false] | some v => [true,v]).map
      (Event.deliver .control),[]⟩
  | .skip => ⟨[.deliver .control false],[]⟩
  | .action xs y => ⟨.deliver .control true ::
      xs.flatMap (fun x => (frame (some x)).map (Event.deliver .routed)), frame y⟩

/-- An empty slot preserves the index for proofs about a cut in the global log.
    It disappears from the prover's execution by `replay_view`. -/
def turn (p : Party) (e : Rounds.Delivery) : Turn :=
  match e.atParty p with
  | none => ⟨[],[]⟩
  | some a => Turn.encode a

def turns (p : Party) (log : Rounds.Log) := log.map (turn p)

/-- Only a reached prover action consumes a batch. An abort sends a
    frame and counts as a turn. A skip or a routing choice does not. -/
def turnEvents (external : Nat → List Bool) (coins : Coins) : Nat → List Turn → List Event
  | _, [] => []
  | i, r :: rs =>
    r.incoming ++ if r.outgoing.isEmpty then turnEvents external coins i rs
    else (external i).map (.deliver .external) ++ (coins (i+1)).map (.deliver .randomness) ++
      List.replicate r.outgoing.length .transmit ++ turnEvents external coins (i+1) rs

def events (rs : List Turn) (external : Nat → List Bool) (coins : Coins) :=
  (coins 0).map (.deliver .randomness) ++ turnEvents external coins 0 rs

variable {Op : Nat → Type} {n : Nat} (eval : ∀ {k}, Op k → Bits k → Bool)
    (P : Program Op n) (z : Input n) (coins : Coins) (rs : List Turn)

/-- At a decision P may be waiting to send or receive. A complete replay
    additionally requires P to halt. A send never supplies the answer. -/
def replay (before : Option Nat := none) : Option (Σ k, History Op k) :=
  let cut := before.getD rs.length
  if cut ≤ rs.length then
    let rs := rs.take cut
    (execute eval before.isNone P z.initial (events rs z.external coins)).filter fun h =>
      h.2.sent == rs.flatMap Turn.outgoing
  else none

def Realizes (cut : Nat) (h : Σ k, History Op k) : Prop :=
  replay eval P z coins rs (some cut) = some h

end Verity.Program
