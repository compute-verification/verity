import security.Definitions.Computation
import security.Properties.Reference.Round

/-! Reconstruct the unrolled prover circuit at a decision. The runtime
    executes the other parties. A single program must explain the prover's
    replies using only the inputs available when each one was due. -/
set_option autoImplicit false
namespace Verity.Program
open Rounds (Party Inputs)
variable {I : Inputs}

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

/-- Other parties use their actual requests and functions. The experiment
    supplies a request handler per round, including clocks and coins. -/
def answer (p : Party) (input : Nat → Rounds.Provider I Id)
    (reply : Nat → Option Rounds.Message) (i : Nat) (r : Rounds.Round I)
    (xs : List Rounds.Message) : Except String (Option Rounds.Message) :=
  .ok (if r.party == p then reply i else r.respond (input i) xs)

def play (a : Rounds.Protocol I) (p : Party) (input : Nat → Rounds.Provider I Id)
    (reply : Nat → Option Rounds.Message) : Except String Rounds.History :=
  a.interact (answer p input reply)

/-- A local projection of one reached prover round. A skipped round has
    no deliveries or sends. A reached abort has its own frame. -/
structure Turn where
  incoming : List Event
  outgoing : List Bool

/-- Reusing P's own reply adds no external input. -/
def delivery (a : Rounds.Protocol I) (p : Party) (m : Rounds.History)
    (i : Nat) : Nat → Option (List Event) := fun j => do
  let sender ← a[j]?.map Rounds.Round.party
  let xs ← (m.toList.take i)[j]?.join
  if sender == p then return []
  return (frame (some xs)).map (Event.deliver (.message sender))

def turns (a : Rounds.Protocol I) (p : Party) (m : Rounds.History) : List Turn :=
  (List.range a.length).map fun i => Id.run do
    let some r := a[i]? | return ⟨[],[]⟩
    unless r.party == p do return ⟨[],[]⟩
    let some inputs := r.dependencies.mapM (delivery a p m i)
      | return ⟨[],[]⟩
    return ⟨inputs.flatten,frame (m[i]?.join)⟩

def events (rs : List Turn) (fresh : Nat → List Fresh) :=
  rs.zipIdx.flatMap fun (r,i) =>
    if r.outgoing.isEmpty then []
    else r.incoming ++ (fresh i).map Fresh.event ++ List.replicate r.outgoing.length Event.transmit

variable {Op : Nat → Type} {n : Nat} (eval : ∀ {k}, Op k → Bits k → Bool)
    (P : Program Op n) (initial : Fin n → Initial × Bool) (fresh : Nat → List Fresh)
    (a : Rounds.Protocol I) (p : Party)

/-- At a decision P may be waiting to send or receive. A complete replay
    additionally requires P to halt. A send never supplies the answer. -/
def replay (m : Rounds.History) (before : Option Nat := none) : Option (Σ k, History Op k) :=
  let cut := before.getD a.length
  if cut ≤ a.length && cut ≤ m.size then
    let rs := (turns a p m).take cut
    (execute eval before.isNone P (.start initial) (events rs fresh)).filter fun h =>
      h.2.sent == rs.flatMap Turn.outgoing
  else none

def Realizes (input : Nat → Rounds.Provider I Id)
    (m : Rounds.History) (cut : Nat) (h : Σ k, History Op k) : Prop :=
  replay eval P initial fresh a p m (some cut) = some h ∧ ∃ reply, play a p input reply = .ok m

end Verity.Program
