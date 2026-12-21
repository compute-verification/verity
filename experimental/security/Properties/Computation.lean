import security.Definitions.Computation
import verity.Exchange.Protocols
import verity.Exchange.Runtime

namespace Verity.Program
open Exchange (prover verifier)

inductive Fresh where
  | external (bit : Bool)
  | coin (bit : Bool)

def Fresh.event : Fresh → Event
  | .external b => .deliver .external b
  | .coin b => .deliver .randomness b

/-- A projection of the transcript at the prover's endpoint. -/
structure Round where
  outgoing : List Bool
  incoming : List (Source × Bool)

variable {I : Exchange.Inputs}

/-- Read the actual runtime packets at the prover endpoint. All messages
    in the same round are emitted before any of them become inputs. -/
def rounds (a : Exchange.Protocol I verifier) (sent : Exchange.History) : List Round :=
  (List.range a.rounds).map fun t =>
    let batch := sent.filter (·.round == t)
    let outgoing := batch.flatMap fun m =>
      if m.sender == prover then m.data.toList.flatMap List.ofFn else []
    let incoming := batch.flatMap fun m =>
      if m.recipients.contains prover then
        let channel := match a.messages[m.key.id]? with
          | some ⟨_, .challenge⟩ => Source.challenge
          | _ => Source.message m.sender
        (m.data.toList.flatMap List.ofFn).map (Prod.mk channel)
      else []
    ⟨outgoing,incoming⟩

/-- The environment delivers local inputs at the start of each round.
    Sends see only their widths. All simultaneous receipts arrive last. -/
def Round.events (r : Round) (fresh : List Fresh) : List Event :=
  fresh.map Fresh.event ++ List.replicate r.outgoing.length .transmit ++
    r.incoming.map (fun (s,b) => .deliver s b)

def events (rs : List Round) (fresh : Nat → List Fresh) :=
  rs.zipIdx.flatMap fun (r,i) => r.events (fresh i)

variable {Op : Nat → Type} {n : Nat} (eval : ∀ {k}, Op k → Bits k → Bool)
    (P : Program Op n) (initial : Fin n → Initial × Bool) (fresh : Nat → List Fresh)
    (a : Exchange.Protocol I verifier) (m : Exchange.History)

/-- Only complete transcripts have a complete unrolling. In particular,
    an abort is distinct from a successful zero-width response. -/
def replay : Option (Σ k, History Op k) :=
  if m.all (·.data.isSome) then
    let rs := rounds a m
    (execute eval P (.start initial) (events rs fresh)).filter fun h =>
      h.2.sent == rs.flatMap Round.outgoing
  else none

/-- Replace only prover outputs by candidate packets. The other parties
    run their own projections unchanged. Replay must separately justify
    the candidate's bits using a single program fixed across trials. -/
def withReplies (a : Exchange.Protocol I verifier)
    (reply : ∀ k : Exchange.Key, Option (Exchange.Payload k)) : Exchange.Protocol I verifier :=
  { a with messages := a.messages.map fun (m : Exchange.Round I) =>
    if m.sender == prover then
      ⟨m.toRoute, .compute (pure fun _ => reply m.key)⟩
    else m }

variable (names : List Exchange.Party) (x : ∀ p, Nat → I p)
    (t : Exchange.Party → Exchange.Fresh)

/-- A single complete exchange. The candidate replies must be the
    actual sends of P. Every other party runs its own scheduled functions.
    The environment supplies initial inputs, fresh bits and delivery. -/
def Realizes (result : Exchange.Run) (h : Σ k, History Op k) : Prop :=
  replay eval P initial fresh a result.sent = some h ∧
  a.validate names = .ok () ∧
  ∃ reply, (withReplies a reply).simulate names x t = .ok result

/-- Only a positive verdict with a prohibited actual computation counts.
    The experiment separately specifies the population of trials. -/
def violation (prohibited : (C : CircuitDescription Op) → C.Trace → Prop) : Prop :=
  ∃ (result : Exchange.Run) (h : Σ k, History Op k),
    Realizes eval P initial fresh a names x t result h ∧ result.verdict = some true ∧
    prohibited h.2.circuit (h.2.circuit.evaluate eval h.2.inputs)

end Verity.Program
