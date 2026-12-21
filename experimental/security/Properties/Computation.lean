import verity.protocols.Composition
import security.Definitions.Computation
import verity.runtime.Runtime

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

/-- With a boundary, check only P's traffic in rounds [0,cut).
    A later abort cannot erase earlier evidence. An abort at P is
    distinct from a successful zero-width response. Without a boundary
    require a complete transcript and a halted program. -/
def replay (before : Option Nat := none) : Option (Σ k, History Op k) :=
  let cut := before.getD a.rounds
  if cut ≤ a.rounds && m.all (fun p =>
      p.data.isSome || before.any (fun t => p.round ≥ t || !p.visible prover)) then
    let rs := (rounds a m).take cut
    (execute eval before.isNone P (.start initial) (events rs fresh)).filter fun h =>
      h.2.sent == rs.flatMap Round.outgoing
  else none

/-- Replace only prover outputs by candidate packets. The other parties
    run their own projections unchanged. Replay must separately justify
    the candidate's bits using a single program fixed across trials. -/
def withReplies (a : Exchange.Protocol I verifier)
    (reply : ∀ k : Exchange.Key, Option (Exchange.Payload k)) : Exchange.Protocol I verifier :=
  { a with messages := a.messages.map fun (m : Exchange.ScheduledMessage I) =>
    if m.sender == prover then
      ⟨m.toRoute, .compute (pure fun _ => reply m.key)⟩
    else m }

variable (names : List Exchange.Party) (x : ∀ p, Nat → I p)
    (t : Exchange.Party → Exchange.Fresh)

/-- One prefix of the actual exchange, through the given round boundary.
    Other parties use their scheduled functions. P need not follow the
    reference prover. Its single program must reproduce the candidate bits. -/
def Realizes (result : Exchange.Run) (cut : Nat) (h : Σ k, History Op k) : Prop :=
  replay eval P initial fresh a result.sent (some cut) = some h ∧
  a.validate names = .ok () ∧
  ∃ reply, (withReplies a reply).simulate names x t = .ok result

end Verity.Program
