module

public import constructions.FlockTyped.Channel
public import constructions.FlockTyped.ReplyChecks
public import constructions.FlockTyped.Transmission

@[expose] public section

namespace Verity.Endpoint
variable {L V A B : Type} [DecidableEq L]

/-- Run the local endpoint until it returns, keeping the peer for the
next operation. A failed rendezvous suspends the exchange. -/
def runAgainst (here there : L) : Endpoint L V B → Endpoint L V A → Option (B × Endpoint L V A)
  | .done b, p => some (b,p)
  | .send l x q, .recv k f =>
    if here ≠ there ∧ l = there ∧ k = here then runAgainst here there q (f x) else none
  | .recv k f, .send l x p =>
    if here ≠ there ∧ l = here ∧ k = there then runAgainst here there (f x) p else none
  | _, _ => none

end Verity.Endpoint

namespace Constructions.FlockTyped.Phase
open Verity Endpoint Rounds

/-- For each send retain the reader's unused suffix. No widths, digest
sizes or list lengths have to be restated here. -/
def readers {R C : Type} : Phase R C → List (Message → Option Message)
  | .send f => [fun xs => (f.read xs).map Prod.snd]
  | .draw .. => []
  | .append p q => p.readers ++ q.readers
  | .each n p => (List.replicate n p.readers).flatten
  | .list xs p => xs.flatMap fun x => (p x).readers
  | .via p .. => p.readers

/-- Recover the replies from the completed prover stream. A zero-width
challenge or an adjacent send leaves no separator on the wire. -/
def splitFrames : List (Message → Option Message) → Message → Option (List Message)
  | [], [] => some []
  | [], _ :: _ => none
  | read :: fs, bits => do
    let tail ← read bits
    let m := bits.take (bits.length - tail.length)
    return m :: (← splitFrames fs tail)

def readStream {R C : Type} (phase : Phase R C) (bits : Message) : Option R :=
  (splitFrames phase.readers bits).bind phase.reply.all

/-- Read a single self-delimiting message up to a public bit budget.
Return immediately at its first complete prefix, even at the bound. -/
def receiveUntil (complete : Message → Bool) : Nat → Message → Endpoint Party Bool (Option Message)
  | 0, xs => .done (if complete xs then some xs else none)
  | n+1, xs =>
    if complete xs then .done (some xs)
    else .recv prover fun b => receiveUntil complete n (xs ++ [b])

def receiveFrame (read : Message → Option Message) :=
  receiveUntil (fun m => decide (read m = some []))

/-- The same circuit is used on every prefix. Only the delivery mask and
data bits change. Neither the typed value nor a terminal offset is needed. -/
def receiveChecked (limit : Nat) (check : Frame.Check) : Endpoint Party Bool (Option Message) :=
  let p := check limit
  receiveUntil (fun m => Frame.runCheck p (Frame.delivered limit m)) limit []

/-- The verifier releases each challenge only after receiving the preceding
frames. A failed read never enters the continuation. -/
def requestBits : List Move → List (Endpoint Party Bool (Option Message)) → List Message →
    Endpoint Party Bool (Option (List Message))
  | [], _, _ => .done (some [])
  | .send :: ts, f :: fs, ds => f >>= fun
    | none => .done none
    | some m => requestBits ts fs ds >>= fun ms => .done (ms.map (m :: ·))
  | .draw _ :: ts, fs, d :: ds => sendAll prover d >>= fun _ => requestBits ts fs ds
  | _, _, _ => .done none

def bitReplies {A : Type} (ts : List Move) (fs : List (Endpoint Party Bool (Option Message)))
    (p : Endpoint Party Bool A) (ds : List Message) : Option (List Message) :=
  (runAgainst verifier prover (requestBits ts fs ds) p).bind Prod.fst

/-- One public budget applies to every frame. Its only effect on an
oversized message is to stop this verifier without issuing more challenges. -/
def frames {R C : Type} (phase : Phase R C) (limit : Nat) :=
  phase.readers.map fun f => receiveFrame f limit []

def exchangeBits {R C A : Type} (phase : Phase R C) (limit : Nat)
    (p : Endpoint Party Bool A) (c : C) : Option R :=
  (bitReplies phase.turns (phase.frames limit) p (phase.draws c)).bind phase.reply.all

end Constructions.FlockTyped.Phase

namespace Verity.Endpoint
variable {L B A : Type}

/-- Lower a peer that sends self-delimiting messages and receives a
public sequence of fixed-width challenges. -/
def sendFrames : Endpoint L (List B) A → List Nat → Endpoint L B (Option A)
  | .done a, _ => .done (some a)
  | .send l m q, ns => sendAll l m >>= fun _ => sendFrames q ns
  | .recv _ _, [] => .done none
  | .recv l k, n :: ns => receiveFixed l some n >>= fun
    | none => .done none
    | some d => sendFrames (k d) ns

end Verity.Endpoint
