module

public import constructions.FlockTyped.Format
public import constructions.Common.Words
public import security.Proofs.Protocols.Strategy

/-! The whole-message experiment only uses Core's prover on the
challenge prefixes received up to each reply. It does not execute a
second verifier. A complete record requires an answer at every position. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Rounds

/-- A move: the prover's message, or the verifier's coins of this many bits. -/
inductive Move where
  | send
  | draw (bits : Nat)

/-- The messages of the moves split into the prover's and the draws, in order. -/
def split : List Move → List Message → List Message × List Message
  | .send :: ts, m :: ms => let (rs, ds) := split ts ms; (m :: rs, ds)
  | .draw _ :: ts, m :: ms => let (rs, ds) := split ts ms; (rs, m :: ds)
  | _, _ => ([], [])

/-- The draws among the first m moves. -/
def Move.isDraw : Move → Bool
  | .draw _ => true
  | .send => false

def drawsIn (ts : List Move) (m : Nat) : Nat := (ts.take m).countP Move.isDraw

/-- The draws before the prover's k-th message. -/
def drawsBeforeSend : List Move → Nat → Nat
  | [], _ => 0
  | .send :: _, 0 => 0
  | .send :: ts, k + 1 => drawsBeforeSend ts k
  | .draw _ :: ts, k => 1 + drawsBeforeSend ts k

def sendsIn (ts : List Move) (m : Nat) : Nat := (ts.take m).countP fun t => !t.isDraw

/-- The prover sees the list of challenge prefixes at its turns,
ending at the current one. Missing entries are hypothetical refusals.
Only the endpoint execution determines the observable stopping point. -/
def recordTurns (ts : List Move) (σ : Execution.Strategy) (ds : List Message) : List (Option Message) :=
  ts.mapIdx fun i move =>
    let n := drawsIn ts i
    match move with
    | .draw width => ds[n]?.filter fun x => x.length == width
    | .send =>
      let seen := ds.take n
      let prior := (List.range (sendsIn ts i)).map fun k => seen.take (drawsBeforeSend ts k)
      σ (prior ++ [seen])

/-- **Message k is fixed by the coins drawn before it**: of a family of messages written from coins c, at moves ts whose
draws are `draws c`, message k is the same for two coins of the given lengths whose draws agree before it. -/
def Causal {C : Type} (ts : List Move) (fit : C → Prop) (draws messages : C → List Message) : Prop :=
  ∀ c c' k, fit c → fit c' → (draws c).take (drawsBeforeSend ts k) = (draws c').take (drawsBeforeSend ts k) →
    (messages c)[k]? = (messages c')[k]?

/-- The messages before the first move at which `stop` holds; all of them where it holds at none. -/
def sentBefore : List Move → (Nat → Bool) → Nat
  | [], _ => 0
  | t :: ts, stop => if stop 0 then 0 else (if t.isDraw then 0 else 1) + sentBefore ts fun i => stop (i + 1)

end Constructions.FlockTyped
