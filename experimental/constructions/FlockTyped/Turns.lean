module

public import constructions.FlockTyped.Format
public import constructions.Common.Chain

/-! Whole-message reference experiments on Common's chain. The live
endpoints do not run this interpreter. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Rounds

/-- The private inputs: the prover's message at its k-th turn, the verifier's k-th draw. -/
inductive Ask : Inputs where
  | reply (k : Nat) : Ask prover Message
  | coins (k : Nat) : Ask verifier Message

/-- A move: the prover's message, or the verifier's coins of this many bits. -/
inductive Move where
  | send
  | draw (bits : Nat)

/-- The moves' actions on a chain, the prover's turns counted from r and the draws from k. Each turn is delivered
every earlier message. -/
def actions : Nat → Nat → List Move → List (∀ n, Local Ask n)
  | _, _, [] => []
  | r, k, .send :: ts => (fun _ => .atParty prover (.ask (.reply r)) fun m _ => some m) :: actions (r + 1) k ts
  | r, k, .draw bits :: ts => (fun _ => .issue verifier (.coins k, bits)) :: actions r (k + 1) ts

/-- The messages of the moves split into the prover's and the draws, in order. -/
def split : List Move → List Message → List Message × List Message
  | .send :: ts, m :: ms => let (rs, ds) := split ts ms; (m :: rs, ds)
  | .draw _ :: ts, m :: ms => let (rs, ds) := split ts ms; (rs, m :: ds)
  | _, _ => ([], [])

/-- Supply the reply index and the challenges already received. The chain
also records the public input and prior replies, which are skipped here. -/
def fromChallenges (ts : List Move) (f : Nat → List Message → Option Message) : Execution.Strategy :=
  Execution.Strategy.turns fun k xs => f k (split ts xs.tail).2

/-- **A conversation**: the moves, then the verifier's test, `decide` on all the draws, one after another, and the
prover's messages. -/
def converse (ts : List Move) (decide : Message → List Message → Bool) : Protocol (Local Ask) (Fin 1) Unit :=
  Common.chain 0 (actions 0 0 ts ++ [fun _ => .test verifier fun xs => decide (split ts xs.tail).2.flatten (split ts xs.tail).1])

/-- The verifier's inputs: its k-th draw is `drawn`'s k-th. -/
def coinInput (drawn : List Message) : Nat → Provider Ask Id := fun _ {_ _} r => match r with
  | .reply _ => none
  | .coins k => drawn[k]?

/-- The messages of the moves' run against any prover σ, the verifier drawing `drawn`, one a move. -/
def chainMessages (ts : List Move) (σ : Execution.Strategy) (drawn : List Message) : List (Option Message) :=
  Common.said ((actions 0 0 ts).foldl (Common.turn σ prover (coinInput drawn) []) [])

/-- The verdict of that run. -/
def verdictRun (ts : List Move) (decide : Message → List Message → Bool) (σ : Execution.Strategy)
    (drawn : List Message) : Option Message :=
  Common.outcome σ prover (coinInput drawn) [] (converse ts decide)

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
