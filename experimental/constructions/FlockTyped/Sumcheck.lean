import verity.protocols.Dataflow
import constructions.FlockTyped.Zerocheck

/-! Flock's sumcheck loop as one graph of Core's: in each round the prover answers the public question, the
verifier then draws a coin, and the verifier alone moves its claim. The question is the coins so far. The lincheck
and the zerocheck are two instances, in the clear and behind pads. -/
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Rounds

/-- The carry of the loop: the public question and the verifier's claim. -/
inductive State where
  | question
  | claim

variable {I : Inputs} {p v : Party} {A T E : Type} {n : Nat}

/-- The verifier's coin, after the question and the reply: the question with the coin appended. -/
def coinAction (v : Party) (coins : I v Message) (width : Nat) : Action I 2 :=
  .ofFn v (.ask coins) fun bits xs => if bits.length = width then some (xs 0 ++ bits) else none

/-- The verifier's check of the claim, the reply and the coin. -/
def checkAction (v : Party) (check : Message → Message → Message → Option Message) : Action I 3 :=
  .ofFn v .none fun _ xs => check (xs 0) (xs 1) (xs 2)

/-- One round. The prover's reply reads the question alone. The verifier's coin reads the reply, so it is drawn after
the reply is fixed, and its message is the next question: the question with the coin appended. The check reads the
claim, the reply and that message. The round passes on the next question, the checked claim and the raw reply. -/
def round (request : I p T) (coins : I v Message) (width : Nat)
    (reply : T → Message → Option Message) (check : Message → Message → Message → Option Message) :
    Dataflow (Instruction (Action I) WireFn) (State ⊕ Empty) (State ⊕ Unit) :=
  .letOp (.action (.reply p request reply)) (fun _ => .inl .question) <|
  .letOp (.action (coinAction v coins width)) #v[.inl (.inl .question), .inr ()].get <|
  .letOp (.action (checkAction v check)) #v[.inl (.inl (.inl .claim)), .inl (.inr ()), .inr ()].get <|
  .ret fun
    | .inl .question => .inl (.inr ())
    | .inl .claim => .inr ()
    | .inr () => .inl (.inl (.inr ()))

/-- n rounds. In: the first question and claim; out: the last question and claim, and each round's reply. -/
def sumcheck (request : Fin n → I p T) (coins : Fin n → I v Message) (width : Nat)
    (reply : Fin n → T → Message → Option Message) (check : Fin n → Message → Message → Message → Option Message) :
    Dataflow (Instruction (Action I) WireFn) (Dataflow.Batch State n Empty) (Dataflow.Batch State n Unit) :=
  Dataflow.scan fun i => round (request i) (coins i) width (reply i) (check i)

/-- How a value is written on a wire. -/
structure Codec (X : Type) where
  encode : X → Message
  decode : Message → Option X

/-- k values of `width` bits each, one after another. -/
def decodeAll {X : Type} (decode : Message → Option X) (width : Nat) : Nat → Message → Option (List X)
  | 0, m => if m.isEmpty then some [] else none
  | k + 1, m => do
    let x ← decode (m.take width)
    let xs ← decodeAll decode width k (m.drop width)
    pure (x :: xs)

/-- The prover's reply in round i: `answer i` of its private input and the i coins it reads from the question, sent
as a pair of numbers. -/
def loopReply (coin : Codec E) (width : Nat) (pair : Codec (E × E)) (answer : Fin n → T → List E → Option (E × E))
    (i : Fin n) (t : T) (q : Message) : Option Message :=
  (decodeAll coin.decode width i q).bind fun rs => (answer i t rs).map pair.encode

/-- The verifier's check in round i: it decodes its claim, the pair and the new coin, the question's last, and moves its
claim by `next i`. -/
def loopCheck (coin : Codec E) (width : Nat) (pair : Codec (E × E)) (claim : Codec A)
    (next : Fin n → A → E × E → E → A) (i : Fin n) (c m r : Message) : Option Message := do
  let c ← claim.decode c
  let m ← pair.decode m
  let r ← coin.decode (r.drop (i * width))
  pure (claim.encode (next i c m r))

/-- **The loop of a sumcheck.** -/
def loop (coin : Codec E) (width : Nat) (pair : Codec (E × E)) (claim : Codec A)
    (request : Fin n → I p T) (coins : Fin n → I v Message)
    (answer : Fin n → T → List E → Option (E × E)) (next : Fin n → A → E × E → E → A) :=
  sumcheck request coins width (loopReply coin width pair answer) (loopCheck coin width pair claim next)

/-- The loop of a sumcheck on two tables (`TableRounds.lean`): the honest reply on the tables, and the claim moved at the
round's coordinate, `hold` reading the pair the verifier received as the numbers it holds. -/
def tableLoop {X : Type} (half : Nat → E → (Nat → E) → Nat → E)
    (message : (n : Nat) → (Fin n → X) → (Nat → E) → (Nat → E) → E × E) (move : X → A → A × A → E → A) (x : Fin n → X)
    (coin : Codec E) (width : Nat) (pair : Codec (E × E)) (claim : Codec A)
    (request : Fin n → I p ((Nat → E) × (Nat → E))) (coins : Fin n → I v Message) (hold : Fin n → E × E → A × A) :=
  loop coin width pair claim request coins (fun _ t rs => replyRounds half message n x rs t.1 t.2)
    fun i c m r => move (x i) c (hold i m) r

section instances
variable [Add E] [Mul E] [Zero E] [Add A] [HMul A E A]

/-- The lincheck's loop, on the circuit and witness tables. -/
def lincheckLoop (coin : Codec E) (width : Nat) (pair : Codec (E × E)) (claim : Codec A)
    (request : Fin n → I p ((Nat → E) × (Nat → E))) (coins : Fin n → I v Message) (hold : Fin n → E × E → A × A) :=
  tableLoop lincheckHalve lincheckMessage (fun _ => update) (fun _ => ()) coin width pair claim request coins hold

/-- The zerocheck's loop at the outer point x, on the tables a and b. -/
def zerocheckLoop [OfNat E 1] [Inv E] (x : Fin n → E) (coin : Codec E) (width : Nat) (pair : Codec (E × E))
    (claim : Codec A) (request : Fin n → I p ((Nat → E) × (Nat → E))) (coins : Fin n → I v Message)
    (hold : Fin n → E × E → A × A) :=
  tableLoop (fun _ => halveLow) zerocheckMessageAt zerocheckRound x coin width pair claim request coins hold

end instances

end Constructions.FlockTyped
