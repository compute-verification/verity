import constructions.FlockTyped.Loop

/-! A conversation of the prover and the verifier as one graph of Core's: a list of turns, each the prover's message
on the coins drawn so far, the verifier's coins appended to them, or n rounds of the sumcheck loop (`sumcheck`); then
one verdict on the coins and every message. Each message and each draw is a value written by a `Format`. -/
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Rounds

/-! ## Formats: how a value is written on a wire, and read back from the front of one -/

/-- A value written as bits, and read from the front of a message, with what is left. -/
structure Format (X : Type) where
  write : X → Message
  read : Message → Option (X × Message)

namespace Format
variable {X Y : Type}

/-- A message holding exactly one value. -/
def codec (f : Format X) : Codec X where
  encode := f.write
  decode m := match f.read m with
    | some (x, []) => some x
    | _ => none

/-- A value of a fixed width, by its codec. -/
def fixed (c : Codec X) (width : Nat) : Format X where
  write := c.encode
  read m := if width ≤ m.length then (c.decode (m.take width)).map (·, m.drop width) else none

def pair (f : Format X) (g : Format Y) : Format (X × Y) where
  write p := f.write p.1 ++ g.write p.2
  read m := (f.read m).bind fun (x, m) => (g.read m).map fun (y, m) => ((x, y), m)

def map (f : Format X) (to : X → Y) (back : Y → X) : Format Y where
  write := f.write ∘ back
  read m := (f.read m).map fun (x, m) => (to x, m)

def writeVector (f : Format X) : (n : Nat) → (Fin n → X) → Message
  | 0, _ => []
  | n + 1, v => f.write (v 0) ++ writeVector f n (fun i => v i.succ)

def readVector (f : Format X) : (n : Nat) → Message → Option ((Fin n → X) × Message)
  | 0, m => some (Fin.elim0, m)
  | n + 1, m => (f.read m).bind fun (x, m) => (readVector f n m).map fun (v, m) => (Fin.cases x v, m)

/-- n values, one after another. -/
def vector (f : Format X) (n : Nat) : Format (Fin n → X) := ⟨writeVector f n, readVector f n⟩

def readCount (f : Format X) : Nat → Message → Option (List X × Message)
  | 0, m => some ([], m)
  | n + 1, m => (f.read m).bind fun (x, m) => (readCount f n m).map fun (xs, m) => (x :: xs, m)

/-- A list of a length both sides know. -/
def count (f : Format X) (n : Nat) : Format (List X) := ⟨fun xs => (xs.map f.write).flatten, readCount f n⟩

/-- A length in unary: that many ones, then a zero. -/
def readLength : Message → Option (Nat × Message)
  | [] => none
  | false :: m => some (0, m)
  | true :: m => (readLength m).map fun (n, m) => (n + 1, m)

/-- A list of any length: its length, then its values. -/
def list (f : Format X) : Format (List X) where
  write xs := List.replicate xs.length true ++ false :: (xs.map f.write).flatten
  read m := (readLength m).bind fun (n, m) => readCount f n m

def bit : Format Bool := ⟨fun b => [b], fun | b :: m => some (b, m) | [] => none⟩

def word : Format Word := vector bit 128

end Format

/-! ## The turns -/

/-- The two parties. -/
abbrev prover : Party := "prover"
abbrev verifier : Party := "verifier"

theorem verifier_ne_prover : verifier ≠ prover := by decide

/-- The private inputs: the prover's message at its k-th turn, the verifier's k-th draw. -/
inductive Ask : Inputs where
  | reply (k : Nat) : Ask prover Message
  | coins (k : Nat) : Ask verifier Message

/-- A turn: the prover's message, on the coins so far; the verifier's coins of this many bits, appended to them; or n
rounds of the sumcheck loop, each a message and then coins of this many bits. -/
inductive Move where
  | send
  | draw (bits : Nat)
  | rounds (n bits : Nat)

def Move.sends : Move → Nat
  | .send => 1
  | .draw _ => 0
  | .rounds n _ => n

def Move.draws : Move → Nat
  | .send => 0
  | .draw _ => 1
  | .rounds n _ => n

/-- The messages of a list of turns. -/
def sends : List Move → Nat
  | [] => 0
  | t :: ts => t.sends + sends ts

/-- A piece of a conversation: from the coins so far (the loop's question) and the loop's claim, the same two after
it and its k messages. -/
abbrev Piece (k : Nat) := Protocol (Local Ask) (State ⊕ Empty) (State ⊕ Fin k)

/-- The prover's message at its k-th turn, on the coins so far. -/
def sendPiece (k : Nat) : Piece 1 :=
  .letOp (.action (Local.read prover (.reply k) fun m _ => some m)) (fun _ => .inl .question) <|
  .ret fun
    | .inl s => .inl (.inl s)
    | .inr _ => .inr ()

/-- The verifier's k-th draw, of exactly `bits` bits, appended to the coins so far. -/
def drawAction (k bits : Nat) : Local Ask 1 :=
  .ofFn verifier (.ask (.coins k)) fun c xs => if c.length = bits then some (xs 0 ++ c) else none

def drawPiece (k bits : Nat) : Piece 0 :=
  .letOp (.action (drawAction k bits)) (fun _ => .inl .question) <|
  .ret fun
    | .inl .question => .inr ()
    | .inl .claim => .inl (.inl .claim)
    | .inr i => i.elim0

/-- n rounds of the sumcheck loop from the prover's r-th turn and the verifier's c-th draw. The loop's check passes its
claim on: the verdict decides every equation. -/
def roundsPiece (r c n bits : Nat) : Piece n :=
  (Dataflow.ret fun
    | .inl s => .inl s
    | .inr i => .inr (i, ())).comp
  ((sumcheck (fun i => Ask.reply (r + i)) (fun i => Ask.coins (c + i)) bits (fun _ m _ => some m)
    (fun _ claim _ _ => some claim)).rewire fun
      | .inl s => .inl s
      | .inr (_, e) => e.elim)

/-- One piece, then another on the coins and the claim the first leaves; the first's messages, then the second's. -/
def seqPiece {a b : Nat} (f : Piece a) (g : Piece b) : Piece (a + b) :=
  let g' : Protocol (Local Ask) (State ⊕ Fin a) (State ⊕ Fin b) := g.rewire (Sum.elim Sum.inl Empty.elim)
  (Dataflow.ret fun
    | .inl s => .inr (.inl s)
    | .inr i => Fin.addCases (fun j => .inl (.inr j)) (fun j => .inr (.inr j)) i).comp g'.withInput |>.comp f

/-- A turn's piece, from the prover's r-th turn and the verifier's c-th draw. -/
def Move.piece (r c : Nat) : (t : Move) → Piece t.sends
  | .send => sendPiece r
  | .draw bits => drawPiece c bits
  | .rounds n bits => roundsPiece r c n bits

/-- The turns in order, from the prover's r-th turn and the verifier's c-th draw. -/
def talk (r c : Nat) : (ts : List Move) → Piece (sends ts)
  | [] => .ret (Sum.elim Sum.inl Fin.elim0)
  | t :: ts => seqPiece (t.piece r c) (talk (r + t.sends) (c + t.draws) ts)

/-- No coins yet, and the loop's claim empty. -/
def blank : Protocol (Local Ask) Empty (State ⊕ Empty) :=
  .letOp (.compute (n := 0) (WireFn.single fun _ => [])) Fin.elim0 <|
  .ret fun
    | .inl _ => .inr ()
    | .inr e => e.elim

/-- The verdict, one bit, on every coin and every message. -/
def verdict {N : Nat} (decide : Message → (Fin N → Message) → Bool) : Protocol (Local Ask) (State ⊕ Fin N) Unit :=
  let decision : Local Ask (N + 1) := .ofFn verifier .none fun _ xs => some [decide (xs 0) fun i => xs i.succ]
  .letOp (.action decision) (Fin.cases (.inl .question) .inr) <| .ret fun _ => .inr ()

/-- **A conversation**: the turns, then the verdict. -/
def converse (ts : List Move) (decide : Message → (Fin (sends ts) → Message) → Bool) : Protocol (Local Ask) Empty Unit :=
  (verdict decide).comp ((talk 0 0 ts).comp blank)

/-! ## A run against coins -/

/-- The verifier's inputs: its k-th draw is `drawn`'s k-th. -/
def coinInput (drawn : List Message) : Nat → Provider Ask Id := fun _ {_ _} r => match r with
  | .reply _ => none
  | .coins k => drawn[k]?

/-- The run of a conversation against any prover σ, the verifier drawing `drawn`: the verdict and the messages. -/
def talkRun (ts : List Move) (σ : Execution.Strategy) (drawn : List Message) : Fin (sends ts) → Option Message :=
  fun i => ((σ.play prover (coinInput drawn) ((talk 0 0 ts).comp blank) Empty.elim).run []).1 (.inr i)

def verdictRun (ts : List Move) (decide : Message → (Fin (sends ts) → Message) → Bool) (σ : Execution.Strategy)
    (drawn : List Message) : Option Message :=
  ((σ.play prover (coinInput drawn) (converse ts decide) Empty.elim).run []).1 ()

/-- The draws before the prover's i-th turn. -/
def drawsBefore : List Move → Nat → Nat
  | [], _ => 0
  | t :: ts, i => if i < t.sends then (match t with | .rounds _ _ => i | _ => 0)
    else t.draws + drawsBefore ts (i - t.sends)

/-- **(b) The order**, for any list of moves and any prover σ: two lists of draws that agree on the draws before the
prover's i-th turn give the same messages at its turns up to the i-th. -/
def OrderLaw : Prop := ∀ (ts : List Move) (σ : Execution.Strategy) (d d' : List Message) (i : Nat),
  d.take (drawsBefore ts i) = d'.take (drawsBefore ts i) →
  ∀ j : Fin (sends ts), j.val ≤ i → talkRun ts σ d j = talkRun ts σ d' j

/-! ## Reading the messages and the coins, in order -/

/-- Reading values from the messages, one a message. -/
abbrev Replies := StateT (List Message) Option

/-- Reading values from the coins, one after another. -/
abbrev Draws := StateT Message Option

def Replies.next {X : Type} (f : Format X) : Replies X := fun
  | m :: ms => (f.codec.decode m).map (·, ms)
  | [] => none

def Draws.next {X : Type} (f : Format X) : Draws X := f.read

/-- n values, by one reader each. -/
def vectorM {m : Type → Type} [Monad m] {X : Type} (r : m X) : (n : Nat) → m (Fin n → X)
  | 0 => pure Fin.elim0
  | n + 1 => do
    let x ← r
    let v ← vectorM r n
    pure (Fin.cases x v)

def listM {m : Type → Type} [Monad m] {X : Type} (r : m X) : (n : Nat) → m (List X)
  | 0 => pure []
  | n + 1 => do
    let x ← r
    let xs ← listM r n
    pure (x :: xs)

/-- What a reader reads from all of its input, leaving nothing. -/
def Replies.all {X : Type} (r : Replies X) (ms : List Message) : Option X :=
  match r ms with
  | some (x, []) => some x
  | _ => none

def Draws.all {X : Type} (r : Draws X) (m : Message) : Option X :=
  match r m with
  | some (x, []) => some x
  | _ => none

end Constructions.FlockTyped
