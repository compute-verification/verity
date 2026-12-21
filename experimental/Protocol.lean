/- A fixed schedule. Messages have positions in the schedule.
   A send sees only its party's inputs. Earlier messages become inputs only
   at a serial boundary. Parallel children start together. -/
namespace Verity
inductive Party where
  | prover | verifier | attester (id : Nat)
  deriving DecidableEq
open Party

abbrev Bits (n : Nat) := Fin n → Bool
/-- Construct the payload once at send time with Thunk.pure. Reading
    a bit uses the shared payload. Delay expensive work only until send. -/
abbrev Message (n : Nat) := Thunk (Bits n)
@[inline] def Message.get {n} (m : Message n) : Bits n := Thunk.get m

abbrev Inputs := Party → Type

inductive Schedule where
  | empty
  | send (src : Party) (dst : List Party) (width : Nat)
  | challenge (width : Nat)
  | seq (a b : Schedule)
  | par (a b : Schedule)
namespace Schedule

def rounds : Schedule → Nat
  | empty => 0
  | send .. | challenge .. => 1
  | seq a b => a.rounds + b.rounds
  | par a b => max a.rounds b.rounds

/-- Store an actual sent value. Exposing it by index happens only after
    the sender has produced the whole message. Distribution is local. -/
def Messages : Schedule → Type
  | empty => Unit
  | send _ _ n => Message n
  | challenge n => Bits n
  | seq a b | par a b => a.Messages × b.Messages

def Seen (p : Party) : Schedule → Type
  | empty => Unit
  | send s d n => if p = s ∨ p ∈ d then Bits n else Unit
  | challenge n => if p = verifier ∨ p = prover then Bits n else Unit
  | seq a b | par a b => a.Seen p × b.Seen p

def visible (p : Party) : (s : Schedule) → s.Messages → s.Seen p
  | empty, _ => ()
  | send s d _, m => by
    unfold Seen
    exact if h : p = s ∨ p ∈ d then cast (ite_eq_left h).symm m.get else cast (ite_eq_right h).symm ()
  | challenge _, m => by
    unfold Seen
    exact if h : p = verifier ∨ p = prover then cast (ite_eq_left h).symm m else cast (ite_eq_right h).symm ()
  | seq a b, m | par a b, m => (a.visible p m.1,b.visible p m.2)

/-- Fresh observations at sends and public randomness at challenges.
    No party receives this entire object. -/
def Tape (O : Inputs) : Schedule → Type
  | empty => Unit
  | send p _ _ => O p
  | challenge n => Bits n
  | seq a b | par a b => a.Tape O × b.Tape O

/-- Push the latest local message onto the front of the local input.
    Several sends give the ordinary tuple (latest, earlier, ..., input). -/
def extend (X : Inputs) (a : Schedule) : Inputs := fun p => a.Seen p × X p

/-- One party's pure functions. Only the sender can supply the equality
    at a send. Only earlier local messages can enter the second half. -/
def Sends (O : Inputs) (p : Party) : Schedule → Type
  | empty | challenge _ => Unit
  | send src _ n => (p = src) → O src → Message n
  | seq a b => a.Sends O p × (a.Seen p → b.Sends O p)
  | par a b => a.Sends O p × b.Sends O p

variable {O : Inputs}

def challengeBits : Schedule → Nat
  | empty | send .. => 0
  | challenge n => n
  | seq a b | par a b => a.challengeBits + b.challengeBits

/-- Split one string of public randomness in schedule order. This
    convenience function uses a fixed observation per party. A caller
    with distinct observations per send can supply a Tape directly. -/
def assign (observe : ∀ p, O p) : (s : Schedule) → Bits s.challengeBits → s.Tape O
  | empty, _ => ()
  | send p _ _, _ => observe p
  | challenge _, bits => bits
  | seq a b, bits | par a b, bits =>
    (assign observe a (bits ∘ Fin.castAdd b.challengeBits),
     assign observe b (bits ∘ Fin.natAdd a.challengeBits))

/-- One traversal for pure evaluation and live execution. The handlers
    supply only the current send or challenge. Parallel siblings cannot
    read one another's messages, regardless of execution order. -/
def interpret {M : Type → Type} [Monad M]
    (deliver : ∀ {n}, Party → List Party → Message n → M (Message n))
    (challengeAt : ∀ n, Bits n → M (Bits n)) :
    (s : Schedule) → (∀ p, s.Sends O p) → s.Tape O → M s.Messages
  | empty, _, _ => pure ()
  | send p dst _, f, t => deliver p dst (f p rfl t)
  | challenge n, _, t => challengeAt n t
  | par a b, f, t => do
    let left ← interpret deliver challengeAt a (fun p => (f p).1) t.1
    let right ← interpret deliver challengeAt b (fun p => (f p).2) t.2
    return (left,right)
  | seq a b, f, t => do
    let prior ← interpret deliver challengeAt a (fun p => (f p).1) t.1
    let next ← interpret deliver challengeAt b (fun p => (f p).2 (a.visible p prior)) t.2
    return (prior,next)

def play (s : Schedule) (f : ∀ p, s.Sends O p) (t : s.Tape O) : s.Messages :=
  interpret (M := Id) (fun _ _ msg => msg) (fun _ bits => bits) s f t

def padding {p : Party} : (s : Schedule) → s.Sends O p
  | empty | challenge _ => ()
  | send .. => fun _ _ => .pure (fun _ => false)
  | par a b => (a.padding,b.padding)
  | seq a b => (a.padding,fun _ => b.padding)
end Schedule

abbrev Local (X Y : Inputs) := ∀ p, X p → Y p
abbrev Both (X Y : Inputs) := fun p => X p × Y p
abbrev Done : Inputs := fun _ => Unit

structure Protocol (O X Y : Inputs) where
  order : Schedule
  sends : ∀ p, X p → order.Sends O p
  result : ∀ p, X p → order.Seen p → Y p
  verify : X verifier → order.Seen verifier → Bool

namespace Protocol
variable {O X Y Z U V : Inputs}

def play (a : Protocol O X Y) (x : ∀ p, X p) (t : a.order.Tape O) : a.order.Messages :=
  a.order.play (fun p => a.sends p (x p)) t

/-- Reference verdict. Only the verifier's input and visible messages
    reach its decision. Use play when the caller also needs messages. -/
def run (a : Protocol O X Y) (x : ∀ p, X p) (t : a.order.Tape O) : Bool :=
  a.verify (x verifier) (a.order.visible verifier (a.play x t))

def pure (f : Local X Y) : Protocol O X Y :=
  ⟨.empty,fun _ _ => (),fun p x _ => f p x,fun _ _ => true⟩

def sendTo (p : Party) (d : List Party) (n : Nat) (f : X p → O p → Message n) :
    Protocol O X ((Schedule.send p d n).extend X) :=
  ⟨.send p d n,fun _ x h => f (h ▸ x),fun _ x m => (m,x),fun _ _ => true⟩

/-- Use only the local input and earlier messages. Timed observations
    and messages to multiple recipients use sendTo. -/
def send (p d : Party) (n : Nat) (f : X p → Message n) :
    Protocol O X ((Schedule.send p [d] n).extend X) :=
  sendTo p [d] n fun x _ => f x

def challenge (n : Nat) : Protocol O X ((Schedule.challenge n).extend X) :=
  ⟨.challenge n,fun _ _ => (),fun _ x m => (m,x),fun _ _ => true⟩

/-- Check the local result. A decision has no message of its own. -/
def conclude (a : Protocol O X Y) (test : Y verifier → Bool) : Protocol O X Done :=
  ⟨a.order,a.sends,fun _ _ _ => (),fun x m => a.verify x m && test (a.result verifier x m)⟩

/-- Feed a local projection to a protocol without adding a round. -/
def mapInput (a : Protocol O X Y) (f : Local Z X) : Protocol O Z Y :=
  ⟨a.order,fun p z => a.sends p (f p z),fun p z => a.result p (f p z),
    fun z => a.verify (f verifier z)⟩

/-- Transform a local result using just that party's original input. -/
def mapWithInput (a : Protocol O X Y) (f : ∀ p, X p → Y p → Z p) : Protocol O X Z :=
  ⟨a.order,a.sends,fun p x m => f p x (a.result p x m),a.verify⟩

def map (a : Protocol O X Y) (f : Local Y Z) : Protocol O X Z :=
  a.mapWithInput fun p _ => f p

/-- Carry the second input locally. The protocol sees only the first. -/
def carry (a : Protocol O X Y) (U : Inputs) : Protocol O (Both X U) (Both Y U) :=
  (a.mapInput (Z := Both X U) fun _ x => x.1).mapWithInput fun _ x y => (y,x.2)

def andThen (a : Protocol O X Y) (b : Protocol O Y Z) : Protocol O X Z :=
  ⟨.seq a.order b.order,fun p x => (a.sends p x,fun m => b.sends p (a.result p x m)),
   fun p x m => b.result p (a.result p x m.1) m.2,
   fun x m => a.verify x m.1 && b.verify (a.result verifier x m.1) m.2⟩

/-- Specialize a list of rounds before running it. Only the empty list
    has an empty schedule. -/
def sequence : List (Protocol O X X) → Protocol O X X
  | [] => pure fun _ => id
  | first :: rest => rest.foldl andThen first

/-- The two local inputs are separate. Use mapInput to choose them. -/
def parallel (a : Protocol O X Y) (b : Protocol O U V) : Protocol O (Both X U) (Both Y V) :=
  ⟨.par a.order b.order,fun p x => (a.sends p x.1,b.sends p x.2),
    fun p x m => (a.result p x.1 m.1,b.result p x.2 m.2),
    fun x m => a.verify x.1 m.1 && b.verify x.2 m.2⟩

/-- Missing local inputs produce padding. A missing verifier input forces zero. -/
def requireInput (b : Protocol O Y Z)
    (get : ∀ p, X p → Option (Y p)) : Protocol O X Done :=
  ⟨b.order,fun p x => match get p x with
      | some y => b.sends p y
      | none => b.order.padding,fun _ _ _ => (),
    fun x h => (get verifier x).any (fun y => b.verify y h)⟩

/-- The parent can require a predicate on its own verifier input.
    An unsuccessful precondition skips evaluation of the child verifier. -/
def requiring (a : Protocol O X Y) (test : X verifier → Bool) : Protocol O X Y :=
  {a with verify := fun x m => test x && a.verify x m}

/-- Keep each party's own input after the check. -/
def keepInput (a : Protocol O X Done) : Protocol O X X :=
  a.mapWithInput fun _ x _ => x

/-- Name sends in a fixed sequence. A right hand side receives the sender's
    local input. The final projection receives only its own party's values.
    Expansion uses andThen, so previous messages cannot choose later rounds. -/
declare_syntax_cat routeBody
syntax ident " ← " term (" := " term)? ";" routeBody : routeBody
syntax "return " term:max (ident)? " => " term : routeBody
scoped syntax:lead "route " term:max " with " routeBody : term

macro_rules
  | `(route $x with $y:ident ← $f := $val; $rest:routeBody) =>
    `(route $x with $y:ident ← ($f (fun $x => $val)); $rest:routeBody)
  | `(route $x with $y:ident ← $f; return $finish $p:ident => $body) =>
    `($finish $f (fun $p ($y,$x) => $body))
  | `(route $x with $y:ident ← $f; return $finish => $body) =>
    `($finish $f (fun ($y,$x) => $body))
  | `(route $x with $y:ident ← $f; $rest:routeBody) =>
    `(Protocol.andThen $f (route ($y,$x) with $rest:routeBody))
end Protocol

/-- A Boolean witness check gives one possible mathematical claim. -/
def hasWitness {S V : Type} (test : S → V → Bool) (s : S) : Prop :=
  ∃ v, test s v = true

/-- The implication required on this statement and verifier transcript.
    Failure of the implication is an event to bound for a randomized proof. -/
def establishes {S H : Type} (verify : S → H → Bool) (claim : S → Prop)
    (request : Option S) (h : H) : Prop :=
  ∀ s, request = some s → verify s h = true → claim s

end Verity
