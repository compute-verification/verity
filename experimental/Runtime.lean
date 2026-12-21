import Bytes

/- In-process driver for CPU evidence. Only the sender is called at a send.
   Parallel branches are evaluated in deterministic order with separate
   histories. This models neither concurrent transport nor a trusted clock. -/
namespace Verity.Schedule
open Party

def drive (publish : ∀ {n}, Party → List Party → Bits n → IO Unit)
    (fresh : ∀ n, IO (Bits n)) :
    (s : Schedule) → (∀ p, s.Sends Done p) → IO s.Messages
  | s, f => s.interpret (fun src dst msg => do publish src dst msg.get; return msg)
      (fun n _ => fresh n) f (s.assign (fun _ => ()) (fun _ => false))

/-- One canonical byte string per challenge, in schedule order. -/
def decodeCoins (n : Nat) (b : ByteArray) : Option (Bits n) := do
  guard (b.size == (n+7)/8)
  let bits : Bits n := fun i => b[i.val/8]!.toBitVec.getLsbD (i.val%8)
  guard (bytesOfBits bits == b)
  return bits

def readTape : (s : Schedule) → List ByteArray → Option (s.Tape Done × List ByteArray)
  | empty, rest | send .., rest => some ((),rest)
  | challenge _, [] => none
  | challenge n, b::rest => return (← decodeCoins n b, rest)
  | seq a b, coins | par a b, coins => do
    let (left, rest) ← a.readTape coins
    let (right, rest) ← b.readTape rest
    return ((left,right),rest)

def recorded (s : Schedule) (coins : List ByteArray) : Option (s.Tape Done) := do
  let (t,[]) ← s.readTape coins | none
  return t

def sameMessages : (s : Schedule) → s.Messages → s.Messages → Bool
  | empty, _, _ => true
  | send .., x, y => bytesOfBits x.get == bytesOfBits y.get
  | challenge _, x, y => bytesOfBits x == bytesOfBits y
  | par a b, x, y | seq a b, x, y =>
    a.sameMessages x.1 y.1 && b.sameMessages x.2 y.2

end Verity.Schedule

namespace Verity

def Protocol.replay {X Y : Inputs} (a : Protocol Done X Y) (x : ∀ p, X p)
    (coins : List ByteArray) : Bool :=
  (a.order.recorded coins).any (a.run x)

/-- Run one party with only its local input. The transport supplies incoming
    messages from the scheduled sender. Only the verifier requests fresh coins.
    An absent or malformed frame aborts the run. -/
def Protocol.runParty {X Y : Inputs} (a : Protocol Done X Y) (who : Party) (x : X who)
    (send : List Party → ByteArray → IO Unit)
    (receive : Party → Nat → IO ByteArray)
    (fresh : Nat → IO ByteArray) : IO (a.order.Seen who) := do
  let localSends : ∀ p, a.order.Sends Done p := fun p =>
    if h : who = p then h ▸ a.sends who x else a.order.padding
  let read := fun (n : Nat) (b : ByteArray) => do
    let some bits := Schedule.decodeCoins n b | throw (IO.userError "noncanonical frame")
    return bits
  let deliver := fun {n : Nat} (src : Party) (dst : List Party) (msg : Message n) => do
    if who == src then
      send dst (bytesOfBits msg.get)
      return msg
    if who ∈ dst then return Thunk.pure (← read n (← receive src n))
    return msg
  let coins := fun n (_ : Bits n) => do
    match who with
    | .verifier =>
      let b ← fresh n
      let bits ← read n b
      send [.prover] b
      return bits
    | .prover => read n (← receive .verifier n)
    | .attester _ => return fun _ => false
  let messages ← a.order.interpret deliver coins localSends
    (a.order.assign (fun _ => ()) (fun _ => false))
  return a.order.visible who messages

private def takeFrame (frames : IO.Ref (List ByteArray)) : IO ByteArray := do
  let b::rest ← frames.get | throw (IO.userError "missing frame")
  frames.set rest
  return b

/-- Compare the complete transcript, including private messages, inside
    the test harness. Only the verifier projection reaches the decision. -/
def Protocol.checkDriver {X Y : Inputs} (a : Protocol Done X Y) (x : ∀ p, X p)
    (coins : List ByteArray) : IO Bool := do
  let some t := a.order.recorded coins | throw (IO.userError "invalid challenge transcript")
  let remaining ← IO.mkRef coins
  let inbox ← IO.mkRef ([] : List (Party × ByteArray))
  let record := fun {n : Nat} (src : Party) (dst : List Party) (msg : Bits n) => do
    if src != .verifier && .verifier ∈ dst then
      inbox.modify ((src,bytesOfBits msg) :: ·)
  let messages ← a.order.drive record (fun n => do
    let b ← takeFrame remaining
    let some bits := Schedule.decodeCoins n b | throw (IO.userError "challenge width")
    return bits) (fun p => a.sends p (x p))
  unless (← remaining.get).isEmpty && a.order.sameMessages messages (a.play x t) do
    throw (IO.userError "driver transcript")
  inbox.modify List.reverse
  remaining.set coins
  let receive := fun src (_ : Nat) => do
    let (p,b)::rest ← inbox.get | throw (IO.userError "missing verifier message")
    unless p == src do throw (IO.userError "unexpected sender")
    inbox.set rest
    return b
  let seen ← a.runParty .verifier (x .verifier) (fun _ _ => return ()) receive
    (fun _ => takeFrame remaining)
  unless (← inbox.get).isEmpty && (← remaining.get).isEmpty do
    throw (IO.userError "unconsumed frames")
  let verdict := a.verify (x .verifier) seen
  unless verdict == a.run x t do throw (IO.userError "driver verdict")
  return verdict

end Verity
