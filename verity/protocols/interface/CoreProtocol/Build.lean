module

public import CoreProtocol.Spec

/-!
`build`: a spec at its parameters to each party's algorithm, the one loop over the spec's order. A run is those
algorithms run against each other, and its value is the verifier's bit.
-/

@[expose] public section

namespace Core

open Flock (V)

/-- A run inside a run: the place, in each order from the outermost, of the run it is inside. `[]` is the run itself. -/
abbrev Path := List Nat

/-- An entry of a log: a message, labelled with its run and its place in that run's order. -/
structure Entry where
  run : Path
  place : Nat
  sender : Party
  receivers : List Party
  bytes : ByteArray
  /-- The holder's clock when it sent or received the message. -/
  time : Nat := 0

/-- The messages of a run and of the runs inside it, in the order they were sent. -/
abbrev Log := Array Entry

namespace Log

/-- What party `p` holds of a log: the messages it sent or received. -/
def of (log : Log) (p : Party) : Log := log.filter fun e => e.sender == p || e.receivers.contains p

/-- The log of the run at `place`: its messages and those of the runs inside it. -/
def inside (log : Log) (place : Nat) : Log :=
  log.filterMap fun e =>
    match e.run with
    | first :: rest => if first == place then some { e with run := rest } else none
    | [] => none

/-- The log without the run at `place`. -/
def outside (log : Log) (place : Nat) : Log := log.filter fun e => e.run.head? != some place

/-- The message of the run itself at `place`, the first where the log has two. -/
def message (log : Log) (place : Nat) : Option Entry := log.find? fun e => e.run.isEmpty && e.place == place

/-- The log without `message place`. -/
def without (log : Log) (place : Nat) : Log :=
  match log.findFinIdx? fun e => e.run.isEmpty && e.place == place with
  | some i => log.eraseIdx i
  | none => log

/-- The log without the verifier's entries to no one: its bits, and its messages to no one. -/
def withoutOwn (log : Log) : Log := log.filter fun e => e.sender != .verifier || !e.receivers.isEmpty

end Log

def programRefusal (id name : String) : String := s!"device: it has no function {name} of {id}"

/-- What a party's device gives it at a move. -/
structure Capabilities where
  /-- `n` fresh bytes, or none where the device has yet to flip them. -/
  randomness : Nat → Option ByteArray := fun _ => none
  /-- Its clock's reading. -/
  now : Nat := 0
  /-- What it stores under a spec's id. -/
  kept : String → Option ByteArray := fun _ => none
  /-- Its functions, by a spec's id and the name the spec gives. The loop runs none: where a message names one, the
  device sends that function of the bytes the loop gives. -/
  program : String → String → ByteArray → V ByteArray := fun id name _ => throw (programRefusal id name)

/-- What a party does next. -/
inductive Move where
  /-- It sends its message of the round at `place` of the run `run`, a run of the spec `spec`: `bytes`, or where
  `program` names a function its device has for `spec`, that function of `bytes`. Where `kept`, its device stores the
  message under `spec`. -/
  | send (run : Path) (place : Nat) (receivers : List Party) (bytes : ByteArray) (spec : String)
      (program : Option String) (kept : Bool)
  /-- The verifier sends the bit of the run `run`, its last round: accept, or its refusal by name. -/
  | output (run : Path) (place : Nat) (result : V Unit)
  /-- It aborts: it stops and sends nothing after. -/
  | abort (run : Path) (place : Nat) (reason : String)
  /-- Its next message needs `bytes` fresh bytes of its device. -/
  | flip (bytes : Nat)
  /-- The next message is another party's, which is late past `wake` on its clock, or its own, which it sends past
  `wake`. `senders` are the parties whose messages it waits for, in the run and in the runs it goes on into. -/
  | wait (wake : Option Nat) (senders : List Party)
  /-- The run is over for it. `bit` is the run's bit, which the verifier holds and no other party. -/
  | done (bit : Option Stamped)

namespace Move

/-- The move of a run, as a move of the run that holds it at `place`. -/
def under (place : Nat) : Move → Move
  | .send run inner receivers bytes spec program kept => .send (place :: run) inner receivers bytes spec program kept
  | .output run inner result => .output (place :: run) inner result
  | .abort run inner reason => .abort (place :: run) inner reason
  | move => move

/-- Where a move is in the order: its run, then its place. -/
def position : Move → List Nat
  | .send run place .. | .output run place _ | .abort run place _ => run ++ [place]
  | .flip _ | .wait _ _ | .done _ => []

end Move

/-- The earlier of two times to wake at. -/
def sooner : Option Nat → Option Nat → Option Nat
  | some a, some b => some (min a b)
  | some a, none | none, some a => some a
  | none, none => none

/-- What a party waits for: when to wake, and the parties whose messages it waits for. -/
abbrev Waits := Option Nat × List Party

/-- A wait, joined to those of the runs before it. -/
def Waits.and (wake : Option Nat) (senders : List Party) : Option Waits → Waits
  | some (earlier, others) => (sooner earlier wake, others ++ senders.filter (!others.contains ·))
  | none => (wake, senders)

def senderRefusal (place : Nat) : String := s!"message {place}: its sender is not the order's"

def sizeRefusal (place got want : Nat) : String := s!"message {place}: it is {got} bytes, and the order's is {want}"

def lateRefusal (place : Nat) : String := s!"message {place}: it is past its deadline"

def orderRefusal (place : Nat) : String := s!"message {place}: the order has no message of the party's there"

/-- What a party does at a round it is a party to. -/
inductive Step where
  | move (move : Move)
  /-- It holds the round's message, and the order goes on: with the message where the order reads it (`read`), the
  rest of what the party holds of the run that the order has yet to reach, and what it holds of the entries before. -/
  | on (read : Option ByteArray) (log : Log) (held : Held)

/-- **A party's step at a round** it is a party to, the entry `held.size` of the order of a run of the spec `id`. It
checks the sender, the size and the deadline of a message it receives. Where the message is its own to send, it
waits for its clock where the message has an earliest time, and computes it with the message's function. -/
def Message.step {W : Type} (m : Message W) (p : Party) (device : Capabilities) (id : String) (parties : List Party)
    (given : p.Reads W) (log : Log) (held : Held) : Step :=
  let place := held.size
  let base := held.base m.since
  let due : Option Nat := if m.sender == p then none else m.deadline.bind fun d => base.map (· + d)
  let start : Option Nat := m.earliest.bind fun t => base.map (· + t)
  match log.message place with
  | some e =>
    if e.sender != m.sender then .move (.abort [] place (senderRefusal place))
    else if e.sender != p && !m.fits e.bytes.size then .move (.abort [] place (sizeRefusal place e.bytes.size m.size))
    else if due.any (· < e.time) then .move (.abort [] place (lateRefusal place))
    else .on (if m.read parties then some e.bytes else none) (log.without place) (held.push (some ⟨e.bytes, e.time⟩))
  | none =>
    .move <|
      if h : m.sender = p then
        if start.any (device.now ≤ ·) then .wait start []
        else match (if m.randomness == 0 then some .empty else device.randomness m.randomness) with
        | none => .flip m.randomness
        | some randomness =>
          match m.compute { given := h ▸ given, held, randomness, now := device.now, kept := device.kept id } with
          | .ok bytes =>
            if m.program.isNone && !m.fits bytes.size then .abort [] place (sizeRefusal place bytes.size m.size)
            else .send [] place m.receivers bytes id m.program m.kept
          | .error reason => .abort [] place reason
      else if due.any (· < device.now) then .abort [] place (lateRefusal place)
      else .wait due [m.sender]

/-- **A party's move at a run's last round**, the entry `held.size` of the order: a message it received that the
order never reached is the verifier's refusal, and any other party's abort. The run's bit is the verifier's entry to
no one there. -/
def lastMove (p : Party) (device : Capabilities) (id : String) (check : View Unit → V Unit) (log : Log) (held : Held) :
    Move :=
  let place := held.size
  if p != .verifier then
    match log.find? (·.sender != p) with
    | some stray => .abort stray.run stray.place (orderRefusal stray.place)
    | none => .done none
  else
    match log.find? fun e => e.run.isEmpty && e.place == place && e.sender == p && e.receivers.isEmpty with
    | some bit => .done (some ⟨bit.bytes, bit.time⟩)
    | none =>
      .output [] place <|
        match log.find? (·.sender != p) with
        | some stray => throw (orderRefusal stray.place)
        | none => check { given := (), held, randomness := .empty, now := device.now, kept := device.kept id }

/-- **The loop**, the same for every party and every spec: party `p`'s next move in a run of the spec `id` among
`parties`, where `log` is what `p` holds of the run that the order has yet to reach, and `held` what it holds of the
entries before. The place of an entry of the order is `held.size`.

It skips a round it is no party to, and at any other it takes its step (`Message.step`). At a run of an imported spec
it is the same loop over that spec's order, on that run's log (`build_run`). While it waits in a run (`waits`), it
goes on into the runs that follow, and it stops at the next round. At the last round it makes its last move
(`lastMove`). -/
def Order.walk {W : Type} (p : Party) (device : Capabilities) :
    Order W → String → List Party → p.Reads W → Log → Held → (waits : Option Waits) → Move
  | .round m next, id, parties, given, log, held, waits =>
    if !m.holds p then (next none).walk p device id parties given log (held.push none) waits
    else if let some (wake, senders) := waits then .wait wake senders
    else
      match m.step p device id parties given log held with
      | .move move => move
      | .on read log held => (next read).walk p device id parties given log held none
  | .run inner input inside order next, id, parties, given, log, held, waits =>
    let place := held.size
    match (if inside.contains p then
        order.walk p device inner inside (Party.Reads.map (input · held) p given) (log.inside place) #[] none
      else .done none) with
    | .done bit => next.walk p device id parties given (log.outside place) (held.push bit) waits
    | .wait wake senders => next.walk p device id parties given (log.outside place) (held.push none)
        (some (Waits.and wake senders waits))
    | move => move.under place
  | .last check, id, _, _, log, held, waits =>
    if let some (wake, senders) := waits then .wait wake senders
    else lastMove p device id check log held

/-- A party's algorithm: its next move, from what it holds and what its device gives it. Its state is what it holds. -/
abbrev Algorithm := Log → Capabilities → Move

/-- **`build`**: party `p`'s algorithm in the protocol of `S` at `pp`, on a statement and what the party is given. It
is the loop over `S`'s order. It reads `S` and `pp` and nothing else. -/
def build (S : Spec) (pp : S.Params) (p : Party) (x : S.Statement) (given : p.Reads S.Input) : Algorithm :=
  fun log device => (S.order pp x).walk p device S.id S.parties given log #[] none

/-- **At a run of an imported spec, the loop is `build` of that spec**, on the run's log, right where the run is
used. -/
theorem build_run (S : Spec) (pp : S.Params) (x : S.Statement) {W : Type} (input : W → S.Input) (next : Order W)
    (p : Party) (device : Capabilities) (id : String) (parties : List Party) (given : p.Reads W) (log : Log) (held : Held)
    (waits : Option Waits) :
    (S.run pp x input next).walk p device id parties given log held waits =
      match (if S.parties.contains p then
          build S pp p x (Party.Reads.map input p given) (log.inside held.size) device
        else .done none) with
      | .done bit => next.walk p device id parties given (log.outside held.size) (held.push bit) waits
      | .wait wake senders =>
        next.walk p device id parties given (log.outside held.size) (held.push none)
          (some (Waits.and wake senders waits))
      | move => move.under held.size := by
  rw [Spec.run, Order.walk, build]

/-- A refusal or an abort, for the record: in which run, whose, and why. -/
structure Refusal where
  run : Path
  party : Party
  reason : String
  deriving DecidableEq, Repr

/-- What a run leaves: its value, the verifier's bit, and its record, which no definition reads. An entry's time is
the number of messages and waits before it. -/
structure Run where
  bit : Bool := false
  log : Log := #[]
  /-- The times no party could move and one waited for its clock. -/
  waits : Nat := 0
  refusals : Array Refusal := #[]
  /-- What each party's device stores, under which id, the newest first. -/
  kept : List (Party × String × ByteArray) := []

def STOPPED : String := "run: it stops before its last round"

def OUTPUT : String := "run: a party that is not the verifier sends a bit"

/-- **The party a tie goes to**, of two whose moves are at one position: the verifier, then the attesters by name, then
the prover. -/
def Party.ahead : Party → Party → Bool
  | .verifier, .verifier => false
  | .verifier, _ => true
  | .attester a, .attester b => decide (a < b)
  | .attester _, .prover => true
  | _, _ => false

/-- Of the move picked so far and the next one, the one earlier in the order, or at one position the one whose party
`Party.ahead` puts first. -/
def pickNext : Option (Party × Move) → Party × Move → Option (Party × Move)
  | some earlier, next =>
    if next.2.position < earlier.2.position then some next
    else if earlier.2.position < next.2.position then some earlier
    else if next.1.ahead earlier.1 then some next else some earlier
  | none, next => some next

/-- **The move a step makes**: of the parties that move, the one earliest in the order (`pickNext`), whatever the
order of `moves`. -/
def firstMove (moves : List (Party × Move)) : Option (Party × Move) :=
  (moves.filter fun (_, move) =>
    match move with
    | .flip _ | .wait _ _ | .done _ => false
    | _ => true).foldl pickNext none

/-- **A run**: the algorithms of `parties` run against each other, where `device p i` is what party `p`'s device gives
it after `i` messages and waits. Each message reaches its receivers at once, and of the parties that can move, the one
earliest in the order does (`firstMove`), a tie going to the party `Party.ahead` puts first. Where none can and one
waits for its clock, that is one wait. The run ends at the verifier's
bit of the run itself, which is its value. It ends with the value 0 where a party aborts or no party moves. Any
algorithm can stand for a party; `build` gives the honest one. -/
def interaction (parties : List Party) (algorithm : Party → Algorithm) (device : Party → Nat → Capabilities) (fuel : Nat) :
    Run :=
  go fuel {}
where
  /-- What `p` holds of the run, on its own clock. -/
  holds (run : Run) (p : Party) : Log := (run.log.of p).map fun e => { e with time := (device p e.time).now }
  /-- `p`'s device now, with what the run has had it store. -/
  now (run : Run) (p : Party) : Capabilities :=
    let d := device p (run.log.size + run.waits)
    { d with kept := fun id => ((run.kept.find? fun k => k.1 == p && k.2.1 == id).map (·.2.2)).or (d.kept id) }
  go : Nat → Run → Run
    | 0, run => run
    | fuel + 1, run =>
      let all := parties.map fun p => (p, algorithm p (holds run p) (now run p))
      match firstMove all with
      | some (p, .send path place receivers bytes spec program kept) =>
        match (match program with
          | some name => (now run p).program spec name bytes
          | none => pure bytes) with
        | .ok sent =>
          go fuel { run with
            log := run.log.push ⟨path, place, p, receivers, sent, run.log.size + run.waits⟩
            kept := if kept then (p, spec, sent) :: run.kept else run.kept }
        | .error reason => { run with refusals := run.refusals.push ⟨path, p, reason⟩ }
      | some (.verifier, .output path place result) =>
        let run := { run with
          log := run.log.push
            ⟨path, place, .verifier, [], if result.isOk then ACCEPT else REJECT, run.log.size + run.waits⟩
          refusals := match result with
            | .error reason => run.refusals.push ⟨path, .verifier, reason⟩
            | .ok _ => run.refusals }
        if path.isEmpty then { run with bit := result.isOk } else go fuel run
      | some (p, .output path _ _) => { run with refusals := run.refusals.push ⟨path, p, OUTPUT⟩ }
      | some (p, .abort path _ reason) => { run with refusals := run.refusals.push ⟨path, p, reason⟩ }
      | _ =>
        if all.any fun (_, move) => move matches .wait (some _) _ then go fuel { run with waits := run.waits + 1 }
        else { run with refusals := run.refusals.push ⟨[], .verifier, STOPPED⟩ }

namespace Spec

variable (S : Spec)

/-- **The honest run** of `S` at `pp` on the statement `x`: every party runs the algorithm `build` gives it, on what
`given` gives it. -/
def honest (pp : S.Params) (x : S.Statement) (given : (p : Party) → p.Reads S.Input) (device : Party → Nat → Capabilities)
    (fuel : Nat) : Run :=
  interaction S.parties (fun p => build S pp p x (given p)) device fuel

/-- **The verifier's bit at the clock's reading `now`**, as a function of what it holds: the messages it received and
those it sent, labelled, with its timestamps. The verifier's algorithm is run over them, its clock reading `now`, and
it computes again each run's bit and each message it sends to no one (`Log.withoutOwn`). -/
def verdictAt (pp : S.Params) (x : S.Statement) (now : Nat) (held : Log) (fuel : Nat)
    (kept : String → Option ByteArray := fun _ => none) : V Unit :=
  go fuel held.withoutOwn
where
  go : Nat → Log → V Unit
    | 0, _ => throw STOPPED
    | fuel + 1, log =>
      match build S pp .verifier x () log { now, kept } with
      | .output [] _ result => result
      | .output run place result =>
        go fuel (log.push ⟨run, place, .verifier, [], if result.isOk then ACCEPT else REJECT, now⟩)
      | .send run place [] bytes _ none _ => go fuel (log.push ⟨run, place, .verifier, [], bytes, now⟩)
      | .abort _ _ reason => throw reason
      | _ => throw STOPPED

/-- **The verifier's bit as a function of what it holds**: `verdictAt` with its clock at its latest timestamp of what
the verdict reads. -/
def verdict (pp : S.Params) (x : S.Statement) (held : Log) (fuel : Nat)
    (kept : String → Option ByteArray := fun _ => none) : V Unit :=
  S.verdictAt pp x (held.withoutOwn.foldl (fun t e => max t e.time) 0) held fuel kept

end Spec

end Core
