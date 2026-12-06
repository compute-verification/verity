/-
`build`: a spec at its parameters to each party's algorithm, the one loop over the spec's order. A run is those
algorithms run against each other, and its value is the verifier's bit.
-/
module

public import Argument.Spec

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

/-- The message of the run itself at `place`. -/
def message (log : Log) (place : Nat) : Option Entry := log.find? fun e => e.run.isEmpty && e.place == place

end Log

/-- What a party does next. -/
inductive Move where
  /-- It sends its message of the round at `place` of the run `run`. -/
  | send (run : Path) (place : Nat) (receivers : List Party) (bytes : ByteArray)
  /-- The verifier sends the bit of the run `run`, its last round: accept, or its refusal by name. -/
  | output (run : Path) (place : Nat) (result : V Unit)
  /-- It aborts: it stops and sends nothing after. -/
  | abort (run : Path) (place : Nat) (reason : String)
  /-- The next message is another party's. -/
  | wait
  /-- The run is over for it. `bit` is the run's bit, which the verifier holds and no other party. -/
  | done (bit : Option ByteArray)

namespace Move

/-- The move of a run, as a move of the run that holds it at `place`. -/
def under (place : Nat) : Move → Move
  | .send run inner receivers bytes => .send (place :: run) inner receivers bytes
  | .output run inner result => .output (place :: run) inner result
  | .abort run inner reason => .abort (place :: run) inner reason
  | move => move

/-- Where a move is in the order: its run, then its place. -/
def position : Move → List Nat
  | .send run place .. | .output run place _ | .abort run place _ => run ++ [place]
  | .wait | .done _ => []

end Move

def senderRefusal (place : Nat) : String := s!"message {place}: its sender is not the order's"

def sizeRefusal (place got want : Nat) : String := s!"message {place}: it is {got} bytes, and the order's is {want}"

/-- **The loop**, the same for every party and every spec: party `p`'s next move in a run among `parties`, from the
order's entry at `place`, where `log` is what `p` holds of the run and `held` the entries of it before `place`. It
skips a round it is no party to. It checks the sender and the size of a message it receives. Where the next message
is its own, it computes it with the message's function, on `randomness n` for `n` fresh bytes. At a run of an
imported spec it is the same loop over that spec's order, on that run's log (`build_run`). -/
def Order.walk {W : Type} (p : Party) (log : Log) (randomness : Nat → ByteArray) :
    Order W → p.Reads W → List Party → Nat → Held → Move
  | .round m next, given, parties, place, held =>
    if !m.holds p then (next none).walk p log randomness given parties (place + 1) (held.push none)
    else
      match log.message place with
      | some e =>
        if e.sender != m.sender then .abort [] place (senderRefusal place)
        else if e.sender != p && e.bytes.size != m.size then .abort [] place (sizeRefusal place e.bytes.size m.size)
        else
          (next (if parties.all m.holds then some e.bytes else none)).walk p log randomness given parties (place + 1)
            (held.push (some e.bytes))
      | none =>
        if h : m.sender = p then
          match m.compute (h ▸ given) held (randomness m.randomness) with
          | .ok bytes =>
            if bytes.size != m.size then .abort [] place (sizeRefusal place bytes.size m.size)
            else .send [] place m.receivers bytes
          | .error reason => .abort [] place reason
        else .wait
  | .run input inside inner next, given, parties, place, held =>
    match (if inside.contains p then
        inner.walk p (log.inside place) randomness (Party.Reads.map input p given) inside 0 #[]
      else .done none) with
    | .done bit => next.walk p log randomness given parties (place + 1) (held.push bit)
    | move => move.under place
  | .last check, _, _, place, held =>
    if p != .verifier then .done none
    else
      match log.message place with
      | some e => if e.sender != .verifier then .abort [] place (senderRefusal place) else .done (some e.bytes)
      | none => .output [] place (check held)

/-- A party's algorithm: its next move, from what it holds and its randomness. Its state is what it holds. -/
abbrev Algorithm := Log → (randomness : Nat → ByteArray) → Move

/-- A spec's protocol: each party's algorithm, on a statement and what the party is given. -/
abbrev Protocol (S : Spec) := (p : Party) → S.Statement → p.Reads S.Input → Algorithm

/-- **`build`**: the protocol of `S` at `pp`. Each party's algorithm is the loop over `S`'s order. It reads `S` and
`pp` and nothing else. -/
def build (S : Spec) (pp : S.Params) : Protocol S := fun p x given log randomness =>
  (S.order pp x).walk p log randomness given S.parties 0 #[]

/-- **At a run of an imported spec, the loop is `build` of that spec**, on the run's log, right where the run is
used. -/
theorem build_run (S : Spec) (pp : S.Params) (x : S.Statement) {W : Type} (input : W → S.Input) (next : Order W)
    (p : Party) (log : Log) (randomness : Nat → ByteArray) (given : p.Reads W) (parties : List Party) (place : Nat)
    (held : Held) :
    (S.run pp x input next).walk p log randomness given parties place held =
      match (if S.parties.contains p then
          build S pp p x (Party.Reads.map input p given) (log.inside place) randomness
        else .done none) with
      | .done bit => next.walk p log randomness given parties (place + 1) (held.push bit)
      | move => move.under place := by
  rw [Spec.run, Order.walk, build]

/-- A refusal or an abort, for the record: in which run, whose, and why. -/
structure Refusal where
  run : Path
  party : Party
  reason : String
  deriving DecidableEq, Repr

/-- What a run leaves: its value, the verifier's bit, and its record, which no definition reads. -/
structure Record where
  bit : Bool := false
  log : Log := #[]
  refusals : Array Refusal := #[]

def STOPPED : String := "run: it stops before its last round"

def OUTPUT : String := "run: a party that is not the verifier sends a bit"

/-- **A run**: the algorithms of `parties` run against each other, where `coins p i n` is the `n` fresh bytes party
`p` draws after `i` messages. Each message reaches its receivers, and of the parties that can move, the one earliest
in the order does. The run ends at the verifier's bit of the run itself, which is its value. It ends with the value 0
where a party aborts or no party moves. Any algorithm can stand for a party; `build` gives the honest one. -/
def interaction (parties : List Party) (algorithm : Party → Algorithm) (coins : Party → Nat → Nat → ByteArray)
    (fuel : Nat) : Record :=
  go fuel {}
where
  go : Nat → Record → Record
    | 0, record => record
    | fuel + 1, record =>
      let moves := parties.filterMap fun p =>
        match algorithm p (record.log.of p) (coins p record.log.size) with
        | .wait | .done _ => none
        | move => some (p, move)
      let first : Option (Party × Move) := moves.foldl (init := none) fun first next =>
        match first with
        | some earlier => if next.2.position < earlier.2.position then some next else some earlier
        | none => some next
      match first with
      | some (p, .send run place receivers bytes) =>
        go fuel { record with log := record.log.push ⟨run, place, p, receivers, bytes⟩ }
      | some (.verifier, .output run place result) =>
        let record := { record with
          log := record.log.push ⟨run, place, .verifier, [], if result.isOk then ACCEPT else REJECT⟩
          refusals := match result with
            | .error reason => record.refusals.push ⟨run, .verifier, reason⟩
            | .ok _ => record.refusals }
        if run.isEmpty then { record with bit := result.isOk } else go fuel record
      | some (p, .output run _ _) => { record with refusals := record.refusals.push ⟨run, p, OUTPUT⟩ }
      | some (p, .abort run _ reason) => { record with refusals := record.refusals.push ⟨run, p, reason⟩ }
      | _ => { record with refusals := record.refusals.push ⟨[], .verifier, STOPPED⟩ }

namespace Spec

variable (S : Spec)

/-- **The honest run** of `S` at `pp` on the statement `x`: every party runs the algorithm `build` gives it, on what
`given` gives it. -/
def honest (pp : S.Params) (x : S.Statement) (given : (p : Party) → p.Reads S.Input)
    (coins : Party → Nat → Nat → ByteArray) (fuel : Nat) : Record :=
  interaction S.parties (fun p => build S pp p x (given p)) coins fuel

/-- **The verifier's bit as a function of what it holds**: the messages it received and the random strings it sent,
labelled. The verifier's algorithm is run over them, and it computes each run's bit again. -/
def verdict (pp : S.Params) (x : S.Statement) (held : Log) (fuel : Nat) : V Unit :=
  go fuel (held.filter fun e => e.sender != .verifier || !e.receivers.isEmpty)
where
  go : Nat → Log → V Unit
    | 0, _ => throw STOPPED
    | fuel + 1, log =>
      match build S pp .verifier x () log fun _ => .empty with
      | .output [] _ result => result
      | .output run place result =>
        go fuel (log.push ⟨run, place, .verifier, [], if result.isOk then ACCEPT else REJECT⟩)
      | .abort _ _ reason => throw reason
      | _ => throw STOPPED

end Spec

end Core
