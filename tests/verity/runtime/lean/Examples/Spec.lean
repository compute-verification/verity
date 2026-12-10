module

public import CoreProtocol.Host
public import Base.Hash
meta import CoreProtocol.Host
meta import Base.Hash

/-!
Toy specs, and toy specs that import another, which the `#guard`s run. None is Verity's.
-/

@[expose] public section

namespace Core.SpecExample

open Flock (V)
open Lean (Json)

def xor (a b : ByteArray) : ByteArray := ⟨Array.zipWith (· ^^^ ·) a.data b.data⟩

def ECHO_VALUES : String := "echo: the first message is not the values"

def ECHO_ANSWER : String := "echo: the third message is not the first under the random string"

def ECHO_ZERO : String := "echo: the prover answers no random string that is all zero"

/-- A spec of two parties. The statement is the values, which are the prover's input too. The prover sends them, the
verifier sends a random string of their length, and the prover answers with the values XOR the random string. It
aborts where the random string is all zero. -/
def echo : Spec where
  id := "example/echo"
  Params := Unit
  Statement := ByteArray
  Input := ByteArray
  parties := [.prover, .verifier]
  order _ values :=
    .round { sender := .prover, receivers := [.verifier], size := values.size, compute := fun view => pure view.given }
      fun _ =>
    .round (.random .verifier [.prover] values.size) fun _ =>
    .round { sender := .prover, receivers := [.verifier], size := values.size,
             compute := fun view =>
               if (view.held.bytes 1).data.all (· == 0) then throw ECHO_ZERO
               else pure (xor (view.held.bytes 0) (view.held.bytes 1)) }
      fun _ =>
    .last fun view =>
      if view.held.bytes 0 != values then throw ECHO_VALUES
      else if view.held.bytes 2 != xor (view.held.bytes 0) (view.held.bytes 1) then throw ECHO_ANSWER
      else pure ()

def OPENED : String := "opened: the message is not the statement"

/-- A spec of two parties and one round before the last: the prover sends the statement's values, which are its
input, and the verifier compares. -/
def opened : Spec where
  id := "example/opened"
  Params := Unit
  Statement := ByteArray
  Input := ByteArray
  parties := [.prover, .verifier]
  order _ values :=
    .round { sender := .prover, receivers := [.verifier], size := values.size, compute := fun view => pure view.given }
      fun _ =>
    .last fun view => if view.held.bytes 0 != values then throw OPENED else pure ()

structure AuditParams where
  /-- How many blocks the attester asks for. -/
  challenges : Nat
  /-- Bytes in a block. -/
  block : Nat
  /-- How long the prover has to answer a challenge. -/
  deadline : Nat

def MEMORY : Party := .attester "memory"

/-- Bytes in a random string that names a block. -/
def INDEX : Nat := 2

/-- The block that the random string `r` names among `n`. -/
def index (r : ByteArray) (n : Nat) : Nat := r.foldl (fun a b => a * 256 + b.toNat) 0 % n

/-- The record of a run's challenges: every random string with its answer, in order. -/
def record (pp : AuditParams) (held : Held) : ByteArray :=
  (held.extract 0 (2 * pp.challenges)).foldl (fun acc e => acc ++ (e.map (·.bytes)).getD .empty) .empty

def AUDIT_RECORD : String := "audit: the prover's record is not the one the attester's digest names"

def AUDIT_ANSWER : String := "audit: an answer is not the statement's block"

/-- `audit`'s order with `left` challenges to go. -/
def auditOrder (pp : AuditParams) (digests : Array ByteArray) : (left : Nat) → Order ByteArray
  | left + 1 =>
    .round (.random MEMORY [.prover] INDEX) fun _ =>
    .round { sender := .prover, receivers := [MEMORY], size := pp.block, deadline := some pp.deadline,
             compute := fun view =>
               let j := index (view.held.bytes (view.held.size - 1)) digests.size
               pure (view.given.extract (j * pp.block) ((j + 1) * pp.block)) }
      fun _ => auditOrder pp digests left
  | 0 =>
    .round { sender := MEMORY, receivers := [.verifier], size := 64,
             compute := fun view => pure (Flock.Sha512.hash (record pp view.held)) }
      fun _ =>
    .round { sender := .prover, receivers := [.verifier], size := pp.challenges * (INDEX + pp.block),
             compute := fun view => pure (record pp view.held) }
      fun _ =>
    .last fun view => do
      let answers := view.held.bytes (2 * pp.challenges + 1)
      if Flock.Sha512.hash answers != view.held.bytes (2 * pp.challenges) then throw AUDIT_RECORD
      for j in [0:pp.challenges] do
        let start := j * (INDEX + pp.block)
        let r := answers.extract start (start + INDEX)
        let block := answers.extract (start + INDEX) (start + INDEX + pp.block)
        if digests[index r digests.size]? != some (Flock.Sha512.hash block) then throw AUDIT_ANSWER

/-- A spec of three parties, with the shape of a memory audit. The statement is the SHA-512 of each block of a store,
and the prover's input is the store. For each challenge the attester sends the prover a random string, which names a
block, and the prover answers with the block by the deadline. The attester then sends the verifier the SHA-512 of its
record, and the prover sends the verifier the record, which stands where a protocol of Verity's has a zero-knowledge
proof. The verifier checks the record against the attester's digest, and each answer against the statement. -/
def audit : Spec where
  id := "example/audit"
  Params := AuditParams
  Statement := Array ByteArray
  Input := ByteArray
  parties := [.prover, MEMORY, .verifier]
  order pp digests := auditOrder pp digests pp.challenges

structure Sampled (Inner : Type) where
  /-- Blocks in the trace. -/
  blocks : Nat
  /-- Bytes in a block. -/
  block : Nat
  /-- How many blocks the verifier samples. -/
  samples : Nat := 2
  inner : Inner

def SAMPLED : String := "sampled: a sampled block's run is rejected"

/-- A toy spec that imports `S`, with SPOT's shape. The prover sends the trace, which is its input. The verifier
sends a random string, which names the sampled blocks. Then there is one run of `S` for each sampled block, on the
statement `statement block`, where the prover's input is `input` of that block of its own trace. The verifier accepts
where every one of those runs ended with accept. -/
def sampled (S : Spec) (statement : ByteArray → S.Statement) (input : ByteArray → S.Input) : Spec :=
  let parties := (Party.prover :: .verifier :: S.parties).eraseDups
  { id := s!"sampled({S.id})"
    Params := Sampled S.Params
    Statement := Unit
    Input := ByteArray
    parties
    order := fun pp _ =>
      .round { sender := .prover, receivers := parties.erase .prover, size := pp.blocks * pp.block,
               compute := fun view => pure view.given }
        fun trace =>
      .round (.random .verifier (parties.erase .verifier) (pp.samples * INDEX)) fun coins =>
        let block (trace : ByteArray) (k : Nat) : ByteArray :=
          let j := index ((coins.getD .empty).extract (k * INDEX) ((k + 1) * INDEX)) pp.blocks
          trace.extract (j * pp.block) ((j + 1) * pp.block)
        S.each pp.inner ((List.range pp.samples).map fun k => statement (block (trace.getD .empty) k))
          (fun held k => input (block held k))
          (.last fun view =>
            if Held.accepts (view.held.extract 2 view.held.size) then pure () else throw SAMPLED) }

/-- A check's refusal, `none` when it accepts. -/
def refusal {α : Type} : V α → Option String
  | .ok _ => none
  | .error e => some e

/-- A record's refusals and aborts, in order. -/
def refusals (r : Run) : List (Path × Party × String) := r.refusals.toList.map fun f => (f.run, f.party, f.reason)

/-- A message a move sends, with its run and its place. -/
def sends : Move → Option (Path × Nat × ByteArray)
  | .send run place _ bytes .. => some (run, place, bytes)
  | _ => none

/-- The fresh bytes a move asks the device for. -/
def flips : Move → Option Nat
  | .flip n => some n
  | _ => none

/-- A move waits, with the time by which the awaited message is late. -/
def waits : Move → Option (Option Nat)
  | .wait wake _ => some wake
  | _ => none

/-- The parties whose messages a move waits for. -/
def senders : Move → List Party
  | .wait _ senders => senders
  | _ => []

/-- An entry of a log that a `verdict` is asked for. -/
def entry (place : Nat) (sender : Party) (bytes : ByteArray) (run : Path := []) (time : Nat := 0) : Entry :=
  ⟨run, place, sender, [if sender == .verifier then .prover else .verifier], bytes, time⟩

/-- An algorithm that runs `honest`, but for its message at `place` of the run `run`, where it sends `bytes`. -/
def deviating (honest : Algorithm) (run : Path) (place : Nat) (bytes : ByteArray) : Algorithm := fun log device =>
  match honest log device with
  | .send run' place' receivers sent spec program kept =>
    .send run' place' receivers (if run' == run && place' == place then bytes else sent) spec program kept
  | move => move

/-- A device whose every fresh string is `coins`, and whose clock reads the number of messages so far. -/
def fixed (coins : ByteArray) : Party → Nat → Capabilities := fun _ i => { randomness := fun _ => some coins, now := i }

/-- A device for the guards: after `i` messages its fresh bytes are the byte `i + 1` repeated, and its clock reads
`i`. -/
def counting : Party → Nat → Capabilities := fun _ i =>
  { randomness := fun n => some ⟨Array.replicate n (i + 1).toUInt8⟩, now := i }

def v : ByteArray := ⟨#[1, 2]⟩
def c : ByteArray := ⟨#[7, 9]⟩
def zero : ByteArray := ⟨#[0, 0]⟩

/-- The honest run of `echo` on the statement `values`, where the prover's input is `v` and the verifier's random
string is `coins`. -/
def echoRun (values coins : ByteArray) : Run := echo.honest () values (Party.given v) (fixed coins) 8

#guard (echoRun v c).bit
#guard (echoRun v c).log.map (·.bytes) == #[v, c, xor v c, ACCEPT]
#guard (echoRun v c).log.map (·.place) == #[0, 1, 2, 3]
#guard refusals (echoRun v c) == []
#guard !(echoRun c c).bit
#guard refusals (echoRun c c) == [([], .verifier, ECHO_VALUES)]
#guard (echoRun c c).log.map (·.bytes) == #[v, c, xor v c, REJECT]
#guard !(echoRun v zero).bit
#guard refusals (echoRun v zero) == [([], .prover, ECHO_ZERO)]
#guard (echoRun v zero).log.size == 2
#guard sends (build echo () .prover v v #[] {}) == some ([], 0, v)
#guard waits (build echo () .verifier v () #[] {}) == some none
#guard flips (build echo () .verifier v () #[entry 0 .prover v] {}) == some 2
#guard sends (build echo () .verifier v () #[entry 0 .prover v] { randomness := fun _ => some c }) == some ([], 1, c)
#guard refusal (echo.verdict () v ((echoRun v c).log.of .verifier) 8) == none
#guard refusal (echo.verdict () v #[entry 0 .prover v, entry 1 .verifier c, entry 2 .prover (xor v c)] 8) == none
#guard refusal (echo.verdict () v #[entry 0 .prover v, entry 1 .verifier c, entry 2 .prover v] 8) == some ECHO_ANSWER
#guard refusal (echo.verdict () v #[entry 0 .prover v, entry 1 .verifier c] 8) == some STOPPED
#guard refusal (echo.verdict () v #[entry 0 .prover ⟨#[7]⟩] 8) == some (sizeRefusal 0 1 2)
#guard refusal (echo.verdict () v #[entry 0 .verifier v] 8) == some (senderRefusal 0)

def blocks : Array ByteArray := #[⟨#[1, 2]⟩, ⟨#[3, 4]⟩, ⟨#[5, 6]⟩]
def store : ByteArray := blocks.foldl (· ++ ·) .empty
def altered : ByteArray := ⟨#[1, 2, 3, 4, 5, 7]⟩
def digests : Array ByteArray := blocks.map Flock.Sha512.hash
def pp : AuditParams := { challenges := 2, block := 2, deadline := 5 }

/-- The honest run of `audit` where the prover's input is the store `held`. -/
def auditRun (held : ByteArray) : Run := audit.honest pp digests (Party.given held) counting 16

#guard (auditRun store).bit
#guard (auditRun store).log.size == 7
#guard ((auditRun store).log.of .verifier).map (·.place) == #[4, 5, 6]
#guard ((auditRun store).log.of MEMORY).map (·.place) == #[0, 1, 2, 3, 4]
#guard ((auditRun store).log.of .prover).map (·.place) == #[0, 1, 2, 3, 5]
#guard refusal (audit.verdict pp digests ((auditRun store).log.of .verifier) 8) == none
#guard !(auditRun altered).bit
#guard refusals (auditRun altered) == [([], .verifier, AUDIT_ANSWER)]
#guard refusal (audit.verdict pp digests
    #[entry 4 MEMORY (Flock.Sha512.hash store), entry 5 .prover ⟨Array.replicate 8 0⟩] 8) == some AUDIT_RECORD

/-! A spec for each statement of a family (`Spec.forEach`): one run for each member, each on its own statement and with its own input. -/

/-- The honest run of `echo.forEach` on `members`, where member `k`'s prover holds `held k` and each random string is
`coins`. -/
def forEachRun (members : List ByteArray) (coins : ByteArray) (held : Nat → ByteArray := fun k => members.getD k v) :
    Run :=
  echo.forEach.honest () members (Party.given held) (fixed coins) 64

#guard echo.forEach.id == "forEach(example/echo)" && echo.forEach.parties == [.verifier, .prover]
#guard (forEachRun [v, v] c).bit
#guard (forEachRun [v, v] c).log.map (·.run) == #[[0], [0], [0], [0], [1], [1], [1], [1], []]
#guard (forEachRun [v, v] c).log.map (·.bytes) == #[v, c, xor v c, ACCEPT, v, c, xor v c, ACCEPT, ACCEPT]
#guard (forEachRun [v, c] ⟨#[1, 1]⟩).log.map (·.bytes)
  == #[v, ⟨#[1, 1]⟩, xor v ⟨#[1, 1]⟩, ACCEPT, c, ⟨#[1, 1]⟩, xor c ⟨#[1, 1]⟩, ACCEPT, ACCEPT]
#guard (forEachRun [v, v, v] c).log.size == 13
#guard (forEachRun [] c).bit && (forEachRun [] c).log.size == 1
#guard (echo.forEach.forEach.honest () [[v, v], [v, v]] (Party.given fun _ _ => v) (fixed c) 64).bit
#guard (echo.forEach.forEach.honest () [[v, v], [v, v]] (Party.given fun _ _ => v) (fixed c) 64).log.any (·.run == [1, 1])
#guard refusals (forEachRun [v, c] c fun _ => v) == [([1], .verifier, ECHO_VALUES), ([], .verifier, FOR_EACH)]

/-- A list of three specs, of two, three and two parties. -/
def three : Spec := .all [echo, audit, echo.forEach]

/-- The honest run of `three`, where the prover's input to `audit` is the store `held`. -/
def threeRun (held : ByteArray) : Run :=
  three.honest ((), pp, (), ()) (v, digests, [v, v, v], ()) (Party.given (v, held, fun _ => v, ())) counting 128

#guard three.id == "[example/echo, example/audit, forEach(example/echo)]"
#guard three.parties == [.verifier, .prover, MEMORY]
#guard (threeRun store).bit
#guard refusals (threeRun store) == []
#guard ((threeRun store).log.filter (·.sender == MEMORY)).all (·.run == [1])
#guard (((threeRun store).log.filter (·.run.length == 1)).map (·.run)).toList.eraseDups == [[0], [1], [2]]
#guard (sends (build three ((), pp, (), ()) MEMORY (v, digests, [v, v, v], ()) .empty #[] (counting MEMORY 0)))
  == some ([1], 0, ⟨#[1, 1]⟩)
#guard !(threeRun altered).bit
#guard refusals (threeRun altered) == [([1], .verifier, AUDIT_ANSWER), ([], .verifier, ALL)]
-- before any message, the verifier waits in all three runs: for the prover in the first and third, and for the
-- attester in the second
#guard senders (build three ((), pp, (), ()) .verifier (v, digests, [v, v, v], ()) () #[] {}) == [.prover, MEMORY]
#guard ((Spec.all []).honest () () (Party.given ()) counting 4).bit

/-- Two specs on one value: the list's statement holds it once, and each entry's statement is built from it. -/
def tied : Spec := (Spec.all [echo, opened]).on "example/tied" fun (values : ByteArray) => (values, values, ())

def tiedRun (first second : ByteArray) : Run := tied.honest ((), (), ()) v (Party.given (first, second, ())) counting 64

#guard tied.id == "example/tied" && tied.parties == [.verifier, .prover]
#guard (tiedRun v v).bit
#guard refusals (tiedRun v c) == [([1], .verifier, OPENED), ([], .verifier, ALL)]
#guard refusals (tiedRun c v) == [([0], .verifier, ECHO_VALUES), ([], .verifier, ALL)]

def SIZED : String := "sized: the statement is not the parameters' length"

/-- `echo` taking a length and the values: its parameters and statement where the values are that long, and else the
verifier's refusal. -/
def sized : Spec :=
  echo.taking "example/sized" fun (n : Nat) (values : ByteArray) =>
    if values.size == n then pure ((), values) else throw SIZED

def sizedRun (n : Nat) (values : ByteArray) : Run := sized.honest n values (Party.given v) (fixed c) 8

#guard sized.id == "example/sized" && sized.parties == echo.parties
#guard (sizedRun 2 v).bit && (sizedRun 2 v).log.map (·.bytes) == (echoRun v c).log.map (·.bytes)
#guard refusals (sizedRun 2 c) == [([], .verifier, ECHO_VALUES)]
-- where the function refuses, the order is the verifier's last round alone, and it refuses by that name
#guard refusals (sizedRun 3 v) == [([], .verifier, SIZED)]
#guard (sizedRun 3 v).log.map (·.bytes) == #[REJECT]

/-! A spec with its statement said in the run (`Spec.adaptive`): the prover's first message is the statement, the run
after it is the spec's on that statement, and the verifier's bit is that run's. -/

def adaptiveEcho : Spec := echo.adaptive "adaptive(example/echo)" (fun _ => 8) pure

/-- The honest run of `adaptiveEcho` where the prover says the statement `said` and holds `v`. -/
def adaptiveRun (said : ByteArray) : Run := adaptiveEcho.honest () () (Party.given (said, v)) (fixed c) 16

#guard adaptiveEcho.id == "adaptive(example/echo)" && adaptiveEcho.parties == echo.parties
#guard (adaptiveRun v).bit && refusals (adaptiveRun v) == []
#guard (adaptiveRun v).log.map (·.run) == #[[], [1], [1], [1], [1], []]
#guard (adaptiveRun v).log.map (·.bytes) == #[v, v, c, xor v c, ACCEPT, ACCEPT]
#guard ((adaptiveRun v).log.inside 1).map (·.bytes) == (echoRun v c).log.map (·.bytes)
-- a prover that says one statement and holds another
#guard refusals (adaptiveRun c) == [([1], .verifier, ECHO_VALUES), ([], .verifier, ADAPTIVE)]
#guard refusals (adaptiveRun ⟨Array.replicate 9 0⟩) == [([], .prover, sizeRefusal 0 9 8)]

def DIGESTS : String := "digests: not 64 bytes each"

/-- `audit`'s statement from bytes: the digests, one after another. -/
def digestsOf (bytes : ByteArray) : V (Array ByteArray) :=
  if bytes.size % 64 != 0 then throw DIGESTS
  else pure ((Array.range (bytes.size / 64)).map fun i => bytes.extract (64 * i) (64 * i + 64))

def adaptiveAudit : Spec := audit.adaptive "adaptive(example/audit)" (fun _ => 256) digestsOf

def auditSaid : ByteArray := digests.foldl (· ++ ·) .empty

def adaptiveAuditRun (said : ByteArray) : Run :=
  adaptiveAudit.honest pp () (Party.given (said, store)) counting 32

#guard adaptiveAudit.parties == audit.parties && audit.parties.length == 3
#guard (adaptiveAuditRun auditSaid).bit && (adaptiveAuditRun auditSaid).log.size == 10
-- with an attester in the run, the verifier sends every party the statement the prover said
#guard ((adaptiveAuditRun auditSaid).log.extract 0 2).map (fun e => (e.sender, e.receivers, e.bytes == auditSaid))
  == #[(.prover, [.verifier], true), (.verifier, [.prover, MEMORY], true)]
#guard ((adaptiveAuditRun auditSaid).log.extract 2 9).all (·.run == [2])
#guard refusals (adaptiveAuditRun (auditSaid.extract 0 100)) == [([], .verifier, statementRefusal DIGESTS)]
#guard refusal (adaptiveAudit.verdict pp () ((adaptiveAuditRun auditSaid).log.of .verifier) 32) == none
-- a record whose relay is not the first message
#guard refusal (adaptiveAudit.verdict pp ()
  (((adaptiveAuditRun auditSaid).log.of .verifier).modify 0 fun e => { e with bytes := e.bytes.extract 0 64 }) 32)
  == some RELAYED

/-- Two entries on one statement, which the prover says once. -/
def adaptiveTied : Spec := tied.adaptive "adaptive(example/tied)" (fun _ => 8) pure

def adaptiveTiedRun (said first second : ByteArray) : Run :=
  adaptiveTied.honest ((), (), ()) () (Party.given (said, first, second, ())) counting 64

#guard (adaptiveTiedRun v v v).bit
#guard refusals (adaptiveTiedRun c v c)
  == [([1, 0], .verifier, ECHO_VALUES), ([1], .verifier, ALL), ([], .verifier, ADAPTIVE)]

/-- A device for the guards: after `i` messages its fresh bytes are `i`, `i + 1` and so on, and its clock reads `i`. -/
def rising : Party → Nat → Capabilities := fun _ i =>
  { randomness := fun n => some ⟨(Array.range n).map fun k => (i + k).toUInt8⟩, now := i }

def trace : ByteArray := ⟨#[1, 2, 3, 4, 5, 6]⟩
def sampling : Sampled echo.Params := { blocks := 3, block := 2, inner := () }
def sampledEcho : Spec := sampled echo (fun block => block) (fun block => block)

/-- A run of `sampledEcho` where the prover's algorithm is `prover` of the honest one on the trace `held`. -/
def sampledRun (held : ByteArray) (prover : Algorithm → Algorithm := fun honest => honest) : Run :=
  interaction sampledEcho.parties
    (fun p => if p == .prover then prover (build sampledEcho sampling p () (Party.given held p))
      else build sampledEcho sampling p () (Party.given held p))
    rising 64

#guard sampledEcho.id == "sampled(example/echo)"
#guard (sampledRun trace).bit
#guard (sampledRun trace).log.size == 11
#guard ((sampledRun trace).log.filter fun e => e.place == 0 && !e.run.isEmpty).map (·.bytes)
  == #[⟨#[1, 2]⟩, ⟨#[3, 4]⟩]
#guard refusals (sampledRun ⟨#[1, 2, 3]⟩) == [([], .prover, sizeRefusal 0 3 6)]
#guard refusals (sampledRun trace fun honest => deviating honest [] 0 ⟨#[1, 2, 3]⟩)
  == [([], .verifier, sizeRefusal 0 3 6)]
#guard refusals (sampledRun trace fun honest => deviating honest [3] 2 zero)
  == [([3], .verifier, ECHO_ANSWER), ([], .verifier, SAMPLED)]
#guard !(sampledRun trace fun honest => deviating honest [3] 2 zero).bit
#guard refusals (sampledRun trace fun honest log device =>
    if log.isEmpty then .send [2] 3 [.verifier] ACCEPT "" none false else honest log device)
  == [([2], .verifier, orderRefusal 3), ([], .verifier, SAMPLED)]
#guard refusals (sampledRun trace fun _ _ _ => .done none) == [([], .verifier, STOPPED)]
#guard refusals (sampledRun trace fun _ _ _ => .abort [] 0 "mine") == [([], .prover, "mine")]
#guard refusals (sampledRun trace fun _ _ _ => .output [] 0 (pure ())) == [([], .prover, OUTPUT)]

/-- The honest run of `sampled S` on `trace`, where a sampled block is the statement of its run of `S` and the
prover's input to it. -/
def sampledOver (S : Spec) (inner : S.Params) (block : ByteArray → S.Statement) (input : ByteArray → S.Input) :
    Run :=
  (sampled S block input).honest { blocks := 3, block := 2, inner } () (Party.given trace) rising 128

#guard (sampledOver echo () (fun b => b) (fun b => b)).log.map (·.bytes) == (sampledRun trace).log.map (·.bytes)
#guard (sampledOver opened () (fun b => b) (fun b => b)).bit
#guard (sampledOver opened () (fun b => b) (fun b => b)).log.size == 7
#guard (sampledOver echo.forEach () (fun b => [b, b]) (fun b _ => b)).bit
#guard (sampledOver audit pp (fun _ => digests) (fun _ => store)).bit
#guard ((sampledOver audit pp (fun _ => digests) (fun _ => store)).log.filter (·.sender == MEMORY)).all
  (·.run.length == 1)
#guard refusals (sampledOver opened () (fun _ => zero) (fun b => b))
  == [([2], .verifier, OPENED), ([3], .verifier, OPENED), ([], .verifier, SAMPLED)]


/-! A deadline. The attester's clock reads ten a message, so the prover's answer reaches it ten after its challenge,
and `pp`'s deadline is five. -/

/-- `counting`, but for the attester's clock, which reads `rate` a message. -/
def slow (rate : Nat) : Party → Nat → Capabilities := fun p i =>
  if p == MEMORY then { counting p i with now := rate * i } else counting p i

#guard (audit.honest pp digests (Party.given store) (slow 5) 16).bit
#guard refusals (audit.honest pp digests (Party.given store) (slow 10) 16) == [([], MEMORY, lateRefusal 1)]
#guard !(audit.honest pp digests (Party.given store) (slow 10) 16).bit
#guard refusals (interaction audit.parties
    (fun p => if p == .prover then fun _ _ => .wait none [] else build audit pp p digests (Party.given store p))
    (slow 10) 16) == [([], MEMORY, lateRefusal 1)]
#guard waits (build audit pp MEMORY digests .empty #[⟨[], 0, MEMORY, [.prover], zero, 7⟩] { now := 9 })
  == some (some 12)
#guard senders (build audit pp MEMORY digests .empty #[⟨[], 0, MEMORY, [.prover], zero, 7⟩] { now := 9 })
  == [.prover]

/-! The order of messages. A party holds a message that comes before the order reaches its place. At a run's last
round it aborts on a message the order never reached, and on the second of two at one place. -/

/-- A run of `echo` where the prover's algorithm is `prover` of the honest one. -/
def echoWith (prover : Algorithm → Algorithm) : Run :=
  interaction echo.parties (fun p => if p == .prover then prover (build echo () p v (Party.given v p)) else build echo () p v (Party.given v p))
    (fixed c) 16

#guard refusals (echoWith fun honest log device =>
    if log.size == 1 then .send [] 0 [.verifier] v "" none false else honest log device)
  == [([], .verifier, orderRefusal 0)]
#guard refusals (echoWith fun honest log device =>
    if log.isEmpty then .send [] 9 [.verifier] v "" none false else honest log device)
  == [([], .verifier, orderRefusal 9)]
#guard refusals (echoWith fun honest log device =>
    if log.isEmpty then .send [5] 0 [.verifier] v "" none false else honest log device)
  == [([], .verifier, orderRefusal 0)]
#guard refusal (echo.verdict () v #[entry 2 .prover (xor v c), entry 0 .prover v, entry 1 .verifier c] 8) == none

/-! Runs that follow one another interleave: while the prover waits in the first run of `echo.forEach`, it sends in the
second, and it waits at the round after both. -/

#guard sends (build echo.forEach () .prover [v, v] (fun _ => v) #[entry 0 .prover v [0]] {}) == some ([1], 0, v)
#guard waits (build echo.forEach () .prover [v, v] (fun _ => v) #[entry 0 .prover v [0], entry 0 .prover v [1]] {})
  == some none
#guard sends (build echo.forEach () .prover [v, v] (fun _ => v)
    #[entry 0 .prover v [0], entry 0 .prover v [1], entry 1 .verifier c [1]] {}) == some ([1], 2, xor v c)
#guard refusal (echo.forEach.verdict () [v, v]
    #[entry 0 .prover v [0], entry 0 .prover v [1], entry 1 .verifier c [1], entry 1 .verifier c [0],
      entry 2 .prover (xor v c) [1], entry 2 .prover (xor v c) [0]] 8) == none

/-! A message to two receivers. The order reads it only from a sender the auditor trusts. -/

def SHARED : String := "shared: the order does not read the message"

/-- `sender` sends one byte to the two other parties, and the verifier accepts where the order reads it. -/
def shared (sender : Party) : Spec where
  id := "example/shared"
  Params := Unit
  Statement := Unit
  Input := Unit
  parties := [.prover, MEMORY, .verifier]
  order _ _ :=
    .round { sender, receivers := [Party.prover, MEMORY, .verifier].erase sender, size := 1,
             compute := fun _ => pure ⟨#[7]⟩ }
      fun message => .last fun _ => if message.isSome then pure () else throw SHARED

#guard ((shared MEMORY).honest () () (Party.given ()) counting 4).bit
#guard refusals ((shared .prover).honest () () (Party.given ()) counting 4) == [([], .verifier, SHARED)]

/-! What a party keeps between runs. -/

def COUNTED : String := "counted: the attester's count is not the statement's"

/-- The attester keeps a count of its runs: it stores one more than what its device stores, and sends the verifier
the count. The statement is the count. -/
def counted : Spec where
  id := "example/counted"
  Params := Unit
  Statement := Nat
  Input := Unit
  parties := [MEMORY, .verifier]
  order _ count :=
    .round { sender := MEMORY, receivers := [], size := 1, kept := true,
             compute := fun view => pure ⟨#[((view.kept.map (·.foldl (fun _ b => b) 0)).getD 0) + 1]⟩ }
      fun _ =>
    .round { sender := MEMORY, receivers := [.verifier], size := 1, compute := fun view => pure (view.held.bytes 0) }
      fun _ =>
    .last fun view => if view.held.bytes 1 == ⟨#[count.toUInt8]⟩ then pure () else throw COUNTED

/-- A run of `counted` on the statement `count`, where the attester's device stores `kept`. -/
def countedRun (count : Nat) (kept : List (Party × String × ByteArray) := []) : Run :=
  counted.honest () count (Party.given ()) (fun p i =>
    { counting p i with kept := fun id => (kept.find? fun k => k.1 == p && k.2.1 == id).map (·.2.2) }) 8

#guard (countedRun 1).bit
#guard (countedRun 1).kept.map (·.2.1) == ["example/counted"]
#guard (countedRun 2 (countedRun 1).kept).bit
#guard (countedRun 3 (countedRun 2 (countedRun 1).kept).kept).bit
#guard refusals (countedRun 1 (countedRun 1).kept) == [([], .verifier, COUNTED)]
#guard ((countedRun 1).log.of .verifier).map (·.place) == #[1, 2]

/-! A function of the device. The loop gives the bytes, and the device sends its function of them. -/

def SIGNED : String := "signed: the message is not the statement under the key"

/-- The attester sends the statement under its device's key, with the device's function `sign`. A toy: the verifier
checks with the same key, which is the spec's parameter. -/
def signed : Spec where
  id := "example/signed"
  Params := ByteArray
  Statement := ByteArray
  Input := Unit
  parties := [MEMORY, .verifier]
  order key x :=
    .round { sender := MEMORY, receivers := [.verifier], size := 64, program := some "sign",
             compute := fun _ => pure x }
      fun _ => .last fun view => if view.held.bytes 0 == Flock.Sha512.hash (key ++ x) then pure () else throw SIGNED

/-- `counting`, with the function `sign` under `key` for the spec `id`. -/
def signing (key : ByteArray) (id : String := signed.id) : Party → Nat → Capabilities := fun p i =>
  { counting p i with program := fun spec name m =>
      if spec == id && name == "sign" then pure (Flock.Sha512.hash (key ++ m)) else throw (programRefusal spec name) }

#guard (signed.honest c v (Party.given ()) (signing c) 4).bit
#guard refusals (signed.honest c v (Party.given ()) (signing v) 4) == [([], .verifier, SIGNED)]
#guard refusals (signed.honest c v (Party.given ()) counting 4) == [([], MEMORY, programRefusal signed.id "sign")]
-- a function of that name which the device has for another spec is not this spec's
#guard refusals (signed.honest c v (Party.given ()) (signing c "example/other") 4)
  == [([], MEMORY, programRefusal signed.id "sign")]
#guard refusals (signed.honest c v (Party.given ()) (fun p i => { counting p i with program := fun _ _ m => pure m }) 4)
  == [([], .verifier, sizeRefusal 0 2 64)]

/-! Times that count from a named message. -/

structure WindowParams where
  /-- How long after its first ask the attester closes the window, on its own clock. -/
  window : Nat
  /-- How long after that the second answer still reaches the attester. -/
  deadline : Nat

def WINDOWED : String := "windowed: the attester's message is not its close"

/-- A toy with the shape of a window. The attester asks twice, and the prover answers each ask with its input. The
second answer is late past `window + deadline` after the first ask, whenever the attester asked again, and the
attester tells the verifier the window is closed past `window` after its first ask. -/
def windowed : Spec where
  id := "example/windowed"
  Params := WindowParams
  Statement := Unit
  Input := ByteArray
  parties := [.prover, MEMORY, .verifier]
  order pp _ :=
    let ask (next : Order ByteArray) : Order ByteArray := .round (.random MEMORY [.prover] INDEX) fun _ => next
    let answer (deadline : Option Nat) (next : Order ByteArray) : Order ByteArray :=
      .round { sender := .prover, receivers := [MEMORY], size := 2, deadline, since := some 0,
               compute := fun view => pure view.given }
        fun _ => next
    ask <| answer none <| ask <| answer (some (pp.window + pp.deadline)) <|
    .round { sender := MEMORY, receivers := [.verifier], size := 1, earliest := some pp.window, since := some 0,
             compute := fun _ => pure ACCEPT }
      fun _ =>
    .last fun view => if view.held.bytes 4 == ACCEPT then pure () else throw WINDOWED

def WINDOW : WindowParams := { window := 10, deadline := 3 }

def windowRun (device : Party → Nat → Capabilities) : Run := windowed.honest WINDOW () (Party.given v) device 64

/-- What the attester holds of a run of `windowed` after `count` messages: it asked at 7 and at 9, and each answer
reached it a tick later. -/
def windowHeld (count : Nat) : Log :=
  (#[⟨[], 0, MEMORY, [.prover], zero, 7⟩, ⟨[], 1, .prover, [MEMORY], v, 8⟩, ⟨[], 2, MEMORY, [.prover], zero, 9⟩,
     ⟨[], 3, .prover, [MEMORY], v, 10⟩] : Log).extract 0 count

#guard (windowRun counting).bit
#guard (windowRun counting).waits == 7
#guard (windowRun counting).log.map (·.time) == #[0, 1, 2, 3, 11, 12]
#guard (windowRun (slow 4)).bit && (windowRun (slow 4)).waits == 0
#guard refusals (windowRun (slow 5)) == [([], MEMORY, lateRefusal 3)]
#guard waits (build windowed WINDOW MEMORY () .empty (windowHeld 3) { now := 20 }) == some (some 20)
#guard (build windowed WINDOW MEMORY () .empty (windowHeld 3) { now := 21 }) matches .abort [] 3 _
#guard waits (build windowed WINDOW MEMORY () .empty (windowHeld 4) { now := 17 }) == some (some 17)
#guard sends (build windowed WINDOW MEMORY () .empty (windowHeld 4) { now := 18 }) == some ([], 4, ACCEPT)

/-! A long order, for the loop's benchmark: rounds of one byte, the prover's and the verifier's in turn. -/

/-- The rounds from the `k`-th, `left` of them, and the last round, which accepts. Round `k`'s byte is `k`'s low
byte. -/
def longOrder : (left k : Nat) → Order Unit
  | 0, _ => .last fun _ => pure ()
  | left + 1, k =>
    .round { sender := if k % 2 == 0 then .prover else .verifier,
             receivers := [if k % 2 == 0 then .verifier else .prover], size := 1,
             compute := fun _ => pure ⟨#[k.toUInt8]⟩ }
      fun _ => longOrder left (k + 1)

/-- A spec of two parties whose order is `n` rounds of one byte, the statement `n`. -/
def long : Spec where
  id := "example/long"
  Params := Unit
  Statement := Nat
  Input := Unit
  parties := [.prover, .verifier]
  order _ n := longOrder n 0

#guard (long.honest () (5 : Nat) (Party.given ()) counting 16).bit
#guard (long.honest () (5 : Nat) (Party.given ()) counting 16).log.map (·.sender)
  == #[.prover, .verifier, .prover, .verifier, .prover, .verifier]

/-! A party as its subparties (`CoreProtocol.Subparties`). Run together, they send what the party sends. -/

/-- The honest run of `S`, where party `p` is its subparties `parts` run together. -/
def subpartiesRun (S : Spec) (pp : S.Params) (x : S.Statement) (given : (p : Party) → p.Reads S.Input) (p : Party)
    (parts : Subparties) (device : Party → Nat → Capabilities) (fuel : Nat) : Run :=
  interaction S.parties
    (fun q => if q == p then parts.together fun k => subparty S pp q x (given q) parts k
      else build S pp q x (given q))
    device fuel

/-- A run's messages, in order: each one's run, place, sender and bytes. -/
def messages (r : Run) : List (Path × Nat × Party × ByteArray) :=
  r.log.toList.map fun e => (e.run, e.place, e.sender, e.bytes)

/-- The party in every run that `sampled` imports. -/
def PROOFS : Subparties := [[[none]]]

/-- The party in the first entry of `three`, and the party in the third. -/
def ENTRIES : Subparties := [[[some 0]], [[some 2]]]

/-- The party in the third entry's second run, and the party in the rest of the third entry. -/
def NESTED : Subparties := [[[some 2, some 1]], [[some 2]]]

/-- What the prover in `sampledEcho`'s runs is shared of the run itself: the trace and the random string. -/
def sampledHeld : Log := #[entry 0 .prover trace, entry 1 .verifier ⟨#[0, 1, 0, 2]⟩]

def threeIn (p : Party) (parts : Subparties) : Run :=
  subpartiesRun three ((), pp, (), ()) (v, digests, [v, v, v], ()) (Party.given (v, store, fun _ => v, ())) p parts
    counting 128

#guard Runs.has [none, some 1] [4, 1] && !Runs.has [none, some 1] [4] && !Runs.has [none] [4, 1]
#guard Runs.over [none] [4, 1] && Runs.over [] [4] && !Runs.over [some 2] [] && Runs.under [some 2, none] [2]
#guard [PROOFS.owner [], PROOFS.owner [3], PROOFS.owner [3, 0]] == [0, 1, 1]
-- a run is the subparty's that names the innermost run that holds it, and the earlier one's where two name the same
#guard Subparties.owner [[[some 2]], [[some 2, none]], [[none]]] [2, 0, 5] == 2
#guard Subparties.owner [[[some 2]], [[some 2, none]], [[none]]] [2] == 1
#guard Subparties.owner [[[some 2]], [[some 2, none]], [[none]]] [1, 0] == 3
#guard ENTRIES.shares 0 [0] == [1] && ENTRIES.shares 1 [0] == [0] && ENTRIES.shares 0 [1] == []
-- a subparty holds the rounds of the runs its own are inside, which the first one shares with it
#guard ENTRIES.shares 0 [] == [1, 2] && PROOFS.shares 1 [2] == [0]
#guard messages (subpartiesRun sampledEcho sampling () (Party.given trace) .prover PROOFS rising 64)
  == messages (sampledRun trace)
#guard messages (subpartiesRun sampledEcho sampling () (Party.given trace) .verifier PROOFS rising 64)
  == messages (sampledRun trace)
#guard (subpartiesRun sampledEcho sampling () (Party.given trace) .verifier PROOFS rising 64).bit
#guard messages (threeIn .prover ENTRIES) == messages (threeRun store)
#guard messages (threeIn .verifier ENTRIES) == messages (threeRun store)
#guard messages (threeIn MEMORY [[[some 1]]]) == messages (threeRun store)
#guard messages (threeIn .verifier NESTED) == messages (threeRun store) && (threeIn .verifier NESTED).bit
-- the first subparty alone makes no move in another's runs, so the run stops
#guard refusals (interaction sampledEcho.parties
    (fun q => if q == .prover then subparty sampledEcho sampling q () (Party.given trace q) PROOFS 0
      else build sampledEcho sampling q () (Party.given trace q)) rising 64) == [([], .verifier, STOPPED)]
-- the prover in the runs waits for the run's two rounds, and then sends in its first run
#guard senders (subparty sampledEcho sampling .prover () trace PROOFS 1 #[] {}) == [.prover]
#guard senders (subparty sampledEcho sampling .prover () trace PROOFS 1 (sampledHeld.extract 0 1) {}) == [.prover]
#guard sends (subparty sampledEcho sampling .prover () trace PROOFS 1 sampledHeld {}) == some ([2], 0, ⟨#[3, 4]⟩)
#guard sends (build sampledEcho sampling .prover () trace sampledHeld {}) == some ([2], 0, ⟨#[3, 4]⟩)
-- the first subparty waits for the one in the runs, and for no other party
#guard senders (subparty sampledEcho sampling .prover () trace PROOFS 0 sampledHeld {}) == [.prover]
-- the fresh bytes of a message are flipped by the subparty that sends it
#guard flips (subparty sampledEcho sampling .verifier () () PROOFS 1
    (sampledHeld.push (entry 0 .prover ⟨#[3, 4]⟩ [2])) {}) == some 2
#guard senders (subparty sampledEcho sampling .verifier () () PROOFS 0
    (sampledHeld.push (entry 0 .prover ⟨#[3, 4]⟩ [2])) {}) == [.verifier]
-- a subparty is over once the order is past its runs
#guard (subparty three ((), pp, (), ()) .prover (v, digests, [v, v, v], ()) (v, store, fun _ => v, ()) ENTRIES 1
    (ENTRIES.held 1 ((threeRun store).log.of .prover)) {}) matches .done none
-- the verifier's first subparty reads the bit of another's run from what that one shares, and computes none
#guard senders (subparty three ((), pp, (), ()) .verifier (v, digests, [v, v, v], ()) () [[[some 0]]] 0
    (((threeRun store).log.of .verifier).filter fun e => !(e.run == [0] && e.place == 3)) {}) == [.verifier]

/-! The toys with their texts, which `core-spec-example` hosts. -/

def hex (j : Json) : V ByteArray := do Flock.unhex (← Flock.J.asStr j "hex")

def unit : Json → V Unit := fun _ => pure ()

def hostedEcho : Hosted := { spec := echo, params := unit, statement := hex, input := pure }

def hostedOpened : Hosted := { spec := opened, params := unit, statement := hex, input := pure }

def hostedAudit : Hosted where
  spec := audit
  params j := do
    pure { challenges := ← Flock.J.nat j "challenges" "audit", block := ← Flock.J.nat j "block" "audit",
           deadline := ← Flock.J.nat j "deadline" "audit" }
  statement j := do (← Flock.J.asArr j "audit").mapM hex
  input := pure

/-- `h` for each statement of a family, with its texts: the statement is an array, a member each, and every member's prover is given
the prover's input. -/
def hostedForEach (h : Hosted) : Hosted where
  spec := h.spec.forEach
  params := h.params
  statement j := do pure (← (← Flock.J.asArr j "forEach").mapM h.statement).toList
  input bytes := do
    let input ← h.input bytes
    pure fun _ => input

def hostedSampled : Hosted where
  spec := sampledEcho
  params j := do
    pure { blocks := ← Flock.J.nat j "blocks" "sampled", block := ← Flock.J.nat j "block" "sampled",
           samples := ← Flock.J.nat j "samples" "sampled", inner := () }
  statement := unit
  input := pure

def hostedCounted : Hosted where
  spec := counted
  params := unit
  statement j := Flock.J.asNat j "counted"
  input _ := pure ()

def hostedSigned : Hosted := { spec := signed, params := hex, statement := hex, input := fun _ => pure () }

def hostedWindowed : Hosted where
  spec := windowed
  params j := do
    pure { window := ← Flock.J.nat j "window" "windowed", deadline := ← Flock.J.nat j "deadline" "windowed" }
  statement := unit
  input := pure

def hostedLong : Hosted where
  spec := long
  params := unit
  statement j := Flock.J.asNat j "long"
  input _ := pure ()

/-- `sized`, with its texts: the parameters are the length, and the statement the values' hex. -/
def hostedSized : Hosted :=
  hostedEcho.taking sized.id (Flock.J.asNat · "sized") hex fun n values =>
    if values.size == n then pure ((), values) else throw SIZED

/-- The toys with their texts, each with a statement said in the run (`Hosted.asAdaptive`). Where its parameters bound
the statement, its text is at most what they allow: the attester's count is one byte, three digits at most, and the
sized toy's values are the parameters' length, as hex in quotes. -/
def HOSTED : List Hosted :=
  [hostedEcho.asAdaptive fun _ => Hosted.MESSAGE, hostedOpened.asAdaptive fun _ => Hosted.MESSAGE,
   hostedAudit.asAdaptive fun _ => Hosted.MESSAGE, (hostedForEach hostedEcho).asAdaptive fun _ => Hosted.MESSAGE, hostedSampled,
   hostedCounted.asAdaptive fun _ => 3, hostedSigned.asAdaptive fun _ => Hosted.MESSAGE, hostedWindowed,
   (Hosted.all [hostedEcho, hostedAudit, hostedForEach hostedEcho]).asAdaptive fun _ => Hosted.MESSAGE,
   hostedLong.asAdaptive fun _ => Hosted.MESSAGE, hostedSized.asAdaptive fun (n : Nat) => 2 * n + 2,
   (hostedForEach hostedLong).asAdaptive fun _ => Hosted.MESSAGE]

#guard HOSTED.map (·.spec.id) == ["adaptive(example/echo)", "adaptive(example/opened)", "adaptive(example/audit)",
  "adaptive(forEach(example/echo))", "sampled(example/echo)", "adaptive(example/counted)", "adaptive(example/signed)",
  "example/windowed", s!"adaptive({three.id})", "adaptive(example/long)", "adaptive(example/sized)",
  "adaptive(forEach(example/long))"]
#guard adaptiveEcho.id == "adaptive(example/echo)"
-- the prover's input is the statement's text and then the spec's input, each after its length
#guard (Hosted.answer HOSTED ("{\"ask\":\"honest\",\"spec\":\"adaptive(example/echo)\","
    ++ "\"params\":null,\"given\":\""
    ++ Flock.hexOf (Protocol.frame #["\"0102\"".toUTF8, v]) ++ "\",\"coins\":7,\"fuel\":16}")).startsWith "{\"bit\":true,"
#guard Hosted.answer HOSTED ("{\"ask\":\"honest\",\"spec\":\"adaptive(example/echo)\","
    ++ "\"params\":null,\"given\":\"0102\",\"coins\":7,\"fuel\":16}")
  == "{\"error\":\"" ++ Protocol.FRAME ++ "\"}"
/-- The answers to `lines`, asked of one process in order, each with the bytes of the file it names. -/
def askedWith (lines : List (String × Option ByteArray)) : List String :=
  (lines.foldl (fun (out, opened) (line, file) =>
    let (answer, opened, _) := Hosted.step HOSTED opened (Flock.JsonParse.parse line) file
    (out ++ [answer], opened)) (([] : List String), none)).1

def asked (lines : List String) : List String := askedWith (lines.map (·, none))

/-- The echo's statement as the prover says it, the JSON text of the values' hex, and that as hex. -/
def SAID : ByteArray := "\"0102\"".toUTF8

def SAID_HEX : String := Flock.hexOf SAID

/-- The echo's prover's input: the statement's text and then the values. -/
def GIVEN : ByteArray := Protocol.frame #[SAID, v]

/-- The entry of the statement's message, at the first place of the whole run, at the time `time`. -/
def saidEntry (hex : String) (time : Nat) : String :=
  s!"\{\"run\":[],\"place\":0,\"sender\":\"prover\",\"receivers\":[\"verifier\"],\"bytes\":\"{hex}\",\"time\":{time}}"

/-- The prover's send of the echo's statement, the answer naming the file `file` in place of the hex where there is one. -/
def saidSend (file : Option String := none) : String :=
  let bytes := match file with
    | some path => s!"\"bytes\":null,\"file\":\"{path}\""
    | none => s!"\"bytes\":\"{SAID_HEX}\""
  s!"\{{bytes},\"kept\":false,\"move\":\"send\",\"place\":0,\"program\":null,\"receivers\":[\"verifier\"],\"run\":[],\"spec\":\"adaptive(example/echo)\",\"to\":\{\"verifier\":0}}"

-- the prover says the statement first
#guard asked [s!"\{\"ask\":\"open\",\"spec\":\"adaptive(example/echo)\",\"params\":null,\"party\":\"prover\",\"given\":\"{Flock.hexOf GIVEN}\"}",
    "{\"ask\":\"next\",\"now\":0}"]
  == ["{\"open\":true}", saidSend]
-- the verifier waits for the statement and then for the values, and flips its random string once it holds them
#guard asked ["{\"ask\":\"open\",\"spec\":\"adaptive(example/echo)\",\"params\":null,\"party\":\"verifier\"}",
    "{\"ask\":\"next\",\"now\":0}",
    s!"\{\"ask\":\"hold\",\"entry\":{saidEntry SAID_HEX 3}}",
    "{\"ask\":\"next\",\"now\":3}",
    "{\"ask\":\"hold\",\"entry\":{\"run\":[1],\"place\":0,\"sender\":\"prover\",\"receivers\":[\"verifier\"],\"bytes\":\"0102\",\"time\":3}}",
    "{\"ask\":\"next\",\"now\":3}"]
  == ["{\"open\":true}", "{\"move\":\"wait\",\"senders\":[\"prover\"],\"wake\":null}", "{\"held\":1,\"share\":[]}",
    "{\"move\":\"wait\",\"senders\":[\"prover\"],\"wake\":null}", "{\"held\":2,\"share\":[]}",
    "{\"bytes\":2,\"move\":\"flip\"}"]
-- a request that names a file takes the file's bytes for the hex: what `open` gives the party, and the message `hold` adds
#guard askedWith [("{\"ask\":\"open\",\"spec\":\"adaptive(example/echo)\",\"params\":null,\"party\":\"prover\",\"file\":\"f\"}", some GIVEN),
    ("{\"ask\":\"next\",\"now\":0}", none)]
  == ["{\"open\":true}", saidSend]
#guard askedWith [("{\"ask\":\"open\",\"spec\":\"adaptive(example/echo)\",\"params\":null,\"party\":\"verifier\"}", none),
    ("{\"ask\":\"hold\",\"entry\":{\"run\":[],\"place\":0,\"sender\":\"prover\",\"receivers\":[\"verifier\"],\"time\":3},\"file\":\"f\"}", some SAID),
    ("{\"ask\":\"hold\",\"entry\":{\"run\":[1],\"place\":0,\"sender\":\"prover\",\"receivers\":[\"verifier\"],\"time\":3},\"file\":\"f\"}", some v),
    ("{\"ask\":\"next\",\"now\":3}", none)]
  == ["{\"open\":true}", "{\"held\":1,\"share\":[]}", "{\"held\":2,\"share\":[]}", "{\"bytes\":2,\"move\":\"flip\"}"]
/-- The echo's prover's answer to the `next` request `line`, and the file it writes before the answer leaves. -/
def echoNext (line : String) : String × Option (String × List UInt8) :=
  let (_, opened, _) := Hosted.step HOSTED none (Flock.JsonParse.parse
    s!"\{\"ask\":\"open\",\"spec\":\"adaptive(example/echo)\",\"params\":null,\"party\":\"prover\",\"given\":\"{Flock.hexOf GIVEN}\"}")
  let (answer, _, write) := Hosted.step HOSTED opened (Flock.JsonParse.parse line)
  (answer, write.map fun (path, bytes) => (path, bytes.toList))
-- a send's bytes past the bound a request states go to the file it names, which the answer names in place of the hex
#guard echoNext s!"\{\"ask\":\"next\",\"now\":0,\"write\":\"w\",\"inline\":{SAID.size - 1}}"
  == (saidSend (some "w"), some ("w", SAID.toList))
#guard echoNext s!"\{\"ask\":\"next\",\"now\":0,\"write\":\"w\",\"inline\":{SAID.size}}" == (saidSend, none)
/-- A message of the long toy's at place `k` of the run `run`: the prover's at an even place, the verifier's at an odd
one. -/
def longEntry (run : List Nat) (k : Nat) : String :=
  s!"\{\"run\":{run},\"place\":{k},\"sender\":\"{if k % 2 == 0 then "prover" else "verifier"}\",\"receivers\":[\"{if k % 2 == 0 then "verifier" else "prover"}\"],\"bytes\":\"{Flock.hexOf ⟨#[k.toUInt8]⟩}\",\"time\":{k}}"

/-- The prover of `adaptive(id)` at the statement whose text is `said`, opened with `check` or not and holding the
statement's message. -/
def saidOpen (id said : String) (check : Bool) : List String :=
  [s!"\{\"ask\":\"open\",\"spec\":\"adaptive({id})\",\"params\":null,\"party\":\"prover\",\"given\":\"{Flock.hexOf (Protocol.frame #[said.toUTF8, .empty])}\",\"check\":{check}}",
   s!"\{\"ask\":\"hold\",\"entry\":{saidEntry (Flock.hexOf said.toUTF8) 0}}"]

/-- The long toy's prover, opened with `check` or not, asked for its move after each of the first `n` messages of the
toy's run. -/
def longAsked (check : Bool) (n : Nat) : List String :=
  asked (saidOpen "example/long" "6" check ++ (List.range n).flatMap fun k =>
      [s!"\{\"ask\":\"hold\",\"entry\":{longEntry [1] k}}", "{\"ask\":\"next\",\"now\":9}"])
-- the move from the cursor is the walk's of every message held: checked at each move, and the same unchecked
#guard longAsked true 4 == longAsked false 4
#guard (longAsked true 4).getLast? == some
  "{\"bytes\":\"04\",\"kept\":false,\"move\":\"send\",\"place\":4,\"program\":null,\"receivers\":[\"verifier\"],\"run\":[1],\"spec\":\"example/long\",\"to\":{\"verifier\":0}}"
/-- The prover of runs of the long toy, of `sizes` rounds each, opened with `check` or not, asked for its move after
each of the first `n` messages of those runs. -/
def forEachAsked (check : Bool) (sizes : List Nat) (n : Nat) : List String :=
  let places := (sizes.zipIdx.flatMap fun (m, run) => (List.range m).map (run, ·)).take n
  asked (saidOpen "forEach(example/long)" s!"{sizes}" check ++ places.flatMap fun (run, k) =>
      [s!"\{\"ask\":\"hold\",\"entry\":{longEntry [1, run] k}}", "{\"ask\":\"next\",\"now\":9}"])
-- inside runs too, and across their ends
#guard forEachAsked true [3, 2, 4] 7 == forEachAsked false [3, 2, 4] 7
#guard (forEachAsked false [3, 2, 4] 7).getLast? == some
  "{\"bytes\":\"02\",\"kept\":false,\"move\":\"send\",\"place\":2,\"program\":null,\"receivers\":[\"verifier\"],\"run\":[1,2],\"spec\":\"example/long\",\"to\":{\"verifier\":0}}"
-- a message of a run the cursor passed sends it back to the order's start
#guard (asked (saidOpen "forEach(example/long)" "[2, 2]" false ++
    ["{\"ask\":\"hold\",\"entry\":{\"run\":[1,0],\"place\":0,\"sender\":\"prover\",\"receivers\":[\"verifier\"],\"bytes\":\"00\",\"time\":0}}",
     "{\"ask\":\"hold\",\"entry\":{\"run\":[1,0],\"place\":1,\"sender\":\"verifier\",\"receivers\":[\"prover\"],\"bytes\":\"01\",\"time\":1}}",
     "{\"ask\":\"next\",\"now\":2}", "{\"ask\":\"restarts\"}",
     "{\"ask\":\"hold\",\"entry\":{\"run\":[1,0],\"place\":2,\"sender\":\"verifier\",\"receivers\":[\"prover\"],\"bytes\":\"02\",\"time\":2}}",
     "{\"ask\":\"restarts\"}"])).drop 5 == ["{\"restarts\":0}", "{\"held\":4,\"share\":[]}", "{\"restarts\":1}"]
-- a `hold` that carries `next` answers with the move a `next` after it would
#guard asked ["{\"ask\":\"open\",\"spec\":\"adaptive(example/echo)\",\"params\":null,\"party\":\"verifier\"}",
    s!"\{\"ask\":\"hold\",\"entry\":{saidEntry SAID_HEX 3}}",
    "{\"ask\":\"hold\",\"entry\":{\"run\":[1],\"place\":0,\"sender\":\"prover\",\"receivers\":[\"verifier\"],\"bytes\":\"0102\",\"time\":3},\"next\":{\"now\":3}}"]
  == ["{\"open\":true}", "{\"held\":1,\"share\":[]}", "{\"held\":2,\"next\":{\"bytes\":2,\"move\":\"flip\"},\"share\":[]}"]
#guard Hosted.fileOf (Flock.JsonParse.parse "{\"ask\":\"hold\",\"file\":\"/tmp/f\"}") == some "/tmp/f"
#guard (Hosted.fileOf (Flock.JsonParse.parse "{\"ask\":\"hold\"}")).isNone
#guard asked ["{\"ask\":\"next\",\"now\":0}", "{\"ask\":\"open\",\"spec\":\"example/none\"}"]
  == ["{\"error\":\"open: no party's part is open\"}", "{\"error\":\"spec: example/none is none here\"}"]
#guard asked ["{\"ask\":\"open\",\"spec\":\"adaptive(example/counted)\",\"params\":null,\"party\":\"verifier\"}",
    "{\"ask\":\"keep\",\"id\":\"example/counted\",\"bytes\":\"zz\"}"]
  == ["{\"open\":true}", "{\"error\":\"" ++ (match Flock.unhex "zz" with | .error e => e | .ok _ => "") ++ "\"}"]
-- the honest run: the statement, then the toy's run on it and its bit, then the run's bit
#guard Hosted.answer HOSTED
    (s!"\{\"ask\":\"honest\",\"spec\":\"adaptive(example/opened)\",\"params\":null,\"given\":\"{Flock.hexOf GIVEN}\",\"coins\":7,\"fuel\":16}")
  == s!"\{\"bit\":true,\"log\":[\{\"bytes\":\"{SAID_HEX}\",\"place\":0,\"receivers\":[\"verifier\"],\"run\":[],\"sender\":\"prover\",\"time\":0}," ++
    "{\"bytes\":\"0102\",\"place\":0,\"receivers\":[\"verifier\"],\"run\":[1],\"sender\":\"prover\",\"time\":1}," ++
    "{\"bytes\":\"01\",\"place\":1,\"receivers\":[],\"run\":[1],\"sender\":\"verifier\",\"time\":2}," ++
    "{\"bytes\":\"01\",\"place\":2,\"receivers\":[],\"run\":[],\"sender\":\"verifier\",\"time\":3}],\"refusals\":[]}"

end Core.SpecExample
