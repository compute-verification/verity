module

public import Argument.Build
public import Argument.Commitment
public import Base.Hash
meta import Argument.Build
meta import Argument.Commitment
meta import Base.Hash

/-!
Two toy specs, two toy specs that import another, and a toy commitment scheme, which the `#guard`s run. None is
Verity's.
-/

@[expose] public section

namespace Core.Example

open Flock (V)
open ProofLayer (Scheme)

def xor (a b : ByteArray) : ByteArray := ⟨Array.zipWith (· ^^^ ·) a.data b.data⟩

/-- Entry `i` of what a party holds, empty where it holds none. -/
def bytes (held : Held) (i : Nat) : ByteArray := held[i]?.join.getD .empty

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
    .round { sender := .prover, receivers := [.verifier], size := values.size, compute := fun input _ _ => pure input }
      fun _ =>
    .round (.random .verifier [.prover] values.size) fun _ =>
    .round { sender := .prover, receivers := [.verifier], size := values.size,
             compute := fun _ held _ =>
               if (bytes held 1).data.all (· == 0) then throw ECHO_ZERO else pure (xor (bytes held 0) (bytes held 1)) }
      fun _ =>
    .last fun held =>
      if bytes held 0 != values then throw ECHO_VALUES
      else if bytes held 2 != xor (bytes held 0) (bytes held 1) then throw ECHO_ANSWER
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
    .round { sender := .prover, receivers := [.verifier], size := values.size, compute := fun input _ _ => pure input }
      fun _ =>
    .last fun held => if bytes held 0 != values then throw OPENED else pure ()

structure AuditParams where
  /-- How many blocks the attester asks for. -/
  challenges : Nat
  /-- Bytes in a block. -/
  block : Nat
  /-- Ticks the prover has to answer a challenge. -/
  deadline : Nat

def MEMORY : Party := .attester "memory"

/-- Bytes in a random string that names a block. -/
def INDEX : Nat := 2

/-- The block that the random string `r` names among `n`. -/
def index (r : ByteArray) (n : Nat) : Nat := r.foldl (fun a b => a * 256 + b.toNat) 0 % n

/-- The record of a run's challenges: every random string with its answer, in order. -/
def record (pp : AuditParams) (held : Held) : ByteArray :=
  (held.extract 0 (2 * pp.challenges)).foldl (fun acc e => acc ++ e.getD .empty) .empty

def AUDIT_RECORD : String := "audit: the prover's record is not the one the attester's digest names"

def AUDIT_BLOCK : String := "audit: an answer is not the statement's block"

/-- `audit`'s order with `left` challenges to go. -/
def auditOrder (pp : AuditParams) (digests : Array ByteArray) : (left : Nat) → Order ByteArray
  | left + 1 =>
    .round (.random MEMORY [.prover] INDEX) fun _ =>
    .round { sender := .prover, receivers := [MEMORY], size := pp.block, deadline := some pp.deadline,
             compute := fun store held _ =>
               let j := index (bytes held (held.size - 1)) digests.size
               pure (store.extract (j * pp.block) ((j + 1) * pp.block)) }
      fun _ => auditOrder pp digests left
  | 0 =>
    .round { sender := MEMORY, receivers := [.verifier], size := 64,
             compute := fun _ held _ => pure (Flock.Sha512.hash (record pp held)) }
      fun _ =>
    .round { sender := .prover, receivers := [.verifier], size := pp.challenges * (INDEX + pp.block),
             compute := fun _ held _ => pure (record pp held) }
      fun _ =>
    .last fun held => do
      let answers := bytes held (2 * pp.challenges + 1)
      if Flock.Sha512.hash answers != bytes held (2 * pp.challenges) then throw AUDIT_RECORD
      for j in [0:pp.challenges] do
        let start := j * (INDEX + pp.block)
        let r := answers.extract start (start + INDEX)
        let block := answers.extract (start + INDEX) (start + INDEX + pp.block)
        if digests[index r digests.size]? != some (Flock.Sha512.hash block) then throw AUDIT_BLOCK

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

/-- The parameters of a spec that imports one other: its own, then those of the spec it imports. -/
structure Repeated (Inner : Type) where
  /-- How many runs of the imported spec. -/
  times : Nat := 2
  inner : Inner

def REPEATED : String := "repeated: a run is rejected"

/-- A toy spec that imports `S`: `times` runs of `S` on one statement, and the verifier accepts where every one of
them ended with accept. -/
def repeated (S : Spec) : Spec where
  id := s!"repeated({S.id})"
  Params := Repeated S.Params
  Statement := S.Statement
  Input := S.Input
  parties := S.parties
  order pp x :=
    (List.range pp.times).foldr (fun _ rest => S.run pp.inner x (fun input => input) rest)
      (.last fun held => if held.all (· == some ACCEPT) then pure () else throw REPEATED)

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
statement `statement block`, where the prover's input is `input block`. The verifier accepts where every one of those
runs ended with accept. -/
def sampled (S : Spec) (statement : ByteArray → S.Statement) (input : ByteArray → S.Input) : Spec :=
  let parties := (Party.prover :: .verifier :: S.parties).eraseDups
  { id := s!"sampled({S.id})"
    Params := Sampled S.Params
    Statement := Unit
    Input := ByteArray
    parties
    order := fun pp _ =>
      .round { sender := .prover, receivers := parties.erase .prover, size := pp.blocks * pp.block,
               compute := fun trace _ _ => pure trace }
        fun trace =>
      .round (.random .verifier (parties.erase .verifier) (pp.samples * INDEX)) fun coins =>
        let block (k : Nat) : ByteArray :=
          let j := index ((coins.getD .empty).extract (k * INDEX) ((k + 1) * INDEX)) pp.blocks
          (trace.getD .empty).extract (j * pp.block) ((j + 1) * pp.block)
        (List.range pp.samples).foldr
          (fun k rest => S.run pp.inner (statement (block k)) (fun _ => input (block k)) rest)
          (.last fun held => if (held.extract 2 held.size).all (· == some ACCEPT) then pure () else throw SAMPLED) }

/-- `SHA-512(salt ‖ message)` under a 16-byte salt. -/
def salted : Scheme where
  id := "example/salted-sha512"
  salt := 16
  size := 64
  commit message salt := Flock.Sha512.hash (salt ++ message)

/-- A check's refusal, `none` when it accepts. -/
def refusal {α : Type} : V α → Option String
  | .ok _ => none
  | .error e => some e

/-- A record's refusals and aborts, in order. -/
def refusals (r : Record) : List (Path × Party × String) := r.refusals.toList.map fun f => (f.run, f.party, f.reason)

/-- A message a move sends, with its run and its place. -/
def sends : Move → Option (Path × Nat × ByteArray)
  | .send run place _ bytes => some (run, place, bytes)
  | _ => none

/-- An entry of a log that a `verdict` is asked for. -/
def entry (place : Nat) (sender : Party) (bytes : ByteArray) (run : Path := []) : Entry :=
  ⟨run, place, sender, [if sender == .verifier then .prover else .verifier], bytes⟩

/-- An algorithm that runs `honest`, but for its message at `place` of the run `run`, where it sends `bytes`. -/
def deviating (honest : Algorithm) (run : Path) (place : Nat) (bytes : ByteArray) : Algorithm := fun log randomness =>
  match honest log randomness with
  | .send run' place' receivers sent =>
    .send run' place' receivers (if run' == run && place' == place then bytes else sent)
  | move => move

/-- Randomness for the guards: after `i` messages, the byte `i + 1` repeated. -/
def counting : Party → Nat → Nat → ByteArray := fun _ i n => ⟨Array.replicate n (i + 1).toUInt8⟩

def v : ByteArray := ⟨#[1, 2]⟩
def c : ByteArray := ⟨#[7, 9]⟩
def zero : ByteArray := ⟨#[0, 0]⟩

/-- The honest run of `echo` on the statement `values`, where the prover's input is `v` and the verifier's random
string is `coins`. -/
def echoRun (values coins : ByteArray) : Record := echo.honest () values (Party.given v) (fun _ _ _ => coins) 8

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
#guard sends (build echo () .prover v v #[] fun _ => .empty) == some ([], 0, v)
#guard (sends (build echo () .verifier v () #[] fun _ => c)).isNone
#guard sends (build echo () .verifier v () #[entry 0 .prover v] fun _ => c) == some ([], 1, c)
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
def auditRun (held : ByteArray) : Record := audit.honest pp digests (Party.given held) counting 16

#guard (auditRun store).bit
#guard (auditRun store).log.size == 7
#guard ((auditRun store).log.of .verifier).map (·.place) == #[4, 5, 6]
#guard ((auditRun store).log.of MEMORY).map (·.place) == #[0, 1, 2, 3, 4]
#guard ((auditRun store).log.of .prover).map (·.place) == #[0, 1, 2, 3, 5]
#guard refusal (audit.verdict pp digests ((auditRun store).log.of .verifier) 8) == none
#guard !(auditRun altered).bit
#guard refusals (auditRun altered) == [([], .verifier, AUDIT_BLOCK)]
#guard refusal (audit.verdict pp digests
    #[entry 4 MEMORY (Flock.Sha512.hash store), entry 5 .prover ⟨Array.replicate 8 0⟩] 8) == some AUDIT_RECORD

/-- The honest run of `repeated echo`, where each random string is `coins`. -/
def repeatedRun (pp : Repeated Unit) (coins : ByteArray) : Record :=
  (repeated echo).honest pp v (Party.given v) (fun _ _ _ => coins) 64

#guard (repeated echo).id == "repeated(example/echo)"
#guard (repeatedRun { inner := () } c).bit
#guard (repeatedRun { inner := () } c).log.map (·.run) == #[[0], [0], [0], [0], [1], [1], [1], [1], []]
#guard (repeatedRun { inner := () } c).log.map (·.bytes) == #[v, c, xor v c, ACCEPT, v, c, xor v c, ACCEPT, ACCEPT]
#guard (repeatedRun { times := 3, inner := () } c).log.size == 13
#guard ((repeated (repeated echo)).honest { inner := { inner := () } } v (Party.given v) (fun _ _ _ => c) 64).bit
#guard ((repeated (repeated echo)).honest { inner := { inner := () } } v (Party.given v) (fun _ _ _ => c) 64).log.any
  (·.run == [1, 1])
#guard refusals ((repeated echo).honest { inner := () } c (Party.given v) (fun _ _ _ => c) 64)
  == [([0], .verifier, ECHO_VALUES), ([1], .verifier, ECHO_VALUES), ([], .verifier, REPEATED)]

/-- A list of three specs, of two, three and two parties. -/
def three : Spec := .list [echo, audit, repeated echo]

/-- The honest run of `three`, where the prover's input to `audit` is the store `held`. -/
def threeRun (held : ByteArray) : Record :=
  three.honest ((), pp, { times := 3, inner := () }, ()) (v, digests, v, ()) (Party.given (v, held, v, ())) counting 128

#guard three.id == "[example/echo, example/audit, repeated(example/echo)]"
#guard three.parties == [.verifier, .prover, MEMORY]
#guard (threeRun store).bit
#guard refusals (threeRun store) == []
#guard ((threeRun store).log.filter (·.sender == MEMORY)).all (·.run == [1])
#guard (((threeRun store).log.filter (·.run.length == 1)).map (·.run)).toList.eraseDups == [[0], [1], [2]]
#guard (sends (build three ((), pp, { times := 3, inner := () }, ()) MEMORY (v, digests, v, ()) .empty #[] fun n =>
    ⟨Array.replicate n 1⟩)) == some ([1], 0, ⟨#[1, 1]⟩)
#guard !(threeRun altered).bit
#guard refusals (threeRun altered) == [([1], .verifier, AUDIT_BLOCK), ([], .verifier, LIST)]
#guard ((Spec.list []).honest () () (Party.given ()) counting 4).bit

/-- Randomness for the guards: after `i` messages, the bytes `i`, `i + 1` and so on. -/
def rising : Party → Nat → Nat → ByteArray := fun _ i n => ⟨(Array.range n).map fun k => (i + k).toUInt8⟩

def trace : ByteArray := ⟨#[1, 2, 3, 4, 5, 6]⟩
def sampling : Sampled Unit := { blocks := 3, block := 2, inner := () }
def sampledEcho : Spec := sampled echo (fun block => block) (fun block => block)

/-- A run of `sampledEcho` where the prover's algorithm is `prover` of the honest one on the trace `held`. -/
def sampledRun (held : ByteArray) (prover : Algorithm → Algorithm := fun honest => honest) : Record :=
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
#guard refusals (sampledRun trace fun honest log randomness =>
    if log.isEmpty then .send [2] 3 [.verifier] ACCEPT else honest log randomness)
  == [([2], .verifier, senderRefusal 3)]
#guard refusals (sampledRun trace fun _ _ _ => .done none) == [([], .verifier, STOPPED)]
#guard refusals (sampledRun trace fun _ _ _ => .abort [] 0 "mine") == [([], .prover, "mine")]
#guard refusals (sampledRun trace fun _ _ _ => .output [] 0 (pure ())) == [([], .prover, OUTPUT)]

/-- The honest run of `sampled S` on `trace`, where a sampled block is the statement of its run of `S` and the
prover's input to it. -/
def sampledOver (S : Spec) (inner : S.Params) (block : ByteArray → S.Statement) (input : ByteArray → S.Input) :
    Record :=
  (sampled S block input).honest { blocks := 3, block := 2, inner } () (Party.given trace) rising 128

#guard (sampledOver echo () (fun b => b) (fun b => b)).log.map (·.bytes) == (sampledRun trace).log.map (·.bytes)
#guard (sampledOver opened () (fun b => b) (fun b => b)).bit
#guard (sampledOver opened () (fun b => b) (fun b => b)).log.size == 7
#guard (sampledOver (repeated echo) { inner := () } (fun b => b) (fun b => b)).bit
#guard (sampledOver audit pp (fun _ => digests) (fun _ => store)).bit
#guard ((sampledOver audit pp (fun _ => digests) (fun _ => store)).log.filter (·.sender == MEMORY)).all
  (·.run.length == 1)
#guard refusals (sampledOver opened () (fun _ => zero) (fun b => b))
  == [([2], .verifier, OPENED), ([3], .verifier, OPENED), ([], .verifier, SAMPLED)]

#guard salted.opens (salted.commit v (.mk (.replicate 16 5))) v (.mk (.replicate 16 5))
#guard !salted.opens (salted.commit v (.mk (.replicate 16 5))) c (.mk (.replicate 16 5))
#guard !salted.opens (salted.commit v (.mk (.replicate 15 5))) v (.mk (.replicate 15 5))

end Core.Example
