module

public import verity.protocols.Composition
public import constructions.Common.Chain

/-! The messages, the verifier's check, and the protocol as one graph of Core's, which lacks no
    primitive for it. Each turn reads only the wires it names (`line`): a chain in which every turn reads
    everything would hand the prover the attester's secret. -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.Wipe
open Verity Rounds Constructions.Common

/-- What a deployment fixes: the labels' function, the label read j names among n, the attester's
    commitment to its coins with its opening of the first m reads and the test of one, and its signature
    of a session's record. No law is assumed: a theorem returns the break. -/
structure Scheme where
  label : Message → Nat → Message
  index : Message → Nat → Nat → Nat
  commit : Message → Message → Message
  opening : Message → Nat → Message
  opens : Message → Message → Nat → Message → Bool
  sign : Message → Message → Message → Message
  verify : Message → Message → Message → Message → Bool

/-- The verifier's parameters: the labels, each of `bits` bits, the reads, the deadline of a read on
    the attester's clock, the attesters' keys it accepts, and whether the wipe is counted. For what an
    accept publishes: the declared memory the fill does not reach, in bits, and the sampling ratio. -/
structure Params where
  labels : Nat
  bits : Nat
  reads : Nat
  limit : Nat
  trusted : List Message
  counted : Bool := false
  outside : Nat := 0
  ratio : Nat := 1

/-- The attester's record of a session: whether it ended late, when the fill ended and when each
    index was sent and each answer received, on its clock, and the network attester's start mark
    (empty when the wipe is not counted). -/
structure Record where
  late : Bool
  fillEnd : Nat
  times : List (Nat × Nat)
  mark : Message
  deriving DecidableEq

def Record.message (r : Record) : Message :=
  r.late :: (word 64 r.fillEnd ++ word 64 r.times.length ++
    r.times.flatMap (fun st => word 64 st.1 ++ word 64 st.2) ++ r.mark)

/-- The first c pairs of words of a message, and what follows them. -/
def pairs : Nat → Message → List (Nat × Nat) × Message
  | 0, m => ([], m)
  | c+1, m =>
    let rest := pairs c (m.drop 128)
    ((unword (m.take 64), unword ((m.drop 64).take 64)) :: rest.1, rest.2)

def Record.read : Message → Option Record
  | [] => none
  | late :: m =>
    let rest := pairs (unword ((m.drop 64).take 64)) (m.drop 128)
    some ⟨late, unword (m.take 64), rest.1, rest.2⟩

theorem pairs_words (mark : Message) : ∀ times : List (Nat × Nat), (∀ st ∈ times, st.1 < 2^64 ∧ st.2 < 2^64) →
    pairs times.length (times.flatMap (fun st => word 64 st.1 ++ word 64 st.2) ++ mark) = (times, mark)
  | [], _ => rfl
  | st :: times, small => by
    have ih := pairs_words mark times fun st m => small st (List.mem_cons_of_mem _ m)
    obtain ⟨h1,h2⟩ := small st List.mem_cons_self
    have next : ∀ m : Message, m.drop 128 = (m.drop 64).drop 64 := fun m => by rw [List.drop_drop]
    simp only [List.length_cons,pairs,List.flatMap_cons,List.append_assoc,next,take_word,drop_word,ih,
      unword_word h1,unword_word h2]

/-- **A record is read back from its message** when its times and its count of reads fit their words. -/
theorem read_message (r : Record) (fill : r.fillEnd < 2^64) (count : r.times.length < 2^64)
    (small : ∀ st ∈ r.times, st.1 < 2^64 ∧ st.2 < 2^64) : Record.read r.message = some r := by
  have next : ∀ m : Message, m.drop 128 = (m.drop 64).drop 64 := fun m => by rw [List.drop_drop]
  simp only [Record.message,Record.read,List.append_assoc,next,take_word,drop_word,unword_word fill,
    unword_word count,pairs_words r.mark r.times small]

/-- A read is late: its answer came more than the deadline after its index. -/
def late (P : Params) (st : Nat × Nat) : Bool := st.2 - st.1 > P.limit

/-- The first late read. -/
def lateRead (P : Params) (times : List (Nat × Nat)) : Option Nat := (times.take P.reads).findIdx? (late P)

/-- Every read is answered with its label. -/
def answered (S : Scheme) (P : Params) (secret coins : Message) (answers : List Message) : Bool :=
  answers.length == P.reads &&
    (List.range P.reads).all fun j => answers[j]? == some (S.label secret (S.index coins P.labels j))

/-- **The attester's record.** Late after a late read, whatever the answer; complete only when no read
    is late and every read is answered with its label; no record otherwise: its abort. -/
def attesterRecord (S : Scheme) (P : Params) (secret coins mark : Message) (answers : List Message)
    (clock : Nat × List (Nat × Nat)) : Option Message :=
  match lateRead P clock.2 with
  | some j => some (Record.message ⟨true, clock.1, clock.2.take (j+1), mark⟩)
  | none => if answered S P secret coins answers
      then some (Record.message ⟨false, clock.1, clock.2.take P.reads, mark⟩) else none

/-- The verifier's test of a record: complete, one read for each of the k, each in time and not
    before the fill ended. -/
def Record.passes (P : Params) (r : Record) : Bool :=
  !r.late && r.times.length == P.reads && r.times.all (fun st => st.1 ≤ st.2 && st.2 - st.1 ≤ P.limit) &&
    r.times.head?.all fun st => r.fillEnd ≤ st.1

/-- The network attester's count, when the wipe is counted: it is of the span the record's mark opens. -/
def counts (P : Params) (r : Record) : List Message → Bool
  | [] => !P.counted && r.mark.isEmpty
  | [c] => P.counted && !r.mark.isEmpty && c.drop 64 == r.mark
  | _ => false

/-- The verifier's tests on a record once read: a trusted key's signature on the relayed record, the
    record's own test, the openings of the k reads under the commitment, and the count. -/
def checks (S : Scheme) (P : Params) (session commitment record signature openings : Message)
    (rest : List Message) (r : Record) : Bool :=
  P.trusted.any (fun pk => S.verify pk session record signature) && r.passes P &&
    S.opens session commitment P.reads openings && counts P r rest

/-- **The verifier's check**, on the session id, the attester's commitment to its coins, the record and
    signature the prover relayed, the attester's openings, and the count when there is one. -/
def accepts (S : Scheme) (P : Params) : List Message → Bool
  | session :: commitment :: record :: signature :: openings :: rest =>
    (Record.read record).any (checks S P session commitment record signature openings rest)
  | _ => false

/-! What an accept publishes. -/

/-- Every declared bit of memory: the fill, and what it does not reach. -/
def memoryBits (P : Params) : Nat := P.labels * P.bits + P.outside

/-- The foreign bits an accepted wipe may leave, before the egress. -/
def threshold (P : Params) : Nat :=
  P.bits * ((P.labels + P.ratio - 1) / P.ratio - 1) + P.labels + Nat.log2 P.reads + 130 + P.outside

/-- The sampling condition on the ratio: (1 − 1/r)^k ≤ 2^-129. -/
def samples (r k : Nat) : Bool := decide ((r - 1) ^ k * 2 ^ 129 ≤ r ^ k)

structure Published where
  certified : Bool
  foreign : Nat
  deriving DecidableEq

/-- **What an accept publishes**, from the count the verifier read, if any: a certified bound only
    for a counted wipe whose ratio samples; otherwise all of memory, certified false. -/
def published (P : Params) (egress : Option Nat) : Published :=
  match P.counted, egress with
  | true, some e => if 0 < P.ratio && 0 < P.reads && samples P.ratio P.reads
      then ⟨true, threshold P + e⟩ else ⟨false, memoryBits P⟩
  | _, _ => ⟨false, memoryBits P⟩

/-- The count a counted accept read. -/
def egress : List Message → Option Nat
  | [_, _, _, _, _, c] => some (unword (c.take 64))
  | _ => none

/-! The graph. -/

def ATTESTER : Party := "memory attester"
def NETWORK : Party := "network attester"
def PROVER : Party := "prover"
def VERIFIER : Party := "verifier"

/-- The devices' private inputs: the memory attester's secret, coins, signing key and clock (when the
    fill ended, and when each index was sent and its answer received), and the network attester's start
    mark and its count of the bits out between its marks. That a time was read when its message passed
    is trust in the device: the graph does not enforce it. -/
inductive Ask : Inputs where
  | secret : Ask ATTESTER Message
  | coins : Ask ATTESTER Message
  | key : Ask ATTESTER Message
  | clock : Ask ATTESTER (Nat × List (Nat × Nat))
  | mark : Ask NETWORK Message
  | count : Ask NETWORK Nat

/-- A wire a turn reads: the i-th of the graph (0 its input, then each turn's message), or the d-th
    back from the latest. -/
inductive Wire where
  | at (i : Nat)
  | back (d : Nat)

def Wire.fin (k : Nat) : Wire → Fin (k+1)
  | .at i => Fin.ofNat (k+1) i
  | .back d => Fin.rev (Fin.ofNat (k+1) d)

/-- The turn that reads the wires named, in order, and acts on their messages. -/
def reading {I : Inputs} (reads : List Wire) (action : Protocol.Op I .any reads.length) : Turn I :=
  ⟨fun _ => reads.length, fun k => Vector.ofFn fun i => (reads[i]).fin k, fun _ => action⟩

def says {α : Type} (p : Party) (input : PrivateInput Ask p α) (reads : List Wire)
    (f : α → List Message → Option Message) : Turn Ask := reading reads (.atParty p input f)

variable (S : Scheme) (P : Params)

/-- 1 when the wipe is counted: the network attester's mark shifts every later wire by one. -/
def shift : Nat := if P.counted then 1 else 0

/-- The honest prover's answer, from the fill it kept and the index: the label named, or nothing to
    an empty index. -/
def honestReply : List Message → Option Message
  | [fill, index] => some (if index.isEmpty then [] else (fill.drop (unword index * P.bits)).take P.bits)
  | _ => none

/-- Read j, its index. The attester names a label: nothing once an earlier read was late, and its
    abort if the answer before was not its label. -/
def nameTurn (j : Nat) : Turn Ask :=
  says ATTESTER (.ask .clock) ([.at 1, .at (4 + shift P)] ++ if j = 0 then [] else [.back 0]) fun clock xs =>
    match xs with
    | secret :: coins :: prev =>
      if (clock.2.take j).any (late P) then some []
      else if prev.all (· == S.label secret (S.index coins P.labels (j-1)))
        then some (word 64 (S.index coins P.labels j)) else none
    | _ => none

/-- A read's answer: the prover's, from the fill it kept. -/
def answerTurn : Turn Ask := says PROVER .none [.at (2 + shift P), .back 0] fun _ => honestReply P

/-- Read j: the attester names a label and the prover answers with it. -/
def readTurns (j : Nat) : List (Turn Ask) := [nameTurn S P j, answerTurn P]

/-- The attester sends the prover the fill, every label; the prover acknowledges it. -/
def fillTurn : Turn Ask := says ATTESTER .none [.at 1] fun _ xs => match xs with
  | [secret] => some ((List.range P.labels).flatMap (S.label secret))
  | _ => none
def ackTurn : Turn Ask := says PROVER .none [.at 0, .back 0] fun _ _ => some []

/-- The attester draws its coins, which no other party reads, and sends the verifier its commitment to them. -/
def coinsTurn : Turn Ask := says ATTESTER (.ask .coins) [.back 0] fun coins _ => some coins
def commitTurn : Turn Ask := says ATTESTER .none [.at 0, .back 0] fun _ xs => match xs with
  | [session, coins] => some (S.commit session coins)
  | _ => none

/-- The turns through the prover's acknowledgement. The graph's input is the session id. The attester
    draws its secret (no other party reads it); when counted, the network attester marks the start; the
    attester sends the prover the fill, every label; the prover acknowledges. -/
def early : List (Turn Ask) :=
  [says ATTESTER (.ask .secret) [] fun secret _ => some secret] ++
  (if P.counted then [says NETWORK (.ask .mark) [.at 0] fun mark _ => some mark] else []) ++
  [fillTurn S P, ackTurn]

/-- The turns before the record: the early ones; then the attester draws its coins (no other
    party reads them) and sends the verifier its commitment to them; then the k reads. -/
def opening : List (Turn Ask) :=
  early S P ++ [coinsTurn, commitTurn S] ++
  (List.range P.reads).flatMap (readTurns S P)

/-- The attester's record, from what its record turn reads: its secret, its coins, the start mark
    when the wipe is counted, and the k answers. -/
def recorded (clock : Nat × List (Nat × Nat)) : List Message → Option Message
  | secret :: coins :: rest =>
    attesterRecord S P secret coins (if P.counted then rest.headD [] else []) (if P.counted then rest.tail else rest) clock
  | _ => none

/-- The attester sends the prover its record of the session. -/
def recordTurn : Turn Ask :=
  says ATTESTER (.ask .clock) ([.at 1, .at (4 + shift P)] ++ (if P.counted then [.at 2] else []) ++
    (List.range P.reads).map fun j => .at (7 + shift P + 2 * j)) (recorded S P)

/-- The attester sends the prover its signature of the record. -/
def signatureTurn : Turn Ask :=
  says ATTESTER (.ask .key) [.at 0, .back 0] fun key xs => match xs with
    | [session, record] => some (S.sign key session record)
    | _ => none

/-- The prover relays to the verifier the message before the latest: the record, then the signature. -/
def relayTurn : Turn Ask := says PROVER .none [.back 1] fun _ xs => xs.head?

/-- The network attester sends the verifier its count of the span that its start mark opens and the
    record and signature close. -/
def countTurn : Turn Ask :=
  says NETWORK (.ask .count) [.at 2, .back 3, .back 2] fun count xs => some (word 64 count ++ xs.headD [])

/-- The attester sends the verifier its openings of the reads the record holds. -/
def openingsTurn : Turn Ask :=
  says ATTESTER .none [.at (4 + shift P), .back (3 + shift P)] fun _ xs => match xs with
    | [coins, record] => (Record.read record).map fun r => S.opening coins r.times.length
    | _ => none

/-- What the verifier's check reads: the session id, the commitment, the relayed record and signature, the
    openings, and the count when there is one. -/
def verdictWires : List Wire :=
  [.at 0, .at (5 + shift P), .back (2 + shift P), .back (1 + shift P), .back 0] ++ (if P.counted then [.back 1] else [])

def verdictTurn : Turn Ask := reading (verdictWires P) (.test VERIFIER (accepts S P))

/-- The turns between the record and the verdict. -/
def closing : List (Turn Ask) :=
  [signatureTurn S, relayTurn, relayTurn] ++ (if P.counted then [countTurn] else []) ++ [openingsTurn S P]

/-- **The wipe's turns**, in order. -/
def turns : List (Turn Ask) := opening S P ++ recordTurn S P :: closing S P ++ [verdictTurn S P]

/-- **The protocol as a graph.** -/
def graph : Protocol Ask (Fin 1) Unit := line 0 (turns S P)

end Constructions.Wipe
