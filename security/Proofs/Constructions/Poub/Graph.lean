import Proofs.Constructions.Poub.Verifier
import verity.protocols.accounting.memory.PoUB
import security.Proofs.Protocols.Execution
import verity.protocols.Encoding

/-!
# PoUB, the algorithm: P2 as Core's proof-of-useful-bandwidth graph

P2 is `Rounds.poub` with the deployed check as the attester's test. Its six steps, in Core's order:

    seed     = attester.challenge()                         -- the six windows' challenges
    receipt  = prover.reply(seed)                           -- every pass's root line, window by window
    position = attester.reply(sample)                       -- the six windows' closing coins
    opening  = prover.reply(seed, position)                 -- each window's openings line
    pass     = attester.test(measurement, declaration, seed, receipt, position, opening)
    verdict  = verifier.all(pass)

The declaration is the graph's input: the auditor's params and the held registration and plan (`select`). The attester's
test rebuilds the session's log from the messages and its own readings (`Measurement`: its clock at each event and its
signature on the close), and runs `verify`, the deployed `P2Protocol.check`, on it (`Boundary.accepts`). `p2_accepted`:
an accepted run of the graph, against any prover, is a transcript on which the deployed check accepted the decoded values;
`p2_relation` adds what `relation_of_accept` says of them.

Who sends what, having seen what: the attester sends the seed having read the declaration; the prover sends the receipt
having read the seed, and the opening having read the seed and the position (not its own receipt); the attester sends the
position from its sample alone, and runs the test on every message and its measurement; the verifier sees only the
test's bit. The prover's witness, which holds the store, is fixed before the seed.

## The boundary's changes

Where the graph's order of messages is not what the deployed check and its live parties assume:

* **B1, the challenges in one message.** The seed carries all six windows' challenges, before the first root. In the
  deployed session window `t`'s challenge is released at window `t − 1`'s boundary (`Session.boundary`,
  `Verifier.withCoin`), at least a window's length after the one before: the graph's prover holds every challenge when it
  sends its first root, so here the graph gives the prover more information than the deployed order.
* **B2, the closing coins after every root.** The position carries all six windows' closing coins, after the receipt. The
  deployed check takes window `t`'s close before window `t + 1`'s roots, and the live attester sends it there, after
  window `t + 1`'s first root (`p2_parties.py`, `_rooted`, `_close`): the deployed prover may choose window `t + 1`'s roots
  knowing window `t`'s sample; the graph's can't, so here the graph gives the prover less information, and what is proved
  on the graph (`liveRun`, `sampling_graph`) does not cover the deployed order.
* **B3, many seeds from one challenge.** Pass `i`'s seed is `SHA-512(SEED_DOMAIN ‖ c_t ‖ i ‖ root_(t, i−1))` (`Poub.seed`,
  `WindowRecord.seedOf`), the root before the window's first pass the previous window's last or the registration's digest
  (`State.record`): the check derives each pass's seed from the challenge and roots the prover sent after it.
* **B4, coins for positions.** Core's position is the attester's reply on its sample; here it is the closing coins
  themselves, from which the check draws (`receiptSample`). The live attester sends the drawn positions (`_close`).
* **B5, a signed log for the interaction.** The deployed check reads the memory attester's signed log (`closeRefusal`,
  `replay`); here the attester keeps that log of the graph's messages (`logOf`) and signs it with its device
  (`Measurement.sign`), its closes after every window's roots (`logOf`'s order, which the check accepts: `Example.lean`).
* **B6, the clock at the test.** The check reads each event's clock reading from the log (`Session.receive`'s `late`,
  `Session.close`'s final-or-past-deadline, `Session.boundary`'s window length). Here they are the attester's measurement
  at its test, which nothing in the graph ties to when each message arrived: the graph does not express that a message
  arrived before the next was released, such as a window's roots before the next challenge or before the deadline.
* **B7, the session declared.** The prover's request, which the check holds to `P2Session.SESSION`, and the trusted keys
  are the declaration's, not messages.
-/

set_option autoImplicit false

namespace Verity.Constructions.Poub.InGraph

open Rounds Rounds.Execution
open _root_.Poub
open Lean (Json)

/-- What the attester reads from its own device at its test: its clock at the session's start, at root `i` of window `t`,
at window `t`'s boundary and at its close; the key it signs with, and its signature on a close record. -/
structure Measurement where
  start : Nat
  root : Nat → Nat → Nat
  boundary : Nat → Nat
  close : Nat → Nat
  key : ByteArray
  sign : ByteArray → ByteArray

/-- Each message of the graph as the deployed check's values: the challenges in window order, each window's root lines in
pass order, the closing coins in window order, and each window's openings line. -/
structure Boundary where
  challenges : Message → Option (List ByteArray)
  roots : Message → Option (List (List ByteArray))
  coins : Message → Option (List ByteArray)
  openings : Message → Option (List ByteArray)

/-! ## The log the attester keeps -/

/-- A line of the log: the canonical text of `j` and the request `op` it stands for. -/
def line (j : Json) (op : P2Protocol.Op) : P2Protocol.Line := ⟨((Flock.canon j).toOption.getD "").toUTF8, op⟩

def natJ (n : Int) : Json := .num ⟨n, 0⟩

def hexJ (b : ByteArray) : Json := .str (Flock.hexOf b)

def eventLine (e : Session.Event) (ev : Json) (c : Option ByteArray) : P2Protocol.Line :=
  line (Json.mkObj [("coin", (c.map hexJ).getD .null), ("event", ev), ("op", .str "p2_event")]) (.event e c)

def startLine (now : Nat) (c : Option ByteArray) : P2Protocol.Line :=
  eventLine (.start now) (Json.mkObj [("kind", .str "start"), ("now", natJ now)]) c

def boundaryLine (now : Nat) (c : Option ByteArray) : P2Protocol.Line :=
  eventLine (.boundary now) (Json.mkObj [("kind", .str "boundary"), ("now", natJ now)]) c

def closeLine (t now : Nat) (c : Option ByteArray) : P2Protocol.Line :=
  eventLine (.close t now) (Json.mkObj [("kind", .str "close"), ("now", natJ now), ("t", natJ t)]) c

def rootLine (t i now : Nat) (l : ByteArray) : P2Protocol.Line :=
  line (Json.mkObj [("i", natJ i), ("line", hexJ l), ("now", natJ now), ("op", .str "p2_root"), ("t", natJ t)])
    (.root t i now l)

def openLine (t : Nat) (l : ByteArray) : P2Protocol.Line :=
  line (Json.mkObj [("line", hexJ l), ("op", .str "p2_openings"), ("t", natJ t)]) (.openings t l)

/-- Window `t`'s part of the log before any coin is closed: its roots in order, then its boundary, which releases the next
window's challenge (none after the last). -/
def windowLines (ch : List ByteArray) (roots : List (List ByteArray)) (z : Measurement) (t : Nat) :
    List P2Protocol.Line :=
  ((roots.getD t []).zipIdx.map fun (l, i) => rootLine t i (z.root t i) l) ++
    [boundaryLine (z.boundary t) ch[t + 1]?]

/-- Window `t`'s close, with its closing coins, and its openings line. -/
def auditLines (coins opens : List ByteArray) (z : Measurement) (t : Nat) : List P2Protocol.Line :=
  [closeLine t (z.close t) coins[t]?,
   openLine t (opens.getD t .empty)]

/-- The part of the log fixed before any closing coin: the start, then each window's roots and boundary. -/
def prefixLines (ch : List ByteArray) (roots : List (List ByteArray)) (z : Measurement) : List P2Protocol.Line :=
  startLine z.start ch[0]? :: (List.range P2Session.SESSION.windows).flatMap (windowLines ch roots z)

/-- The log of the interaction, in the order the graph sends it. -/
def logOf (ch : List ByteArray) (roots : List (List ByteArray)) (coins opens : List ByteArray) (z : Measurement) :
    Array P2Protocol.Line :=
  (prefixLines ch roots z ++ (List.range P2Session.SESSION.windows).flatMap (auditLines coins opens z)).toArray

/-- The case the check reads: the log, under the attester's close of it. -/
def evidenceOf (p : P2Protocol.Params) (c : P2Protocol.Commitment) (ch : List ByteArray) (roots : List (List ByteArray))
    (coins opens : List ByteArray) (z : Measurement) : P2Protocol.Evidence :=
  let log := logOf ch roots coins opens z
  let chain := P2Close.chainOf (#[P2Protocol.headOf p c] ++ log.map (·.bytes))
  ⟨log, ⟨z.key, log.size, chain, z.sign (P2Close.closeRecord log.size chain)⟩⟩

def accepted : Core.Outcome P2Protocol.Public Json → Bool
  | .accept .. => true
  | _ => false

theorem accepted_iff {o : Core.Outcome P2Protocol.Public Json} : accepted o = true ↔ ∃ out prof, o = .accept out prof := by
  cases o <;> simp [accepted]

/-- The attester's test on the four messages after the declaration: the deployed check accepts their log. -/
def Boundary.accepts (B : Boundary) (z : Measurement) (dc : P2Protocol.Params × P2Protocol.Commitment) :
    List Message → Bool
  | [seed, receipt, position, opening] =>
    (B.challenges seed).any fun ch => (B.roots receipt).any fun rs => (B.coins position).any fun cs =>
      (B.openings opening).any fun os => accepted (verify dc.1 dc.2 (evidenceOf dc.1 dc.2 ch rs cs os z))
  | _ => false

/-! ## The messages as bytes -/

/-- A byte string as a message, each byte's first bit its least significant (`Verity.bitsOfBytes`). -/
def bitsOf (b : ByteArray) : Message := List.ofFn (Verity.bitsOfBytes b)

/-- A message of whole bytes, read in one pass, each byte's first bit its least significant. -/
def bytes? (m : Message) : Option ByteArray :=
  let bit (b : Bool) (i : Nat) : Nat := if b then 2 ^ i else 0
  let rec go : List Bool → ByteArray → Option ByteArray
    | [], acc => some acc
    | b0 :: b1 :: b2 :: b3 :: b4 :: b5 :: b6 :: b7 :: rest, acc =>
      go rest (acc.push (UInt8.ofNat
        (bit b0 0 + bit b1 1 + bit b2 2 + bit b3 3 + bit b4 4 + bit b5 5 + bit b6 6 + bit b7 7)))
    | _, _ => none
  go m (ByteArray.emptyWithCapacity (m.length / 8))

/-- Byte strings in sequence, each after its length as eight big-endian bytes. -/
def frame (xs : List ByteArray) : ByteArray := xs.foldl (fun acc x => acc ++ be 8 x.size ++ x) .empty

/-- `frame`'s byte strings, read back. -/
def frames? (b : ByteArray) : Option (List ByteArray) :=
  let rec go (fuel at_ : Nat) : Option (List ByteArray) :=
    match fuel with
    | 0 => none
    | fuel + 1 =>
      if at_ = b.size then some [] else
      if at_ + 8 ≤ b.size then
        let n := (b.extract at_ (at_ + 8)).foldl (fun n x => n * 256 + x.toNat) 0
        if at_ + 8 + n ≤ b.size then (go fuel (at_ + 8 + n)).map (b.extract (at_ + 8) (at_ + 8 + n) :: ·) else none
      else none
  go (b.size + 1) 0

/-- `b` in pieces of `n` bytes. -/
def chunks? (n : Nat) (b : ByteArray) : Option (List ByteArray) :=
  if n = 0 ∨ b.size % n ≠ 0 then none
  else some ((List.range (b.size / n)).map fun k => b.extract (n * k) (n * (k + 1)))

/-- **The byte boundary.** The seed is the challenges' bytes, 64 each; the receipt each window's root lines, framed and
framed again; the position the closing coins, framed; the opening each window's openings line, framed. -/
def Boundary.bytes : Boundary where
  challenges m := bytes? m >>= chunks? 64
  roots m := do (← frames? (← bytes? m)).mapM frames?
  coins m := do frames? (← bytes? m)
  openings m := do frames? (← bytes? m)

variable {I : Inputs} {X : Type}

/-- **P2**: Core's six steps, the closing coins the attester's sample as it draws it, and the attester's test the deployed
check on the declaration `select` reads. -/
def p2 (B : Boundary) (select : Message → Option (P2Protocol.Params × P2Protocol.Commitment)) (p a v : Party)
    (witness : I p X) (seed : I a Message × Nat) (sample : I a Message) (measurement : I a Measurement)
    (receipt : X → Message → Option Message) (opening : X → Message → Message → Option Message) : Graph I 1 :=
  Rounds.poub p a v witness seed sample measurement receipt (fun y _ _ => some y) opening
    (fun z => onStatement select (B.accepts z))

/-! ## An accepted run -/

/-- The five messages of a run, in the order sent. -/
structure Transcript where
  declaration : Message
  seed : Message
  receipt : Message
  position : Message
  opening : Message

/-- The run's deliveries: each turn's party, what it had read, and what it sent. The receipt's turn reads the seed alone,
the opening's the seed and the position; the attester's test reads every message, and the verifier its bit. -/
def Transcript.log (t : Transcript) (p a v : Party) (i : Fin 6 → Nat) : Log :=
  [.turn (i 0) a (some [t.declaration]) (some t.seed),
   .turn (i 1) p (some [t.seed]) (some t.receipt),
   .turn (i 2) a (some [t.seed, t.receipt]) (some t.position),
   .turn (i 3) p (some [t.seed, t.position]) (some t.opening),
   .turn (i 4) a (some [t.declaration, t.seed, t.receipt, t.position, t.opening]) (some [true]),
   .turn (i 5) v (some [[true]]) (some [true])]

/-- A numbered step's turn: it reads its arguments in the scope, and the rest runs in the scope with its reply appended. -/
theorem played_step {a : Answers I} {i n : Nat} {O : Type} {op : Action I n} {args : Vector (Fin i) n}
    {rest : Dataflow (Action I) WireFn (Fin (i + 1)) O} {x : Fin i → Option Message} {h : Log}
    {y : O → Option Message} (ran : Played a (Dataflow.step op args rest) x h y) :
    ∃ j tail, h = .turn j op.party ((List.ofFn (x ∘ args.get)).mapM id)
        (answer a j op ((List.ofFn (x ∘ args.get)).mapM id)) :: tail ∧
      Played a rest (fun k => if lt : k.val < i then x ⟨k.val, lt⟩
        else answer a j op ((List.ofFn (x ∘ args.get)).mapM id)) tail y := by
  obtain ⟨j, tail, rfl, r⟩ := Played.step.mp ran
  refine ⟨j, tail, rfl, ?_⟩
  have r := Played.rewire.mp r
  have e : ((Sum.elim x fun _ => answer a j op ((List.ofFn (x ∘ args.get)).mapM id)) ∘ fun k : Fin (i + 1) =>
      if lt : k.val < i then Sum.inl ⟨k.val, lt⟩ else Sum.inr ()) = fun k => if lt : k.val < i then x ⟨k.val, lt⟩
        else answer a j op ((List.ofFn (x ∘ args.get)).mapM id) := by
    funext k
    simp only [Function.comp]
    split <;> rfl
  exact e ▸ r

/-- **An accepted run of `Rounds.poub` is its five messages**, against any prover: the seed is the attester's input at its
width, the position its reply on its sample, the receipt and the opening the prover's replies, and the attester's test
holds of them at its measurement. -/
theorem poub_accepted {Y Z : Type} {p a v : Party} {witness : I p X} {seed : I a Message × Nat} {sample : I a Y}
    {measurement : I a Z} {receipt : X → Message → Option Message} {position : Y → Message → Message → Option Message}
    {opening : X → Message → Message → Option Message} {pass : Z → List Message → Bool} {ans : Answers I}
    (hp : p = ans.prover) (ha : a ≠ ans.prover) (hv : v ≠ ans.prover) {d : Message} {h : Log}
    {out : Unit → Option Message}
    (ran : Played ans (Rounds.poub p a v witness seed sample measurement receipt position opening pass)
      (fun _ => some d) h out)
    (yes : out () = some [true]) :
    ∃ (t : Transcript) (i : Fin 6 → Nat) (y : Y) (z : Z), t.declaration = d ∧ h = t.log p a v i ∧
      ans.input (i 0) seed.1 = some t.seed ∧ t.seed.length = seed.2 ∧ ans.reply (i 1) = some t.receipt ∧
      ans.input (i 2) sample = some y ∧ position y t.seed t.receipt = some t.position ∧
      ans.reply (i 3) = some t.opening ∧ ans.input (i 4) measurement = some z ∧
      pass z [d, t.seed, t.receipt, t.position, t.opening] = true := by
  subst hp
  have hab : (a == ans.prover) = false := beq_eq_false_iff_ne.mpr ha
  have hvb : (v == ans.prover) = false := beq_eq_false_iff_ne.mpr hv
  unfold Rounds.poub at ran
  obtain ⟨i0, t0, rfl, r0⟩ := played_step ran
  generalize h0 : answer ans i0 _ _ = m0 at r0
  obtain ⟨i1, t1, rfl, r1⟩ := played_step r0
  generalize h1 : answer ans i1 _ _ = m1 at r1
  obtain ⟨i2, t2, rfl, r2⟩ := played_step r1
  generalize h2 : answer ans i2 _ _ = m2 at r2
  obtain ⟨i3, t3, rfl, r3⟩ := played_step r2
  generalize h3 : answer ans i3 _ _ = m3 at r3
  obtain ⟨i4, t4, rfl, r4⟩ := played_step r3
  generalize h4 : answer ans i4 _ _ = m4 at r4
  obtain ⟨i5, t5, rfl, r5⟩ := played_step r4
  generalize h5 : answer ans i5 _ _ = m5 at r5
  obtain ⟨rfl, rfl⟩ := Played.ret.mp r5
  clear ran r0 r1 r2 r3 r4 r5
  simp +decide [List.ofFn_succ, Vector.get] at h0 h1 h2 h3 h4 h5 yes ⊢
  subst yes
  cases m0 <;> cases m1 <;> cases m2 <;> cases m3 <;> cases m4 <;>
    simp [answer, hab, hvb, Action.challenge, Action.reply, Action.reply₂, Action.ofFn, Action.respond,
      Action.all, PrivateInput.respond, andBits] at h0 h1 h2 h3 h4 h5
  rename_i s r q o b
  change Option.bind (ans.input i0 seed.1) _ = _ at h0
  change Option.bind (ans.input i2 sample) _ = _ at h2
  change Option.bind (ans.input i4 measurement) _ = _ at h4
  obtain ⟨s', e0, h0⟩ := Option.bind_eq_some_iff.mp h0
  obtain ⟨y, e2, h2⟩ := Option.bind_eq_some_iff.mp h2
  obtain ⟨z, e4, h4⟩ := Option.bind_eq_some_iff.mp h4
  split at h0 <;> cases h0
  cases h4
  have hpass : pass z [d, s, r, q, o] = true := by simpa [pure] using h5
  refine ⟨⟨d, s, r, q, o⟩, rfl, (fun | 0 => i0 | 1 => i1 | 2 => i2 | 3 => i3 | 4 => i4 | 5 => i5), ?_, e0, ‹_›, h1,
    y, e2, h2, h3, z, e4, hpass⟩
  simp [Transcript.log, Action.challenge, Action.reply, Action.reply₂, Action.ofFn, Action.all, hpass]

/-- **An accepted run of the graph is an accepted case of P2**, against any prover: the attester's coins and measurement,
the prover's two replies, the declaration `select` reads, the boundary's reading of each message, and the deployed check's
accept of the log the attester kept of them. -/
theorem p2_accepted {B : Boundary} {select : Message → Option (P2Protocol.Params × P2Protocol.Commitment)}
    {p a v : Party} {witness : I p X} {seed : I a Message × Nat} {sample : I a Message} {measurement : I a Measurement}
    {receipt : X → Message → Option Message} {opening : X → Message → Message → Option Message} {ans : Answers I}
    (hp : p = ans.prover) (ha : a ≠ ans.prover) (hv : v ≠ ans.prover) {d : Message} {h : Log}
    {out : Unit → Option Message}
    (ran : Played ans (p2 B select p a v witness seed sample measurement receipt opening) (fun _ => some d) h out)
    (yes : out () = some [true]) :
    ∃ (t : Transcript) (i : Fin 6 → Nat) (z : Measurement) (dc : P2Protocol.Params × P2Protocol.Commitment)
      (ch : List ByteArray) (rs : List (List ByteArray)) (cs os : List ByteArray),
      t.declaration = d ∧ h = t.log p a v i ∧ ans.input (i 0) seed.1 = some t.seed ∧ ans.reply (i 1) = some t.receipt ∧
      ans.input (i 2) sample = some t.position ∧ ans.reply (i 3) = some t.opening ∧
      ans.input (i 4) measurement = some z ∧ select d = some dc ∧ B.challenges t.seed = some ch ∧
      B.roots t.receipt = some rs ∧ B.coins t.position = some cs ∧ B.openings t.opening = some os ∧
      ∃ out prof, verify dc.1 dc.2 (evidenceOf dc.1 dc.2 ch rs cs os z) = .accept out prof := by
  obtain ⟨t, i, y, z, rfl, hh, h0, -, h1, h2, hy, h3, h4, ok⟩ := poub_accepted hp ha hv ran yes
  cases hy
  obtain ⟨dc, hd, ok⟩ := (Option.any_eq_true _ _).1 ok
  obtain ⟨ch, hch, ok⟩ := (Option.any_eq_true _ _).1 ok
  obtain ⟨rs, hrs, ok⟩ := (Option.any_eq_true _ _).1 ok
  obtain ⟨cs, hcs, ok⟩ := (Option.any_eq_true _ _).1 ok
  obtain ⟨os, hos, ok⟩ := (Option.any_eq_true _ _).1 ok
  exact ⟨t, i, z, dc, ch, rs, cs, os, rfl, hh, h0, h1, h2, h3, h4, hd, hch, hrs, hcs, hos, accepted_iff.1 ok⟩

/-- **What an accepted run of the graph establishes**, by `relation_of_accept`: the session the attester's log replays to
meets `Relation` at the declaration's params and commitment. -/
theorem p2_relation {B : Boundary} {select : Message → Option (P2Protocol.Params × P2Protocol.Commitment)}
    {p a v : Party} {witness : I p X} {seed : I a Message × Nat} {sample : I a Message} {measurement : I a Measurement}
    {receipt : X → Message → Option Message} {opening : X → Message → Message → Option Message} {ans : Answers I}
    (hp : p = ans.prover) (ha : a ≠ ans.prover) (hv : v ≠ ans.prover) {d : Message} {h : Log}
    {out : Unit → Option Message}
    (ran : Played ans (p2 B select p a v witness seed sample measurement receipt opening) (fun _ => some d) h out)
    (yes : out () = some [true]) :
    ∃ (t : Transcript) (z : Measurement) (dc : P2Protocol.Params × P2Protocol.Commitment)
      (ch : List ByteArray) (rs : List (List ByteArray)) (cs os : List ByteArray) (pub : P2Protocol.Public)
      (s : Session.State), t.declaration = d ∧ select d = some dc ∧ B.challenges t.seed = some ch ∧
      B.roots t.receipt = some rs ∧ B.coins t.position = some cs ∧ B.openings t.opening = some os ∧
      Relation dc.1 dc.2 (evidenceOf dc.1 dc.2 ch rs cs os z) pub s := by
  obtain ⟨t, -, z, dc, ch, rs, cs, os, hd, -, -, -, -, -, -, hs, h1, h2, h3, h4, pub, prof, ok⟩ :=
    p2_accepted hp ha hv ran yes
  obtain ⟨s, hr⟩ := relation_of_accept ok
  exact ⟨t, z, dc, ch, rs, cs, os, pub, s, hd, hs, h1, h2, h3, h4, hr⟩

end Verity.Constructions.Poub.InGraph
