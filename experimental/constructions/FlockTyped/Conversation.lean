module

public import constructions.FlockTyped.OpeningPhase
public import constructions.FlockTyped.Session

/-! **Flock's conversation**, one graph of Core's (`converse`) at a statement: the turns in the deployed order, each
message one value of the session's response and each draw one group of its coins, written by their formats; the
verdict is `flock` on the response and the coins read back from them. The response is `SessionResponse`, cut by turn
(`sessionMessages`, `readSession`); the coins are `SessionCoins`, in the order they are drawn (`sessionDraws`,
`readSessionCoins`). -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Verity.Security Rounds Rounds.Execution Common

variable {E Digest : Type} (coin : Codec E) (numberBits : Nat) (digest : Codec Digest) (digestBits : Nat)

/-! ## The formats of the messages and the draws -/

section formats
variable {E Digest : Type}

/-- A level's answers to its queries: the rows, the salts and the paths, each a list of lists. -/
def Format.queried (paths : Format (List (List Digest))) : Format (Queried Digest) :=
  (Format.rows.pair (Format.salts.pair paths)).map
    (fun p => ⟨p.1, p.2.1, p.2.2⟩) fun q => (q.rows, q.salts, q.paths)

/-- One level sends rows, salts and paths in that order. -/
def Frame.queried (w n : Nat) :=
  let part (bits : Nat) := Frame.loop (Frame.block n bits)
  Circuit.Program.seq (part 128) (Frame.next
    (Circuit.Program.seq (part 1) (Frame.next (part w))))

def Frame.skipQueried (w : Nat) (m : Rounds.Message) :=
  let part (bits : Nat) := Frame.skipList (Frame.skipBlock bits)
  (part 128 m).bind fun t => (part 1 t).bind (part w)

theorem Frame.advances_queried (w n : Nat) :
    Frame.Advances (Frame.queried w n) (Frame.skipQueried w) :=
  (Frame.advances_block n 128).loop.seq
    ((Frame.advances_block n 1).loop.seq (Frame.advances_block n w).loop)

/-- The suffix after all levels is empty in a plain reply and starts the
inner proof in masked mode. -/
def Frame.queries (w n : Nat) := Frame.loop (Frame.queried w n)

def Frame.skipQueries (w : Nat) := Frame.skipList (Frame.skipQueried w)

theorem Frame.advances_queries (w n : Nat) :
    Frame.Advances (Frame.queries w n) (Frame.skipQueries w) :=
  (Frame.advances_queried w n).loop

def Format.queries (c : Codec Digest) (w : Nat) : Format (List (Queried Digest)) :=
  Format.framed (.list (.queried (.paths c w))) (Frame.queries w)
    (Frame.advances_queries w)
    (by
      apply Format.Tracks.list
      unfold Format.queried
      apply Format.Tracks.map
      exact (Format.tracks_blocks _ _ _).pair
        ((Format.tracks_blocks _ _ _).pair (Format.tracks_blocks _ _ _)))

theorem Format.queries_eq (c : Codec Digest) (w : Nat) :
    Format.queries c w = .list (.queried (.paths c w)) := by
  erw [Format.queries, Format.framed_eq]

end formats

local notation "num" => Format.number coin numberBits
local notation "dig" => Format.fixed digest digestBits

/-! ## The turns, in the deployed order -/

/-- A level's lanes: the first lane's coins; then, for each further lane, the message after the lane before and that
lane's coins. The message after the last lane opens the level's close. -/
def laneTurns (m l bits : Nat) : List Move := .draw (2 * bits) :: rounds (lanesAt m l - 1) (2 * bits)

/-- A level's close below the last, at q queries and the next table's zcols columns: the message that opens it with the
next table's cap; each of the next table's two out-of-domain points, its value and message, and its batching coin; the
queries, their consistency coins, the batch's message and its coin. -/
def closeTurns (q zcols bits : Nat) : List Move :=
  let z := (zcols + 4) * bits
  [.send, .draw z, .send, .draw bits, .draw z, .send, .draw bits, .draw (q * bits),
    .draw ((Nat.log2 (q - 1) + 1) * bits), .send, .draw bits]

/-- The close of level l below the last: its message the last lane's. -/
def foldTurns (m l bits : Nat) : List Move := closeTurns (levelAt m l).queries (levelAt m (l + 1)).cols bits

/-- The last level's close: the last lane's message with the last word; the queries, their consistency coins and the
batch's coin. -/
def lastTurns (m bits : Nat) : List Move :=
  let q := (levelAt m (levelsAt m - 1)).queries
  [.send, .draw (q * bits), .draw ((Nat.log2 (q - 1) + 1) * bits), .draw bits]

/-- **The zerocheck**: its outer coins; its rows; z; its rounds; a and b. -/
def zerocheckPhase {E : Type} (coin : Codec E) (bits : Nat) (S : Constraints) :
    Phase (ZerocheckResponse E S) (ZerocheckCoins E S) :=
  let n := Format.number coin bits
  .via (.append (.draw ((S.m - 13) * bits) (.vector n (S.m - 13))) <|
      .append (.send ((Format.vector n 64).pair (.vector n 64))) <| .append (.draw bits n) <|
      .append (.rounds (S.m - 6) (n.pair n) bits n) <| .send (n.pair n))
    (fun (_, (rowAB, rowC), _, rounds, (a, b)) => ⟨rowAB, rowC, rounds, a, b⟩)
    (fun r => ((), (r.rowAB, r.rowC), (), r.rounds, (r.a, r.b)))
    (fun (outer, _, z, ρ, _) => ⟨outer, z, ρ⟩) (fun c => (c.outer, (), c.z, c.ρ, ()))

/-- **The lincheck**: α, then β; its rounds; its row; its last coin. -/
def lincheckPhase {E : Type} (coin : Codec E) (bits : Nat) (S : Constraints) :
    Phase (LincheckResponse E S) (LincheckCoins E S) :=
  let n := Format.number coin bits
  .via (.append (.draw bits n) <| .append (.draw bits n) <| .append (.rounds (S.kLog - 6) (n.pair n) bits n) <|
      .append (.send (.vector n 64)) <| .draw bits n)
    (fun (_, _, rounds, row, _) => ⟨rounds, row⟩) (fun r => ((), (), r.rounds, r.row, ()))
    (fun (α, β, rounds, _, last) => ⟨α, β, last, rounds⟩) (fun c => (c.α, c.β, c.rounds, (), c.last))

/-- **The ring switch**: each claim's slices and its seven coins; the batch. -/
def ringSwitchPhase {E : Type} (coin : Codec E) (bits : Nat) (S : Constraints) :
    Phase (RingSwitchResponse E S) (RingSwitchCoins E S) :=
  let n := Format.number coin bits
  .via (.append (.rounds S.claims (.vector n 128) (7 * bits) (.vector n 7)) <|
      .draw (S.claims * bits) (.vector n S.claims))
    (fun (slices, _) => ⟨slices⟩) (fun r => (r.slices, ())) (fun (points, batch) => ⟨points, batch⟩)
    (fun c => (c.points, c.batch))

/-- A repetition's first three phases. -/
def frontPhase {E : Type} (coin : Codec E) (bits : Nat) (S : Constraints) :
    Phase (ZerocheckResponse E S × LincheckResponse E S × RingSwitchResponse E S)
      (ZerocheckCoins E S × LincheckCoins E S × RingSwitchCoins E S) :=
  (zerocheckPhase coin bits S).append ((lincheckPhase coin bits S).append (ringSwitchPhase coin bits S))

/-- The codec that writes nothing: the turns of a phase do not depend on the codec. -/
def Codec.nothing : Codec Unit := ⟨fun _ => [], fun _ => some ()⟩

def frontTurns (S : Constraints) (bits : Nat) : List Move := (frontPhase .nothing bits S).turns

def openingTurns (m bits : Nat) : List Move := (openingPhase .nothing bits .nothing 0 m).turns

/-- **A repetition**: its first three phases, then the opening. -/
def repetitionPhase {E Digest : Type} (coin : Codec E) (bits : Nat) (digest : Codec Digest) (digestBits : Nat)
    (S : Constraints) : Phase (RepetitionResponse Digest E E S) (RepetitionCoins E S) :=
  .via (.append (frontPhase coin bits S) (openingPhase coin bits digest digestBits S.m))
    (fun ((z, l, rs), opening) => ⟨z, l, rs, opening⟩) (fun r => ((r.zerocheck, r.lincheck, r.ringSwitch), r.opening))
    (fun ((z, l, rs), opening) => ⟨z, l, rs, opening⟩) (fun c => ((c.zerocheck, c.lincheck, c.ringSwitch), c.opening))

/-- A session of the repetition p, plain or masked: the cap, the link points, p twice, then what each of the two owes. -/
def twicePhase {E Digest R C O : Type} (coin : Codec E) (bits : Nat) (digest : Codec Digest) (digestBits : Nat)
    (S : Constraints) (p : Phase R C) (owed : Format O) :=
  Phase.append (.send (.fixedList digest digestBits)) <| .append (.draw (2 * (24 + S.blocksLog) * bits)
    (.vector (.vector (.number coin bits) (24 + S.blocksLog)) 2)) <| .append p <| .append p <|
    .append (.send owed) (.send owed)

/-- **The session**: the cap, the link points, both repetitions, then both openings. -/
def sessionPhase {E Digest : Type} (coin : Codec E) (bits : Nat) (digest : Codec Digest) (digestBits : Nat)
    (S : Constraints) : Phase (SessionResponse Digest E E S) (SessionCoins E S) :=
  .via (twicePhase coin bits digest digestBits S (repetitionPhase coin bits digest digestBits S)
      (.queries digest digestBits))
    (fun (root, _, first, second, o₁, o₂) => ⟨root, first, second, (o₁, o₂)⟩)
    (fun r => (r.root, (), r.first, r.second, r.openings.1, r.openings.2))
    (fun (_, points, first, second, _) => ⟨points, first, second⟩) (fun c => ((), c.points, c.first, c.second, (), ()))

def repetitionTurns (S : Constraints) (bits : Nat) : List Move := (repetitionPhase .nothing bits .nothing 0 S).turns

/-- **The session's turns.** -/
def sessionTurns (S : Constraints) (bits : Nat) : List Move := (sessionPhase .nothing bits .nothing 0 S).turns

/-! ## Where a move is, and the coins before it -/

/-- The move of repetition r's first move (r = 0 or 1): after the cap, the link points and the repetitions before. -/
def repetitionMove (S : Constraints) (bits r : Nat) : Nat := 2 + r * (repetitionTurns S bits).length

/-- The move, within the opening, of level l's close (l below the last), whose message carries the next table's cap:
after the point, the value, the batch and the first message, each level before with its lanes and close, and level l's
lanes. -/
def closeInOpening (m bits l : Nat) : Nat :=
  4 + ((List.range l).map fun l' => (laneTurns m l' bits ++ foldTurns m l' bits).length).sum + (laneTurns m l bits).length

/-- **The move of repetition r's level-l close**, which carries level l + 1's cap. -/
def closeMove (S : Constraints) (bits r l : Nat) : Nat :=
  repetitionMove S bits r + (frontTurns S bits).length + closeInOpening S.m bits l

/-! ## The messages: the response cut by turn, and read back -/

def openingMessages (m : Nat) (o : OpeningResponse Digest E) : List Message :=
  (openingPhase coin numberBits digest digestBits m).messages o

/-- The messages of a repetition's first three phases. -/
def frontMessages (S : Constraints) (z : ZerocheckResponse E S) (l : LincheckResponse E S) (rs : RingSwitchResponse E S) :
    List Message := (frontPhase coin numberBits S).messages (z, l, rs)

/-- **The response, one message a turn.** -/
def sessionMessages (S : Constraints) (r : SessionResponse Digest E E S) : List Message :=
  (sessionPhase coin numberBits digest digestBits S).messages r

def readRepetition (S : Constraints) : Replies (RepetitionResponse Digest E E S) :=
  (repetitionPhase coin numberBits digest digestBits S).reply

/-- **The response read back from the messages.** -/
def readSession (S : Constraints) : Replies (SessionResponse Digest E E S) :=
  (sessionPhase coin numberBits digest digestBits S).reply

/-! ## The draws: the coins in the order they are drawn, and read back -/

/-- A level's queries, their consistency coins and the batch's coin. -/
def queryDraws (q : QueryCoins E) : List Message :=
  [(Format.count num q.queries.length).write q.queries, (Format.count num q.alpha.length).write q.alpha,
    (num).write q.batch]

/-- A level's draws after its lanes: each sample's point and batching coin, its queries'. -/
def tailDraws (samples : List (List E × E)) (q : QueryCoins E) : List Message :=
  (samples.flatMap fun (z, β) => [(Format.count num z.length).write z, (num).write β]) ++ queryDraws coin numberBits q

/-- A level's draws below the last: its lanes, then the rest. -/
def foldDraws (f : FoldCoins E) : List Message :=
  f.rounds.map (num).wide.write ++ tailDraws coin numberBits f.samples f.query

def openingDraws (m : Nat) (c : OpeningCoins E) : List Message := (openingPhase coin numberBits .nothing 0 m).draws c

/-- The draws of a repetition's first three phases. -/
def frontDraws {S : Constraints} (c : RepetitionCoins E S) : List Message :=
  (frontPhase coin numberBits S).draws (c.zerocheck, c.lincheck, c.ringSwitch)

def repetitionDraws {S : Constraints} (c : RepetitionCoins E S) : List Message :=
  (repetitionPhase coin numberBits .nothing 0 S).draws c

/-- **The coins, one message a draw.** -/
def sessionDraws {S : Constraints} (c : SessionCoins E S) : List Message :=
  (sessionPhase coin numberBits .nothing 0 S).draws c

/-- **The coins read back from everything drawn.** -/
def readSessionCoins (S : Constraints) : Draws (SessionCoins E S) := (sessionPhase coin numberBits .nothing 0 S).coins

/-- **The coins before move t**, as drawn: the draws among the first t moves. -/
def coinsBefore {S : Constraints} (c : SessionCoins E S) (t : Nat) : List Message :=
  (sessionDraws coin numberBits c).take (drawsIn (sessionTurns S numberBits) t)

/-- Both repetitions' opening coins have the schedule's lengths. -/
def SessionCoins.Fit {S : Constraints} (c : SessionCoins E S) : Prop := c.first.opening.Fit S ∧ c.second.opening.Fit S

/-! ## The conversation at a statement -/

variable {Op : Nat → Type} {Blind : Type} {width : Nat} (D : CircuitDescription Op)
  (eval : ∀ {n}, Op n → Bits n → Bool) (commit : Commitment Blind width)
  (constraints : DecidedStatement D commit → Constraints)
  (encode : (s : DecidedStatement D commit) → Opening D (Blind := Blind) → Table (constraints s))
  [Add E] [Mul E] [OfNat E 0] [OfNat E 1] [Inv E] [Extension E] [DecidableEq E] [DecidableEq Digest]
  (lagrange : E → Fin 64 → E) (skip : SkipDomain E) (pinned : Fin 7 → E) (packing : Packing E)
  (ω : Nat → E) (node : Digest → Digest → Digest) (leaf : List Word → List Bool → Digest) (saltBits : Nat)
  (low : E → Nat)

local notation "flockAt" => flock (lagrange := lagrange) (skip := skip) (pinned := pinned) (packing := packing)
  (ω := ω) (node := node) (leaf := leaf) (saltBits := saltBits) (low := low) (D := D) (commit := commit)
  (constraints := constraints)

/-- **The verdict**: `flock` on the response read from the messages and the coins read from the draws; a message or a
draw that does not read is refused. -/
def decideSession (s : DecidedStatement D commit) : Message → List Message → Bool :=
  decideBy (readSessionCoins coin numberBits (constraints s)) (readSession coin numberBits digest digestBits (constraints s))
    fun r c => flockAt s r c

/-- **Flock's conversation** at a statement. -/
def conversation (s : DecidedStatement D commit) : Protocol (Local Ask) (Fin 1) Unit :=
  converse (sessionTurns (constraints s) numberBits)
    (decideSession coin numberBits digest digestBits D commit constraints lagrange skip pinned packing ω node leaf
      saltBits low s)

/-- The response any prover σ sends against the coins c, read back from its messages; none where a message is missing
or does not read. -/
def response (s : DecidedStatement D commit) (σ : Strategy) (c : SessionCoins E (constraints s)) :
    Option (SessionResponse Digest E E (constraints s)) :=
  ((chainMessages (sessionTurns (constraints s) numberBits) σ (sessionDraws coin numberBits c)).mapM id).bind fun ms =>
    (readSession coin numberBits digest digestBits (constraints s)).all (split (sessionTurns (constraints s) numberBits) ms).1

/-- The verdict of σ's run against the coins c. -/
def verdictAt (s : DecidedStatement D commit) (σ : Strategy) (c : SessionCoins E (constraints s)) : Option Message :=
  verdictRun (sessionTurns (constraints s) numberBits)
    (decideSession coin numberBits digest digestBits D commit constraints lagrange skip pinned packing ω node leaf
      saltBits low s) σ (sessionDraws coin numberBits c)

/-! ## The honest prover -/

/-- Coins of the schedule's lengths, every one zero: what the honest prover reads where a coin is not drawn yet. -/
def zeroOpeningCoins (m : Nat) : OpeningCoins E :=
  let zeros := fun n => List.replicate n (0 : E)
  let wides := fun n => List.replicate n (⟨0, 0⟩ : Wide E)
  let query := fun (lv : Level) => (⟨zeros lv.queries, zeros (Nat.log2 (lv.queries - 1) + 1), 0⟩ : QueryCoins E)
  ⟨zeros (m - 7), 0, (List.range (levelsAt m - 1)).map fun l =>
      ⟨wides (lanesAt m l), [(zeros ((levelAt m (l + 1)).cols + 4), 0), (zeros ((levelAt m (l + 1)).cols + 4), 0)],
        query (levelAt m l)⟩,
    wides (lanesAt m (levelsAt m - 1)), query (levelAt m (levelsAt m - 1))⟩

def zeroCoins (S : Constraints) : SessionCoins E S :=
  let rep : RepetitionCoins E S := ⟨⟨fun _ => 0, 0, fun _ => 0⟩, ⟨0, 0, 0, fun _ => 0⟩, ⟨fun _ _ => 0, fun _ => 0⟩,
    zeroOpeningCoins (E := E) S.m⟩
  ⟨fun _ _ => 0, rep, rep⟩

/-- The coins a prefix of the draws fixes, the rest zero. -/
def completeCoins (S : Constraints) (q : Message) : SessionCoins E S :=
  ((readSessionCoins coin numberBits S).all
    (q ++ ((sessionDraws coin numberBits (zeroCoins S)).flatten.drop q.length))).getD (zeroCoins S)

/-- **The honest prover**: at its k-th turn, on every message so far, the k-th message of the session at the coins
drawn so far, the rest zero. -/
def honestReply [Inhabited Digest] (s : DecidedStatement D commit) (a : Opening D (Blind := Blind)) (tape : List Bool) :
    Nat → List Message → Option Message := fun k xs =>
    (sessionMessages coin numberBits digest digestBits (constraints s)
      (session (lagrange := lagrange) (skip := skip) (pinned := pinned) (packing := packing) (ω := ω) (node := node)
        (leaf := leaf) (saltBits := saltBits) (low := low) (D := D) (commit := commit) (constraints := constraints)
        (encode := encode) s a tape (completeCoins coin numberBits (constraints s)
          (split (sessionTurns (constraints s) numberBits) xs.tail).2.flatten)))[k]?

def honestProver [Inhabited Digest] (s : DecidedStatement D commit) (a : Opening D (Blind := Blind)) (tape : List Bool) :
    Strategy :=
  Strategy.turns (honestReply coin numberBits digest digestBits D commit constraints encode
    lagrange skip pinned packing ω node leaf saltBits low s a tape)

/-! ## The honest session's order, phase by phase, from which `HonestLaw` follows -/

/-- **The first three phases' honest messages are fixed by the coins before them**, on any table and link claims, where
the coins' codec writes its width and reads back what it writes. -/
def FrontCausal : Prop := ∀ (S : Constraints) (z : Table S) (links : Fin (2 * S.regions.length) → Claim E E S),
  (∀ e, (coin.encode e).length = numberBits) → (∀ e, coin.decode (coin.encode e) = some e) →
  Causal (frontTurns S numberBits) (fun _ => True) (frontDraws coin numberBits) fun c =>
    let (_, zr, lr, sr) := honestFront lagrange skip pinned packing S z links c
    frontMessages coin numberBits S zr lr sr

/-- **The opening's honest messages are fixed by the coins before them**, on any witness and batched claim, its coins
of the schedule's lengths. -/
def OpeningCausal [Inhabited Digest] : Prop := ∀ (S : Constraints) (w : Witness S) (b : Batched E E S),
  (∀ e, (coin.encode e).length = numberBits) → (∀ e, coin.decode (coin.encode e) = some e) →
  Causal (openingTurns S.m numberBits) (fun c => c.Fit S) (openingDraws coin numberBits S.m) fun c =>
    openingMessages coin numberBits digest digestBits S.m
      (opening ω node leaf low saltBits packing.pack packing.bit S w b c).2

/-- **The honest session's messages are fixed by the coins before them**: from `FrontCausal` and `OpeningCausal`, the
link claims and the batched claim being fixed by the coins before each phase. -/
def SessionCausal [Inhabited Digest] : Prop := ∀ (s : DecidedStatement D commit) a tape,
  (∀ e, (coin.encode e).length = numberBits) → (∀ e, coin.decode (coin.encode e) = some e) →
  Causal (sessionTurns (constraints s) numberBits) (fun c => c.Fit) (sessionDraws coin numberBits) fun c =>
    sessionMessages coin numberBits digest digestBits (constraints s)
      (session (lagrange := lagrange) (skip := skip) (pinned := pinned) (packing := packing) (ω := ω) (node := node)
        (leaf := leaf) (saltBits := saltBits) (low := low) (D := D) (commit := commit) (constraints := constraints)
        (encode := encode) s a tape c)

/-! ## The three laws (`ConversationLaw.lean`) -/

/-- The codecs write numbers and digests of their widths and read back what they write. -/
structure Codecs : Prop where
  (long : ∀ e, (coin.encode e).length = numberBits)
  (back : ∀ e, coin.decode (coin.encode e) = some e)
  (longDigest : ∀ d, (digest.encode d).length = digestBits)
  (backDigest : ∀ d, digest.decode (digest.encode d) = some d)

/-- **Any prover's run**: against coins of the schedule's lengths, the run of any prover σ is accepted exactly
where every message comes, the response reads and `flock` accepts it. -/
def RunLaw : Prop := ∀ s (σ : Strategy) (c : SessionCoins E (constraints s)), Codecs coin numberBits digest digestBits →
  c.Fit →
  (verdictAt coin numberBits digest digestBits D commit constraints lagrange skip pinned packing ω node leaf saltBits low
    s σ c = some [true] ↔
    (response coin numberBits digest digestBits D commit constraints s σ c).any fun r => flockAt s r c)

/-- **The session's order**, for any prover σ and coins of the schedule's lengths: the cap, the first message, is the
same whatever the coins; and the first 2 + |repetition| messages (the cap, the link points and every move of the first
repetition) are the same for two coins with the same link points and first repetition. -/
def SessionOrder : Prop := ∀ (S : Constraints) (σ : Strategy) (c c' : SessionCoins E S), c.Fit → c'.Fit →
  (chainMessages (sessionTurns S numberBits) σ (sessionDraws coin numberBits c)).take 1 =
    (chainMessages (sessionTurns S numberBits) σ (sessionDraws coin numberBits c')).take 1 ∧
  (c.points = c'.points → c.first = c'.first →
    (chainMessages (sessionTurns S numberBits) σ (sessionDraws coin numberBits c)).take
        (2 + (repetitionTurns S numberBits).length) =
      (chainMessages (sessionTurns S numberBits) σ (sessionDraws coin numberBits c')).take
        (2 + (repetitionTurns S numberBits).length))

/-- **The honest run**: against coins of the schedule's lengths, the honest prover's response is the session. -/
def HonestLaw [Inhabited Digest] : Prop := ∀ s a tape (c : SessionCoins E (constraints s)),
  Codecs coin numberBits digest digestBits → c.Fit →
  response coin numberBits digest digestBits D commit constraints s
    (honestProver coin numberBits digest digestBits D commit constraints encode lagrange skip pinned packing ω node leaf
      saltBits low s a tape) c =
    some (session (lagrange := lagrange) (skip := skip) (pinned := pinned) (packing := packing) (ω := ω)
      (node := node) (leaf := leaf) (saltBits := saltBits) (low := low) (D := D) (commit := commit)
      (constraints := constraints) (encode := encode) s a tape c)

/-! ## The headlines on the conversation's run -/

/-- **Completeness on the run**: for an opening that satisfies the relation, the honest prover's run is accepted on all
but ε of the draws of its tape and the coins. -/
def ConversationCompleteness [Inhabited Digest] (s : DecidedStatement D commit)
    (draws : List (List Bool × SessionCoins E (constraints s))) (ε : Nat) : Prop :=
  Complete (Statement := Unit) (fun _ a => Relation D eval commit s.toCircuitStatement a)
    (fun _ a t => honestProver coin numberBits digest digestBits D commit constraints encode lagrange skip pinned packing ω
      node leaf saltBits low s a t) id
    (fun σ c _ => verdictAt coin numberBits digest digestBits D commit constraints lagrange skip pinned packing ω node
      leaf saltBits low s σ c)
    (fun _ v => v = some [true]) (fun _ _ E => hits draws E ≤ ε)

/-- **Knowledge soundness on the run**: `KnowledgeSoundness` at any prover σ of the conversation, its run
the response σ sends (`response`), the words above level 0 functions of the coins drawn before the move that sends
their level's cap (`closeMove`). -/
def ConversationKnowledgeSoundness (s : DecidedStatement D commit) (points : List (LinkPoints E (constraints s)))
    (coins : List (RepetitionCoins E (constraints s))) (seeds : List (List (SessionCoins E (constraints s))))
    (efficient : (Unit → List (SessionCoins E (constraints s)) → Extractor (SessionCoins E (constraints s))
      (RunTranscript (E := E) (Digest := Digest) (constraints s)) (Opening D (Blind := Blind))) → Prop)
    (e : Errors) (list : Nat) : Prop :=
  KnowledgeSoundness D eval commit constraints lagrange skip pinned packing ω node leaf saltBits low s
    (Prover := Strategy) (response coin numberBits digest digestBits D commit constraints s)
    (fun w l c => coinsBefore coin numberBits c (closeMove (constraints s) numberBits w (l - 1))) points coins seeds
    efficient e list

end Constructions.FlockTyped
