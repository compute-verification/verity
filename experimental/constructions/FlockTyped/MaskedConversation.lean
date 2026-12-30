import constructions.FlockTyped.Conversation
import constructions.FlockTyped.MaskedSession

/-! **Masked Flock's conversation**, the same chain of Common's as Flock's (`converse`): Flock's front, then level 0
behind its pads (its lanes, the pair's sums and the pair's coins), then Flock's levels from level 1 on, then the inner
argument; each repetition opens with its pads' root. The verdict is `maskedFlock` on the response and the coins read
back. A run with a message missing is not accepted (`verdict_true`). The honest prover sends the masked session's
answer (`maskedResponse`) turn by turn, and stops at the first move whose drawn coin stops it
(`MaskedSessionCoins.stopsAt`), which reads only the coins drawn by then. -/
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Verity.Security Rounds Rounds.Execution Common

variable {E Digest : Type} (coin : Codec E) (numberBits : Nat) (digest : Codec Digest) (digestBits : Nat)

local notation "num" => Format.number coin numberBits
local notation "dig" => Format.fixed digest digestBits

/-! ## The turns, in the deployed order -/

/-- Masked level 0's level: Flock's, at the masked queries. -/
def hiddenLevel (m : Nat) : Level := { levelAt m 0 with queries := hiddenQueries m }

/-- The masked opening: its point; level 0's value, batching coin and first message; level 0's lanes; the pair's
sums, then the pair's two coins; level 0's close at the masked queries; each later level's lanes and close. -/
def hiddenOpeningTurns (m bits : Nat) : List Move :=
  [.draw ((m - 7) * bits), .send, .draw bits, .send] ++ laneTurns m 0 bits ++ [.send, .draw (2 * bits), .draw (2 * bits)] ++
    closeTurns (hiddenQueries m) (levelAt m 1).cols bits ++
    ((List.range' 1 (levelsAt m - 2)).flatMap fun l => laneTurns m l bits ++ foldTurns m l bits) ++
    laneTurns m (levelsAt m - 1) bits ++ lastTurns m bits

/-- The inner argument: the repeated c, then ε; ρ and σ, then the batching coins; τ's commitment, then β; Y, then the
column coins. -/
def innerTurns (bits : Nat) : List Move :=
  [.send, .draw bits, .send, .draw (10 * bits), .send, .draw bits, .send, .draw (innerQueries * bits)]

/-- A masked repetition: its pads' root, Flock's front, the masked opening, the inner argument. -/
def maskedRepetitionTurns (S : Constraints) (bits : Nat) : List Move :=
  [.send] ++ frontTurns S bits ++ hiddenOpeningTurns S.m bits ++ innerTurns bits

/-- **The masked session's turns**: the cap, the link points, both repetitions, then what both owe. -/
def maskedSessionTurns (S : Constraints) (bits : Nat) : List Move :=
  [.send, .draw (2 * (24 + S.blocksLog) * bits)] ++ maskedRepetitionTurns S bits ++ maskedRepetitionTurns S bits ++
    [.send, .send]

/-! ## The messages -/

section messages
variable [Add E] [Mul E] [OfNat E 0]

def Format.handOver (n : Format E) : Format (Wide E × Wide E) := n.wide.pair n.wide

/-- Level 0's close: its lane messages after the hand-over, the blinded word's claim, the padding's combination, the
blinded word's message and the next table's cap. -/
def Format.close0 (n : Format E) (d : Format Digest) :
    Format (List (Said E) × Wide E × List (Wide E) × Said E × List Digest) :=
  (Format.list n.said).pair (n.wide.pair ((Format.list n.wide).pair (n.said.pair (Format.list d))))

def Format.maskedOpenings (n : Format E) (d : Format Digest) : Format (MaskedOpenings Digest E) :=
  ((Format.list (Format.queried d)).pair (n.pair ((Format.list Format.bit).pair ((Format.list (n.pair n)).pair
    ((Format.list (Format.list Format.bit)).pair (Format.list (Format.list d))))))).map
    (fun p => ⟨p.1, ⟨p.2.1, p.2.2.1, p.2.2.2.1, p.2.2.2.2.1, p.2.2.2.2.2⟩⟩)
    fun o => (o.table, o.inner.τ, o.inner.salt, o.inner.columns, o.inner.salts, o.inner.paths)

def hiddenOpeningMessages (m : Nat) (o : HiddenResponse Digest E E) : List Message :=
  let f₀ := o.folds.headD ⟨[], [], [], (⟨0, 0⟩, ⟨0, 0⟩)⟩
  [(num).write o.value, (num).said.write o.first] ++ o.lanes.map (num).said.write ++
    [(Format.handOver num).write (o.handOver.e0, o.handOver.e1),
      (Format.close0 num dig).write (f₀.rounds, o.handOver.blinded, o.handOver.padding, o.after, f₀.cap)] ++
    f₀.samples.map ((num).pair (num).said).write ++ [(num).said.write f₀.batch] ++
    (o.folds.tail.zipIdx.flatMap fun (f, l) => foldMessages coin numberBits digest digestBits m (l + 1) f) ++
    (o.last.take (lanesAt m (levelsAt m - 1) - 1)).map (num).said.write ++
    [((Format.list (num).said).pair (Format.list num)).write (o.last.drop (lanesAt m (levelsAt m - 1) - 1), o.word)]

def innerMessages (r : InnerResponse E Digest) : List Message :=
  [(num).write r.c, ((num).pair num).write (r.ρ, r.σ), (dig).write r.sealed, (Format.list num).write r.y]

def maskedRepetitionMessages (S : Constraints) (r : MaskedResponse Digest E S) : List Message :=
  [(dig).write r.pads] ++ frontMessages coin numberBits S r.covered.zerocheck r.covered.lincheck r.covered.ringSwitch ++
    hiddenOpeningMessages coin numberBits digest digestBits S.m r.covered.opening ++ innerMessages coin numberBits digest digestBits r.inner

/-- **The masked response, one message a turn.** -/
def maskedSessionMessages (S : Constraints) (r : MaskedSessionResponse Digest E S) : List Message :=
  [(Format.list dig).write r.root] ++ maskedRepetitionMessages coin numberBits digest digestBits S r.first ++
    maskedRepetitionMessages coin numberBits digest digestBits S r.second ++
    [(Format.maskedOpenings num dig).write r.openings.1, (Format.maskedOpenings num dig).write r.openings.2]

def readHiddenOpening (m : Nat) : Replies (HiddenResponse Digest E E) := do
  let value ← Replies.next num
  let first ← Replies.next (num).said
  let lanes ← listM (Replies.next (num).said) (lanesAt m 0 - 1)
  let (e0, e1) ← Replies.next (Format.handOver num)
  let (rounds₀, blinded, padding, after, cap₀) ← Replies.next (Format.close0 num dig)
  let s₀ ← Replies.next ((num).pair (num).said)
  let s₁ ← Replies.next ((num).pair (num).said)
  let batch₀ ← Replies.next (num).said
  let folds ← (List.range' 1 (levelsAt m - 2)).mapM (readFold coin numberBits digest digestBits m)
  let head ← listM (Replies.next (num).said) (lanesAt m (levelsAt m - 1) - 1)
  let (tail, word) ← Replies.next ((Format.list (num).said).pair (Format.list num))
  pure ⟨value, first, lanes, ⟨e0, e1, blinded, padding⟩, after, ⟨rounds₀, cap₀, [s₀, s₁], batch₀⟩ :: folds,
    head ++ tail, word⟩

def readInner : Replies (InnerResponse E Digest) := do
  let c ← Replies.next num
  let (ρ, σ) ← Replies.next ((num).pair num)
  let sealed ← Replies.next dig
  let y ← Replies.next (Format.list num)
  pure ⟨c, ρ, σ, sealed, y⟩

def readMaskedRepetition (S : Constraints) : Replies (MaskedResponse Digest E S) := do
  let pads ← Replies.next dig
  let (z, l, rs) ← readFront coin numberBits S
  let opening ← readHiddenOpening coin numberBits digest digestBits S.m
  let inner ← readInner coin numberBits digest digestBits
  pure ⟨pads, ⟨z, l, rs, opening⟩, inner⟩

/-- **The masked response read back from the messages**, in the order `maskedSessionMessages` writes them. -/
def readMaskedSession (S : Constraints) : Replies (MaskedSessionResponse Digest E S) := do
  let root ← Replies.next (Format.list dig)
  let first ← readMaskedRepetition coin numberBits digest digestBits S
  let second ← readMaskedRepetition coin numberBits digest digestBits S
  let o₁ ← Replies.next (Format.maskedOpenings num dig)
  let o₂ ← Replies.next (Format.maskedOpenings num dig)
  pure ⟨root, first, second, (o₁, o₂)⟩

end messages

/-! ## The draws -/

/-- The masked opening's draws: Flock's, the pair's two after level 0's lanes. -/
def hiddenOpeningDraws (c : HiddenCoins E) : List Message :=
  let f₀ := c.opening.folds.headD ⟨[], [], ⟨[], [], c.opening.batch⟩⟩
  [(Format.count num c.opening.point.length).write c.opening.point, (num).write c.opening.batch] ++
    f₀.rounds.map (num).wide.write ++ [(num).wide.write c.pair.1, (num).wide.write c.pair.2] ++
    tailDraws coin numberBits f₀.samples f₀.query ++
    c.opening.folds.tail.flatMap (foldDraws coin numberBits) ++
    c.opening.rounds.map (num).wide.write ++ queryDraws coin numberBits c.opening.query

def innerDraws (c : InnerCoins E) : List Message :=
  [(num).write c.sacrifice, (Format.count num c.batch.length).write c.batch, (num).write c.β,
    (Format.count num c.columns.length).write c.columns]

def maskedRepetitionDraws {S : Constraints} (c : MaskedCoins E S) : List Message :=
  frontDraws coin numberBits c.plain ++ hiddenOpeningDraws coin numberBits c.opening ++ innerDraws coin numberBits c.inner

/-- **The masked coins, one message a draw.** -/
def maskedSessionDraws {S : Constraints} (c : MaskedSessionCoins E S) : List Message :=
  [(Format.vector (Format.vector num (24 + S.blocksLog)) 2).write c.points] ++
    maskedRepetitionDraws coin numberBits c.first ++ maskedRepetitionDraws coin numberBits c.second

def readHiddenOpeningCoins (m : Nat) : Draws (HiddenCoins E) := do
  let point ← Draws.next (Format.count num (m - 7))
  let batch ← Draws.next num
  let lanes₀ ← listM (Draws.next (num).wide) (lanesAt m 0)
  let ρ₀ ← Draws.next (num).wide
  let ρ₁ ← Draws.next (num).wide
  let (samples₀, query₀) ← readTail coin numberBits (hiddenLevel m) (levelAt m 1).cols
  let folds ← (List.range' 1 (levelsAt m - 2)).mapM (readFoldCoins coin numberBits m)
  let rounds ← listM (Draws.next (num).wide) (lanesAt m (levelsAt m - 1))
  let query ← readQuery coin numberBits (levelAt m (levelsAt m - 1))
  pure ⟨⟨point, batch, ⟨lanes₀, samples₀, query₀⟩ :: folds, rounds, query⟩, (ρ₀, ρ₁)⟩

def readInnerCoins : Draws (InnerCoins E) := do
  let sacrifice ← Draws.next num
  let batch ← Draws.next (Format.count num 10)
  let β ← Draws.next num
  let columns ← Draws.next (Format.count num innerQueries)
  pure ⟨sacrifice, batch, β, columns⟩

def readMaskedRepetitionCoins (S : Constraints) : Draws (MaskedCoins E S) := do
  let (zc, lc, rc) ← readFrontCoins coin numberBits S
  let h ← readHiddenOpeningCoins coin numberBits S.m
  let inner ← readInnerCoins coin numberBits
  pure ⟨⟨zc, lc, rc, h.opening⟩, h.pair, inner⟩

/-- **The masked coins read back from everything drawn.** -/
def readMaskedSessionCoins (S : Constraints) : Draws (MaskedSessionCoins E S) := do
  let points ← Draws.next (Format.vector (Format.vector num (24 + S.blocksLog)) 2)
  let first ← readMaskedRepetitionCoins coin numberBits S
  let second ← readMaskedRepetitionCoins coin numberBits S
  pure ⟨points, first, second⟩


/-! ## The conversation at a statement -/

variable {Op : Nat → Type} {Blind : Type} {width : Nat} (D : CircuitDescription Op)
  (eval : ∀ {n}, Op n → Bits n → Bool) (commit : Commitment Blind width)
  (constraints : DecidedStatement D commit → Constraints)
  (encode : (s : DecidedStatement D commit) → Opening D (Blind := Blind) → Table (constraints s))
  (slot : DecidedStatement D commit → MaskSlot)
  [Add E] [Mul E] [OfNat E 0] [OfNat E 1] [Inv E] [Extension E] [DecidableEq E] [DecidableEq Digest] [Inhabited Digest]
  (lagrange : E → Fin 64 → E) (skip : SkipDomain E) (pinned : Fin 7 → E) (packing : Packing E) (ω : Nat → E)
  (padding : E) (node : Digest → Digest → Digest) (leaf : List Word → List Bool → Digest)
  (tauLeaf : Word → List Bool → Digest) (saltBits : Nat) (point : Nat → E) (low : E → Nat)

local notation "maskedFlockAt" => maskedFlock D commit constraints lagrange skip pinned packing ω padding node leaf tauLeaf
  saltBits point low

/-- **The verdict**: `maskedFlock` on the response and the coins read back; a message or a draw that does not read is
refused. -/
def decideMaskedSession (s : DecidedStatement D commit) : Message → List Message → Bool :=
  decideBy (readMaskedSessionCoins coin numberBits (constraints s))
    (readMaskedSession coin numberBits digest digestBits (constraints s)) fun r c => maskedFlockAt s r c

/-- **Masked Flock's conversation** at a statement. -/
def maskedConversation (s : DecidedStatement D commit) : Protocol (Local Ask) (Fin 1) Unit :=
  converse (maskedSessionTurns (constraints s) numberBits)
    (decideMaskedSession coin numberBits digest digestBits D commit constraints lagrange skip pinned packing ω padding
      node leaf tauLeaf saltBits point low s)

/-- The masked response any prover σ sends against the coins c, read back from its messages. -/
def maskedRunResponse (s : DecidedStatement D commit) (σ : Strategy) (c : MaskedSessionCoins E (constraints s)) :
    Option (MaskedSessionResponse Digest E (constraints s)) :=
  ((chainMessages (maskedSessionTurns (constraints s) numberBits) σ (maskedSessionDraws coin numberBits c)).mapM id).bind
    fun ms => (readMaskedSession coin numberBits digest digestBits (constraints s)).all
      (split (maskedSessionTurns (constraints s) numberBits) ms).1

/-- The verdict of σ's run against the coins c. -/
def maskedVerdictAt (s : DecidedStatement D commit) (σ : Strategy) (c : MaskedSessionCoins E (constraints s)) :
    Option Message :=
  verdictRun (maskedSessionTurns (constraints s) numberBits)
    (decideMaskedSession coin numberBits digest digestBits D commit constraints lagrange skip pinned packing ω padding
      node leaf tauLeaf saltBits point low s) σ (maskedSessionDraws coin numberBits c)

/-! ## The honest prover -/

/-- Masked coins of the deployed lengths, every one zero. -/
def zeroMaskedCoins (S : Constraints) : MaskedSessionCoins E S :=
  let plain := zeroCoins (E := E) S
  let zeros := fun n => List.replicate n (0 : E)
  let query₀ : QueryCoins E := ⟨zeros (hiddenQueries S.m), zeros (Nat.log2 (hiddenQueries S.m - 1) + 1), 0⟩
  let opening := { plain.first.opening with
    folds := plain.first.opening.folds.modifyHead fun f => { f with query := query₀ } }
  let rep : MaskedCoins E S := ⟨{ plain.first with opening := opening }, (⟨0, 0⟩, ⟨0, 0⟩),
    ⟨0, zeros 10, 0, zeros innerQueries⟩⟩
  ⟨plain.points, rep, rep⟩

def completeMaskedCoins (S : Constraints) (q : Message) : MaskedSessionCoins E S :=
  ((readMaskedSessionCoins coin numberBits S).all
    (q ++ ((maskedSessionDraws coin numberBits (zeroMaskedCoins S)).flatten.drop q.length))).getD (zeroMaskedCoins S)

/-! ## Where the masked prover stops -/

section stops
variable {S : Constraints}

/-- The move, in a masked repetition's moves, of the lincheck's last coin: the rank test's points are drawn before it,
and the ring switch's slices follow it. -/
def rankMove (S : Constraints) : Nat := 1 + (2 * (S.m - 6) + 2 * (S.kLog - 6) + 7)

/-- The move of the pair's second coin. -/
def pairMove (S : Constraints) (bits : Nat) : Nat := 1 + (frontTurns S bits).length + (2 * lanesAt S.m 0 + 5)

/-- The move of β. -/
def betaMove (S : Constraints) (bits : Nat) : Nat :=
  1 + (frontTurns S bits).length + (hiddenOpeningTurns S.m bits).length + 5

/-- **Whether a masked repetition's prover stops at its move t**, `earlier` the earlier repetitions' coins: at the
outer coins where one is 1, at the lincheck's last coin where the rank test fails, at the pair's second coin where
the pair is dependent, at β where it is zero. Each reads only the coins drawn by move t. -/
def MaskedCoins.stopsAt (sl : MaskSlot) (bits : Nat) (earlier : List (MaskedCoins E S)) (c : MaskedCoins E S)
    (t : Nat) : Bool :=
  (t == 1 && (List.finRange (S.m - 13)).any fun i => decide (c.plain.zerocheck.outer i = 1)) ||
    (t == rankMove S && !maskRanked packing pinned S sl (earlier ++ [c])) ||
    (t == pairMove S bits && !independent c.pair) || (t == betaMove S bits && decide (c.inner.β = 0))

/-- **Whether the masked prover stops at move t** of the session: at its repetitions' stops. -/
def MaskedSessionCoins.stopsAt (sl : MaskSlot) (bits : Nat) (c : MaskedSessionCoins E S) (t : Nat) : Bool :=
  (decide (2 ≤ t) && c.first.stopsAt pinned packing sl bits [] (t - 2)) ||
    (decide (2 + (maskedRepetitionTurns S bits).length ≤ t) &&
      c.second.stopsAt pinned packing sl bits [c.first] (t - (2 + (maskedRepetitionTurns S bits).length)))

end stops

/-- **The masked honest prover**: at its k-th turn, at the coins drawn so far, the rest zero, the k-th message of the
masked session's answer, where it has not stopped at a move before. -/
def maskedHonestProver (s : DecidedStatement D commit) (a : Opening D (Blind := Blind)) (tape : MaskedTape E (constraints s)) :
    Strategy :=
  Strategy.turns fun k xs =>
    let c := completeMaskedCoins coin numberBits (constraints s)
      (split (maskedSessionTurns (constraints s) numberBits) xs.tail).2.flatten
    if k < sentBefore (maskedSessionTurns (constraints s) numberBits) (c.stopsAt pinned packing (slot s) numberBits) then
      (maskedSessionMessages coin numberBits digest digestBits (constraints s)
        (maskedResponse D commit constraints encode slot lagrange skip pinned packing ω padding node leaf tauLeaf saltBits
          point low s a tape c).1)[k]?
    else none

/-! ## The laws (`MaskedConversationLaw.lean`) -/

/-- **Any prover's run**: against coins of the deployed lengths, the run of any prover σ is accepted exactly where
every message comes, the response reads and `maskedFlock` accepts it. -/
def MaskedRunLaw : Prop := ∀ s (σ : Strategy) (c : MaskedSessionCoins E (constraints s)),
  Codecs coin numberBits digest digestBits → c.Fit →
  (maskedVerdictAt coin numberBits digest digestBits D commit constraints lagrange skip pinned packing ω padding node leaf
    tauLeaf saltBits point low s σ c = some [true] ↔
    (maskedRunResponse coin numberBits digest digestBits D commit constraints s σ c).any fun r => maskedFlockAt s r c)

/-- **The masked session's order**: the cap is the same whatever the coins; and the first 2 + |repetition| messages are
the same for two coins with the same link points and first repetition. -/
def MaskedSessionOrder : Prop := ∀ (S : Constraints) (σ : Strategy) (c c' : MaskedSessionCoins E S), c.Fit → c'.Fit →
  (chainMessages (maskedSessionTurns S numberBits) σ (maskedSessionDraws coin numberBits c)).take 1 =
    (chainMessages (maskedSessionTurns S numberBits) σ (maskedSessionDraws coin numberBits c')).take 1 ∧
  (c.points = c'.points → c.first = c'.first →
    (chainMessages (maskedSessionTurns S numberBits) σ (maskedSessionDraws coin numberBits c)).take
        (2 + (maskedRepetitionTurns S numberBits).length) =
      (chainMessages (maskedSessionTurns S numberBits) σ (maskedSessionDraws coin numberBits c')).take
        (2 + (maskedRepetitionTurns S numberBits).length))

/-- **The honest run**: against coins of the deployed lengths, the masked honest prover's response is the masked
session's answer where the coins do not stop it (`MaskedSessionCoins.stops`), and none where they do. It stops on the
coins alone: at an opening that does not satisfy the constraints it sends its answer, which the verifier refuses,
where `maskedSession` is none. -/
def MaskedHonestLaw : Prop := ∀ s a (tape : MaskedTape E (constraints s)) (c : MaskedSessionCoins E (constraints s)),
  Codecs coin numberBits digest digestBits → 25 ≤ (constraints s).m → (constraints s).m ≤ 35 → c.Fit →
  maskedRunResponse coin numberBits digest digestBits D commit constraints s
      (maskedHonestProver coin numberBits digest digestBits D commit constraints encode slot lagrange skip pinned packing ω
        padding node leaf tauLeaf saltBits point low s a tape) c =
    if c.stops packing pinned (slot s) then none
    else some (maskedResponse D commit constraints encode slot lagrange skip pinned packing ω padding node leaf tauLeaf
      saltBits point low s a tape c).1

/-- **Completeness on the run**: for an opening that satisfies the relation, the masked honest prover's run is accepted
on all but ε of the draws of its tape and the coins. -/
def MaskedConversationCompleteness (s : DecidedStatement D commit)
    (draws : List (MaskedTape E (constraints s) × MaskedSessionCoins E (constraints s))) (ε : Nat) : Prop :=
  Complete (Statement := Unit) (fun _ a => Relation D eval commit s.toCircuitStatement a)
    (fun _ a t => maskedHonestProver coin numberBits digest digestBits D commit constraints encode slot lagrange skip pinned
      packing ω padding node leaf tauLeaf saltBits point low s a t) id
    (fun σ c _ => maskedVerdictAt coin numberBits digest digestBits D commit constraints lagrange skip pinned packing ω
      padding node leaf tauLeaf saltBits point low s σ c)
    (fun _ v => v = some [true]) (fun _ _ E => hits draws E ≤ ε)

end Constructions.FlockTyped
