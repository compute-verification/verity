module

public import constructions.FlockTyped.Conversation
public import constructions.FlockTyped.MaskedSession

/-! **Masked Flock's conversation**, the same chain of Common's as Flock's (`converse`): Flock's front, then level 0
behind its pads (its lanes, the pair's sums and the pair's coins), then Flock's levels from level 1 on, then the inner
argument; each repetition opens with its pads' root. The verdict is `maskedFlock` on the response and the coins read
back. A run with a message missing is not accepted (`verdict_true`). The honest prover sends the masked session's
answer (`maskedResponse`) turn by turn, and stops at the first move whose drawn coin stops it
(`MaskedSessionCoins.stopsAt`), which reads only the coins drawn by then. -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Verity.Security Rounds Rounds.Execution Common

variable {E Digest : Type} (coin : Codec E) (numberBits : Nat) (digest : Codec Digest) (digestBits : Nat)

local notation "num" => Format.number coin numberBits
local notation "dig" => Format.fixed digest digestBits

/-! ## The phases, in the deployed order -/

section phases
variable {E Digest : Type} (coin : Codec E) (bits : Nat) (digest : Codec Digest) (digestBits : Nat)

/-- What a repetition owes until after the session's last coin. -/
def Format.maskedOpenings (n : Format E) (table : Format (List (Queried Digest)))
    (paths : Format (List (List Digest))) : Format (MaskedOpenings Digest E) :=
  (table.pair (n.pair (Format.bits.pair ((Format.list (n.pair n)).pair
    (Format.salts.pair paths))))).map
    (fun p => ⟨p.1, ⟨p.2.1, p.2.2.1, p.2.2.2.1, p.2.2.2.2.1, p.2.2.2.2.2⟩⟩)
    fun o => (o.table, o.inner.τ, o.inner.salt, o.inner.columns, o.inner.salts, o.inner.paths)

open scoped Circuit.Program in
/-- The inner opening follows the table with no intervening message boundary.
It contains τ, its salt, pairs of field elements, salts and paths. -/
def Frame.innerReply (bits width n : Nat) :=
  let columns := Frame.block n (bits + bits)
  let salts := Frame.loop (Frame.block n 1)
  let paths := Frame.loop (Frame.block n width)
  Frame.fixed n bits ≫ Frame.next
    (Frame.block n 1 ≫ Frame.next (columns ≫ Frame.next (salts ≫ Frame.next paths)))

def Frame.skipInner (bits w : Nat) (m : Message) :=
  (Frame.skipFixed bits m).bind fun t =>
    (Frame.skipBlock 1 t).bind fun u =>
      (Frame.skipBlock (bits+bits) u).bind fun v =>
        (Frame.skipList (Frame.skipBlock 1) v).bind (Frame.skipList (Frame.skipBlock w))

theorem Frame.advances_inner (bits w n : Nat) :
    Frame.Advances (Frame.innerReply bits w n) (Frame.skipInner bits w) :=
  (Frame.advances_fixed n bits).seq ((Frame.advances_block n 1).seq
    ((Frame.advances_block n (bits+bits)).seq
      ((Frame.advances_block n 1).loop.seq (Frame.advances_block n w).loop)))

def Frame.maskedReply (bits width n : Nat) :=
  Circuit.Program.seq (Frame.queries width n) (Frame.next (Frame.innerReply bits width n))

def Format.maskedReply (coin : Codec E) (bits : Nat) (digest : Codec Digest) (w : Nat) :=
  Format.framed (.maskedOpenings (.number coin bits) (.queries digest w) (.paths digest w))
    (Frame.maskedReply bits w)
    (fun n => (Frame.advances_queries w n).seq (Frame.advances_inner bits w n))
    (by
      unfold Format.maskedOpenings
      apply Format.Tracks.map
      have field := Format.width_number coin bits
      have salt : Format.Tracks Format.bits (Frame.skipBlock 1) := by
        rw [Format.bits_eq]
        exact Format.Width.tracks (f := Format.bit) (Format.width_fixed Codec.bit 1)
      exact (Format.tracks_framed _ _ _ _).pair (field.tracks_fixed.pair
        (salt.pair ((field.pair field).tracks.pair
          ((Format.tracks_blocks _ _ _).pair (Format.tracks_blocks _ _ _))))))

theorem Format.maskedReply_eq (coin : Codec E) (bits : Nat) (digest : Codec Digest) (w : Nat) :
    Format.maskedReply coin bits digest w =
      Format.maskedOpenings (.number coin bits) (.queries digest w) (.paths digest w) := by
  erw [Format.maskedReply, Format.framed_eq]

/-- **The masked opening**: its point; level 0's value, batching coin and first message; level 0's lanes; the pair's
sums, then the pair's two coins; level 0's close at the masked queries, its message the lane messages after the
hand-over, the blinded word's claim, the padding's combination, the blinded word's message and the next table's cap;
then Flock's levels from level 1 on. -/
def hiddenOpeningPhase (m : Nat) : Phase (HiddenResponse Digest E E) (HiddenCoins E) :=
  let n := Format.number coin bits
  let k := lanesAt m (levelsAt m - 1)
  .via (.append (.draw ((m - 7) * bits) (.vector n (m - 7))) <| .append (.send n) <| .append (.draw bits n) <|
      .append (.send n.said) <| .append (lanesPhase coin bits (lanesAt m 0)) <| .append (.send (n.wide.pair n.wide)) <|
      .append (.draw (2 * bits) n.wide) <| .append (.draw (2 * bits) n.wide) <|
      .append (closePhase coin bits ((Format.list n.said).pair (n.wide.pair ((Format.list n.wide).pair
        (n.said.pair (.fixedList digest digestBits))))) (hiddenQueries m) (levelAt m 1).cols) <|
      .append (.list (List.range' 1 (levelsAt m - 2)) (foldPhase coin bits digest digestBits m)) <| lastPhase coin bits
      m)
    (fun (_, value, _, first, (_, lanes), (e0, e1), _, _, ((rounds, blinded, padding, after, cap), samples, _, _,
    batch, _),
        folds, (_, head), (tail, finalWord), _) =>
      ⟨value, first, List.ofFn lanes, ⟨e0, e1, blinded, padding⟩, after, ⟨rounds, cap, List.ofFn samples, batch⟩ ::
      folds,
        List.ofFn head ++ tail, finalWord⟩)
    (fun o => let f := o.folds.headD ⟨[], [], [], o.first⟩
      ((), o.value, (), o.first, ((), fun i => o.lanes.getD i.val o.first), (o.handOver.e0, o.handOver.e1), (), (),
        ((f.rounds, o.handOver.blinded, o.handOver.padding, o.after, f.cap), fun i => f.samples.getD i.val (o.value,
        o.first),
          (), (), f.batch, ()),
        o.folds.tail, ((), fun i => o.last.getD i.val o.first), (o.last.drop (k - 1), o.word), (), (), ()))
    (fun (point, _, batch, _, (lane, lanes), _, ρ₀, ρ₁, (_, samples, queries, alpha, _, β), folds, (last, lasts), _,
        lastQueries, lastAlpha, lastβ) =>
      ⟨⟨List.ofFn point, batch, ⟨lane :: List.ofFn lanes, List.ofFn samples, List.ofFn queries, List.ofFn alpha, β⟩ ::
      folds,
        last :: List.ofFn lasts, List.ofFn lastQueries, List.ofFn lastAlpha, lastβ⟩, (ρ₀, ρ₁)⟩)
    (fun ⟨c, ρ₀, ρ₁⟩ => let β := c.batch
      let f := c.folds.headD ⟨[], [], ⟨[], [], β⟩⟩
      (fun i => c.point.getD i.val β, (), β, (),
        (f.rounds.getD 0 ⟨β, β⟩, fun i => f.rounds.getD (i.val + 1) ⟨β, β⟩), (), ρ₀, ρ₁,
        ((), fun i => f.samples.getD i.val ([], β), fun i => f.query.queries.getD i.val β,
          fun i => f.query.alpha.getD i.val β, (), f.query.batch),
        c.folds.tail, (c.rounds.getD 0 ⟨β, β⟩, fun i => c.rounds.getD (i.val + 1) ⟨β, β⟩), (),
        fun i => c.query.queries.getD i.val β, fun i => c.query.alpha.getD i.val β, c.query.batch))
    (reply := fun x => by simp only [List.headD_cons, List.tail_cons, getD_ofFn_append, getD_ofFn, drop_ofFn_append])
    (coins := fun x => by simp only [List.headD_cons, List.tail_cons, getD_ofFn, getD_cons, List.getD_cons_zero])

/-- **The inner argument**: the repeated c, then ε; ρ and σ, then the batching coins; τ's commitment, then β; Y, then
the column coins. -/
def innerPhase : Phase (InnerResponse E Digest) (InnerCoins E) :=
  let n := Format.number coin bits
  .via (.append (.send n) <| .append (.draw bits n) <| .append (.send (n.pair n)) <|
      .append (.draw (10 * bits) (.vector n 10)) <| .append (.send (.fixed digest digestBits)) <| .append (.draw bits
      n) <|
      .append (.send (.fields n bits (Format.width_number coin bits))) <| .draw (innerQueries * bits) (.vector n innerQueries))
    (fun (c, _, (ρ, σ), _, sealed, _, y, _) => ⟨c, ρ, σ, sealed, y⟩)
    (fun r => (r.c, (), (r.ρ, r.σ), (), r.sealed, (), r.y, ()))
    (fun (_, ε, _, batch, _, β, _, columns) => ⟨ε, List.ofFn batch, β, List.ofFn columns⟩)
    (fun c => ((), c.sacrifice, (), fun i => c.batch.getD i.val c.β, (), c.β, (), fun i => c.columns.getD i.val c.β))
    (coins := fun x => by simp only [getD_ofFn])

/-- **A masked repetition**: its pads' root, Flock's front, the masked opening, the inner argument. -/
def maskedRepetitionPhase (S : Constraints) : Phase (MaskedResponse Digest E S) (MaskedCoins E S) :=
  .via (.append (.send (.fixed digest digestBits)) <| .append (frontPhase coin bits S) <|
      .append (hiddenOpeningPhase coin bits digest digestBits S.m) <| innerPhase coin bits digest digestBits)
    (fun (pads, (z, l, rs), opening, inner) => ⟨pads, ⟨z, l, rs, opening⟩, inner⟩)
    (fun r => (r.pads, (r.covered.zerocheck, r.covered.lincheck, r.covered.ringSwitch), r.covered.opening, r.inner))
    (fun (_, (z, l, rs), h, inner) => ⟨⟨z, l, rs, h.opening⟩, h.pair, inner⟩)
    (fun c => ((), (c.plain.zerocheck, c.plain.lincheck, c.plain.ringSwitch), c.opening, c.inner))

/-- **The masked session**: the cap, the link points, both repetitions, then what both owe. -/
def maskedSessionPhase (S : Constraints) : Phase (MaskedSessionResponse Digest E S) (MaskedSessionCoins E S) :=
  .via (twicePhase coin bits digest digestBits S (maskedRepetitionPhase coin bits digest digestBits S)
      (.maskedReply coin bits digest digestBits))
    (fun (root, _, first, second, o₁, o₂) => ⟨root, first, second, (o₁, o₂)⟩)
    (fun r => (r.root, (), r.first, r.second, r.openings.1, r.openings.2))
    (fun (_, points, first, second, _) => ⟨points, first, second⟩) (fun c => ((), c.points, c.first, c.second, (), ()))

end phases

namespace Draws
variable {E : Type} (f : Format E)

/-- Masking changes level zero. The challenge reader above it is shared. -/
def hidden (m : Nat) : Draws (HiddenCoins E) := do
  let point ← next (f.vector (m - 7))
  let batch ← next f
  let rounds ← lanes f (lanesAt m 0)
  let pair ← next f.wide
  let other ← next f.wide
  let samples ← vectorM (sample f (levelAt m 1).cols) 2
  let q ← query f (hiddenQueries m)
  let (fs,last,final) ← levels f m (List.range' 1 (levelsAt m - 2))
  return ⟨⟨List.ofFn point,batch,⟨rounds,List.ofFn samples,q⟩ :: fs,last,final⟩,pair,other⟩

def inner (f : Format E) : Draws (InnerCoins E) := do
  let sacrifice ← next f
  let batch ← next (f.vector 10)
  let β ← next f
  let columns ← next (f.vector innerQueries)
  return ⟨sacrifice,List.ofFn batch,β,List.ofFn columns⟩

def maskedRepetition (S : Constraints) : Draws (MaskedCoins E S) := do
  let z ← zerocheck f S
  let l ← lincheck f S
  let r ← ringSwitch f S
  let h ← hidden f S.m
  return ⟨⟨z,l,r,h.opening⟩,h.pair,← inner f⟩

def maskedSession (S : Constraints) : Draws (MaskedSessionCoins E S) :=
  twice f S (maskedRepetition f S) MaskedSessionCoins.mk

end Draws

namespace Format
variable {E D : Type} (coin : Codec E) (bits : Nat) (dg : Codec D) (db : Nat)
local notation "field" => number coin bits
local notation "cap" => fixedList dg db

/-- The pair of sums ends one frame. The blinded claim, padding,
next polynomial and cap share the following frame. -/
def hidden (m : Nat) : Format (HiddenResponse D E E) Message :=
  let n := field
  let first := n.frame.pair (n.said.frame.pair (n.said.frames (lanesAt m 0 - 1)))
  let hand := (n.wide.pair n.wide).frame
  let close := ((list n.said).pair (n.wide.pair ((list n.wide).pair (n.said.pair cap)))).frame
  let samples := ((n.pair n.said).frames 2).pair n.said.frame
  let rest := levels coin bits dg db m (List.range' 1 (levelsAt m - 2))
  (first.pair (hand.pair (close.pair (samples.pair rest)))).map
    (fun ((v,p,lanes),(e₀,e₁),(rs,b,pad,after,root),(xs,batch),fs,head,tail,word) =>
      ⟨v,p,List.ofFn lanes,⟨e₀,e₁,b,pad⟩,after,⟨rs,root,List.ofFn xs,batch⟩ :: fs,List.ofFn head ++ tail,word⟩)
    (fun o =>
      let f := o.folds.headD ⟨[],[],[],o.first⟩
      let k := lanesAt m (levelsAt m - 1) - 1
      ((o.value,o.first,fun i => o.lanes.getD i.val o.first),(o.handOver.e0,o.handOver.e1),
        (f.rounds,o.handOver.blinded,o.handOver.padding,o.after,f.cap),
        ((fun i => f.samples.getD i.val (o.value,o.first)),f.batch),o.folds.tail,
        (fun i => o.last.getD i.val o.first),o.last.drop k,o.word))

def inner : Format (InnerResponse E D) Message :=
  let n := field
  (n.frame.pair ((n.pair n).frame.pair ((fixed dg db).frame.pair
      (n.fields bits (width_number coin bits)).frame))).map
    (fun (c,(ρ,σ),sealed,y) => ⟨c,ρ,σ,sealed,y⟩) (fun r => (r.c,(r.ρ,r.σ),r.sealed,r.y))

def maskedRepetition (S : Constraints) : Format (MaskedResponse D E S) Message :=
  ((fixed dg db).frame.pair ((front field S).pair
      ((hidden coin bits dg db S.m).pair (inner coin bits dg db)))).map
    (fun (pads,(z,l,r),o,i) => ⟨pads,⟨z,l,r,o⟩,i⟩)
    (fun r => (r.pads,(r.covered.zerocheck,r.covered.lincheck,r.covered.ringSwitch),r.covered.opening,r.inner))

def maskedSession (S : Constraints) : Format (MaskedSessionResponse D E S) Message :=
  (twice cap (maskedRepetition coin bits dg db S) (maskedReply coin bits dg db)).map
    (fun (root,first,second,opens) => ⟨root,first,second,opens⟩)
    (fun r => (r.root,r.first,r.second,r.openings))

end Format

/-! ## The turns, the messages, the draws and the readers -/

def maskedRepetitionTurns (S : Constraints) (bits : Nat) : List Move :=
  (maskedRepetitionPhase .nothing bits .nothing 0 S).turns

/-- **The masked session's turns.** -/
def maskedSessionTurns (S : Constraints) (bits : Nat) : List Move := (maskedSessionPhase .nothing bits .nothing 0
    S).turns

/-- **The masked response, one message a turn.** -/
def maskedSessionMessages (S : Constraints) (r : MaskedSessionResponse Digest E S) : List Message :=
  (maskedSessionPhase coin numberBits digest digestBits S).messages r

/-- **The masked response read back from the messages.** -/
def readMaskedSession (S : Constraints) : Replies (MaskedSessionResponse Digest E S) :=
  (maskedSessionPhase coin numberBits digest digestBits S).reply

/-- **The masked coins, one message a draw.** -/
def maskedSessionDraws {S : Constraints} (c : MaskedSessionCoins E S) : List Message :=
  (maskedSessionPhase coin numberBits .nothing 0 S).draws c

/-- **The masked coins read back from everything drawn.** -/
def readMaskedSessionCoins (S : Constraints) : Draws (MaskedSessionCoins E S) :=
  (maskedSessionPhase coin numberBits .nothing 0 S).coins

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
def decideMaskedSession (s : DecidedStatement D commit)
    (authenticate : CheckPath Digest := opens node leaf saltBits)
    (parts : CheckParts E (constraints s) := plainParts lagrange packing (constraints s)) : Message → List Message → Bool :=
  decideBy (readMaskedSessionCoins coin numberBits (constraints s))
    (readMaskedSession coin numberBits digest digestBits (constraints s)) fun r c =>
      maskedFlock D commit constraints lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low
        s r c authenticate parts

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

/-- The move, in a masked repetition's moves, of the lincheck's last coin: the rank test's points are drawn before it.
-/
def rankMove (S : Constraints) (bits : Nat) : Nat :=
  (zerocheckPhase .nothing bits S).turns.length + (lincheckPhase .nothing bits S).turns.length

/-- The move of the pair's second coin. -/
def pairMove (S : Constraints) (bits : Nat) : Nat :=
  (frontTurns S bits).length + (lanesPhase .nothing bits (lanesAt S.m 0)).turns.length + 7

/-- The move of β. -/
def betaMove (S : Constraints) (bits : Nat) : Nat :=
  (frontTurns S bits).length + (hiddenOpeningPhase .nothing bits .nothing 0 S.m).turns.length + 6

/-- **Whether a masked repetition's prover stops at its move t**, `earlier` the earlier repetitions' coins: at the
outer coins where one is 1, at the lincheck's last coin where the rank test fails, at the pair's second coin where
the pair is dependent, at β where it is zero. Each reads only the coins drawn by move t. -/
def MaskedCoins.stopsAt (sl : MaskSlot) (bits : Nat) (earlier : List (MaskedCoins E S)) (c : MaskedCoins E S)
    (t : Nat) : Bool :=
  (t == 1 && (List.finRange (S.m - 13)).any fun i => decide (c.plain.zerocheck.outer i = 1)) ||
    (t == rankMove S bits && !maskRanked packing pinned S sl (earlier ++ [c])) ||
    (t == pairMove S bits && !independent c.pair) || (t == betaMove S bits && decide (c.inner.β = 0))

/-- **Whether the masked prover stops at move t** of the session: at its repetitions' stops. -/
def MaskedSessionCoins.stopsAt (sl : MaskSlot) (bits : Nat) (c : MaskedSessionCoins E S) (t : Nat) : Bool :=
  (decide (2 ≤ t) && c.first.stopsAt pinned packing sl bits [] (t - 2)) ||
    (decide (2 + (maskedRepetitionTurns S bits).length ≤ t) &&
      c.second.stopsAt pinned packing sl bits [c.first] (t - (2 + (maskedRepetitionTurns S bits).length)))

end stops

/-- **The masked honest prover**: at its k-th turn, at the coins drawn so far, the rest zero, the k-th message of the
masked session's answer, where it has not stopped at a move before. -/
def maskedHonestReply (s : DecidedStatement D commit) (a : Opening D (Blind := Blind)) (tape : MaskedTape E (constraints s)) :
    Nat → List Message → Option Message := fun k xs =>
    let c := completeMaskedCoins coin numberBits (constraints s)
      (split (maskedSessionTurns (constraints s) numberBits) xs.tail).2.flatten
    if k < sentBefore (maskedSessionTurns (constraints s) numberBits) (c.stopsAt pinned packing (slot s) numberBits) then
      (maskedSessionMessages coin numberBits digest digestBits (constraints s)
        (maskedResponse D commit constraints encode slot lagrange skip pinned packing ω padding node leaf tauLeaf saltBits
          point low s a tape c).1)[k]?
    else none

def maskedHonestProver (s : DecidedStatement D commit) (a : Opening D (Blind := Blind)) (tape : MaskedTape E (constraints s)) :
    Strategy :=
  Strategy.turns (maskedHonestReply coin numberBits digest digestBits D commit constraints encode
    slot lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low s a tape)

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
  Codecs coin numberBits digest digestBits → c.Fit →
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
