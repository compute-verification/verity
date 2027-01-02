module

public import constructions.FlockTyped.Extractor
public import constructions.Common.Response
public import security.Definitions.Argument
public import security.Definitions.Finite
public import security.Definitions.Protocols.Circuit

/-! Flock's statement, a circuit with commitments to chosen tuples of its wires; its constraints and phases as
    arguments; one repetition and the session as ordinary functions of them; and the headlines. -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Verity.Security Common

/-! ## The statement, and the constraints Flock proves of it -/

variable {Op : Nat → Type} {Blind : Type} {width : Nat} (D : CircuitDescription Op)
  (eval : ∀ {n}, Op n → Bits n → Bool) (commit : Commitment Blind width)

/-- An opening of a circuit statement: one assignment of the wires, and the blinds of the commitments. -/
abbrev Opening := D.Trace × (Nat → Blind)

/-- **The relation**: every claimed gate follows its wires in the trace, and every commitment opens to the
    trace's values at its port. -/
def Relation (s : CircuitStatement D commit) (a : Opening D (Blind := Blind)) : Prop := s.Holds eval ⟨a.1, fun i => a.2 i⟩

/-- Core's statement with a decision of which gates it claims, which the rows branch on. -/
structure DecidedStatement {Op : Nat → Type} {Blind : Type} {width : Nat} (D : CircuitDescription Op)
    (commit : Commitment Blind width) extends CircuitStatement D commit where
  decides : DecidablePred inside

-- What the verifier computes from the statement, the prover's table from an opening, and an opening from a table.
-- In the constraints each port's leaf is computed from its wires and its blind, and pinned to the statement's
-- commitment as a public region, so a satisfying table opens every commitment with no collision.
variable (constraints : DecidedStatement D commit → Constraints)
  (encode : (s : DecidedStatement D commit) → Opening D (Blind := Blind) → Table (constraints s))
  (decode : (s : DecidedStatement D commit) → Table (constraints s) → Opening D (Blind := Blind))

def EncodeCorrect : Prop := ∀ s a, Relation D eval commit s.toCircuitStatement a → Satisfies (constraints s) (encode s a)

def DecodeCorrect : Prop := ∀ s z, Satisfies (constraints s) z → Relation D eval commit s.toCircuitStatement (decode s z)

/-- The opening challenges in both repetitions have the public lengths. -/
def SessionCoins.Fit {E : Type} {S : Constraints} (c : SessionCoins E S) : Prop := c.first.opening.Fit S ∧ c.second.opening.Fit S

variable {E : Type} [Add E] [Mul E] [OfNat E 0] [OfNat E 1] [Inv E] [Extension E]

/-! ## The phases. Each is one computation, (what the next phase needs, the response), and one pure check of a
    response, (the claim after, the equations that must hold), at any numbers A the coins act on. -/
variable (lagrange : E → Fin 64 → E) (skip : SkipDomain E) (pinned : Fin 7 → E) (packing : Packing E)
  (ω : Nat → E) {Digest : Type} (node : Digest → Digest → Digest) (leaf : List Word → List Bool → Digest) (saltBits : Nat) (low : E → Nat)

/-! ## One repetition, and the session -/

/-- What a repetition's check computes at a cost, and how: the circuit's folded row, the ring switch's basis in some
    form, and the sums the opening reads of the basis. -/
structure CheckParts (E : Type) (S : Constraints) where
  (fold : RowFold E S)
  (form : BasisForm E S)
  (sums : form.Basis → BasisSums E)

def sessionDecision {F : Type} [DecidableEq F] (first second : Bool) (es : List (Equation F)) :=
  first && second && es.all fun e => decide (e.1 = e.2)

/-- Each by its definition: `foldedRow`, and the basis as its table. -/
abbrev plainParts (S : Constraints) : CheckParts E S :=
  ⟨foldedRow lagrange S, basisTable packing S, fun basis => (⟨0, basis⟩ : Batched E E S).sums⟩

def repetition [Inhabited Digest] (S : Constraints) (w : Witness S) (links : Fin (2 * S.regions.length) → Claim E E S)
    (c : RepetitionCoins E S)
    (state : Memo E × Committed Digest := (prepareOpening ω node leaf saltBits packing.pack packing.bit S w).1) :
    Openings Digest × RepetitionResponse Digest E E S :=
  let ((b, _), zr, lr, sr) := honestFront lagrange skip pinned packing S w.table links c
  opening ω node leaf low saltBits packing.pack packing.bit S w b c.opening (schedule S.m) state |> mapResponse (⟨zr, lr, sr, ·⟩)

/-- **Its check**, against the table's cap r: the front's, then the opening's on the batched claim it leaves. It returns
    the equations, the product, and whether every length is the schedule's and every path verifies. `parts` says how the
    costly parts are computed. -/
def checkRepetition [DecidableEq Digest] {A : Type} [Sent E A] (S : Constraints) (r : List Digest) (links : Fin (2 * S.regions.length) → Claim E A S)
    (m : RepetitionResponse Digest E A S) (c : RepetitionCoins E S) (o : Openings Digest)
    (parts : CheckParts E S := plainParts lagrange packing S) : List (Equation A) × Product A × Bool :=
  let (b, es, p) := checkFront lagrange skip pinned packing S links m.zerocheck m.lincheck m.ringSwitch c parts.fold parts.form
  let (opens, paths) := checkOpeningOn ω packing.pack low node leaf saltBits S r b.total (parts.sums b.basis) m.opening
    c.opening o
  (es ++ opens, p, paths)

theorem checkRepetition_eq [DecidableEq Digest] {A : Type} [Sent E A] (S : Constraints) (r : List Digest)
    (links : Fin (2 * S.regions.length) → Claim E A S) (m : RepetitionResponse Digest E A S) (c : RepetitionCoins E S)
    (o : Openings Digest) : checkRepetition lagrange skip pinned packing ω node leaf saltBits low S r links m c o =
      let f := front lagrange skip pinned packing S links m c
      let v := checkOpening ω packing.pack low node leaf saltBits S r f.1 m.opening c.opening o
      (f.2.1 ++ v.1, f.2.2, v.2) := rfl

local notation "rep" => repetition lagrange skip pinned packing ω node leaf saltBits low
local notation "checkRep" => checkRepetition lagrange skip pinned packing ω node leaf saltBits low

/-- The table is sent as its cap; the openings of both repetitions come after every coin, each repetition's levels
    above level 0 salted from its own part of the tape. -/
def session [Inhabited Digest] (s : DecidedStatement D commit) (a : Opening D (Blind := Blind)) (tape : List Bool)
    (c : SessionCoins E (constraints s)) : SessionResponse Digest E E (constraints s) :=
  let table := memo (2 ^ (constraints s).m) (bit (encode s a))
  let w : Witness (constraints s) := ⟨table.fin2, tape⟩
  let (state, cap) := prepareOpening ω node leaf saltBits packing.pack packing.bit _ w
  let round := fun r c' => repetition lagrange skip pinned packing ω node leaf saltBits low
    (constraints s) (w.repetition saltBits r) (link (constraints s) c.points) c' state
  let (o₁, first) := round 0 c.first
  let (o₂, second) := round 1 c.second
  ⟨cap, first, second, (o₁, o₂)⟩

/-- Sharing the first tree gives exactly the session of two independent
applications of the same repetition to their own tapes. -/
theorem session_eq [Inhabited Digest] (s : DecidedStatement D commit) (a : Opening D (Blind := Blind)) (tape : List Bool)
    (c : SessionCoins E (constraints s)) :
    session D commit constraints encode lagrange skip pinned packing ω node leaf saltBits low s a tape c =
      let w : Witness (constraints s) := ⟨encode s a, tape⟩
      let (o₁, first) := rep (constraints s) (w.repetition saltBits 0) (link (constraints s) c.points) c.first
      let (o₂, second) := rep (constraints s) (w.repetition saltBits 1) (link (constraints s) c.points) c.second
      ⟨commitment ω node leaf saltBits packing.pack packing.bit _ w, first, second, (o₁, o₂)⟩ := by
  unfold session
  dsimp only
  rw [memo_bit]
  simp only [commitment, prepareOpening_repetition]

/-- Every equation of both repetitions, both products, and whether every path verifies. The equations' order carries no
    meaning: every one must hold. -/
def equations [DecidableEq Digest] {A : Type} [Sent E A] (S : Constraints) (m : SessionResponse Digest E A S) (c : SessionCoins E S)
    (parts : CheckParts E S := plainParts lagrange packing S) : List (Equation A) × List (Product A) × Bool :=
  let links := fun i => (link S c.points i).lift
  let check := fun r c o => checkRepetition lagrange skip pinned packing ω node leaf saltBits low S m.root links r c o parts
  let (e₁, p₁, paths₁) := check m.first c.first m.openings.1
  let (e₂, p₂, paths₂) := check m.second c.second m.openings.2
  (e₁ ++ e₂, [p₁, p₂], paths₁ && paths₂)
local notation "sessionOf" => session (lagrange := lagrange) (skip := skip) (pinned := pinned)
  (packing := packing) (ω := ω) (node := node) (leaf := leaf) (saltBits := saltBits) (low := low)
  (D := D) (commit := commit) (constraints := constraints) (encode := encode)
local notation "equationsOf" => equations lagrange skip pinned packing ω node leaf saltBits low

/-- **Flock** accepts when every equation and every product holds and every path verifies. -/
def flock [DecidableEq E] [DecidableEq Digest] (s : DecidedStatement D commit) (m : SessionResponse Digest E E (constraints s))
    (c : SessionCoins E (constraints s)) : Bool :=
  let (es, ps, paths) := equationsOf (constraints s) m c
  paths && es.all (fun e => decide (e.1 = e.2)) && ps.all fun p => decide (p.claim = p.a * p.b)

/-! ## The headlines. Each is per statement s, whose constraints size the coins and the responses, which Core's
    forms take as one type for every statement: so Core's statement there is `Unit`. -/

/-- **Completeness**: for an opening that satisfies the relation, Flock accepts the honest session on all but ε
    of the draws of the prover's tape and the coins. -/
def Completeness [DecidableEq E] [DecidableEq Digest] [Inhabited Digest] (s : DecidedStatement D commit) (draws : List (List Bool × SessionCoins E (constraints s)))
    (ε : Nat) : Prop :=
  Complete (Statement := Unit) (fun _ a => Relation D eval commit s.toCircuitStatement a) (fun _ a (t : List Bool) => (a, t)) id
    (fun wt c _ => flock (lagrange := lagrange) (skip := skip) (pinned := pinned) (packing := packing)
      (ω := ω) (node := node) (leaf := leaf) (saltBits := saltBits) (low := low) (D := D) (commit := commit) (constraints := constraints) s
      (sessionOf s wt.1 wt.2 c) c)
    (fun _ accepted => accepted = true) (fun _ _ E => hits draws E ≤ ε)

/-- Each phase's error, a count over its own draws: the link points', or one repetition's coins. -/
structure Errors where (link zerocheck lincheck ringSwitch opening : Nat)

/-- **The error's shape** over L link points, R coins of one repetition, K seeds and lists of at most `list` tables:
    the link's at each listed table times both repetitions' coins, plus one repetition's error (its front's at each
    listed table, plus its opening's) times the other's at each link point, all times the seeds. -/
def Errors.bound (e : Errors) (L R K list : Nat) : Nat :=
  (list * e.link * R ^ 2 + (list * (e.zerocheck + e.lincheck + e.ringSwitch) + e.opening) ^ 2 * L) * K

/-- The draws: link points, both repetitions' coins, and the extractor's seed, a list of coins for its reruns. -/
def seededDraws {S : Constraints} (points : List (LinkPoints E S)) (coins : List (RepetitionCoins E S))
    (seeds : List (List (SessionCoins E S))) : List (SessionCoins E S × List (SessionCoins E S)) :=
  (Transfer.pairs (Transfer.pairs points (Transfer.pairs coins coins)) seeds).map
    fun ((p, r₁, r₂), k) => (⟨p, r₁, r₂⟩, k)

/-- **Knowledge soundness** on `run`, any prover's response as a function of the coins (none where it stops), against
    the extractor `extractor`: for every choice of the words above level 0, each a function of `before w l`, the
    coins drawn before repetition w's level-l cap is sent, the draws on which Flock accepts and the extractor finds
    no opening of the statement number at most `Errors.bound`, plus the draws on which the run is broken, unbound at
    those words, or lost. -/
def KnowledgeSoundness [DecidableEq E] [DecidableEq Digest] (s : DecidedStatement D commit) {Prover X : Type}
    (run : Prover → SessionCoins E (constraints s) → Option (SessionResponse Digest E E (constraints s)))
    (before : Fin 2 → Nat → SessionCoins E (constraints s) → X)
    (points : List (LinkPoints E (constraints s))) (coins : List (RepetitionCoins E (constraints s)))
    (seeds : List (List (SessionCoins E (constraints s))))
    (efficient : (Unit → List (SessionCoins E (constraints s)) → Extractor (SessionCoins E (constraints s))
      (RunTranscript (E := E) (Digest := Digest) (constraints s)) (Opening D (Blind := Blind))) → Prop)
    (e : Errors) (list : Nat) : Prop :=
  let S := constraints s
  let draws := seededDraws points coins seeds
  let fresh := fun (P : Prover) (c : SessionCoins E S) => ((c, run P c) : RunTranscript (E := E) (Digest := Digest) S)
  KnowledgeSound (Statement := Unit) (Prover := Prover) (fun _ a => Relation D eval commit s.toCircuitStatement a) id
    (fun P c _ => fresh P c)
    (fun _ t => t.2.any fun m => flock (lagrange := lagrange) (skip := skip) (pinned := pinned) (packing := packing)
      (ω := ω) (node := node) (leaf := leaf) (saltBits := saltBits) (low := low) (D := D) (commit := commit)
      (constraints := constraints) s m t.1) efficient
    (fun P _ event => ∀ words : Fin 2 → Nat → X → Nat → List Word,
      hits draws event ≤ e.bound points.length coins.length seeds.length list +
      hits draws (fun d => Broken lagrange skip pinned packing ω node leaf saltBits low S (d.2.map (fresh P))
        (fresh P d.1)) +
      hits draws (fun d => Unbound lagrange skip pinned packing ω node leaf saltBits low S
        (fun w l => words w l (before w l d.1)) (fresh P d.1)) +
      hits draws (fun d => Lost lagrange skip pinned packing ω node leaf saltBits low S (d.2.map (fresh P))
        (fresh P d.1)))

/-! ## Each phase's law, in the form of `noisyMatmul_correct`: the check of the computation's own response
    returns its first component, with equations that hold; and a true claim in gives a true claim out. -/
/-- The rounds divide by 1 + x at each coordinate x of the outer point, so the zerocheck's law holds on the verifier's
    coins whose drawn outer coordinates are not 1; the seven fixed ones never are. -/
def ZerocheckCorrect : Prop := ∀ S (z : Table S) (c : ZerocheckCoins E S), Satisfies S z → (∀ i, c.outer i ≠ 1) →
  let r := zerocheck lagrange skip pinned S z c
  (checkZerocheck skip pinned S r.2 c).1 = r.1 ∧ (checkZerocheck skip pinned S r.2 c).2.Holds ∧ r.1.Holds lagrange z

/-- The batch reads the pin, so the lincheck's law takes the table's constraints too. -/
def LincheckCorrect : Prop := ∀ S (z : Table S) ev c, Satisfies S z → ev.Holds lagrange z →
  let r := lincheck lagrange S z ev c
  (checkLincheck lagrange S ev r.2 c).1 = r.1 ∧ Hold (checkLincheck lagrange S ev r.2 c).2 ∧ r.1.Holds z

def RingSwitchCorrect : Prop := ∀ S (z : Table S) cs c, (∀ i, (cs i).Holds z) →
  let r := ringSwitch packing S z cs c
  (checkRingSwitch packing S cs r.2 c).1 = r.1 ∧
    Hold (checkRingSwitch packing S cs r.2 c).2 ∧ r.1.Holds packing.pack z

/-- The link points' coordinates are in E: the law is over E, which no other argument names. -/
def LinkCorrect : Prop := ∀ S (z : Table S) (points : LinkPoints E S) i, Satisfies S z → (link S points i).Holds z

/-! ## The composed laws: the honest responses pass their checks -/

/-- **A repetition's law**: on a satisfying table, coins whose drawn outer coordinates are not 1 and whose opening's
    have the schedule's lengths, and a tape that holds the salts, the check of the honest repetition at the table's cap
    gives equations and a product that hold and a true bit. -/
def RepetitionCorrect [DecidableEq Digest] [Inhabited Digest] : Prop := ∀ S (w : Witness S) (points : LinkPoints E S) (c : RepetitionCoins E S),
  Satisfies S w.table → 22 ≤ S.m → S.m ≤ 35 → (∀ i, c.zerocheck.outer i ≠ 1) → c.opening.Fit S →
  w.Salted saltBits →
  let r := rep S w (link S points) c
  let chk := checkRep S (commitment ω node leaf saltBits packing.pack packing.bit S w) (fun i => (link S points i).lift)
    r.2 c r.1
  Hold chk.1 ∧ chk.2.1.Holds ∧ chk.2.2 = true

/-- **The session's law**: where the encoded table satisfies the constraints, both repetitions' coins are as
    `RepetitionCorrect` asks and the tape holds both repetitions' salts, Flock accepts the honest session. -/
def SessionCorrect [DecidableEq E] [DecidableEq Digest] [Inhabited Digest] : Prop := ∀ s a tape (c : SessionCoins E (constraints s)),
  Satisfies (constraints s) (encode s a) → 22 ≤ (constraints s).m → (constraints s).m ≤ 35 →
  (∀ i, c.first.zerocheck.outer i ≠ 1) → (∀ i, c.second.zerocheck.outer i ≠ 1) →
  c.first.opening.Fit (constraints s) → c.second.opening.Fit (constraints s) →
  (∀ r < 2, ((⟨encode s a, tape⟩ : Witness (constraints s)).repetition saltBits r).Salted saltBits) →
  flock (lagrange := lagrange) (skip := skip) (pinned := pinned) (packing := packing) (ω := ω) (node := node)
    (leaf := leaf) (saltBits := saltBits) (low := low) (D := D) (commit := commit) (constraints := constraints) s
    (sessionOf s a tape c) c = true

/-- Once a repetition is correct on its own tape, two repetitions against
the same cap are correct. No algebraic laws or hash assumptions enter here. -/
theorem session_of_repetition [DecidableEq E] [DecidableEq Digest] [Inhabited Digest]
    (correct : RepetitionCorrect lagrange skip pinned packing ω node leaf saltBits low) :
    SessionCorrect D commit constraints encode lagrange skip pinned packing ω node leaf saltBits low := by
  intro s a tape c hz h1 h2 ho₁ ho₂ hf₁ hf₂ hs
  have R₁ := correct (constraints s)
    ((⟨encode s a, tape⟩ : Witness _).repetition saltBits 0) c.points c.first hz h1 h2 ho₁ hf₁ (hs 0 (by decide))
  have R₂ := correct (constraints s)
    ((⟨encode s a, tape⟩ : Witness _).repetition saltBits 1) c.points c.second hz h1 h2 ho₂ hf₂ (hs 1 (by decide))
  have same (w : Witness (constraints s)) (r : Nat) :
      commitment ω node leaf saltBits packing.pack packing.bit _ (w.repetition saltBits r) =
      commitment ω node leaf saltBits packing.pack packing.bit _ w := by
    simp only [commitment, prepareOpening_repetition]
  rw [same] at R₁ R₂
  obtain ⟨a₁, b₁, d₁⟩ := R₁
  obtain ⟨a₂, b₂, d₂⟩ := R₂
  simp only [flock, equations, session_eq]
  simp only [Bool.and_eq_true, List.all_eq_true, decide_eq_true_eq, List.mem_append, List.mem_cons, List.mem_nil_iff,
    or_false]
  refine ⟨⟨⟨d₁, d₂⟩, fun e he => ?_⟩, fun p hp => ?_⟩
  · exact he.elim (a₁ e) (a₂ e)
  · rcases hp with rfl | rfl
    · exact b₁
    · exact b₂

end Constructions.FlockTyped
