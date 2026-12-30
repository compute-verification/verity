import constructions.FlockTyped.Zerocheck
import constructions.FlockTyped.OpeningProver
import constructions.FlockTyped.RingSwitch
import constructions.FlockTyped.Link
import constructions.Common.Response
import security.Definitions.Argument
import security.Definitions.Finite
import security.Definitions.Protocols.Circuit

/-! Flock's statement, a circuit with commitments to chosen tuples of its wires; its constraints and phases as
    arguments; one repetition and the session as ordinary functions of them; and the headlines. -/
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

-- What the verifier computes from the statement, the prover's table from an opening, and an opening from a table.
-- In the constraints each port's leaf is computed from its wires and its blind, and pinned to the statement's
-- commitment as a public region, so a satisfying table opens every commitment with no collision.
variable (constraints : CircuitStatement D commit → Constraints)
  (encode : (s : CircuitStatement D commit) → Opening D (Blind := Blind) → Table (constraints s))
  (decode : (s : CircuitStatement D commit) → Table (constraints s) → Opening D (Blind := Blind))

def EncodeCorrect : Prop := ∀ s a, Relation D eval commit s a → Satisfies (constraints s) (encode s a)

def DecodeCorrect : Prop := ∀ s z, Satisfies (constraints s) z → Relation D eval commit s (decode s z)

variable {E : Type} [Add E] [Mul E] [OfNat E 0] [OfNat E 1] [Inv E] [Extension E]

/-! ## The phases. Each is one computation, (what the next phase needs, the response), and one pure check of a
    response, (the claim after, the equations that must hold), at any numbers A the coins act on. -/
variable (lagrange : E → Fin 64 → E) (skip : SkipDomain E) (pinned : Fin 7 → E) (packing : Packing E)
  (ω : Nat → E) {Digest : Type} (node : Digest → Digest → Digest) (leaf : List Word → List Bool → Digest) (saltBits : Nat) (low : E → Nat)

/-! ## One repetition, and the session -/

/-- The claims the ring switch takes, in order: lincheck's, zerocheck's c, the link claims. -/
def gather {A : Type} {S : Constraints} (ab c : Claim E A S) (links : Fin (2 * S.regions.length) → Claim E A S)
    (i : Fin S.claims) : Claim E A S :=
  if h : i.val < 2 then (if i.val = 0 then ab else c)
  else links ⟨i.val - 2, by have := i.isLt; unfold Constraints.claims at this; omega⟩

def repetition [Inhabited Digest] (S : Constraints) (w : Witness S) (links : Fin (2 * S.regions.length) → Claim E E S)
    (c : RepetitionCoins E S) : Openings Digest × RepetitionResponse Digest E E S :=
  let (ev, zr) := zerocheck lagrange skip pinned S w.table c.zerocheck
  let (ab, lr) := lincheck lagrange S w.table ev c.lincheck
  let (b, sr) := ringSwitch packing S w.table (gather ab (ev.cClaim lagrange) links) c.ringSwitch
  opening ω node leaf low saltBits packing.pack packing.bit S w b c.opening |> mapResponse (⟨zr, lr, sr, ·⟩)

/-- Its equations, its product, and the check still owed on the openings. -/
def checkRepetition [DecidableEq Digest] {A : Type} [Sent E A] (S : Constraints) (r : List Digest) (links : Fin (2 * S.regions.length) → Claim E A S)
    (m : RepetitionResponse Digest E A S) (c : RepetitionCoins E S) :
    (Openings Digest → List (Equation A) × Bool) × List (Equation A) × Product A :=
  let (ev, p) := checkZerocheck skip pinned S m.zerocheck c.zerocheck
  let (ab, e₂) := checkLincheck lagrange S ev m.lincheck c.lincheck
  let (b, e₃) := checkRingSwitch packing S (gather ab (ev.cClaim lagrange) links) m.ringSwitch c.ringSwitch
  (checkOpening ω packing.pack low node leaf saltBits S r b m.opening c.opening, e₂ ++ e₃, p)
local notation "rep" => repetition lagrange skip pinned packing ω node leaf saltBits low
local notation "checkRep" => checkRepetition lagrange skip pinned packing ω node leaf saltBits low

/-- The table is sent as its cap; the openings of both repetitions come after every coin, each repetition's levels
    above level 0 salted from its own part of the tape. -/
def session [Inhabited Digest] (s : CircuitStatement D commit) (a : Opening D (Blind := Blind)) (tape : List Bool)
    (c : SessionCoins E (constraints s)) : SessionResponse Digest E E (constraints s) :=
  let w : Witness (constraints s) := ⟨encode s a, tape⟩
  let (o₁, first) := rep (constraints s) (w.repetition saltBits 0) (link (constraints s) c.points) c.first
  let (o₂, second) := rep (constraints s) (w.repetition saltBits 1) (link (constraints s) c.points) c.second
  ⟨commitment ω node leaf saltBits packing.pack packing.bit _ w, first, second, (o₁, o₂)⟩

/-- Every equation of both repetitions and of their owed checks, both repetitions' products, and whether every path
    verifies. -/
def equations [DecidableEq Digest] {A : Type} [Sent E A] (S : Constraints) (m : SessionResponse Digest E A S) (c : SessionCoins E S) :
    List (Equation A) × List (Product A) × Bool :=
  let links := fun i => (link S c.points i).lift
  let (owed₁, e₁, p₁) := checkRep S m.root links m.first c.first
  let (owed₂, e₂, p₂) := checkRep S m.root links m.second c.second
  (e₁ ++ e₂ ++ (owed₁ m.openings.1).1 ++ (owed₂ m.openings.2).1, [p₁, p₂],
    (owed₁ m.openings.1).2 && (owed₂ m.openings.2).2)
local notation "sessionOf" => session (lagrange := lagrange) (skip := skip) (pinned := pinned)
  (packing := packing) (ω := ω) (node := node) (leaf := leaf) (saltBits := saltBits) (low := low)
  (D := D) (commit := commit) (constraints := constraints) (encode := encode)
local notation "equationsOf" => equations lagrange skip pinned packing ω node leaf saltBits low

/-- **Flock** accepts when every equation and every product holds and every path verifies. -/
def flock [DecidableEq E] [DecidableEq Digest] (s : CircuitStatement D commit) (m : SessionResponse Digest E E (constraints s))
    (c : SessionCoins E (constraints s)) : Bool :=
  let (es, ps, paths) := equationsOf (constraints s) m c
  paths && es.all (fun e => decide (e.1 = e.2)) && ps.all fun p => decide (p.claim = p.a * p.b)

/-- What masked Flock sends: the pads' root before any coin, the masked session, and the inner proof last. -/
structure Masked (Digest E : Type) (S : Constraints) (Inner : Type) where
  (pads : Digest)
  (session : SessionResponse Digest E E S)
  (inner : Inner)

section Masked
-- P: affine forms in the pads. `read` takes a sent number to its form; `mask` adds the pads, which the tape gives,
-- and commits the padded table; `inner` makes the inner proof against the pads' root and `settle` checks it.
variable {P Inner : Type} [Sent E P] (padsRoot : {S : Constraints} → Witness S → Digest)
  (read : (S : Constraints) → SessionResponse Digest E E S → SessionResponse Digest E P S)
  (mask : (S : Constraints) → Witness S → SessionResponse Digest E E S → SessionResponse Digest E E S)
  (inner : (S : Constraints) → Witness S → List (Equation P) → List (Product P) → Inner)
  (settle : Digest → Inner → List (Equation P) → List (Product P) → Bool)

/-- **Masked Flock**: the same checks at the forms; the inner proof settles their equations and products. -/
def maskedFlock [DecidableEq Digest] (s : CircuitStatement D commit) (m : Masked Digest E (constraints s) Inner) (c : SessionCoins E (constraints s)) :
    Bool :=
  let (es, ps, paths) := equationsOf (constraints s) (read (constraints s) m.session) c
  paths && settle m.pads m.inner es ps

/-- The masked prover: the same session, masked, and the inner proof. On coins where the mask slot's weights lack
    full rank at the link and round points it refuses. -/
def maskedSession [Inhabited Digest] [DecidableEq Digest] (s : CircuitStatement D commit) (a : Opening D (Blind := Blind)) (tape : List Bool)
    (c : SessionCoins E (constraints s)) : Masked Digest E (constraints s) Inner :=
  let w : Witness (constraints s) := ⟨encode s a, tape⟩
  let m := sessionOf s a tape c |> mask (constraints s) w
  let (es, ps, _) := equationsOf (constraints s) (read (constraints s) m) c
  ⟨padsRoot w, m, inner (constraints s) w es ps⟩

/-- **Simulation**: given the statement and the coins, one simulator gives what masked Flock sends, whatever the
    opening. -/
def Simulation [Inhabited Digest] [DecidableEq Digest] (s : CircuitStatement D commit) {Dist : Type → Type} [Functor Dist] (tape : Dist (List Bool))
    (efficient : (Unit × SessionCoins E (constraints s) → Dist (Masked Digest E (constraints s) Inner)) → Prop)
    (close : Dist (Masked Digest E (constraints s) Inner) → Dist (Masked Digest E (constraints s) Inner) → Prop) : Prop :=
  SHVZK (Statement := Unit) (fun _ a => Relation D eval commit s a) (fun _ a t => (a, t)) id
    (fun wt c _ => maskedSession (lagrange := lagrange) (skip := skip) (pinned := pinned)
      (packing := packing) (ω := ω) (node := node) (leaf := leaf) (saltBits := saltBits) (low := low)
      (D := D) (commit := commit) (constraints := constraints) (encode := encode) (padsRoot := padsRoot) (read := read)
      (mask := mask) (inner := inner)
      s wt.1 wt.2 c)
    tape efficient close
end Masked

/-! ## The headlines. Each is per statement s, whose constraints size the coins and the responses, which Core's
    forms take as one type for every statement: so Core's statement there is `Unit`. -/

/-- **Completeness**: for an opening that satisfies the relation, Flock accepts the honest session on all but ε
    of the draws of the prover's tape and the coins. -/
def Completeness [DecidableEq E] [DecidableEq Digest] [Inhabited Digest] (s : CircuitStatement D commit) (draws : List (List Bool × SessionCoins E (constraints s)))
    (ε : Nat) : Prop :=
  Complete (Statement := Unit) (fun _ a => Relation D eval commit s a) (fun _ a (t : List Bool) => (a, t)) id
    (fun wt c _ => flock (lagrange := lagrange) (skip := skip) (pinned := pinned) (packing := packing)
      (ω := ω) (node := node) (leaf := leaf) (saltBits := saltBits) (low := low) (D := D) (commit := commit) (constraints := constraints) s
      (sessionOf s wt.1 wt.2 c) c)
    (fun _ accepted => accepted = true) (fun _ _ E => hits draws E ≤ ε)

/-- Each phase's error, a count over its own draws: the link points', or one repetition's coins. -/
structure Errors where (link zerocheck lincheck ringSwitch opening : Nat)

/-- **The error's shape**, over L link points, R coins of one repetition and K seeds: the link's, plus one
    repetition's (its four phases') times the other's, each scaled to the product of draws, plus the commitment's
    break and the extractor's failures. -/
def Errors.bound (e : Errors) (L R K broken lost : Nat) : Nat :=
  (e.link * R ^ 2 + (e.zerocheck + e.lincheck + e.ringSwitch + e.opening) ^ 2 * L) * K + broken + lost

/-- **Knowledge soundness** on the protocol `run`, the run of any prover against it on the verifier's coins:
    the draws on which it is accepted and the extractor finds no opening of the statement are within
    `Errors.bound`. -/
def KnowledgeSoundness (s : CircuitStatement D commit) {Prover Transcript Seed : Type}
    (run : Prover → SessionCoins E (constraints s) → Transcript) (accepted : Transcript → Prop)
    (points : List (LinkPoints E (constraints s))) (coins : List (RepetitionCoins E (constraints s))) (seeds : List Seed)
    (efficient : (Unit → Seed → Extractor (SessionCoins E (constraints s)) Transcript (Opening D (Blind := Blind))) → Prop)
    (e : Errors) (broken lost : Prover → Nat) : Prop :=
  let draws := (Transfer.pairs (Transfer.pairs points (Transfer.pairs coins coins)) seeds).map
    fun ((p, r₁, r₂), k) => ((⟨p, r₁, r₂⟩ : SessionCoins E (constraints s)), k)
  KnowledgeSound (Statement := Unit) (fun _ a => Relation D eval commit s a) id (fun P c _ => run P c)
    (fun _ t => accepted t) efficient
    (fun P _ E => hits draws E ≤ e.bound points.length coins.length seeds.length (broken P) (lost P))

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
    have the schedule's lengths, and a tape that holds the salts, the honest repetition's equations and product hold,
    and so does its owed check on its openings at the table's cap. -/
def RepetitionCorrect [DecidableEq Digest] [Inhabited Digest] : Prop := ∀ S (w : Witness S) (points : LinkPoints E S) (c : RepetitionCoins E S),
  Satisfies S w.table → 22 ≤ S.m → S.m ≤ 35 → (∀ i, c.zerocheck.outer i ≠ 1) → c.opening.Fit S →
  w.Salted saltBits →
  let r := rep S w (link S points) c
  let chk := checkRep S (commitment ω node leaf saltBits packing.pack packing.bit S w) (fun i => (link S points i).lift)
    r.2 c
  Hold chk.2.1 ∧ chk.2.2.Holds ∧ Hold (chk.1 r.1).1 ∧ (chk.1 r.1).2 = true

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

end Constructions.FlockTyped
