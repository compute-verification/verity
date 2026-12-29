import constructions.FlockTyped.Values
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

/-- The prover's private input at the constraints: the table, and its random bits (the leaves' salts; masked, the
    pads). -/
structure Witness (S : Constraints) where (table : Table S) (tape : List Bool)

variable {E : Type} [Add E] [Mul E] [OfNat E 0] [OfNat E 1]

/-! ## The phases. Each is one computation, (what the next phase needs, the response), and one pure check of a
    response, (the claim after, the equations that must hold), at any numbers A the coins act on. -/
variable
  (root : {S : Constraints} → List Bool → Table S → Root) (lagrange : E → Fin 64 → E)
  (link : (S : Constraints) → LinkPoints E S → Fin (2 * S.regions.length) → Claim E E S)
  (zerocheck : (S : Constraints) → Table S → ZerocheckCoins E S → Evaluations E E S × ZerocheckResponse E S)
  (lincheck : (S : Constraints) → Table S → Evaluations E E S → LincheckCoins E S → Claim E E S × LincheckResponse E S)
  (ringSwitch : (S : Constraints) → Table S → (Fin S.claims → Claim E E S) → RingSwitchCoins E S →
    Batched E E S × RingSwitchResponse E S)
  (opening : (S : Constraints) → Witness S → Batched E E S → OpeningCoins E → Openings E × OpeningResponse E)
  (checkZerocheck : ∀ {A} [Sent E A] (S : Constraints), ZerocheckResponse A S → ZerocheckCoins E S →
    Evaluations E A S × List (Equation A))
  (checkLincheck : ∀ {A} [Sent E A] (S : Constraints), Evaluations E A S → LincheckResponse A S → LincheckCoins E S →
    Claim E A S × List (Equation A))
  (checkRingSwitch : ∀ {A} [Sent E A] (S : Constraints), (Fin S.claims → Claim E A S) → RingSwitchResponse A S →
    RingSwitchCoins E S → Batched E A S × List (Equation A))
  (checkOpening : ∀ {A} [Sent E A] (S : Constraints), Root → Batched E A S → OpeningResponse A → OpeningCoins E →
    Openings A → List (Equation A) × Bool)

/-! ## One repetition, and the session -/

/-- The claims the ring switch takes, in order: lincheck's, zerocheck's c, the link claims. -/
def gather {A : Type} {S : Constraints} (ab c : Claim E A S) (links : Fin (2 * S.regions.length) → Claim E A S)
    (i : Fin S.claims) : Claim E A S :=
  if h : i.val < 2 then (if i.val = 0 then ab else c)
  else links ⟨i.val - 2, by have := i.isLt; unfold Constraints.claims at this; omega⟩

def repetition (S : Constraints) (w : Witness S) (links : Fin (2 * S.regions.length) → Claim E E S)
    (c : RepetitionCoins E S) : Openings E × RepetitionResponse E S :=
  let (ev, zr) := zerocheck S w.table c.zerocheck
  let (ab, lr) := lincheck S w.table ev c.lincheck
  let (b, sr) := ringSwitch S w.table (gather ab (ev.cClaim lagrange) links) c.ringSwitch
  opening S w b c.opening |> mapResponse (⟨zr, lr, sr, ·⟩)

/-- Its equations, and the check still owed on the openings. -/
def checkRepetition {A : Type} [Sent E A] (S : Constraints) (r : Root) (links : Fin (2 * S.regions.length) → Claim E A S)
    (m : RepetitionResponse A S) (c : RepetitionCoins E S) : (Openings A → List (Equation A) × Bool) × List (Equation A) :=
  let (ev, e₁) := checkZerocheck S m.zerocheck c.zerocheck
  let (ab, e₂) := checkLincheck S ev m.lincheck c.lincheck
  let (b, e₃) := checkRingSwitch S (gather ab (ev.cClaim lagrange) links) m.ringSwitch c.ringSwitch
  (checkOpening S r b m.opening c.opening, e₁ ++ e₂ ++ e₃)
local notation "rep" => repetition lagrange zerocheck lincheck ringSwitch opening
local notation "checkRep" => checkRepetition lagrange checkZerocheck checkLincheck checkRingSwitch checkOpening

/-- The table is sent as its root; the openings of both repetitions come after every coin. -/
def session (s : CircuitStatement D commit) (a : Opening D (Blind := Blind)) (tape : List Bool)
    (c : SessionCoins E (constraints s)) : SessionResponse E (constraints s) :=
  let w : Witness (constraints s) := ⟨encode s a, tape⟩
  let (o₁, first) := rep (constraints s) w (link (constraints s) c.points) c.first
  let (o₂, second) := rep (constraints s) w (link (constraints s) c.points) c.second
  ⟨root w.tape w.table, first, second, (o₁, o₂)⟩

/-- Every equation of both repetitions and of their owed checks, and whether every path verifies. -/
def equations {A : Type} [Sent E A] (S : Constraints) (m : SessionResponse A S) (c : SessionCoins E S) :
    List (Equation A) × Bool :=
  let links := fun i => (link S c.points i).lift
  let (owed₁, e₁) := checkRep S m.root links m.first c.first
  let (owed₂, e₂) := checkRep S m.root links m.second c.second
  (e₁ ++ e₂ ++ (owed₁ m.openings.1).1 ++ (owed₂ m.openings.2).1, (owed₁ m.openings.1).2 && (owed₂ m.openings.2).2)
local notation "sessionOf" => session (root := root) (lagrange := lagrange) (link := link) (zerocheck := zerocheck)
  (lincheck := lincheck) (ringSwitch := ringSwitch) (opening := opening) (D := D) (commit := commit)
  (constraints := constraints) (encode := encode)
local notation "equationsOf" => equations lagrange link checkZerocheck checkLincheck checkRingSwitch checkOpening

/-- **Flock** accepts when every equation holds and every path verifies. -/
def flock [DecidableEq E] (s : CircuitStatement D commit) (m : SessionResponse E (constraints s))
    (c : SessionCoins E (constraints s)) : Bool :=
  let (es, paths) := equationsOf (constraints s) m c
  paths && es.all fun e => decide (e.1 = e.2)

/-- What masked Flock sends: the pads' root before any coin, the masked session, and the inner proof last. -/
structure Masked (E : Type) (S : Constraints) (Inner : Type) where
  (pads : Root)
  (session : SessionResponse E S)
  (inner : Inner)

section Masked
-- P: affine forms in the pads. `read` takes a sent number to its form; `mask` adds the pads, which the tape gives,
-- and commits the padded table; `inner` makes the inner proof against the pads' root and `settle` checks it.
variable {P Inner : Type} [Sent E P] (padsRoot : {S : Constraints} → Witness S → Root)
  (read : (S : Constraints) → SessionResponse E S → SessionResponse P S)
  (mask : (S : Constraints) → Witness S → SessionResponse E S → SessionResponse E S)
  (inner : (S : Constraints) → Witness S → List (Equation P) → Inner)
  (settle : Root → Inner → List (Equation P) → Bool)

/-- **Masked Flock**: the same checks at the forms; the inner proof settles their equations. -/
def maskedFlock (s : CircuitStatement D commit) (m : Masked E (constraints s) Inner) (c : SessionCoins E (constraints s)) :
    Bool :=
  let (es, paths) := equationsOf (constraints s) (read (constraints s) m.session) c
  paths && settle m.pads m.inner es

/-- The masked prover: the same session, masked, and the inner proof. On coins where the mask slot's weights lack
    full rank at the link and round points it refuses. -/
def maskedSession (s : CircuitStatement D commit) (a : Opening D (Blind := Blind)) (tape : List Bool)
    (c : SessionCoins E (constraints s)) : Masked E (constraints s) Inner :=
  let w : Witness (constraints s) := ⟨encode s a, tape⟩
  let m := sessionOf s a tape c |> mask (constraints s) w
  ⟨padsRoot w, m, inner (constraints s) w (equationsOf (constraints s) (read (constraints s) m) c).1⟩

/-- **Simulation**: given the statement and the coins, one simulator gives what masked Flock sends, whatever the
    opening. -/
def Simulation (s : CircuitStatement D commit) {Dist : Type → Type} [Functor Dist] (tape : Dist (List Bool))
    (efficient : (Unit × SessionCoins E (constraints s) → Dist (Masked E (constraints s) Inner)) → Prop)
    (close : Dist (Masked E (constraints s) Inner) → Dist (Masked E (constraints s) Inner) → Prop) : Prop :=
  SHVZK (Statement := Unit) (fun _ a => Relation D eval commit s a) (fun _ a t => (a, t)) id
    (fun wt c _ => maskedSession (root := root) (lagrange := lagrange) (link := link) (zerocheck := zerocheck)
      (lincheck := lincheck) (ringSwitch := ringSwitch) (opening := opening) (checkZerocheck := checkZerocheck)
      (checkLincheck := checkLincheck) (checkRingSwitch := checkRingSwitch) (checkOpening := checkOpening)
      (D := D) (commit := commit) (constraints := constraints) (encode := encode) (padsRoot := padsRoot) (read := read)
      (mask := mask) (inner := inner)
      s wt.1 wt.2 c)
    tape efficient close
end Masked

/-! ## The headlines. Each is per statement s, whose constraints size the coins and the responses, which Core's
    forms take as one type for every statement: so Core's statement there is `Unit`. -/

/-- **Completeness**: for an opening that satisfies the relation, Flock accepts the honest session on all but ε
    of the draws of the prover's tape and the coins. -/
def Completeness [DecidableEq E] (s : CircuitStatement D commit) (draws : List (List Bool × SessionCoins E (constraints s)))
    (ε : Nat) : Prop :=
  Complete (Statement := Unit) (fun _ a => Relation D eval commit s a) (fun _ a (t : List Bool) => (a, t)) id
    (fun wt c _ => flock (lagrange := lagrange) (link := link) (checkZerocheck := checkZerocheck) (checkLincheck := checkLincheck)
      (checkRingSwitch := checkRingSwitch) (checkOpening := checkOpening) (D := D) (commit := commit) (constraints := constraints) s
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
def ZerocheckCorrect : Prop := ∀ S (z : Table S) c, Satisfies S z → let r := zerocheck S z c
  (checkZerocheck S r.2 c).1 = r.1 ∧ Hold (checkZerocheck S r.2 c).2 ∧ r.1.Holds lagrange z

def LincheckCorrect : Prop := ∀ S (z : Table S) ev c, ev.Holds lagrange z → let r := lincheck S z ev c
  (checkLincheck S ev r.2 c).1 = r.1 ∧ Hold (checkLincheck S ev r.2 c).2 ∧ r.1.Holds z

def RingSwitchCorrect (pack : (Fin 128 → Bool) → E) : Prop := ∀ S (z : Table S) cs c, (∀ i, (cs i).Holds z) →
  let r := ringSwitch S z cs c
  (checkRingSwitch S cs r.2 c).1 = r.1 ∧ Hold (checkRingSwitch S cs r.2 c).2 ∧ r.1.Holds pack z

/-- The opening's first component is the openings, which its owed check takes after every coin. -/
def OpeningCorrect (pack : (Fin 128 → Bool) → E) : Prop := ∀ S (w : Witness S) b c, b.Holds pack w.table →
  let r := opening S w b c
  Hold (checkOpening S (root w.tape w.table) b r.2 c r.1).1 ∧ (checkOpening S (root w.tape w.table) b r.2 c r.1).2

def LinkCorrect : Prop := ∀ S (z : Table S) points i, Satisfies S z → (link S points i).Holds z

end Constructions.FlockTyped
