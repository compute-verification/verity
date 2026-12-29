import constructions.FlockTyped.Values
import constructions.Common.Response
import security.Definitions.Argument
import security.Definitions.Finite

/-! Flock's phases as arguments, one repetition and the session as ordinary functions of them, and the headlines. -/
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Verity.Security Common

/-- The prover's private input: the table, and its random bits (the leaves' salts; masked, the pads). -/
structure Witness (S : Statement) where (table : Table S) (tape : List Bool)

variable {E : Type} [Add E] [Mul E] [OfNat E 0] [OfNat E 1]

/-! ## The phases. Each is one computation, (what the next phase needs, the response), and one pure check of a
    response, (the claim after, the equations that must hold), at any numbers A the coins act on. -/
variable
  (root : {S : Statement} → List Bool → Table S → Root) (lagrange : E → Fin 64 → E)
  (link : (S : Statement) → LinkPoints E S → Fin (2 * S.regions.length) → Claim E E S)
  (zerocheck : (S : Statement) → Table S → ZerocheckCoins E S → Evaluations E E S × ZerocheckResponse E S)
  (lincheck : (S : Statement) → Table S → Evaluations E E S → LincheckCoins E S → Claim E E S × LincheckResponse E S)
  (ringSwitch : (S : Statement) → Table S → (Fin S.claims → Claim E E S) → RingSwitchCoins E S →
    Batched E E S × RingSwitchResponse E S)
  (opening : (S : Statement) → Witness S → Batched E E S → OpeningCoins E → Openings E × OpeningResponse E)
  (checkZerocheck : ∀ {A} [Sent E A] (S : Statement), ZerocheckResponse A S → ZerocheckCoins E S →
    Evaluations E A S × List (Equation A))
  (checkLincheck : ∀ {A} [Sent E A] (S : Statement), Evaluations E A S → LincheckResponse A S → LincheckCoins E S →
    Claim E A S × List (Equation A))
  (checkRingSwitch : ∀ {A} [Sent E A] (S : Statement), (Fin S.claims → Claim E A S) → RingSwitchResponse A S →
    RingSwitchCoins E S → Batched E A S × List (Equation A))
  (checkOpening : ∀ {A} [Sent E A] (S : Statement), Root → Batched E A S → OpeningResponse A → OpeningCoins E →
    Openings A → List (Equation A) × Bool)

/-! ## One repetition, and the session -/

/-- The claims the ring switch takes, in order: lincheck's, zerocheck's c, the link claims. -/
def gather {A : Type} {S : Statement} (ab c : Claim E A S) (links : Fin (2 * S.regions.length) → Claim E A S)
    (i : Fin S.claims) : Claim E A S :=
  if h : i.val < 2 then (if i.val = 0 then ab else c)
  else links ⟨i.val - 2, by have := i.isLt; unfold Statement.claims at this; omega⟩

def repetition (S : Statement) (w : Witness S) (links : Fin (2 * S.regions.length) → Claim E E S)
    (c : RepetitionCoins E S) : Openings E × RepetitionResponse E S :=
  let (ev, zr) := zerocheck S w.table c.zerocheck
  let (ab, lr) := lincheck S w.table ev c.lincheck
  let (b, sr) := ringSwitch S w.table (gather ab (ev.cClaim lagrange) links) c.ringSwitch
  opening S w b c.opening |> mapResponse (⟨zr, lr, sr, ·⟩)

/-- Its equations, and the check still owed on the openings. -/
def checkRepetition {A : Type} [Sent E A] (S : Statement) (r : Root) (links : Fin (2 * S.regions.length) → Claim E A S)
    (m : RepetitionResponse A S) (c : RepetitionCoins E S) : (Openings A → List (Equation A) × Bool) × List (Equation A) :=
  let (ev, e₁) := checkZerocheck S m.zerocheck c.zerocheck
  let (ab, e₂) := checkLincheck S ev m.lincheck c.lincheck
  let (b, e₃) := checkRingSwitch S (gather ab (ev.cClaim lagrange) links) m.ringSwitch c.ringSwitch
  (checkOpening S r b m.opening c.opening, e₁ ++ e₂ ++ e₃)
local notation "rep" => repetition lagrange zerocheck lincheck ringSwitch opening
local notation "checkRep" => checkRepetition lagrange checkZerocheck checkLincheck checkRingSwitch checkOpening

/-- The table is sent as its root; the openings of both repetitions come after every coin. -/
def session (S : Statement) (w : Witness S) (c : SessionCoins E S) : SessionResponse E S :=
  let (o₁, first) := rep S w (link S c.points) c.first
  let (o₂, second) := rep S w (link S c.points) c.second
  ⟨root w.tape w.table, first, second, (o₁, o₂)⟩

/-- Every equation of both repetitions and of their owed checks, and whether every path verifies. -/
def equations {A : Type} [Sent E A] (S : Statement) (m : SessionResponse A S) (c : SessionCoins E S) :
    List (Equation A) × Bool :=
  let links := fun i => (link S c.points i).lift
  let (owed₁, e₁) := checkRep S m.root links m.first c.first
  let (owed₂, e₂) := checkRep S m.root links m.second c.second
  (e₁ ++ e₂ ++ (owed₁ m.openings.1).1 ++ (owed₂ m.openings.2).1, (owed₁ m.openings.1).2 && (owed₂ m.openings.2).2)
local notation "sessionOf" => session root lagrange link zerocheck lincheck ringSwitch opening
local notation "equationsOf" => equations lagrange link checkZerocheck checkLincheck checkRingSwitch checkOpening

/-- **Flock** accepts when every equation holds and every path verifies. -/
def flock [DecidableEq E] (S : Statement) (m : SessionResponse E S) (c : SessionCoins E S) : Bool :=
  let (es, paths) := equationsOf S m c
  paths && es.all fun e => decide (e.1 = e.2)

/-- What masked Flock sends: the pads' root before any coin, the masked session, and the inner proof last. -/
structure Masked (E : Type) (S : Statement) (Inner : Type) where
  (pads : Root)
  (session : SessionResponse E S)
  (inner : Inner)

section Masked
-- P: affine forms in the pads. `read` takes a sent number to its form; `mask` adds the pads, which the tape gives,
-- and commits the padded table; `inner` makes the inner proof against the pads' root and `settle` checks it.
variable {P Inner : Type} [Sent E P] (padsRoot : {S : Statement} → Witness S → Root)
  (read : (S : Statement) → SessionResponse E S → SessionResponse P S)
  (mask : (S : Statement) → Witness S → SessionResponse E S → SessionResponse E S)
  (inner : (S : Statement) → Witness S → List (Equation P) → Inner)
  (settle : Root → Inner → List (Equation P) → Bool)

/-- **Masked Flock**: the same checks at the forms; the inner proof settles their equations. -/
def maskedFlock (S : Statement) (m : Masked E S Inner) (c : SessionCoins E S) : Bool :=
  let (es, paths) := equationsOf S (read S m.session) c
  paths && settle m.pads m.inner es

/-- The masked prover: the same session, masked, and the inner proof. On coins where the mask slot's weights lack
    full rank at the link and round points it refuses. -/
def maskedSession (S : Statement) (w : Witness S) (c : SessionCoins E S) : Masked E S Inner :=
  let m := sessionOf S w c |> mask S w
  ⟨padsRoot w, m, inner S w (equationsOf S (read S m) c).1⟩

/-- **Simulation**: given the coins and no table, one simulator gives what masked Flock sends. -/
def Simulation (S : Statement) {Dist : Type → Type} [Functor Dist] (tape : Dist (List Bool))
    (efficient : (Unit × SessionCoins E S → Dist (Masked E S Inner)) → Prop)
    (close : Dist (Masked E S Inner) → Dist (Masked E S Inner) → Prop) : Prop :=
  SHVZK (Statement := Unit) (fun _ (z : Table S) => Satisfies S z) (fun _ z t => (⟨z, t⟩ : Witness S)) id
    (fun w c _ => maskedSession root lagrange link zerocheck lincheck ringSwitch opening checkZerocheck checkLincheck
      checkRingSwitch checkOpening padsRoot read mask inner S w c) tape efficient close
end Masked

/-! ## The headlines, per statement S, which fixes every size -/

/-- **Completeness**: for a satisfying table, Flock accepts the honest session on all but ε of the draws. -/
def Completeness [DecidableEq E] (S : Statement) (draws : List (SessionCoins E S)) (ε : Nat) : Prop :=
  Complete (Statement := Unit) (Tape := Unit) (fun _ (w : Witness S) => Satisfies S w.table) (fun _ w _ => w) id
    (fun w c _ => flock lagrange link checkZerocheck checkLincheck checkRingSwitch checkOpening S (sessionOf S w c) c)
    (fun _ accepted => accepted = true) (fun _ _ E => hits (draws.map ((), ·)) E ≤ ε)

/-- Each phase's error, a count over its own draws: the link points', or one repetition's coins. -/
structure Errors where (link zerocheck lincheck ringSwitch opening : Nat)

/-- **The error's shape**, over L link points, R coins of one repetition and K seeds: the link's, plus one
    repetition's (its four phases') times the other's, each scaled to the product of draws, plus the commitment's
    break and the extractor's failures. -/
def Errors.bound (e : Errors) (L R K broken lost : Nat) : Nat :=
  (e.link * R ^ 2 + (e.zerocheck + e.lincheck + e.ringSwitch + e.opening) ^ 2 * L) * K + broken + lost

/-- **Knowledge soundness** on the protocol `run`, the run of any prover against it on the verifier's coins:
    the draws on which it is accepted and the extractor finds no satisfying table are within `Errors.bound`. -/
def KnowledgeSoundness (S : Statement) {Prover Transcript Seed : Type} (run : Prover → SessionCoins E S → Transcript)
    (accepted : Transcript → Prop) (points : List (LinkPoints E S)) (coins : List (RepetitionCoins E S))
    (seeds : List Seed) (efficient : (Unit → Seed → Extractor (SessionCoins E S) Transcript (Table S)) → Prop)
    (e : Errors) (broken lost : Prover → Nat) : Prop :=
  let draws := (Transfer.pairs (Transfer.pairs points (Transfer.pairs coins coins)) seeds).map
    fun ((p, r₁, r₂), s) => ((⟨p, r₁, r₂⟩ : SessionCoins E S), s)
  KnowledgeSound (Statement := Unit) (fun _ (z : Table S) => Satisfies S z) id (fun P c _ => run P c)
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
