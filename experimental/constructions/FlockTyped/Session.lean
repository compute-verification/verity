import constructions.FlockTyped.Values
import constructions.Common.Response
import security.Definitions.Argument
import security.Definitions.Finite

/-! Flock's phases as arguments, one repetition and the session as ordinary functions of them, and the statements
    the headlines are. -/
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Verity.Security Common

/-- The prover's private input: the table, and its random bits (the leaves' salts; masked, the pads). -/
structure Witness (S : Statement) where
  table : Table S
  tape : List Bool

variable {E : Type} [Add E] [Mul E] [OfNat E 0] [OfNat E 1]

/-! ## The phases. The prover's: the messages, from the table, the claim in and the coins; the claim out is the
    verifier's reduction of them. The verifier's: a pure function to (the claim out, the equations that must hold),
    at any numbers A the coins act on. -/
variable
  (root : {S : Statement} → List Bool → Table S → Root)
  (lagrange : E → Fin 64 → E)
  (link : (S : Statement) → LinkPoints E S → Fin (2 * S.regions.length) → Claim E E S)
  (proveZerocheck : (S : Statement) → Table S → ZerocheckCoins E S → ZerocheckResponse E S)
  (proveLincheck : (S : Statement) → Table S → Evaluations E E S → LincheckCoins E S → LincheckResponse E S)
  (proveRingSwitch : (S : Statement) → Table S → (Fin S.claims → Claim E E S) → RingSwitchCoins E S →
    RingSwitchResponse E S)
  (proveOpening : (S : Statement) → Witness S → Batched E E S → OpeningCoins E → Openings E × OpeningResponse E)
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

def proveRepetition (S : Statement) (w : Witness S) (links : Fin (2 * S.regions.length) → Claim E E S)
    (c : RepetitionCoins E S) : Openings E × RepetitionResponse E S :=
  let zr := proveZerocheck S w.table c.zerocheck
  let ev := (checkZerocheck S zr c.zerocheck).1
  let lr := proveLincheck S w.table ev c.lincheck
  let cs := gather (checkLincheck S ev lr c.lincheck).1 (ev.cClaim lagrange) links
  let sr := proveRingSwitch S w.table cs c.ringSwitch
  (proveOpening S w (checkRingSwitch S cs sr c.ringSwitch).1 c.opening) |> mapResponse (⟨zr, lr, sr, ·⟩)

/-- Its equations, and the check still owed on the openings. -/
def checkRepetition {A : Type} [Sent E A] (S : Statement) (r : Root) (links : Fin (2 * S.regions.length) → Claim E A S)
    (m : RepetitionResponse A S) (c : RepetitionCoins E S) : (Openings A → List (Equation A) × Bool) × List (Equation A) :=
  let (ev, e₁) := checkZerocheck S m.zerocheck c.zerocheck
  let (ab, e₂) := checkLincheck S ev m.lincheck c.lincheck
  let (b, e₃) := checkRingSwitch S (gather ab (ev.cClaim lagrange) links) m.ringSwitch c.ringSwitch
  (checkOpening S r b m.opening c.opening, e₁ ++ e₂ ++ e₃)

/-- The table is sent as its root; the openings of both repetitions come after every coin. -/
def proveSession (S : Statement) (w : Witness S) (c : SessionCoins E S) : SessionResponse E S :=
  let (o₁, first) := proveRepetition lagrange proveZerocheck proveLincheck proveRingSwitch proveOpening checkZerocheck
    checkLincheck checkRingSwitch S w (link S c.points) c.first
  let (o₂, second) := proveRepetition lagrange proveZerocheck proveLincheck proveRingSwitch proveOpening checkZerocheck
    checkLincheck checkRingSwitch S w (link S c.points) c.second
  ⟨root w.tape w.table, first, second, (o₁, o₂)⟩

/-- Every equation of both repetitions and of their owed checks, and whether every path verifies. -/
def equations {A : Type} [Sent E A] (S : Statement) (m : SessionResponse A S) (c : SessionCoins E S) :
    List (Equation A) × Bool :=
  let links := fun i => (link S c.points i).lift
  let (owed₁, e₁) := checkRepetition lagrange checkZerocheck checkLincheck checkRingSwitch checkOpening S m.root links
    m.first c.first
  let (owed₂, e₂) := checkRepetition lagrange checkZerocheck checkLincheck checkRingSwitch checkOpening S m.root links
    m.second c.second
  (e₁ ++ e₂ ++ (owed₁ m.openings.1).1 ++ (owed₂ m.openings.2).1, (owed₁ m.openings.1).2 && (owed₂ m.openings.2).2)

local notation "prove" => proveSession root lagrange link proveZerocheck proveLincheck proveRingSwitch proveOpening
  checkZerocheck checkLincheck checkRingSwitch
local notation "equationsOf" => equations lagrange link checkZerocheck checkLincheck checkRingSwitch checkOpening

/-- **Flock** accepts when every equation holds and every path verifies. -/
def flock [DecidableEq E] (S : Statement) (m : SessionResponse E S) (c : SessionCoins E S) : Bool :=
  let (es, paths) := equationsOf S m c
  paths && es.all fun e => decide (e.1 = e.2)

section Masked
-- P: affine forms in the pads; `read` takes a sent number to its form, `mask` adds the pads, which the tape gives,
-- and commits the padded table; `inner` makes the inner proof and `settle` checks it.
variable {P Inner : Type} [Sent E P] (read : (S : Statement) → SessionResponse E S → SessionResponse P S)
  (mask : (S : Statement) → Witness S → SessionResponse E S → SessionResponse E S)
  (inner : (S : Statement) → Witness S → List (Equation P) → Inner) (settle : Inner → List (Equation P) → Bool)

/-- **Masked Flock**: the same checks at the forms; the inner proof settles their equations. -/
def maskedFlock (S : Statement) (m : Inner × SessionResponse E S) (c : SessionCoins E S) : Bool :=
  let (es, paths) := equationsOf S (read S m.2) c
  paths && settle m.1 es

/-- The masked prover: the same messages, masked, and the inner proof. On coins where the mask slot's weights
    lack full rank at the link and round points it refuses. -/
def maskedSession (S : Statement) (w : Witness S) (c : SessionCoins E S) : Inner × SessionResponse E S :=
  let m := prove S w c |> mask S w
  (inner S w (equationsOf S (read S m) c).1, m)

/-- **Simulation**: given the coins and no table, one simulator gives the masked messages. -/
def Simulation (S : Statement) {Dist : Type → Type} [Functor Dist] (tape : Dist (List Bool))
    (efficient : (Unit × SessionCoins E S → Dist (Inner × SessionResponse E S)) → Prop)
    (close : Dist (Inner × SessionResponse E S) → Dist (Inner × SessionResponse E S) → Prop) : Prop :=
  SHVZK (Statement := Unit) (fun _ (z : Table S) => Satisfies S z) (fun _ z t => (⟨z, t⟩ : Witness S)) id
    (fun w c _ => maskedSession root lagrange link proveZerocheck proveLincheck proveRingSwitch proveOpening checkZerocheck
      checkLincheck checkRingSwitch checkOpening read mask inner S w c) tape efficient close
end Masked

/-- **Completeness**: for a satisfying table, Flock accepts the honest messages on all but ε of the draws. -/
def Completeness [DecidableEq E] (S : Statement) (draws : List (SessionCoins E S)) (ε : Nat) : Prop :=
  Complete (Statement := Unit) (Tape := Unit) (fun _ (w : Witness S) => Satisfies S w.table) (fun _ w _ => w) id
    (fun w c _ => flock lagrange link checkZerocheck checkLincheck checkRingSwitch checkOpening S (prove S w c) c)
    (fun _ accepted => accepted = true) (fun _ _ E => hits (draws.map ((), ·)) E ≤ ε)

/-! ## Each phase's law: from a true claim, the honest messages give equations that all hold and a true claim. -/

def ZerocheckCorrect : Prop := ∀ S (z : Table S) c, Satisfies S z →
  let r := checkZerocheck S (proveZerocheck S z c) c
  Hold r.2 ∧ r.1.Holds lagrange z
def LincheckCorrect : Prop := ∀ S (z : Table S) ev c, ev.Holds lagrange z →
  let r := checkLincheck S ev (proveLincheck S z ev c) c
  Hold r.2 ∧ r.1.Holds z
def RingSwitchCorrect (pack : (Fin 128 → Bool) → E) : Prop := ∀ S (z : Table S) cs c, (∀ i, (cs i).Holds z) →
  let r := checkRingSwitch S cs (proveRingSwitch S z cs c) c
  Hold r.2 ∧ r.1.Holds pack z
def OpeningCorrect (pack : (Fin 128 → Bool) → E) : Prop := ∀ S (w : Witness S) b c, b.Holds pack w.table →
  let o := proveOpening S w b c
  let r := checkOpening S (root w.tape w.table) b o.2 c o.1
  Hold r.1 ∧ r.2 = true
def LinkCorrect : Prop := ∀ S (z : Table S) points i, Satisfies S z → (link S points i).Holds z

/-- Each phase's error, a count over its own draws: the link points', or one repetition's coins. A repetition's is
    the sum of its four. -/
structure Errors where
  (link zerocheck lincheck ringSwitch opening : Nat)
def Errors.repetition (e : Errors) : Nat := e.zerocheck + e.lincheck + e.ringSwitch + e.opening

end Constructions.FlockTyped
