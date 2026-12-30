import constructions.FlockTyped.Session
import constructions.FlockTyped.RingSwitchTables

/-! A repetition's check and the session's equations computed from tables: the circuit's folded row from a function given
as an argument, for a caller that holds the constraints' blocks; the ring switch's basis as its sums
(`checkRingSwitchTables`); and the opening's last weight from its parts (`checkOpeningTables`). At `foldedRow` they are `checkRepetition` and `equations`. -/
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity

/-- What `foldedRow` computes at given constraints: the circuit's 64 entries, from z, ρ, α, β and the rounds' coins. -/
abbrev RowFold (E : Type) (S : Constraints) :=
  E → (Fin (S.m - 6) → E) → E → E → (Fin (S.kLog - 6) → E) → Vector E 64

variable {E : Type} [Add E] [Mul E] [OfNat E 0] [OfNat E 1]

/-- `checkLincheck`, its folded row from `row`. -/
def checkLincheckTables (lagrange : E → Fin 64 → E) {A : Type} [Sent E A] (S : Constraints) (row : RowFold E S)
    (ev : Evaluations E A S) (m : LincheckResponse A S) (c : LincheckCoins E S) : Claim E A S × List (Equation A) :=
  letI : Zero A := ⟨Sent.zero E⟩
  let row := row ev.z ev.ρ c.α c.β c.rounds
  let equation := (dot m.row (row.toArray.getD · 0), claimAfter c.rounds (ev.a * c.α + ev.b + c.β) m.rounds)
  (⟨dot m.row (skipWeights lagrange c.last), lagrange c.last, lincheckPoint S c.rounds ev.ρ⟩, [equation])

theorem checkLincheckTables_eq (lagrange : E → Fin 64 → E) {A : Type} [Sent E A] (S : Constraints) :
    checkLincheckTables lagrange (A := A) S (foldedRow lagrange S) = checkLincheck lagrange S := rfl

variable [Inv E] [Extension E] {Digest : Type}
  (lagrange : E → Fin 64 → E) (skip : SkipDomain E) (pinned : Fin 7 → E) (packing : Packing E) (ω : Nat → E)
  (node : Digest → Digest → Digest) (leaf : List Word → List Bool → Digest) (saltBits : Nat) (low : E → Nat)

/-- `checkRepetition`, from the tables. -/
def checkRepetitionTables [DecidableEq Digest] {A : Type} [Sent E A] (S : Constraints) (row : RowFold E S) (r : List Digest)
    (links : Fin (2 * S.regions.length) → Claim E A S) (m : RepetitionResponse Digest E A S) (c : RepetitionCoins E S) :
    (Openings Digest → List (Equation A) × Bool) × List (Equation A) × Product A :=
  let (ev, p) := checkZerocheck skip pinned S m.zerocheck c.zerocheck
  let (ab, e₂) := checkLincheckTables lagrange S row ev m.lincheck c.lincheck
  let (total, basis, e₃) := checkRingSwitchTables packing S (gather ab (ev.cClaim lagrange) links) m.ringSwitch c.ringSwitch
  (checkOpeningTables ω packing.pack low node leaf saltBits S r total basis m.opening c.opening, e₂ ++ e₃, p)

/-- `equations`, from the tables; each repetition's owed check is run once. -/
def equationsTables [DecidableEq Digest] {A : Type} [Sent E A] (S : Constraints) (row : RowFold E S)
    (m : SessionResponse Digest E A S) (c : SessionCoins E S) : List (Equation A) × List (Product A) × Bool :=
  let links := fun i => (link S c.points i).lift
  let (owed₁, e₁, p₁) := checkRepetitionTables lagrange skip pinned packing ω node leaf saltBits low S row m.root links m.first c.first
  let (owed₂, e₂, p₂) := checkRepetitionTables lagrange skip pinned packing ω node leaf saltBits low S row m.root links m.second c.second
  let (o₁, paths₁) := owed₁ m.openings.1
  let (o₂, paths₂) := owed₂ m.openings.2
  (e₁ ++ e₂ ++ o₁ ++ o₂, [p₁, p₂], paths₁ && paths₂)

end Constructions.FlockTyped
