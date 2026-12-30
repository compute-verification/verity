import constructions.FlockTyped.MaskedRepetition
import constructions.FlockTyped.SessionTables

/-! The masked repetition's check, computed from tables: a form's coefficients stored after every lane round, where
`laneClaim`'s are functions each round evaluates again (`laneClaimTables_eq`); the folded row given (`checkLincheckTables`); and the
ring switch's basis as its sums (`checkRingSwitchTables`). -/
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity

/-- The form with its coefficients in a table. -/
def Affine.tabulate {E : Type} {k : Nat} (a : Affine E k) : Affine E k :=
  let table := Vector.ofFn a.coeff
  ⟨a.const, fun j => table[j]⟩

theorem Affine.tabulate_eq {E : Type} {k : Nat} (a : Affine E k) : a.tabulate = a := by
  obtain ⟨c, f⟩ := a
  simp only [Affine.tabulate, Affine.mk.injEq, true_and]
  funext j
  simp

/-- Both words with their coefficients in tables. -/
def Wide.tabulate {E : Type} {k : Nat} (v : Wide (Affine E k)) : Wide (Affine E k) := ⟨v.c0.tabulate, v.c1.tabulate⟩

theorem Wide.tabulate_eq {E : Type} {k : Nat} (v : Wide (Affine E k)) : v.tabulate = v := by
  simp only [Wide.tabulate, Affine.tabulate_eq]

section lanes
variable {E : Type} [Add E] [Mul E] [OfNat E 0] [OfNat E 1] [Inv E] [Extension E] {k : Nat} {Digest : Type}

/-- `lanes` on forms, a table after every round. -/
def lanesTables : Wide (Affine E k) × Said (Affine E k) → List (Said (Affine E k)) → List (Wide E) →
    Wide (Affine E k) × Said (Affine E k)
  | s, m :: ms, r :: rs => lanesTables ((lane s.1 s.2 r).tabulate, m) ms rs
  | s, _, _ => s

omit [OfNat E 1] [Inv E] in
theorem lanesTables_eq (s : Wide (Affine E k) × Said (Affine E k)) (ms : List (Said (Affine E k))) (rs : List (Wide E)) :
    lanesTables s ms rs = lanes s ms rs := by
  induction ms generalizing s rs with
  | nil => cases rs <;> rfl
  | cons m ms ih =>
    cases rs with
    | nil => rfl
    | cons r rs => simp only [lanesTables, lanes, Wide.tabulate_eq, ih]

/-- `laneClaim` on forms, a table after every round. -/
def laneClaimTables (T : Affine E k) (r : HiddenResponse Digest E (Affine E k)) (c : OpeningCoins E) : Wide (Affine E k) :=
  let s := lanesTables (begin T.tabulate r.value r.first c.point c.batch).claim r.lanes c.lanes0.dropLast
  (lane s.1 s.2 (c.lanes0.getLastD 0)).tabulate

omit [OfNat E 1] [Inv E] in
theorem laneClaimTables_eq (T : Affine E k) (r : HiddenResponse Digest E (Affine E k)) (c : OpeningCoins E) :
    laneClaimTables T r c = laneClaim T r c := by
  simp only [laneClaimTables, laneClaim, Affine.tabulate_eq, Wide.tabulate_eq, lanesTables_eq]

end lanes

section check
variable {E : Type} [Add E] [Mul E] [OfNat E 0] [OfNat E 1] [Inv E] [Extension E] [DecidableEq E]
  {Digest : Type} [DecidableEq Digest]

variable (lagrange : E → Fin 64 → E) (skip : SkipDomain E) (pinned : Fin 7 → E) (packing : Packing E) (ω : Nat → E)
  (padding : E) (node : Digest → Digest → Digest) (leaf : List Word → List Bool → Digest)
  (tauLeaf : Word → List Bool → Digest) (saltBits : Nat) (point : Nat → E) (low : E → Nat) [Inhabited Digest]

omit [DecidableEq E] in
/-- `maskedFront`, its folded row from `row`. -/
def maskedFrontTables (S : Constraints) (row : RowFold E S) (links : Fin (2 * S.regions.length) → Claim E E S)
    (m : MaskedMessages Digest E E S) (c' : E) (c : RepetitionCoins E S) :
    (Affine E (padCount S) × BasisSums E) × List (Equation E) × List (Equation (Affine E (padCount S))) :=
  let r := read m
  let (ev, p) := checkZerocheck skip pinned S r.zerocheck c.zerocheck
  let (ab, e₂) := checkLincheckTables lagrange S row ev r.lincheck c.lincheck
  let (total, basis, _) := checkRingSwitchTables packing S (gather ab (ev.cClaim lagrange) fun i => (links i).lift) r.ringSwitch c.ringSwitch
  let cRows := through (Affine.received c' (Slot.c : Slot S).index)
    (switchEquation (ev.cClaim lagrange) (r.ringSwitch.slices ⟨1, by unfold Constraints.claims; omega⟩))
  ((total, basis), (List.finRange (2 * S.regions.length)).map (fun i => switchEquation (links i).lift (m.ringSwitch.slices (linkClaim S i))),
    [cRows.1, Product.row (Slot.product : Slot S).index p, e₂.headD (0, 0),
      switchEquation ab (r.ringSwitch.slices ⟨0, by unfold Constraints.claims; omega⟩), cRows.2])

/-- **`checkMaskedRepetition`, from the tables.** -/
def checkMaskedRepetitionTables (S : Constraints) (row : RowFold E S) (rep : Nat) (cap : List Digest)
    (links : Fin (2 * S.regions.length) → Claim E E S) (m : MaskedResponse Digest E S) (c : MaskedCoins E S)
    (o : MaskedOpenings Digest E) : List (Equation E) × Bool :=
  let ((total, basis), clear, rows) := maskedFrontTables lagrange skip pinned packing S row links m.covered m.inner.c c.plain
  let (hand, last, opens) := checkHiddenOn ω packing.pack low padding node leaf saltBits S rep cap
    (laneClaimTables total (read m.covered).opening c.opening.opening) basis
    (read m.covered).opening c.opening o.table
  let (es, proved) := checkInner node leaf tauLeaf packing.bit point low m.pads (rows ++ hand) m.inner c.inner o.inner
  (clear ++ last ++ es, opens && proved)

end check

end Constructions.FlockTyped
