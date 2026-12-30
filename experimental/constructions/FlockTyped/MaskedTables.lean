import constructions.FlockTyped.MaskedRepetition

/-! The masked repetition's check, computed from tables: a form's coefficients stored after every lane round, where
`laneClaim`'s are functions each round evaluates again, and the padding's codeword at a query from one list of the
subspace polynomials' values, where `padAt` computes that list for every padding number. Each piece equals the one it
stands for (`laneClaimTables_eq`, `blindSumTables_eq`), so the check does (`checkMaskedRepetitionTables_eq`). -/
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

section blind
variable {E : Type} [Add E] [Mul E] [OfNat E 0] [OfNat E 1] [Inv E] [Extension E]

/-- `padAt` at the domain's point where the subspace polynomials take the values `wh`. -/
def padFrom {V : Type} [Add V] [HMul V E V] (zero : V) (c : E) (cols : Nat) (mu : List V) (wh : List E) : V :=
  mu.zipIdx.foldl (fun acc (v, i) =>
    acc + v * (List.range (cols + 1)).foldl (fun x b => if i.testBit b then x * wh.getD b 0 else x) 1) zero *
      (c + wh.getD cols 0)

omit [Extension E] in
theorem padFrom_eq {V : Type} [Add V] [HMul V E V] (ω : Nat → E) (zero : V) (c : E) (cols : Nat) (mu : List V) (p : Nat) :
    padFrom zero c cols mu (whats ω (svTable ω (cols + 1)) p (cols + 1)) = padAt ω zero c cols mu p := rfl

/-- `blindSum`, the subspace polynomials' values computed once a query. -/
def blindSumTables (ω : Nat → E) (pack : Word → E) (c : E) (lv : Level) (rep : Nat) (ρ : Wide E × Wide E)
    (ybar : List (Wide E)) (pos : List Nat) (alpha : List E) (rows : List (List Word)) : Wide E :=
  let entry := fun (row : List Word) i => pack (row.getD (2 ^ lv.lanes + i) fun _ => false)
  let sv := svTable ω (lv.cols + 1)
  (rows.zip pos).zipIdx.foldl (fun e ((row, p), j) =>
    e + (ρ.1 * entry row (2 * rep) + ρ.2 * entry row (2 * rep + 1) +
      padFrom 0 c lv.cols ybar (whats ω sv p (lv.cols + 1))) * eqList alpha j) 0

omit [Extension E] in
theorem blindSumTables_eq (ω : Nat → E) (pack : Word → E) (c : E) (lv : Level) (rep : Nat) (ρ : Wide E × Wide E)
    (ybar : List (Wide E)) (pos : List Nat) (alpha : List E) (rows : List (List Word)) :
    blindSumTables ω pack c lv rep ρ ybar pos alpha rows = blindSum ω pack c lv rep ρ ybar pos alpha rows := by
  simp only [blindSumTables, blindSum, padFrom_eq]

end blind

section check
variable {E : Type} [Add E] [Mul E] [OfNat E 0] [OfNat E 1] [Inv E] [Extension E] [DecidableEq E]
  {Digest : Type} [DecidableEq Digest]

/-- `checkHidden` on forms, from the tables. -/
def checkHiddenTables {k : Nat} (ω : Nat → E) (pack : Word → E) (low : E → Nat) (c : E) (node : Digest → Digest → Digest)
    (leaf : List Word → List Bool → Digest) (saltBits : Nat) (S : Constraints) (rep : Nat) (cap : List Digest)
    (b : Batched E (Affine E k) S) (r : HiddenResponse Digest E (Affine E k)) (coins : HiddenCoins E)
    (o : Openings Digest) : List (Equation (Affine E k)) × List (Equation E) × Bool :=
  let sch := hiddenSchedule S.m
  let lv := sch.getD 0 ⟨0, 0, 0, 0⟩
  let q := (coins.opening.folds.headD ⟨[], [], ⟨[], [], 0⟩⟩).query
  let more := blindSumTables ω pack c lv rep coins.pair r.handOver.padding (positions low lv q.queries) q.alpha
    (o.headD ⟨[], [], []⟩).rows
  let start : Carried E E :=
    ⟨(r.handOver.blinded + more * q.batch, r.after), [], [⟨coins.opening.point, coins.opening.batch, none⟩], []⟩
  let clear : OpeningResponse Digest E :=
    ⟨0, r.after, r.folds.modifyHead fun f => { f with rounds := [] }, r.last, r.word⟩
  let (eqs, shapes, levels) := checkFrom ω pack low sch S cap ⟨0, b.basis⟩ clear coins.opening (cutRows (2 ^ lv.lanes) o) start
  (handOver (laneClaimTables b.total r coins.opening) r.handOver coins.pair, eqs,
    shapes && rep < 2 && r.lanes.length + 1 == coins.opening.lanes0.length && r.handOver.padding.length == lv.tPad &&
      independent coins.pair &&
      opened node leaf saltBits (fun l lv => 2 ^ lv.lanes + if l = 0 then extraLanes else 0) levels o)

theorem checkHiddenTables_eq {k : Nat} (ω : Nat → E) (pack : Word → E) (low : E → Nat) (c : E)
    (node : Digest → Digest → Digest) (leaf : List Word → List Bool → Digest) (saltBits : Nat) (S : Constraints)
    (rep : Nat) (cap : List Digest) (b : Batched E (Affine E k) S) (r : HiddenResponse Digest E (Affine E k))
    (coins : HiddenCoins E) (o : Openings Digest) :
    checkHiddenTables ω pack low c node leaf saltBits S rep cap b r coins o =
      checkHidden ω pack low c node leaf saltBits S rep cap b r coins o := by
  simp only [checkHiddenTables, checkHidden, blindSumTables_eq, laneClaimTables_eq]

variable (lagrange : E → Fin 64 → E) (skip : SkipDomain E) (pinned : Fin 7 → E) (packing : Packing E) (ω : Nat → E)
  (padding : E) (node : Digest → Digest → Digest) (leaf : List Word → List Bool → Digest)
  (tauLeaf : Word → List Bool → Digest) (saltBits : Nat) (point : Nat → E) (low : E → Nat) [Inhabited Digest]

/-- **`checkMaskedRepetition`, from the tables.** -/
def checkMaskedRepetitionTables (S : Constraints) (rep : Nat) (cap : List Digest)
    (links : Fin (2 * S.regions.length) → Claim E E S) (m : MaskedResponse Digest E S) (c : MaskedCoins E S)
    (o : MaskedOpenings Digest E) : List (Equation E) × Bool :=
  let (b, clear, rows) := maskedFront lagrange skip pinned packing S links m.covered m.inner.c c.plain
  let (hand, last, opens) := checkHiddenTables ω packing.pack low padding node leaf saltBits S rep cap b
    (read m.covered).opening c.opening o.table
  let (es, proved) := checkInner node leaf tauLeaf packing.bit point low m.pads (rows ++ hand) m.inner c.inner o.inner
  (clear ++ last ++ es, opens && proved)

/-- **The check from the tables is the check.** -/
theorem checkMaskedRepetitionTables_eq (S : Constraints) (rep : Nat) (cap : List Digest)
    (links : Fin (2 * S.regions.length) → Claim E E S) (m : MaskedResponse Digest E S) (c : MaskedCoins E S)
    (o : MaskedOpenings Digest E) :
    checkMaskedRepetitionTables lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S rep cap links m c o =
      checkMaskedRepetition lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S rep cap links m c o := by
  simp only [checkMaskedRepetitionTables, checkMaskedRepetition, checkHiddenTables_eq]

end check

end Constructions.FlockTyped
