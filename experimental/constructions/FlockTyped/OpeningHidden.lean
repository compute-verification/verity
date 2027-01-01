module

public import constructions.FlockTyped.Hidden

/-! Masked Flock's opening, the check. Level 0's lane rounds run on forms in the pads. After the last lane coin the
prover blinds the folded word with its repetition's pair of extra lanes, and the lane claim is handed over to the inner
argument as two equations (`handOver`). From the blinded word's claim on, the check is Flock's `checkFrom`, in the
clear, at the masked schedule. Level 0's queries read its rows cut to their lanes, and what the pair and the padding
add (`blindSum`) is batched at level 0's query coin with the blinded claim, no lane round lying between; level 0's paths
are at rows of `extraLanes` words more. Wide-leaf statements, at m = 32..35 where the deployed level 0 has other
lanes than `firstLanes`, are not covered. -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity

/-- What hands level 0's claim over: the pair's sums against the weight, sent padded; the blinded word's claim T'; and
    the padding's combination ybar at the lanes' and the pair's coins. -/
structure HandOver (E A : Type) where (e0 e1 : Wide A) (blinded : Wide E) (padding : List (Wide E))

/-- Masked Flock's opening messages: level 0's out-of-domain value, first message and the messages after its lane
    coins but the last, padded; the hand-over; the blinded word's message; and, in the clear, the levels below the last
    (level 0's lane messages being `lanes`), the last level's messages and the last word. -/
structure HiddenResponse (Digest E A : Type) where
  (value : A)
  (first : Said A)
  (lanes : List (Said A))
  (handOver : HandOver E A)
  (after : Said E)
  (folds : List (Fold Digest E))
  (last : List (Said E))
  (word : List E)

/-- Masked Flock's opening coins: Flock's, and the pair's two, drawn after the pair's sums. -/
structure HiddenCoins (E : Type) where (opening : OpeningCoins E) (pair : Wide E × Wide E)

section check
variable {E : Type} [Add E] [Mul E] [OfNat E 0] [OfNat E 1] [Inv E] [Extension E] {A : Type} [Sent E A] {Digest : Type}

/-- Level 0's lane coins. -/
def OpeningCoins.lanes0 (c : OpeningCoins E) : List (Wide E) := (c.folds.headD ⟨[], [], ⟨[], [], 0⟩⟩).rounds

/-- **Level 0's lane claim**, a form: level 0's start, its lane rounds, and the last coin's, which no message follows.
    `keep` is `lanes`'s. -/
def laneClaim (T : A) (r : HiddenResponse Digest E A) (c : OpeningCoins E) (keep : Wide A → Wide A := id) : Wide A :=
  let s := lanes (begin T r.value r.first c.point c.batch).claim r.lanes c.lanes0.dropLast keep
  keep (lane s.1 s.2 (c.lanes0.getLastD 0))

/-- **The hand-over**: the lane claim and the pair's sums at the pair's coins make the blinded word's claim, word by
    word. The inner argument proves them of the pads. -/
def handOver (claim : Wide A) (h : HandOver E A) (ρ : Wide E × Wide E) : List (Equation A) :=
  let lhs := claim + h.e0 * ρ.1 + h.e1 * ρ.2
  [(lhs.c0, (Wide.lift h.blinded : Wide A).c0), (lhs.c1, (Wide.lift h.blinded : Wide A).c1)]

/-- The pair's coins are independent over E: ρ₀·R + ρ₁·R' is uniform for uniform words R, R'. -/
def independent [DecidableEq E] (ρ : Wide E × Wide E) : Bool := !decide (ρ.1.c0 * ρ.2.c1 + ρ.1.c1 * ρ.2.c0 = 0)

variable (ω : Nat → E) (pack : Word → E) (low : E → Nat) (c : E)

/-- **What the pair and the padding add to level 0's queries' sum** of repetition `rep`: at each queried row, the pair's
    lanes at the pair's coins and the padding's codeword at the row's position, at the row's consistency coin. -/
def blindSum (lv : Level) (rep : Nat) (ρ : Wide E × Wide E) (ybar : List (Wide E)) (pos : List Nat) (alpha : List E)
    (rows : List (List Word)) : Wide E :=
  let entry := fun (row : List Word) i => pack (row.getD (2 ^ lv.lanes + i) fun _ => false)
  (rows.zip pos).zipIdx.foldl (fun e ((row, p), j) =>
    e + (ρ.1 * entry row (2 * rep) + ρ.2 * entry row (2 * rep + 1) + padAt ω 0 c lv.cols ybar p) * eqList alpha j) 0

/-- Level 0's openings with each row cut to its first `lanes` words, as level 0's queries' sum reads them. -/
def cutRows (lanes : Nat) (o : Openings Digest) : Openings Digest :=
  o.modifyHead fun q => { q with rows := q.rows.map (·.take lanes) }

/-- **Masked Flock's opening check** of repetition `rep`, from its lane claim and the basis's sums: the hand-over's equations, as forms; the last equation, in
    the clear; and the bit, that every list of the response whose length a phase reads has the masked schedule's
    length, level 0's lane messages one fewer than its lanes and its fold's round messages none, the pair's coins are
    independent and every path verifies. -/
def checkHiddenWith [DecidableEq E] (S : Constraints) (rep : Nat) (cap : List Digest)
    (claim : Wide A) (basis : BasisSums E) (r : HiddenResponse Digest E A) (k : HiddenCoins E) (o : Openings Digest)
    (tables : CheckTables Digest) : List (Equation A) × List (Equation E) × Bool :=
  let sch := hiddenSchedule S.m
  let lv := sch.getD 0 noLevel
  let q := (k.opening.folds.headD ⟨[], [], ⟨[], [], 0⟩⟩).query
  let more := blindSum ω pack c lv rep k.pair r.handOver.padding (positions low lv q.queries) q.alpha
    (o.headD ⟨[], [], []⟩).rows
  let start : Carried E E :=
    ⟨(r.handOver.blinded + more * q.batch, r.after), [], [⟨k.opening.point, k.opening.batch, none⟩], []⟩
  let (eqs, shapes, levels) := checkFrom ω pack low sch S cap basis (r.folds.modifyHead fun f => { f with rounds := [] })
    r.last r.word k.opening (cutRows (2 ^ lv.lanes) o) start
  (handOver claim r.handOver k.pair, eqs,
    shapes && rep < 2 && r.lanes.length + 1 == lv.lanes && (r.folds.take 1).all (·.rounds.isEmpty) &&
      r.handOver.padding.length == lv.tPad &&
      independent k.pair && tables levels)

def checkHiddenOn [DecidableEq E] [DecidableEq Digest] (node : Digest → Digest → Digest)
    (leaf : List Word → List Bool → Digest) (saltBits : Nat) (S : Constraints) (rep : Nat) (cap : List Digest)
    (claim : Wide A) (basis : BasisSums E) (r : HiddenResponse Digest E A) (k : HiddenCoins E) (o : Openings Digest)
    (authenticate : CheckPath Digest := opens node leaf saltBits) :
    List (Equation A) × List (Equation E) × Bool :=
  checkHiddenWith ω pack low c S rep cap claim basis r k o fun levels =>
    opened node leaf saltBits (fun l lv => 2 ^ lv.lanes + if l = 0 then extraLanes else 0) levels o authenticate

/-- Masked Flock's opening check of a batched claim. -/
def checkHidden [DecidableEq E] [DecidableEq Digest] (node : Digest → Digest → Digest)
    (leaf : List Word → List Bool → Digest) (saltBits : Nat) (S : Constraints) (rep : Nat) (cap : List Digest)
    (b : Batched E A S) (r : HiddenResponse Digest E A) (k : HiddenCoins E) (o : Openings Digest) :
    List (Equation A) × List (Equation E) × Bool :=
  checkHiddenOn ω pack low c node leaf saltBits S rep cap (laneClaim b.total r k.opening) b.sums r k o

end check

end Constructions.FlockTyped
