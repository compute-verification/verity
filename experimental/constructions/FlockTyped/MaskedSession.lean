import constructions.FlockTyped.MaskedRepetition

/-! Masked Flock's session: one hidden commitment of the table, its mask slot filled; two masked repetitions, each with
its own pads, pads' root and inner argument; and, after the last coin, what both owe. -/
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Verity.Security Common

/-- What the masked prover draws: the tape of the leaves' salts, the mask slot's bits, level 0's blinds, and each
    repetition's pads. -/
structure MaskedTape (E : Type) (S : Constraints) where
  (salts : List Bool)
  (slot : Nat → Bool)
  (blinds : Blinds E)
  (pads : Fin 2 → Pads E (padCount S))

/-- A masked session's messages: the table's cap, both repetitions', then, after the last coin, what both owe. -/
structure MaskedSessionResponse (Digest E : Type) (S : Constraints) where
  (root : List Digest)
  (first second : MaskedResponse Digest E S)
  (openings : MaskedOpenings Digest E × MaskedOpenings Digest E)

structure MaskedSessionCoins (E : Type) (S : Constraints) where
  (points : LinkPoints E S)
  (first second : MaskedCoins E S)

variable {Op : Nat → Type} {Blind : Type} {width : Nat} (D : CircuitDescription Op)
  (eval : ∀ {n}, Op n → Bits n → Bool) (commit : Commitment Blind width)
  (constraints : DecidedStatement D commit → Constraints)
  (encode : (s : DecidedStatement D commit) → Opening D (Blind := Blind) → Table (constraints s))
  (slot : DecidedStatement D commit → MaskSlot)
  {E : Type} [Add E] [Mul E] [OfNat E 0] [OfNat E 1] [Inv E] [Extension E] [DecidableEq E]
  (lagrange : E → Fin 64 → E) (skip : SkipDomain E) (pinned : Fin 7 → E) (packing : Packing E) (ω : Nat → E) (padding : E)
  {Digest : Type} (node : Digest → Digest → Digest) (leaf : List Word → List Bool → Digest)
  (tauLeaf : Word → List Bool → Digest) (saltBits : Nat) (point : Nat → E) (low : E → Nat)

/-- The masked prover's table: the encoded opening, its mask slot filled from the tape; with the salts. -/
def maskedWitness (s : DecidedStatement D commit) (a : Opening D (Blind := Blind)) (tape : MaskedTape E (constraints s)) :
    Witness (constraints s) :=
  ⟨fillSlot (slot s) tape.slot (encode s a), tape.salts⟩

/-- **The masked session**: the filled table, committed hidden once, and both repetitions on it, each at its own salts
    and pads. It stops, none, where a repetition stops. -/
def maskedSession [Inhabited Digest] (s : DecidedStatement D commit) (a : Opening D (Blind := Blind))
    (tape : MaskedTape E (constraints s)) (c : MaskedSessionCoins E (constraints s)) :
    Option (MaskedSessionResponse Digest E (constraints s)) :=
  let w := maskedWitness D commit constraints encode slot s a tape
  let run := fun (r : Fin 2) => maskedRepetition lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low
    (constraints s) (w.repetition saltBits r) tape.blinds r (link (constraints s) c.points) (tape.pads r)
  (run 0 c.first).bind fun (o₁, first) => (run 1 c.second).map fun (o₂, second) =>
    ⟨hiddenCommitment ω padding node leaf saltBits packing.pack packing.bit _ w tape.blinds, first, second, (o₁, o₂)⟩

/-- **Masked Flock** accepts when every equation both repetitions check in the clear holds, and every path and
    commitment opens. -/
def maskedFlock [Inhabited Digest] [DecidableEq Digest] (s : DecidedStatement D commit)
    (m : MaskedSessionResponse Digest E (constraints s)) (c : MaskedSessionCoins E (constraints s)) : Bool :=
  let check := checkMaskedRepetition lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low (constraints s)
  let (es₁, ok₁) := check 0 m.root (link (constraints s) c.points) m.first c.first m.openings.1
  let (es₂, ok₂) := check 1 m.root (link (constraints s) c.points) m.second c.second m.openings.2
  ok₁ && ok₂ && (es₁ ++ es₂).all fun e => decide (e.1 = e.2)

/-- The coins have the deployed lengths: the opening's the masked schedule's, and the inner argument's one batching coin
    for each of its ten rows and one coin a column. -/
def MaskedCoins.Fit {S : Constraints} (c : MaskedCoins E S) : Prop :=
  c.plain.opening.FitAt (hiddenSchedule S.m) S ∧ c.inner.batch.length = 10 ∧ c.inner.columns.length = innerQueries

/-- **The masked session's law**: where the encoded table satisfies the constraints, which do not read the mask slot,
    the coins have the deployed lengths and the tape holds both repetitions' salts, masked Flock accepts every session
    the honest prover sends. -/
def MaskedSessionCorrect [Inhabited Digest] [DecidableEq Digest] : Prop := ∀ s a (tape : MaskedTape E (constraints s))
  (c : MaskedSessionCoins E (constraints s)) m,
  Satisfies (constraints s) (encode s a) → (slot s).Unread (constraints s) →
  25 ≤ (constraints s).m → (constraints s).m ≤ 35 → c.first.Fit → c.second.Fit →
  (∀ r < 2, ((maskedWitness D commit constraints encode slot s a tape).repetition saltBits r).Salted saltBits) →
  maskedSession D commit constraints encode slot lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low
    s a tape c = some m →
  maskedFlock D commit constraints lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low s m c = true

/-- **Where the honest prover answers**: under the law's hypotheses, at coins that are not degenerate and with neither
    β zero, the masked session is sent. -/
def MaskedSessionAnswers [Inhabited Digest] : Prop := ∀ s a (tape : MaskedTape E (constraints s))
  (c : MaskedSessionCoins E (constraints s)),
  Satisfies (constraints s) (encode s a) → (slot s).Unread (constraints s) →
  25 ≤ (constraints s).m → (constraints s).m ≤ 35 → c.first.Fit → c.second.Fit →
  (∀ r < 2, ((maskedWitness D commit constraints encode slot s a tape).repetition saltBits r).Salted saltBits) →
  c.first.degenerate = false → c.second.degenerate = false → c.first.inner.β ≠ 0 → c.second.inner.β ≠ 0 →
  (maskedSession D commit constraints encode slot lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point
    low s a tape c).isSome = true

/-- **Simulation**, a statement that nothing yet proves: given the statement and the coins, one simulator gives what
    the masked session sends, or its stop, whatever the opening. -/
def Simulation [Inhabited Digest] (s : DecidedStatement D commit) {Dist : Type → Type} [Functor Dist]
    (tape : Dist (MaskedTape E (constraints s)))
    (efficient : (Unit × MaskedSessionCoins E (constraints s) →
      Dist (Option (MaskedSessionResponse Digest E (constraints s)))) → Prop)
    (close : Dist (Option (MaskedSessionResponse Digest E (constraints s))) →
      Dist (Option (MaskedSessionResponse Digest E (constraints s))) → Prop) : Prop :=
  SHVZK (Statement := Unit) (fun _ a => Relation D eval commit s.toCircuitStatement a) (fun _ a t => (a, t)) id
    (fun wt c _ => maskedSession D commit constraints encode slot lagrange skip pinned packing ω padding node leaf tauLeaf
      saltBits point low s wt.1 wt.2 c)
    tape efficient close

/-- **Completeness**: for an opening that satisfies the relation, masked Flock accepts the honest masked session on all
    but ε of the draws of the prover's tape and the coins; a draw where the honest prover stops is not accepted. -/
def MaskedCompleteness [Inhabited Digest] [DecidableEq Digest] (s : DecidedStatement D commit)
    (draws : List (MaskedTape E (constraints s) × MaskedSessionCoins E (constraints s))) (ε : Nat) : Prop :=
  Complete (Statement := Unit) (fun _ a => Relation D eval commit s.toCircuitStatement a) (fun _ a (t : MaskedTape E (constraints s)) => (a, t)) id
    (fun wt c _ => (maskedSession D commit constraints encode slot lagrange skip pinned packing ω padding node leaf tauLeaf
      saltBits point low s wt.1 wt.2 c).map fun m =>
        maskedFlock D commit constraints lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low s m c)
    (fun _ accepted => accepted = some true) (fun _ _ E => hits draws E ≤ ε)

end Constructions.FlockTyped
