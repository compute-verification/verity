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

/-! ## The mask slot's rank -/

section rank
variable {E : Type} [Add E] [Mul E] [OfNat E 0] [OfNat E 1] [DecidableEq E]

/-- **One column's elimination over GF(2)**: none where no row has bit j set; else the rows without it, and every
    other row with it xored with the first, which is dropped. -/
def eliminate (j : Nat) (rows : List (List Bool)) : Option (List (List Bool)) :=
  match rows.filter (·.getD j false) with
  | [] => none
  | p :: ps => some (ps.map (List.zipWith xor p) ++ rows.filter (!·.getD j false))

/-- Whether columns j, …, j + n − 1 of the rows are independent over GF(2): each column has a pivot once those before
    it are eliminated. -/
def columnsIndependent : Nat → Nat → List (List Bool) → Bool
  | _, 0, _ => true
  | j, n + 1, rows => match eliminate j rows with
    | none => false
    | some rest => columnsIndependent (j + 1) n rest

/-- A repetition's two masked claims' points on the packed words' index bits: the lincheck claim's (ab) and the
    zerocheck's c claim's, each at address bits 7 on. -/
def MaskedCoins.maskPoints (pinned : Fin 7 → E) {S : Constraints} (c : MaskedCoins E S) : List (Fin (S.m - 7) → E) :=
  [fun j => lincheckPoint S c.plain.lincheck.rounds c.plain.zerocheck.ρ ⟨j.val + 1, by omega⟩,
    fun j => outerPoint (m := S.m) pinned c.plain.zerocheck.outer ⟨j.val + 1, by omega⟩]

/-- **The mask slot's rank test** at the coins of repetitions `cs`: the vectors (eq(p_k, x))_k over the slot's words x,
    p_k their masked claims' points, each as 128 bits a claim, span GF(2)^(128·k). The slot's part of those claims'
    slices is then uniform for a uniform slot. -/
def maskRanked (packing : Packing E) (pinned : Fin 7 → E) (S : Constraints) (sl : MaskSlot) (cs : List (MaskedCoins E S)) :
    Bool :=
  let points := cs.flatMap (·.maskPoints pinned)
  columnsIndependent 0 (128 * points.length)
    ((sl.words S).map fun x => points.flatMap fun p => List.ofFn (packing.bit (eqAt p x)))

/-- **A repetition's stop at the coins drawn by its last algebraic position**, `earlier` the earlier repetitions' coins
    and `c` its own: the rank test on all their points, or its own coins' stop. It reads no later coin. -/
def MaskedCoins.stopsAfter (packing : Packing E) (pinned : Fin 7 → E) {S : Constraints} (sl : MaskSlot)
    (earlier : List (MaskedCoins E S)) (c : MaskedCoins E S) : Bool :=
  !maskRanked packing pinned S sl (earlier ++ [c]) || c.stops

/-- **The masked session's stop at its coins alone**: the rank test on both repetitions' points fails, or either
    repetition stops. It is the repetitions' stops in turn (`stops_staged`). -/
def MaskedSessionCoins.stops (packing : Packing E) (pinned : Fin 7 → E) {S : Constraints} (sl : MaskSlot)
    (c : MaskedSessionCoins E S) : Bool :=
  !maskRanked packing pinned S sl [c.first, c.second] || c.first.stops || c.second.stops

end rank

/-- The masked prover's table: the encoded opening, its mask slot filled from the tape; with the salts. -/
def maskedWitness (s : DecidedStatement D commit) (a : Opening D (Blind := Blind)) (tape : MaskedTape E (constraints s)) :
    Witness (constraints s) :=
  ⟨fillSlot (slot s) tape.slot (encode s a), tape.salts⟩

/-- **The masked session's answer at any coins**: the filled table, committed hidden once, and both repetitions'
    answers on it, each at its own salts and pads; with whether either repetition's inner row fails on its pads. -/
def maskedResponse [Inhabited Digest] (s : DecidedStatement D commit) (a : Opening D (Blind := Blind))
    (tape : MaskedTape E (constraints s)) (c : MaskedSessionCoins E (constraints s)) :
    MaskedSessionResponse Digest E (constraints s) × Bool :=
  let w := maskedWitness D commit constraints encode slot s a tape
  let run := fun (r : Fin 2) => maskedRepetitionResponse lagrange skip pinned packing ω padding node leaf tauLeaf saltBits
    point low (constraints s) (w.repetition saltBits r) tape.blinds r (link (constraints s) c.points) (tape.pads r)
  let a₁ := run 0 c.first
  let a₂ := run 1 c.second
  (⟨hiddenCommitment ω padding node leaf saltBits packing.pack packing.bit _ w tape.blinds, a₁.1.2, a₂.1.2,
    (a₁.1.1, a₂.1.1)⟩, a₁.2 || a₂.2)

/-- **Where the masked prover stops**: at the coins alone (`MaskedSessionCoins.stops`), or where an inner row fails on
    its pads, which an honest prover's never does. -/
def maskedStops [Inhabited Digest] (s : DecidedStatement D commit) (a : Opening D (Blind := Blind))
    (tape : MaskedTape E (constraints s)) (c : MaskedSessionCoins E (constraints s)) : Bool :=
  c.stops packing pinned (slot s) ||
    (maskedResponse (Digest := Digest) D commit constraints encode slot lagrange skip pinned packing ω padding node leaf
      tauLeaf saltBits point low s a tape c).2

/-- **The masked session**: its answer, or none where it stops. -/
def maskedSession [Inhabited Digest] (s : DecidedStatement D commit) (a : Opening D (Blind := Blind))
    (tape : MaskedTape E (constraints s)) (c : MaskedSessionCoins E (constraints s)) :
    Option (MaskedSessionResponse Digest E (constraints s)) :=
  if maskedStops (Digest := Digest) D commit constraints encode slot lagrange skip pinned packing ω padding node leaf
      tauLeaf saltBits point low s a tape c then none
  else some (maskedResponse D commit constraints encode slot lagrange skip pinned packing ω padding node leaf tauLeaf
    saltBits point low s a tape c).1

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

/-- **Where the honest prover answers**: under the law's hypotheses, at coins where it does not stop (the rank test
    passes, neither repetition's coins are degenerate, neither β is zero), the masked session is sent. -/
def MaskedSessionAnswers [Inhabited Digest] : Prop := ∀ s a (tape : MaskedTape E (constraints s))
  (c : MaskedSessionCoins E (constraints s)),
  Satisfies (constraints s) (encode s a) → (slot s).Unread (constraints s) →
  25 ≤ (constraints s).m → (constraints s).m ≤ 35 → c.first.Fit → c.second.Fit →
  (∀ r < 2, ((maskedWitness D commit constraints encode slot s a tape).repetition saltBits r).Salted saltBits) →
  c.stops packing pinned (slot s) = false →
  (maskedSession D commit constraints encode slot lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point
    low s a tape c).isSome = true

/-- Session coins of the deployed lengths in both repetitions. -/
def MaskedSessionCoins.Fit {S : Constraints} (c : MaskedSessionCoins E S) : Prop := c.first.Fit ∧ c.second.Fit

/-- The coins zero knowledge is stated at: those of the deployed lengths. At others the prover sends lane messages past
    level 0's lanes in the clear. -/
abbrev FitCoins (S : Constraints) := {c : MaskedSessionCoins E S // c.Fit}

/-! ## The prover's window on its tape -/

/-- The salt bits the masked session reads: level 0's, then each repetition's of the levels above. -/
def maskedTapeLength (saltBits m : Nat) : Nat :=
  let sizes := (schedule m).map fun lv => 2 ^ lv.d * saltBits
  sizes.headD 0 + 2 * (sizes.sum - sizes.headD 0)

/-- One repetition's pads as the prover reads them: the pads and the mask with their paddings, each pads-code column's
    salt and τ's, of `saltBits` bits each. -/
structure PadsWindow (E : Type) (k saltBits : Nat) where
  (h : Fin k → E)
  (hPad : Fin innerPadding → E)
  (μ : Fin k → E)
  (μPad : Fin innerPadding → E)
  (salts : Fin (2 ^ innerDepth k) → Fin saltBits → Bool)
  (tauSalt : Fin saltBits → Bool)

/-- **The part of the tape the masked prover reads**, a finite type: the salts, the slot's bits, level 0's extra
    lanes and paddings, and both repetitions' pads. -/
structure Window (E : Type) (S : Constraints) (sl : MaskSlot) (saltBits : Nat) where
  (salts : Fin (maskedTapeLength saltBits S.m) → Bool)
  (slot : Fin (2 ^ S.blocksLog * 2 ^ sl.log) → Bool)
  (extra : Fin extraLanes → Fin (2 ^ (hiddenLevel0 S.m).cols) → E)
  (pad : Fin (2 ^ (hiddenLevel0 S.m).lanes + extraLanes) → Fin (hiddenLevel0 S.m).tPad → E)
  (pads : Fin 2 → PadsWindow E (padCount S) saltBits)

/-- A function on `Fin n` as one on Nat, `d` past n. -/
def extendFin {α : Type} {n : Nat} (d : α) (f : Fin n → α) (i : Nat) : α := if h : i < n then f ⟨i, h⟩ else d

/-- A repetition's pads from its window. -/
def PadsWindow.pads {k saltBits : Nat} (p : PadsWindow E k saltBits) : Pads E k :=
  ⟨p.h, p.hPad, p.μ, p.μPad, extendFin [] fun j => List.ofFn (p.salts j), List.ofFn p.tauSalt⟩

/-- **The tape a window gives**: every part read where the window holds it, zero or empty past it. -/
def window {S : Constraints} {sl : MaskSlot} {saltBits : Nat} (t : Window E S sl saltBits) : MaskedTape E S :=
  ⟨List.ofFn t.salts, extendFin false t.slot,
    ⟨fun e c => extendFin 0 (fun e => extendFin 0 (t.extra e) c) e, fun l i => extendFin 0 (fun l => extendFin 0 (t.pad l) i) l⟩,
    fun r => (t.pads r).pads⟩

/-- **Simulation**, a statement that nothing yet proves: given the statement and coins of the deployed lengths, one
    named simulator `sim` gives, within `close`, what the masked session sends, or its stop, for every opening the
    relation holds of, the tape drawn from `tape`. The simulator is named (`efficient := (· = sim)`): with any simulator
    allowed the statement would only say that two openings give close views. A stop shows here only as none; the prefix a
    real prover has sent before stopping is a later refinement. -/
def Simulation [Inhabited Digest] (s : DecidedStatement D commit) {Dist : Type → Type} [Functor Dist]
    (tape : Dist (Window E (constraints s) (slot s) saltBits))
    (sim : Unit × FitCoins (E := E) (constraints s) → Dist (Option (MaskedSessionResponse Digest E (constraints s))))
    (close : Dist (Option (MaskedSessionResponse Digest E (constraints s))) →
      Dist (Option (MaskedSessionResponse Digest E (constraints s))) → Prop) : Prop :=
  SHVZK (Statement := Unit) (fun _ a => Relation D eval commit s.toCircuitStatement a) (fun _ a t => (a, window t))
    (fun c : FitCoins (E := E) (constraints s) => c.1)
    (fun wt c _ => maskedSession D commit constraints encode slot lagrange skip pinned packing ω padding node leaf tauLeaf
      saltBits point low s wt.1 wt.2 c)
    tape (· = sim) close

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
