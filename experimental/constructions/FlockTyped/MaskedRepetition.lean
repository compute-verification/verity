module

public import constructions.FlockTyped.MaskedFront
public import constructions.FlockTyped.OpeningHiddenProver
public import constructions.FlockTyped.Inner

/-! One repetition of masked Flock: the masked front, the masked opening, and the inner argument on the rows both owe. -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity

/-- A masked repetition's coins: the plain repetition's, its opening's at the masked schedule; the pair's two; and the
    inner argument's. -/
structure MaskedCoins (E : Type) (S : Constraints) where
  (plain : RepetitionCoins E S)
  (pair : Wide E × Wide E)
  (inner : InnerCoins E)

/-- The masked opening's coins. -/
def MaskedCoins.opening {E : Type} {S : Constraints} (c : MaskedCoins E S) : HiddenCoins E := ⟨c.plain.opening, c.pair⟩

/-- What a masked repetition sends before the session's last coin: its pads' root, before its first coin; its covered
    messages; and the inner argument's. -/
structure MaskedResponse (Digest E : Type) (S : Constraints) where
  (pads : Digest)
  (covered : MaskedMessages Digest E E S)
  (inner : InnerResponse E Digest)

/-- What it owes until after the session's last coin: the table's openings and the inner argument's. -/
structure MaskedOpenings (Digest E : Type) where
  (table : Openings Digest)
  (inner : InnerOpenings E Digest)

variable {E : Type} [Add E] [Mul E] [OfNat E 0] [OfNat E 1] [Inv E] [Extension E] [DecidableEq E]
  (lagrange : E → Fin 64 → E) (skip : SkipDomain E) (pinned : Fin 7 → E) (packing : Packing E) (ω : Nat → E) (padding : E)
  {Digest : Type} (node : Digest → Digest → Digest) (leaf : List Word → List Bool → Digest)
  (tauLeaf : Word → List Bool → Digest) (saltBits : Nat) (point : Nat → E) (low : E → Nat)

/-- The coins at which the prover stops: an outer zerocheck coin equal to 1, where a round would divide by zero; or the
    pair of blinding coins dependent over E, where the pair would not blind the folded word. -/
def MaskedCoins.degenerate {S : Constraints} (c : MaskedCoins E S) : Bool :=
  (List.finRange (S.m - 13)).any (fun i => decide (c.plain.zerocheck.outer i = 1)) || !independent c.pair

/-- The repetition's stop at its coins alone: degenerate coins, or β zero. -/
def MaskedCoins.stops {S : Constraints} (c : MaskedCoins E S) : Bool := c.degenerate || decide (c.inner.β = 0)

/-- **Masked Flock's repetition, its answer at any coins** `rep`: the plain repetition's first three phases and the
    masked opening on the table, from what its hidden commitment keeps, `cm`, their messages covered at the closed pads,
    and the inner argument's answer on the rows that the check of those messages leaves; with whether the inner
    argument's batched row fails on the pads. -/
def maskedRepetitionResponse [Inhabited Digest] (S : Constraints) (w : Witness S) (cm : Committed Digest) (bl : Blinds E)
    (rep : Nat) (links : Fin (2 * S.regions.length) → Claim E E S) (drawn : Pads E (padCount S)) (c : MaskedCoins E S) :
    (MaskedOpenings Digest E × MaskedResponse Digest E S) × Bool :=
  let ((b, repeated), zr, lr, sr) := honestFront lagrange skip pinned packing S w.table links c.plain
  let (o, r) := hiddenOpening ω node leaf low saltBits packing.pack packing.bit S w cm bl rep b c.opening
  let p := { drawn with h := closePads S drawn.h }
  let m := cover p.h ⟨zr, lr, sr, r⟩
  let (b, _, rows) := maskedFront lagrange skip pinned packing S links m (repeated + p.h (Slot.c : Slot S).index) c.plain
  let claim := laneClaim b.total (read m).opening c.plain.opening Wide.tabulate
  let hand := handOver claim (read m).opening.handOver c.pair
  let (oi, ri) := innerResponse node leaf tauLeaf packing.bit point low p repeated (rows ++ hand) c.inner
  ((⟨o, oi⟩, ⟨padsRoot node leaf packing.bit point p, m, ri⟩), innerFails p (rows ++ hand) c.inner)

/-- **Masked Flock's repetition**: its answer, or none at coins where it stops (`MaskedCoins.stops`) and where the
    inner argument's batched row fails on the pads. The mask slot's rank test reads the earlier repetitions' coins too,
    so the session adds it (`MaskedCoins.stopsAfter`). -/
def maskedRepetition [Inhabited Digest] (S : Constraints) (w : Witness S) (cm : Committed Digest) (bl : Blinds E)
    (rep : Nat) (links : Fin (2 * S.regions.length) → Claim E E S) (drawn : Pads E (padCount S)) (c : MaskedCoins E S) :
    Option (MaskedOpenings Digest E × MaskedResponse Digest E S) :=
  let a := maskedRepetitionResponse lagrange skip pinned packing ω node leaf tauLeaf saltBits point low S w cm bl rep
    links drawn c
  if c.stops || a.2 then none else some a.1

/-- **Its check**, against the table's cap: the masked front, the masked opening's check on the batched claim it leaves,
    and the inner check at the repetition's pads' root on the front's five rows, then the hand-over's two. It returns
    the equations checked in the clear, and whether every length is the deployed one and every path and commitment
    opens. `parts` says how the front's costly parts are computed, and
    `keep` is `laneClaim`'s. -/
def checkMaskedWith [Inhabited Digest] [DecidableEq Digest] (S : Constraints) (rep : Nat) (cap : List Digest)
    (links : Fin (2 * S.regions.length) → Claim E E S) (m : MaskedResponse Digest E S) (c : MaskedCoins E S)
    (o : MaskedOpenings Digest E) (parts : CheckParts E S := plainParts lagrange packing S)
    (keep : Wide (Affine E (padCount S)) → Wide (Affine E (padCount S)) := id)
    (authenticate : CheckPath Digest) (tables : CheckTables Digest)
    (switch : CheckSwitch E (Affine E (padCount S)) S parts.form :=
      fun cs r k => checkRingSwitch packing S cs r k parts.form) : List (Equation E) × Bool :=
  let (b, clear, rows) := maskedFront lagrange skip pinned packing S links m.covered m.inner.c c.plain parts.fold parts.form switch
  let r := (read m.covered).opening
  let (hand, last, opens) := checkHiddenWith ω packing.pack low padding S rep cap
    (laneClaim b.total r c.opening.opening keep) (parts.sums b.basis) r c.opening o.table tables
  let (es, proved) :=
    checkInner node leaf tauLeaf saltBits packing.bit point low m.pads (rows ++ hand) m.inner c.inner o.inner authenticate
  (clear ++ last ++ es, opens && proved)

def checkMaskedRepetition [Inhabited Digest] [DecidableEq Digest] (S : Constraints) (rep : Nat) (cap : List Digest)
    (links : Fin (2 * S.regions.length) → Claim E E S) (m : MaskedResponse Digest E S) (c : MaskedCoins E S)
    (o : MaskedOpenings Digest E) (parts : CheckParts E S := plainParts lagrange packing S)
    (keep : Wide (Affine E (padCount S)) → Wide (Affine E (padCount S)) := id)
    (authenticate : CheckPath Digest := opens node leaf saltBits) : List (Equation E) × Bool :=
  checkMaskedWith lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low
    S rep cap links m c o parts keep authenticate fun levels =>
      opened node leaf saltBits (fun l lv => 2 ^ lv.lanes + if l = 0 then extraLanes else 0) levels o.table authenticate

/-- One replacement law covers both the large table and the pads. -/
theorem checkMaskedRepetition_eq [Inhabited Digest] [DecidableEq Digest] (S : Constraints)
    (rep cap links m c o parts keep) {check : CheckPath Digest}
    (h : CheckPath.Agrees node leaf saltBits check) :
    checkMaskedRepetition lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low
      S rep cap links m c o parts keep check =
    checkMaskedRepetition lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low
      S rep cap links m c o parts keep := by
  have single (root : Digest) := h [root] 0 rfl
  simp only [checkMaskedRepetition, checkMaskedWith, opened_eq node leaf saltBits h, checkInner, single]

end Constructions.FlockTyped
