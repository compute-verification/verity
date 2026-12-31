module

public import Proofs.Constructions.FlockTyped.ZkTable
public import Definitions.Flock.ZK.RealView
public import Mathlib.Data.List.Dedup

/-! Masked Flock's session at one statement and one coin vector as one table of the zero-knowledge core
(`FlockSoundness.ZK.Table`): the positions both trees open, the covered numbers by their pads, the clear numbers under
the pads, the levels above level 0 as a function of the restarted table, the verifier's replay of the inner row, and the
table (`tableAt`) with hm96's form of its leaves (`hm96At`). -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Verity.Security Common

/-! ## Positions -/

/-- Entry i of a finite function, `default` past its end. -/
def atIdx {α : Type} [Inhabited α] {n : ℕ} (f : Fin n → α) (i : ℕ) : α := if h : i < n then f ⟨i, h⟩ else default

/-- Entry i of a finite function, `d` past its end. -/
def atD {α : Type} {n : ℕ} (d : α) (f : Fin n → α) (i : ℕ) : α := if h : i < n then f ⟨i, h⟩ else d

/-- A tree's leaf at position p, from its opened leaves, listed by `opened`, and the others, listed by `hidden`. -/
def byPosition {α : Type} [Inhabited α] {n n' : ℕ} (opened hidden : List ℕ) (a : Fin n → α) (b : Fin n' → α) (p : ℕ) :
    α :=
  if opened.contains p then atIdx a (opened.idxOf p) else atIdx b (hidden.idxOf p)

/-- The positions below 2^d that a list does not hold, in order. -/
def others (d : ℕ) (l : List ℕ) : List ℕ := (List.range (2 ^ d)).filter fun p => !l.contains p

section positions
variable {F : Type} [Add F] [Mul F] [OfNat F 0] [OfNat F 1] {S : Constraints}

/-- Repetition r's coins. -/
def MaskedSessionCoins.rep (c : MaskedSessionCoins F S) (r : Fin 2) : MaskedCoins F S :=
  if r = 0 then c.first else c.second

/-- Level 0's query coins of a repetition. -/
def MaskedCoins.query0 (c : MaskedCoins F S) : QueryCoins F := (c.plain.opening.folds.headD ⟨[], [], ⟨[], [], 0⟩⟩).query

variable (low : F → ℕ)

/-- The rows of level 0 a repetition opens. -/
def MaskedCoins.rows0 (c : MaskedCoins F S) : List ℕ := positions low (hiddenLevel0 S.m) c.query0.queries

/-- The rows of level 0 either repetition opens, each once. -/
def MaskedSessionCoins.opened0 (c : MaskedSessionCoins F S) : List ℕ := (c.first.rows0 low ++ c.second.rows0 low).dedup

/-- Level 0's other rows. -/
def MaskedSessionCoins.hidden0 (c : MaskedSessionCoins F S) : List ℕ := others (hiddenLevel0 S.m).d (c.opened0 low)

/-- The pads columns repetition r shows (`padsShown`). -/
def MaskedSessionCoins.shown (c : MaskedSessionCoins F S) (r : Fin 2) : List ℕ :=
  padsShown (padCount S) low (c.rep r).inner.columns

/-- Its other pads columns. -/
def MaskedSessionCoins.unshown (c : MaskedSessionCoins F S) (r : Fin 2) : List ℕ :=
  others (innerDepth (padCount S)) (c.shown low r)

end positions

/-! ## The pads by their slots -/

section slots
variable (S : Constraints)

/-- The exposed pads: all but the triple's four, h_ab, x, y and w, which are last. -/
def exposedCount : ℕ := padCount S - 4

/-- Every slot, in the deployed order. -/
def allSlots : List (Slot S) :=
  (List.finRange 64).map .rowAB ++ (List.finRange 64).map .rowC ++
    (List.finRange (S.m - 6)).flatMap (fun j => [.round j 0, .round j 1]) ++ [.a, .b, .c] ++
    (List.finRange (S.kLog - 6)).flatMap (fun j => [.lincheckRound j 0, .lincheckRound j 1]) ++
    (List.finRange 64).map .row ++ [.value] ++
    (List.finRange (firstLanes S.m)).flatMap (fun j => (List.finRange 4).map (.lane j)) ++
    [.hiding 0 0, .hiding 0 1, .hiding 1 0, .hiding 1 1, .product, .x, .y, .w]

/-- The slot whose pad is the i-th. -/
def padSlotAt (i : ℕ) : Option (Slot S) := (allSlots S).find? fun s => s.index.val == i

/-- A pad of the core's order (`PadIdx`) at its position in the deployed order: the exposed ones in order, then
    h_x, h_y, h_ab, h_w at the triple's slots x, y, product and w. -/
def padNat : FlockSoundness.ZK.PadIdx (exposedCount S) → ℕ
  | .inl i => i.val
  | .inr j => exposedCount S + ![1, 2, 0, 3] j

theorem padNat_lt (i : FlockSoundness.ZK.PadIdx (exposedCount S)) : padNat S i < padCount S := by
  rcases i with i | j
  · have := i.isLt
    simp only [padNat, exposedCount, padCount] at this ⊢
    omega
  · fin_cases j <;> simp [padNat, exposedCount, padCount]

/-- The deployed order's pad i in the core's order. -/
def toPadIdx (i : Fin (padCount S)) : FlockSoundness.ZK.PadIdx (exposedCount S) :=
  if h : i.val < exposedCount S then .inl ⟨i.val, h⟩
  else if i.val = exposedCount S + 1 then .inr 0 else if i.val = exposedCount S + 2 then .inr 1
  else if i.val = exposedCount S then .inr 2 else .inr 3

variable {S} {Digest E : Type} [OfNat E 0]

/-- The exposed pads' numbers as numbers of the deployed order, zero at the triple's. -/
def exposedAt (v : Fin (exposedCount S) → E) (i : Fin (padCount S)) : E :=
  if h : i.val < exposedCount S then v ⟨i.val, h⟩ else 0

/-- **A repetition's covered number at a slot**, `c'` the inner argument's c: the triple's slots hold none. -/
def MaskedMessages.get (m : MaskedMessages Digest E E S) (c' : E) : Slot S → E
  | .rowAB i => m.zerocheck.rowAB i
  | .rowC i => m.zerocheck.rowC i
  | .round j t => if t.val = 0 then (m.zerocheck.rounds j).1 else (m.zerocheck.rounds j).2
  | .a => m.zerocheck.a
  | .b => m.zerocheck.b
  | .c => c'
  | .lincheckRound j t => if t.val = 0 then (m.lincheck.rounds j).1 else (m.lincheck.rounds j).2
  | .row i => m.lincheck.row i
  | .value => m.opening.value
  | .lane j t =>
    let s := if j.val = 0 then m.opening.first else m.opening.lanes.getD (j.val - 1) (⟨0, 0⟩, ⟨0, 0⟩)
    if t.val = 0 then s.1.c0 else if t.val = 1 then s.1.c1 else if t.val = 2 then s.2.c0 else s.2.c1
  | .hiding i t =>
    let e := if i.val = 0 then m.opening.handOver.e0 else m.opening.handOver.e1
    if t.val = 0 then e.c0 else e.c1
  | .product => 0
  | .x => 0
  | .y => 0
  | .w => 0

/-- A repetition's covered numbers in the deployed order, zero at the triple's. -/
def MaskedMessages.at (m : MaskedMessages Digest E E S) (c' : E) (i : ℕ) : E :=
  match padSlotAt S i with
  | some s => m.get c' s
  | none => 0

end slots

/-! ## The levels above level 0 -/

/-- What a repetition sends from its blinded word on: the blinded word's claim T', its split's message, the levels
    below the last, the last level's messages and word, and the openings of the levels above level 0. -/
structure Above (Digest E : Type) where
  (blinded : Wide E)
  (after : Said E)
  (folds : List (Fold Digest E))
  (last : List (Said E))
  (word : List E)
  (openings : Openings Digest)

/-- The salt bits of one repetition's levels above level 0. -/
def aboveTapeLength (saltBits m : ℕ) : ℕ :=
  let sizes := (schedule m).map fun lv => 2 ^ lv.d * saltBits
  sizes.sum - sizes.headD 0

section table
variable {F : Type} [Field F] [CharP F 2] [Extension F] [DecidableEq F]
  (lagrange : F → Fin 64 → F) (skip : SkipDomain F) (pinned : Fin 7 → F) (packing : Packing F) (ω : ℕ → F)
  (padding : F) {Digest : Type} [Inhabited Digest] (node : Digest → Digest → Digest)
  (leaf : List Word → List Bool → Digest) (tauLeaf : Word → List Bool → Digest) (saltBits : ℕ) (point : ℕ → F)
  (low : F → ℕ) (S : Constraints) (sl : MaskSlot) (c : MaskedSessionCoins F S)

/-! ### Sizes -/

/-- The slot's packed words. -/
abbrev maskWords : ℕ := (sl.words S).length

/-- Level 0's lanes, message words a lane, and padding coefficients a lane. -/
abbrev lanes0 : ℕ := 2 ^ (hiddenLevel0 S.m).lanes
abbrev words0 : ℕ := 2 ^ (hiddenLevel0 S.m).cols
abbrev pad0 : ℕ := (hiddenLevel0 S.m).tPad

/-- The core's mask slot, from the table's. -/
abbrev MaskAt := Fin (maskWords S sl) → Fin 128 → ZMod 2

/-- Level 0's hiding in the core's form: the lanes' paddings, the extra lanes and theirs. -/
abbrev VisAt := (Fin (lanes0 S) → Fin (pad0 S) → F) × (Fin 2 → Fin 2 → Fin (words0 S) → F) ×
  (Fin 2 → Fin 2 → Fin (pad0 S) → F)

/-- The slot's bits of the core's mask slot: bit t of the slot is bit t mod 128 of word t / 128. -/
def maskBits (u : MaskAt S sl) (t : ℕ) : Bool :=
  if h : t / 128 < maskWords S sl then decide (u ⟨t / 128, h⟩ ⟨t % 128, Nat.mod_lt _ (by decide)⟩ = 1) else false

/-- The table with its mask slot filled from the core's mask slot. -/
def filledAt (z : Table S) (u : MaskAt S sl) : Table S := fillSlot sl (maskBits S sl u) z

/-- Level 0's hiding as the prover's blinds, the window's way: zero past every part. -/
def blindsAt (vis : VisAt (F := F) S) : Blinds F :=
  let extra : Fin extraLanes → Fin (words0 S) → F := fun e col =>
    vis.2.1 ⟨e.val / 2, by have := e.isLt; simp only [extraLanes] at this; omega⟩
      ⟨e.val % 2, Nat.mod_lt _ (by decide)⟩ col
  let pad : Fin (lanes0 S + extraLanes) → Fin (pad0 S) → F := fun l i =>
    if h : l.val < lanes0 S then vis.1 ⟨l.val, h⟩ i
    else vis.2.2 ⟨(l.val - lanes0 S) / 2, by have := l.isLt; simp only [extraLanes] at this; omega⟩
      ⟨(l.val - lanes0 S) % 2, Nat.mod_lt _ (by decide)⟩ i
  ⟨fun e col => extendFin 0 (fun e => extendFin 0 (extra e) col) e, fun l i => extendFin 0 (fun l => extendFin 0 (pad l) i) l⟩

/-! ### The clear run -/

section opening
variable {F : Type} [Add F] [Mul F] [OfNat F 0] [OfNat F 1] [Inv F] [Extension F] (ω : ℕ → F)
  (padding : F) {Digest : Type} [Inhabited Digest] (node : Digest → Digest → Digest)
  (leaf : List Word → List Bool → Digest) (low : F → ℕ) (saltBits : ℕ) (pack : Word → F) (unpack : F → Word)

/-- Masked Flock's opening of repetition `rep` from its own witness's hidden commitment. -/
def openHidden (S : Constraints) (w : Witness S) (bl : Blinds F) (rep : ℕ) (b : Batched F F S) (k : HiddenCoins F) :
    Openings Digest × HiddenResponse Digest F F :=
  hiddenOpening ω node leaf low saltBits pack unpack S w
    (hiddenCommit ω padding node leaf saltBits pack unpack S w bl).1 bl rep b k

theorem openHidden_eq (S : Constraints) (w : Witness S) (bl : Blinds F) (rep : ℕ) (b : Batched F F S)
    (k : HiddenCoins F) : openHidden ω padding node leaf low saltBits pack unpack S w bl rep b k =
      let sch := hiddenSchedule S.m
      let lv := sch.getD 0 noLevel
      let cm := (hiddenCommit ω padding node leaf saltBits pack unpack S w bl).1
      let start := firstFront S (packed pack w) b k.opening
      let r := hiddenRounds lv bl rep start.1 k.opening.lanes0 k.pair
      let spent := k.opening.folds.modifyHead fun fc => { fc with rounds := [] }
      let x := levelsFrom ω node leaf low saltBits unpack sch w.tape r.1 cm spent
      let l := lastLevel ω low sch x.1 x.2.1 k.opening
      (x.2.2.2 ++ [l.2.2],
        ⟨start.2, start.1.message, r.2.1, r.2.2, r.1.message, x.2.2.1, l.1, l.2.1⟩) := by
  rw [openHidden, hiddenOpening_eq]

end opening

section repetition
variable {F : Type} [Field F] [CharP F 2] [Extension F] [DecidableEq F]
  (lagrange : F → Fin 64 → F) (skip : SkipDomain F) (pinned : Fin 7 → F) (packing : Packing F) (ω : ℕ → F)
  (padding : F) {Digest : Type} [Inhabited Digest] (node : Digest → Digest → Digest)
  (leaf : List Word → List Bool → Digest) (tauLeaf : Word → List Bool → Digest) (saltBits : ℕ) (point : ℕ → F)
  (low : F → ℕ)

/-- A masked repetition's answer and stop from its own witness's hidden commitment. -/
def repetitionResponse (S : Constraints) (w : Witness S) (bl : Blinds F) (rep : ℕ)
    (links : Fin (2 * S.regions.length) → Claim F F S) (drawn : Pads F (padCount S)) (c : MaskedCoins F S) :
    (MaskedOpenings Digest F × MaskedResponse Digest F S) × Bool :=
  maskedRepetitionResponse lagrange skip pinned packing ω node leaf tauLeaf saltBits point low S w
    (hiddenCommit ω padding node leaf saltBits packing.pack packing.bit S w bl).1 bl rep links drawn c

/-- A masked repetition from its own witness's hidden commitment. -/
def repetitionAt (S : Constraints) (w : Witness S) (bl : Blinds F) (rep : ℕ)
    (links : Fin (2 * S.regions.length) → Claim F F S) (drawn : Pads F (padCount S)) (c : MaskedCoins F S) :
    Option (MaskedOpenings Digest F × MaskedResponse Digest F S) :=
  maskedRepetition lagrange skip pinned packing ω node leaf tauLeaf saltBits point low S w
    (hiddenCommit ω padding node leaf saltBits packing.pack packing.bit S w bl).1 bl rep links drawn c

/-- One simulated repetition from its own witness's hidden commitment. -/
def simRepetitionAt (S : Constraints) (w : Witness S) (bl : Blinds F) (rep : ℕ)
    (links : Fin (2 * S.regions.length) → Claim F F S) (f : SimRepetition F S saltBits) (c : MaskedCoins F S) :
    MaskedOpenings Digest F × MaskedResponse Digest F S :=
  simRepetition lagrange skip pinned packing ω node leaf tauLeaf saltBits point low S w
    (hiddenCommit ω padding node leaf saltBits packing.pack packing.bit S w bl).1 bl rep links f c

end repetition


/-- A repetition's first three phases on a table: the zerocheck's evaluations and response, the lincheck's claim and
    response, the ring switch's batched claim and response. -/
def frontPhases (r : Fin 2) (z : Table S) :
    (Evaluations F F S × ZerocheckResponse F S) × (Claim F F S × LincheckResponse F S) ×
      (Batched F F S × RingSwitchResponse F S) :=
  let k := c.rep r
  let (ev, zr) := zerocheck lagrange skip pinned S z k.plain.zerocheck
  let (ab, lr) := lincheck lagrange S z ev k.plain.lincheck
  ((ev, zr), (ab, lr), ringSwitch packing S z (gather ab (ev.cClaim lagrange) (link S c.points)) k.plain.ringSwitch)

/-- **A repetition's messages before its pads**, on a table and blinds: the three phases' and the masked opening's;
    with the zerocheck's c, which the inner argument repeats. -/
def clearRun (r : Fin 2) (z : Table S) (bl : Blinds F) : MaskedMessages Digest F F S × F :=
  let ((ev, zr), (_, lr), (b, sr)) := frontPhases lagrange skip pinned packing S c r z
  let (_, o) := openHidden ω padding node leaf low saltBits packing.pack packing.bit S ⟨z, []⟩ bl r.val b
    (c.rep r).opening
  (⟨zr, lr, sr, o⟩, ev.c)

/-- The ring switch's slices of repetition r at a table with its slot zero. -/
def slicesAt (r : Fin 2) (z : Table S) : Fin S.claims → Fin 128 → F :=
  ((frontPhases lagrange skip pinned packing S c r (fillSlot sl (fun _ => false) z)).2.2.2).slices

/-- A masked claim of the core, (r, k) at 2r + k: claim k < 2 of repetition r. -/
def maskedClaim (i : Fin 4) : Fin 2 × Fin S.claims :=
  (⟨i.val / 2, by omega⟩, ⟨i.val % 2, by unfold Constraints.claims; omega⟩)

/-- A region claim of the core, (r, j) at r·2R + j: link claim j of repetition r. -/
def regionClaim' (i : Fin (2 * (2 * S.regions.length))) : Fin 2 × Fin S.claims :=
  (⟨i.val / (2 * S.regions.length), by
      have := i.isLt; rw [Nat.div_lt_iff_lt_mul (by omega)]; omega⟩,
    linkClaim S ⟨i.val % (2 * S.regions.length), Nat.mod_lt _ (by have := i.isLt; omega)⟩)

/-! ### The levels above level 0, from the restarted table -/

/-- The front a repetition's level 0 leaves after its lane rounds on a table: its weight is the coins' alone. -/
def laneFrontAt (r : Fin 2) (z : Table S) : Front F :=
  let k := c.rep r
  let b := (frontPhases lagrange skip pinned packing S c r z).2.2.1
  let (f₀, _) := firstFront S (packed packing.pack (⟨z, []⟩ : Witness S)) b k.plain.opening
  let coins := k.plain.opening.lanes0
  (f₀.rounds false coins.dropLast).1.halve (coins.getLastD 0)

/-- A tape whose levels above level 0 carry the given salts. -/
def aboveTape (hi : Fin (aboveTapeLength saltBits S.m) → ZMod 2) : List Bool :=
  List.replicate (2 ^ (hiddenLevel0 S.m).d * saltBits) false ++ List.ofFn fun i => decide (hi i = 1)

/-- **The levels above level 0** of repetition r, at the restarted table `y` and the levels' salts: Flock's levels from
    the split blinded word, whose weight is that of the lane rounds at the public table, and its last level, level 0's
    openings dropped. -/
def aboveAt (r : Fin 2) (y : Fin (words0 S) → Wide F) (hi : Fin (aboveTapeLength saltBits S.m) → ZMod 2) :
    Above Digest F :=
  let k := c.rep r
  let sch := hiddenSchedule S.m
  let f := laneFrontAt lagrange skip pinned packing S c r (publicTable S)
  let blinded : Front F := { f with word := extendFin 0 y }
  let spent := k.plain.opening.folds.modifyHead fun fc => { fc with rounds := [] }
  let (f', cm, folds, os) := levelsFrom ω node leaf low saltBits packing.bit sch (aboveTape saltBits S hi) blinded.split
    ⟨[], [], []⟩ spent
  let (last, word, o) := lastLevel ω low sch f' cm k.plain.opening
  ⟨blinded.inner, blinded.split.message, folds, last, word, os.tail ++ [o]⟩

/-! ### The verifier's replay -/

/-- The messages before the inner row in the core's form. -/
abbrev PreAt := (Fin 4 → Fin 128 → F) × (Fin 2 → Fin (exposedCount S) → F) × (Fin 2 → Fin (words0 S) → Wide F) ×
  (Fin 2 → Fin (pad0 S) → Wide F) × (Fin 2 → F × F) × (Fin 2 → Above Digest F)

/-- **Repetition r's covered messages from the core's**: the masked claims' slices, the region claims' public ones, the
    covered numbers at their pads, and the opening from T' on. -/
def messagesAt (r : Fin 2) (pre : PreAt (F := F) (Digest := Digest) S) : MaskedMessages Digest F F S :=
  let (sHat, masked, _, ybar, _, lig) := pre
  let pub := slicesAt lagrange skip pinned packing S sl c r (publicTable S)
  let said0 : Said F := (⟨0, 0⟩, ⟨0, 0⟩)
  let template : MaskedMessages Digest F F S :=
    ⟨⟨fun _ => 0, fun _ => 0, fun _ => (0, 0), 0, 0⟩, ⟨fun _ => (0, 0), fun _ => 0⟩,
      ⟨fun k v => if h : k.val < 2 then sHat ⟨2 * r.val + k.val, by omega⟩ v else pub k v⟩,
      ⟨0, said0, List.replicate (firstLanes S.m - 1) said0, ⟨⟨0, 0⟩, ⟨0, 0⟩, (lig r).blinded, List.ofFn (ybar r)⟩,
        (lig r).after, (lig r).folds, (lig r).last, (lig r).word⟩⟩
  template.over (fun s _ => exposedAt (masked r) s.index) id

/-- The inner argument's c of repetition r, from the core's covered numbers. -/
def repeatedAt (r : Fin 2) (pre : PreAt (F := F) (Digest := Digest) S) : F := exposedAt (pre.2.1 r) (Slot.c : Slot S).index

/-- The batched inner row the verifier replays from a repetition's covered messages, the inner argument's c and the
    triple's openings ρ, σ. -/
def replayOf (k : MaskedCoins F S) (m : MaskedMessages Digest F F S) (c' : F) (ρσ : F × F) : Affine F (padCount S) :=
  let (b, _, rows) := maskedFront lagrange skip pinned packing S (link S c.points) m c' k.plain
  let hand := handOver (laneClaim b.total (read m).opening k.plain.opening) (read m).opening.handOver k.pair
  batchRows ((rows ++ hand) ++ tripleRows (S := S) k.inner.sacrifice ρσ.1 ρσ.2) k.inner.batch

/-- **The verifier's replay of repetition r's batched inner row**, from the messages before it. -/
def replayAt (r : Fin 2) (pre : PreAt (F := F) (Digest := Digest) S) : Affine F (padCount S) :=
  replayOf lagrange skip pinned packing S c (c.rep r) (messagesAt lagrange skip pinned packing S sl c r pre)
    (repeatedAt S r pre) (pre.2.2.2.2.1 r)

/-! ### The table -/

variable (M : Hm96Leaf leaf saltBits)

/-- Level 0's code at row p: column c's coefficient, and padding coefficient j's. -/
def code0 (p : ℕ) (col : ℕ) : F := xhat ω (svTable ω ((hiddenLevel0 S.m).cols + 1)) (hiddenLevel0 S.m).cols p col
def padCode0 (p : ℕ) (j : ℕ) : F :=
  let lv := hiddenLevel0 S.m
  let sv := svTable ω (lv.cols + 1)
  xhat ω sv (lv.cols + 1) p j * (padding + (whats ω sv p (lv.cols + 1)).getD lv.cols 0)

/-- A level-0 column's words, the lanes' then the extra lanes'. -/
def column0 {n : ℕ} (col : (Fin n → F) × (Fin 2 → Fin 2 → F)) : List Word :=
  (List.ofFn col.1 ++ [col.2 0 0, col.2 0 1, col.2 1 0, col.2 1 1]).map packing.bit

/-- **Masked Flock's session at statement constraints `S`, slot `sl` and coins `c` as one table of the zero-knowledge
    core.** The witness is the encoded table; K is the wide numbers; the salts are bit vectors and an ideal leaf's seed a
    digest's worth of hm96 group with a salt. -/
def tableAt : FlockSoundness.ZK.Table F (Wide F) (Table S) (SaltBits saltBits) (M.B × SaltBits saltBits) Digest
    (Fin (aboveTapeLength saltBits S.m) → ZMod 2) (Above Digest F) where
  nMask := maskWords S sl
  nC := 4
  nR := 2 * (2 * S.regions.length)
  nL := lanes0 S
  L := words0 S
  tpad := pad0 S
  nS := (c.opened0 low).length
  nU := (c.hidden0 low).length
  nE := exposedCount S
  nQ := innerQueries
  nPU := 2 ^ innerDepth (padCount S) - innerQueries
  nPad := innerPadding
  embed := ofERing
  eqw i x := eqAt (((c.rep (maskedClaim S i).1).maskPoints pinned).getD (maskedClaim S i).2.val fun _ => 0)
    ((sl.words S).getD x.val 0)
  nu w i := slicesAt lagrange skip pinned packing S sl c (maskedClaim S i).1 w (maskedClaim S i).2
  sReg w i := slicesAt lagrange skip pinned packing S sl c (regionClaim' S i).1 w (regionClaim' S i).2
  pubReg i := slicesAt lagrange skip pinned packing S sl c (regionClaim' S i).1 (publicTable S) (regionClaim' S i).2
  lanes w u l col := packed packing.pack (⟨filledAt S sl w u, []⟩ : Witness S) (col.val * lanes0 S + l.val)
  E q col := code0 ω S ((c.opened0 low).getD q.val 0) col.val
  Gp q j := padCode0 ω padding S ((c.opened0 low).getD q.val 0) j.val
  rbar r l := eqList (c.rep r).plain.opening.lanes0 l.val
  ρ r i := if i.val = 0 then (c.rep r).pair.1 else (c.rep r).pair.2
  vals r w u vis i :=
    let (m, c') := clearRun lagrange skip pinned packing ω padding node leaf saltBits low S c r (filledAt S sl w u)
      (blindsAt S vis)
    m.at c' i.val
  ia := ⟨(Slot.a : Slot S).index.val, by simp only [exposedCount, Slot.index, padCount]; omega⟩
  ib := ⟨(Slot.b : Slot S).index.val, by simp only [exposedCount, Slot.index, padCount]; omega⟩
  ζ r := (c.rep r).inner.sacrifice
  β r := (c.rep r).inner.β
  lig r y hi := aboveAt lagrange skip pinned packing ω node leaf saltBits low S c r y hi
  lam r pre i := (replayAt lagrange skip pinned packing S sl c r pre).coeff ⟨padNat S i, padNat_lt S i⟩
  theta r pre := -(replayAt lagrange skip pinned packing S sl c r pre).const
  Ch r k i := point ((c.shown low r).getD k.val 0) ^ padNat S i
  Cp r k j := point ((c.shown low r).getD k.val 0) ^ (padCount S + j.val)
  leaf0 col y := leaf (column0 packing col) y.bits
  leafP col y := leaf [packing.bit col.1, packing.bit col.2] y.bits
  leafT τ y := tauLeaf (packing.bit τ) y.bits
  ideal s := M.H (s.1, M.cs s.2)

/-- **hm96's form of the table's leaves** and its two codes at the positions nobody opens. -/
def hm96At : (tableAt lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M).Hm96 M.C where
  My := M.My
  cs := M.cs
  H := M.H
  dig0 col := M.dig (column0 packing col)
  digP col := M.dig [packing.bit col.1, packing.bit col.2]
  leaf0_eq col y := M.leaf_eq (column0 packing col) y
  leafP_eq col y := M.leaf_eq [packing.bit col.1, packing.bit col.2] y
  ideal_eq _ _ := rfl
  EU q col := code0 ω S ((c.hidden0 low).getD q.val 0) col.val
  GpU q j := padCode0 ω padding S ((c.hidden0 low).getD q.val 0) j.val
  ChU r k i := point ((c.unshown low r).getD k.val 0) ^ padNat S i
  CpU r k j := point ((c.unshown low r).getD k.val 0) ^ (padCount S + j.val)

end table

end Constructions.FlockTyped
