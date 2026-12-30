import constructions.FlockTyped.Zerocheck
import constructions.FlockTyped.OpeningProver
import constructions.FlockTyped.RingSwitch
import constructions.FlockTyped.Link
import constructions.Common.Response
import security.Definitions.Argument
import security.Definitions.Finite

/-! What Flock's knowledge soundness reads of a run: a repetition's front, the entries an opening opens, the
    transcripts of a run that may stop, the extractor that reruns it and fills level 0's word, and the three events
    the proofs tree bounds apart. -/
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Verity.Security Common

variable {E : Type} [Add E] [Mul E] [OfNat E 0] [OfNat E 1] [Inv E] [Extension E]
  (lagrange : E → Fin 64 → E) (skip : SkipDomain E) (pinned : Fin 7 → E) (packing : Packing E)
  (ω : Nat → E) {Digest : Type} (node : Digest → Digest → Digest) (leaf : List Word → List Bool → Digest)
  (saltBits : Nat) (low : E → Nat)

/-! ## A repetition's front, and its opening's levels -/

/-- The claims the ring switch takes, in order: lincheck's, zerocheck's c, the link claims. -/
def gather {A : Type} {S : Constraints} (ab c : Claim E A S) (links : Fin (2 * S.regions.length) → Claim E A S)
    (i : Fin S.claims) : Claim E A S :=
  if h : i.val < 2 then (if i.val = 0 then ab else c)
  else links ⟨i.val - 2, by have := i.isLt; unfold Constraints.claims at this; omega⟩

/-- **The front** of a repetition at the link claims: its first three checks, which give the batched claim the
    opening takes, the equations and the product. -/
def front {A : Type} [Sent E A] (S : Constraints) (links : Fin (2 * S.regions.length) → Claim E A S)
    (m : RepetitionResponse Digest E A S) (c : RepetitionCoins E S) : Batched E A S × List (Equation A) × Product A :=
  let (ev, p) := checkZerocheck skip pinned S m.zerocheck c.zerocheck
  let (ab, e₂) := checkLincheck lagrange S ev m.lincheck c.lincheck
  let (b, e₃) := checkRingSwitch packing S (gather ab (ev.cClaim lagrange) links) m.ringSwitch c.ringSwitch
  (b, e₂ ++ e₃, p)

/-- Each level of an opening with its cap and its queries' positions, level 0 first, as the check reads them. -/
def levelsOf (S : Constraints) (cap : List Digest) (b : Batched E E S) (r : OpeningResponse Digest E)
    (c : OpeningCoins E) (o : Openings Digest) : List (Level × List Digest × List Nat) :=
  (checkFrom ω packing.pack low (schedule S.m) S cap b.sums r.folds r.last r.word c o
    (begin b.total r.value r.first c.point c.batch)).2.2

theorem checkOpening_levels [DecidableEq Digest] (S : Constraints) (cap : List Digest) (b : Batched E E S)
    (r : OpeningResponse Digest E) (c : OpeningCoins E) (o : Openings Digest) :
    (checkOpening ω packing.pack low node leaf saltBits S cap b r c o).2 =
      ((checkFrom ω packing.pack low (schedule S.m) S cap b.sums r.folds r.last r.word c o
        (begin b.total r.value r.first c.point c.batch)).2.1 &&
        opened node leaf saltBits (fun _ lv => 2 ^ lv.lanes) (levelsOf packing ω low S cap b r c o) o) := rfl

/-! ## The entries an opening opens -/

/-- One opened entry: its level, the level's parameters and cap, the position, and the row, salt and path sent. -/
structure Entry (Digest : Type) where
  (level : Nat) (lv : Level) (cap : List Digest) (pos : Nat) (row : List Word) (salt : List Bool) (path : List Digest)

/-- Every entry of the openings `o` at the levels `levels`, level by level. -/
def entries (levels : List (Level × List Digest × List Nat)) (o : Openings Digest) : List (Entry Digest) :=
  levels.zipIdx.flatMap fun ((lv, cap, pos), l) =>
    let q := o.getD l ⟨[], [], []⟩
    (pos.zip (q.rows.zip (q.salts.zip q.paths))).map fun (p, row, salt, path) => ⟨l, lv, cap, p, row, salt, path⟩

/-- An entry's path climbs to its cap, as `opened` checks it. -/
def Entry.opens [DecidableEq Digest] (e : Entry Digest) : Bool :=
  Constructions.FlockTyped.opens node leaf saltBits e.cap e.lv.cap e.lv.d (2 ^ e.lv.lanes) e.pos e.row e.salt e.path

/-- Repetition w of a response, of coins, and its openings (w = 0 the first). -/
def SessionResponse.rep {S : Constraints} (m : SessionResponse Digest E E S) (w : Fin 2) : RepetitionResponse Digest E E S :=
  if w = 0 then m.first else m.second
def SessionResponse.opened {S : Constraints} (m : SessionResponse Digest E E S) (w : Fin 2) : Openings Digest :=
  if w = 0 then m.openings.1 else m.openings.2
def SessionCoins.rep {S : Constraints} (c : SessionCoins E S) (w : Fin 2) : RepetitionCoins E S :=
  if w = 0 then c.first else c.second

/-- **A transcript**: the coins, and the prover's response on them, none where the prover stopped or sent a message
    that does not read. -/
abbrev RunTranscript (S : Constraints) := SessionCoins E S × Option (SessionResponse Digest E E S)

/-- Repetition w's entries in a transcript, at the levels its check reads; none without a response. -/
def repEntries (S : Constraints) (t : RunTranscript (E := E) (Digest := Digest) S) (w : Fin 2) : List (Entry Digest) :=
  match t.2 with
  | none => []
  | some m =>
    let b := (front lagrange skip pinned packing S (fun i => (link S t.1.points i).lift) (m.rep w) (t.1.rep w)).1
    entries (levelsOf packing ω low S m.root b (m.rep w).opening (t.1.rep w).opening (m.opened w)) (m.opened w)

/-- Both repetitions' entries in a transcript. -/
def sessionEntries (S : Constraints) (t : RunTranscript (E := E) (Digest := Digest) S) : List (Entry Digest) :=
  repEntries lagrange skip pinned packing ω low S t 0 ++ repEntries lagrange skip pinned packing ω low S t 1
local notation "entriesOf" => sessionEntries lagrange skip pinned packing ω low

/-! ## The extractor -/

/-- Rerun on each coins in order, then answer from the transcripts. -/
def rerunAll {C T W : Type} : List C → (List T → Option W) → Extractor C T W
  | [], answer => .output (answer [])
  | c :: cs, answer => .rerun c fun t => rerunAll cs fun ts => answer (t :: ts)

instance instDecidableSatisfies (S : Constraints) (z : Table S) : Decidable (Satisfies S z) := by
  unfold Satisfies Region.At; infer_instance

/-- **Level 0's word from the reruns**: at each position, the row of the first level-0 entry of any rerun whose path
    climbs to its cap; none where no rerun opened the position. -/
def fill [DecidableEq Digest] (S : Constraints) (ts : List (RunTranscript (E := E) (Digest := Digest) S)) (q : Nat) :
    Option (List Word) :=
  ((ts.flatMap fun t => (entriesOf S t).filter fun e => e.level == 0 && e.opens node leaf saltBits).find?
    (·.pos == q)).map (·.row)

/-- The filled word, empty rows where no rerun opened. -/
def filled [DecidableEq Digest] (S : Constraints) (ts : List (RunTranscript (E := E) (Digest := Digest) S)) :
    Nat → List Word :=
  fun q => (fill lagrange skip pinned packing ω node leaf saltBits low S ts q).getD []
local notation "fillOf" => fill lagrange skip pinned packing ω node leaf saltBits low
local notation "filledOf" => filled lagrange skip pinned packing ω node leaf saltBits low

/-- **The extractor**: rerun the prover on the seed's coins, fill level 0's word, list-decode it (`decodeList`, the
    tables whose level-0 codewords are within the radius), and decode the first listed table that satisfies the
    constraints. -/
def extractor [DecidableEq Digest] {W : Type} (S : Constraints) (decodeList : (Nat → List Word) → List (Table S))
    (decode : Table S → W) (seed : List (SessionCoins E S)) :
    Extractor (SessionCoins E S) (RunTranscript (E := E) (Digest := Digest) S) W :=
  rerunAll seed fun ts => ((decodeList (filledOf S ts)).find? fun z => decide (Satisfies S z)).map decode

/-- Row q of level 0's codeword of table z, as the honest commitment's. -/
def codeword (S : Constraints) (z : Table S) (q : Nat) : List Word :=
  codeRow ω packing.bit ((schedule S.m).getD 0 noLevel) (packed packing.pack (⟨z, []⟩ : Witness S)) q

/-- **The list decoder lists every table within the radius**: every table whose level-0 codeword differs from the
    word w at no more than `radius` of level 0's positions is in `decodeList w`. -/
def ListComplete (S : Constraints) (radius : Nat) (decodeList : (Nat → List Word) → List (Table S)) : Prop :=
  ∀ (w : Nat → List Word) (z : Table S),
    hits (List.range (2 ^ ((schedule S.m).getD 0 noLevel).d)) (fun q => w q ≠ codeword packing ω S z q) ≤ radius →
      z ∈ decodeList w

/-! ## The three events the proofs tree bounds apart -/

/-- **Lost**: the fresh run opens, path verifying, a level-0 position no rerun opened. -/
def Lost [DecidableEq Digest] (S : Constraints) (ts : List (RunTranscript (E := E) (Digest := Digest) S))
    (t : RunTranscript (E := E) (Digest := Digest) S) : Prop :=
  ∃ e ∈ entriesOf S t, e.level = 0 ∧ e.opens node leaf saltBits = true ∧ fillOf S ts e.pos = none

/-- **Broken**: the fresh run opens, path verifying, a level-0 position to a row other than the reruns' filled one:
    two verifying openings of one position under one cap, a collision. -/
def Broken [DecidableEq Digest] (S : Constraints) (ts : List (RunTranscript (E := E) (Digest := Digest) S))
    (t : RunTranscript (E := E) (Digest := Digest) S) : Prop :=
  ∃ e ∈ entriesOf S t, e.level = 0 ∧ e.opens node leaf saltBits = true ∧ ∃ r, fillOf S ts e.pos = some r ∧ r ≠ e.row

/-- **Unbound** at `words` (a word per repetition and level; the proofs tree takes the plurality word): the fresh run
    opens, path verifying, a position of a level above 0 to a row off that level's word. Not a collision. -/
def Unbound [DecidableEq Digest] (S : Constraints) (words : Fin 2 → Nat → Nat → List Word)
    (t : RunTranscript (E := E) (Digest := Digest) S) : Prop :=
  ∃ w, ∃ e ∈ repEntries lagrange skip pinned packing ω low S t w, e.level ≠ 0 ∧ e.opens node leaf saltBits = true ∧
    e.row ≠ words w e.level e.pos

end Constructions.FlockTyped
