import constructions.FlockTyped.Session

/-! Flock's knowledge soundness restated on the run of any prover: the run, the extractor that reruns it and fills
    level 0's word, the three event counts the proofs tree bounds apart, and the headline with its error in counts. -/
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Verity.Security Common

variable {Op : Nat → Type} {Blind : Type} {width : Nat} (D : CircuitDescription Op)
  (eval : ∀ {n}, Op n → Bits n → Bool) (commit : Commitment Blind width)
  (constraints : CircuitStatement D commit → Constraints)
  (decode : (s : CircuitStatement D commit) → Table (constraints s) → Opening D (Blind := Blind))

variable {E : Type} [Add E] [Mul E] [OfNat E 0] [OfNat E 1] [Inv E] [Extension E]
  (lagrange : E → Fin 64 → E) (skip : SkipDomain E) (pinned : Fin 7 → E) (packing : Packing E)
  (ω : Nat → E) {Digest : Type} (node : Digest → Digest → Digest) (leaf : List Word → List Bool → Digest)
  (saltBits : Nat) (low : E → Nat)

/-! ## A repetition's front, and its opening's levels -/

/-- **The front** of a repetition at the link claims: its first three checks, which give the batched claim the
    opening takes, the equations and the product. `checkRepetition` is the opening's check on it (`check_front`). -/
def front (S : Constraints) (links : Fin (2 * S.regions.length) → Claim E E S) (m : RepetitionResponse Digest E E S)
    (c : RepetitionCoins E S) : Batched E E S × List (Equation E) × Product E :=
  let (ev, p) := checkZerocheck skip pinned S m.zerocheck c.zerocheck
  let (ab, e₂) := checkLincheck lagrange S ev m.lincheck c.lincheck
  let (b, e₃) := checkRingSwitch packing S (gather ab (ev.cClaim lagrange) fun i => (links i).lift) m.ringSwitch
    c.ringSwitch
  (b, e₂ ++ e₃, p)

theorem check_front [DecidableEq Digest] (S : Constraints) (r : List Digest)
    (links : Fin (2 * S.regions.length) → Claim E E S) (m : RepetitionResponse Digest E E S) (c : RepetitionCoins E S) :
    checkRepetition lagrange skip pinned packing ω node leaf saltBits low S r (fun i => (links i).lift) m c =
      (checkOpening ω packing.pack low node leaf saltBits S r (front lagrange skip pinned packing S links m c).1
        m.opening c.opening, (front lagrange skip pinned packing S links m c).2) := rfl

/-- Each level of an opening with its cap and its queries' positions, level 0 first, as the check reads them. -/
def levelsOf (S : Constraints) (cap : List Digest) (b : Batched E E S) (r : OpeningResponse Digest E)
    (c : OpeningCoins E) (o : Openings Digest) : List (Level × List Digest × List Nat) :=
  (checkFrom ω packing.pack low (schedule S.m) S cap b r c o (begin b.total r.value r.first c.point c.batch)).2.2

theorem checkOpening_levels [DecidableEq Digest] (S : Constraints) (cap : List Digest) (b : Batched E E S)
    (r : OpeningResponse Digest E) (c : OpeningCoins E) (o : Openings Digest) :
    (checkOpening ω packing.pack low node leaf saltBits S cap b r c o).2 =
      ((checkFrom ω packing.pack low (schedule S.m) S cap b r c o (begin b.total r.value r.first c.point c.batch)).2.1 &&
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

/-- A transcript: the coins, and the prover's response on them. -/
abbrev Transcript (S : Constraints) := SessionCoins E S × SessionResponse Digest E E S

/-- Both repetitions' entries in a transcript, at the levels its check reads. -/
def sessionEntries (S : Constraints) (t : Transcript (E := E) (Digest := Digest) S) : List (Entry Digest) :=
  let one (m : RepetitionResponse Digest E E S) (c : RepetitionCoins E S) (o : Openings Digest) :=
    entries (levelsOf packing ω low S t.2.root (front lagrange skip pinned packing S (link S t.1.points) m c).1
      m.opening c.opening o) o
  one t.2.first t.1.first t.2.openings.1 ++ one t.2.second t.1.second t.2.openings.2
local notation "entriesOf" => sessionEntries lagrange skip pinned packing ω low

/-! ## The run of any prover -/

/-- **What the proof needs of any prover's run.** `respond` is its response as a function of the coins; `Ordered` is
    the order law inside a repetition (messages up to a turn read only the coins before it), the typed
    conversation's, which this structure takes as a parameter. The root precedes every coin; the first repetition's
    messages precede the second's coins. Used: `root_first` by the opening and the extraction (one cap for the fresh
    run and the reruns); `first_before` by the product of the repetitions; `ordered_first`, `ordered_second` by the
    front and the opening, each at fixed earlier coins. -/
structure Run (S : Constraints) (Ordered : (RepetitionCoins E S → RepetitionResponse Digest E E S) → Prop) where
  respond : SessionCoins E S → SessionResponse Digest E E S
  root : List Digest
  root_first : ∀ c, (respond c).root = root
  first_before : ∀ p r₁ r₂ r₂', (respond ⟨p, r₁, r₂⟩).first = (respond ⟨p, r₁, r₂'⟩).first
  ordered_first : ∀ p r₂, Ordered fun r₁ => (respond ⟨p, r₁, r₂⟩).first
  ordered_second : ∀ p r₁, Ordered fun r₂ => (respond ⟨p, r₁, r₂⟩).second

/-! ## The extractor -/

/-- Rerun on each coins in order, then answer from the transcripts. -/
def rerunAll {C T W : Type} : List C → (List T → Option W) → Extractor C T W
  | [], answer => .output (answer [])
  | c :: cs, answer => .rerun c fun t => rerunAll cs fun ts => answer (t :: ts)

instance instDecidableSatisfies (S : Constraints) (z : Table S) : Decidable (Satisfies S z) := by
  unfold Satisfies Region.At; infer_instance

/-- **Level 0's word from the reruns**: at each position, the row of the first level-0 entry of any rerun whose path
    climbs to its cap; none where no rerun opened the position. -/
def fill [DecidableEq Digest] (S : Constraints) (ts : List (Transcript (E := E) (Digest := Digest) S)) (q : Nat) :
    Option (List Word) :=
  ((ts.flatMap fun t => (entriesOf S t).filter fun e => e.level == 0 && e.opens node leaf saltBits).find?
    (·.pos == q)).map (·.row)

/-- The filled word, empty rows where no rerun opened. -/
def filled [DecidableEq Digest] (S : Constraints) (ts : List (Transcript (E := E) (Digest := Digest) S)) :
    Nat → List Word :=
  fun q => (fill lagrange skip pinned packing ω node leaf saltBits low S ts q).getD []
local notation "fillOf" => fill lagrange skip pinned packing ω node leaf saltBits low
local notation "filledOf" => filled lagrange skip pinned packing ω node leaf saltBits low

/-- **The extractor**: rerun the prover on the seed's coins, fill level 0's word, list-decode it (`decodeList`, the
    tables whose level-0 codewords are within the radius), and decode the first listed table that satisfies the
    constraints. -/
def extractor [DecidableEq Digest] (decodeList : (s : CircuitStatement D commit) → (Nat → List Word) →
    List (Table (constraints s))) (s : CircuitStatement D commit) (seed : List (SessionCoins E (constraints s))) :
    Extractor (SessionCoins E (constraints s)) (Transcript (E := E) (Digest := Digest) (constraints s))
      (Opening D (Blind := Blind)) :=
  rerunAll seed fun ts =>
    ((decodeList s (filledOf (constraints s) ts)).find? fun z => decide (Satisfies (constraints s) z)).map (decode s)

/-- Row q of level 0's codeword of table z, as the honest commitment's. -/
def codeword (S : Constraints) (z : Table S) (q : Nat) : List Word :=
  codeRow ω packing.bit ((schedule S.m).getD 0 ⟨0, 0, 0, 0⟩) (packed packing.pack (⟨z, []⟩ : Witness S)) q

/-- **The list decoder lists every table within the radius**: every table whose level-0 codeword differs from the
    word w at no more than `radius` of level 0's positions is in `decodeList w`. -/
def ListComplete (S : Constraints) (radius : Nat) (decodeList : (Nat → List Word) → List (Table S)) : Prop :=
  ∀ (w : Nat → List Word) (z : Table S),
    hits (List.range (2 ^ ((schedule S.m).getD 0 ⟨0, 0, 0, 0⟩).d)) (fun q => w q ≠ codeword packing ω S z q) ≤ radius →
      z ∈ decodeList w

/-! ## The three events the proofs tree bounds apart -/

/-- **Lost**: the fresh run opens, path verifying, a level-0 position no rerun opened. -/
def Lost [DecidableEq Digest] (S : Constraints) (ts : List (Transcript (E := E) (Digest := Digest) S))
    (t : Transcript (E := E) (Digest := Digest) S) : Prop :=
  ∃ e ∈ entriesOf S t, e.level = 0 ∧ e.opens node leaf saltBits = true ∧ fillOf S ts e.pos = none

/-- **Broken**: the fresh run opens, path verifying, a level-0 position to a row other than the reruns' filled one:
    two verifying openings of one position under one cap, a collision. -/
def Broken [DecidableEq Digest] (S : Constraints) (ts : List (Transcript (E := E) (Digest := Digest) S))
    (t : Transcript (E := E) (Digest := Digest) S) : Prop :=
  ∃ e ∈ entriesOf S t, e.level = 0 ∧ e.opens node leaf saltBits = true ∧ ∃ r, fillOf S ts e.pos = some r ∧ r ≠ e.row

/-- **Unbound** at `words` (a word per level and cap; the proofs tree takes the plurality word): the fresh run opens,
    path verifying, a position of a level above 0 to a row off that level's word at its cap. Not a collision. -/
def Unbound [DecidableEq Digest] (S : Constraints) (words : Nat → List Digest → Nat → List Word)
    (t : Transcript (E := E) (Digest := Digest) S) : Prop :=
  ∃ e ∈ entriesOf S t, e.level ≠ 0 ∧ e.opens node leaf saltBits = true ∧ e.row ≠ words e.level e.cap e.pos

/-! ## The headline -/

/-- The prover's transcripts: the fresh run's, and the reruns' on the seed. -/
def Run.fresh {S : Constraints} {O : (RepetitionCoins E S → RepetitionResponse Digest E E S) → Prop} (P : Run S O)
    (c : SessionCoins E S) : Transcript (E := E) (Digest := Digest) S := (c, P.respond c)
def Run.reruns {S : Constraints} {O : (RepetitionCoins E S → RepetitionResponse Digest E E S) → Prop} (P : Run S O)
    (k : List (SessionCoins E S)) : List (Transcript (E := E) (Digest := Digest) S) := k.map P.fresh

namespace Soundness

/-- Each phase's error, a count over its own draws: the link points', or one repetition's coins. -/
structure Errors where (link zerocheck lincheck ringSwitch opening : Nat)

/-- **The error's shape** over L link points, R coins of one repetition, K seeds and lists of at most `list` tables:
    the link's at each listed table times both repetitions' coins, plus one repetition's error (its front's at each
    listed table, plus its opening's) times the other's at each link point, all times the seeds. -/
def Errors.bound (e : Errors) (L R K list : Nat) : Nat :=
  (list * e.link * R ^ 2 + (list * (e.zerocheck + e.lincheck + e.ringSwitch) + e.opening) ^ 2 * L) * K

/-- The draws: link points, both repetitions' coins, and the extractor's seed, a list of coins for its reruns. -/
def sessionDraws {S : Constraints} (points : List (LinkPoints E S)) (coins : List (RepetitionCoins E S))
    (seeds : List (List (SessionCoins E S))) : List (SessionCoins E S × List (SessionCoins E S)) :=
  (Transfer.pairs (Transfer.pairs points (Transfer.pairs coins coins)) seeds).map
    fun ((p, r₁, r₂), k) => (⟨p, r₁, r₂⟩, k)

variable (Ordered : ∀ S : Constraints, (RepetitionCoins E S → RepetitionResponse Digest E E S) → Prop)

/-- **Knowledge soundness** on the run of any prover (`Run`), against the extractor `extractor`: for every choice of
    the words above level 0, the draws on which Flock accepts and the extractor finds no opening of the statement
    number at most `Errors.bound`, plus the draws on which the run is broken, unbound at those words, or lost. -/
def KnowledgeSoundness [DecidableEq E] [DecidableEq Digest] (s : CircuitStatement D commit)
    (points : List (LinkPoints E (constraints s))) (coins : List (RepetitionCoins E (constraints s)))
    (seeds : List (List (SessionCoins E (constraints s))))
    (efficient : (Unit → List (SessionCoins E (constraints s)) → Extractor (SessionCoins E (constraints s))
      (Transcript (E := E) (Digest := Digest) (constraints s)) (Opening D (Blind := Blind))) → Prop)
    (e : Errors) (list : Nat) : Prop :=
  let S := constraints s
  let draws := sessionDraws points coins seeds
  KnowledgeSound (Statement := Unit) (Prover := Run S (Ordered S)) (fun _ a => Relation D eval commit s a) id
    (fun P c _ => P.fresh c)
    (fun _ t => flock (lagrange := lagrange) (skip := skip) (pinned := pinned) (packing := packing) (ω := ω)
      (node := node) (leaf := leaf) (saltBits := saltBits) (low := low) (D := D) (commit := commit)
      (constraints := constraints) s t.2 t.1 = true) efficient
    (fun P _ event => ∀ words, hits draws event ≤ e.bound points.length coins.length seeds.length list +
      hits draws (fun d => Broken lagrange skip pinned packing ω node leaf saltBits low S (P.reruns d.2) (P.fresh d.1)) +
      hits draws (fun d => Unbound lagrange skip pinned packing ω node leaf saltBits low S words (P.fresh d.1)) +
      hits draws (fun d => Lost lagrange skip pinned packing ω node leaf saltBits low S (P.reruns d.2) (P.fresh d.1)))

end Soundness
end Constructions.FlockTyped
