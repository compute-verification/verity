module

public import Proofs.Constructions.FlockTyped.SoundSkeleton

/-! The opening's soundness (`OpeningSound`) from one count per step of its levels (`opening_sound`). Each step is
named by the claim the check holds after it and an invariant on it: every table near the level's word is off the
claim (`Doomed`), its sum against the weight the honest prover's front carries (`weightAt`). Level 0's sample starts
it; each level's lanes keep it and fold the word (`Folds`); the next table's samples leave at most one table on the
claim, none a fold (`Sampled`); the queries and their batch doom the next level; the last level's queries doom the last
word (`LastDoomed`), which the last equation then contradicts. -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Verity.Security Common

variable {E : Type} [Add E] [Mul E] [OfNat E 0] [OfNat E 1] [Inv E] [Extension E]
  (lagrange : E → Fin 64 → E) (skip : SkipDomain E) (pinned : Fin 7 → E) (packing : Packing E)
  (ω : Nat → E) {Digest : Type} (node : Digest → Digest → Digest) (leaf : List Word → List Bool → Digest)
  (saltBits : Nat) (low : E → Nat)

/-! ## The levels' words and codewords -/

/-- Level l of the schedule at m, as the check reads it. -/
def levelOf (m l : Nat) : Level := (schedule m).getD l noLevel

/-- The index of the last level: as many levels are below it. -/
def lastIndex (m : Nat) : Nat := (schedule m).length - 1

/-- Level l's word: level 0's `w₀`, a level above it its word. -/
def wordAt (w₀ : Nat → List Word) (ws : Nat → Nat → List Word) (l : Nat) : Nat → List Word :=
  if l = 0 then w₀ else ws l

/-- **Near**: table g's codeword at the level differs from the word at no more than `rad` of the level's positions. -/
def Near (lv : Level) (rad : Nat) (word : Nat → List Word) (g : Nat → E) : Prop :=
  hits (List.range (2 ^ lv.d)) (fun p => word p ≠ codeRow ω packing.bit lv g p) ≤ rad

/-- **ListSize**, a `Prop` still to be proved: at each level l up to the last, the tables near any word within
    `rad l`, distinct on the level's entries, number at most `L l` (the list-decoding bound of the level's code at its
    radius). -/
def ListSize (S : Constraints) (rad L : Nat → Nat) : Prop :=
  ∀ l ≤ lastIndex S.m, ∀ (word : Nat → List Word) (gs : List (Nat → E)),
    gs.Pairwise (fun g g' => ∃ i < 2 ^ ((levelOf S.m l).cols + (levelOf S.m l).lanes), g i ≠ g' i) →
    (∀ g ∈ gs, Near packing ω (levelOf S.m l) (rad l) word g) → gs.length ≤ L l

/-- A row's lanes folded at the coins, one number of K: what the queries' sum reads of the row (`enforced`). -/
def rowFold (rounds : List (Wide E)) (row : List Word) : Wide E :=
  row.zipIdx.foldl (fun acc (w, l) => acc + eqList rounds l * packing.pack w) (0 : Wide E)

/-- A table of E read as numbers of K: number y is entries 2y and 2y + 1 (`splitOf` inverted). -/
def unsplit (u : Nat → E) (y : Nat) : Wide E := ⟨u (2 * y), u (2 * y + 1)⟩

/-- Position p of the level's codeword of the numbers of K the table u splits into: what the queries' weight
    (`consistency`) reads of u at one query at p. -/
def encodeAt (lv : Level) (u : Nat → E) (p : Nat) : Wide E :=
  (List.range (2 ^ lv.cols)).foldl
    (fun acc c => acc + unsplit u c * Wide.ofE (xhat ω (svTable ω (lv.cols + 1)) lv.cols p c)) (0 : Wide E)

/-! ## The weight the claim is about -/

/-- The front with the table g: its words the numbers g gives, its size and weight the front's. -/
def Front.withTable (f : Front E) (g : Nat → E) : Front E := { f with word := Wide.ofE ∘ g }

/-- The out-of-domain samples' weights joined to the front's: eq at each point, at its batching coin. -/
def Front.sampled (f : Front E) (samples : List (List E × E)) : Front E :=
  samples.foldl (fun f (z, β) => f.join (fun y => Wide.ofE (eqList z y)) β) f

/-- **A level's close on the weight**, below the last: its lanes, the last one splitting; its samples' weights; its
    queries' (`consistency`) at their batching coin; as the honest prover's front carries it (`foldLevel`). -/
def Front.close (lv : Level) (f : Front E) (fc : FoldCoins E) : Front E :=
  ((f.rounds true fc.rounds).1.sampled fc.samples).join
    (consistency ω lv (positions low lv fc.query.queries) fc.query.alpha) fc.query.batch

/-- Level l's coins below the last. -/
def foldCoinsAt (c : OpeningCoins E) (l : Nat) : FoldCoins E := c.folds.getD l ⟨[], [], ⟨[], [], 0⟩⟩

/-- Level l's messages below the last. -/
def foldMessagesAt (r : OpeningResponse Digest E) (l : Nat) : Fold Digest E := r.folds.getD l ⟨[], [], [], (0, 0)⟩

/-- **The weight before level l's lanes**: level 0's start (`firstFront`: the basis, level 0's sample at its batching
    coin), then each level's close. Its words are none of the prover's: the invariants put a table on it. -/
def weightAt (S : Constraints) (b : Batched E E S) (c : OpeningCoins E) (k : Nat)
    (atLevel : Nat → Level := levelOf S.m) : Front E :=
  match k with
  | 0 => (firstFront S (fun _ => 0) b c).1
  | l + 1 => (weightAt S b c l atLevel).close ω low (atLevel l) (foldCoinsAt c l)

/-! ## The claim the check holds after each step -/

/-- The state at a level boundary under any schedule and initial claim. -/
def beforeLevel (sch : List Level) (initial : Wide E × Said E) (r : OpeningResponse Digest E)
    (c : OpeningCoins E) (o : Openings Digest) (k : Nat) : Carried E E :=
  (((List.range (sch.length - 1)).zip (r.folds.zip c.folds)).take k).foldl
    (fun s (l, f, fc) => (level packing.pack low l (sch.getD l noLevel) f fc (o.getD l ⟨[], [], []⟩) s).1)
    ⟨initial, [], [⟨c.point, c.batch, none⟩], []⟩

/-- **The check's state before level l**: level 0's start, then the levels below l, as `checkFrom` folds them. -/
def carriedAt (S : Constraints) (b : Batched E E S) (r : OpeningResponse Digest E) (c : OpeningCoins E)
    (o : Openings Digest) (k : Nat) : Carried E E :=
  beforeLevel packing low (schedule S.m) (begin b.total r.value r.first c.point c.batch).claim r c o k

/-- Level l's lane messages and coins: a fold's below the last, the last level's at it. -/
def laneMessages (S : Constraints) (r : OpeningResponse Digest E) (l : Nat) : List (Said E) :=
  if l < lastIndex S.m then (foldMessagesAt r l).rounds else r.last
def laneCoins (S : Constraints) (c : OpeningCoins E) (l : Nat) : List (Wide E) :=
  if l < lastIndex S.m then (foldCoinsAt c l).rounds else c.rounds

/-- The claim after level l's lanes. -/
def claimLanes (S : Constraints) (b : Batched E E S) (r : OpeningResponse Digest E) (c : OpeningCoins E)
    (o : Openings Digest) (l : Nat) : Wide E × Said E :=
  lanes (carriedAt packing low S b r c o l).claim (laneMessages S r l) (laneCoins S c l)

/-- The claim after level l's samples, below the last: each sample's value and message joined at its coin. -/
def claimSampled (S : Constraints) (b : Batched E E S) (r : OpeningResponse Digest E) (c : OpeningCoins E)
    (o : Openings Digest) (l : Nat) : Wide E :=
  (((foldMessagesAt r l).samples.zip (foldCoinsAt c l).samples).foldl (fun s ((y, m), (_, β)) => join s ⟨y, Sent.zero E⟩ m β)
    (claimLanes packing low S b r c o l)).1

/-- The claim after the last level's queries, as `checkFrom` holds it at the last equation. -/
def claimLast (S : Constraints) (b : Batched E E S) (r : OpeningResponse Digest E) (c : OpeningCoins E)
    (o : Openings Digest) : Wide E :=
  (query packing.pack low (lastIndex S.m) (levelOf S.m (lastIndex S.m)) c.rounds (o.getD (lastIndex S.m) ⟨[], [], []⟩)
    c.query none ⟨claimLanes packing low S b r c o (lastIndex S.m), [], [], []⟩).1.claim.1

/-! ## The invariants -/

/-- **Doomed at level l**: every table near the level's word, within `rad l`, is off the claim: its sum against the
    weight W is not the claim. -/
def Doomed (S : Constraints) (rad : Nat → Nat) (word : Nat → List Word) (l : Nat) (claim : Wide E) (W : Front E) :
    Prop :=
  ∀ g, Near packing ω (levelOf S.m l) (rad l) word g → claim ≠ (W.withTable g).inner

/-- Table g's front after level l's lanes, unsplit: its word the fold of g at the coins. -/
def foldedAt (W : Front E) (coins : List (Wide E)) (g : Nat → E) : Front E := ((W.withTable g).rounds false coins).1

/-- **u is a fold** at level l: some table near the level's word folds, at the coins, to the numbers u splits into. -/
def FoldOfNear (S : Constraints) (rad : Nat → Nat) (word : Nat → List Word) (l : Nat) (W : Front E)
    (coins : List (Wide E)) (u : Nat → E) : Prop :=
  ∃ g, Near packing ω (levelOf S.m l) (rad l) word g ∧
    ∀ y < 2 ^ (levelOf S.m l).cols, (foldedAt W coins g).word y = unsplit u y

/-- **The lanes fold the word** at level l (mutual correlated agreement, at the level's radius): every table u whose
    codeword the folded rows match, but at no more than `rad l` positions (a row of the wrong length a mismatch), is a
    fold. -/
def Folds (S : Constraints) (rad : Nat → Nat) (word : Nat → List Word) (l : Nat) (W : Front E)
    (coins : List (Wide E)) : Prop :=
  ∀ u : Nat → E, hits (List.range (2 ^ (levelOf S.m l).d)) (fun p => (word p).length ≠ 2 ^ (levelOf S.m l).lanes ∨
      rowFold packing coins (word p) ≠ encodeAt ω (levelOf S.m l) u p) ≤ rad l →
    FoldOfNear packing ω S rad word l W coins u

/-- **After level l's lanes**: the lanes fold the word, and every table near it, folded, is off the claim. -/
def LanesDoomed (S : Constraints) (rad : Nat → Nat) (w₀ : Nat → List Word) (ws : Nat → Nat → List Word)
    (b : Batched E E S) (r : OpeningResponse Digest E) (c : OpeningCoins E) (o : Openings Digest) (l : Nat) : Prop :=
  let W := weightAt ω low S b c l
  Folds packing ω S rad (wordAt w₀ ws l) l W (laneCoins S c l) ∧
    ∀ g, Near packing ω (levelOf S.m l) (rad l) (wordAt w₀ ws l) g →
      (claimLanes packing low S b r c o l).1 ≠ (foldedAt W (laneCoins S c l) g).inner

/-- **After level l's samples**, below the last: the lanes fold the word; and of the tables near the next level's word,
    at most one is on the claim, and it is no fold. -/
def Sampled (S : Constraints) (rad : Nat → Nat) (w₀ : Nat → List Word) (ws : Nat → Nat → List Word)
    (b : Batched E E S) (r : OpeningResponse Digest E) (c : OpeningCoins E) (o : Openings Digest) (l : Nat) : Prop :=
  let W := weightAt ω low S b c l
  let V := ((W.rounds true (foldCoinsAt c l).rounds).1).sampled (foldCoinsAt c l).samples
  let claim := claimSampled packing low S b r c o l
  Folds packing ω S rad (wordAt w₀ ws l) l W (laneCoins S c l) ∧
    ∀ u, Near packing ω (levelOf S.m (l + 1)) (rad (l + 1)) (ws (l + 1)) u → claim = (V.withTable u).inner →
      ¬ FoldOfNear packing ω S rad (wordAt w₀ ws l) l W (laneCoins S c l) u ∧
        ∀ u', Near packing ω (levelOf S.m (l + 1)) (rad (l + 1)) (ws (l + 1)) u' → claim = (V.withTable u').inner →
          ∀ i < V.size, u' i = u i

/-- **The last word is doomed**: after the last level's queries, the last word, read as numbers of K, is off the
    claim: its sum against the last level's folded weight with the queries' weight batched in. -/
def LastDoomed (S : Constraints) (b : Batched E E S) (r : OpeningResponse Digest E) (c : OpeningCoins E)
    (o : Openings Digest) : Prop :=
  let R := lastIndex S.m
  let lv := levelOf S.m R
  let W := ((weightAt ω low S b c R).rounds false c.rounds).1
  claimLast packing low S b r c o ≠ (⟨2 ^ lv.cols, unsplit fun i => r.word.getD i 0, fun y =>
    W.weight y + consistency ω lv (positions low lv c.query.queries) c.query.alpha (2 * y) * c.query.batch⟩ :
      Front E).inner

/-- Doomed before level l's lanes, at the check's claim and the weight. -/
def Entered (S : Constraints) (rad : Nat → Nat) (w₀ : Nat → List Word) (ws : Nat → Nat → List Word)
    (b : Batched E E S) (r : OpeningResponse Digest E) (c : OpeningCoins E) (o : Openings Digest) (l : Nat) : Prop :=
  Doomed packing ω S rad (wordAt w₀ ws l) l (carriedAt packing low S b r c o l).claim.1 (weightAt ω low S b c l)

/-! ## The counts, one per step -/

/-- **A count of an event of the opening**: for a run, repetition w, the other coins c₀ (at w = 1, its first
    repetition's opening coins of the schedule's lengths, else the draws shift against the turns), a level-0 word w₀ and the
    words above it (level l's a function of `before w l`), the coins of repetition w on which the run is reached
    with some openings the check's bit accepts on the words' rows, and the event `bad` holds of the cap, the list
    `list w₀`, the words, the batched claim, the opening's messages and coins, and the openings. -/
def OpeningCount [DecidableEq Digest] (S : Constraints) {X : Type} (run : Run (E := E) (Digest := Digest) S)
    (before : Fin 2 → Nat → SessionCoins E S → X) (coins : List (RepetitionCoins E S)) (bound : Nat)
    (list : (Nat → List Word) → List (Table S))
    (bad : List Digest → List (Table S) → (Nat → List Word) → (Nat → Nat → List Word) → Batched E E S →
      OpeningResponse Digest E → OpeningCoins E → Openings Digest → Prop) : Prop :=
  ∀ (w : Fin 2) (c₀ : SessionCoins E S), (w = 1 → c₀.first.opening.Fit S) →
    ∀ (w₀ : Nat → List Word) (words : Nat → X → Nat → List Word), hits coins (fun rc => Reached run w (c₀.put w rc) fun c m =>
      ∃ o, (checkOpening ω packing.pack low node leaf saltBits S m.root
          (front lagrange skip pinned packing S (fun i => (link S c₀.points i).lift) (m.rep w) (c.rep w)).1
          (m.rep w).opening (c.rep w).opening o).2 = true ∧
        RowsOn w₀ (fun l => words l (before w l c)) (entries (levelsOf packing ω low S m.root
          (front lagrange skip pinned packing S (fun i => (link S c₀.points i).lift) (m.rep w) (c.rep w)).1
          (m.rep w).opening (c.rep w).opening o) o) ∧
        bad m.root (list w₀) w₀ (fun l => words l (before w l c))
          (front lagrange skip pinned packing S (fun i => (link S c₀.points i).lift) (m.rep w) (c.rep w)).1
          (m.rep w).opening (c.rep w).opening o) ≤ bound

/-- **FirstSample**, a `Prop` still to be proved: level 0's sample. For a list decoder complete within `rad 0`,
    the coins on which no listed table satisfies the batched claim but some table near level 0's word is on the
    check's start (`begin`: the claim with level 0's value batched at its coin) number at most `bound`. Rests on: every
    such table is listed (where `pack` is onto, so every table is a packed one), so off the batched claim, and the start's difference from its sum is affine in the batching
    coin, drawn after the value, with a nonzero constant, so zero at one coin a table; and a bound on the tables near
    a word. Strictly smaller than `OpeningSound`: one coin, no level. -/
def FirstSample [DecidableEq Digest] (S : Constraints) {X : Type} (run : Run (E := E) (Digest := Digest) S)
    (before : Fin 2 → Nat → SessionCoins E S → X) (rad : Nat → Nat) (coins : List (RepetitionCoins E S))
    (bound : Nat) : Prop :=
  ∀ decodeList : (Nat → List Word) → List (Table S), ListComplete packing ω S (rad 0) decodeList →
    OpeningCount lagrange skip pinned packing ω node leaf saltBits low S run before coins bound decodeList
      fun _ list w₀ ws b r c o => (∀ z ∈ list, ¬ b.Holds packing.pack z) ∧
        ¬ Entered packing ω low S rad w₀ ws b r c o 0

/-- **FoldProximity**, a `Prop` still to be proved, at each level l up to the last: its lanes. The coins on which
    level l is entered doomed but its lanes leave it not (`LanesDoomed`) number at most `bound l`. Rests on: the lane
    rounds' counting core (`rounds_sound`: a table's sum off the claim stays off but at two values of a round's coin),
    for each table near the word; mutual correlated agreement of the fold at the level's radius
    (`prCoin_fold_mca_le`, LigeritoMCA.lean:135; `mcaError_le_bchks25`, JohnsonMCA.lean:137); the word and the weight
    are fixed by the coins before the lanes (`before`). Strictly smaller than `OpeningSound`: one level's lane coins. -/
def FoldProximity [DecidableEq Digest] (S : Constraints) {X : Type} (run : Run (E := E) (Digest := Digest) S)
    (before : Fin 2 → Nat → SessionCoins E S → X) (rad : Nat → Nat) (coins : List (RepetitionCoins E S))
    (bound : Nat → Nat) : Prop :=
  ∀ l ≤ lastIndex S.m, OpeningCount lagrange skip pinned packing ω node leaf saltBits low S run before coins (bound l)
    (fun _ => []) fun _ _ w₀ ws b r c o => Entered packing ω low S rad w₀ ws b r c o l ∧
      ¬ LanesDoomed packing ω low S rad w₀ ws b r c o l

/-- **OutOfDomain**, a `Prop` still to be proved, at each level l below the last: the next table's two samples.
    The coins on which level l's lanes leave it doomed but its samples leave not `Sampled` number at most `bound l`.
    Rests on: the next level's word is fixed by the coins before its cap, so before the points; two distinct tables
    near it agree at both points on few points (LigeritoOOD, `avg_avg_collide_le`); a table off the samples'
    values, or a fold, which the lanes left off the claim, is put on it by one batching coin at most, drawn after its
    value. Strictly smaller than `OpeningSound`: one level's sample coins. -/
def OutOfDomain [DecidableEq Digest] (S : Constraints) {X : Type} (run : Run (E := E) (Digest := Digest) S)
    (before : Fin 2 → Nat → SessionCoins E S → X) (rad : Nat → Nat) (coins : List (RepetitionCoins E S))
    (bound : Nat → Nat) : Prop :=
  ∀ l < lastIndex S.m, OpeningCount lagrange skip pinned packing ω node leaf saltBits low S run before coins (bound l)
    (fun _ => []) fun _ _ w₀ ws b r c o => LanesDoomed packing ω low S rad w₀ ws b r c o l ∧
      ¬ Sampled packing ω low S rad w₀ ws b r c o l

/-- **Queries**, a `Prop` still to be proved, at each level l below the last: its queries and their batch. The
    coins on which level l's samples leave it `Sampled` but level l + 1 is not entered doomed number at most
    `bound l`. Rests on: the one table on the claim, no fold, has its codeword far from the folded rows (`Folds`), so
    every query misses the far positions on few query coins (LigeritoQueries), and the rows opened are the
    word's (`RowsOn`); a mismatch at a query survives the consistency coins but at few; and the batching coin, drawn
    after the batch's message, moves a table off the claim onto it at one value at most. Strictly smaller than
    `OpeningSound`: one level's query coins. -/
def Queries [DecidableEq Digest] (S : Constraints) {X : Type} (run : Run (E := E) (Digest := Digest) S)
    (before : Fin 2 → Nat → SessionCoins E S → X) (rad : Nat → Nat) (coins : List (RepetitionCoins E S))
    (bound : Nat → Nat) : Prop :=
  ∀ l < lastIndex S.m, OpeningCount lagrange skip pinned packing ω node leaf saltBits low S run before coins (bound l)
    (fun _ => []) fun _ _ w₀ ws b r c o => Sampled packing ω low S rad w₀ ws b r c o l ∧
      ¬ Entered packing ω low S rad w₀ ws b r c o (l + 1)

/-- **LastQueries**, a `Prop` still to be proved: the last level's queries. The coins on which the last level's
    lanes leave it doomed but the last word is not (`LastDoomed`) number at most `bound`. Rests on what `Queries` rests
    on, the last word in place of the next table: it is sent before the queries, so it is one table, a fold or far. -/
def LastQueries [DecidableEq Digest] (S : Constraints) {X : Type} (run : Run (E := E) (Digest := Digest) S)
    (before : Fin 2 → Nat → SessionCoins E S → X) (rad : Nat → Nat) (coins : List (RepetitionCoins E S))
    (bound : Nat) : Prop :=
  OpeningCount lagrange skip pinned packing ω node leaf saltBits low S run before coins bound (fun _ => [])
    fun _ _ w₀ ws b r c o => LanesDoomed packing ω low S rad w₀ ws b r c o (lastIndex S.m) ∧
      ¬ LastDoomed packing ω low S b r c o

/-- **LastLevel**, a `Prop` still to be proved: the last equation. The coins on which the last word is doomed
    but the check's equations hold number at most `bound`. Rests on the last weight's law (`residual_correct`): the
    check's `residual` is the weight `LastDoomed` reads, so the last equation says the word is on the claim, and the
    count is zero at coins of the schedule's lengths. Strictly smaller than `OpeningSound`: no coin is counted. -/
def LastLevel [DecidableEq Digest] (S : Constraints) {X : Type} (run : Run (E := E) (Digest := Digest) S)
    (before : Fin 2 → Nat → SessionCoins E S → X) (coins : List (RepetitionCoins E S)) (bound : Nat) : Prop :=
  OpeningCount lagrange skip pinned packing ω node leaf saltBits low S run before coins bound (fun _ => [])
    fun cap _ _ _ b r c o => LastDoomed packing ω low S b r c o ∧
      Hold (checkOpening ω packing.pack low node leaf saltBits S cap b r c o).1

/-! ## The composition -/

open Classical in
/-- **The steps' chain**: a start doomed at level 0, every level up to `R` steps through its lanes, each below `R`
    through its samples and its queries, and the last through its queries; so either some step fails or the end holds. -/
theorem steps_chain (R : Nat) (Pre Lanes Sampled : Nat → Prop) (Last : Prop) (h0 : Pre 0) :
    (∃ l, l ≤ R ∧ Pre l ∧ ¬ Lanes l) ∨ (∃ l, l < R ∧ Lanes l ∧ ¬ Sampled l) ∨
      (∃ l, l < R ∧ Sampled l ∧ ¬ Pre (l + 1)) ∨ (Lanes R ∧ ¬ Last) ∨ Last := by
  by_cases all : ∀ l ≤ R, Pre l
  · by_cases hR : Lanes R
    · by_cases hL : Last
      · exact .inr (.inr (.inr (.inr hL)))
      · exact .inr (.inr (.inr (.inl ⟨hR, hL⟩)))
    · exact .inl ⟨R, le_refl _, all R (le_refl _), hR⟩
  · simp only [not_forall] at all
    let k := Nat.find all
    obtain ⟨hkR, hkP⟩ : ∃ _ : k ≤ R, ¬ Pre k := Nat.find_spec all
    have hk : k ≤ R ∧ ¬ Pre k := ⟨hkR, hkP⟩
    have k0 : k ≠ 0 := fun h => hk.2 (h ▸ h0)
    obtain ⟨j, hj⟩ := Nat.exists_eq_succ_of_ne_zero k0
    have pj : Pre j := by
      by_contra np
      exact Nat.find_min all (show j < k by omega) ⟨by omega, np⟩
    have jR : j < R := by omega
    by_cases lj : Lanes j
    · by_cases sj : Sampled j
      · exact .inr (.inr (.inl ⟨j, jR, sj, by rw [hj] at hk; exact hk.2⟩))
      · exact .inr (.inl ⟨j, jR, lj, sj⟩)
    · exact .inl ⟨j, by omega, pj, lj⟩

/-- **The opening's soundness from its steps** (`OpeningSound`): at radii `rad`, level 0's the list decoder's, the
    counts of level 0's sample, each level's lanes, the samples and queries of each level below the last, the last
    level's queries and the last equation add up to a bound on the opening's. -/
theorem opening_sound [DecidableEq Digest] (S : Constraints) {X : Type} (run : Run (E := E) (Digest := Digest) S)
    (before : Fin 2 → Nat → SessionCoins E S → X) (radius : Nat) (coins : List (RepetitionCoins E S))
    (rad : Nat → Nat) (hrad : rad 0 = radius) (eFirst eLastQueries eLast : Nat) (eFold eSamples eQueries : Nat → Nat)
    (first : FirstSample lagrange skip pinned packing ω node leaf saltBits low S run before rad coins eFirst)
    (fold : FoldProximity lagrange skip pinned packing ω node leaf saltBits low S run before rad coins eFold)
    (samples : OutOfDomain lagrange skip pinned packing ω node leaf saltBits low S run before rad coins eSamples)
    (queries : Queries lagrange skip pinned packing ω node leaf saltBits low S run before rad coins eQueries)
    (lastQueries : LastQueries lagrange skip pinned packing ω node leaf saltBits low S run before rad coins
      eLastQueries)
    (last : LastLevel lagrange skip pinned packing ω node leaf saltBits low S run before coins eLast) :
    OpeningSound lagrange skip pinned packing ω node leaf saltBits low S run before radius coins
      (eFirst + ((List.range (lastIndex S.m + 1)).map eFold).sum +
        ((List.range (lastIndex S.m)).map fun l => eSamples l + eQueries l).sum + eLastQueries + eLast) := by
  intro decodeList complete w c₀ fit₀ w₀ words
  subst hrad
  let ev := fun (bad : List Digest → List (Table S) → (Nat → List Word) → (Nat → Nat → List Word) →
      Batched E E S → OpeningResponse Digest E → OpeningCoins E → Openings Digest → Prop) (rc : RepetitionCoins E S) =>
    Reached run w (c₀.put w rc) fun c m =>
      ∃ o, (checkOpening ω packing.pack low node leaf saltBits S m.root
          (front lagrange skip pinned packing S (fun i => (link S c₀.points i).lift) (m.rep w) (c.rep w)).1
          (m.rep w).opening (c.rep w).opening o).2 = true ∧
        RowsOn w₀ (fun l => words l (before w l c)) (entries (levelsOf packing ω low S m.root
          (front lagrange skip pinned packing S (fun i => (link S c₀.points i).lift) (m.rep w) (c.rep w)).1
          (m.rep w).opening (c.rep w).opening o) o) ∧
        bad m.root (decodeList w₀) w₀ (fun l => words l (before w l c))
          (front lagrange skip pinned packing S (fun i => (link S c₀.points i).lift) (m.rep w) (c.rep w)).1
          (m.rep w).opening (c.rep w).opening o
  let bFirst := fun (_ : List Digest) (list : List (Table S)) w₀ ws (b : Batched E E S) (r : OpeningResponse Digest E) (c : OpeningCoins E)
      (o : Openings Digest) =>
    (∀ z ∈ list, ¬ b.Holds packing.pack z) ∧ ¬ Entered packing ω low S rad w₀ ws b r c o 0
  let bFold := fun (l : Nat) (_ : List Digest) (_ : List (Table S)) w₀ ws (b : Batched E E S) (r : OpeningResponse Digest E) (c : OpeningCoins E)
      (o : Openings Digest) =>
    Entered packing ω low S rad w₀ ws b r c o l ∧ ¬ LanesDoomed packing ω low S rad w₀ ws b r c o l
  let bSamples := fun (l : Nat) (_ : List Digest) (_ : List (Table S)) w₀ ws (b : Batched E E S) (r : OpeningResponse Digest E) (c : OpeningCoins E)
      (o : Openings Digest) =>
    LanesDoomed packing ω low S rad w₀ ws b r c o l ∧ ¬ Sampled packing ω low S rad w₀ ws b r c o l
  let bQueries := fun (l : Nat) (_ : List Digest) (_ : List (Table S)) w₀ ws (b : Batched E E S) (r : OpeningResponse Digest E) (c : OpeningCoins E)
      (o : Openings Digest) =>
    Sampled packing ω low S rad w₀ ws b r c o l ∧ ¬ Entered packing ω low S rad w₀ ws b r c o (l + 1)
  let bLastQueries := fun (_ : List Digest) (_ : List (Table S)) w₀ ws (b : Batched E E S) (r : OpeningResponse Digest E) (c : OpeningCoins E)
      (o : Openings Digest) =>
    LanesDoomed packing ω low S rad w₀ ws b r c o (lastIndex S.m) ∧ ¬ LastDoomed packing ω low S b r c o
  let bLast := fun (cap : List Digest) (_ : List (Table S)) (_ : Nat → List Word) (_ : Nat → Nat → List Word)
      (b : Batched E E S) (r : OpeningResponse Digest E) (c : OpeningCoins E) (o : Openings Digest) =>
    LastDoomed packing ω low S b r c o ∧ Hold (checkOpening ω packing.pack low node leaf saltBits S cap b r c o).1
  -- The cover: an accepted opening off the list fails some step, or reaches the last equation doomed.
  refine (hits.mono _ (b := fun rc => ev bFirst rc ∨ (∃ l ∈ List.range (lastIndex S.m + 1), ev (bFold l) rc) ∨
      (∃ l ∈ List.range (lastIndex S.m), ev (bSamples l) rc ∨ ev (bQueries l) rc) ∨ ev bLastQueries rc ∨ ev bLast rc) ?cov).trans ?_
  case cov =>
    rintro rc ⟨c, ag, m, hm, o, bit, eqs, rows, none⟩
    let b := (front lagrange skip pinned packing S (fun i => (link S c₀.points i).lift) (m.rep w) (c.rep w)).1
    let ws := fun l => words l (before w l c)
    let r := (m.rep w).opening
    let k := (c.rep w).opening
    have at_ : ∀ (bad : List Digest → List (Table S) → (Nat → List Word) → (Nat → Nat → List Word) →
        Batched E E S → OpeningResponse Digest E → OpeningCoins E → Openings Digest → Prop),
        bad m.root (decodeList w₀) w₀ ws b r k o → ev bad rc :=
      fun bad h => ⟨c, ag, m, hm, o, bit, rows, h⟩
    by_cases h0 : Entered packing ω low S rad w₀ ws b r k o 0
    · rcases steps_chain (lastIndex S.m) (Entered packing ω low S rad w₀ ws b r k o) (LanesDoomed packing ω low S rad w₀ ws b r k o)
        (Sampled packing ω low S rad w₀ ws b r k o) (LastDoomed packing ω low S b r k o) h0 with
        ⟨l, hl, p, q⟩ | ⟨l, hl, p, q⟩ | ⟨l, hl, p, q⟩ | ⟨p, q⟩ | p
      · exact .inr (.inl ⟨l, List.mem_range.mpr (by omega), at_ (bFold l) ⟨p, q⟩⟩)
      · exact .inr (.inr (.inl ⟨l, List.mem_range.mpr hl, .inl (at_ (bSamples l) ⟨p, q⟩)⟩))
      · exact .inr (.inr (.inl ⟨l, List.mem_range.mpr hl, .inr (at_ (bQueries l) ⟨p, q⟩)⟩))
      · exact .inr (.inr (.inr (.inl (at_ bLastQueries ⟨p, q⟩))))
      · exact .inr (.inr (.inr (.inr (at_ bLast ⟨p, eqs⟩))))
    · exact .inl (at_ bFirst ⟨none, h0⟩)
  have rest : hits coins (fun rc => (∃ l ∈ List.range (lastIndex S.m + 1), ev (bFold l) rc) ∨
      (∃ l ∈ List.range (lastIndex S.m), ev (bSamples l) rc ∨ ev (bQueries l) rc) ∨ ev bLastQueries rc ∨ ev bLast rc) ≤
      ((List.range (lastIndex S.m + 1)).map eFold).sum +
        (((List.range (lastIndex S.m)).map fun l => eSamples l + eQueries l).sum + (eLastQueries + eLast)) :=
    (hits.split _ fun _ h => h).trans (Nat.add_le_add
      (hits.union _ _ _ _ fun l hl => fold l (Nat.lt_succ_iff.mp (List.mem_range.mp hl)) w c₀ fit₀ w₀ words)
      ((hits.split _ fun _ h => h).trans (Nat.add_le_add
        (hits.union _ _ _ (fun l => eSamples l + eQueries l) fun l hl =>
          (hits.split _ fun _ h => h).trans (Nat.add_le_add
            (samples l (List.mem_range.mp hl) w c₀ fit₀ w₀ words) (queries l (List.mem_range.mp hl) w c₀ fit₀ w₀ words)))
        ((hits.split _ fun _ h => h).trans
          (Nat.add_le_add (lastQueries w c₀ fit₀ w₀ words) (last w c₀ fit₀ w₀ words))))))
  refine (hits.split _ fun _ h => h).trans ((Nat.add_le_add (first decodeList complete w c₀ fit₀ w₀ words) rest).trans ?_)
  omega

end Constructions.FlockTyped
