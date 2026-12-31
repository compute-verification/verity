module

public import Proofs.Constructions.FlockTyped.OpeningCoinBlocks
public import Proofs.Constructions.FlockTyped.OpeningSound
public import Proofs.Constructions.FlockTyped.OpeningLastLevel
public import Proofs.Constructions.FlockTyped.OpeningOutOfDomain
public import Proofs.Constructions.FlockTyped.OpeningFoldsMiss
public import Proofs.Constructions.FlockTyped.ConversationListSize
public import Proofs.Constructions.FlockTyped.OpeningLastQueries

/-! The opening's count at any prover's run of the conversation, its coins the opening's product of blocks
(`openingProduct`) beside the front's draws (`opening_sound_run`), with its bound explicit (`openingBound`): level 0's
sample, each level's lanes, samples and queries, the last level's queries and the last equation.
With it, the exhaustive soundness at that bound (`conversation_sound_exhaustive_run`). -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Verity.Security Rounds Rounds.Execution Common
open Constructions.Common (seqs length_seqs length_product)

/-! ## The coins' numbers -/

section numbers
variable {E : Type} [Field E]

/-- The draws of the front, from n elements. -/
def frontCount (S : Constraints) (n : Nat) : Nat :=
  n ^ (S.m - 13) * (n * (n ^ (S.m - 6) * (n * n * (n ^ (S.kLog - 6) * (n * ((n ^ 7) ^ S.claims * n ^ S.claims))))))

/-- The draws of a block of the opening, from n elements. -/
def drawnCount (S : Constraints) (n : Nat) : OpeningSlot → Nat
  | .point => n ^ (S.m - 7)
  | .batch => n
  | .lanes l => (n * n) ^ (levelOf S.m l).lanes
  | .samples l => n ^ ((levelOf S.m (l + 1)).cols + 4) * (n * (n ^ ((levelOf S.m (l + 1)).cols + 4) * n))
  | .query l => n ^ (slotCount S l + alphaCount S l + 1)
  | .lastRounds => (n * n) ^ (levelOf S.m (lastIndex S.m)).lanes
  | .lastQuery => n ^ (slotCount S (lastIndex S.m) + alphaCount S (lastIndex S.m) + 1)

/-- The repetitions' coins but for one block of the opening, from n elements. -/
def outerCount (S : Constraints) (n : Nat) (k : OpeningSlot) : Nat :=
  frontCount S n * (((openingSlots S).erase k).map (drawnCount S n)).prod

omit [Field E] in
theorem length_wides (elements : List E) : (wides elements).length = elements.length * elements.length := by
  rw [wides, List.length_map, length_pairs]

omit [Field E] in
theorem length_frontCoinDraws (elements : List E) (S : Constraints) :
    (frontCoinDraws elements S).length = frontCount S elements.length := by
  simp only [frontCoinDraws, length_pairs, length_draws, frontCount]

omit [Field E] in
theorem length_drawn (elements : List E) (S : Constraints) (k : OpeningSlot) :
    (k.drawn elements S).length = drawnCount S elements.length k := by
  cases k with
  | point =>
    show ((draws elements (S.m - 7)).map List.ofFn).length = _
    rw [List.length_map, length_draws]; rfl
  | batch => rfl
  | lanes l =>
    show (seqs (wides elements) (levelOf S.m l).lanes).length = _
    rw [length_seqs, length_wides]; rfl
  | samples l =>
    show (sampleDraws elements ((levelOf S.m (l + 1)).cols + 4)).length = _
    rw [sampleDraws, length_flatMap_const _ _ _ fun _ => length_flatMap_const _ _ _ fun _ =>
      length_flatMap_const _ _ _ fun _ => List.length_map _, length_draws]; rfl
  | query l =>
    show (draws elements (slotCount S l + alphaCount S l + 1)).length = _
    rw [length_draws]; rfl
  | lastRounds =>
    show (seqs (wides elements) (levelOf S.m (lastIndex S.m)).lanes).length = _
    rw [length_seqs, length_wides]; rfl
  | lastQuery =>
    show (draws elements (slotCount S (lastIndex S.m) + alphaCount S (lastIndex S.m) + 1)).length = _
    rw [length_draws]; rfl

theorem length_outerDraws (elements : List E) (S : Constraints) (k : OpeningSlot) :
    (outerDraws elements S (zeroOpeningCoins S.m) (frontCoinDraws elements S) k).length =
      outerCount S elements.length k := by
  rw [outerDraws, List.length_map, length_pairs, length_frontCoinDraws, length_blocksProduct, List.map_map, outerCount]
  congr 2
  exact List.map_congr_left fun k _ => length_drawn elements S k

end numbers

/-! ## The bound -/

/-- **The opening's bound**, from n elements, at radii `rad`, the lists `L` of each level's code and the lane coins'
    fold count `eLanes`: level 0's sample; each level's lanes, missing the fold or a near table put on the claim; each
    level's samples below the last and its queries (`queriesBound`); the last level's queries, one table listed. Each
    block's count is its count at a choice of the rest times the choices of the rest (`outerCount`). -/
def openingBound (S : Constraints) (n : Nat) (rad L eLanes : Nat → Nat) : Nat :=
  outerCount S n .batch * L 0 +
    ((List.range (lastIndex S.m + 1)).map fun l => outerCount S n (laneSlot S l) * eLanes l +
      outerCount S n (laneSlot S l) *
        (L l * ((levelOf S.m l).lanes * (2 * (n * n) ^ ((levelOf S.m l).lanes - 1))))).sum +
    ((List.range (lastIndex S.m)).map fun l => outerCount S n (.samples l) * samplesBound S.m L n l +
      outerCount S n (.query l) * queriesBound S rad n (L (l + 1)) l).sum +
    outerCount S n .lastQuery * queriesBound S rad n 1 (lastIndex S.m) + 0

/-! ## At the conversation's run -/

section run
variable {E Digest : Type} [Field E] [CharP E 2] [Extension E] [IsDomain (Wide E)] [DecidableEq Digest]
  (coin : Codec E) (numberBits : Nat) (digest : Codec Digest) (digestBits : Nat)
  {Op : Nat → Type} {Blind : Type} {width : Nat} (D : CircuitDescription Op) (commit : Commitment Blind width)
  (constraints : DecidedStatement D commit → Constraints) (s : DecidedStatement D commit) (σ : Strategy)
  (lagrange : E → Fin 64 → E) (skip : SkipDomain E) (pinned : Fin 7 → E) (packing : Packing E)
  (ω : Nat → E) (node : Digest → Digest → Digest) (leaf : List Word → List Bool → Digest) (saltBits : Nat)
  (low : E → Nat)

/-- The repetitions' coins of the conversation's run from `elements`: the front's draws beside the opening's product. -/
abbrev runCoins (elements : List E) : List (RepetitionCoins E (constraints s)) :=
  repetitionProduct elements (constraints s) (zeroOpeningCoins (constraints s).m)
    (frontCoinDraws elements (constraints s))

omit [CharP E 2] [Extension E] [IsDomain (Wide E)] [DecidableEq Digest] in
/-- The last query block splits the repetitions' coins. -/
theorem splits_lastQuery (elements : List E) :
    Splits (runCoins D commit constraints s elements)
      (outerDraws elements (constraints s) (zeroOpeningCoins (constraints s).m)
        (frontCoinDraws elements (constraints s)) .lastQuery)
      (draws elements (slotCount (constraints s) (lastIndex (constraints s).m) +
        alphaCount (constraints s) (lastIndex (constraints s).m) + 1))
      fun p r => setLastQuery p (toQueryCoins _ _ r) :=
  splits_front _ _ _ _ _ _ (fun _ _ _ => rfl)
    (splits_slot elements (constraints s) _ .lastQuery (by simp [openingSlots]))

/-- **The opening's count at any prover's run of the conversation**, its coins `runCoins`: at radii `rad`, the
    accepted openings off the list number at most `openingBound`. Hypotheses by kind. Of the parameters: `h1`, `h2`,
    `facts`, the instance `IsDomain (Wide E)`, and `lanesFold` (`LanesFold`, proved at the deployed field,
    `Deployed.lanesFold_deployed`). Of the draws: `nodup`, and their low bits uniform below each level's 2^d
    (`uniform`). A `Prop` still to be proved: `size` (`ListSize`). No assumption on the prover. -/
theorem opening_sound_run (rad L eLanes : Nat → Nat) (elements : List E)
    (nodup : elements.Nodup) (h1 : 22 ≤ (constraints s).m) (h2 : (constraints s).m ≤ 35)
    (uniform : ∀ l, ∀ t ≤ (levelOf (constraints s).m l).d, ∀ v < 2 ^ t,
      hits elements (fun x => low x % 2 ^ t = v) * 2 ^ t = elements.length)
    (facts : PackingFacts packing) (size : ListSize packing ω (constraints s) rad L)
    (lanesFold : LanesFold packing ω (constraints s) rad
      (fun l => seqs (wides elements) (levelOf (constraints s).m l).lanes) eLanes) :
    OpeningSound lagrange skip pinned packing ω node leaf saltBits low (constraints s)
      (response coin numberBits digest digestBits D commit constraints s σ)
      (fun w l c => coinsBefore coin numberBits c (closeMove (constraints s) numberBits w (l - 1))) (rad 0)
      (runCoins D commit constraints s elements)
      (openingBound (constraints s) elements.length rad L eLanes) := by
  let S := constraints s
  let front := frontCoinDraws elements S
  let base : OpeningCoins E := zeroOpeningCoins S.m
  have fit := fit_repetitionProduct elements S front
  have first := firstSample coin numberBits digest digestBits D commit constraints s σ lagrange skip pinned packing ω
    node leaf saltBits low rad L elements nodup (outerDraws elements S base front .batch) _ h1 h2 facts.pack_bit fit
    (splits_batch elements S base front) size
  have miss := foldsMiss coin numberBits digest digestBits D commit constraints s σ lagrange skip pinned packing ω
    node leaf saltBits low rad _ eLanes (fun l => outerDraws elements S base front (laneSlot S l)) _ fit
    (fun l hl => splits_lanes elements S base front l hl) lanesFold
  have sum := lanesSum coin numberBits digest digestBits D commit constraints s σ lagrange skip pinned packing ω
    node leaf saltBits low rad L (wides elements) (nodup_wides elements nodup)
    (fun l => outerDraws elements S base front (laneSlot S l)) _ h1 h2 fit
    (fun l hl => splits_lanes elements S base front l hl) size
  have samples := outOfDomain coin numberBits digest digestBits D commit constraints s σ lagrange skip pinned packing ω
    node leaf saltBits low rad L elements nodup (fun l => outerDraws elements S base front (.samples l)) _ h1 h2 fit
    (fun l hl => splits_samples elements S base front l hl) size
  have queries := queries_sound_conversation lagrange skip pinned packing ω node leaf saltBits low coin numberBits
    digest digestBits D commit constraints s σ rad _ elements nodup h1 h2 uniform fit
    (fun l => outerDraws elements S base front (.query l)) (fun l hl => splits_query elements S base front l hl) L size
  have lastQueries := lastQueries_conversation lagrange skip pinned packing ω node leaf saltBits low coin numberBits
    digest digestBits D commit constraints s σ rad _ elements nodup h1 h2 (uniform _) fit
    (outerDraws elements S base front .lastQuery) (splits_lastQuery D commit constraints s elements)
  have last := lastLevel_zero lagrange skip pinned packing ω node leaf saltBits low S
    (response coin numberBits digest digestBits D commit constraints s σ)
    (fun w l c => coinsBefore coin numberBits c (closeMove (constraints s) numberBits w (l - 1))) _ h1 h2 fit
  have := opening_sound lagrange skip pinned packing ω node leaf saltBits low S _ _ (rad 0) _ rad rfl _ _ _ _ _ _
    first (foldProximity_of lagrange skip pinned packing ω node leaf saltBits low S _ _ rad _ _ _ miss sum) samples
    queries lastQueries last
  simp only [S, base, front, length_outerDraws, length_wides] at this
  exact this

end run

section conversation
variable {E Digest : Type} [Field E] [CharP E 2] [Extension E] [IsDomain (Wide E)] [DecidableEq E] [DecidableEq Digest]
  (coin : Codec E) (numberBits : Nat) (digest : Codec Digest) (digestBits : Nat)
  {Op : Nat → Type} {Blind : Type} {width : Nat} (D : CircuitDescription Op) (eval : ∀ {n}, Op n → Bits n → Bool)
  (commit : Commitment Blind width) (constraints : DecidedStatement D commit → Constraints)
  (decode : (s : DecidedStatement D commit) → Table (constraints s) → Opening D (Blind := Blind))
  (lagrange : E → Fin 64 → E) (skip : SkipDomain E) (pinned : Fin 7 → E) (packing : Packing E)
  (ω : Nat → E) (node : Digest → Digest → Digest) (leaf : List Word → List Bool → Digest) (saltBits : Nat)
  (low : E → Nat)

omit [CharP E 2] [IsDomain (Wide E)] [DecidableEq E] in
theorem openingSound_mono (S : Constraints) {Bf : Type} (run : Run (E := E) (Digest := Digest) S)
    (before : Fin 2 → Nat → SessionCoins E S → Bf) (radius : Nat) (coins : List (RepetitionCoins E S)) (b b' : Nat)
    (le : b ≤ b')
    (sound : OpeningSound lagrange skip pinned packing ω node leaf saltBits low S run before radius coins b) :
    OpeningSound lagrange skip pinned packing ω node leaf saltBits low S run before radius coins b' :=
  fun decodeList complete w c₀ fit₀ w₀ words => (sound decodeList complete w c₀ fit₀ w₀ words).trans le

/-- **Flock's soundness on its conversation, for any prover, with an extractor whose running time is not bounded, its
    opening counted**: `conversation_sound_exhaustive_listSize` at the opening's product of blocks from `elements`
    (`openingProduct`), its opening's count `opening_sound_run`'s. It is NOT knowledge soundness with an efficient
    extractor: the witness is extracted by a search over every table, whose time is not bounded. Hypotheses by kind.
    Of the statement: `decodes`. Of the parameters: `h1`, `h2`, `none`, `indep`, `P`, `facts`, the instance
    `IsDomain (Wide E)`, and `lanesFold` (`LanesFold`, proved at the deployed field, `Deployed.lanesFold_deployed`).
    Of the draws: `nodup`, `uniform` (their low bits uniform below each level's 2^d), and `front`, `link`, `opening`
    (the error's parts at least the front's, the link's and the opening's counts). A `Prop` still to be proved: `size`
    (`ListSize`). -/
theorem conversation_sound_exhaustive_run (s : DecidedStatement D commit) (rad L eLanes : Nat → Nat)
    (elements : List E) (seeds : List (List (SessionCoins E (constraints s)))) (e : Errors)
    (decodes : DecodeCorrect D eval commit constraints decode)
    (h1 : 22 ≤ (constraints s).m) (h2 : (constraints s).m ≤ 35)
    (none : ∀ i, pinned i ≠ 1) (indep : PinnedIndependent pinned)
    (d : Fin 64 → E) (W O V : Fin 64 → Polynomial E) (P : SkipPolynomials lagrange skip d W O V)
    (facts : PackingFacts packing) (size : ListSize packing ω (constraints s) rad L)
    (lanesFold : LanesFold packing ω (constraints s) rad
      (fun l => seqs (wides elements) (levelOf (constraints s).m l).lanes) eLanes)
    (nodup : elements.Nodup)
    (uniform : ∀ l, ∀ t ≤ (levelOf (constraints s).m l).d, ∀ v < 2 ^ t,
      hits elements (fun x => low x % 2 ^ t = v) * 2 ^ t = elements.length)
    (front : frontBound (constraints s) elements.length *
      (openingProduct elements (constraints s) (zeroOpeningCoins (constraints s).m)).length ≤
        e.zerocheck + e.lincheck + e.ringSwitch)
    (link : ((24 + (constraints s).blocksLog) * elements.length ^ (23 + (constraints s).blocksLog)) ^ 2 ≤ e.link)
    (opening : openingBound (constraints s) elements.length rad L eLanes ≤ e.opening) :
    ConversationKnowledgeSoundness coin numberBits digest digestBits D eval commit constraints lagrange skip pinned
      packing ω node leaf saltBits low s (draws (draws elements (24 + (constraints s).blocksLog)) 2)
      (runCoins D commit constraints s elements) seeds (fun _ => True) e (L 0) :=
  conversation_sound_exhaustive_listSize coin numberBits digest digestBits D eval commit constraints decode lagrange
    skip pinned packing ω node leaf saltBits low s rad L elements
    (openingProduct elements (constraints s) (zeroOpeningCoins (constraints s).m)) seeds e decodes h1 h2 none indep
    d W O V P facts size nodup (fit_openingProduct elements (constraints s)) front link fun σ =>
      openingSound_mono lagrange skip pinned packing ω node leaf saltBits low _ _ _ _ _ _ _ opening
        (opening_sound_run coin numberBits digest digestBits D commit constraints s σ lagrange skip pinned packing ω
          node leaf saltBits low rad L eLanes elements nodup h1 h2 uniform facts size lanesFold)

end conversation

end Constructions.FlockTyped
