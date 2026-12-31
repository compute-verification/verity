module

public import Proofs.Constructions.FlockTyped.OpeningSoundRun
public import Proofs.Constructions.FlockTyped.OpeningLanesFold
public import Proofs.Constructions.FlockTyped.DeployedCoins
public import Proofs.Constructions.FlockTyped.DeployedPacking
public import Proofs.Constructions.FlockTyped.StatementLaw
public import Proofs.Constructions.FlockTyped.DeployedSkip
public import Proofs.Constructions.FlockTyped.DeployedLevels
public import Proofs.Constructions.FlockTyped.DeployedListSize

/-! The opening's count and the exhaustive soundness at the deployed parameters, at a circuit statement: the field F128,
its packing, its ω, its low bits and every number of F128 once as the draws (`coinList`). The checks on the parameters
are discharged here: the packing's facts (`packing_facts`), m from 22 to 35 (`m_range`), the draws distinct
(`coinList_nodup`), each level's model level good (`levels_good`) so that the lane coins fold at the deployed radius
(`radAt`, `within_radAt`, `lanesFold_deployed`), and K a domain (`wideDomain`); the lists are the model's (`listAt`)
(`opening_sound_deployed`, `conversation_sound_exhaustive_deployed`). -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open Verity Verity.Security Rounds Rounds.Execution Common
open Constructions.Common (seqs)
open _root_.Flock (F128)

/-- The constraints of a circuit statement (`Deployed.constraints` is a deployed statement's). -/
local notation "circuitOf" => Constructions.FlockTyped.constraints

/-- K, the numbers of the opening's field over F128, is a domain: it embeds in the model's field. -/
instance wideDomain : IsDomain (Wide F128) := Function.Injective.isDomain toK toK_injective

/-- The lane coins' fold count at the deployed draws: `lanesFold`'s at level l. -/
noncomputable def lanesBound (S : Constraints) (l : Nat) : Nat :=
  (2 ^ (levelOf S.m l).lanes - 1) * ⌊(modelLevel (levelOf S.m l)).mcaA⌋₊ *
    (2 ^ 128 * 2 ^ 128) ^ ((levelOf S.m l).lanes - 1)

/-- The lane coins fold at the deployed draws and radius. -/
theorem lanesFold_deployed (S : Constraints) (h1 : 22 ≤ S.m) (h2 : S.m ≤ 35) :
    LanesFold packing omega S (radAt S) (fun l => seqs (FlockTyped.wides coinList) (levelOf S.m l).lanes)
      (lanesBound S) := by
  have good := levels_good S.m h1 h2
  have := lanesFold S (radAt S) (FlockTyped.wides coinList) (nodup_wides _ coinList_nodup)
    (fun l hl => (good l hl).1) (fun l hl => (good l hl).2) (within_radAt S h1 h2)
  rwa [length_wides, coinList_length] at this

variable {D : CircuitDescription RowOp} {blindBits width : ℕ} {commit : Commitment (Bits blindBits) width}
  (C : CommitmentCircuit commit) (coin : Codec F128) (numberBits : Nat) {Digest : Type} [DecidableEq Digest]
  (digest : Codec Digest) (digestBits : Nat) (node : Digest → Digest → Digest)
  (leaf : List Word → List Bool → Digest) (saltBits : Nat)

/-- The constraints' m at a circuit statement, from `least` and the statement's block size. -/
theorem m_range (s : DecidedStatement D commit) (least : Nat) (large : 22 ≤ least) (small : least ≤ 35)
    (narrow : blockLog C s ≤ 35) : 22 ≤ (circuitOf C s least).m ∧ (circuitOf C s least).m ≤ 35 := by
  rw [Constructions.FlockTyped.constraints_m]; omega

/-- **The opening's count at any prover's run, at the deployed parameters**, at a circuit statement: at the deployed
    radii `radAt` and lists `listAt`, the accepted openings off the list number at most
    `openingBound S (2^128) (radAt S) (listAt S) (lanesBound S)`: with n = 2^128 and, per level l,
    lanes k_l, `outerCount S n` the choices of the other blocks (`length_outerDraws`), this is
    `outerCount batch · listAt 0 + Σ_{l ≤ R} outerCount (laneSlot l) · (lanesBound l + listAt l · k_l · 2·(n²)^(k_l−1))
    + Σ_{l < R} (outerCount (samples l) · samplesBound m listAt n l + outerCount (query l) · queriesBound l)
    + outerCount lastQuery · queriesBound R`, `queriesBound` at radius `radAt`, with
    `listAt l = 100·2^(rate l)` and `lanesBound l = (2^k_l − 1)·⌊mcaA l⌋·(n²)^(k_l−1)`. Hypotheses by kind. Of the
    parameters: `large`, `small` (`least`). Of the statement: `narrow`. The list size is `Deployed.listSize`'s. No
    assumption on the prover. -/
theorem opening_sound_deployed (σ : Strategy) (s : DecidedStatement D commit) (least : Nat) (large : 22 ≤ least)
    (small : least ≤ 35) (narrow : blockLog C s ≤ 35) :
    OpeningSound lagrange skip pinned packing omega node leaf saltBits low (circuitOf C s least)
      (response coin numberBits digest digestBits D commit (circuitOf C · least) s σ)
      (fun w l c => coinsBefore coin numberBits c (closeMove (circuitOf C s least) numberBits w (l - 1)))
      (radAt (circuitOf C s least) 0)
      (runCoins D commit (circuitOf C · least) s coinList)
      (openingBound (circuitOf C s least) (2 ^ 128) (radAt (circuitOf C s least)) (listAt (circuitOf C s least))
        (lanesBound (circuitOf C s least))) := by
  obtain ⟨h1, h2⟩ := m_range C s least large small narrow
  have := opening_sound_run coin numberBits digest digestBits D commit (circuitOf C · least) s σ lagrange skip pinned
    packing omega node leaf saltBits low _ _ _ coinList coinList_nodup h1 h2 (fun l => coinList_uniformAt _ l h2)
    packing_facts (listSize _ h1 h2) (lanesFold_deployed _ h1 h2)
  rwa [coinList_length] at this

/-- **The deployed errors** at S: the link's, the front's and the opening's counts at the deployed draws. The front's
    count is not split by phase: it is all in `zerocheck`, with `lincheck` and `ringSwitch` zero. -/
noncomputable def errors (S : Constraints) : Errors where
  link := ((24 + S.blocksLog) * coinList.length ^ (23 + S.blocksLog)) ^ 2
  zerocheck := frontBound S coinList.length * (openingProduct coinList S (zeroOpeningCoins S.m)).length
  lincheck := 0
  ringSwitch := 0
  opening := openingBound S (2 ^ 128) (radAt S) (listAt S) (lanesBound S)

/-- **Flock's soundness on its conversation at the deployed parameters, for any prover, with an extractor whose
    running time is not bounded**, at circuit statements: `conversation_sound_exhaustive_run` at F128, its packing, ω,
    low bits and the draws `coinList`, the statement's decoder `decode`. It is NOT knowledge soundness with an
    efficient extractor: the witness is extracted by a search over every table, whose time is not bounded. Hypotheses
    by kind. Of the parameters: `large`, `small`; the fixed coordinates' and the skip domain's checks are discharged
    (`pinned_independent`, `skipPolynomials`). Of the statement: `narrow`. The error is the deployed counts
    (`errors`). The list size is `Deployed.listSize`'s. -/
theorem conversation_sound_exhaustive_deployed (s : DecidedStatement D commit) (least : Nat) (large : 22 ≤ least)
    (small : least ≤ 35) (narrow : blockLog C s ≤ 35)
    (seeds : List (List (SessionCoins F128 (circuitOf C s least)))) :
    ConversationKnowledgeSoundness coin numberBits digest digestBits D RowOp.eval commit (circuitOf C · least)
      lagrange skip pinned packing omega node leaf saltBits low s
      (draws (draws coinList (24 + (circuitOf C s least).blocksLog)) 2)
      (runCoins D commit (circuitOf C · least) s coinList) seeds UsesSeed (errors (circuitOf C s least))
      (listAt (circuitOf C s least) 0) := by
  obtain ⟨h1, h2⟩ := m_range C s least large small narrow
  exact conversation_sound_exhaustive_run coin numberBits digest digestBits D RowOp.eval commit (circuitOf C · least)
    (decode C · least) lagrange skip pinned packing omega node leaf saltBits low s _ _ _ coinList seeds _
    (decode_correct C least) h1 h2 fixed pinned_independent skipPoints skipW skipO skipV
    skipPolynomials packing_facts (listSize _ h1 h2) (lanesFold_deployed _ h1 h2)
    coinList_nodup (fun l => coinList_uniformAt _ l h2) (by simp [errors]) le_rfl
    (by rw [coinList_length]; exact le_rfl)

end Constructions.FlockTyped.Deployed
