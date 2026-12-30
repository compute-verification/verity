import Proofs.Constructions.FlockTyped.OpeningSoundRun
import Proofs.Constructions.FlockTyped.OpeningLanesFold
import Proofs.Constructions.FlockTyped.DeployedCoins
import Proofs.Constructions.FlockTyped.StatementLaw

/-! The opening's count and the exhaustive soundness at the deployed parameters, at a circuit statement: the field F128,
its packing, its ω, its low bits and every number of F128 once as the draws (`coinList`). The checks on the parameters
are discharged here: the packing's facts (`packing_facts`), m from 22 to 35 (`m_range`), the draws distinct
(`coinList_nodup`), each level's model level good (`levels_good`) so that the lane coins fold at the deployed radius
(`radAt`, `within_radAt`, `lanesFold_deployed`), and K a domain (`wideDomain`); the lists are the model's (`listAt`)
(`opening_sound_deployed`, `conversation_sound_exhaustive_deployed`). -/
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open Verity Verity.Security Rounds Rounds.Execution Common
open Constructions.Common (seqs)
open _root_.Flock (F128)

/-- The constraints of a circuit statement (`Deployed.constraints` is a deployed statement's). -/
local notation "circuitOf" => Constructions.FlockTyped.constraints

/-- K, the numbers of the opening's field over F128, is a domain: it embeds in the model's field. -/
instance wideDomain : IsDomain (Wide F128) := Function.Injective.isDomain toK toK_injective

theorem levelsAt_le (m : Nat) : levelsAt m ≤ 7 := by unfold levelsAt; split_ifs <;> omega

/-- **Every level of a schedule at 22 ≤ m ≤ 35 is good as the model's**: its rate, columns and length in range. -/
theorem levels_good (m : Nat) (h1 : 22 ≤ m) (h2 : m ≤ 35) :
    ∀ l ≤ lastIndex m, (modelLevel (levelOf m l)).Ok ∧ (modelLevel (levelOf m l)).Fits := by
  have all : ∀ m < 36, 22 ≤ m → ∀ l < 8, l ≤ lastIndex m →
      (modelLevel (levelOf m l)).Ok ∧ (modelLevel (levelOf m l)).Fits := by decide
  intro l hl
  have : lastIndex m ≤ 6 := by
    have := levelsAt_le m
    rw [lastIndex, length_schedule]; omega
  exact all m (by omega) h1 l (by omega) hl

/-- The lane coins' fold count at the deployed draws: `lanesFold`'s at level l. -/
noncomputable def lanesBound (S : Constraints) (l : Nat) : Nat :=
  (2 ^ (levelOf S.m l).lanes - 1) * ⌊(modelLevel (levelOf S.m l)).mcaA⌋₊ *
    (2 ^ 128 * 2 ^ 128) ^ ((levelOf S.m l).lanes - 1)

/-- **The deployed radius** at level l: the positions of the level's 2^d within the model's proximity radius
    `1 − √ρ − η` (`Level.radius`, η = 1/200), rounded down. -/
noncomputable def radAt (S : Constraints) (l : Nat) : Nat :=
  ⌊(2 : ℝ) ^ (levelOf S.m l).d * (modelLevel (levelOf S.m l)).radius⌋₊

/-- **The deployed list** at level l: the model's list bound `100·2^r` (`Accounting.Level.listBound`). -/
def listAt (S : Constraints) (l : Nat) : Nat := (modelLevel (levelOf S.m l)).listBound

theorem radius_nonneg (lv : FlockSoundness.Accounting.Level) (h : 1 ≤ lv.logInvRate) : 0 ≤ lv.radius := by
  unfold FlockSoundness.Accounting.Level.radius FlockSoundness.Accounting.Level.rate FlockSoundness.Accounting.eta
  have hr : (2⁻¹ : ℝ) ^ lv.logInvRate ≤ (199 / 200) ^ 2 :=
    (pow_le_of_le_one (by norm_num) (by norm_num) (by omega)).trans (by norm_num)
  have := Real.sqrt_le_sqrt hr
  rw [Real.sqrt_sq (by norm_num)] at this
  linarith

/-- **The deployed radius is within the model's** at every level, at 22 ≤ m ≤ 35. -/
theorem within_radAt (S : Constraints) (h1 : 22 ≤ S.m) (h2 : S.m ≤ 35) : ∀ l ≤ lastIndex S.m,
    (radAt S l : ℝ) ≤ 2 ^ (levelOf S.m l).d * (modelLevel (levelOf S.m l)).radius := fun l hl =>
  Nat.floor_le (mul_nonneg (pow_nonneg (by norm_num) _) (radius_nonneg _ (levels_good S.m h1 h2 l hl).1.1))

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
    `openingBound S (2^128) (listAt S) (lanesBound S) eQueries eLastQueries`: with n = 2^128 and, per level l,
    lanes k_l, `outerCount S n` the choices of the other blocks (`length_outerDraws`), this is
    `outerCount batch · listAt 0 + Σ_{l ≤ R} outerCount (laneSlot l) · (lanesBound l + listAt l · k_l · 2·(n²)^(k_l−1))
    + Σ_{l < R} (outerCount (samples l) · samplesBound m listAt n l + eQueries l) + eLastQueries`, with
    `listAt l = 100·2^(rate l)` and `lanesBound l = (2^k_l − 1)·⌊mcaA l⌋·(n²)^(k_l−1)`. Hypotheses by kind. Of the
    parameters: `large`, `small` (`least`). Of the statement: `narrow`. Of the verifier: `sent` (`LanesSent`).
    `Prop`s still to be proved: `size` (`ListSize` at the deployed code, radius and list), `queries` (`Queries`) and
    `lastQueries` (`LastQueries`). No assumption on the prover. -/
theorem opening_sound_deployed (σ : Strategy) (s : DecidedStatement D commit) (least : Nat) (large : 22 ≤ least)
    (small : least ≤ 35) (narrow : blockLog C s ≤ 35) (eQueries : Nat → Nat) (eLastQueries : Nat)
    (size : ListSize packing omega (circuitOf C s least) (radAt (circuitOf C s least)) (listAt (circuitOf C s least)))
    (sent : LanesSent packing omega node leaf saltBits low (circuitOf C s least))
    (queries : Queries lagrange skip pinned packing omega node leaf saltBits low (circuitOf C s least)
      (response coin numberBits digest digestBits D commit (circuitOf C · least) s σ)
      (fun w l c => coinsBefore coin numberBits c (closeMove (circuitOf C s least) numberBits w (l - 1)))
      (radAt (circuitOf C s least))
      (runCoins D commit (circuitOf C · least) s coinList) eQueries)
    (lastQueries : LastQueries lagrange skip pinned packing omega node leaf saltBits low (circuitOf C s least)
      (response coin numberBits digest digestBits D commit (circuitOf C · least) s σ)
      (fun w l c => coinsBefore coin numberBits c (closeMove (circuitOf C s least) numberBits w (l - 1)))
      (radAt (circuitOf C s least))
      (runCoins D commit (circuitOf C · least) s coinList) eLastQueries) :
    OpeningSound lagrange skip pinned packing omega node leaf saltBits low (circuitOf C s least)
      (response coin numberBits digest digestBits D commit (circuitOf C · least) s σ)
      (fun w l c => coinsBefore coin numberBits c (closeMove (circuitOf C s least) numberBits w (l - 1)))
      (radAt (circuitOf C s least) 0)
      (runCoins D commit (circuitOf C · least) s coinList)
      (openingBound (circuitOf C s least) (2 ^ 128) (listAt (circuitOf C s least)) (lanesBound (circuitOf C s least))
        eQueries eLastQueries) := by
  obtain ⟨h1, h2⟩ := m_range C s least large small narrow
  have := opening_sound_run coin numberBits digest digestBits D commit (circuitOf C · least) s σ lagrange skip pinned
    packing omega node leaf saltBits low _ _ _ eQueries eLastQueries coinList coinList_nodup h1 h2 packing_facts
    size (lanesFold_deployed _ h1 h2) sent queries lastQueries
  rwa [coinList_length] at this

/-- **Flock's soundness on its conversation at the deployed parameters, for any prover, with an extractor whose
    running time is not bounded**, at circuit statements: `conversation_sound_exhaustive_run` at F128, its packing, ω,
    low bits and the draws `coinList`, the statement's decoder `decode`. It is NOT knowledge soundness with an
    efficient extractor: the witness is extracted by a search over every table, whose time is not bounded. Hypotheses
    by kind. Of the parameters: `large`, `small`, and `indep`, `P` (the fixed coordinates' and the skip domain's
    checks, not discharged here). Of the statement: `narrow`. Of the draws: `front`, `link`, `opening` (the
    error's parts at least the counts). Of the verifier: `sent` (`LanesSent`). `Prop`s still to be proved: `size`
    (`ListSize` at the deployed code, radius `radAt` and list `listAt`), and `queries` (`Queries`) and `lastQueries`
    (`LastQueries`) at the run of every prover σ. The error's opening part is `opening_sound_deployed`'s bound. -/
theorem conversation_sound_exhaustive_deployed (s : DecidedStatement D commit) (least : Nat) (large : 22 ≤ least)
    (small : least ≤ 35) (narrow : blockLog C s ≤ 35) (eQueries : Nat → Nat) (eLastQueries : Nat)
    (seeds : List (List (SessionCoins F128 (circuitOf C s least)))) (e : Errors)
    (indep : PinnedIndependent pinned)
    (d : Fin 64 → F128) (W O V : Fin 64 → Polynomial F128) (P : SkipPolynomials lagrange skip d W O V)
    (size : ListSize packing omega (circuitOf C s least) (radAt (circuitOf C s least)) (listAt (circuitOf C s least)))
    (sent : LanesSent packing omega node leaf saltBits low (circuitOf C s least))
    (queries : ∀ σ, Queries lagrange skip pinned packing omega node leaf saltBits low (circuitOf C s least)
      (response coin numberBits digest digestBits D commit (circuitOf C · least) s σ)
      (fun w l c => coinsBefore coin numberBits c (closeMove (circuitOf C s least) numberBits w (l - 1)))
      (radAt (circuitOf C s least))
      (runCoins D commit (circuitOf C · least) s coinList) eQueries)
    (lastQueries : ∀ σ, LastQueries lagrange skip pinned packing omega node leaf saltBits low (circuitOf C s least)
      (response coin numberBits digest digestBits D commit (circuitOf C · least) s σ)
      (fun w l c => coinsBefore coin numberBits c (closeMove (circuitOf C s least) numberBits w (l - 1)))
      (radAt (circuitOf C s least))
      (runCoins D commit (circuitOf C · least) s coinList) eLastQueries)
    (front : frontBound (circuitOf C s least) coinList.length *
      (openingProduct coinList (circuitOf C s least) (zeroOpeningCoins (circuitOf C s least).m)).length ≤
        e.zerocheck + e.lincheck + e.ringSwitch)
    (link : (24 + (circuitOf C s least).blocksLog) * coinList.length ^ (23 + (circuitOf C s least).blocksLog) *
      coinList.length ^ (24 + (circuitOf C s least).blocksLog) ≤ e.link)
    (opening : openingBound (circuitOf C s least) (2 ^ 128) (listAt (circuitOf C s least))
      (lanesBound (circuitOf C s least)) eQueries eLastQueries ≤ e.opening) :
    ConversationKnowledgeSoundness coin numberBits digest digestBits D RowOp.eval commit (circuitOf C · least)
      lagrange skip pinned packing omega node leaf saltBits low s
      (draws (draws coinList (24 + (circuitOf C s least).blocksLog)) 2)
      (runCoins D commit (circuitOf C · least) s coinList) seeds (fun _ => True) e
      (listAt (circuitOf C s least) 0) := by
  obtain ⟨h1, h2⟩ := m_range C s least large small narrow
  exact conversation_sound_exhaustive_run coin numberBits digest digestBits D RowOp.eval commit (circuitOf C · least)
    (decode C · least) lagrange skip pinned packing omega node leaf saltBits low s _ _ _ eQueries eLastQueries
    coinList seeds e (decode_correct C least) h1 h2 fixed indep d W O V P packing_facts size
    (lanesFold_deployed _ h1 h2) sent queries lastQueries coinList_nodup front link (by rwa [coinList_length])

end Constructions.FlockTyped.Deployed
