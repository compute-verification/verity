import Proofs.Constructions.FlockTyped.DeployedOpeningConverseLoop
import Flock.ZkLigerito
import constructions.FlockTyped.OpeningHidden

/-! Masked Flock's opening read from the deployed `Flock.Zk.ligerito`: its messages (`hiddenResponse`), its coins from
round k (`hiddenCoins`), its openings (`hiddenOpenings`), the record it returns (`hiddenRec`) and where it ends
(`hiddenEnd`); the proof's shape it reads (`HiddenShape`) and its coin counts (`HiddenAnswered`). -/
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open Constructions.FlockTyped
open _root_.Flock (F128 F256 LigeritoProof Round)

/-- **Masked Flock's opening messages**, read from the deployed proof and level 0's hiding messages: level 0's lane
messages but the last are `lanes`, its last is `after`, so level 0's fold carries no round messages; the levels below
the last, the last level's messages and the last word are the plain opening's. -/
def hiddenResponse (m : ℕ) (p : LigeritoProof) (z : _root_.Flock.Zk.Level0Msgs) : HiddenResponse ByteArray F128 F128 :=
  ⟨p.oodValues[0]!, unsaid p.messages[0]!, msgsFrom p 1 (firstLanes m - 1),
    ⟨unwide z.e0, unwide z.e1, unwide z.tPrime, z.ybar.toList.map unwide⟩, unsaid p.messages[firstLanes m]!,
    (openingResponse m p).folds.modifyHead (fun f => { f with rounds := [] }), (openingResponse m p).last,
    (openingResponse m p).word⟩

/-- **Masked Flock's opening coins**, read from the record's rounds from round k: level 0's point and batching coin at
k and k + 1, its lane coins from k + 2, the pair's two after them; from level 0's samples on, the plain opening's coins
from round k + 2. -/
def hiddenCoins (m : ℕ) (rs : Array Round) (k : ℕ) : HiddenCoins F128 :=
  ⟨{ openingCoins m rs (k + 2) with
      point := (coinsAt rs k).toList
      batch := oneAt rs (k + 1)
      folds := (openingCoins m rs (k + 2)).folds.modifyHead fun f => { f with rounds := widesFrom rs (k + 2) (firstLanes m) } },
    (wideAt rs (k + 2 + firstLanes m), wideAt rs (k + 3 + firstLanes m))⟩

/-- Level 0 of the masked schedule, as `checkHidden` reads it; its cap, the first stratum of its queries, can differ from
the plain level 0's. -/
def hiddenLevel0 (m : ℕ) : Level := (hiddenSchedule m).getD 0 ⟨0, 0, 0, 0⟩

/-- **Masked Flock's openings**, read from the deployed proof: the plain opening's, level 0's at the masked schedule's
queries. -/
def hiddenOpenings (m : ℕ) (word : F128 → Word) (p : LigeritoProof) : Openings ByteArray :=
  (openingsOf m word p).modifyHead fun _ =>
    queried word p.initialProof.rows p.initialProof.siblings p.initialProof.salts
      ((hiddenLevel0 m).d - (hiddenLevel0 m).cap) (hiddenQueries m)

/-- The round after masked Flock's opening, from round k. -/
def hiddenEnd (m k : ℕ) : ℕ := startAt m (k + 2) (levelsAt m - 1) + 7

/-- **The lane phase's record** the deployed run returns, from round k: the target, level 0's batching coin with its
out-of-domain value, its lane coins and the pair's coins. -/
def hiddenRec (m : ℕ) (T : F128) (p : LigeritoProof) (rs : Array Round) (k : ℕ) : _root_.Flock.Zk.L0Rec :=
  ⟨T, #[(oneAt rs (k + 1), p.oodValues[0]!)], ((widesFrom rs (k + 2) (firstLanes m)).map wide).toArray,
    (wide (hiddenCoins m rs k).pair.1, wide (hiddenCoins m rs k).pair.2)⟩

/-- **The proof's shape masked Flock's deployed opening reads**: `Shape`, but for level 0's siblings, one path a query
of the masked schedule, and level 0's padding, two coefficients a query. -/
def HiddenShape (m : ℕ) (cap : Array ByteArray) (p : LigeritoProof) (z : _root_.Flock.Zk.Level0Msgs) : Prop :=
  (p.initialCap == cap) = true ∧ p.messages.size = msgAt m (levelsAt m - 1) + 4 ∧
    p.oodValues.size = 2 * (levelsAt m - 1) + 1 ∧ p.claimNonces.size = 3 * (levelsAt m - 1) + 2 ∧
    p.queryNonces.size = levelsAt m ∧ p.consistencyNonces.size = levelsAt m ∧
    (∀ e ∈ cap, e.size = 64) ∧ (∀ s ∈ p.initialProof.siblings, s.size = 64) ∧
    p.initialProof.siblings.size = hiddenQueries m * ((hiddenLevel0 m).d - (hiddenLevel0 m).cap) ∧
    (∀ l < levelsAt m, 1 ≤ l → Widths m cap p l) ∧ z.ybar.size = 2 * hiddenQueries m

instance instDecidableHiddenShape (m : ℕ) (cap : Array ByteArray) (p : LigeritoProof)
    (z : _root_.Flock.Zk.Level0Msgs) : Decidable (HiddenShape m cap p z) := by
  unfold HiddenShape Widths; infer_instance

/-- **The coin counts masked Flock's deployed opening reads**, from round k: level 0's point and batching coin; its
lane coins and the pair's two, of K; level 0's next table's two points, each with its batching coin; level 0's
queries at the masked schedule, its consistency coins and its batching coin; and from round k + 2, the plain counts
of every level above 0 (`AnsweredAbove`). -/
structure HiddenAnswered (m : ℕ) (C : Array (Array F128)) (k : ℕ) : Prop where
  point : (C[k]!).size = m - 7
  batch : (C[k + 1]!).size = 1
  lanes : ∀ i < firstLanes m + 2, (C[k + 2 + i]!).size = 2
  samples : (C[k + 4 + firstLanes m]!).size = (levelAt m 0).cols + 1 ∧ (C[k + 5 + firstLanes m]!).size = 1 ∧
    (C[k + 6 + firstLanes m]!).size = (levelAt m 0).cols + 1 ∧ (C[k + 7 + firstLanes m]!).size = 1
  queries : (C[k + 8 + firstLanes m]!).size = hiddenQueries m ∧
    (C[k + 9 + firstLanes m]!).size = Nat.log2 (hiddenQueries m - 1) + 1 ∧ (C[k + 10 + firstLanes m]!).size = 1
  above : Converse.AnsweredAbove m C (k + 2)

open FlockSoundness.Refine (DimSeam LevelSeam) in
/-- **A deployed masked schedule at m is the typed masked one**: `MatchesAbove`, and its level 0 is the masked
schedule's level 0 field by field, with its seam; the padding has two coefficients a query of level 0. -/
def HiddenMatches (m : ℕ) (sch : _root_.Flock.Schedule) (tPad : ℕ) : Prop :=
  MatchesAbove m sch ∧ LevelSeam (sch.levels.getD 0 default) ∧
    (sch.levels.getD 0 default).q = (hiddenLevel0 m).queries ∧
    (sch.levels.getD 0 default).cols = (hiddenLevel0 m).cols ∧
    (sch.levels.getD 0 default).lanes = (hiddenLevel0 m).lanes ∧ (sch.levels.getD 0 default).d = (hiddenLevel0 m).d ∧
    (sch.levels.getD 0 default).cap = (hiddenLevel0 m).cap ∧
    (sch.levels.getD 0 default).strata.toList = (hiddenLevel0 m).strata ∧ 2 ≤ (hiddenLevel0 m).queries ∧
    (hiddenLevel0 m).lanes = firstLanes m ∧ (hiddenLevel0 m).cols = (levelAt m 0).cols ∧
    (levelAt m 1).cols + 3 = (levelAt m 0).cols ∧ 4 ≤ (levelAt m 0).cols + 1 ∧ tPad = 2 * hiddenQueries m

instance instDecidableMatchesAbove (m : ℕ) (sch : _root_.Flock.Schedule) : Decidable (MatchesAbove m sch) := by
  unfold MatchesAbove; infer_instance

instance instDecidableHiddenMatches (m : ℕ) (sch : _root_.Flock.Schedule) (tPad : ℕ) :
    Decidable (HiddenMatches m sch tPad) := by
  unfold HiddenMatches; infer_instance

/-- **The deployed masked schedule is the typed one** for 25 ≤ m ≤ 35. -/
theorem hiddenMatches_of (m : ℕ) (low : 25 ≤ m) (high : m ≤ 35) (sch : _root_.Flock.Schedule) (tPad : ℕ)
    (h : _root_.Flock.Zk.schedule false m = .ok (sch, tPad)) : HiddenMatches m sch tPad := by
  have key : ∀ q ∈ (_root_.Flock.Zk.schedule false m).toOption, HiddenMatches m q.1 q.2 := by
    interval_cases m <;> decide +kernel
  exact key (sch, tPad) (by rw [h]; rfl)

end Constructions.FlockTyped.Deployed
