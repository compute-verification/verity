module

-- Kernel evaluation of fast100 unfolds the loop over schedule levels.
import all Init.Data.Range.Basic
public import Proofs.Constructions.FlockTyped.DeployedOpeningResidual

/-! The deployed opening (`Flock.ligerito`) against the typed `checkOpening`, on the same response numbers, coins and
opened rows: the typed response, coins and openings are read from the deployed proof and the record's rounds
(`openingResponse`, `openingCoins`, `openingsOf`). -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open _root_.Flock (F128 F256 LigeritoProof Round)

/-! ## The maps -/

/-- A number of the deployed `F256` as two words. -/
def unwide (x : F256) : Wide F128 := ⟨x.c0, x.c1⟩

/-- A deployed message as the typed one. -/
def unsaid (m : F256 × F256) : Said F128 := (unwide m.1, unwide m.2)

theorem said_unsaid (m : F256 × F256) : said (unsaid m) = m := rfl

/-- Round j's coins. -/
def coinsAt (rs : Array Round) (j : ℕ) : Array F128 := (rs[j]!).coins

/-- Round j's coin, of E. -/
def oneAt (rs : Array Round) (j : ℕ) : F128 := (coinsAt rs j).getD 0 0

/-- Round j's coin, of K. -/
def wideAt (rs : Array Round) (j : ℕ) : Wide F128 := ⟨(coinsAt rs j).getD 0 0, (coinsAt rs j).getD 1 0⟩

/-- The first round of level l's lane coins, from round k: level 0's after its point and its batching coin, each later
level's after the eleven rounds of the level before (level 0's after its k0 lane coins and seven more). -/
def startAt (m k l : ℕ) : ℕ := if l = 0 then k + 2 else k + firstLanes m + 9 + 11 * (l - 1)

/-- A level's query coins from round j: its queries, its consistency coins, its batching coin. -/
def queryCoinsAt (rs : Array Round) (j : ℕ) : QueryCoins F128 :=
  ⟨(coinsAt rs j).toList, (coinsAt rs (j + 1)).toList, oneAt rs (j + 2)⟩

/-- A level's coins below the last, its lanes from round j. -/
def foldCoinsAt (rs : Array Round) (lanes j : ℕ) : FoldCoins F128 :=
  ⟨(List.range lanes).map fun i => wideAt rs (j + i),
    [((coinsAt rs (j + lanes)).toList, oneAt rs (j + lanes + 1)),
      ((coinsAt rs (j + lanes + 2)).toList, oneAt rs (j + lanes + 3))],
    queryCoinsAt rs (j + lanes + 4)⟩

/-- **The opening's coins**, read from the record's rounds from round k. -/
def openingCoins (m : ℕ) (rs : Array Round) (k : ℕ) : OpeningCoins F128 :=
  ⟨(coinsAt rs k).toList, oneAt rs (k + 1),
    (List.range (levelsAt m - 1)).map fun l => foldCoinsAt rs (levelAt m l).lanes (startAt m k l),
    (List.range 4).map (fun i => wideAt rs (startAt m k (levelsAt m - 1) + i)),
    queryCoinsAt rs (startAt m k (levelsAt m - 1) + 4)⟩

/-- The first message of level l's lane rounds: level 0's after the first message, each later level's after the seven
messages of the level before (level 0's after its k0 and three more). -/
def msgAt (m l : ℕ) : ℕ := if l = 0 then 1 else firstLanes m + 4 + 7 * (l - 1)

/-- A level's messages below the last. -/
def foldAt (m : ℕ) (p : LigeritoProof) (l : ℕ) : Fold ByteArray F128 :=
  ⟨(List.range (levelAt m l).lanes).map fun i => unsaid p.messages[msgAt m l + i]!,
    (p.recursiveCaps[l]!).toList,
    [(p.oodValues[2 * l + 1]!, unsaid p.messages[msgAt m l + (levelAt m l).lanes]!),
      (p.oodValues[2 * l + 2]!, unsaid p.messages[msgAt m l + (levelAt m l).lanes + 1]!)],
    unsaid p.messages[msgAt m l + (levelAt m l).lanes + 2]!⟩

/-- **The opening's response**, read from the deployed proof. -/
def openingResponse (m : ℕ) (p : LigeritoProof) : OpeningResponse ByteArray F128 :=
  ⟨p.oodValues[0]!, unsaid p.messages[0]!, (List.range (levelsAt m - 1)).map (foldAt m p),
    (List.range 4).map (fun i => unsaid p.messages[msgAt m (levelsAt m - 1) + i]!), p.finalProof.yr.toList⟩

/-- Level l's opened rows, siblings and salts in the deployed proof. -/
def openedAt (m : ℕ) (p : LigeritoProof) (l : ℕ) : Array (Array F128) × Array ByteArray × Array ByteArray :=
  if l = 0 then (p.initialProof.rows, p.initialProof.siblings, p.initialProof.salts)
  else if l < levelsAt m - 1 then
    ((p.recursiveProofs[l - 1]!).rows, (p.recursiveProofs[l - 1]!).siblings, (p.recursiveProofs[l - 1]!).salts)
  else (p.finalProof.rows, p.finalProof.siblings, p.finalProof.salts)

/-- **The opening's openings**, read from the deployed proof: a query's path is its d − c siblings. -/
def openingsOf (m : ℕ) (word : F128 → Word) (p : LigeritoProof) : Openings ByteArray :=
  (List.range (levelsAt m)).map fun l =>
    queried word (openedAt m p l).1 (openedAt m p l).2.1 (openedAt m p l).2.2
      ((levelAt m l).d - (levelAt m l).cap) (levelAt m l).queries

/-! ## The schedule's facts the run reads -/

open FlockSoundness.Refine (DimSeam LevelSeam) in
/-- A deployed schedule at m is the typed one, field by field, with `FlockSoundness`'s seams. -/
def Matches (m : ℕ) (sch : _root_.Flock.Schedule) : Prop :=
  sch.n = m - 7 ∧ sch.k0 = firstLanes m ∧ sch.ext = lastCols m ∧ sch.levels.size = levelsAt m ∧ DimSeam sch ∧
    3 ≤ levelsAt m ∧ ∀ l < levelsAt m, LevelSeam (sch.levels.getD l default) ∧
      (sch.levels.getD l default).q = (levelAt m l).queries ∧ (sch.levels.getD l default).cols = (levelAt m l).cols ∧
      (sch.levels.getD l default).lanes = (levelAt m l).lanes ∧ (sch.levels.getD l default).d = (levelAt m l).d ∧
      (sch.levels.getD l default).cap = (levelAt m l).cap ∧
      (sch.levels.getD l default).strata.toList = (levelAt m l).strata ∧ 2 ≤ (levelAt m l).queries ∧
      (levelAt m l).lanes = (if l = 0 then firstLanes m else 4) ∧
      (l + 1 < levelsAt m → (levelAt m (l + 1)).cols + 3 = (levelAt m l).cols) ∧ 4 ≤ (levelAt m l).cols + 1

open FlockSoundness.Refine (DimSeam LevelSeam) in
/-- **What the deployed loop and final check read of a schedule**: `Matches` at the levels above level 0, whose queries,
cap and strata the masked schedule changes. -/
def MatchesAbove (m : ℕ) (sch : _root_.Flock.Schedule) : Prop :=
  sch.n = m - 7 ∧ sch.k0 = firstLanes m ∧ sch.ext = lastCols m ∧ sch.levels.size = levelsAt m ∧ DimSeam sch ∧
    3 ≤ levelsAt m ∧ ∀ l < levelsAt m, 1 ≤ l → LevelSeam (sch.levels.getD l default) ∧
      (sch.levels.getD l default).q = (levelAt m l).queries ∧ (sch.levels.getD l default).cols = (levelAt m l).cols ∧
      (sch.levels.getD l default).lanes = (levelAt m l).lanes ∧ (sch.levels.getD l default).d = (levelAt m l).d ∧
      (sch.levels.getD l default).cap = (levelAt m l).cap ∧
      (sch.levels.getD l default).strata.toList = (levelAt m l).strata ∧ 2 ≤ (levelAt m l).queries ∧
      (levelAt m l).lanes = (if l = 0 then firstLanes m else 4) ∧
      (l + 1 < levelsAt m → (levelAt m (l + 1)).cols + 3 = (levelAt m l).cols) ∧ 4 ≤ (levelAt m l).cols + 1

theorem Matches.above {m : ℕ} {sch : _root_.Flock.Schedule} (h : Matches m sch) : MatchesAbove m sch :=
  ⟨h.1, h.2.1, h.2.2.1, h.2.2.2.1, h.2.2.2.2.1, h.2.2.2.2.2.1, fun l hl _ => h.2.2.2.2.2.2 l hl⟩

instance instDecidableMatches (m : ℕ) (sch : _root_.Flock.Schedule) : Decidable (Matches m sch) := by unfold Matches; infer_instance

/-- **The deployed schedule matches the typed one** at every m it serves. -/
theorem matches_of (m : ℕ) (low : 22 ≤ m) (high : m ≤ 35) : ∀ sch ∈ _root_.Flock.fast100 m, Matches m sch := by
  interval_cases m <;> decide +kernel

/-! ## What the run carries between levels -/

/-- Level l's cap: the commitment's at level 0, the proof's (l − 1)-th recursive cap above. -/
def capOf (cap : Array ByteArray) (p : LigeritoProof) (l : ℕ) : Array ByteArray :=
  if l = 0 then cap else p.recursiveCaps[l - 1]!

/-- Level l's query positions, on its query coins. -/
def posOf (m : ℕ) (rs : Array Round) (k l : ℕ) : List ℕ :=
  positions (fun c : F128 => c.lo.toNat) (levelAt m l) (coinsAt rs (startAt m k l + (levelAt m l).lanes +
    if l + 1 < levelsAt m then 4 else 0)).toList

/-- The digests' widths and the siblings' count at level l, which the typed paths cannot see. -/
def Widths (m : ℕ) (cap : Array ByteArray) (p : LigeritoProof) (l : ℕ) : Prop :=
  (∀ e ∈ capOf cap p l, e.size = 64) ∧ (∀ s ∈ (openedAt m p l).2.1, s.size = 64) ∧
    (openedAt m p l).2.1.size = (levelAt m l).queries * ((levelAt m l).d - (levelAt m l).cap)

/-- Level l's paths, as the typed check reads them. -/
def PathsAt (m : ℕ) (node : ByteArray → ByteArray → ByteArray) (leaf : List Word → List Bool → ByteArray) (saltBits : ℕ)
    (word : F128 → Word) (cap : Array ByteArray) (p : LigeritoProof) (rs : Array Round) (k l : ℕ) : Prop :=
  paths node leaf saltBits (levelAt m l) ((capOf cap p l).toList) (posOf m rs k l)
    ((openingsOf m word p).getD l ⟨[], [], []⟩) = true

/-- **What the deployed run carries into level l ≥ 1** and the typed state there: the record's cursor at level l's
lane coins, the deployed claim tracking the typed one, the proof's cursors, the contexts as the typed samples and
queries, and the loop's split dimension, previous cap and levels. -/
structure Sim (m : ℕ) (p : LigeritoProof) (rs : Array Round) (k l : ℕ)
    (v : ℕ × Array ByteArray × Array (Array F256) × ℕ) (st : _root_.Flock.LState) (t : _root_.Flock.Transcript)
    (s : Carried F128 F128) : Prop where
  rounds : t.rounds = rs
  at_ : t.k = startAt m k l
  tracks : Tracks s.claim st.s st.q
  msg : st.msg = msgAt m l
  ood : st.ood = 2 * l + 1
  cbn : st.cbn = 3 * l + 1
  qn : st.qn = l
  cn : st.cn = l
  samples : st.oods = (s.samples.map oodCtx).toArray
  cons : st.conss = (s.cons.map consCtx).toArray
  split : v.1 = (levelAt m l).cols + 4
  prev : v.2.1 = p.recursiveCaps[l - 1]!
  levels : v.2.2.1 = levelArrays s.levels
  lsize : v.2.2.1.size = l - 1
  lanes : ∀ x ∈ v.2.2.1.toList, x.size = 4

/-! ## What the typed check cannot see -/

/-- **The deployed refusals the typed check cannot see**: the initial cap is the commitment's; the proof's lists hold
exactly the messages, out-of-domain values and nonces the run reads (none exhausted, none left over); every level's
digests have 64 bytes and its siblings are its paths'. -/
def Shape (m : ℕ) (cap : Array ByteArray) (p : LigeritoProof) : Prop :=
  (p.initialCap == cap) = true ∧ p.messages.size = msgAt m (levelsAt m - 1) + 4 ∧
    p.oodValues.size = 2 * (levelsAt m - 1) + 1 ∧ p.claimNonces.size = 3 * (levelsAt m - 1) + 2 ∧
    p.queryNonces.size = levelsAt m ∧ p.consistencyNonces.size = levelsAt m ∧ ∀ l < levelsAt m, Widths m cap p l

end Constructions.FlockTyped.Deployed
