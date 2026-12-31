module

-- The deployed schedule computes its levels with a range loop.
import all Init.Data.Range.Basic
public import Proofs.Constructions.FlockTyped.DeployedMaskedFrontContract
public import Proofs.Constructions.FlockTyped.VerifyCounts
public import Proofs.Constructions.FlockTyped.DeployedHiddenLevel
public import Proofs.Constructions.FlockTyped.DeployedInnerFrames

/-! **What the masked session takes of the deployed masked opening**: that an accepting run gives the typed check's clear
part and its rows (`OpeningRun`), and that it runs where the clear part holds (`OpeningRuns`). Beside them, that its coins
depend on the rounds' coins alone (`hiddenCoins_agree`), and that the coins its frames ask for are its counts
(`hiddenAnswered_of_sized`). -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open FlockSoundness FlockSoundness.Refine Verity
open _root_.Flock (F128 Stmt Setup Round Transcript Switched)
open _root_.Flock.RecAlgebra (Fits RunsT)

/-- The masked opening's check at the deployed data, on forms. -/
def hiddenAt (S : Constraints) (cap : Array ByteArray) (p : _root_.Flock.LigeritoProof) (z : _root_.Flock.Zk.Level0Msgs) (r : ℕ)
    (b : Batched F128 (Affine F128 (padCount S)) S) (R : Array Round) (k : ℕ) :=
  checkHidden omega packing.pack low _root_.Flock.Zk.PAD_C hmNode hmLeaf 1536 S r cap.toList b
    ((hiddenResponse S.m p z).over (S := S) (fun s x => Affine.received x s.index) Affine.clear) (hiddenCoins S.m R k)
    (hiddenOpenings S.m word p)

/-- What a run of the deployed masked opening gives, from the round after the ring switch's. -/
def OpeningRun (S : Constraints) : Prop := ∀ (sch : _root_.Flock.Schedule) (tPad : ℕ) (T : F128) (cap : Array ByteArray)
  (p : _root_.Flock.LigeritoProof) (z : _root_.Flock.Zk.Level0Msgs) (r : ℕ) (cs : Fin S.claims → Claim F128 F128 S)
  (b : Batched F128 (Affine F128 (padCount S)) S) (rs : Array Round) (P : ByteArray) (rec : _root_.Flock.Zk.L0Rec) (t' : Transcript),
  _root_.Flock.Zk.schedule false S.m = .ok (sch, tPad) → r < 2 → RoundsWF rs →
  (∀ k < S.claims, (rs[switchStart S + k]!).coins.size = 7) → b.total = Affine.clear T →
  b.basis = switchBasis packing S cs (ringSwitchCoins S rs (switchStart S)) →
  _root_.Flock.Zk.ligerito _root_.Flock.MerkleScheme.hm96Sha512 sch T cap p
    (_root_.Flock.basis (switched S (claimsOf cs) rs (switchStart S))) ⟨tPad, r, z⟩ ⟨rs, openingStart S, P⟩ = .ok (rec, t') →
  let v := hiddenAt S cap p z r b rs (openingStart S)
  HiddenShape S.m cap p z ∧ Hold v.2.1 ∧ v.2.2 = true ∧
    (∀ lg, _root_.Flock.Zk.ligeritoConstraints (layoutOf S) rec p z = .ok lg → RowsAre lg v.1) ∧
    t'.rounds = rs ∧ t'.k = hiddenEnd S.m (openingStart S)

/-- That the deployed masked opening runs where the typed one's clear part holds, over a coin array's rounds; its record
    and its constraints' rows are the coin array's. -/
def OpeningRuns (S : Constraints) : Prop := ∀ (sch : _root_.Flock.Schedule) (tPad : ℕ) (T : F128) (cap : Array ByteArray)
  (p : _root_.Flock.LigeritoProof) (z : _root_.Flock.Zk.Level0Msgs) (r : ℕ) (cs : Fin S.claims → Claim F128 F128 S)
  (b : Batched F128 (Affine F128 (padCount S)) S) (κ : Array (Array F128)),
  _root_.Flock.Zk.schedule false S.m = .ok (sch, tPad) → r < 2 →
  (∀ k < S.claims, (κ[switchStart S + k]!).size = 7) → b.total = Affine.clear T →
  b.basis = switchBasis packing S cs (ringSwitchCoins S (Converse.roundsOf κ) (switchStart S)) →
  HiddenAnswered S.m κ (openingStart S) → HiddenShape S.m cap p z →
  let v := hiddenAt S cap p z r b (Converse.roundsOf κ) (openingStart S)
  Hold v.2.1 → v.2.2 = true →
    ∃ rec lg, RunsT κ (_root_.Flock.Zk.ligerito _root_.Flock.MerkleScheme.hm96Sha512 sch T cap p
        (_root_.Flock.basis (switched S (claimsOf cs) (Converse.roundsOf κ) (switchStart S))) ⟨tPad, r, z⟩)
          (openingStart S) (hiddenEnd S.m (openingStart S)) rec ∧
      _root_.Flock.Zk.ligeritoConstraints (layoutOf S) rec p z = .ok lg ∧ RowsAre lg v.1

theorem hiddenCoins_agree (m : ℕ) (R R' : Array Round) (k : ℕ) (same : ∀ j : ℕ, (R[j]!).coins = (R'[j]!).coins) :
    hiddenCoins m R k = hiddenCoins m R' k := by
  have e : coinsAt R = coinsAt R' := funext same
  have one : oneAt R = oneAt R' := by unfold oneAt; rw [e]
  have wide : wideAt R = wideAt R' := by unfold wideAt; rw [e]
  simp only [hiddenCoins, openingCoins, foldCoinsAt, queryCoinsAt, widesFrom, e, one, wide]

/-- The masked opening's squeeze sizes: the plain opening's, with the pair's two coins after level 0's lanes. -/
def hiddenSizes (sch : _root_.Flock.Schedule) : List ℕ :=
  [sch.n, 1] ++ List.replicate sch.k0 2 ++ [2, 2] ++ [sch.n - sch.k0 + 1, 1, sch.n - sch.k0 + 1, 1] ++
    querySizes (sch.levels.getD 0 default) ++ (List.range' 0 (sch.levels.size - 1)).flatMap (levelSizes sch)

/-- Entry i of a list of sizes is v. -/
def EntryIs (L : List ℕ) (i v : ℕ) : Prop := i < L.length ∧ L[i]! = v

instance instDecidableEntryIs (L : List ℕ) (i v : ℕ) : Decidable (EntryIs L i v) := by unfold EntryIs; infer_instance

/-- The counts `HiddenAnswered` asks for, as entries of a list of sizes. -/
def HiddenCountsIn (m : ℕ) (L : List ℕ) : Prop :=
  EntryIs L 0 (m - 7) ∧ EntryIs L 1 1 ∧ (∀ i < firstLanes m + 2, EntryIs L (2 + i) 2) ∧
    (EntryIs L (4 + firstLanes m) ((levelAt m 0).cols + 1) ∧ EntryIs L (5 + firstLanes m) 1 ∧
      EntryIs L (6 + firstLanes m) ((levelAt m 0).cols + 1) ∧ EntryIs L (7 + firstLanes m) 1) ∧
    (EntryIs L (8 + firstLanes m) (hiddenQueries m) ∧ EntryIs L (9 + firstLanes m) (Nat.log2 (hiddenQueries m - 1) + 1) ∧
      EntryIs L (10 + firstLanes m) 1) ∧
    (∀ l < levelsAt m, 1 ≤ l → ∀ i < (levelAt m l).lanes, EntryIs L (startAt m 2 l + i) 2) ∧
    (∀ l < levelsAt m - 1, 1 ≤ l → EntryIs L (startAt m 2 l + (levelAt m l).lanes) ((levelAt m l).cols + 1) ∧
      EntryIs L (startAt m 2 l + (levelAt m l).lanes + 1) 1 ∧
      EntryIs L (startAt m 2 l + (levelAt m l).lanes + 2) ((levelAt m l).cols + 1) ∧
      EntryIs L (startAt m 2 l + (levelAt m l).lanes + 3) 1) ∧
    ∀ l < levelsAt m, 1 ≤ l → EntryIs L (Converse.queryAt m 2 l) (levelAt m l).queries ∧
      EntryIs L (Converse.queryAt m 2 l + 1) (Nat.log2 ((levelAt m l).queries - 1) + 1) ∧ EntryIs L (Converse.queryAt m 2 l + 2) 1

instance instDecidableHiddenCountsIn (m : ℕ) (L : List ℕ) : Decidable (HiddenCountsIn m L) := by
  unfold HiddenCountsIn; infer_instance

theorem hiddenSizes_counts {m : ℕ} (low : 25 ≤ m) (high : m ≤ 35) {sch : _root_.Flock.Schedule} {tPad : ℕ}
    (hs : _root_.Flock.Zk.schedule false m = .ok (sch, tPad)) :
    HiddenCountsIn m (hiddenSizes sch) ∧ (hiddenSizes sch).length = hiddenEnd m 0 := by
  have key : ∀ k : Fin 11, (match _root_.Flock.Zk.schedule false (k.val + 25) with
      | .ok (sch, _) => decide (HiddenCountsIn (k.val + 25) (hiddenSizes sch) ∧
          (hiddenSizes sch).length = hiddenEnd (k.val + 25) 0)
      | .error _ => true) = true := by decide +kernel
  have := key ⟨m - 25, by omega⟩
  simpa only [show m - 25 + 25 = m by omega, hs, decide_eq_true_eq] using this

/-- A level's first round, counted from the opening's. -/
theorem startAt_add (m k l : ℕ) : startAt m (k + 2) l = k + startAt m 2 l := by
  unfold startAt; split <;> omega

/-- **Coins of the frames' sizes are the masked opening's counts.** -/
theorem hiddenAnswered_of_sized {m : ℕ} (low : 25 ≤ m) (high : m ≤ 35) {sch : _root_.Flock.Schedule} {tPad : ℕ}
    (hs : _root_.Flock.Zk.schedule false m = .ok (sch, tPad)) {κ : Array (Array F128)} {k : ℕ}
    (sized : Sized κ k (hiddenSizes sch)) : HiddenAnswered m κ k := by
  obtain ⟨⟨a, b, c, d, e, f, g, h⟩, -⟩ := hiddenSizes_counts low high hs
  have at_ : ∀ {i v j : ℕ}, EntryIs (hiddenSizes sch) i v → k + i = j → (κ[j]!).size = v :=
    fun p q => q ▸ sized.at p.1 p.2
  have q : ∀ l, Converse.queryAt m (k + 2) l = k + Converse.queryAt m 2 l := fun l => by
    unfold Converse.queryAt; rw [startAt_add m k l]; omega
  refine ⟨at_ a rfl, at_ b rfl, fun i hi => at_ (c i hi) (by omega), ⟨at_ d.1 (by omega), at_ d.2.1 (by omega),
    at_ d.2.2.1 (by omega), at_ d.2.2.2 (by omega)⟩, ⟨at_ e.1 (by omega), at_ e.2.1 (by omega), at_ e.2.2 (by omega)⟩,
    ⟨fun l hl one i hi => at_ (f l hl one i hi) (by rw [startAt_add m k l]; omega), fun l hl one => ?_, fun l hl one => ?_⟩⟩
  · obtain ⟨w, x, y, z⟩ := g l (by omega) one
    rw [startAt_add m k l]
    exact ⟨at_ w (by omega), at_ x (by omega), at_ y (by omega), at_ z (by omega)⟩
  · obtain ⟨x, y, z⟩ := h l hl one
    rw [q]
    exact ⟨at_ x rfl, at_ y (by omega), at_ z (by omega)⟩

end Constructions.FlockTyped.Deployed
