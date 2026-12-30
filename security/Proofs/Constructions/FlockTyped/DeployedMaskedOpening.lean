import Proofs.Constructions.FlockTyped.DeployedMaskedOpeningContract
import Proofs.Constructions.FlockTyped.DeployedSessionConverse
import Proofs.Flock.Soundness.Discharge.ZkExec.RunsSeams

/-! **The masked opening's contract from its two laws**: an accepting run of `Flock.Zk.ligerito` is the typed check
(`HiddenRun`), and the typed check makes it run (`HiddenRuns`), for any basis that is the typed one at the original
point. At the ring switch's basis they give `OpeningRun` and `OpeningRuns` (`openingRun_of`, `openingRuns_of`). -/
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open Constructions.FlockTyped FlockSoundness FlockSoundness.Refine Verity
open _root_.Flock (F128 F256 Round Transcript)
open _root_.Flock.RecAlgebra (RunsT)

/-- The masked opening's level 0 lane coins, from round k. -/
def hiddenLanes (m : ℕ) (rs : Array Round) (k : ℕ) : List (Wide F128) := widesFrom rs (k + 2) (firstLanes m)

/-- An accepting run of the deployed masked opening, at the ring switch's basis, is the typed check. -/
def HiddenRun (S : Constraints) : Prop := 25 ≤ S.m → S.m ≤ 35 → ∀ (sch : _root_.Flock.Schedule) (tPad : ℕ),
  _root_.Flock.Zk.schedule false S.m = .ok (sch, tPad) →
  ∀ (claims : Array _root_.Flock.Claim) (cs : Fin S.claims → Claim F128 F128 S),
  (∀ k : Fin S.claims, IsClaim S claims[k.val]! (cs k)) → ∀ (rounds : Array Round) (k₀ : ℕ),
  (∀ k : Fin S.claims, (rounds[k₀ + k.val]!).coins.size = 7) →
  ∀ (T : F128) (cap : Array ByteArray) (p : _root_.Flock.LigeritoProof) (z : _root_.Flock.Zk.Level0Msgs) (r : ℕ),
  r < 2 → ∀ (t t' : Transcript) (rec : _root_.Flock.Zk.L0Rec), RoundsWF t.rounds →
  _root_.Flock.Zk.ligerito _root_.Flock.MerkleScheme.hm96Sha512 sch T cap p
    (_root_.Flock.basis (switched S claims rounds k₀)) ⟨tPad, r, z⟩ t = .ok (rec, t') →
  let v := hiddenAt S cap p z r ⟨Affine.clear T, switchBasis packing S cs (ringSwitchCoins S rounds k₀)⟩ t.rounds t.k
  HiddenShape S.m cap p z ∧ Hold v.2.1 ∧ v.2.2 = true ∧ rec = hiddenRec S.m T p t.rounds t.k ∧
    (∃ lg, _root_.Flock.Zk.ligeritoConstraints (layoutOf S) rec p z = .ok lg ∧ RowsAre lg v.1) ∧
    t'.rounds = t.rounds ∧ t'.k = hiddenEnd S.m t.k

/-- The typed masked opening's check makes the deployed one run, over a coin array, at any basis that is the typed one
at the original point. -/
def HiddenRuns (S : Constraints) : Prop := 25 ≤ S.m → S.m ≤ 35 → ∀ (sch : _root_.Flock.Schedule) (tPad : ℕ),
  _root_.Flock.Zk.schedule false S.m = .ok (sch, tPad) →
  ∀ (T : F128) (cap : Array ByteArray) (p : _root_.Flock.LigeritoProof) (z : _root_.Flock.Zk.Level0Msgs) (r : ℕ), r < 2 →
  ∀ (basisAtD : Array F256 → ℕ → Array F256) (b : Batched F128 (Affine F128 (padCount S)) S) (C : Array (Array F128))
    (k : ℕ), b.total = Affine.clear T → HiddenAnswered S.m C k → HiddenShape S.m cap p z →
  let R := Converse.roundsOf C
  let initial := hiddenLanes S.m R k
  let levels := Converse.lanesAfter S.m R (k + 2)
  (basisAtD (origE (wides initial) (levelArrays levels)) (lastCols S.m)).size = 2 ^ lastCols S.m →
  (∀ y < 2 ^ lastCols S.m, (basisAtD (origE (wides initial) (levelArrays levels)) (lastCols S.m))[y]! =
    wide (Constructions.FlockTyped.basisAt (S.m - 7) (fun y => if h : y < 2 ^ (S.m - 7) then b.basis[y] else 0)
      (origT initial levels ++ bitsT (lastCols S.m) y))) →
  let v := hiddenAt S cap p z r b R k
  Hold v.2.1 → v.2.2 = true →
    RunsT C (_root_.Flock.Zk.ligerito _root_.Flock.MerkleScheme.hm96Sha512 sch T cap p basisAtD ⟨tPad, r, z⟩) k
      (hiddenEnd S.m k) (hiddenRec S.m T p R k) ∧
    ∃ lg, _root_.Flock.Zk.ligeritoConstraints (layoutOf S) (hiddenRec S.m T p R k) p z = .ok lg ∧ RowsAre lg v.1

theorem openingRun_of (S : Constraints) (law : HiddenRun S) : OpeningRun S := by
  intro sch tPad T cap p z r cs b rs P rec t' hs hr wf seven total basis run
  obtain ⟨low, high, -⟩ := Discharge.ZkExec.zk_schedule_seams _ _ _ _ hs
  obtain ⟨total', basis'⟩ := b
  subst total basis
  obtain ⟨shape, hold, bit, -, ⟨lg, eq, rows⟩, rounds, k⟩ := law low high sch tPad hs (claimsOf cs) cs
    (claimsOf_isClaim cs) rs (switchStart S) (fun k => seven k.val k.isLt) T cap p z r hr ⟨rs, openingStart S, P⟩ t' rec wf run
  exact ⟨shape, hold, bit, fun lg' eq' => Except.ok.inj (eq.symm.trans eq') ▸ rows, rounds, k⟩

theorem hiddenLanes_dims (m : ℕ) (low : 22 ≤ m) (high : m ≤ 35) (rs : Array Round) (k : ℕ) :
    (origT (hiddenLanes m rs k) (Converse.lanesAfter m rs (k + 2))).length + lastCols m = m - 7 := by
  have four : ∀ x ∈ Converse.lanesAfter m rs (k + 2), x.length = 4 := by
    intro x hx
    simp only [Converse.lanesAfter, List.mem_map, List.mem_range] at hx
    obtain ⟨j, _, rfl⟩ := hx
    rw [Converse.lanesOf_length, Converse.levelAt_lanes _ _ (by omega)]
  unfold origT
  rw [Converse.tails_length _ four, show (hiddenLanes m rs k).length = firstLanes m by simp [hiddenLanes, widesFrom],
    show (Converse.lanesAfter m rs (k + 2)).length = levelsAt m - 1 by simp [Converse.lanesAfter]]
  exact dims_sum m low high

theorem openingRuns_of (S : Constraints) (law : HiddenRuns S) : OpeningRuns S := by
  intro sch tPad T cap p z r cs b κ hs hr seven total basis answered shape v hold bit
  obtain ⟨low, high, -⟩ := Discharge.ZkExec.zk_schedule_seams _ _ _ _ hs
  have seven' : ∀ k : Fin S.claims, ((Converse.roundsOf κ)[switchStart S + k.val]!).coins.size = 7 := fun k => by
    have e := Converse.coinsAt_roundsOf κ (switchStart S + k.val)
    unfold coinsAt at e
    rw [e]; exact seven k.val k.isLt
  obtain ⟨width, entries⟩ := basis_residual S (claimsOf cs) cs (claimsOf_isClaim cs) (Converse.roundsOf κ)
    (switchStart S) seven' _ _ (lastCols S.m)
    (hiddenLanes_dims S.m (by omega) high (Converse.roundsOf κ) (openingStart S))
  have table : basisTable S cs (Converse.roundsOf κ) (switchStart S) =
      fun y => if h : y < 2 ^ (S.m - 7) then b.basis[y] else 0 := by rw [basis]; rfl
  rw [table] at entries
  obtain ⟨runs, lg, eq, rows⟩ := law low high sch tPad hs T cap p z r hr _ b κ (openingStart S) total answered shape
    width entries hold bit
  exact ⟨_, lg, runs, eq, rows⟩

end Constructions.FlockTyped.Deployed
