module

public import Proofs.Constructions.FlockTyped.DeployedHiddenForward
public import Proofs.Constructions.FlockTyped.DeployedOpeningForwardCheck
public import constructions.FlockTyped.Pads

/-! The forward direction of masked Flock's opening at the typed check: when the deployed `Flock.Zk.ligerito`
accepts, the typed `checkHidden` on the deployed readings holds its last equation and returns true, the proof has the
masked shape, and the record is `hiddenRec` (`hidden_check_forward`). -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open _root_.Flock (F128 F256 LigeritoProof Round LState Transcript Poly MerkleScheme)
open FlockSoundness.Refine

section check
variable {ms : MerkleScheme} {word : F128 → Word} {leaf : List Word → List Bool → ByteArray}

theorem modifyHead_getD {α : Type} (g : α → α) (o : List α) (l : ℕ) (hl : 1 ≤ l) (d : α) :
    (o.modifyHead g).getD l d = o.getD l d := by
  cases o with
  | nil => rfl
  | cons x o => obtain ⟨l, rfl⟩ : ∃ j, l = j + 1 := ⟨l - 1, by omega⟩; rfl

theorem modifyHead_range_map {α : Type} (f : ℕ → α) (g : α → α) (n : ℕ) :
    ((List.range (n + 1)).map f).modifyHead g = (List.range (n + 1)).map fun l => if l = 0 then g (f 0) else f l := by
  rw [List.range_succ_eq_map, List.map_cons, List.map_cons, List.modifyHead_cons, List.map_map, List.map_map]
  simp

/-- `checkHidden`'s level 0, as it reads the deployed proof, is `hiddenLevel0T`. -/
theorem hiddenLevel0T_check (S : Constraints) (rep : ℕ) (p : LigeritoProof) (z : _root_.Flock.Zk.Level0Msgs)
    (rs : Array Round) (k : ℕ) (hl : 2 ≤ levelsAt S.m) :
    level packing.pack (fun c : F128 => c.lo.toNat) 0 ((hiddenSchedule S.m).getD 0 noLevel)
      { foldAt S.m p 0 with rounds := [] }
      { foldCoinsAt rs (firstLanes S.m) (k + 4) with rounds := widesFrom rs (k + 2) (firstLanes S.m) }
      ((cutRows (2 ^ ((hiddenSchedule S.m).getD 0 noLevel).lanes) (hiddenOpenings S.m word p)).getD 0
        ⟨[], [], []⟩)
      ⟨(((hiddenResponse S.m p z).over (S := S) (fun s x => Affine.received x s.index) Affine.clear).handOver.blinded +
          blindSum omega packing.pack _root_.Flock.Zk.PAD_C ((hiddenSchedule S.m).getD 0 noLevel) rep
            (hiddenCoins S.m rs k).pair
            ((hiddenResponse S.m p z).over (S := S) (fun s x => Affine.received x s.index) Affine.clear).handOver.padding
            (positions (fun c : F128 => c.lo.toNat) ((hiddenSchedule S.m).getD 0 noLevel)
              ((hiddenCoins S.m rs k).opening.folds.headD ⟨[], [], ⟨[], [], 0⟩⟩).query.queries)
            ((hiddenCoins S.m rs k).opening.folds.headD ⟨[], [], ⟨[], [], 0⟩⟩).query.alpha
            ((hiddenOpenings S.m word p).headD ⟨[], [], []⟩).rows *
          ((hiddenCoins S.m rs k).opening.folds.headD ⟨[], [], ⟨[], [], 0⟩⟩).query.batch,
        ((hiddenResponse S.m p z).over (S := S) (fun s x => Affine.received x s.index) Affine.clear).after), [],
        [⟨(hiddenCoins S.m rs k).opening.point, (hiddenCoins S.m rs k).opening.batch, none⟩], []⟩ =
      hiddenLevel0T S.m word p z rs k rep := by
  obtain ⟨n, hn⟩ : ∃ n, levelsAt S.m = n + 1 := ⟨levelsAt S.m - 1, by omega⟩
  obtain ⟨j, hj⟩ : ∃ j, levelsAt S.m - 1 = j + 1 := ⟨levelsAt S.m - 2, by omega⟩
  have hfh : ((hiddenCoins S.m rs k).opening.folds.headD ⟨[], [], ⟨[], [], 0⟩⟩).query =
      queryCoinsAt rs (k + 8 + firstLanes S.m) := by
    simp only [hiddenCoins, openingCoins, hj, modifyHead_range_map]
    rw [List.range_succ_eq_map]
    simp [foldCoinsAt, startAt, lanes_at]
    congr 1; omega
  have hoh : ((hiddenOpenings S.m word p).headD ⟨[], [], []⟩) =
      queried word p.initialProof.rows p.initialProof.siblings p.initialProof.salts
        ((hiddenLevel0 S.m).d - (hiddenLevel0 S.m).cap) (hiddenQueries S.m) := by
    unfold hiddenOpenings openingsOf
    rw [hn, List.range_succ_eq_map]
    rfl
  have hcut : (cutRows (2 ^ ((hiddenSchedule S.m).getD 0 noLevel).lanes) (hiddenOpenings S.m word p)).getD 0
      ⟨[], [], []⟩ = { (hiddenOpenings S.m word p).headD ⟨[], [], []⟩ with
        rows := (p.initialProof.rows.toList.map (·.toList.map word)).map (·.take (2 ^ firstLanes S.m)) } := by
    unfold hiddenOpenings openingsOf cutRows
    rw [hn, List.range_succ_eq_map]
    simp only [List.map_cons, List.modifyHead_cons, List.getD_cons_zero, List.headD_cons]
    rw [hiddenSchedule_getD S.m 0 (by omega), ite_eq_left rfl]
    rfl
  have e1 : ((hiddenResponse S.m p z).over (S := S) (fun s x => Affine.received x s.index)
      Affine.clear).handOver.blinded = unwide z.tPrime := rfl
  have e2 : ((hiddenResponse S.m p z).over (S := S) (fun s x => Affine.received x s.index)
      Affine.clear).handOver.padding = z.ybar.toList.map unwide := rfl
  have e3 : ((hiddenResponse S.m p z).over (S := S) (fun s x => Affine.received x s.index)
      Affine.clear).after = unsaid p.messages[firstLanes S.m]! := rfl
  have e4 : (hiddenCoins S.m rs k).opening.point = (coinsAt rs k).toList := rfl
  have e5 : (hiddenCoins S.m rs k).opening.batch = oneAt rs (k + 1) := rfl
  have e6 : (hiddenSchedule S.m).getD 0 noLevel = hiddenLevel0 S.m := rfl
  rw [hcut, hfh, e1, e2, e3, e4, e5, e6]
  unfold hiddenLevel0T hiddenStartT
  refine congrArg (level packing.pack (fun c : F128 => c.lo.toNat) 0 (hiddenLevel0 S.m) _ _ _) ?_
  rw [hoh]
  simp only [queryCoinsAt, show k + 8 + firstLanes S.m + 1 = k + 9 + firstLanes S.m by omega,
    show k + 8 + firstLanes S.m + 2 = k + 10 + firstLanes S.m by omega]
  rfl

/-- **The typed masked check on the deployed run's fold**: `checkHidden`'s last equation and bit, on the deployed
readings, are those of the plain fold from round k + 2 from the typed masked level 0, and its last level. -/
theorem checkHidden_deployed (S : Constraints) (rep : ℕ) (cap : Array ByteArray)
    (b : Batched F128 (Affine F128 (padCount S)) S) (p : LigeritoProof) (z : _root_.Flock.Zk.Level0Msgs)
    (rs : Array Round) (k : ℕ) (hl : 3 ≤ levelsAt S.m) :
    let L0 := hiddenLevel0T S.m word p z rs k rep
    let A := (List.range' 1 (levelsAt S.m - 2)).foldl (stepT S.m word p rs (k + 2))
      (L0.1, [cap.toList, (foldAt S.m p 0).cap], [L0.2])
    let x := lastT S.m word p rs (k + 2) A.1
    let v := checkHidden omega packing.pack (fun c : F128 => c.lo.toNat) _root_.Flock.Zk.PAD_C ms.node leaf
      (8 * ms.saltBytes) S rep cap.toList b
      ((hiddenResponse S.m p z).over (S := S) (fun s x => Affine.received x s.index) Affine.clear)
      (hiddenCoins S.m rs k) (hiddenOpenings S.m word p)
    v.2.1 = lastEquation (lastCols S.m) (residual omega (S.m - 7) (lastCols S.m)
        (fun y => if h : y < 2 ^ (S.m - 7) then b.basis[y] else 0) (widesFrom rs (k + 2) (firstLanes S.m))
        x.1.levels x.1.samples x.1.cons) p.finalProof.yr.toList x.1.claim.1 ∧
      (v.2.2 = true ↔ rep < 2 ∧ (msgsFrom p 1 (firstLanes S.m - 1)).length + 1 = (widesFrom rs (k + 2) (firstLanes S.m)).length ∧
        z.ybar.size = (hiddenLevel0 S.m).tPad ∧ independent (hiddenCoins S.m rs k).pair = true ∧
        p.finalProof.yr.size = 2 ^ (lastCols S.m + 1) ∧
        opened ms.node leaf (8 * ms.saltBytes) (fun l lv => 2 ^ lv.lanes + if l = 0 then extraLanes else 0)
          ((hiddenSchedule S.m).zip (A.2.1.zip (A.2.2 ++ [x.2]))) (hiddenOpenings S.m word p) = true) := by
  intro L0 A x v
  obtain ⟨n, hn⟩ : ∃ n, levelsAt S.m - 1 = n + 1 := ⟨levelsAt S.m - 2, by omega⟩
  have hz : (List.range ((hiddenSchedule S.m).length - 1)).zip
      ((((hiddenResponse S.m p z).over (S := S) (fun s x => Affine.received x s.index) Affine.clear).folds.modifyHead
        fun f => { f with rounds := [] }).zip (hiddenCoins S.m rs k).opening.folds) =
      (List.range (n + 1)).map fun l => (l, if l = 0 then { foldAt S.m p 0 with rounds := [] } else foldAt S.m p l,
        if l = 0 then { foldCoinsAt rs (firstLanes S.m) (k + 4) with rounds := widesFrom rs (k + 2) (firstLanes S.m) }
        else foldCoinsAt rs (levelAt S.m l).lanes (startAt S.m (k + 2) l)) := by
    simp only [HiddenResponse.over, hiddenResponse, hiddenCoins, openingResponse, openingCoins, hiddenSchedule_length, hn,
      modifyHead_range_map, zip_map_map, zip_self_map, ↓reduceIte]
    refine List.map_congr_left fun l _ => ?_
    by_cases h : l = 0 <;> simp [h]
    exact ⟨rfl, rfl⟩
  simp only [v]
  unfold checkHidden checkHiddenOn checkHiddenWith checkFrom
  simp only
  rw [hz, List.foldl_map, range_fold_split]
  rw [List.foldl_ext _ (stepT S.m word p rs (k + 2)) _ (fun a l hl => by
    have hl1 : 1 ≤ l := (List.mem_range'.mp hl).elim fun i hi => by omega
    have hlt : l < levelsAt S.m := (List.mem_range'.mp hl).elim fun i hi => by omega
    rw [ite_eq_right (by omega), ite_eq_right (by omega), hiddenSchedule_getD S.m l hlt, ite_eq_right (by omega), cutRows,
      modifyHead_getD _ _ _ hl1, hiddenOpenings, modifyHead_getD _ _ _ hl1]
    rfl)]
  simp only [↓reduceIte]
  rw [hiddenLevel0T_check S rep p z rs k (by omega)]
  have hinit : ((hiddenCoins S.m rs k).opening.folds.headD ⟨[], [], ⟨[], [], 0⟩⟩).rounds =
      widesFrom rs (k + 2) (firstLanes S.m) := by
    simp only [hiddenCoins, openingCoins, hn, modifyHead_range_map]
    rw [List.range_succ_eq_map]
    rfl
  simp only [List.singleton_append, List.nil_append, hiddenSchedule_length, hinit]
  rw [hiddenSchedule_getD S.m (levelsAt S.m - 1) (by omega), ite_eq_right (by omega), cutRows,
    modifyHead_getD _ _ _ (by omega), hiddenOpenings, modifyHead_getD _ _ _ (by omega),
    show n = levelsAt S.m - 2 by omega]
  have hq : ∀ s : Carried F128 F128, query packing.pack (fun c : F128 => c.lo.toNat) (levelsAt S.m - 1)
      (levelAt S.m (levelsAt S.m - 1)) (hiddenCoins S.m rs k).opening.rounds
      ((openingsOf S.m word p).getD (levelsAt S.m - 1) ⟨[], [], []⟩) (hiddenCoins S.m rs k).opening.query none
      ⟨lanes s.claim ((hiddenResponse S.m p z).over (S := S) (fun s x => Affine.received x s.index)
        Affine.clear).last (hiddenCoins S.m rs k).opening.rounds, s.levels ++ [(hiddenCoins S.m rs k).opening.rounds],
        s.samples, s.cons⟩ = lastT S.m word p rs (k + 2) s := fun _ => rfl
  rw [hq]
  refine ⟨rfl, ?_⟩
  have l1 : (((hiddenResponse S.m p z).over (S := S) (fun s x => Affine.received x s.index) Affine.clear).folds.modifyHead
      fun f => { f with rounds := [] }).length = levelsAt S.m - 1 := by
    simp [HiddenResponse.over, hiddenResponse, openingResponse]
  have l2 : (hiddenCoins S.m rs k).opening.folds.length = levelsAt S.m - 1 := by simp [hiddenCoins, openingCoins]
  have l6 : ((((hiddenResponse S.m p z).over (S := S) (fun s x => Affine.received x s.index) Affine.clear).folds.modifyHead
      fun f => { f with rounds := [] }).all fun x => x.samples.length == 2) = true := by
    simp only [HiddenResponse.over, hiddenResponse, openingResponse, hn, modifyHead_range_map, List.all_map]
    simp only [foldAt, List.all_eq_true, Function.comp_apply]
    intro x _
    split <;> rfl
  have l7 : ((hiddenResponse S.m p z).over (S := S) (fun s x => Affine.received x s.index) Affine.clear).lanes.length =
      (msgsFrom p 1 (firstLanes S.m - 1)).length := by simp [HiddenResponse.over, hiddenResponse]
  have l8 : (((((hiddenResponse S.m p z).over (S := S) (fun s x => Affine.received x s.index)
      Affine.clear).folds.modifyHead fun f => { f with rounds := [] }).zipIdx.drop 1).all fun x =>
        Fold.Sends (hiddenSchedule S.m) x.1 x.2) = true := by
    refine zipIdx_all_drop_of _ (fun f l => Fold.Sends (hiddenSchedule S.m) f l) 1 fun l hl hl1 => ?_
    simp only [HiddenResponse.over, hiddenResponse, openingResponse, List.modifyHead_modifyHead, List.length_modifyHead,
      List.length_map, List.length_range] at hl
    rw [Fold.Sends, hiddenSchedule_getD S.m l (by omega), ite_eq_right (by omega)]
    simp only [HiddenResponse.over, hiddenResponse, openingResponse, hn, modifyHead_range_map, List.getElem_map,
      List.getElem_range, ite_eq_right (show l ≠ 0 by omega)]
    simp [foldAt]
  have l10 : (((hiddenResponse S.m p z).over (S := S) (fun s x => Affine.received x s.index)
      Affine.clear).folds.take 1).all (·.rounds.isEmpty) = true := by
    simp [HiddenResponse.over, hiddenResponse, openingResponse, hn, List.range_succ_eq_map]
  have l11 : (widesFrom rs (k + 2) (firstLanes S.m)).length = ((hiddenSchedule S.m).getD 0 noLevel).lanes := by
    rw [hiddenSchedule_getD S.m 0 (by omega)]; simp [widesFrom, levelAt]
  simp only [l1, l2, l6, l7, l8, l10, ← l11, List.length_modifyHead, beq_self_eq_true,
    Bool.true_and, Bool.and_true, Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq]
  have l3 : (openingsOf S.m word p).length = levelsAt S.m - 1 + 1 := by simp [openingsOf]; omega
  have l4 : ((hiddenResponse S.m p z).over (S := S) (fun s x => Affine.received x s.index) Affine.clear).last.length =
      4 := by simp [HiddenResponse.over, hiddenResponse, openingResponse]
  have l5 : ((hiddenResponse S.m p z).over (S := S) (fun s x => Affine.received x s.index) Affine.clear).word.length =
      p.finalProof.yr.size := by simp [HiddenResponse.over, hiddenResponse, openingResponse]
  have l9 : ((hiddenResponse S.m p z).over (S := S) (fun s x => Affine.received x s.index)
      Affine.clear).handOver.padding.length = z.ybar.size := by simp [HiddenResponse.over, hiddenResponse]
  rw [l3, l4, l5, l9, show (hiddenSchedule S.m).getD 0 noLevel = hiddenLevel0 S.m from rfl]
  simp only [true_and]
  tauto

end check

end Constructions.FlockTyped.Deployed
