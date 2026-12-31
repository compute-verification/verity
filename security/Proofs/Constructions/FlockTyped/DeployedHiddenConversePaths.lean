module

public import Proofs.Constructions.FlockTyped.DeployedHiddenConverseFold

/-! The paths the masked check's bit verifies, level by level, read back as the deployed Merkle checks: the fold's caps
and positions (`fold_caps`, `fold_pos`), each level's paths from `opened` (`opened_paths`), and level 0's Merkle check
on rows of `2^lanes + 4` (`merkle0_of_paths`). -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed.Converse
open Constructions.FlockTyped Constructions.FlockTyped.Deployed
open _root_.Flock (F128 F256 LigeritoProof Round LState MerkleScheme)

theorem fold_caps (m : ℕ) (p : LigeritoProof) (rs : Array Round) (k : ℕ) :
    ∀ (L : List ℕ) (a : Carried F128 F128 × List (List ByteArray) × List (List ℕ)),
      (L.foldl (Deployed.stepT m word p rs k) a).2.1 = a.2.1 ++ L.map fun l => (foldAt m p l).cap
  | [], a => by simp
  | l :: L, a => by rw [List.foldl_cons, fold_caps m p rs k L, List.map_cons]; simp [Deployed.stepT]

theorem fold_pos (m : ℕ) (p : LigeritoProof) (rs : Array Round) (k : ℕ) :
    ∀ (L : List ℕ) (a : Carried F128 F128 × List (List ByteArray) × List (List ℕ)), (∀ l ∈ L, l + 1 < levelsAt m) →
      (L.foldl (Deployed.stepT m word p rs k) a).2.2 = a.2.2 ++ L.map (posOf m rs k)
  | [], a, _ => by simp
  | l :: L, a, h => by
    rw [List.foldl_cons, fold_pos m p rs k L _ (fun l' hl' => h l' (List.mem_cons_of_mem _ hl')), List.map_cons]
    simp only [Deployed.stepT, List.append_assoc, List.cons_append, List.nil_append]
    rw [level_eq packing.pack _ l _ _ _ _ _ _ _ _ _ _ _ _ _ rfl rfl, posOf_eq (m := m) (rs := rs) (k := k) l (h l List.mem_cons_self)]
    rfl

theorem lastT_pos' (m : ℕ) (p : LigeritoProof) (rs : Array Round) (k : ℕ) (s : Carried F128 F128)
    (h : 2 ≤ levelsAt m) : (Deployed.lastT m word p rs k s).2 = posOf m rs k (levelsAt m - 1) := by
  unfold Deployed.lastT query posOf
  rw [ite_eq_right_iff.mpr (fun h' => absurd h' (by omega)), levelAt_lanes m _ (by omega)]
  rfl

theorem map_range'_succ {α : Type} (f : ℕ → α) : ∀ (s n : ℕ),
    (List.range' s n).map (fun l => f (l + 1)) = (List.range' (s + 1) n).map f
  | _, 0 => rfl
  | s, n + 1 => by rw [List.range'_succ, List.range'_succ, List.map_cons, List.map_cons, map_range'_succ f (s + 1) n]

theorem range_map_two {α : Type} (f : ℕ → α) (n : ℕ) :
    (List.range (n + 2)).map f = f 0 :: f 1 :: (List.range' 2 n).map f := by
  rw [List.range_eq_range', show n + 2 = 2 + n by omega, ← List.range'_append]
  simp [List.range'_succ]

/-- `opened` on lists that are functions of the level: every level's paths. -/
theorem opened_of (node : ByteArray → ByteArray → ByteArray) (leaf : List Word → List Bool → ByteArray) (sb : ℕ)
    (width : ℕ → Level → ℕ) (sch : List Level) (n : ℕ) (hs : sch.length = n) (f : ℕ → List ByteArray)
    (g : ℕ → List ℕ) (o : Openings ByteArray)
    (h : opened node leaf sb width (sch.zip (((List.range n).map f).zip ((List.range n).map g))) o = true) :
    ∀ l < n, pathsAt node leaf sb (width l (sch.getD l noLevel)) (sch.getD l noLevel) (f l) (g l)
      (o.getD l ⟨[], [], []⟩) = true := by
  have hz : sch.zip (((List.range n).map f).zip ((List.range n).map g)) =
      (List.range n).map fun l => (sch.getD l noLevel, f l, g l) := by
    refine List.ext_getElem (by simp [hs]) fun i h1 h2 => ?_
    simp only [List.length_zip, List.length_map, List.length_range, hs] at h1
    simp only [List.getElem_zip, List.getElem_map, List.getElem_range]
    rw [List.getD_eq_getElem _ _ (by omega)]
  unfold opened at h
  rw [hz, range_zipIdx, List.all_map, List.all_eq_true] at h
  intro l hl
  exact h l (List.mem_range.mpr hl)

/-- **Each level's paths from the masked check's bit**: level 0's on rows of `extraLanes` words more, at the masked
schedule's level 0, and every later level's as the plain opening reads them. -/
theorem opened_paths (node : ByteArray → ByteArray → ByteArray) (leaf : List Word → List Bool → ByteArray) (sb : ℕ)
    (m : ℕ) (cap : Array ByteArray) (p : LigeritoProof) (rs : Array Round) (k : ℕ) (L0 : Carried F128 F128 × List ℕ)
    (h3 : 3 ≤ levelsAt m)
    (h : opened node leaf sb (fun l lv => 2 ^ lv.lanes + if l = 0 then extraLanes else 0)
      ((hiddenSchedule m).zip (((List.range' 1 (levelsAt m - 2)).foldl (Deployed.stepT m word p rs k)
        (L0.1, [cap.toList, (foldAt m p 0).cap], [L0.2])).2.1.zip
        (((List.range' 1 (levelsAt m - 2)).foldl (Deployed.stepT m word p rs k)
          (L0.1, [cap.toList, (foldAt m p 0).cap], [L0.2])).2.2 ++
        [(Deployed.lastT m word p rs k ((List.range' 1 (levelsAt m - 2)).foldl (Deployed.stepT m word p rs k)
          (L0.1, [cap.toList, (foldAt m p 0).cap], [L0.2])).1).2])))
      (hiddenOpenings m word p) = true) :
    pathsAt node leaf sb (2 ^ (hiddenLevel0 m).lanes + extraLanes) (hiddenLevel0 m) cap.toList L0.2
      ((hiddenOpenings m word p).headD ⟨[], [], []⟩) = true ∧
    ∀ l < levelsAt m, 1 ≤ l → PathsAt m node leaf sb word cap p rs k l := by
  obtain ⟨n, hn⟩ : ∃ n, levelsAt m = n + 3 := ⟨levelsAt m - 3, by omega⟩
  rw [fold_caps, fold_pos _ _ _ _ _ _ (fun l hl => by simp at hl; omega), lastT_pos' _ _ _ _ _ (by omega)] at h
  have hc : [cap.toList, (foldAt m p 0).cap] ++ (List.range' 1 (levelsAt m - 2)).map (fun l => (foldAt m p l).cap) =
      (List.range (levelsAt m)).map fun l => (capOf cap p l).toList := by
    rw [hn, show n + 3 - 2 = n + 1 by omega, range_map_two, List.range'_succ, List.map_cons, List.range'_succ,
      List.map_cons, ← map_range'_succ (fun l => (capOf cap p l).toList) 2 n]
    simp [capOf, foldAt]
  have hp : [L0.2] ++ (List.range' 1 (levelsAt m - 2)).map (posOf m rs k) ++ [posOf m rs k (levelsAt m - 1)] =
      (List.range (levelsAt m)).map fun l => if l = 0 then L0.2 else posOf m rs k l := by
    have hG : (List.range' 2 n).map (fun l => if l = 0 then L0.2 else posOf m rs k l) =
        (List.range' 2 n).map (posOf m rs k) := List.map_congr_left fun j hj => by
      rw [ite_eq_right (by simp [List.mem_range'] at hj; omega)]
    rw [hn, show n + 3 - 2 = n + 1 by omega, show n + 3 - 1 = n + 2 by omega, List.range_succ, List.map_append,
      range_map_two, List.range'_succ, List.map_cons, hG]
    simp
  simp only at h
  rw [hc, hp] at h
  have hall := opened_of node leaf sb _ (hiddenSchedule m) (levelsAt m) (hiddenSchedule_length m) _ _ _ h
  have hgd : ∀ (o : List (Queried ByteArray)) d, o.getD 0 d = o.headD d := fun o d => by cases o <;> rfl
  refine ⟨?_, fun l hl h1 => ?_⟩
  · have := hall 0 (by omega)
    simp only [↓reduceIte, capOf, hgd] at this
    exact this
  · have := hall l hl
    rw [hiddenSchedule_getD m l hl, ite_eq_right (show ¬ l = 0 by omega), ite_eq_right (show ¬ l = 0 by omega),
      ite_eq_right (show ¬ l = 0 by omega), Nat.add_zero, hiddenOpenings, modifyHead_getD _ _ _ h1] at this
    exact this

variable {ms : MerkleScheme} {leaf : List Word → List Bool → ByteArray}

/-- **Level 0's deployed Merkle check passes** where the masked check's paths verify, on rows of `2^lanes + 4`, with
the digests' widths. -/
theorem merkle0_of_paths (hh : Hashes ms word leaf) (salted : ms.saltBytes ≠ 0) (m : ℕ) (cap : Array ByteArray)
    (p : LigeritoProof) (dl : _root_.Flock.Level) (hseam : FlockSoundness.Refine.LevelSeam dl)
    (hq : dl.q = (hiddenLevel0 m).queries) (hla : dl.lanes = (hiddenLevel0 m).lanes) (hd : dl.d = (hiddenLevel0 m).d)
    (hc : dl.cap = (hiddenLevel0 m).cap) (hs : dl.strata.toList = (hiddenLevel0 m).strata)
    (hq0 : (hiddenLevel0 m).queries = hiddenQueries m) (h1 : 1 ≤ levelsAt m)
    (coins : Array F128) (hn : coins.size = dl.q)
    (hw : (∀ e ∈ cap, e.size = 64) ∧ (∀ s ∈ p.initialProof.siblings, s.size = 64) ∧
      p.initialProof.siblings.size = hiddenQueries m * ((hiddenLevel0 m).d - (hiddenLevel0 m).cap))
    (hp : pathsAt ms.node leaf (8 * ms.saltBytes) (2 ^ (hiddenLevel0 m).lanes + extraLanes) (hiddenLevel0 m) cap.toList
      (positions (fun c : F128 => c.lo.toNat) (hiddenLevel0 m) coins.toList)
      ((hiddenOpenings m word p).headD ⟨[], [], []⟩) = true) :
    _root_.Flock.merkleCheck ms cap dl.cap dl.d (_root_.Flock.positions dl coins) p.initialProof.rows
      p.initialProof.siblings p.initialProof.salts (2 ^ dl.lanes + _root_.Flock.Zk.EXTRA_LANES) = .ok () := by
  have hpos := positions_deployed (hiddenLevel0 m) dl hs.symm hd.symm coins.toList (by
    simp only [Array.length_toList]; omega)
  simp only [Array.toArray_toList] at hpos
  have hsz := FlockSoundness.Refine.positions_size dl hseam coins
  have hpl : (positions (fun c : F128 => c.lo.toNat) (hiddenLevel0 m) coins.toList).length = hiddenQueries m := by
    rw [hpos, Array.length_toList, hsz, hq, hq0]
  have hho : (hiddenOpenings m word p).headD ⟨[], [], []⟩ = queried word p.initialProof.rows p.initialProof.siblings
      p.initialProof.salts ((hiddenLevel0 m).d - (hiddenLevel0 m).cap) (hiddenQueries m) := by
    unfold hiddenOpenings openingsOf
    rw [show levelsAt m = (levelsAt m - 1) + 1 by omega, List.range_succ_eq_map]
    rfl
  rw [hc, hd, hla, show _root_.Flock.positions dl coins =
    (positions (fun c : F128 => c.lo.toNat) (hiddenLevel0 m) coins.toList).toArray by rw [hpos]]
  refine (merkleCheck_iff_at hh salted _ (hiddenLevel0 m) cap _ _ _ _).mpr ⟨⟨hw.1, hw.2.1, ?_⟩, ?_⟩
  · rw [hw.2.2, List.size_toArray, hpl]
  · rw [hho, ← hpl] at hp
    exact hp

end Constructions.FlockTyped.Deployed.Converse
