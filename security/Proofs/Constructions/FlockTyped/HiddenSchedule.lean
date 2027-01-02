module
public import Proofs.Constructions.FlockTyped.OpeningSchedule
public import constructions.FlockTyped.Hidden

public section
set_option autoImplicit false
namespace Constructions.FlockTyped

theorem map_hiddenSchedule (m : Nat) (g : Level → Nat) (hg : ∀ lv q, g { lv with queries := q } = g lv) :
    (hiddenSchedule m).map g = (schedule m).map g := by
  unfold hiddenSchedule
  cases schedule m with
  | nil => rfl
  | cons lv lvs => simp [hg]

theorem hiddenSchedule_length (m : Nat) : (hiddenSchedule m).length = levelsAt m := by
  simp [hiddenSchedule, schedule]

theorem hiddenSchedule_getD (m l : Nat) (hl : l < levelsAt m) :
    (hiddenSchedule m).getD l noLevel =
      if l = 0 then { levelAt m 0 with queries := hiddenQueries m } else levelAt m l := by
  obtain ⟨n, hn⟩ : ∃ n, levelsAt m = n + 1 := ⟨levelsAt m - 1, by omega⟩
  rcases l with _ | l
  · simp [hiddenSchedule, schedule, hn, List.range_succ_eq_map]
  · simp only [hiddenSchedule, schedule, hn, List.range_succ_eq_map, List.map_cons, List.modifyHead_cons,
      List.getD_cons_succ, List.map_map]
    simp [List.getD_eq_getElem?_getD, show l < n by omega]

/-- The masked schedule has the plain one's levels but for level 0's queries. -/
theorem hiddenSchedule_shape (m l : Nat) (hl : l < levelsAt m) :
    let lv := (hiddenSchedule m).getD l noLevel
    lv.cols = (levelAt m l).cols ∧ lv.lanes = (levelAt m l).lanes ∧ lv.rate = (levelAt m l).rate ∧
      lv.d = (levelAt m l).d := by
  rw [hiddenSchedule_getD m l hl]
  split
  · subst l; exact ⟨rfl,rfl,rfl,rfl⟩
  · exact ⟨rfl,rfl,rfl,rfl⟩

theorem hiddenSchedule_zero (m : Nat) : (hiddenSchedule m).getD 0 noLevel =
    { levelAt m 0 with queries := hiddenQueries m } := by
  rw [hiddenSchedule_getD _ _ (Nat.lt_of_lt_of_le (by decide : 0 < 3) (levelsAt_ge m)),ite_eq_left rfl]

theorem hiddenSchedule_succ (m l : Nat) (h : l + 1 < levelsAt m) :
    (hiddenSchedule m).getD (l + 1) noLevel = levelAt m (l + 1) := by
  rw [hiddenSchedule_getD _ _ h,ite_eq_right (Nat.succ_ne_zero _)]

end Constructions.FlockTyped
