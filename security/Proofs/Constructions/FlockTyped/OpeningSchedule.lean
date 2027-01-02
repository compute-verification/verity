module
public import constructions.FlockTyped.OpeningSchedule

public section
set_option autoImplicit false
namespace Constructions.FlockTyped

theorem length_schedule (m : Nat) : (schedule m).length = levelsAt m := by simp [schedule]

theorem levelsAt_ge (m : Nat) : 3 ≤ levelsAt m := by unfold levelsAt; repeat (first | omega | split)

theorem lanesAt_pos (m l : Nat) : 1 ≤ lanesAt m l := by
  simp only [lanesAt, levelAt, firstLanes]
  repeat (first | omega | split)

theorem lanesAt_last (m : Nat) : lanesAt m (levelsAt m - 1) = 4 := by
  have := levelsAt_ge m
  simp only [lanesAt, levelAt]; split <;> omega

theorem schedule_getD (m l : Nat) (hl : l < levelsAt m) : (schedule m).getD l noLevel = levelAt m l := by
  simp [schedule, List.getD_eq_getElem?_getD, hl]

end Constructions.FlockTyped
