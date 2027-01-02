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

variable (w : Nat)
local notation "sizes" => (fun l : Level => 2 ^ Level.d l * w)

/-- The last bit reserved for this row lies within the schedule. -/
theorem salt_end (sch : List Level) (j p : Nat) (valid : j < sch.length)
    (row : p < 2 ^ (sch.getD j noLevel).d) :
    ((sch.take j).map sizes).sum + p * w + w ≤ (sch.map sizes).sum := by
  have hj : j < (sch.map sizes).length := by simpa using valid
  simp only [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem valid, Option.getD_some] at row
  have bound := Nat.mul_le_mul_right w (show p+1 ≤ 2 ^ sch[j].d from row)
  rw [Nat.succ_mul] at bound
  conv =>
    rhs
    rw [← List.take_append_drop j (sch.map sizes),List.sum_append,List.drop_eq_getElem_cons hj,
      List.sum_cons,List.getElem_map,← List.map_take]
  omega

end Constructions.FlockTyped
