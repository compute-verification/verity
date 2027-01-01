module

public import Proofs.Constructions.FlockTyped.FieldTables
public import Proofs.Constructions.FlockTyped.OracleReads

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open _root_.Flock (F128)
local instance : Zero F128 := ⟨F128.zero⟩

def levelChallenges (sch : List Level) (c : OpeningCoins F128) :=
  sch.zipIdx.map fun (lv,j) =>
    (lv,(if j < sch.length - 1 then (foldCoinsAt c j).query else c.query).queries)

namespace Deployed

theorem requests_schedule (sch : List Level) (c : OpeningCoins F128) :
    (requests (levelChallenges sch c)).map Prod.fst = sch := by
  simp [requests, levelChallenges, Function.comp_def, List.map_map]

/-- The address circuit and the IOP request the same rows, in the same
order, before considering any prover-supplied caps or responses. -/
theorem requests_iop (sch : List Level) (c : OpeningCoins F128)
    (pos : 0 < sch.length) (cf : c.folds.length = sch.length-1) :
    requests (levelChallenges sch c) = IOP.requests low sch c := by
  rw [IOP.requests_by_level low sch c pos cf,requests,levelChallenges,List.map_map]
  apply List.map_congr_left
  rintro ⟨lv,i⟩ _
  by_cases h : i < c.folds.length
  · simp [foldCoinsAt,List.getD_eq_getElem?_getD,← cf,h]
  · simp [List.getD_eq_getElem?_getD,← cf,h]

theorem requests_positions {D : Type} (sch : List Level) (cap : List D)
    (folds : List (Fold D F128)) (c : OpeningCoins F128)
    (rf : folds.length = sch.length - 1) (cf : c.folds.length = sch.length - 1) :
    (requests (levelChallenges sch c)).map Prod.snd =
      (checkedLevels low sch cap folds c).map (·.2.2) := by
  by_cases pos : 0 < sch.length
  · rw [IOP.checked_requests low sch cap folds c pos rf cf,← requests_iop sch c pos cf]
    apply List.ext_getElem
    · simp [requests,levelChallenges,rf]; omega
    · intros; simp
  · obtain rfl : sch = [] := List.eq_nil_of_length_eq_zero (by omega)
    rfl

end Deployed
end Constructions.FlockTyped
