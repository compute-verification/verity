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
  simp only [Function.comp_apply,query_at c _ i cf]

/-- The circuit's addresses select exactly the rows used by authentication
in both modes. Only the challenges and the number of caps matter here. -/
theorem scheduled_levels {D : Type} (sch : List Level) (cap : List D)
    (caps : List (List D)) (c : OpeningCoins F128)
    (cf : c.folds.length = sch.length - 1) (enough : c.folds.length ≤ caps.length) :
    sch.zip ((cap :: caps).zip ((requests (levelChallenges sch c)).map Prod.snd)) =
      checkedLevels low sch cap caps c := by
  rw [checkedLevels_eq low sch cap caps c enough]
  cases sch with
  | nil => rfl
  | cons lv sch => rw [requests_iop _ c (by simp) cf]

end Deployed
end Constructions.FlockTyped
