module

public import Proofs.Constructions.FlockTyped.FieldTables
public import Proofs.Constructions.FlockTyped.OpeningCarried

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

theorem requests_positions {D : Type} (sch : List Level) (cap : List D)
    (folds : List (Fold D F128)) (c : OpeningCoins F128)
    (rf : folds.length = sch.length - 1) (cf : c.folds.length = sch.length - 1) :
    (requests (levelChallenges sch c)).map Prod.snd =
      (checkedLevels low sch cap folds c).map (·.2.2) := by
  refine List.ext_getElem ?_ ?_
  · simp [requests, levelChallenges, checkedLevels, rf, cf]
    omega
  intro j hj hk
  have lt : j < sch.length := by simpa [requests, levelChallenges] using hj
  obtain ⟨cp,h⟩ := checked_level low sch cap folds c j lt rf cf
  simp only [List.length_map] at hk
  rw [List.getElem?_eq_getElem hk, Option.some.injEq] at h
  simp only [List.getElem_map, h, requests, levelChallenges, List.getElem_zipIdx, Nat.zero_add,
    List.getD_eq_getElem?_getD, List.getElem?_eq_getElem lt, Option.getD_some]

open Verity.Circuit Common Word64 Constructions.FlockTyped.Frame

def runTables {n : Nat} (masked : Bool) (ms : List (CapMessage n))
    (rs : List (Level × List F128)) (reply : (buffer n).Pos → Bool) : Bool :=
  let layout := rs.map fun (lv,xs) => (lv,min lv.queries xs.length)
  let verifier := fieldTableProgram n masked (tableWidth masked) (ms.map Prod.fst) layout
  let inputs : (fieldPorts n (ms.map Prod.fst).length layout).Pos → Bool :=
    cast (congrArg (fun ls => (fieldPorts n (ms.map Prod.fst).length ls).Pos → Bool)
      (requests_layout rs)) (fieldInputs ms rs)
  Word64.run verifier (Word64.bit ∘ Sum.elim inputs reply) 0 != 0

theorem runTables_eq {n : Nat} (masked : Bool) (ms : List (CapMessage n))
    (rs : List (Level × List F128)) (reply : (buffer n).Pos → Bool) :
    runTables masked ms rs reply =
      (Word64.run (fieldTableProgram n masked (tableWidth masked) (ms.map Prod.fst)
        (tableLayout (requests rs))) (Word64.bit ∘ Sum.elim (fieldInputs ms rs) reply) 0 != 0) := by
  let input := fun ls => (fieldPorts n (ms.map Prod.fst).length ls).Pos → Bool
  let run := fun ls (x : input ls) =>
    Word64.run (fieldTableProgram n masked (tableWidth masked) (ms.map Prod.fst) ls)
      (Word64.bit ∘ Sum.elim x reply) 0 != 0
  have same (ls) (e : tableLayout (requests rs) = ls) :
      run ls (cast (congrArg input e) (fieldInputs ms rs)) =
        run (tableLayout (requests rs)) (fieldInputs ms rs) := by
    subst ls
    rfl
  exact same _ (requests_layout rs)

end Deployed
end Constructions.FlockTyped
