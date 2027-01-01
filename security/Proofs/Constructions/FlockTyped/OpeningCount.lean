module
public import Proofs.Constructions.FlockTyped.FullSize
public import Proofs.Constructions.FlockTyped.OpeningOrder

public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Common Rounds

theorem width_rounds (n bits : Nat) : (drawWidths (rounds n bits)).sum = n*bits := by
  induction n with
  | zero => rw [Nat.zero_mul];rfl
  | succ n ih => rw [rounds_succ,drawWidths,drawWidths,List.sum_cons,ih,Nat.succ_mul,Nat.add_comm]

private theorem lane_width (m l bits : Nat) :
    (drawWidths (laneTurns m l bits)).sum = lanesAt m l * (2*bits) := by
  rw [laneTurns,drawWidths,List.sum_cons,width_rounds,
    Nat.sub_mul, Nat.one_mul]
  exact Nat.add_sub_of_le (by simpa using Nat.mul_le_mul_right (2*bits) (lanesAt_pos m l))

private theorem draws_flatMap (is : List Nat) (f : Nat → List Move) :
    (drawWidths (is.flatMap f)).sum = (is.map fun i => (drawWidths (f i)).sum).sum := by
  induction is with
  | nil => rfl
  | cons => simp only [List.flatMap_cons,drawWidths_append,List.sum_append,List.map_cons,List.sum_cons, *]

namespace FullSize
variable {F : Type} {xs : List F} {bits : Nat} (h : FullSize xs bits)

include h

theorem query (lv : Level) : FullSize (everyQuery xs lv)
    (lv.queries*bits + ((Nat.log2 (lv.queries-1)+1)*bits + bits)) := by
  have both := (h.sequences lv.queries).product ((h.sequences (Nat.log2 (lv.queries-1)+1)).product h)
  simpa only [everyQuery,Transfer.pairs,List.map_flatMap,List.map_map,Function.comp_def] using
    both.map (fun t => (⟨t.1,t.2.1,t.2.2⟩ : QueryCoins F)) (by rintro ⟨a,b,c⟩ ⟨d,e,f⟩ eq;cases eq;rfl)

theorem fold_count (m i q : Nat) :
    FullSize (everyFold xs { levelAt m i with queries := q } (levelAt m (i+1)))
      (drawWidths (laneTurns m i bits ++ closeTurns q (levelAt m (i+1)).cols bits)).sum := by
  let lv := { levelAt m i with queries := q }
  let n := (levelAt m (i+1)).cols + 4
  have samples := ((h.sequences n).product h).sequences 2
  have all := (h.wides_count.sequences lv.lanes).product (samples.product (h.query lv))
  rw [drawWidths_append,List.sum_append,lane_width]
  simp only [closeTurns,drawWidths,List.sum_cons,List.sum_nil]
  convert all.map (fun t => (⟨t.1,t.2.1,t.2.2⟩ : FoldCoins F))
    (by rintro ⟨a,b,c⟩ ⟨d,e,f⟩ eq;cases eq;rfl) using 1
  · simp only [everyFold,lv,n,Transfer.pairs,List.map_flatMap,List.map_map,Function.comp_def]
  · dsimp only [lanesAt,lv,n]
    omega

omit h in
theorem split_levels (m : Nat) :
    List.range (levelsAt m - 1) = 0 :: List.range' 1 (levelsAt m - 2) := by
  have := levelsAt_ge m
  rw [List.range_eq_range', show levelsAt m - 1 = (levelsAt m - 2) + 1 by omega,
    List.range'_succ]

/-- The two openings may use different first query counts. All later
levels have the same challenge distribution. -/
theorem opening_count_at (S : Constraints) (sch : List Level) (q : Nat)
    (size : sch.length = levelsAt S.m)
    (first : sch.getD 0 noLevel = { levelAt S.m 0 with queries := q })
    (later : ∀ i, i + 1 < levelsAt S.m → sch.getD (i+1) noLevel = levelAt S.m (i+1)) :
    let m := S.m
    let R := levelsAt m - 1
    FullSize (everyOpening xs sch S)
      ((m-7)*bits + bits + (drawWidths (laneTurns m 0 bits ++ closeTurns q (levelAt m 1).cols bits)).sum +
        (drawWidths ((List.range' 1 (levelsAt m - 2)).flatMap fun i => laneTurns m i bits ++ foldTurns m i bits)).sum +
        (drawWidths (laneTurns m R bits ++ lastTurns m bits)).sum) := by
  let m := S.m
  let R := levelsAt m - 1
  have big := levelsAt_ge m
  have get (i : Nat) (lo : 0 < i) (hi : i < levelsAt m) : sch.getD i noLevel = levelAt m i := by
    cases i with
    | zero => omega
    | succ j => exact later j hi
  let is := List.range' 1 (levelsAt m - 2)
  have tail := many (fun i => everyFold xs (sch.getD i noLevel) (sch.getD (i+1) noLevel))
    (fun i => (drawWidths (laneTurns m i bits ++ foldTurns m i bits)).sum) is (by
      intro i hi
      have := List.mem_range'.mp hi
      rw [get i (by omega) (by omega),get (i+1) (by omega) (by omega)]
      exact h.fold_count m i (levelAt m i).queries)
  have fs := (h.fold_count m 0 q).pair tail List.cons (by simp)
  have last := (h.wides_count.sequences 4).product (h.query (levelAt m R))
  have all := (h.sequences (m-7)).product (h.product (fs.product last))
  have out := all.map (fun t =>
    (⟨t.1,t.2.1,t.2.2.1,t.2.2.2.1,t.2.2.2.2⟩ : OpeningCoins F))
    (by rintro ⟨a,b,c,d,e⟩ ⟨f,g,j,k,l⟩ eq; cases eq; rfl)
  have end_width :
      (drawWidths (laneTurns m R bits ++ lastTurns m bits)).sum =
        4 * (2*bits) + ((levelAt m R).queries * bits +
          ((Nat.log2 ((levelAt m R).queries-1)+1)*bits + bits)) := by
    simp only [drawWidths_append,List.sum_append,lane_width,R,lanesAt_last,lastTurns,drawWidths,
      List.sum_cons,List.sum_nil,Nat.add_zero]
  dsimp only
  rw [end_width,draws_flatMap,everyOpening,size,split_levels,List.map_cons,first,
    get 1 (by decide) (by omega),get (levelsAt m - 1) (by omega) (by omega)]
  simpa only [vectors,is,m,R,Transfer.pairs,List.map_flatMap,List.map_map,Function.comp_def,
    Nat.add_assoc] using out

theorem opening_count (S : Constraints) :
    FullSize (everyOpening xs (schedule S.m) S) (drawWidths (openingTurns S.m bits)).sum := by
  have count := h.opening_count_at S (schedule S.m) (levelAt S.m 0).queries
    (length_schedule _) (schedule_getD _ 0 (by have := levelsAt_ge S.m; omega))
    (fun i lt => schedule_getD _ _ lt)
  rw [openingTurns_eq,split_levels,List.flatMap_cons]
  simpa only [foldTurns,drawWidths_append,List.sum_append,drawWidths,List.sum_cons,List.sum_nil,
    Nat.add_zero,Nat.add_assoc] using count

end FullSize
end Constructions.FlockTyped
