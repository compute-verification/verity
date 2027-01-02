module
public import Proofs.Constructions.FlockTyped.SessionCount
public import Proofs.Constructions.FlockTyped.MaskedCompleteness
public import Proofs.Constructions.FlockTyped.MaskedDrawsBack

public section
set_option autoImplicit false
namespace Constructions.FlockTyped.FullSize
open Verity Common Rounds Draws

variable {F : Type} {xs : List F} {bits : Nat} {f : Format F}
  (h : FullSize xs bits) (w : Format.Suffix f.read (Frame.skipFixed bits))

include h w

private theorem inner_count : ∃ n, FullSize (everyInner xs) n ∧ (Draws.inner f).Exact n := by
  have all := h.product ((h.sequences 10).product (h.product (h.sequences innerQueries)))
  have count := all.map (fun t => (⟨t.1,t.2.1,t.2.2.1,t.2.2.2⟩ : InnerCoins F))
    (by rintro ⟨a,b,c,d⟩ ⟨e,f,g,k⟩ eq; cases eq; rfl)
  simp only [Transfer.pairs,List.map_flatMap,List.map_map,Function.comp_def] at count
  have one : Exact (next f) bits := w
  refine ⟨_,count,?_⟩
  exact one.bind fun _ => (exact_vector w 10).bind fun _ => one.bind fun _ =>
    (exact_vector w innerQueries).map _

/-- The masked opening interleaves two extra wide challenges with the first fold. -/
private theorem hidden_count (S : Constraints) :
    ∃ n, FullSize (everyOpening xs (hiddenSchedule S.m) S) n ∧
      (Draws.hidden f S.m).Exact (n + (2*bits+2*bits)) := by
  let m := S.m
  have big := levelsAt_ge m
  have get (i : Nat) (lo : 0 < i) (hi : i < levelsAt m) :
      (hiddenSchedule m).getD i noLevel = levelAt m i := by
    cases i with
    | zero => omega
    | succ j => exact hiddenSchedule_succ m j hi
  have range : List.range (levelsAt m - 1) = 0 :: List.range' 1 (levelsAt m - 2) := by
    rw [List.range_eq_range',show levelsAt m - 1 = (levelsAt m - 2) + 1 by omega,List.range'_succ]
  obtain ⟨t,lv,read⟩ := h.levels_count w m (hiddenSchedule m) (List.range' 1 (levelsAt m - 2)) (by
    intro i hi
    have := List.mem_range'.mp hi
    exact ⟨get i (by omega) (by omega),get (i+1) (by omega) (by omega)⟩)
  obtain ⟨k,qs,q⟩ := h.query w { levelAt m 0 with queries := hiddenQueries m }
  have samples := ((h.sequences ((levelAt m 1).cols+4)).product h).sequences 2
  have first := (h.wides_count.sequences (lanesAt m 0)).product (samples.product qs)
  have all := (h.sequences (m-7)).product (h.product (first.product lv))
  have count := all.map (fun t =>
      (⟨t.1,t.2.1,⟨t.2.2.1.1,t.2.2.1.2.1,t.2.2.1.2.2⟩ :: t.2.2.2.1,t.2.2.2.2.1,t.2.2.2.2.2⟩ : OpeningCoins F))
    (by rintro ⟨a,b,⟨c,d,e⟩,u,v,x⟩ ⟨a',b',⟨c',d',e'⟩,u',v',x'⟩ eq; cases eq; rfl)
  rw [everyOpening,hiddenSchedule_length,range,List.map_cons,hiddenSchedule_zero,
    get 1 (by decide) (by omega),get (levelsAt m-1) (by omega) (by omega)]
  simp only [everyFold,vectors,Transfer.pairs,List.flatMap_assoc,List.flatMap_map,List.map_flatMap,
    List.map_map,Function.comp_def] at count ⊢
  refine ⟨_,count,?_⟩
  simp only [Nat.add_assoc]
  refine (exact_vector w _).bind fun _ => (show Exact (next f) bits from w).bind fun _ =>
    (exact_lanes w m 0).bind fun _ => ?_
  rw [← Nat.add_assoc k t,← Nat.add_assoc _ (k+t),Nat.add_comm _ (2*bits+2*bits),Nat.add_assoc]
  exact (exact_wide w).bind fun _ => (exact_wide w).bind fun _ =>
    ((exact_sample w _).vector 2).bind fun _ => q.bind fun _ => read.map _

theorem masked_session_count (S : Constraints) :
    ∃ n, FullSize (everyMaskedSession xs S) n ∧ (Draws.maskedSession f S).Exact n := by
  obtain ⟨_,os,o⟩ := h.hidden_count w S
  obtain ⟨_,rs,i⟩ := h.inner_count w
  obtain ⟨_,_,_,rep,z,l,r⟩ := h.repetition_of_opening w S _ os
  have all := rep.product ((h.wides_count.product h.wides_count).product rs)
  have count := all.map (fun p => (⟨p.1,p.2.1,p.2.2⟩ : MaskedCoins F S))
    (by rintro ⟨a,b,c⟩ ⟨d,e,g⟩ eq; cases eq; rfl)
  simp only [Transfer.pairs,List.map_flatMap,List.map_map,Function.comp_def,Nat.add_assoc] at count
  refine h.twice w S count (read := Draws.maskedRepetition f S) ?_ MaskedSessionCoins.mk
    (by rintro ⟨a,b,c⟩ ⟨d,e,g⟩ eq; cases eq; rfl)
  refine z.bind fun _ => l.bind fun _ => r.bind fun _ => ?_
  simp only [← Nat.add_assoc] at o ⊢
  exact o.bind fun _ => i.map _

end Constructions.FlockTyped.FullSize
