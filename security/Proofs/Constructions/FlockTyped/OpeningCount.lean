module
public import Proofs.Constructions.FlockTyped.FullSize
public import Proofs.Constructions.FlockTyped.OpeningPhaseLaw

public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Common Rounds

variable {F : Type} {xs : List F} {bits : Nat} {f : Format F}

namespace Draws

theorem exact_vector (w : Format.Suffix f.read (Frame.skipFixed bits)) (n : Nat) :
    Exact (next (f.vector n)) (n*bits) := w.vector n

theorem exact_wide (w : Format.Suffix f.read (Frame.skipFixed bits)) :
    Exact (next f.wide) (2*bits) := by
  rw [two_mul]
  exact (w.fixedPair w).map _ _

theorem exact_lanes (w : Format.Suffix f.read (Frame.skipFixed bits)) (m l : Nat) :
    Exact (lanes f (lanesAt m l)) (lanesAt m l * (2*bits)) := by
  have eq : lanesAt m l = (lanesAt m l - 1) + 1 := by have := lanesAt_pos m l; omega
  conv => rhs; rw [eq,Nat.succ_mul,Nat.add_comm]
  exact (exact_wide w).join ((exact_wide w).vector _) fun x t => x :: List.ofFn t

theorem exact_sample (w : Format.Suffix f.read (Frame.skipFixed bits)) (cols : Nat) :
    Exact (sample f cols) ((cols+4)*bits+bits) :=
  (exact_vector w _).join (show Exact (next f) bits from w) fun p b => (List.ofFn p,b)

end Draws

namespace FullSize
open Draws

variable (h : FullSize xs bits) (w : Format.Suffix f.read (Frame.skipFixed bits))

include h w

theorem query (lv : Level) :
    ∃ n, FullSize (everyQuery xs lv) n ∧ (Draws.query f lv.queries).Exact n := by
  have both := (h.sequences lv.queries).product ((h.sequences (Nat.log2 (lv.queries-1)+1)).product h)
  have count := both.map (fun t => (⟨t.1,t.2.1,t.2.2⟩ : QueryCoins F))
    (by rintro ⟨a,b,c⟩ ⟨d,e,g⟩ eq; cases eq; rfl)
  simp only [Transfer.pairs,List.map_flatMap,List.map_map,Function.comp_def] at count
  refine ⟨_,count,?_⟩
  exact (exact_vector w _).bind fun _ => (exact_vector w _).bind fun _ =>
      (show Exact (next f) bits from w).map _

private theorem fold_count (m i : Nat) :
    ∃ n, FullSize (everyFold xs (levelAt m i) (levelAt m (i+1))) n ∧ (Draws.fold f m i).Exact n := by
  obtain ⟨_,qs,q⟩ := h.query w (levelAt m i)
  have samples := ((h.sequences ((levelAt m (i+1)).cols + 4)).product h).sequences 2
  have all := (h.wides_count.sequences (lanesAt m i)).product (samples.product qs)
  have count := all.map (fun t => (⟨t.1,t.2.1,t.2.2⟩ : FoldCoins F))
    (by rintro ⟨a,b,c⟩ ⟨d,e,g⟩ eq; cases eq; rfl)
  simp only [lanesAt,Transfer.pairs,List.map_flatMap,List.map_map,Function.comp_def] at count
  refine ⟨_,count,?_⟩
  exact (exact_lanes w m i).bind fun _ => ((exact_sample w _).vector 2).bind fun _ => q.map _

/-- After the initial masked fold the two modes use the same reader
and the same sample space for all remaining levels. -/
theorem levels_count (m : Nat) (sch : List Level) (is : List Nat)
    (get : ∀ i ∈ is, sch.getD i noLevel = levelAt m i ∧ sch.getD (i+1) noLevel = levelAt m (i+1)) :
    let last := levelsAt m - 1
    ∃ n, FullSize (Transfer.pairs
      (vectors (is.map fun i => everyFold xs (sch.getD i noLevel) (sch.getD (i+1) noLevel)))
      (Transfer.pairs (seqs (wides xs) 4) (everyQuery xs (levelAt m last)))) n ∧
      (levels f m is).Exact n := by
  obtain ⟨_,fs,folds⟩ := many (fun i => everyFold xs (sch.getD i noLevel) (sch.getD (i+1) noLevel))
    (Draws.fold f m) is (by
      intro i hi
      rw [(get i hi).1,(get i hi).2]
      exact h.fold_count w m i)
  obtain ⟨_,qs,q⟩ := h.query w (levelAt m (levelsAt m - 1))
  have lanes := exact_lanes w m (levelsAt m - 1)
  rw [lanesAt_last] at lanes
  refine ⟨_,fs.product ((h.wides_count.sequences 4).product qs),?_⟩
  simp only [levels,lanesAt_last]
  exact folds.bind fun _ => lanes.bind fun _ => q.map _

theorem opening_count (S : Constraints) :
    ∃ n, FullSize (everyOpening xs (schedule S.m) S) n ∧ (Draws.opening f S.m).Exact n := by
  have big := levelsAt_ge S.m
  obtain ⟨_,lv,read⟩ := h.levels_count w S.m (schedule S.m) (List.range (levelsAt S.m - 1)) (by
    intro i hi
    have := List.mem_range.mp hi
    exact ⟨schedule_getD _ _ (by omega),schedule_getD _ _ (by omega)⟩)
  have all := (h.sequences (S.m-7)).product (h.product lv)
  have count := all.map (fun t =>
    (⟨t.1,t.2.1,t.2.2.1,t.2.2.2.1,t.2.2.2.2⟩ : OpeningCoins F))
    (by rintro ⟨a,b,c,d,e⟩ ⟨f,g,j,k,l⟩ eq; cases eq; rfl)
  rw [everyOpening,length_schedule,schedule_getD _ (levelsAt S.m-1) (by omega)]
  simp only [Transfer.pairs,List.map_flatMap,List.map_map,Function.comp_def] at count
  refine ⟨_,count,?_⟩
  exact (exact_vector w _).bind fun _ => (show Exact (next f) bits from w).bind fun _ => read.map _

end FullSize
end Constructions.FlockTyped
