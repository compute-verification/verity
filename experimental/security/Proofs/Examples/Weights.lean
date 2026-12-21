import security.Proofs.Training.Weights
import security.Proofs.Training.Recovery
import security.Proofs.Examples.WeightCircuit

set_option autoImplicit false
namespace Verity.Example.Weights
open Binary Learning

def mac : MACs actual where
  count := 2
  width := 1
  positive := by decide
  cost := cost
  weight := weight
  nonempty := by decide
  once := by decide
  operations := by
    intro i h
    change i ∈ [4,5,6,7] at h
    simp only [List.mem_cons,List.not_mem_nil,or_false] at h
    rcases h with rfl|rfl|rfl|rfl <;> decide
  used := by
    intro i b
    match i with
    | ⟨0,_⟩ => exact ⟨4,by decide +revert,by decide +revert⟩
    | ⟨1,_⟩ => exact ⟨6,by decide +revert,by decide +revert⟩

local instance : NeZero mac.count := ⟨by decide⟩

private theorem initial (w : Input) : τ w 0 = w.1 :=
  actual.evaluate_input eval _ 0 rfl

private theorem update (w : Input) : τ w 3 = (w.1 ^^ w.2.1) := by
  have h := actual.evaluate_correct eval (raw w) 3
  change τ w 3 = (τ w 0 ^^ τ w 1) at h
  have x : τ w 1 = w.2.1 := actual.evaluate_input eval _ 1 rfl
  rwa [initial,x] at h

/-- The smaller declaration explains just the weights. Its block reads
    θ as a registered input, charges x and performs a single XOR. -/
def declared : CircuitDescription Op where
  size := 3
  gate
    | ⟨0,_⟩ | ⟨1,_⟩ => .input
    | ⟨2,_⟩ => .apply .add id
  outputCount := 1
  output _ := 2

local instance : NeZero declared.size := ⟨by decide⟩

def values (w : Input) := declared.evaluate eval (fun i => free w i)

private theorem pinned (g : declared.Gate) (_ : declared.computed g = false)
    (h : (g == 0) = true) : ∃ i, ∀ w, free w i = values w g := by
  have eq : g = 0 := by simpa using h
  subst g
  exact ⟨0,fun w => (declared.evaluate_input eval (fun i => free w i) 0 rfl).symm⟩

private theorem link (w : Input) (eq : declared.correctAt eval (values w) 2) :
    values w 2 = τ w 3 := by
  change values w 2 = (values w 0 ^^ values w 1) at eq
  have a : values w 0 = w.1 := declared.evaluate_input eval _ 0 rfl
  have b : values w 1 = w.2.1 := declared.evaluate_input eval _ 1 rfl
  rw [a,b] at eq
  exact eq.trans (update w).symm

theorem cover : mac.blockCover eval free τ 1 1 1 1 0 := by
  refine ⟨1,declared,values,(fun i => i == 0),(fun _ => 0),[[0,1]],by decide,pinned,
    by decide,by decide,by decide,by decide,?_⟩
  intro A h
  have eq : A = [0,1] := by simpa using h
  subst A
  refine ⟨[0],by decide,fun _ _ g _ w => declared.evaluate_correct eval _ g,?_⟩
  rintro ⟨⟨i,_⟩,_⟩
  match i with
  | ⟨0,_⟩ =>
    refine ⟨0,⟨0,by decide,.inr ⟨2,by decide,by decide⟩⟩,fun w => ?_⟩
    exact (declared.evaluate_input eval _ 0 rfl).trans (initial w).symm
  | ⟨1,_⟩ =>
    refine ⟨2,⟨0,by decide,.inl (by decide)⟩,fun w => ?_⟩
    exact link w (declared.evaluate_correct eval _ _)

example : mac.phi3 eval free τ 1 1 1 1 :=
  mac.covered eval free τ cover (by decide) (by decide) (by decide)

/-- Half the MAC gates can use the starting weights. A single wire
    suffices even when there is no compute or advice budget. -/
theorem half : mac.phi3 eval free τ 1 2 0 0 := by
  let wire : CircuitDescription Op := ⟨1,fun _ => .input,0,Fin.elim0,.empty⟩
  refine ⟨by decide,by decide,[0],by decide,by decide,fun _ => Fin.elim0,wire,
    by decide +revert,fun _ => .inl (.inr 0),fun _ => ⟨0,by decide⟩,?_⟩
  intro w _
  funext p
  obtain ⟨⟨i,mem⟩,b⟩ := p
  have eq : i = 0 := by simpa using mem
  subst i
  rw [Function.comp_apply,wire.evaluate_input eval _ _ rfl]
  exact (initial w).symm

/-- At full coverage the second MAC is unavoidable. Its updated weight
    is neither a constant nor an input wire across the whole family. -/
theorem full : ¬mac.phi3 eval free τ 1 1 0 0 := by
  rintro ⟨_,_,A,once,large,advice,small⟩
  have used : (1 : mac.Use) ∈ A := by
    apply Classical.byContradiction
    intro absent
    have sub : A ⊆ [0] := by
      intro i hi
      match i with
      | ⟨0,_⟩ => exact .head _
      | ⟨1,_⟩ => exact False.elim (absent hi)
    have len : A.length ≤ 1 := once.length_le_of_subset sub
    match A with
    | [] => exact (by decide : ¬1 * mac.total ≤ 1 * mac.mass []) large
    | i::rest =>
      have eq : i = 0 := by simpa using sub (List.mem_cons_self (a := i) (l := rest))
      have nil : rest = [] := by simpa using len
      subst rest i
      exact (by decide : ¬1 * mac.total ≤ 1 * mac.mass [0]) large
  obtain ⟨pick,ok⟩ := wires eval small
  let p : mac.Positions A := (⟨1,used⟩,⟨0,by decide⟩)
  have eq (w : Input) :
      Sum.elim (Sum.elim id (free w)) (advice w) (pick p) = (w.1 ^^ w.2.1) :=
    (congrFun (ok w trivial) p).trans (update w)
  generalize pick p = bit at eq
  rcases bit with (b | b) | i
  · have a := eq (false,false,false)
    have c := eq (true,false,false)
    cases b <;> contradiction
  · match b with
    | ⟨0,_⟩ => exact (by decide : false ≠ true) (eq (false,true,false))
    | ⟨1,_⟩ | ⟨2,_⟩ => exact (by decide : false ≠ true) (eq (true,false,false))
  · exact Fin.elim0 i

/-- The same declaration with just one credited operation gives a
    looser, task-independent result. It covers the entire actual trace.
    Four computed gates remain after crediting the update. -/
theorem complete : withConstants free ⟶[eval, (fun _ => True), 1, 1+4] τ := by
  refine from_credit (eval := @eval) (t := 1) (c := 1) (k := 1) (u := 4) actual raw
    (fun g _ => ⟨.inr ⟨g.val % 3,by omega⟩,fun _ => rfl⟩)
    declared values (fun g => g == 0) (fun _ => (0 : Fin 1)) (by decide) pinned
    [0] (by decide) (fun _ _ g _ w => declared.evaluate_correct eval _ g)
    [()] (fun _ => 2) (fun _ => [()]) (fun _ => false)
    (fun w _ => declared.correctAt eval (values w) 2)
    (fun _ _ w => declared.evaluate_correct eval _ _) ?_ ?_
    (fun _ _ => ⟨0,by decide,.inl (by decide)⟩) (by decide)
  · intro _ good
    refine ⟨3,by decide,fun w _ => ?_⟩
    exact (link w (good.2 () (by simp) w trivial)).symm
  · exact List.pairwise_singleton _ _

example : mac.phi3 eval free τ 1 1 1 5 := mac.from_trace complete

end Verity.Example.Weights
