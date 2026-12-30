module

public import security.Definitions.Communication
public import security.Proofs.Complexity

@[expose] public section

set_option autoImplicit false
namespace Verity.Transfer
open Program InputComplexity
variable {W I J O : Type} {c k g K : Nat}
variable {X : W → I → Bool} {Y : W → J → Bool}

theorem Low.fits (l : Low c k X Y g K) : X ⟶[BitOp.eval,fun _ => True,g] Y := by
  induction l with
  | circuit C _ work f _ r eq => exact ⟨C,work,f,r,fun w _ => eq w⟩
  | seq _ _ a b => exact Complexity.compose_direct BitOp.eval _ a b

theorem Low.select (l : Low c k X Y g K) (f : O → J) :
    Low c k X (fun w => Y w ∘ f) g K := by
  induction l generalizing O with
  | circuit C bs work feed bl read eq =>
      exact .circuit C bs work feed bl (read ∘ f) (fun w => congrArg (· ∘ f) (eq w))
  | seq first _ _ ih => exact .seq first (ih f)

theorem singleton_blocks (C : CircuitDescription BitOp) (X : W → I → Bool) (feed : C.Gate → I)
    (hc : 1 ≤ c) (hk : 2 ≤ k) :
    Blocks C (C.computedGates.map (fun i => ([i], C.sources i))) c k
      (2*C.computedGates.length) X feed := by
  have two (i : C.Gate) : (C.sources i).length ≤ 2 := by
    unfold CircuitDescription.sources
    cases C.gate i with
    | input => simp
    | apply op _ => cases op; simp
  unfold Blocks
  suffices ∀ l : List C.Gate,
      ((l.map (fun i => ([i], C.sources i))).flatMap Prod.fst) = l ∧
      ((l.map (fun i => ([i], C.sources i))).map (fun b => b.2.length)).sum ≤ 2*l.length by
    refine ⟨by rw [(this _).1],(this _).2,?_⟩
    intro b hb
    obtain ⟨i,_,rfl⟩ := List.mem_map.mp hb
    exact ⟨hc, Nat.le_trans (two i) hk, fun j hj a ha =>
      Or.inr (Or.inl (by simp only [List.mem_singleton] at hj; subst j; exact ha))⟩
  intro l
  induction l with
  | nil => simp
  | cons i l ih =>
    simp only [List.map_cons,List.flatMap_cons,List.singleton_append,List.sum_cons,
      List.length_cons,ih.1]
    have := two i
    exact ⟨trivial,by omega⟩

theorem Low.of_gates (hc : 1 ≤ c) (hk : 2 ≤ k)
    (h : X ⟶[BitOp.eval,fun _ => True,g] Y) : Low c k X Y g (2*g) := by
  obtain ⟨C,work,feed,read,eq⟩ := h
  obtain ⟨a,b,d⟩ := singleton_blocks C X feed hc hk
  exact .circuit C _ work feed ⟨a,Nat.le_trans b (Nat.mul_le_mul_left _ work),d⟩ read
    (fun w => eq w trivial)

end Verity.Transfer
