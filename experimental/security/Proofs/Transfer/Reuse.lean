import security.Definitions.Transfer
import security.Proofs.Communication
import security.Proofs.Transfer.Splice
import security.Proofs.Complexity.Trace

/-! Hardness and limited reuse use different facts. Covering the reference trace limits reuse,
even when its gates are arranged very differently from the prover’s. -/
set_option autoImplicit false
namespace Verity.Transfer
open Verity Program Classical
variable {W I J : Type} {X : W → I → Bool} {T : W → J → Bool}
    {ws : List W} {L num den : Nat}

/-- Each distinct computed pin supplies one arbitrary bit. The choice of wires is fixed throughout E. -/
theorem supply {C : CircuitDescription BitOp} {E : W → Prop}
    (feed : C.Gate → I) (pin : J → C.Gate)
    (ok : ∀ w, E w → trace C feed X w ∘ pin = T w) :
    ∃ (msg : W → Bits (used C pin).length)
      (route : I ⊕ J → I ⊕ Fin (used C pin).length),
      ∀ w, E w → Complexity.joint X msg w ∘ route = Complexity.joint X T w := by
  let gs := used C pin
  have mem (p : J) (h : C.computed (pin p) = true) : pin p ∈ gs :=
    List.mem_filter.mpr ⟨List.mem_filter.mpr ⟨List.mem_finRange _,h⟩,
      decide_eq_true (show ∃ q, pin q = pin p from ⟨p,rfl⟩)⟩
  let pick (p : J) : I ⊕ Fin gs.length :=
    if h : C.computed (pin p) then .inr (List.get_of_mem (mem p h)).choose else .inl (feed (pin p))
  refine ⟨fun w => trace C feed X w ∘ gs.get,Sum.elim Sum.inl pick,?_⟩
  intro w hw
  funext i
  rcases i with i|p
  · rfl
  · simp only [Function.comp_apply,Sum.elim_inr,pick,Complexity.joint]
    split
    · rename_i h
      rw [← ok w hw]
      exact congrArg (trace C feed X w) (List.get_of_mem (mem p h)).choose_spec
    · rename_i h
      rw [← ok w hw]
      exact (C.evaluate_input BitOp.eval (X w ∘ feed) (pin p) (Bool.eq_false_iff.mpr h)).symm

/-- If X and T reveal the reference trace up to h gates, reuse costs
at most h. The actual circuit need not implement the reference algorithm.
This is uniform over every subfamily E, without a probability threshold. -/
theorem limited_of_trace [Nonempty I] {h : Nat} (R : CircuitDescription BitOp)
    (input : R.Gate → I) (out : J → R.Gate)
    (ref : ∀ w, trace R input X w ∘ out = T w)
    (recover : Complexity.joint X T ⟶[BitOp.eval,fun _ => True,h] trace R input X) :
    LimitedReuse X T h := by
  intro C feed E _ match'
  obtain ⟨pin,ok⟩ := pins (C := C) (feed := feed) (X := X) match'
  obtain ⟨D,size,f,o,eq⟩ := splice C feed pin X T E ok id
  obtain ⟨msg,route,agree⟩ := supply feed pin ok
  have raw (i) (hi : R.computed i = false) :
      ∃ j, ∀ w, E w → X w j = trace R input X w i :=
    ⟨input i,fun w _ => (R.evaluate_input BitOp.eval (X w ∘ input) i hi).symm⟩
  have run : X ⟶[BitOp.eval,E,h+(used C pin).length] trace R input X := by
    apply (Complexity.trace_advice_iff R E X _ input BitOp.eval
      (fun w _ => R.evaluate_correct _ _) raw).mp
    obtain ⟨A,c,p,r,same⟩ := recover
    refine ⟨msg,A,c,route ∘ p,r,?_⟩
    intro w hw
    change A.evaluate BitOp.eval ((Complexity.joint X msg w ∘ route) ∘ p) ∘ r = _
    rw [agree w hw,same w trivial]
    rfl
  have le : (used C pin).length ≤ C.computedGates.length := List.length_filter_le _ _
  obtain ⟨A,c,p,r,same⟩ := run
  exact ⟨h+(used C pin).length,D.computedGates.length,by omega,
    ⟨A,c,p,r ∘ out,fun w hw => (congrArg (· ∘ out) (same w hw)).trans (ref w)⟩,
    D,Nat.le_refl _,f,o,eq⟩

/-- All computed gates are exposed to the check. The exposure can include
duplicates in any order. The hash is used only to prove correspondence. -/
theorem full_trace [Nonempty I] (R : CircuitDescription BitOp)
    (input : R.Gate → I) (out : J → R.Gate)
    (ref : ∀ w, trace R input X w ∘ out = T w)
    (all : ∀ i, R.computed i = true → ∃ j, out j = i) :
    LimitedReuse X T 0 := by
  apply limited_of_trace R input out ref
  have cover (i : R.Gate) : ∃ p, ∀ w, trace R input X w i = Complexity.joint X T w p := by
    cases e : R.computed i with
    | false => exact ⟨.inl (input i),fun w => R.evaluate_input _ _ _ e⟩
    | true =>
      obtain ⟨j,rfl⟩ := all i e
      exact ⟨.inr j,fun w => congrFun (ref w) j⟩
  let wires : CircuitDescription BitOp :=
    {size := R.size, gate := fun _ => .input, outputCount := 0, output := Fin.elim0}
  refine ⟨wires,by simp [wires,CircuitDescription.computedGates,CircuitDescription.computed],
    fun i => (cover i).choose,id,?_⟩
  intro w _
  funext i
  exact (wires.evaluate_input BitOp.eval _ i rfl).trans ((cover i).choose_spec w).symm

end Verity.Transfer
