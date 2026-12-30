module

public import security.Definitions.Transfer
public import security.Proofs.Communication
public import security.Proofs.Transfer.Splice
public import security.Proofs.Complexity.Trace

/-! Hardness and limited reuse use different facts. Covering the reference trace limits reuse,
even when its gates are arranged very differently from the prover’s. -/

@[expose] public section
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

section
variable {E : W → Prop} {g Δ k : Nat}

private theorem route_zero (bits : X ⟶[BitOp.eval,E,0,k] T) :
    ∃ (m : W → Bits k) (p : I ⊕ J → I ⊕ Fin k),
      ∀ w, E w → Complexity.joint X m w ∘ p = Complexity.joint X T w := by
  obtain ⟨m,C,size,feed,pin,ok⟩ := bits
  have raw (i) : C.computed i = false := by
    apply Bool.eq_false_iff.mpr
    intro used
    have mem : i ∈ C.computedGates :=
      List.mem_filter.mpr ⟨List.mem_finRange _,used⟩
    exact Nat.not_lt_of_ge size (List.length_pos_of_mem mem)
  refine ⟨m,Sum.elim Sum.inl (feed ∘ pin),?_⟩
  intro w hw
  funext j
  cases j with
  | inl => rfl
  | inr j =>
    exact (C.evaluate_input BitOp.eval _ (pin j) (raw _)).symm.trans (congrFun (ok w hw) j)

/-- A fixed pin assignment gives a decoder with no gates. Shared pins
    and primary inputs are counted only by their contribution to used. -/
theorem supply_zero {C : CircuitDescription BitOp} {feed : C.Gate → I}
    {pin : J → C.Gate} (ok : ∀ w, E w → trace C feed X w ∘ pin = T w) :
    X ⟶[BitOp.eval,E,0,(used C pin).length] T := by
  obtain ⟨m,route,eq⟩ := supply feed pin ok
  let A : CircuitDescription BitOp :=
    {size := C.size, gate := fun _ => .input, outputCount := 0, output := Fin.elim0}
  let p (i : C.Gate) := if h : ∃ j, pin j = i then route (.inr h.choose) else .inl (feed i)
  refine ⟨m,A,by simp [A,CircuitDescription.computedGates,CircuitDescription.computed],p,pin,?_⟩
  intro w hw
  funext j
  have mem : ∃ a, pin a = pin j := ⟨j,rfl⟩
  rw [Function.comp_apply,A.evaluate_input _ _ _ rfl]
  change Complexity.joint X m w (p (pin j)) = _
  simp only [p,dite_eq_left mem]
  have same : Complexity.joint X m w (route (.inr mem.choose)) = T w mem.choose :=
    congrFun (eq w hw) (.inr mem.choose)
  rw [same,← ok w hw,Function.comp_apply,mem.choose_spec]
  rfl

/-- If we could supply T using k bits, it takes at most k+Δ gates
    to compute T. Use the split on an optimal circuit for this family.
    A recovery costing b gates gives its full trace in b+k gates. -/
theorem LimitedReuse.price (reuse : LimitedReuse X T Δ)
    (run : X ⟶[BitOp.eval,E,g] T) (bits : X ⟶[BitOp.eval,E,0,k] T) :
    X ⟶[BitOp.eval,E,k+Δ] T := by
  induction g using Nat.strongRecOn with
  | ind g ih =>
    obtain ⟨C,size,feed,pin,ok⟩ := run
    have same : Matches E (trace C feed X) T (fun _ => True) (fun _ => True) :=
      fun j _ => ⟨pin j,trivial,fun w hw => congrFun (ok w hw) j⟩
    obtain ⟨a,b,cap,first,D,cost,f,r,good⟩ := limited_iff_trace.mp reuse C feed E same
    by_cases small : a ≤ k+Δ
    · obtain ⟨A,hA,rest⟩ := first
      exact ⟨A,Nat.le_trans hA small,rest⟩
    obtain ⟨msg,p,eq⟩ := route_zero bits
    have rebuilt : X ⟶[BitOp.eval,E,b+k] trace C feed X := by
      apply (Complexity.trace_advice_iff C E X _ feed BitOp.eval
        (fun _ _ => C.evaluate_correct _ _) (fun i raw =>
          ⟨feed i,fun w _ => (C.evaluate_input BitOp.eval (X w ∘ feed) i raw).symm⟩)).mp
      refine ⟨msg,D,cost,p ∘ f,r,?_⟩
      intro w hw
      change D.evaluate BitOp.eval ((Complexity.joint X msg w ∘ p) ∘ f) ∘ r = _
      rw [eq w hw]
      exact good w hw
    obtain ⟨A,work,wiring,out,agree⟩ := rebuilt
    exact ih (b+k) (by omega) ⟨A,work,wiring,out ∘ pin,fun w hw =>
      (congrArg (· ∘ pin) (agree w hw)).trans (ok w hw)⟩

/-- Quantifying over all implementations is equivalent to checking
    a property of the declaration on every family on which it is
    computable. The quantifier over g just expresses computability. -/
theorem limited_iff_price [Nonempty I] :
    LimitedReuse X T Δ ↔
    ∀ (E : W → Prop) (g k : Nat), (X ⟶[BitOp.eval,E,g] T) →
      (X ⟶[BitOp.eval,E,0,k] T) → X ⟶[BitOp.eval,E,k+Δ] T := by
  refine ⟨fun reuse _ _ _ => reuse.price,?_⟩
  intro price
  apply limited_iff_trace.mpr
  intro C feed E _ same
  obtain ⟨pin,ok⟩ := pins same
  obtain ⟨D,size,f,r,eq⟩ := splice C feed pin X T E ok id
  have first : X ⟶[BitOp.eval,E,C.computedGates.length] T :=
    ⟨C,Nat.le_refl _,feed,pin,ok⟩
  have cheap := price E _ _ first (supply_zero ok)
  have le : (used C pin).length ≤ C.computedGates.length := List.length_filter_le _ _
  exact ⟨(used C pin).length+Δ,D.computedGates.length,by omega,cheap,D,Nat.le_refl _,f,r,eq⟩

/-- For any declared circuit, only the comparison between the two
    costs matters. No quantification over prover circuits remains. -/
theorem limited_on_families [Nonempty I] (run : X ⟶[BitOp.eval,fun _ => True,g] T) :
    LimitedReuse X T Δ ↔
    ∀ (E : W → Prop) (k : Nat), (X ⟶[BitOp.eval,E,0,k] T) → X ⟶[BitOp.eval,E,k+Δ] T :=
  limited_iff_price.trans ⟨fun p _ _ => p _ _ _ (run.restrict (fun _ _ => trivial)),
    fun p _ _ _ _ => p _ _⟩

theorem LimitedReuse.sources {ws : List W} {L num den : Nat}
    (reuse : LimitedReuse X T Δ) (hard : SizeLowerBound ws X T L num den) :
    SourceBound ws X T (L-Δ) num den := by
  intro E C feed pin ok small
  have run : X ⟶[BitOp.eval,E,C.computedGates.length] T :=
    ⟨C,Nat.le_refl _,feed,pin,ok⟩
  exact hard _ _ (reuse.price run (supply_zero ok)) (by omega)

/-- Even on partial agreement, the generic subtraction cannot credit
    more gates than the number of reported bits. The mass condition
    rules out a vacuous lower bound on an unattainable family. -/
theorem LimitedReuse.credit_le_width (reuse : LimitedReuse X T Δ)
    (hard : SizeLowerBound ws X T L num den)
    (large : num * ws.length < den * hits ws E)
    (run : X ⟶[BitOp.eval,E,g] T) (js : List J) (all : ∀ j, j ∈ js) :
    L-Δ ≤ js.length := by
  obtain ⟨C,_,feed,pin,ok⟩ := run
  have lower : L-Δ ≤ (used C pin).length := Nat.le_of_not_gt fun short =>
    Nat.not_le_of_gt large (reuse.sources hard E C feed pin ok short)
  have nd : (used C pin).Nodup := ((List.nodup_finRange _).filter C.computed).filter _
  have sub : used C pin ⊆ js.map pin := by
    intro p hp
    obtain ⟨j,eq⟩ := of_decide_eq_true (List.mem_filter.mp hp).2
    exact List.mem_map.mpr ⟨j,all j,eq⟩
  simpa using Nat.le_trans lower (nd.length_le_of_subset sub)

end

/-- If X and T reveal the reference trace up to Δ gates, reuse costs
at most Δ. The actual circuit need not implement the reference algorithm.
This is uniform over every subfamily E, without a probability threshold. -/
theorem limited_of_trace [Nonempty I] {Δ : Nat} (R : CircuitDescription BitOp)
    (input : R.Gate → I) (out : J → R.Gate)
    (ref : ∀ w, trace R input X w ∘ out = T w)
    (recover : Complexity.joint X T ⟶[BitOp.eval,fun _ => True,Δ] trace R input X) :
    LimitedReuse X T Δ := by
  apply limited_iff_price.mpr
  intro E _ k _ bits
  obtain ⟨msg,route,agree⟩ := route_zero bits
  have raw (i) (hi : R.computed i = false) :
      ∃ j, ∀ w, E w → X w j = trace R input X w i :=
    ⟨input i,fun w _ => (R.evaluate_input BitOp.eval (X w ∘ input) i hi).symm⟩
  have run : X ⟶[BitOp.eval,E,Δ+k] trace R input X := by
    apply (Complexity.trace_advice_iff R E X _ input BitOp.eval
      (fun w _ => R.evaluate_correct _ _) raw).mp
    obtain ⟨A,c,p,r,same⟩ := recover
    refine ⟨msg,A,c,route ∘ p,r,?_⟩
    intro w hw
    change A.evaluate BitOp.eval ((Complexity.joint X msg w ∘ route) ∘ p) ∘ r = _
    rw [agree w hw,same w trivial]
    rfl
  obtain ⟨A,c,p,r,same⟩ := run
  exact ⟨A,by omega,p,r ∘ out,fun w hw =>
    (congrArg (· ∘ out) (same w hw)).trans (ref w)⟩

/-- It suffices to compare costs on the entire domain. An optimal
    implementation of the declaration loses at most Δ gates when all
    its checked sources are removed. It then witnesses limited reuse
    uniformly on every subfamily, for every actual implementation. -/
theorem limited_iff [Nonempty I] {g Δ : Nat} (run : X ⟶[BitOp.eval,fun _ => True,g] T) :
    LimitedReuse X T Δ ↔
    ∀ k, (X ⟶[BitOp.eval,fun _ => True,0,k] T) →
      X ⟶[BitOp.eval,fun _ => True,k+Δ] T := by
  refine ⟨fun reuse _ => reuse.price run,?_⟩
  intro price
  induction g using Nat.strongRecOn with
  | ind g ih =>
    obtain ⟨R,size,f,out,ref⟩ := run
    by_cases small : (used R out).length+Δ < g
    · exact ih _ small (price _ (supply_zero ref))
    apply limited_of_trace R f out (fun w => ref w trivial)
    obtain ⟨D,cost,p,r,ok⟩ := splice R f out X T _ ref id
    exact ⟨D,by omega,p,r,ok⟩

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
