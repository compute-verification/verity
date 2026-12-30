module

public import security.Definitions.Transfer
public import security.Proofs.Transfer.Cut
public import security.Proofs.Transfer.Finite

/-! Fixed wires and gate removal for an ordered vector of functions.
The input distribution, choice of coordinates and protocol are external.
No salt or matrix operations occur in the statement. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Transfer
open Verity Program Classical
variable {W I J Y : Type} (C : CircuitDescription BitOp)
  (feed : C.Gate → I) (pin : J → C.Gate)

/-- Remove every distinct computed gate supplying a checked coordinate.
Only the remaining circuit sees the reconstructed vector as an input. -/
theorem splice [Nonempty I] (X : W → I → Bool) (T : W → J → Bool)
    (E : W → Prop) (ok : ∀ w, E w → trace C feed X w ∘ pin = T w)
    (read : Y → C.Gate) :
    let slack := C.computedGates.length - (used C pin).length
    ∃ D : CircuitDescription BitOp, D.computedGates.length ≤ slack ∧
      ∃ (f : D.Gate → I ⊕ J) (r : Y → D.Gate),
        ∀ w, E w → D.evaluate BitOp.eval (Sum.elim (X w) (T w) ∘ f) ∘ r =
          trace C feed X w ∘ read := by
  intro slack
  let keep := fun g => decide (¬ ∃ j, pin j = g)
  have give (g : C.Gate) (h : C.computed g = false ∨ keep g = false) :
      ∃ i : I ⊕ J, ∀ w, E w → trace C feed X w g = Sum.elim (X w) (T w) i := by
    rcases h with prim | gone
    · exact ⟨.inl (feed g),fun w _ => C.evaluate_input _ _ g prim⟩
    · have yes : ∃ j, pin j = g := by simpa [keep] using gone
      obtain ⟨j,rfl⟩ := yes
      exact ⟨.inr j,fun w hw => congrFun (ok w hw) j⟩
  have parts (gs : List C.Gate) :
      (gs.filter keep).length + (gs.filter fun g => decide (∃ j, pin j = g)).length =
        gs.length := by
    induction gs with
    | nil => rfl
    | cons g gs ih =>
      by_cases e : ∃ j, pin j = g <;>
        simp only [List.filter_cons,keep,e,not_true_eq_false,not_false_eq_true,decide_true,
          decide_false,Bool.false_eq_true,ite_true,ite_false,List.length_cons] at ih ⊢ <;> omega
  obtain ⟨D,sz,f,r,agree⟩ := substitute C E (fun w => Sum.elim (X w) (T w)) (trace C feed X)
    (fun _ => C.evaluate_correct _ _) keep give read
  have le : D.computedGates.length ≤ slack := by
    have eq := parts C.computedGates
    unfold slack used
    omega
  exact ⟨D,le,f,r,agree⟩

section
variable {X : W → I → Bool} {T : W → J → Bool}

/-- Choose the actual source of every coordinate once on the whole family. -/
theorem pins {C : CircuitDescription BitOp} {feed : C.Gate → I} {E : W → Prop}
    (match' : Matches E (trace C feed X) T (fun _ => True) (fun _ => True)) :
    ∃ pin : J → C.Gate, ∀ w, E w → trace C feed X w ∘ pin = T w := by
  exact ⟨fun j => (match' j trivial).choose,fun w hw =>
    funext fun j => (match' j trivial).choose_spec.2 w hw⟩

variable {c Δ : Nat} {g : W → Y → Bool} {E : W → Prop}

/-- If f is a fixed projection of g, including f among the outputs is free. -/
theorem Size.of_projection (run : Size X g c E) (pick : J → Y)
    (eq : ∀ w, E w → g w ∘ pick = T w) :
    Size X (Complexity.joint T g) c E := by
  obtain ⟨D,sz,f,r,ok⟩ := run
  refine ⟨D,sz,f,Sum.elim (r ∘ pick) r,?_⟩
  intro w hw
  funext i
  cases i with
  | inl j => exact (congrFun (ok w hw) (pick j)).trans (congrFun (eq w hw) j)
  | inr j => exact congrFun (ok w hw) j

/-- Two observations of one execution cost at most one circuit.
    The selections are fixed across the entire family E. -/
theorem joint_size {C : CircuitDescription BitOp} {feed : C.Gate → I}
    (cap : C.computedGates.length ≤ c)
    (declared : Matches E (trace C feed X) T (fun _ => True) (fun _ => True))
    (actual : Matches E (trace C feed X) g (fun _ => True) (fun _ => True)) :
    Size X (Complexity.joint T g) c E := by
  obtain ⟨p,left⟩ := pins declared
  obtain ⟨q,right⟩ := pins actual
  refine ⟨C,cap,feed,Sum.elim p q,?_⟩
  intro w hw
  funext i
  cases i with
  | inl j => exact congrFun (left w hw) j
  | inr j => exact congrFun (right w hw) j

/-- Taking g to be the full trace is equivalent to quantifying over all
    actual outputs. Structural proofs can work directly with the trace. -/
theorem limited_iff_trace :
    LimitedReuse X T Δ ↔
    ∀ (C : CircuitDescription BitOp) (feed : C.Gate → I) (E : W → Prop),
      let τ := trace C feed X
      Matches E τ T (fun _ => True) (fun _ => True) →
      ∃ a b, a+b ≤ C.computedGates.length+Δ ∧ Size X T a E ∧
        Size (Complexity.joint X T) τ b E := by
  constructor
  · intro reuse C f F τ agree
    obtain ⟨p,ok⟩ := pins agree
    have run : Size X τ C.computedGates.length F := ⟨C,Nat.le_refl _,f,id,fun _ _ => rfl⟩
    exact reuse (run.of_projection p ok)
  · rintro split K y F G ⟨C,size,f,p,ok⟩
    have left : Matches F (trace C f X) T (fun _ => True) (fun _ => True) :=
      fun j _ => ⟨p (.inl j),trivial,fun w hw => congrFun (ok w hw) (.inl j)⟩
    obtain ⟨a,b,cap,first,D,d,feed,q,eq⟩ := split C f F left
    exact ⟨a,b,by omega,first,D,d,feed,q ∘ p ∘ Sum.inr,fun w hw =>
      (congrArg (· ∘ (p ∘ Sum.inr)) (eq w hw)).trans
        (congrArg (· ∘ Sum.inr) (ok w hw))⟩

end
end Verity.Transfer
