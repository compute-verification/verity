import security.Proofs.Transfer.LimitedReuse
import security.Proofs.Transfer.Whole
import security.Proofs.Transfer.Density

/-! Remove gates that become constants when the task input is fixed.
    A challenge lower bound leaves little room for such gates. Bound
    external inputs by counting how often each direct use forces one. -/
set_option autoImplicit false
namespace Verity.Transfer.FixedGates
open Verity Program Classical InputComplexity

variable {A V R I J : Type} {C : CircuitDescription BitOp}
  {s L num den a b d factor : Nat} {xs : List A} {rs : List R}
  {u : A → V → Bool} {coins : R → I → Bool}
  {feed : C.Gate → (V ⊕ Bool) ⊕ I}

def data (u : A → V → Bool) (x : A) := Sum.elim (u x) (id : Bool → Bool)

def inputs (u : A → V → Bool) (coins : R → I → Bool) (w : A × R) :=
  Sum.elim (data u w.1) (coins w.2)

def fixed (C : CircuitDescription BitOp) (feed : C.Gate → (V ⊕ Bool) ⊕ I)
    (u : A → V → Bool) (coins : R → I → Bool) (x : A) (i : C.Gate) :=
  ∀ r z, trace C feed (inputs u coins) (x,r) i = trace C feed (inputs u coins) (x,z) i

/-- The lower bound is on the declared outputs as functions of the
    challenge with x fixed. Unrestricted reuse and internal wiring. -/
theorem few [Nonempty R] {check : R → (J → Bool) → Prop} (x : A)
    (hard : Task.Hard rs (fun y => ∃ g < L, (fun r => inputs u coins (x,r))
      ⟶[BitOp.eval,fun _ => True,g] y) check num den)
    (pin : J → C.Gate)
    (often : num * rs.length < den * hits rs
      (fun r => check r (trace C feed (inputs u coins) (x,r) ∘ pin)))
    (room : C.computedGates.length ≤ L+s) :
    hits C.computedGates (fixed C feed u coins x) ≤ s := by
  let X (r : R) := inputs u coins (x,r)
  let keep i := decide (¬fixed C feed u coins x i)
  let τ r := trace C feed X r
  have give i (h : C.computed i = false ∨ keep i = false) :
      ∃ j, ∀ r, True → τ r i = X r j := by
    rcases h with h | h
    · exact ⟨feed i,fun _ _ => C.evaluate_input _ _ _ h⟩
    have eq : fixed C feed u coins x i := by simpa [keep] using h
    let r₀ : R := Classical.ofNonempty
    exact ⟨.inl (.inr (τ r₀ i)),fun r _ => eq r r₀⟩
  have reduced := substitute C (fun _ => True) X τ (fun _ => C.evaluate_correct _ _) keep give pin
  have bound : L ≤ (C.computedGates.filter keep).length := Nat.le_of_not_lt fun lt =>
    Nat.not_le_of_gt often (hard _ ⟨_,lt,reduced⟩)
  have eq : C.computedGates.length =
      hits C.computedGates (fixed C feed u coins x) + (C.computedGates.filter keep).length := by
    simpa only [hits,keep,List.countP_eq_length_filter,decide_not,decide_eq_true_eq] using
      List.length_eq_countP_add_countP (fun i => decide (fixed C feed u coins x i))
        (l := C.computedGates)
  omega

private noncomputable def external (C : CircuitDescription BitOp) (feed : C.Gate → (V ⊕ Bool) ⊕ I)
    (omitV : List V) (p : C.Gate) : Option V :=
  if C.computed p then none else
    match feed p with
    | .inl (.inl v) => if v ∈ omitV then none else some v
    | _ => none

private theorem external_mem {v : V} {p : C.Gate} {omitV : List V}
    (h : external C feed omitV p = some v) :
    C.computed p = false ∧ feed p = .inl (.inl v) ∧ v ∉ omitV := by
  unfold external at h
  split at h
  · contradiction
  next h₀ =>
    split at h
    · next w e =>
      by_cases hw : w ∈ omitV
      · simp [hw] at h
      simp [hw] at h
      subst v
      exact ⟨Bool.eq_false_iff.mpr h₀,e,hw⟩
    contradiction

private theorem per_gate {F : A → Prop} (omitV : List V) (ratio : 2*a ≤ b)
    (often : ∀ v, v ∉ omitV →
      a * hits xs F ≤ b * hits xs (fun x => F x ∧ u x v = false))
    (i : C.Gate) :
    ((C.sources i).filterMap (external C feed omitV)).length * (a * hits xs F) ≤
      b * hits xs (fun x => F x ∧ fixed C feed u coins x i) := by
  cases eq : C.gate i with
  | input => simp [CircuitDescription.sources,eq]
  | apply op args =>
    cases op
    let p (j : Fin 2) : C.Gate := (args j).castLE (Nat.le_of_lt i.isLt)
    have src : C.sources i = [p 0,p 1] := by
      rw [CircuitDescription.sources,eq]
      exact List.ofFn_succ
    rw [src]
    have val x r : trace C feed (inputs u coins) (x,r) i =
        (!(trace C feed (inputs u coins) (x,r) (p 0) &&
           trace C feed (inputs u coins) (x,r) (p 1))) := by
      have h := C.evaluate_correct BitOp.eval (inputs u coins (x,r) ∘ feed) i
      simp only [CircuitDescription.correctAt,eq,BitOp.eval] at h
      exact h
    have raw j v (h : external C feed omitV (p j) = some v) x r :
        trace C feed (inputs u coins) (x,r) (p j) = u x v := by
      unfold trace
      rw [C.evaluate_input _ _ _ (external_mem h).1,Function.comp_apply,(external_mem h).2.1]
      rfl
    have one j v (h : external C feed omitV (p j) = some v) :
        a * hits xs F ≤ b * hits xs (fun x => F x ∧ fixed C feed u coins x i) := by
      apply Nat.le_trans (often v (external_mem h).2.2)
      apply Nat.mul_le_mul_left
      apply hits.mono
      rintro x ⟨hx,zero⟩
      refine ⟨hx,fun r z => ?_⟩
      rw [val,val]
      rcases (show j = 0 ∨ j = 1 by omega) with rfl|rfl <;> simp [raw _ _ h,zero]
    simp only [List.filterMap_cons,List.filterMap_nil]
    cases h : external C feed omitV (p 0) with
    | none =>
      cases e : external C feed omitV (p 1) with
      | none => simp
      | some v => simpa using one _ v e
    | some v =>
      cases e : external C feed omitV (p 1) with
      | none => simpa using one _ v h
      | some w =>
        change 2 * (a * hits xs F) ≤ _
        rw [← Nat.mul_assoc]
        apply Nat.mul_le_mul ratio
        apply hits.mono
        exact fun x hx => ⟨hx,fun r z => by simp [val,raw _ _ h,raw _ _ e]⟩

/-- Except for at most d coordinates, each direct use of task data
    forces its NAND to be constant on at least an a/b fraction of the
    selected task inputs. A gate reading two task bits is always fixed. -/
theorem count {E : A → Prop} {k : Nat} (positive : 0 < a) (ratio : 2*a ≤ b)
    (price : b*s ≤ a*k) (dist : PatternBound xs u (d+1) factor)
    (large : b^(d+1) * (factor*xs.length) < (2*(b-a))^(d+1) * hits xs E)
    (budget : ∀ x, E x → hits C.computedGates (fixed C feed u coins x) ≤ s) :
    ∃ vs : List V, vs.length ≤ d+k ∧
      ∀ i ∈ C.computedGates, ∀ p ∈ C.sources i, C.computed p = false →
        ∀ v, feed p = .inl (.inl v) → v ∈ vs := by
  obtain ⟨omitV,F,len,sub,_,pos,rich⟩ := frequent_slice (k := 1) (d := d) (a := a) (b := b)
    (by simpa using dist : PatternBound xs u (1*(d+1)) factor)
    (E := E) (by simpa using large)
  have often v (hv : v ∉ omitV) : a*hits xs F ≤ b*hits xs (fun x => F x ∧ u x v = false) :=
    Nat.le_of_lt (by simpa using rich [v] (by simp) (by simpa using hv) (fun _ => false))
  let used (i : C.Gate) := (C.sources i).filterMap (external C feed omitV)
  let cut (p : C.Gate × A) := F p.2 ∧ fixed C feed u coins p.2 p.1
  have lower (l : List C.Gate) :
      (l.flatMap used).length * (a*hits xs F) ≤ b*hits (pairs l xs) cut := by
    rw [count_rows]
    induction l with
    | nil => simp
    | cons i l ih =>
      rw [List.flatMap_cons,List.length_append,List.map_cons,List.sum_cons,
        Nat.add_mul,Nat.mul_add]
      exact Nat.add_le_add (per_gate (feed := feed) (C := C) (coins := coins) omitV ratio often i) ih
  have upper := bound_rows xs C.computedGates (fun p => cut p.swap) F 1 s (by
    intro x _
    by_cases hx : F x
    · simpa [cut,hx] using budget x (sub x hx)
    simp [cut,hx,hits])
  rw [Nat.one_mul] at upper
  have ct := lower C.computedGates
  rw [swap] at ct
  have sz : (C.computedGates.flatMap used).length ≤ k := by
    apply Nat.le_of_mul_le_mul_right _ (Nat.mul_pos positive pos)
    apply Nat.le_trans ct
    apply Nat.le_trans (Nat.mul_le_mul_left b upper)
    rw [Nat.mul_left_comm, Nat.mul_left_comm k]
    simpa only [Nat.mul_comm, Nat.mul_assoc,Nat.mul_left_comm] using
      Nat.mul_le_mul_left (hits xs F) price
  refine ⟨omitV ++ C.computedGates.flatMap used,?_,?_⟩
  · rw [List.length_append]
    simpa using Nat.add_le_add len sz
  intro i hi p hp raw v atV
  by_cases hv : v ∈ omitV
  · exact List.mem_append_left _ hv
  apply List.mem_append_right
  exact List.mem_flatMap.mpr ⟨i,hi,List.mem_filterMap.mpr
    ⟨p,hp,by simp [external,raw,atV,hv]⟩⟩

end Verity.Transfer.FixedGates
