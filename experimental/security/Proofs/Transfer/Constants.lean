module

public import security.Proofs.Transfer.Whole
public import security.Proofs.Transfer.DistributionalComm

/-! A comparison circuit can replace inputs known to be constant on an
    event by literals. Direct outputs must still select the original inputs.
    The comparison receives no bit saying whether the event occurred. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Transfer
open Verity Program CircuitDescription Classical InputComplexity
variable {W I : Type} {b : Cost}

theorem constant_inputs (C : CircuitDescription BitOp) (X : W → I → Bool)
    (feed : C.Gate → I) (E : W → Prop)
    (lit : Bool → I) (literal : ∀ w v, X w (lit v) = v)
    (inputs : List I)
    (cover : ∀ i ∈ C.computedGates, ∀ p ∈ C.sources i, C.computed p = false →
      feed p ∈ inputs ∨ ∃ v, ∀ w, E w → X w (feed p) = v)
    (hc : C.computedGates.length ≤ b.cLoc) (hk : inputs.length ≤ b.kLoc)
    (gc : C.computedGates.length ≤ b.cTot) (gk : inputs.length ≤ b.kTot) :
    CommOn X b E (trace C feed X) := by
  let fixed p := ∃ v, ∀ w, E w → X w (feed p) = v
  let layout p := if h : fixed p then lit h.choose else feed p
  let D : CircuitDescription BitOp :=
    {size := C.size + C.size
     gate := Fin.addCases (motive := fun i => Gate BitOp i.val) C.gate (fun _ => .input)
     outputCount := 0
     output := Fin.elim0}
  let source : D.Gate → I := Fin.addCases layout feed
  let copy (p : C.Gate) : D.Gate := p.castAdd C.size
  let raw (p : C.Gate) : D.Gate := p.natAdd C.size
  let read (p) := if C.computed p then copy p else raw p
  have op (p) : D.computed (copy p) = C.computed p := by
    cases e : C.gate p <;> simp [computed,copy,D,e]
  have no (p) : D.computed (raw p) = false := by simp [computed,D,raw]
  have old (i) (hi : i ∈ D.computedGates) : ∃ p ∈ C.computedGates, i = copy p := by
    change Fin (C.size + C.size) at i
    induction i using Fin.addCases with
    | left p =>
      have h : D.computed (copy p) = true := (List.mem_filter.mp hi).2
      exact ⟨p,List.mem_filter.mpr ⟨List.mem_finRange _,(op p).symm.trans h⟩,rfl⟩
    | right p =>
      have h : D.computed (raw p) = true := (List.mem_filter.mp hi).2
      rw [no] at h; contradiction
  have size : D.computedGates.length ≤ C.computedGates.length := by
    have nd : D.computedGates.Nodup := (List.nodup_finRange _).filter _
    have sub : D.computedGates ⊆ C.computedGates.map copy := by
      intro i hi
      obtain ⟨p,hp,rfl⟩ := old _ hi
      exact List.mem_map_of_mem hp
    simpa using nd.length_le_of_subset sub
  have cheap := Low.whole D X source inputs (by
    intro i hi u hu input
    obtain ⟨j,hj,rfl⟩ := old _ hi
    have original : ∃ p ∈ C.sources j, u = copy p := by
      cases e : C.gate j with
      | input => simp [sources,D,copy,e] at hu
      | apply op args =>
        simp only [sources,D,copy,Fin.addCases_left,e,List.mem_ofFn] at hu
        obtain ⟨t,rfl⟩ := hu
        rw [sources,e]
        exact ⟨_,List.mem_ofFn.mpr ⟨t,rfl⟩,rfl⟩
    obtain ⟨p,hp,rfl⟩ := original
    rw [op] at input
    rw [show source (copy p) = layout p from by simp [source,copy]]
    by_cases h : fixed p
    · right
      rw [show layout p = lit h.choose from dite_eq_left h]
      exact fun w z => (literal w _).trans (literal z _).symm
    · exact .inl (by rw [show layout p = feed p from dite_eq_right h]
                     exact (cover _ hj _ hp input).resolve_right h))
    size hc (Nat.le_refl _) hk
  refine ⟨_,⟨_,_,gc,gk,cheap.select read⟩,?_⟩
  intro w hw
  have layout_eq (p) : X w (layout p) = X w (feed p) := by
    unfold layout
    split
    · rename_i h
      exact (literal w _).trans (h.choose_spec w hw).symm
    · rfl
  have same (p : C.Gate) : trace D source X w (copy p) = trace C feed X w p := by
    induction p using (measure (fun p : C.Gate => p.val)).wf.induction with
    | h i ih =>
      unfold trace
      rw [evaluate,evaluate]
      cases e : C.gate i with
      | input => simp [D,copy,e,source,layout_eq]
      | apply op args =>
        simp only [D,copy,Fin.addCases_left,e]
        apply congrArg (BitOp.eval op)
        funext j
        exact ih ((args j).castLE (Nat.le_of_lt i.isLt)) (args j).isLt
  funext p
  change trace D source X w (read p) = _
  unfold read
  cases e : C.computed p with
  | true => exact same p
  | false =>
    simp only [Bool.false_eq_true,ite_false,trace]
    rw [D.evaluate_input _ _ _ (no p),C.evaluate_input _ _ _ e]
    simp only [Function.comp_apply,source,raw,Fin.addCases_right]

end Verity.Transfer
