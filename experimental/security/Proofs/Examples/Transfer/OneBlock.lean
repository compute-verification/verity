import security.Proofs.Communication
import security.Proofs.Examples.Transfer.Honest

/-! Build one Core block from a numbered list of NAND equations. Raw
input ports that are merely passed through cost no block imports. -/
set_option autoImplicit false
namespace Verity.Transfer
open Verity Program FullHash Classical

theorem oneBlock {I W O : Type} [Listed I] [Nonempty I] {n : Nat}
    (X : W → I → Bool) (Y : W → O → Bool) (ports : List I)
    (rank : O → Fin n) (inj : Function.Injective rank)
    (arg : O → Fin 2 → I ⊕ O)
    (earlier : ∀ i b, Sum.elim (fun j => j ∈ ports)
       (fun j => (rank j).val < (rank i).val) (arg i b))
    (step : ∀ w i, Y w i = !(Complexity.joint X Y w (arg i 0) &&
                              Complexity.joint X Y w (arg i 1))) :
    Low n ports.length X (Complexity.joint X Y) n ports.length := by
  let ps : List I := Listed.items
  let pos (p : I) := (List.get_of_mem (show p ∈ ps from Listed.all _)).choose
  let read : I ⊕ O → Fin (ps.length+n) :=
    Sum.elim (fun i => (pos i).castAdd n) (fun o => (rank o).natAdd ps.length)
  have lt (o b) : (read (arg o b)).val < ps.length+(rank o).val := by
    have hi := earlier o b
    cases h : arg o b with
    | inl i => exact Nat.lt_of_lt_of_le (pos i).isLt (Nat.le_add_right _ _)
    | inr i =>
      rw [h] at hi
      exact Nat.add_lt_add_left (show (rank i).val < (rank o).val from hi) _
  let sources o (b : Fin 2) : Fin (ps.length+(rank o).val) := ⟨_,lt o b⟩
  let gate (j : Fin n) : Gate BitOp (ps.length+j.val) :=
    if h : ∃ o, rank o = j then
      .apply .nand (fun b => ⟨(read (arg h.choose b)).val,Nat.lt_of_lt_of_eq (lt _ _) (congrArg (fun i => ps.length+i.val) h.choose_spec)⟩)
    else .input
  have gate_at (o : O) : gate (rank o) = .apply .nand (sources o) := by
    let h : ∃ v, rank v = rank o := ⟨o,rfl⟩
    dsimp only [gate]
    rw [dite_eq_left h]
    congr 1
    funext b
    apply Fin.ext
    exact congrArg (fun j => (read (arg j b)).val) (inj h.choose_spec)
  let C : CircuitDescription BitOp :=
    { size := ps.length+n
      gate := Fin.addCases (motive := fun i => Gate BitOp i.val) (fun _ => .input) gate
      outputCount := 0, output := Fin.elim0 }
  let feed : C.Gate → I := Fin.addCases ps.get (fun _ => Classical.ofNonempty)
  have named (i : C.Gate) (active : i ∈ C.computedGates) :
      ∃ o, i = read (.inr o) := by
    have high := (List.mem_filter.mp active).2
    change Fin (ps.length+n) at i
    induction i using Fin.addCases with
    | left i => simp [C,CircuitDescription.computed] at high
    | right i =>
      by_cases h : ∃ o, rank o = i
      · obtain ⟨o,rfl⟩ := h; exact ⟨o,rfl⟩
      · simp [C,CircuitDescription.computed,gate,h] at high
  have size : C.computedGates.length ≤ n := by
    have sub : C.computedGates ⊆ (List.finRange n).map (Fin.natAdd ps.length) := by
      intro i hi
      obtain ⟨o,rfl⟩ := named i hi
      exact List.mem_map_of_mem (List.mem_finRange _)
    have nd : C.computedGates.Nodup := (List.nodup_finRange _).filter _
    simpa using nd.length_le_of_subset sub
  have use (o) : read (.inr o) ∈ C.computedGates := by
    refine List.mem_filter.mpr ⟨List.mem_finRange _,?_⟩
    simp [C,CircuitDescription.computed,read,gate_at]
  let ins := ports.map (fun p => read (.inl p))
  refine Low.circuit C [(C.computedGates,ins)] size feed ?_ read ?_
  · refine ⟨by simp,by simp [ins],?_⟩
    intro b hb
    obtain rfl := List.mem_singleton.mp hb
    refine ⟨size,by simp [ins],?_⟩
    intro i hi j hj
    obtain ⟨o,rfl⟩ := named _ hi
    have src : C.sources (read (.inr o)) = List.ofFn (fun b => read (arg o b)) := by
      simp only [read,Sum.elim_inr,C,CircuitDescription.sources,Fin.addCases_right,gate_at]
      rfl
    rw [src] at hj
    obtain ⟨b,rfl⟩ := List.mem_ofFn.mp hj
    cases e : arg o b with
    | inl p =>
      have h := earlier o b
      rw [e] at h
      exact .inr (.inl (List.mem_map_of_mem (show p ∈ ports from h)))
    | inr p => exact .inl (use p)
  · intro w
    let tr := C.evaluate BitOp.eval (X w ∘ feed)
    have raw (i) : tr (read (.inl i)) = X w i := by
      unfold tr
      rw [C.evaluate_input _ _ _ (by simp [C,read,CircuitDescription.computed])]
      simp only [read,Sum.elim_inl,Function.comp_apply,feed,Fin.addCases_left,pos]
      exact congrArg (X w) (List.get_of_mem (show i ∈ ps from Listed.all _)).choose_spec
    have computed (o) : tr (read (.inr o)) = Y w o := by
      induction o using (measure (fun i => (rank i).val)).wf.induction with
      | h o ih =>
        have eq (b) : tr (read (arg o b)) = Complexity.joint X Y w (arg o b) := by
          cases e : arg o b with
          | inl p => exact raw p
          | inr p =>
            have h := earlier o b
            rw [e] at h
            exact ih p h
        have op := C.evaluate_correct BitOp.eval (X w ∘ feed) (read (.inr o))
        simp only [read,Sum.elim_inr,C,CircuitDescription.correctAt,Fin.addCases_right,gate_at,
          BitOp.eval] at op
        change tr (read (.inr o)) = !(tr (read (arg o 0)) && tr (read (arg o 1))) at op
        rw [op,eq,eq,step]
    funext i
    cases i with
    | inl i => exact raw i
    | inr i => exact computed i
end Verity.Transfer
