module

public import security.Proofs.Communication
public import security.Proofs.Examples.Transfer.Honest

/-! Build one Core block from a numbered list of NAND equations. Raw
input ports that are merely passed through cost no block imports. -/

@[expose] public section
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

theorem Low.relax {I W O : Type} {c k g K a b : Nat} {X : W → I → Bool} {Y : W → O → Bool}
    (l : Low c k X Y g K) (hc : c ≤ a) (hk : k ≤ b) : Low a b X Y g K := by
  induction l with
  | circuit C bs work feed blocks read ok =>
    refine .circuit C bs work feed ⟨blocks.1,blocks.2.1,?_⟩ read ok
    intro i hi
    obtain ⟨x,y,z⟩ := blocks.2.2 i hi
    exact ⟨Nat.le_trans x hc,Nat.le_trans y hk,z⟩
  | seq _ _ first last => exact .seq first last

/-- Run groups of gates over common inputs and retain their named
    outputs. The groups can have different sizes and import costs. -/
theorem Low.collect {W I J O : Type} [Listed I] [Nonempty I] {c k : Nat}
    (X : W → I → Bool) (T : W → O → Bool) (js : List J)
    (N : J → Type) (out : ∀ j, N j → O) (work bits : J → Nat)
    (all : ∀ o, ∃ j ∈ js, ∃ i, out j i = o) (hc : 1 ≤ c) (hk : 2 ≤ k)
    (step : ∀ j ∈ js, ∀ U : W → I ⊕ O → Bool, (∀ w i, U w (.inl i) = X w i) →
      Low c k U (Complexity.joint U (fun w => T w ∘ out j)) (work j) (bits j)) :
    Low c k X (Complexity.joint X T) (js.map work).sum (js.map bits).sum := by
  let has (l : List J) (o : O) := ∃ j ∈ l, ∃ i, out j i = o
  let Y (l : List J) (w : W) := Complexity.joint X
    (fun w o => if has l o then T w o else X w Classical.ofNonempty) w
  have run (l : List J) (part : l ⊆ js) :
      Low c k X (Y l) (l.map work).sum (l.map bits).sum := by
    induction l with
    | nil =>
      let pick : I ⊕ O → Fin 0 ⊕ I :=
        Sum.elim Sum.inr (fun _ => .inr Classical.ofNonempty)
      have pass := FullHash.select (make (n := 0) Fin.elim0 Fin.elim0 X Listed.items Listed.all) pick
      have eq : (fun w => layer Fin.elim0 Fin.elim0 X w ∘ pick) = Y [] := by
        funext w i
        cases i <;> simp [Y,has,layer,pick,Complexity.joint]
      rw [eq] at pass
      simpa using Low.of_gates hc hk pass
    | cons j l ih =>
      let pick : I ⊕ O → (I ⊕ O) ⊕ N j := Sum.elim
        (fun p => .inl (.inl p))
        (fun o => if h : ∃ i, out j i = o then .inr h.choose else .inl (.inr o))
      have h := ih (fun _ hm => part (List.mem_cons_of_mem _ hm))
      have done := (h.seq (step j (part (by simp)) (Y l) (fun _ _ => rfl))).select pick
      have eq : (fun w => Complexity.joint (Y l) (fun w => T w ∘ out j) w ∘ pick) =
          Y (j::l) := by
        funext w i
        rcases i with i | o
        · rfl
        have split : has (j::l) o ↔ (∃ i, out j i = o) ∨ has l o := by simp [has]
        by_cases hit : ∃ i, out j i = o
        · simp [Y,Complexity.joint,pick,hit.choose_spec,split,hit]
        simp [Y,Complexity.joint,pick,split,hit]
      rw [eq] at done
      simpa only [List.map_cons,List.sum_cons,Nat.add_comm] using done
  have eq : Y js = Complexity.joint X T := by
    funext w i
    cases i <;> simp [Y,Complexity.joint,has,all]
  rw [← eq]
  exact run _ (fun _ h => h)

end Verity.Transfer
