module

public import security.Proofs.Complexity

/-! A single layer of binary gates. Both the checked products and the
    read responses can keep any input wire alongside the new values. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Complexity
open CircuitDescription

theorem binaryLayer {Op : Nat → Type} (eval : ∀ {k}, Op k → Bits k → Bool)
    (op : Op 2) {W I : Type} {n : Nat} (a b : Fin n → I) (X : W → I → Bool)
    (ports : List I) (cover : ∀ i, i ∈ ports) :
    X ⟶[eval,fun _ => True,n] (fun w => Sum.elim
      (fun i => eval op (fun j => X w (if j = 0 then a i else b i))) (X w)) := by
  let loc (i : I) := (List.get_of_mem (cover i)).choose
  have atLoc (i : I) : ports.get (loc i) = i := (List.get_of_mem (cover i)).choose_spec
  let args (i : Fin n) (j : Fin 2) : Fin (ports.length + i.val) :=
    (loc (if j = 0 then a i else b i)).castAdd i.val
  let C : CircuitDescription Op :=
    { size := ports.length+n
      gate := Fin.addCases (motive := fun i => Gate Op i.val)
        (fun _ => .input) (fun i => .apply op (args i))
      outputCount := 0, output := Fin.elim0 }
  let feed : C.Gate → I := Fin.addCases ports.get a
  let read : Fin n ⊕ I → C.Gate := Sum.elim (Fin.natAdd ports.length) (fun j => (loc j).castAdd n)
  have prim (i : Fin ports.length) : C.computed (i.castAdd n) = false := by
    simp [C,CircuitDescription.computed]
  refine ⟨C,?_,feed,read,?_⟩
  · have sub : C.computedGates ⊆ (List.finRange n).map (Fin.natAdd ports.length) := by
      intro i
      change Fin (ports.length + n) at i
      induction i using Fin.addCases with
      | left i => intro h; have z := (List.mem_filter.mp h).2; rw [prim] at z; contradiction
      | right j => exact fun _ => List.mem_map_of_mem (List.mem_finRange j)
    have nd : C.computedGates.Nodup := (List.nodup_finRange _).filter _
    exact Nat.le_trans (nd.length_le_of_subset sub) (by simp)
  intro w _
  have raw (i : I) : C.evaluate eval (X w ∘ feed) ((loc i).castAdd n) = X w i := by
    rw [C.evaluate_input _ _ _ (prim _)]
    simp only [Function.comp_apply,feed,Fin.addCases_left,atLoc]
  funext j
  cases j with
  | inr j => exact raw j
  | inl i =>
    have h := C.evaluate_correct eval (X w ∘ feed) (i.natAdd ports.length)
    simp only [CircuitDescription.correctAt,C,Fin.addCases_right] at h
    change C.evaluate eval (X w ∘ feed) (i.natAdd ports.length) = _
    rw [h]
    change eval op (fun j => C.evaluate eval (X w ∘ feed)
      ((loc (if j = 0 then a i else b i)).castAdd n)) = _
    simp only [raw,Sum.elim_inl]

end Verity.Complexity
