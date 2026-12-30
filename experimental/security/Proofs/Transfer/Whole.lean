module

public import security.Proofs.Complexity.Trace
public import security.Proofs.Transfer.Imports
public import security.Definitions.Transfer

/-! Merge primary wires that name the same input. This turns a bound on
    the number of distinct external inputs consumed by gates into a
    one-block communication bound in the existing model. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Transfer
open Verity Program CircuitDescription Classical

variable {A I : Type} {g K c k : Nat}

theorem Low.whole (C : CircuitDescription BitOp) (X : A → I → Bool)
    (feed : C.Gate → I) (inputs : List I)
    (covers : ∀ i ∈ C.computedGates, ∀ u ∈ C.sources i,
      C.computed u = false → feed u ∈ inputs ∨ ∀ x y, X x (feed u) = X y (feed u))
    (size : C.computedGates.length ≤ g) (hc : g ≤ c)
    (cost : inputs.length ≤ K) (hk : K ≤ k) :
    Low c k X (trace C feed X) g K := by
  let keep (i : C.Gate) (p : C.Gate) :=
    if C.computed i then p = i else C.computed p = false ∧ feed p = feed i
  have start (i) : keep i i := by unfold keep; split <;> simp_all
  let rep (i) := (earliest Fin.val (keep i) i (start i)).choose
  have best i : keep i (rep i) ∧ ∀ p : C.Gate, p.val < (rep i).val → ¬keep i p :=
    (earliest Fin.val (keep i) i (start i)).choose_spec
  have active i (h : C.computed i = true) : rep i = i := by
    simpa [keep,h] using (best i).1
  have input i (h : C.computed i = false) :
      C.computed (rep i) = false ∧ feed (rep i) = feed i := by
    simpa [keep,h] using (best i).1
  have before i : (rep i).val ≤ i.val :=
    Nat.le_of_not_lt (fun e => (best i).2 i e (start i))
  let R := Complexity.compact C C.computedGates rep before
  have ops (i : C.Gate) : R.computed i = C.computed i := by
    by_cases hi : i ∈ C.computedGates
    · cases e : C.gate i <;> simp [computed,R,Complexity.compact,hi,e]
    have h : C.computed i = false := by simpa [computedGates] using hi
    simp [computed,R,Complexity.compact,hi] at h ⊢
    exact h
  have eq : R.computedGates = C.computedGates :=
    List.filter_congr (fun i _ => ops i)
  let ins := (List.finRange C.size).filter (fun p =>
    decide (C.computed p = false ∧ feed p ∈ inputs ∧
      ∀ u : C.Gate, u.val < p.val → C.computed u = false → feed u ≠ feed p))
  have bounded : ins.length ≤ K := by
    have use p (hp : p ∈ ins) := of_decide_eq_true (List.mem_filter.mp hp).2
    have nd : (ins.map feed).Nodup := by
      apply List.pairwise_map.mpr
      refine (show ins.Nodup from (List.nodup_finRange _).filter _).imp_of_mem ?_
      intro p q hp hq ne same
      by_cases lt : p.val < q.val
      · exact (use q hq).2.2 p lt (use p hp).1 same
      have ne' : p.val ≠ q.val := fun h => ne (Fin.ext h)
      exact (use p hp).2.2 q (by omega) (use q hq).1 same.symm
    have sub : ins.map feed ⊆ inputs := by
      intro i hi
      obtain ⟨p,hp,rfl⟩ := List.mem_map.mp hi
      exact (use p hp).2.1
    simpa using Nat.le_trans (nd.length_le_of_subset sub) cost
  refine Low.circuit R [(C.computedGates,ins)] (eq.symm ▸ size) feed ?_ id ?_
  · refine ⟨?_,?_,?_⟩
    · change (C.computedGates ++ []).Perm R.computedGates
      rw [List.append_nil,eq]
    · change ins.length+0 ≤ K
      exact bounded
    intro b hb
    obtain rfl := List.mem_singleton.mp hb
    refine ⟨Nat.le_trans size hc,Nat.le_trans bounded hk,?_⟩
    intro i hi u hu
    change C.Gate at i u
    change i ∈ C.computedGates at hi
    change u ∈ R.sources i at hu
    have origin : ∃ p ∈ C.sources i, rep p = u := by
      cases e : C.gate i with
      | input => exact False.elim (by have v := (List.mem_filter.mp hi).2; simp [computed,e] at v)
      | apply op args =>
        simp only [R,sources,Complexity.compact,ite_true,hi,e] at hu
        change u ∈ List.ofFn (fun j => rep ((args j).castLE (Nat.le_of_lt i.isLt))) at hu
        obtain ⟨j,rfl⟩ := List.mem_ofFn.mp hu
        rw [sources,e]
        exact ⟨_,List.mem_ofFn.mpr ⟨j,rfl⟩,rfl⟩
    obtain ⟨p,hp,rfl⟩ := origin
    cases e : C.computed p with
    | true => exact .inl (List.mem_filter.mpr ⟨List.mem_finRange _,by rwa [active p e]⟩)
    | false =>
      obtain ⟨raw,same⟩ := input p e
      rcases covers _ hi p hp e with use|fixed
      · refine .inr (.inl (List.mem_filter.mpr ⟨List.mem_finRange _,
          decide_eq_true ⟨raw,same.symm ▸ use,?_⟩⟩))
        intro j lt h s
        exact (best p).2 j lt (by simp [keep,e,h,s,same])
      exact .inr (.inr ⟨(ops _).trans raw,fun x y => by rw [same]; exact fixed x y⟩)
  intro x
  have common (p : C.Gate) : trace C feed X x (rep p) = trace C feed X x p := by
    cases e : C.computed p with
    | true => rw [active p e]
    | false =>
      have h := input p e
      unfold trace
      rw [C.evaluate_input _ _ _ e,C.evaluate_input _ _ _ h.1]
      simp [h.2]
  change R.evaluate BitOp.eval (X x ∘ feed) = C.evaluate BitOp.eval (X x ∘ feed)
  apply evaluate_eq
  · intro i
    change C.Gate at i
    by_cases hi : i ∈ C.computedGates
    · have old := C.evaluate_correct BitOp.eval (X x ∘ feed) i
      cases e : C.gate i with
      | input => simp [R,correctAt,Complexity.compact,hi,e]
      | apply op args =>
        simp only [R,correctAt,Complexity.compact,hi,ite_true,e] at old ⊢
        apply old.trans
        apply congrArg (BitOp.eval op)
        funext j
        exact (common ((args j).castLE (Nat.le_of_lt i.isLt))).symm
    simp [R,correctAt,Complexity.compact,hi]
  exact fun i e => (C.evaluate_input _ _ _ ((ops i).symm.trans e)).symm

end Verity.Transfer
