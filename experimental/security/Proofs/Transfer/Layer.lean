import security.Proofs.Transfer.Projection
import security.Proofs.Transfer.Simplicity

/-! A NAND and any of its inputs cannot both be zero. Thus a collection
of distinct computed wires with pairwise zero witnesses contains no direct
dependencies. To recover a private readout, keep just the members that
feed the remaining gates or the readout. The witnesses can all differ. -/
set_option autoImplicit false
namespace Verity.Transfer
open Verity Program InputComplexity Classical
variable {W I A D : Type} {C : CircuitDescription BitOp}
  {feed : C.Gate → I} {X : W → I → Bool} {L s q g K : Nat}

theorem nand_separation {p u : C.Gate} {w : W}
    (lo : trace C feed X w p = false) (also : trace C feed X w u = false) :
    u ∉ C.sources p := by
  intro edge
  cases e : C.gate p with
  | input => simp [CircuitDescription.sources,e] at edge
  | apply op src =>
    cases op
    simp only [CircuitDescription.sources,e,List.mem_ofFn] at edge
    obtain ⟨i,rfl⟩ := edge
    have h := C.evaluate_correct BitOp.eval (X w ∘ feed) p
    simp only [CircuitDescription.correctAt,e,BitOp.eval] at h
    unfold trace at lo also
    rw [h] at lo
    rcases (show i = 0 ∨ i = 1 by omega) with rfl|rfl <;> simp [also] at lo

theorem project_inputs [Nonempty I]
    {ws : List W} {xs : List A} {task : W → A} {data : A → D → Bool} {b : Cost}
    (inputs : InformationalSimplicity ws task xs data ⟨b.cLoc,b.kLoc,g,K⟩ (fun _ => True) X)
    (hc : 1 ≤ b.cLoc) (hk : 2 ≤ b.kLoc)
    (work : g+L ≤ b.cTot) (bits : K+2*L ≤ b.kTot)
    (read : Fin q → C.Gate) (live : List C.Gate) (bound : live.length ≤ L)
    (wanted : ∀ i, read i ∈ live)
    (closed : ∀ p, p ∈ live → ¬ C.computed p = false → ∀ u ∈ C.sources p,
      C.computed u = false ∨ u ∈ live) :
    InformationalSimplicity ws task xs data b (fun _ => True) (fun w => trace C feed X w ∘ read) := by
  apply inputs.map
  intro draw available
  obtain ⟨u,v,wu,kv,low⟩ := available.everywhere
  change u ≤ g at wu
  change v ≤ K at kv
  obtain ⟨answer,cost,eq⟩ := Parents.project (C := C) (X ∘ draw) feed low hc hk
    (fun _ => True) read (fun p => C.computed p = false) (fun p h =>
      ⟨feed p,fun x _ => (C.evaluate_input BitOp.eval (X (draw x) ∘ feed) p h).symm⟩)
    live (fun i => .inr (wanted i))
    closed (fun _ h => h)
  exact ⟨answer,⟨_,_,by omega,by omega,cost⟩,eq⟩

/-- The actual readout can be reproduced on every input, including runs
where the prover reports incorrect values. There is no need to supply
the checked vector to the comparison circuit. -/
theorem layer_transfer [Nonempty I]
    {ws : List W} {xs : List A} {task : W → A} {data : A → D → Bool} {b : Cost}
    (layer : List C.Gate) (nd : layer.Nodup)
    (gates : ∀ p ∈ layer, C.computed p = true)
    (zeros : ∀ p ∈ layer, ∀ u ∈ layer, ∃ w, trace C feed X w p = false ∧ trace C feed X w u = false)
    (room : C.computedGates.length ≤ layer.length+s)
    (inputs : InformationalSimplicity ws task xs data ⟨b.cLoc,b.kLoc,g,K⟩ (fun _ => True) X)
    (hc : 1 ≤ b.cLoc) (hk : 2 ≤ b.kLoc)
    (work : g+(3*s+q) ≤ b.cTot) (bits : K+2*(3*s+q) ≤ b.kTot)
    (read : Fin q → C.Gate) :
    InformationalSimplicity ws task xs data b (fun _ => True) (fun w => trace C feed X w ∘ read) := by
  let extra := C.computedGates.filter fun u => decide (u ∉ layer)
  have disjoint : (extra ++ layer).Nodup := by
    refine List.nodup_append.mpr ⟨((List.nodup_finRange _).filter _).filter _,nd,?_⟩
    intro p hp u hu eq
    exact (of_decide_eq_true (List.mem_filter.mp hp).2) (eq.symm ▸ hu)
  have sz : (extra ++ layer).length ≤ C.computedGates.length := by
    apply disjoint.length_le_of_subset
    intro p hp
    rcases List.mem_append.mp hp with h|h
    · exact (List.mem_filter.mp h).1
    exact List.mem_filter.mpr ⟨List.mem_finRange _,gates p h⟩
  let live := extra ++ extra.flatMap C.sources ++ List.ofFn read
  have bound : live.length ≤ 3*s+q := by
    have count := Parents.source_count (C := C) extra
    rw [List.length_append] at sz
    simp only [live,List.length_append,List.length_ofFn]
    omega
  let base (p : C.Gate) := C.computed p = false
  have outside (p) (no : ¬base p) (out : p ∉ layer) : p ∈ extra :=
    List.mem_filter.mpr ⟨List.mem_filter.mpr ⟨List.mem_finRange _,(by simpa [base] using no)⟩,
      decide_eq_true out⟩
  have closed (p) (_ : p ∈ live) (no : ¬base p) (u) (src : u ∈ C.sources p) :
      base u ∨ u ∈ live := by
    apply or_iff_not_imp_left.mpr
    intro computed
    apply List.mem_append.mpr
    left
    apply List.mem_append.mpr
    by_cases h : p ∈ layer
    · left
      apply outside _ computed
      intro hu
      obtain ⟨_,a,b⟩ := zeros p h u hu
      exact nand_separation a b src
    · exact .inr (List.mem_flatMap.mpr ⟨p,outside p no h,src⟩)
  exact project_inputs (C := C) (feed := feed) inputs hc hk work bits read live bound
    (fun i => List.mem_append.mpr (.inr (List.mem_ofFn.mpr ⟨i,rfl⟩))) closed

/-- Distinct reported functions with pairwise zeros identify an actual
    layer once each report is distinguished from every raw input. -/
theorem layer_of_outputs {J : Type} (js : List J) (nd : js.Nodup) (pin : J → C.Gate)
    (different : ∀ i ∈ js, ∀ j ∈ js, (∀ w, trace C feed X w (pin i) =
        trace C feed X w (pin j)) → i = j)
    (zeros : ∀ i ∈ js, ∀ j ∈ js, ∃ w, trace C feed X w (pin i) = false ∧
        trace C feed X w (pin j) = false)
    (raw : ∀ i ∈ js, ∀ a, ¬∀ w, trace C feed X w (pin i) = X w a) :
    (js.map pin).Nodup ∧ (∀ p ∈ js.map pin, C.computed p = true) ∧
      ∀ p ∈ js.map pin, ∀ u ∈ js.map pin, ∃ w,
        trace C feed X w p = false ∧ trace C feed X w u = false := by
  refine ⟨List.pairwise_map.mpr (List.Pairwise.imp_of_mem ?_ nd),?_,?_⟩
  · exact fun {i j} hi hj ne eq => ne (different i hi j hj fun _ => congrArg _ eq)
  · intro p hp
    obtain ⟨i,hi,rfl⟩ := List.mem_map.mp hp
    cases h : C.computed (pin i) with
    | true => rfl
    | false => exact False.elim (raw i hi (feed (pin i))
        (fun w => C.evaluate_input BitOp.eval (X w ∘ feed) _ h))
  intro p hp u hu
  obtain ⟨i,hi,rfl⟩ := List.mem_map.mp hp
  obtain ⟨j,hj,rfl⟩ := List.mem_map.mp hu
  exact zeros i hi j hj

end Verity.Transfer
