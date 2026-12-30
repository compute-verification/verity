module

public import security.Proofs.Transfer.Layer

/-! Tests of a report grouped by cell. Distinct values need distinct
    computed sources. Simultaneous zeros between cells rule out wires
    running directly between those sources in different cells. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Transfer
open Verity Program Classical InputComplexity

variable {W I J R A D : Type} {X : W → I → Bool} {C : CircuitDescription BitOp}
  {feed : C.Gate → I} {ws : List W} {xs : List A} {task : W → A} {data : A → D → Bool}
  {q g K s : Nat} {b : Cost}

theorem groups_of_outputs [Nonempty I] (js : List J) (nd : js.Nodup)
    (rs : List R) (uniq : rs.Nodup) (all : ∀ r, r ∈ rs) (pos : 0 < rs.length)
    (pin : J × R → C.Gate)
    (different : ∀ i ∈ js, ∀ j ∈ js, ∀ a b, (∀ w, trace C feed X w (pin (i,a)) =
      trace C feed X w (pin (j,b))) → (i,a) = (j,b))
    (fresh : ∀ i ∈ js, ∀ a k, ¬∀ w, trace C feed X w (pin (i,a)) = X w k)
    (zeros : ∀ i ∈ js, ∀ j ∈ js, i ≠ j → ∀ a b, ∃ w,
      trace C feed X w (pin (i,a)) = false ∧ trace C feed X w (pin (j,b)) = false) :
    js.length * rs.length ≤ C.computedGates.length ∧
    (C.computedGates.length ≤ js.length * rs.length+s →
      InformationalSimplicity ws task xs data ⟨b.cLoc,b.kLoc,g,K⟩ (fun _ => True) X →
      1 ≤ b.cLoc → 2 ≤ b.kLoc →
      g+(s+rs.length*(2*s+q)) ≤ b.cTot → K+2*(s+rs.length*(2*s+q)) ≤ b.kTot →
      ∀ read : Fin q → C.Gate,
      InformationalSimplicity ws task xs data b (fun _ => True)
        (fun w => trace C feed X w ∘ read)) := by
  let layer := (pairs js rs).map pin
  have inj (i j : J × R) (hi : i.1 ∈ js) (hj : j.1 ∈ js) (eq : pin i = pin j) : i = j :=
    different i.1 hi j.1 hj i.2 j.2 (fun _ => congrArg _ eq)
  have named (p) (hp : p ∈ layer) : ∃ i ∈ js, ∃ r, pin (i,r) = p := by
    obtain ⟨⟨i,r⟩,mem,eq⟩ := List.mem_map.mp hp
    exact ⟨i,(pairs_mem.mp mem).1,r,eq⟩
  have clean : layer.Nodup := List.pairwise_map.mpr
    ((pairs_unique nd uniq).imp_of_mem (fun hi hj ne eq =>
      ne (inj _ _ (pairs_mem.mp hi).1 (pairs_mem.mp hj).1 eq)))
  have gates (p) (hp : p ∈ layer) : C.computed p = true := by
    obtain ⟨i,mem,a,rfl⟩ := named _ hp
    apply Bool.eq_true_of_ne_false
    intro raw
    exact fresh _ mem a (feed (pin (i,a))) (fun w => C.evaluate_input _ _ _ raw)
  have len : layer.length = js.length * rs.length := by simp [layer]
  rw [← len]
  refine ⟨clean.length_le_of_subset (fun p hp =>
    List.mem_filter.mpr ⟨List.mem_finRange _,gates p hp⟩),?_⟩
  let cell i := rs.map fun a => pin (i,a)
  let group (p : C.Gate) := if h : p ∈ layer then cell (named _ h).choose else [p]
  have self (p) : p ∈ group p := by
    by_cases hp : p ∈ layer
    · obtain ⟨r,yes⟩ := (named p hp).choose_spec.2
      rw [show group p = cell (named _ hp).choose by simp [group,hp]]
      exact List.mem_map.mpr ⟨r,all _,yes⟩
    simp [group,hp]
  have size (p) : (group p).length ≤ rs.length := by
    unfold group
    split <;> simp [cell]
    exact pos
  intro cap inputs hc hk work bits read
  apply group_transfer (C := C) (feed := feed) layer clean gates group self size _
    cap inputs hc hk work bits read
  intro r p reach hp u edge hu
  by_cases hr : r ∈ layer
  · simp only [group,dite_eq_left hr] at reach ⊢
    obtain ⟨a,_,rfl⟩ := List.mem_map.mp reach
    obtain ⟨j,mem,b,rfl⟩ := named _ hu
    by_cases eq : (named r hr).choose = j
    · subst j
      exact List.mem_map_of_mem (all _)
    obtain ⟨w,hp,hu⟩ := zeros _ (named r hr).choose_spec.1 j mem eq a b
    exact False.elim (nand_separation hp hu edge)
  simp [group,hr] at reach
  exact False.elim (hr (reach ▸ hp))

end Verity.Transfer
