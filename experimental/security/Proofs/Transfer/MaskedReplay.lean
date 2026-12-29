import security.Proofs.Transfer.Reproduce

/-! The source assignment is chosen using a set of successful draws.
It then applies to every other draw with the same wiring. Fix an effective
mask and re-create the original challenge. The target bits are constants.
Only the supplied gate positions can depend on the mask, never on the task input. -/
set_option autoImplicit false
namespace Verity.Transfer.Parents
open Verity Program Classical
variable {W I J A D : Type} {X : W → I → Bool} {T : W → J → Bool} {E : W → Prop}
  {C : CircuitDescription BitOp} {feed : C.Gate → I} {pin : J → C.Gate}
  {c k g K r : Nat}

private theorem cut_size (C : CircuitDescription BitOp) (gone : List C.Gate)
    (uniq : gone.Nodup) (sub : gone ⊆ C.computedGates) :
    (C.computedGates.filter (fun p => decide (p ∉ gone))).length + gone.length ≤
      C.computedGates.length := by
  let live := C.computedGates.filter fun p => decide (p ∉ gone)
  have nd : C.computedGates.Nodup := (List.nodup_finRange _).filter _
  have full : (live ++ gone).Nodup := by
    refine List.nodup_append.mpr ⟨nd.filter _,uniq,?_⟩
    intro p hp q hq same
    exact (of_decide_eq_true (List.mem_filter.mp hp).2) (same.symm ▸ hq)
  rw [← List.length_append]
  apply full.length_le_of_subset
  intro i hi
  exact (List.mem_append.mp hi).elim (fun u => (List.mem_filter.mp u).1) (fun u => sub u)

/-- The parent is determined if the product vanishes, if the input
is doubled, or if the other input is high. The latter also follows
when any other product using that input vanishes. -/
theorem Allocation.masked (a : Allocation X T E C feed pin)
    (sample : A → W) {data : A → D → Bool}
    (hc : 1 ≤ c) (hk : 2 ≤ k)
    (seed : Low c k data (fun x => Sum.elim (X (sample x)) (id : Bool → Bool)) g K)
    (good : A → Prop) (target : J → Bool)
    (ok : ∀ x, good x → trace C feed X (sample x) ∘ pin = target)
    (js fixed : List J) (nd : js.Nodup) (uniq : fixed.Nodup)
    (known : ∀ i ∈ fixed, target i = false ∨ a.mate i = a.parent i ∨
      (∃ j, a.mate i = a.mate j ∧ target j = false) ∨
      (∀ x, good x → trace C feed X (sample x) (a.mate i) = true))
    (room : C.computedGates.length ≤ r + (js.length + fixed.length)) :
    ∃ Y, Low c k data Y (g+r) (K+2*r) ∧
      ∀ x, good x → Y x = trace C feed X (sample x) := by
  have eq i x (hx : good x) : target i =
      !(trace C feed X (sample x) (a.parent i) && trace C feed X (sample x) (a.mate i)) :=
    (congrFun (ok x hx) i).symm.trans (a.gate i _)
  have high (i) (lo : target i = false) x (hx : good x) :
      trace C feed X (sample x) (a.parent i) = true ∧
      trace C feed X (sample x) (a.mate i) = true := by
    simpa [lo] using eq i x hx
  have get i (hi : i ∈ fixed) x (hx : good x) : trace C feed X (sample x) (a.parent i) = !target i := by
    rcases known i hi with lo|same|⟨j,same,lo⟩|up
    · simp [lo,(high i lo x hx).1]
    · simp [eq i x hx,same]
    · rw [eq i x hx,same,(high j lo x hx).2]; simp
    · simp [eq i x hx,up x hx]
  let gone := js.map pin ++ fixed.map a.parent
  have distinct : gone.Nodup := by
    refine List.nodup_append.mpr
      ⟨List.pairwise_map.mpr (nd.imp (fun ne e => ne (a.distinct e))),
       List.pairwise_map.mpr (uniq.imp (fun ne e => ne (a.unique e))),?_⟩
    intro p hp q hq same
    obtain ⟨i,_,rfl⟩ := List.mem_map.mp hp
    obtain ⟨j,_,rfl⟩ := List.mem_map.mp hq
    exact a.separate i j same
  have sub : gone ⊆ C.computedGates := by
    intro p hp
    refine List.mem_filter.mpr ⟨List.mem_finRange _,?_⟩
    rcases List.mem_append.mp hp with h|h
    · obtain ⟨i,_,rfl⟩ := List.mem_map.mp h
      exact a.outputs i
    · obtain ⟨i,_,rfl⟩ := List.mem_map.mp h
      exact a.parents i
  have bound := cut_size C gone distinct sub
  rw [show gone.length = js.length + fixed.length by simp [gone]] at bound
  apply fill (C := C) (X := X ∘ sample) (feed := feed) (E := good)
    hc hk seed (fun p => decide (p ∉ gone)) (Nat.le_of_add_le_add_right (Nat.le_trans bound room))
  intro p hp
  rcases hp with raw|off
  · exact ⟨.inl (feed p),fun x _ => C.evaluate_input _ _ _ raw⟩
  · have used : p ∈ gone := by simpa using off
    rcases List.mem_append.mp used with h|h
    · obtain ⟨i,_,rfl⟩ := List.mem_map.mp h
      exact ⟨.inr (target i),fun x hx => congrFun (ok x hx) i⟩
    · obtain ⟨i,hi,rfl⟩ := List.mem_map.mp h
      exact ⟨.inr (!target i),get i hi⟩

end Verity.Transfer.Parents
