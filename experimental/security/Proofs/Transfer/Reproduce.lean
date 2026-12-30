module

public import security.Proofs.Transfer.Parents

/-! A value can be read any number of times in the trace. A gate outside
the supplied values is retained once, with at most two imports. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Transfer.Parents
open Verity Program Classical

variable {W I J D : Type} {X : W → I → Bool} {T : W → J → Bool} {E : W → Prop}
  {C : CircuitDescription BitOp} {feed : C.Gate → I} {pin : J → C.Gate}
  {c k g K r : Nat}

def both (X : W → I → Bool) (T : W → J → Bool) (w : W) :=
  Sum.elim (X w) (Sum.elim (T w) (fun j => !T w j))

private theorem mem {p : C.Gate} (h : C.computed p = true) : p ∈ C.computedGates :=
  List.mem_filter.mpr ⟨List.mem_finRange _,h⟩

namespace Allocation
section
variable {pulse : J → W → Prop} (a : Allocation X T E C feed pin pulse)
include a

theorem count (js : List J) (nd : js.Nodup) :
    2*js.length ≤ C.computedGates.length ∧
    (C.computedGates.length ≤ 2*js.length →
      ∀ p, C.computed p = true → (∃ j, p = pin j) ∨ (∃ j, p = a.parent j)) := by
  let l := js.map pin ++ js.map a.parent
  have unique : l.Nodup := by
    refine List.nodup_append.mpr ⟨List.pairwise_map.mpr (nd.imp (fun ne e => ne (a.distinct e))),
      List.pairwise_map.mpr (nd.imp (fun ne e => ne (a.unique e))),?_⟩
    intro p hp q hq eq
    obtain ⟨i,_,rfl⟩ := List.mem_map.mp hp
    obtain ⟨j,_,rfl⟩ := List.mem_map.mp hq
    exact a.separate i j eq
  have sub : l ⊆ C.computedGates := by
    intro p hp
    rcases List.mem_append.mp hp with h|h
    · obtain ⟨i,_,rfl⟩ := List.mem_map.mp h
      exact mem (a.outputs _)
    · obtain ⟨i,_,rfl⟩ := List.mem_map.mp h
      exact mem (a.parents _)
  have sz : l.length = 2*js.length := by simp [l,Nat.two_mul]
  refine ⟨sz ▸ unique.length_le_of_subset sub,?_⟩
  intro cap p hp
  have inside : p ∈ l := by
    apply byContradiction
    intro no
    have nd' := List.nodup_cons.mpr ⟨no,unique⟩
    have h := nd'.length_le_of_subset (l₂ := C.computedGates) (by
      intro i hi
      rcases List.mem_cons.mp hi with rfl|u
      · exact mem hp
      · exact sub u)
    rw [List.length_cons,sz] at h
    omega
  rcases List.mem_append.mp inside with h|h
  · obtain ⟨i,_,rfl⟩ := List.mem_map.mp h
    exact .inl ⟨i,rfl⟩
  · obtain ⟨i,_,rfl⟩ := List.mem_map.mp h
    exact .inr ⟨i,rfl⟩

end

variable (a : Allocation X T E C feed pin)
include a

theorem hidden (js : List J) (nd : js.Nodup) (cap : C.computedGates.length ≤ 2*js.length)
    (i : J) (w : W) (hw : E w) :
    trace C feed X w (a.parent i) = !T w i := by
  rw [a.equation i w hw]
  rcases a.extra i with h|h|⟨live,f,g⟩
  · simp [h]
  · simp [h w hw trivial]
  · rcases (a.count js nd).2 cap _ live with ⟨j,h⟩|⟨j,h⟩
    · exact False.elim (f j h)
    · exact False.elim (g j h)

theorem reproduce (js : List J) (nd : js.Nodup)
    (cap : C.computedGates.length ≤ 2*js.length)
    (ok : ∀ w, E w → trace C feed X w ∘ pin = T w)
    {A : Type} {data : A → D → Bool} (draw : A → W)
    (low : Low c k data (both X T ∘ draw) g K) :
    ∃ Y, Low c k data Y g K ∧ ∀ x, E (draw x) → Y x = trace C feed X (draw x) := by
  have get (p : C.Gate) : ∃ i, ∀ w, E w → both X T w i = trace C feed X w p := by
    cases hp : C.computed p with
    | false => exact ⟨.inl (feed p),fun w _ => (C.evaluate_input BitOp.eval (X w ∘ feed) p hp).symm⟩
    | true =>
      rcases (a.count js nd).2 cap p hp with ⟨j,rfl⟩|⟨j,rfl⟩
      · exact ⟨.inr (.inl j),fun w hw => (congrFun (ok w hw) j).symm⟩
      · exact ⟨.inr (.inr j),fun w hw => (a.hidden js nd cap j w hw).symm⟩
  exact ⟨_,low.select (fun p => (get p).choose),fun w hw =>
    funext fun p => (get p).choose_spec (draw w) hw⟩
end Allocation

/-- A general alternative to splitting off the forced computation. Supply
any jointly affordable collection of values. The remaining circuit never
receives the event bit. Choices of wires are fixed across the whole event. -/
theorem fill [Nonempty J] {bank : W → J → Bool} {data : W → D → Bool}
    (hc : 1 ≤ c) (hk : 2 ≤ k) (low : Low c k data bank g K)
    (keep : C.Gate → Bool) (size : (C.computedGates.filter keep).length ≤ r)
    (give : ∀ p, C.computed p = false ∨ keep p = false →
      ∃ i, ∀ w, E w → trace C feed X w p = bank w i) :
    ∃ Y, Low c k data Y (g+r) (K+2*r) ∧ ∀ w, E w → Y w = trace C feed X w := by
  obtain ⟨R,sz,f,o,eq⟩ := substitute C E bank (trace C feed X)
    (fun _ => C.evaluate_correct _ _) keep give id
  let Y := fun w => R.evaluate BitOp.eval (bank w ∘ f) ∘ o
  have run : bank ⟶[BitOp.eval,fun _ => True,r] Y :=
    ⟨R,Nat.le_trans sz size,f,o,fun _ _ => rfl⟩
  exact ⟨Y,low.seq (Low.of_gates hc hk run),eq⟩

end Verity.Transfer.Parents
