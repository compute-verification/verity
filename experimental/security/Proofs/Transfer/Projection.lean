module

public import security.Proofs.Transfer.Links

/-! Predict a fixed list of private wires. Supply the inputs and checked
answers, and retain only gates that can matter to those predictions. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Transfer.Parents
open Verity Program Classical
variable {A W I J D B : Type} {C : CircuitDescription BitOp}
  {c k g K s q : Nat}

/-- An arbitrary circuit after deleting the gates outside a backwards
closed set, stopping at the supplied values. The comparator does not
receive a bit indicating success. -/
theorem project [Nonempty B] (X : A → I → Bool) (feed : C.Gate → I)
    {data : A → D → Bool} {bank : A → B → Bool} (low : Low c k data bank g K)
    (hc : 1 ≤ c) (hk : 2 ≤ k) (E : A → Prop) (read : Fin q → C.Gate)
    (base : C.Gate → Prop)
    (give : ∀ p, base p → ∃ b, ∀ x, E x → bank x b = trace C feed X x p)
    (live : List C.Gate) (want : ∀ i, base (read i) ∨ read i ∈ live)
    (closed : ∀ p, p ∈ live → ¬base p → ∀ u ∈ C.sources p, base u ∨ u ∈ live)
    (raw : ∀ p, C.computed p = false → base p) :
    ∃ Y, Low c k data Y (g+live.length) (K+2*live.length) ∧
      ∀ x, E x → Y x = trace C feed X x ∘ read := by
  let keep (p : C.Gate) := p ∈ live ∧ ¬base p
  let R : CircuitDescription BitOp :=
    { size := C.size
      gate := fun p => if keep p then C.gate p else .input
      outputCount := 0
      output := Fin.elim0 }
  let source (p : C.Gate) := if h : base p then (give p h).choose else Classical.ofNonempty
  have sz : R.computedGates.length ≤ live.length := by
    have nd : R.computedGates.Nodup := (List.nodup_finRange _).filter _
    apply nd.length_le_of_subset
    intro p hp
    change C.Gate at p
    by_cases yes : keep p
    · exact yes.1
    · have high : R.computed p = true := (List.mem_filter.mp hp).2
      simp [CircuitDescription.computed,R,yes] at high
  let Y := fun x => R.evaluate BitOp.eval (bank x ∘ source) ∘ read
  have run : bank ⟶[BitOp.eval,fun _ => True,live.length] Y :=
    ⟨R,sz,source,read,fun _ _ => rfl⟩
  refine ⟨Y, low.seq (Low.of_gates hc hk run),?_⟩
  intro x hx
  have same (p : C.Gate) (inSet : base p ∨ p ∈ live) :
      R.evaluate BitOp.eval (bank x ∘ source) p = trace C feed X x p := by
    induction p using (measure (fun i : C.Gate => i.val)).wf.induction with
    | h p ih =>
      by_cases done : base p
      · have off : ¬ keep p := fun h => h.2 done
        have nc : R.computed p = false := by simp [CircuitDescription.computed,R,off]
        rw [R.evaluate_input _ _ p nc]
        simp only [Function.comp_apply,source,dite_eq_left done]
        exact (give p done).choose_spec x hx
      have active : keep p := ⟨inSet.resolve_left done,done⟩
      have h := R.evaluate_correct BitOp.eval (bank x ∘ source) p
      have f := C.evaluate_correct BitOp.eval (X x ∘ feed) p
      cases e : C.gate p with
      | input => exact False.elim (done (raw p (by simp [CircuitDescription.computed,e])))
      | apply op src =>
        have gate : R.gate p = .apply op src := by simp [R,active,e]
        simp only [CircuitDescription.correctAt,gate] at h
        simp only [CircuitDescription.correctAt,e] at f
        refine h.trans (Eq.trans ?_ f.symm)
        apply congrArg (BitOp.eval op)
        funext i
        apply ih _ (src i).isLt
        apply closed _ active.1 done
        simp only [CircuitDescription.sources,e,List.mem_ofFn]
        exact ⟨i,rfl⟩
  exact funext fun i => same _ (want i)

theorem source_count (gs : List C.Gate) : (gs.flatMap C.sources).length ≤ 2*gs.length := by
  induction gs with
  | nil => simp
  | cons i is ih =>
    have two : (C.sources i).length ≤ 2 := by
      unfold CircuitDescription.sources
      cases C.gate i with
      | input => simp
      | apply op _ => cases op; simp
    rw [List.flatMap_cons,List.length_append,List.length_cons]
    omega

namespace Allocation
variable {X : W → I → Bool} {T : W → J → Bool} {E : W → Prop} {pulse : J → W → Prop}
  {feed : C.Gate → I} {pin : J → C.Gate}
  (a : Allocation X T E C feed pin pulse)

theorem extra_count (js : List J) (nd : js.Nodup)
    (cap : C.computedGates.length ≤ 2*js.length+s) :
    (C.computedGates.filter (fun u => decide (a.Spare u))).length ≤ s := by
  let extras := C.computedGates.filter (fun u => decide (a.Spare u))
  let paid := js.map pin ++ js.map a.parent
  have distinct : paid.Nodup := by
    refine List.nodup_append.mpr ⟨List.pairwise_map.mpr (nd.imp (fun ne e => ne (a.distinct e))),
      List.pairwise_map.mpr (nd.imp (fun ne e => ne (a.unique e))),?_⟩
    intro p hp u hu eq
    obtain ⟨i,_,rfl⟩ := List.mem_map.mp hp
    obtain ⟨j,_,rfl⟩ := List.mem_map.mp hu
    exact a.separate i j eq
  have disjoint : (extras ++ paid).Nodup := by
    refine List.nodup_append.mpr ⟨((List.nodup_finRange _).filter _).filter _, distinct,?_⟩
    intro p hp u hu eq
    subst u
    have sp : a.Spare p := of_decide_eq_true (List.mem_filter.mp hp).2
    rcases List.mem_append.mp hu with h|h
    · obtain ⟨i,_,h⟩ := List.mem_map.mp h
      exact sp.2.1 i h.symm
    · obtain ⟨i,_,h⟩ := List.mem_map.mp h
      exact sp.2.2 i h.symm
  have sz : (extras ++ paid).length ≤ C.computedGates.length := by
    apply disjoint.length_le_of_subset
    intro p hp
    rcases List.mem_append.mp hp with h|h
    · exact (List.mem_filter.mp h).1
    refine List.mem_filter.mpr ⟨List.mem_finRange _,?_⟩
    rcases List.mem_append.mp h with h|h
    · obtain ⟨i,_,rfl⟩ := List.mem_map.mp h
      exact a.outputs i
    · obtain ⟨i,_,rfl⟩ := List.mem_map.mp h
      exact a.parents i
  simp only [paid,List.length_append,List.length_map] at sz
  change extras.length ≤ s
  omega

/-- Only this set of parent positions can affect the chosen private outputs
once all public answers have been supplied. The choices depend on the
circuit and the probe set. They are shared by every comparison input. -/
def Needed (a : Allocation X T E C feed pin pulse) (read : Fin q → C.Gate) (j : J) :=
  (∃ i, read i = a.parent j) ∨ (∃ p, a.Spare p ∧ a.parent j ∈ C.sources p) ∨
  ∃ i, a.parent j ∈ C.sources (a.parent i)

theorem frontier (a : Allocation X T E C feed pin pulse) (tests : Probes X T E pulse)
    (ok : ∀ w, E w → trace C feed X w ∘ pin = T w)
    (js : List J) (nd : js.Nodup) (all : ∀ j, j ∈ js)
    (cap : C.computedGates.length ≤ 2*js.length+s) (read : Fin q → C.Gate) :
    ∃ front : List J, front.Nodup ∧ front.length ≤ 3*s+q ∧
      ∀ j, a.Needed read j → j ∈ front := by
  obtain ⟨take,covers⟩ := a.cover_links tests ok
  let extras := C.computedGates.filter (fun u => decide (a.Spare u))
  have mem (p : C.Gate) (h : a.Spare p) : p ∈ extras :=
    List.mem_filter.mpr ⟨List.mem_filter.mpr ⟨List.mem_finRange _,h.1⟩,decide_eq_true h⟩
  let slots := extras.flatMap C.sources ++ extras.map take ++ List.ofFn read
  have bound : slots.length ≤ 3*s+q := by
    have count : extras.length ≤ s := a.extra_count js nd cap
    have src := source_count (C := C) extras
    simp only [slots,List.length_append,List.length_map,List.length_ofFn]
    omega
  let front := js.filter fun j => decide (a.parent j ∈ slots)
  have uniq : front.Nodup := nd.filter _
  have distinct : (front.map a.parent).Nodup :=
    List.pairwise_map.mpr (uniq.imp (fun ne e => ne (a.unique e)))
  have sub : front.map a.parent ⊆ slots := by
    intro p hp
    obtain ⟨i,hi,rfl⟩ := List.mem_map.mp hp
    exact of_decide_eq_true (List.mem_filter.mp hi).2
  have sz := distinct.length_le_of_subset sub
  rw [List.length_map] at sz
  refine ⟨front,uniq,Nat.le_trans sz bound,?_⟩
  intro j h
  apply List.mem_filter.mpr
  refine ⟨all j,decide_eq_true ?_⟩
  simp only [slots,List.mem_append,List.mem_flatMap,List.mem_map,List.mem_ofFn]
  rcases h with h|⟨p,sp,src⟩|⟨i,edge⟩
  · exact .inr h
  · exact .inl (.inl ⟨_,mem _ sp,src⟩)
  obtain ⟨g,hg,t⟩ := covers i j edge
  exact .inl (.inr ⟨g,mem _ hg,t⟩)

/-- Besides the spare gates, keep only needed parents whose values are
not supplied. Any q output wires can be selected, even from inside the
computation producing the checked outputs. -/
theorem answer [Nonempty B] (a : Allocation X T E C feed pin pulse)
    (js : List J) (nd : js.Nodup) (cap : C.computedGates.length ≤ 2*js.length+s)
    (hc : 1 ≤ c) (hk : 2 ≤ k) (read : Fin q → C.Gate)
    (draw : A → W) (good : A → Prop) {data : A → D → Bool} {bank : A → B → Bool}
    (low : Low c k data bank g K) (retain : List J)
    (give : ∀ p, C.computed p = false ∨ (∃ i, p = pin i) ∨
        (∃ j, p = a.parent j ∧ a.Needed read j ∧ j ∉ retain) →
      ∃ b, ∀ x, good x → bank x b = trace C feed X (draw x) p) :
    ∃ Y r, r ≤ s+retain.length ∧ Low c k data Y (g+r) (K+2*r) ∧
      ∀ x, good x → Y x = trace C feed X (draw x) ∘ read := by
  let extras := C.computedGates.filter (fun u => decide (a.Spare u))
  have mem (p : C.Gate) (h : a.Spare p) : p ∈ extras :=
    List.mem_filter.mpr ⟨List.mem_filter.mpr ⟨List.mem_finRange _,h.1⟩,decide_eq_true h⟩
  let live := extras ++ retain.map a.parent
  have bound : live.length ≤ s+retain.length := by
    simpa [live] using Nat.add_le_add_left (a.extra_count js nd cap) retain.length
  let base (p : C.Gate) := C.computed p = false ∨ (∃ i, p = pin i) ∨
        (∃ j, p = a.parent j ∧ a.Needed read j ∧ j ∉ retain)
  have split (p) (no : ¬ base p) : a.Spare p ∨ ∃ i, p = a.parent i := by
    apply or_iff_not_imp_right.mpr
    intro h
    have yes : C.computed p = true := by
      cases e : C.computed p with
      | false => exact False.elim (no (.inl e))
      | true => rfl
    exact ⟨yes,fun i e => no (.inr (.inl ⟨i,e⟩)),fun i e => h ⟨i,e⟩⟩
  have haveInput (p) (needed : ∀ j, p = a.parent j → a.Needed read j) : base p ∨ p ∈ live := by
    apply or_iff_not_imp_left.mpr
    intro no
    rcases split p no with sp|⟨j,rfl⟩
    · exact List.mem_append.mpr (.inl (mem _ sp))
    have hj : j ∈ retain := by
      apply byContradiction
      intro gone
      exact no (.inr (.inr ⟨j,rfl,needed j rfl,gone⟩))
    exact List.mem_append.mpr (.inr (List.mem_map_of_mem hj))
  have closed (p) (_ : p ∈ live) (no : ¬base p) (u) (src : u ∈ C.sources p) :
      base u ∨ u ∈ live := by
    apply haveInput
    rintro j rfl
    rcases split p no with sp|⟨i,rfl⟩
    · exact .inr (.inl ⟨_,sp,src⟩)
    · exact .inr (.inr ⟨i,src⟩)
  obtain ⟨Y,work,same⟩ := project (C := C) (X ∘ draw) feed low hc hk good read base give
    live (fun i => haveInput _ (fun _ eq => .inl ⟨i,eq⟩)) closed (fun _ h => .inl h)
  exact ⟨Y,live.length,bound,work,same⟩

/-- Deterministic version. One comparator supplies all private answers
on matches using the incoming values and the checked outputs. -/
theorem private_output (a : Allocation X T E C feed pin pulse) (tests : Probes X T E pulse)
    (ok : ∀ w, E w → trace C feed X w ∘ pin = T w)
    (js : List J) (nd : js.Nodup) (all : ∀ j, j ∈ js)
    (cap : C.computedGates.length ≤ 2*js.length+s)
    (hc : 1 ≤ c) (hk : 2 ≤ k) (read : Fin q → C.Gate)
    (draw : A → W) (good : A → Prop) {data : A → D → Bool} [Nonempty I]
    (low : Low c k data (fun x => Sum.elim (X (draw x)) (T (draw x))) g K)
    (matched : ∀ x, good x → trace C feed X (draw x) ∘ pin = T (draw x)) :
    ∃ Y r, r ≤ 4*s+q ∧ Low c k data Y (g+r) (K+2*r) ∧
      ∀ x, good x → Y x = trace C feed X (draw x) ∘ read := by
  obtain ⟨front,_,bound,cov⟩ := a.frontier tests ok js nd all cap read
  obtain ⟨Y,r,sz,work,same⟩ := a.answer js nd cap hc hk read draw good low front
    (fun p h => by
      rcases h with raw|⟨i,rfl⟩|⟨i,_,live,gone⟩
      · exact ⟨.inl (feed p),fun x _ => (C.evaluate_input BitOp.eval (X (draw x) ∘ feed) p raw).symm⟩
      · exact ⟨.inr i,fun x hx => (congrFun (matched x hx) i).symm⟩
      · exact False.elim (gone (cov i live)))
  exact ⟨Y,r,by omega,work,same⟩

end Allocation
end Verity.Transfer.Parents
