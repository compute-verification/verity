module

public import security.Proofs.Transfer.Layer

/-! Recover actual private answers on all inputs, even when the
    declared answers are known to be correct only on a few probes.
    We pay to retain both gates of a pair when necessary. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Transfer.Parents
open Verity Program InputComplexity Classical
variable {W I A D J : Type} {C : CircuitDescription BitOp}
  {feed : C.Gate → I} {X : W → I → Bool} {T : W → J → Bool}
  {pin : J → C.Gate} {pulse : J → W → Prop} {E : W → Prop}
  {s q g K : Nat}

namespace Allocation
variable (a : Allocation X T E C feed pin pulse)

private theorem earlier {p u : C.Gate} (edge : u ∈ C.sources p) : u.val < p.val := by
  cases e : C.gate p with
  | input => simp [CircuitDescription.sources,e] at edge
  | apply op src =>
    simp only [CircuitDescription.sources,e,List.mem_ofFn] at edge
    obtain ⟨i,rfl⟩ := edge
    exact (src i).isLt

variable (ok : ∀ w, E w → trace C feed X w ∘ pin = T w)
include ok a

/-- If the parent of i reads pin j, a low parent forces j high.
    Ownership then gives j=i, which would make a cycle. -/
theorem no_feedback (i j : J) : pin j ∉ C.sources (a.parent i) := by
  intro edge
  have eq : j = i := (a.own i).2.2 j (fun w hw lo => by
    apply byContradiction
    intro no
    have zero := Bool.eq_false_iff.mpr no
    exact nand_separation lo ((congrFun (ok w hw) j).trans zero) edge)
  subst j
  exact Nat.lt_irrefl _ (Nat.lt_trans (a.precedes i) (earlier edge))

/-- The only allocated parent that can feed pin i is its own. -/
theorem only_own (i j : J) (edge : a.parent j ∈ C.sources (pin i)) : i = j := by
  apply (a.own j).2.2
  intro w hw lo
  apply byContradiction
  intro zero
  exact nand_separation ((congrFun (ok w hw) i).trans (Bool.eq_false_iff.mpr zero)) lo edge

/-- Starting with s remaining gates, there are at most 2s+q entry
    points into the allocated pairs. Keep both members of each touched
    pair and at most s extra parents for links between parents. -/
theorem live_gates (tests : Probes X T E pulse) (js : List J) (nd : js.Nodup)
    (cap : C.computedGates.length ≤ 2*js.length+s) (read : Fin q → C.Gate) :
    ∃ live : List C.Gate, live.length ≤ 6*s+2*q ∧ (∀ i, read i ∈ live) ∧
      ∀ p, p ∈ live → ¬ C.computed p = false → ∀ u ∈ C.sources p,
        C.computed u = false ∨ u ∈ live := by
  obtain ⟨take,covers⟩ := a.cover_links tests ok
  let spare := C.computedGates.filter fun u => decide (a.Spare u)
  let slots := spare.flatMap C.sources ++ List.ofFn read
  let down (p) := if h : ∃ i, pin i = p then a.parent h.choose else p
  let link (p) := if ∃ i, take p = a.parent i then take p else p
  let live := spare ++ spare.map link ++ slots ++ slots.map down
  have sz : live.length ≤ 6*s+2*q := by
    have count : spare.length ≤ s := a.extra_count js nd cap
    have src := source_count (C := C) spare
    simp only [live,slots,List.length_append,List.length_map,List.length_ofFn]
    omega
  have extra (u) (hu : a.Spare u) : u ∈ spare :=
    List.mem_filter.mpr ⟨List.mem_filter.mpr ⟨List.mem_finRange _,hu.1⟩,decide_eq_true hu⟩
  have keep (p) (hp : p ∈ slots) : p ∈ live :=
    List.mem_append.mpr (.inl (List.mem_append.mpr (.inr hp)))
  have reach (i) (mem : pin i ∈ live) : pin i ∈ slots := by
    have ne (h : pin i ∈ spare) : False :=
      (show a.Spare (pin i) from of_decide_eq_true (List.mem_filter.mp h).2).2.1 i rfl
    simp only [live,List.mem_append,List.mem_map] at mem
    rcases mem with ((bad|⟨p,hp,e⟩)|hit)|⟨p,hp,e⟩
    · contradiction
    · unfold link at e
      split at e
      · rename_i h; obtain ⟨j,eq⟩ := h
        exact False.elim (a.separate i j (e.symm.trans eq))
      · exact False.elim (ne (e ▸ hp))
    · exact hit
    · unfold down at e
      split at e
      · exact False.elim (a.separate i _ e.symm)
      · exact e ▸ hp
  refine ⟨live,sz,fun i => keep _ (List.mem_append.mpr (.inr (List.mem_ofFn.mpr ⟨i,rfl⟩))),?_⟩
  intro p hp cp u edge
  apply or_iff_not_imp_left.mpr
  intro cu
  by_cases out : ∃ i, p = pin i
  · obtain ⟨i,rfl⟩ := out
    have notOut (j) : u ≠ pin j := by
      rintro rfl
      obtain ⟨w,hw,hi,hj⟩ := tests.off i j
      exact nand_separation ((congrFun (ok w hw) i).trans hi) ((congrFun (ok w hw) j).trans hj) edge
    by_cases par : ∃ j, u = a.parent j
    · obtain ⟨j,rfl⟩ := par
      obtain rfl := a.only_own ok i j edge
      have h : down (pin i) = a.parent i := by
        unfold down
        split
        · rename_i h; rw [a.distinct h.choose_spec]
        · rename_i no; exact False.elim (no ⟨i,rfl⟩)
      exact List.mem_append.mpr (.inr (List.mem_map.mpr ⟨_,reach _ hp,h⟩))
    · have sp := extra u ⟨by simpa using cu,notOut,fun j h => par ⟨j,h⟩⟩
      exact List.mem_append.mpr (.inl (List.mem_append.mpr (.inl (List.mem_append.mpr (.inl sp)))))
  by_cases par : ∃ i, p = a.parent i
  · obtain ⟨i,rfl⟩ := par
    have notOut (j) : u ≠ pin j := fun eq => a.no_feedback ok i j (eq ▸ edge)
    apply List.mem_append.mpr
    left
    apply List.mem_append.mpr
    left
    apply List.mem_append.mpr
    by_cases src : ∃ j, u = a.parent j
    · obtain ⟨j,rfl⟩ := src
      obtain ⟨p,sp,eq⟩ := covers i j edge
      have here : ∃ j, take p = a.parent j := ⟨_,eq⟩
      exact .inr (List.mem_map.mpr ⟨p,extra _ sp,by unfold link; rw [ite_eq_left here,eq]⟩)
    · exact .inl (extra u ⟨by simpa using cu,notOut,fun j h => src ⟨j,h⟩⟩)
  have sp := extra p ⟨by simpa using cp,fun j h => out ⟨j,h⟩,fun j h => par ⟨j,h⟩⟩
  exact keep u (List.mem_append.mpr (.inl (List.mem_flatMap.mpr ⟨p,sp,edge⟩)))

end Allocation

theorem Probes.all_inputs [Nonempty I]
    {ws : List W} {xs : List A} {task : W → A} {data : A → D → Bool} {b : Cost}
    (tests : Probes X T E pulse) (wired : ∀ w, E w → trace C feed X w ∘ pin = T w)
    (js : List J) (nd : js.Nodup) (cap : C.computedGates.length ≤ 2*js.length+s)
    (inputs : InformationalSimplicity ws task xs data ⟨b.cLoc,b.kLoc,g,K⟩ (fun _ => True) X)
    (hc : 1 ≤ b.cLoc) (hk : 2 ≤ b.kLoc)
    (work : g+(6*s+2*q) ≤ b.cTot) (bits : K+2*(6*s+2*q) ≤ b.kTot)
    (read : Fin q → C.Gate) :
    InformationalSimplicity ws task xs data b (fun _ => True) (fun w => trace C feed X w ∘ read) := by
  obtain ⟨a⟩ := allocate (C := C) (feed := feed) (pin := pin) tests.toTests wired
  obtain ⟨live,sz,want,closed⟩ := a.live_gates wired tests js nd cap read
  exact project_inputs (C := C) (feed := feed) inputs hc hk work bits read live sz want closed

end Verity.Transfer.Parents
