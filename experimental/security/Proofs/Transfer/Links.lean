import security.Proofs.Transfer.Reproduce

/-! Bound dependencies between the unchecked parents of required NANDs.
All probes are on a single subset E of matching inputs. The resulting
bound is structural, so it applies to the same wiring on every input. -/
set_option autoImplicit false
namespace Verity.Transfer.Parents
open Verity Program Classical
variable {W I J : Type} {X : W → I → Bool} {T : W → J → Bool} {E : W → Prop}
  {C : CircuitDescription BitOp} {feed : C.Gate → I} {pin : J → C.Gate}

/-- Each of these tests on products of distinct pairs of bits uses at
most five coordinates. No assumption about independence of the outputs. -/
structure Probes (X : W → I → Bool) (T : W → J → Bool) (E : W → Prop)
    extends Tests X T E where
  dark : ∀ i j k, ∃ w, E w ∧ T w i = false ∧ T w j = false ∧ T w k = false
  light : ∀ i j k l, ∃ w, E w ∧ T w i = true ∧ (j = i ∨ T w j = false) ∧
    (k = i ∨ T w k = false) ∧ (l = i ∨ T w l = false)
  high : ∀ i j u, (∃ w, E w ∧ X w u = true) →
    ∃ w, E w ∧ T w i = false ∧ T w j = false ∧ X w u = true

namespace Allocation
variable (a : Allocation X T E C feed pin)
local notation "v" => trace C feed X
def Spare (g : C.Gate) := C.computed g = true ∧ (∀ i, g ≠ pin i) ∧ (∀ i, g ≠ a.parent i)

/-- An edge from parent j to parent i. The other argument is b. -/
structure Link (i j : J) (b : C.Gate) : Prop where
  inputs : ∀ g ∈ C.sources (a.parent i), g = a.parent j ∨ g = b
  earlier : (a.parent j).val < (a.parent i).val
  before : b.val < (a.parent i).val
  gate : ∀ w, v w (a.parent i) = !(v w (a.parent j) && v w b)

theorem link_of_source {i j : J} (edge : a.parent j ∈ C.sources (a.parent i)) :
    ∃ b, a.Link i j b := by
  cases e : C.gate (a.parent i) with
  | input => simp [CircuitDescription.sources,e] at edge
  | apply op src =>
    cases op
    let p (b : Fin 2) : C.Gate := (src b).castLE (Nat.le_of_lt (a.parent i).isLt)
    have eq (w : W) : v w (a.parent i) = !(v w (p 0) && v w (p 1)) := by
      have h := C.evaluate_correct BitOp.eval (X w ∘ feed) (a.parent i)
      simp only [CircuitDescription.correctAt,e,BitOp.eval] at h
      exact h
    simp only [CircuitDescription.sources,e,List.mem_ofFn] at edge
    obtain ⟨b,h⟩ := edge
    change p b = a.parent j at h
    have cases (g) (hg : g ∈ C.sources (a.parent i)) : g = p 0 ∨ g = p 1 := by
      simp only [CircuitDescription.sources,e,List.mem_ofFn] at hg
      obtain ⟨u,rfl⟩ := hg
      rcases (show u = 0 ∨ u = 1 by omega) with rfl|rfl
      · exact .inl rfl
      · exact .inr rfl
    rcases (show b = 0 ∨ b = 1 by omega) with rfl|rfl
    · refine ⟨p 1, ?_,?_,(src 1).isLt,?_⟩
      · rw [← h]; exact cases
      · rw [← h]; exact (src 0).isLt
      · intro w; rw [← h]; exact eq w
    · refine ⟨p 0, ?_,?_,(src 0).isLt,?_⟩
      · rw [← h]; exact fun g hg => (cases g hg).symm
      · rw [← h]; exact (src 1).isLt
      · intro w; rw [← h,Bool.and_comm]; exact eq w

theorem up {i : J} {w : W} (hw : E w) (lo : T w i = false) :
    v w (a.parent i) = true ∧ v w (a.mate i) = true := by
  have h := (a.equation i w hw).symm.trans lo
  simpa using h

variable {a} {i j k l : J} {b d : C.Gate}

theorem Link.zero (e : a.Link i j b) {w : W} (hw : E w)
    (hi : T w i = false) (hj : T w j = false) : v w b = false := by
  have h := (e.gate w).symm.trans (a.up hw hi).1
  simpa [(a.up hw hj).1] using h

theorem Link.spare (e : a.Link i j b) (tests : Probes X T E)
    (ok : ∀ w, E w → v w ∘ pin = T w) : a.Spare b := by
  have live (w) (low : v w (a.parent i) = false) : v w b = true := by
    rw [e.gate] at low
    exact (show _ ∧ v w b = true by simpa using low).2
  refine ⟨?_,?_,?_⟩
  · cases hc : C.computed b with
    | true => rfl
    | false =>
      have raw w : v w b = X w (feed b) := C.evaluate_input _ _ _ hc
      obtain ⟨w,hw,z⟩ := (a.own i).2.1
      obtain ⟨s,hs,lo,lo',hi⟩ := tests.high i j (feed b)
        ⟨w,hw,(raw w).symm.trans (live w z)⟩
      exact Bool.noConfusion ((e.zero hs lo lo').symm.trans ((raw s).trans hi))
  · intro u h
    have eq : u = i := (a.own i).2.2 u (fun w hw lo => by
      rw [← congrFun (ok w hw) u, Function.comp_apply, ← h]
      exact live w lo)
    subst u
    have less := Nat.lt_trans e.before (a.precedes i)
    exact Nat.lt_irrefl _ (h ▸ less)
  · intro u h
    obtain ⟨w,hw,hi,hj,hu⟩ := tests.dark i j u
    have z := e.zero hw hi hj
    rw [h,(a.up hw hu).1] at z
    contradiction

/-- A mate that is ever low on E and serves only this output. -/
def Exclusive (a : Allocation X T E C feed pin) (i : J) :=
  a.mate i ≠ a.parent i ∧ (∃ w, E w ∧ v w (a.mate i) = false) ∧
  ∀ k, a.mate i = a.mate k → k = i

theorem exclusive_spare (h : a.Exclusive i) : a.Spare (a.mate i) := by
  rcases a.extra i with eq|hi|extra
  · exact False.elim (h.1 eq)
  · obtain ⟨w,hw,z⟩ := h.2.1
    exact Bool.noConfusion ((hi w hw).symm.trans z)
  · exact extra

/-- If b is shared by two links, the later target has an exclusive mate. -/
theorem Link.later (e : a.Link i j b) (f : a.Link k l b) (tests : Probes X T E)
    (after : (a.parent k).val < (a.parent i).val) : a.Exclusive i := by
  have ki : k ≠ i := fun h => Nat.lt_irrefl _ (h ▸ after)
  have li : l ≠ i := fun h => Nat.lt_irrefl _ (h ▸ Nat.lt_trans f.earlier after)
  have probe (u : J) : ∃ w, E w ∧ v w (a.parent i) = true ∧
      v w (a.mate i) = false ∧ (u = i ∨ T w u = false) := by
    obtain ⟨w,hw,on,hk,hl,hu⟩ := tests.light i k l u
    have zero := f.zero hw (hk.resolve_left ki) (hl.resolve_left li)
    have high : v w (a.parent i) = true := by simp [e.gate,zero]
    rw [a.equation i w hw,high] at on
    exact ⟨w,hw,high,by simpa using on,hu⟩
  obtain ⟨w,hw,hi,lo,_⟩ := probe i
  refine ⟨fun eq => ?_,⟨w,hw,lo⟩,?_⟩
  · rw [eq,hi] at lo; contradiction
  · intro u eq
    obtain ⟨s,hs,_,z,h⟩ := probe u
    apply h.resolve_right
    intro off
    rw [eq,(a.up hs off).2] at z
    contradiction

theorem Link.ne_mate (e : a.Link i j b) (tests : Probes X T E) (u : J) :
    b ≠ a.mate u := by
  obtain ⟨w,hw,hi,hj,hu⟩ := tests.dark i j u
  intro eq
  have z := e.zero hw hi hj
  rw [eq,(a.up hw hu).2] at z
  contradiction

noncomputable def charge (a : Allocation X T E C feed pin) (i : J) (b : C.Gate) :=
  if a.Exclusive i then a.mate i else b

theorem Link.charged (e : a.Link i j b) (tests : Probes X T E)
    (ok : ∀ w, E w → v w ∘ pin = T w) : a.Spare (a.charge i b) := by
  unfold charge
  split
  · exact exclusive_spare ‹_›
  · exact e.spare tests ok

private theorem charge_unique (e : a.Link i j b) (f : a.Link k l d)
    (tests : Probes X T E) (h : a.charge i b = a.charge k d) : i = k := by
  unfold charge at h
  split at h <;> split at h
  · rename_i he _
    exact (he.2.2 k h).symm
  · exact False.elim (f.ne_mate tests _ h.symm)
  · exact False.elim (e.ne_mate tests _ h)
  · rename_i ni nk
    subst d
    apply a.unique
    apply Fin.ext
    have left : ¬ (a.parent i).val < (a.parent k).val := fun lt => nk (f.later e tests lt)
    have right : ¬ (a.parent k).val < (a.parent i).val := fun lt => ni (e.later f tests lt)
    omega

/-- One slot per spare gate covers all unchecked parents that feed
another unchecked parent. Many uses of a value require only one slot. -/
theorem cover_links (a : Allocation X T E C feed pin) (tests : Probes X T E)
    (ok : ∀ w, E w → v w ∘ pin = T w) :
    ∃ take : C.Gate → C.Gate, ∀ i j, a.parent j ∈ C.sources (a.parent i) →
      ∃ g, a.Spare g ∧ take g = a.parent j := by
  let P (g u : C.Gate) := ∃ i j b, a.Link i j b ∧ a.parent j ∈ C.sources (a.parent i) ∧
    a.charge i b = g ∧ u = a.parent j
  have single (g u y) (hu : P g u) (hy : P g y) : u = y := by
    obtain ⟨i,j,b,e,_,hg,rfl⟩ := hu
    obtain ⟨k,l,d,f,hl,hg',rfl⟩ := hy
    have same := charge_unique e f tests (hg.trans hg'.symm)
    subst k
    exact ((e.inputs _ hl).resolve_right (Ne.symm ((e.spare tests ok).2.2 l))).symm
  have pick (g : C.Gate) : ∃ u, ∀ y, P g y → u = y := by
    by_cases live : ∃ y, P g y
    · exact ⟨live.choose, fun y => single _ _ y live.choose_spec⟩
    · exact ⟨g,fun y hy => False.elim (live ⟨y,hy⟩)⟩
  refine ⟨fun g => (pick g).choose,?_⟩
  intro i j edge
  obtain ⟨b,e⟩ := a.link_of_source edge
  exact ⟨_,e.charged tests ok,(pick _).choose_spec _ ⟨i,j,b,e,edge,rfl,rfl⟩⟩
end Allocation
end Verity.Transfer.Parents
