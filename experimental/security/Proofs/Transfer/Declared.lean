module

public import security.Definitions.Declared
public import security.Proofs.Transfer.Cut

/-! Count the distinct computed gates supplying a declared function. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Transfer
open Verity Program Classical
variable {W I J : Type} {X : W → I → Bool} {T : W → J → Bool}
  {ws : List W} {L num den : Nat}

section
variable {f : W → J → Bool} {E : W → Prop} {F G : Nat}

theorem Size.minimum (run : Size X f F E) : ∃ n, MinSize X f n E := by
  induction F using Nat.strongRecOn with
  | ind n ih =>
    by_cases h : ∃ m, m < n ∧ Size X f m E
    · obtain ⟨m,lt,hm⟩ := h
      exact ih m lt hm
    exact ⟨n,run,fun a ok => Nat.le_of_not_lt fun lt => h ⟨a,lt,ok⟩⟩

theorem MinSize.unique (a : MinSize X f F E) (b : MinSize X f G E) : F = G :=
  Nat.le_antisymm (a.least _ b.fits) (b.least _ a.fits)

end

theorem SourceBound.hardness (sources : SourceBound ws X T L num den) :
    SizeLowerBound ws X T L num den := by
  rintro E a ⟨C,size,feed,pin,ok⟩ lt
  exact sources E C feed pin ok
    (Nat.lt_of_le_of_lt (Nat.le_trans (List.length_filter_le _ _) size) lt)

/-- Distinct functions on any subfamily, each different from every
    input, require distinct computed sources on the larger family. -/
theorem count_sources {C : CircuitDescription BitOp} {feed : C.Gate → I}
    {E F : W → Prop} {pin : J → C.Gate}
    (ok : ∀ w, E w → trace C feed X w ∘ pin = T w)
    (sub : ∀ w, F w → E w)
    (js : List J) (nd : js.Nodup)
    (different : ∀ i ∈ js, ∀ j ∈ js, (∀ w, F w → T w i = T w j) → i = j)
    (fresh : ∀ i ∈ js, ∀ p, (∀ w, F w → T w i = X w p) → False) :
    js.length ≤ (used C pin).length := by
  have eq (w) (hw : F w) (i) : T w i = trace C feed X w (pin i) :=
    (congrFun (ok _ (sub _ hw)) i).symm
  classical
  have distinct : (js.map pin).Nodup := List.pairwise_map.mpr
    (nd.imp_of_mem (fun hi hj ne same => ne
      (different _ hi _ hj (fun w hw => by rw [eq w hw,eq w hw,same]))))
  have paid : js.map pin ⊆ used C pin := by
    intro p hp
    obtain ⟨i,mem,rfl⟩ := List.mem_map.mp hp
    refine List.mem_filter.mpr ⟨List.mem_filter.mpr ⟨List.mem_finRange _,?_⟩,
      decide_eq_true ⟨i,rfl⟩⟩
    apply Bool.eq_true_of_ne_false
    intro raw
    exact fresh i mem (feed (pin i)) (fun w hw =>
      (eq w hw i).trans (C.evaluate_input _ _ _ raw))
  simpa using distinct.length_le_of_subset paid

/-- A count of actual gates, including each shared source just once. -/
theorem SourceBound.actual {C : CircuitDescription BitOp} {feed : C.Gate → I}
    {E : W → Prop} {pin : J → C.Gate}
    (sources : SourceBound ws X T L num den)
    (ok : ∀ w, E w → trace C feed X w ∘ pin = T w)
    (large : num * ws.length < den * hits ws E) :
    L ≤ (used C pin).length :=
  Nat.le_of_not_lt fun lt => Nat.not_le_of_gt large (sources E C feed pin ok lt)

/-- Each distinct computed pin supplies one arbitrary bit. The choice of wires is fixed throughout E. -/
theorem supply {C : CircuitDescription BitOp} {E : W → Prop}
    (feed : C.Gate → I) (pin : J → C.Gate)
    (ok : ∀ w, E w → trace C feed X w ∘ pin = T w) :
    ∃ (msg : W → Bits (used C pin).length)
      (route : I ⊕ J → I ⊕ Fin (used C pin).length),
      ∀ w, E w → Complexity.joint X msg w ∘ route = Complexity.joint X T w := by
  let gs := used C pin
  have mem (p : J) (h : C.computed (pin p) = true) : pin p ∈ gs :=
    List.mem_filter.mpr ⟨List.mem_filter.mpr ⟨List.mem_finRange _,h⟩,
      decide_eq_true (show ∃ q, pin q = pin p from ⟨p,rfl⟩)⟩
  let pick (p : J) : I ⊕ Fin gs.length :=
    if h : C.computed (pin p) then .inr (List.get_of_mem (mem p h)).choose else .inl (feed (pin p))
  refine ⟨fun w => trace C feed X w ∘ gs.get,Sum.elim Sum.inl pick,?_⟩
  intro w hw
  funext i
  rcases i with i|p
  · rfl
  · simp only [Function.comp_apply,Sum.elim_inr,pick,Complexity.joint]
    split
    · rename_i h
      rw [← ok w hw]
      exact congrArg (trace C feed X w) (List.get_of_mem (mem p h)).choose_spec
    · rename_i h
      rw [← ok w hw]
      exact (C.evaluate_input BitOp.eval (X w ∘ feed) (pin p) (Bool.eq_false_iff.mpr h)).symm

section
variable {E : W → Prop} {k c : Nat}

theorem route_zero (bits : X ⟶[BitOp.eval,E,0,k] T) :
    ∃ (m : W → Bits k) (p : I ⊕ J → I ⊕ Fin k),
      ∀ w, E w → Complexity.joint X m w ∘ p = Complexity.joint X T w := by
  obtain ⟨m,C,size,feed,pin,ok⟩ := bits
  have raw (i) : C.computed i = false := by
    apply Bool.eq_false_iff.mpr
    intro used
    have mem : i ∈ C.computedGates :=
      List.mem_filter.mpr ⟨List.mem_finRange _,used⟩
    exact Nat.not_lt_of_ge size (List.length_pos_of_mem mem)
  refine ⟨m,Sum.elim Sum.inl (feed ∘ pin),?_⟩
  intro w hw
  funext j
  cases j with
  | inl => rfl
  | inr j =>
    exact (C.evaluate_input BitOp.eval _ (pin j) (raw _)).symm.trans (congrFun (ok w hw) j)

/-- A fixed pin assignment gives a decoder with no gates. Shared pins
    and primary inputs are counted only by their contribution to used. -/
theorem supply_zero {C : CircuitDescription BitOp} {feed : C.Gate → I}
    {pin : J → C.Gate} (ok : ∀ w, E w → trace C feed X w ∘ pin = T w) :
    X ⟶[BitOp.eval,E,0,(used C pin).length] T := by
  obtain ⟨m,route,eq⟩ := supply feed pin ok
  let A : CircuitDescription BitOp :=
    {size := C.size, gate := fun _ => .input, outputCount := 0, output := Fin.elim0}
  let p (i : C.Gate) := if h : ∃ j, pin j = i then route (.inr h.choose) else .inl (feed i)
  refine ⟨m,A,by simp [A,CircuitDescription.computedGates,CircuitDescription.computed],p,pin,?_⟩
  intro w hw
  funext j
  have mem : ∃ a, pin a = pin j := ⟨j,rfl⟩
  rw [Function.comp_apply,A.evaluate_input _ _ _ rfl]
  change Complexity.joint X m w (p (pin j)) = _
  simp only [p,dite_eq_left mem]
  have same : Complexity.joint X m w (route (.inr mem.choose)) = T w mem.choose :=
    congrFun (eq w hw) (.inr mem.choose)
  rw [same,← ok w hw,Function.comp_apply,mem.choose_spec]
  rfl

/-- Conversely, for a computable function, k unrestricted wires suffice
    only if some implementation uses at most k computed output sources.
    Replace outputs equal to input wires and share repeated answers. -/
theorem sources_of_zero (run : Size X T c E) (bits : X ⟶[BitOp.eval,E,0,k] T) :
    ∃ (D : CircuitDescription BitOp) (feed : D.Gate → I) (read : J → D.Gate),
      D.computedGates.length ≤ c ∧ (used D read).length ≤ k ∧
      ∀ w, E w → trace D feed X w ∘ read = T w := by
  obtain ⟨C,size,f,pin,ok⟩ := run
  obtain ⟨m,p,eq⟩ := route_zero bits
  let tr := trace C f X
  let raw (g : C.Gate) := ∃ i, ∀ w, E w → tr w g = X w i
  let keep (g : C.Gate) := decide (¬ raw g)
  let D := cut C keep
  let feed (g : C.Gate) := if h : raw g then h.choose else f g
  have same (w) (hw : E w) : trace D feed X w = tr w := by
    apply cut_eval C keep (tr w) (C.evaluate_correct _ _) _
    intro g input
    change X w (feed g) = tr w g
    by_cases h : raw g
    · simp only [feed,dite_eq_left h]
      exact (h.choose_spec w hw).symm
    · have prim : C.computed g = false := by
        cases e : C.gate g <;> simp [keep,h,CircuitDescription.computed,e] at input ⊢
      simp only [feed,dite_eq_right h]
      exact (C.evaluate_input BitOp.eval (X w ∘ f) g prim).symm
  let has (i : I ⊕ Fin k) := ∃ g, ∀ w, E w → tr w g = Complexity.joint X m w i
  have found (j) : has (p (.inr j)) := by
    refine ⟨pin j,fun w hw => ?_⟩
    exact (congrFun (ok w hw) j).trans (congrFun (eq w hw) (.inr j)).symm
  let rep (i) := if h : has i then some h.choose else none
  let read (j) : D.Gate := (found j).choose
  refine ⟨D,feed,read,?_,?_,?_⟩
  · unfold D
    rw [cut_gates]
    exact Nat.le_trans (List.length_filter_le _ _) size
  · let supply := (List.finRange k).filterMap (rep ∘ Sum.inr)
    have sub : used D read ⊆ supply := by
      intro g hg
      obtain ⟨active,out⟩ := List.mem_filter.mp hg
      obtain ⟨j,rfl⟩ := of_decide_eq_true out
      have val := (found j).choose_spec
      have present : rep (p (.inr j)) = some (read j) := by simp only [rep,dite_eq_left (found j),read]
      cases h : p (.inr j) with
      | inr i =>
        rw [h] at present
        exact List.mem_filterMap.mpr ⟨i,List.mem_finRange _,present⟩
      | inl i =>
        have free : raw (read j) := ⟨i,fun w hw => (val w hw).trans (congrArg (Complexity.joint X m w) h)⟩
        have paid := (List.mem_filter.mp active).2
        simp [D,CircuitDescription.computed,keep,free] at paid
    have nd : (used D read).Nodup := ((List.nodup_finRange _).filter _).filter _
    exact Nat.le_trans (nd.length_le_of_subset sub)
      (by simpa using List.length_filterMap_le (f := rep ∘ Sum.inr) (l := List.finRange k))
  · intro w hw
    rw [same w hw]
    exact funext fun j => ((found j).choose_spec w hw).trans (congrFun (eq w hw) (.inr j))

/-- For a declared implementation, source bounds are exactly zero-gate
    bit bounds on the same agreement families. -/
theorem source_iff_zero (run : Size X T c) :
    SourceBound ws X T L num den ↔
      ∀ (F : W → Prop) k, (X ⟶[BitOp.eval,F,0,k] T) → k < L →
        den * hits ws F ≤ num * ws.length := by
  constructor
  · intro bound F k bits small
    have fit : Size X T c F := by
      obtain ⟨C,size,f,p,ok⟩ := run
      exact ⟨C,size,f,p,fun w _ => ok w trivial⟩
    obtain ⟨D,feed,p,_,le,ok⟩ := sources_of_zero fit bits
    exact bound F D feed p ok (Nat.lt_of_le_of_lt le small)
  · exact fun lower F _ _ _ ok => lower F _ (supply_zero ok)

end

end Verity.Transfer
