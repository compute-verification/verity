module

public import security.Definitions.Declared
public import verity.circuits.Evaluation

/-! Count the distinct computed gates supplying a declared function. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Transfer
open Verity Program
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

end Verity.Transfer
