module

public import security.Proofs.Transfer.Reuse

/-! When the checked values themselves require distinct computed sources,
    deleting those sources suffices to bound the cost of the rest. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Transfer
open Verity Program
variable {W I J : Type} {X : W → I → Bool} {T : W → J → Bool}
  {ws : List W} {L B num den : Nat}

def possible (X : W → I → Bool) (T : W → J → Bool)
    {r : Nat} (wiring : J → I ⊕ Fin r) (w : W) :=
  ∃ b : Bits r, Sum.elim (X w) b ∘ wiring = T w

/-- Each wiring is fixed across draws. Its r supplied bits may vary arbitrarily. -/
theorem SourceBound.of_wiring (sep : ∀ r < L, ∀ wiring : J → I ⊕ Fin r,
    den * hits ws (possible X T wiring) ≤ num * ws.length) :
    SourceBound ws X T L num den := by
  intro E C feed pin ok small
  obtain ⟨msg,route,agree⟩ := supply (X := X) (T := T) (C := C) (E := E) feed pin ok
  refine Nat.le_trans (Nat.mul_le_mul_left _ (hits.mono ws ?_))
    (sep _ small (route ∘ Sum.inr))
  exact fun w hw => ⟨msg w,congrArg (· ∘ Sum.inr) (agree w hw)⟩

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

/-- Use the source count directly, without any assumption about reuse. -/
theorem SourceBound.residual [Nonempty I] {Y : Type} {g : W → Y → Bool}
    {E : W → Prop} {cap : Nat}
    (sources : SourceBound ws X T L num den)
    (run : Size X (Complexity.joint T g) cap E)
    (large : num * ws.length < den * hits ws E)
    (room : cap ≤ L+B) :
    Size (Complexity.joint X T) g B E := by
  obtain ⟨C,size,feed,p,eq⟩ := run
  have ok : ∀ w, E w → trace C feed X w ∘ (p ∘ Sum.inl) = T w :=
    fun w hw => congrArg (· ∘ Sum.inl) (eq w hw)
  have enough := sources.actual (C := C) (feed := feed) ok large
  obtain ⟨D,sz,f,r,same⟩ := splice C feed (p ∘ Sum.inl) X T E ok (p ∘ Sum.inr)
  exact ⟨D,by omega,f,r,fun w hw =>
    (same w hw).trans (congrArg (· ∘ Sum.inr) (eq w hw))⟩

/-- Count the elements left after removing a set once. -/
theorem cut_size {A : Type} [DecidableEq A] (all gone : List A)
    (nd : all.Nodup) (uniq : gone.Nodup) (sub : gone ⊆ all) :
    (all.filter (fun p => decide (p ∉ gone))).length + gone.length ≤ all.length := by
  let live := all.filter fun p => decide (p ∉ gone)
  have full : (live ++ gone).Nodup := by
    refine List.nodup_append.mpr ⟨nd.filter _,uniq,?_⟩
    intro p hp q hq same
    exact (of_decide_eq_true (List.mem_filter.mp hp).2) (same.symm ▸ hq)
  rw [← List.length_append]
  apply full.length_le_of_subset
  intro i hi
  exact (List.mem_append.mp hi).elim (fun u => (List.mem_filter.mp u).1) (fun u => sub u)

end Verity.Transfer
