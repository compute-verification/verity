module

public import security.Proofs.Transfer.Declared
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
