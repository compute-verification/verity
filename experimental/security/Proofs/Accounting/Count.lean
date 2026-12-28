import verity.protocols.Message
import security.Proofs.Causality

namespace Verity.Accounting

variable {W A B : Type} {E : W → Prop} {f : W → A} {g : W → B} {n m : Nat}

/-- Two descriptions of one observation on the same runs.
    No probabilistic independence is required. -/
theorem possibilities.min_bits (left : possibilities E f (2^n)) (right : possibilities E f (2^m)) :
    possibilities E f (2^(min n m)) := by
  rw [Nat.min_def]
  split <;> assumption

theorem possibilities.restrict (h : possibilities E f n) {D : W → Prop}
    (sub : ∀ w, D w → E w) : possibilities D f n := by
  obtain ⟨xs,b,mem⟩ := h
  exact ⟨xs,b,fun w ok => mem w (sub w ok)⟩

theorem possibilities.map (h : possibilities E f n) (read : A → B)
    (same : ∀ w, E w → g w = read (f w)) : possibilities E g n := by
  obtain ⟨xs,b,mem⟩ := h
  exact ⟨xs.map read, by simpa using b, fun w ok => List.mem_map.mpr ⟨_,mem w ok,(same w ok).symm⟩⟩

theorem possibilities.determines {K : Type} [Nonempty A] {seen : W → K} {out : W → A} {n : Nat}
    (h : possibilities E seen n)
    (fixed : ∀ u v, E u → E v → seen u = seen v → out u = out v) :
    possibilities E out n := by
  have localRule : (fun w : {w // E w} => seen w.val) ⟶[∞,0] (fun w => out w.val) :=
    fun u v => fixed _ _ u.property v.property
  obtain ⟨read,eq⟩ := localRule.factor
  exact h.map read (fun w ok => eq ⟨w,ok⟩)

section
variable {I Y : Type} {index : W → I} {out : W → Y} {N M : Nat}

/-- Each choice permits its own set of observations. Charge the choice
    itself by taking the union, even if the sets have different sizes. -/
theorem possibilities.sum_choices (labels : List I) (used : ∀ w, E w → index w ∈ labels)
    (cost : I → Nat)
    (each : ∀ i, possibilities (fun w => E w ∧ index w = i) out (cost i)) :
    possibilities E out (labels.map cost).sum := by
  let codes := fun i => (each i).choose
  have size (xs : List I) : (xs.flatMap codes).length ≤ (xs.map cost).sum := by
    induction xs with
    | nil => simp
    | cons i xs ih =>
      rw [List.flatMap_cons,List.length_append,List.map_cons,List.sum_cons]
      exact Nat.add_le_add (each i).choose_spec.1 ih
  exact ⟨labels.flatMap codes,size labels,fun w hw => List.mem_flatMap.mpr
    ⟨_,used w hw,(each (index w)).choose_spec.2 w ⟨hw,rfl⟩⟩⟩

theorem possibilities.by_choice (choices : possibilities E index N)
    (each : ∀ i, (∃ w, E w ∧ index w = i) →
      possibilities (fun w => E w ∧ index w = i) out M) :
    possibilities E out (N*M) := by
  obtain ⟨labels,bound,used⟩ := choices
  have fixed (i : I) : possibilities (fun w => E w ∧ index w = i) out M := by
    by_cases hit : ∃ w, E w ∧ index w = i
    · exact each i hit
    · exact ⟨[],Nat.zero_le _,fun w hw => False.elim (hit ⟨w,hw⟩)⟩
  obtain ⟨xs,len,mem⟩ := possibilities.sum_choices labels used (fun _ => M) fixed
  refine ⟨xs,Nat.le_trans len ?_,mem⟩
  simpa only [List.map_const',List.sum_replicate_nat] using Nat.mul_le_mul_right M bound
end

theorem patterns (E : W → Prop) (v : W → Fin m → A) (budget : Nat)
    (each : ∀ i, possibilities E (fun w => v w i) budget) :
    possibilities E v (budget^m) := by
  induction m with
  | zero =>
    have eq (x y : Fin 0 → A) : x = y := funext fun i => Fin.elim0 i
    exact ⟨[Fin.elim0],by simp,fun w _ => List.mem_singleton.mpr (eq (v w) _)⟩
  | succ m ih =>
    have tail := ih (fun w i => v w i.succ) (fun i => each i.succ)
    rw [Nat.pow_succ]
    apply (tail.pair (each 0)).map (fun p => Fin.cases p.2 p.1)
    intro w _
    funext i
    cases i using Fin.cases <;> rfl

theorem bits (E : W → Prop) (v : W → Bits m) : possibilities E v (2^m) := by
  apply patterns
  intro i
  exact ⟨[false,true],by decide,fun w _ => by cases h : v w i <;> simp [h]⟩

end Verity.Accounting
