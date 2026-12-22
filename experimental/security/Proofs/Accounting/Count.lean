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

section
variable {I Y : Type} {index : W → I} {out : W → Y} {N M : Nat}

/-- Each choice permits its own description of the result. -/
theorem possibilities.by_choice (choices : possibilities E index N)
    (each : ∀ i, (∃ w, E w ∧ index w = i) →
      possibilities (fun w => E w ∧ index w = i) out M) :
    possibilities E out (N*M) := by
  classical
  obtain ⟨labels,bound,used⟩ := choices
  have localCap (i : I) : possibilities (fun w => E w ∧ index w = i) out M := by
    by_cases hit : ∃ w, E w ∧ index w = i
    · exact each i hit
    · exact ⟨[],Nat.zero_le _,fun w hw => False.elim (hit ⟨w,hw⟩)⟩
  let codes := fun i => (localCap i).choose
  have size (xs : List I) : (xs.flatMap codes).length ≤ xs.length * M := by
    induction xs with
    | nil => simp
    | cons i xs ih =>
      rw [List.flatMap_cons,List.length_append,List.length_cons,Nat.succ_mul,Nat.add_comm _ M]
      exact Nat.add_le_add (localCap i).choose_spec.1 ih
  exact ⟨labels.flatMap codes,Nat.le_trans (size labels) (Nat.mul_le_mul_right M bound),
    fun w hw => List.mem_flatMap.mpr
      ⟨_,used w hw,(localCap (index w)).choose_spec.2 w ⟨hw,rfl⟩⟩⟩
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
