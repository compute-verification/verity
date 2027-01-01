module
public import Mathlib.Data.List.SplitLengths

@[expose] public section
set_option autoImplicit false
namespace List
variable {α : Type*}

theorem splitLengths_flatten (ms : List (List α)) :
    (ms.map length).splitLengths ms.flatten = ms := by
  induction ms with
  | nil => rfl
  | cons m ms ih => simp [ih]

/-- Require exact consumption, including for zero-length fields. -/
def splitExact (sizes : List Nat) (xs : List α) : Option (List (List α)) :=
  if xs.length = sizes.sum then some (sizes.splitLengths xs) else none

theorem splitExact_eq_some (sizes : List Nat) (xs : List α) (ms : List (List α)) :
    sizes.splitExact xs = some ms ↔ xs = ms.flatten ∧ ms.map length = sizes := by
  constructor
  · unfold splitExact
    split
    · rename_i h
      intro e
      cases e
      exact ⟨(flatten_splitLengths _ _ h.le).symm,map_splitLengths_length _ _ h.ge⟩
    · intro h; contradiction
  · rintro ⟨rfl,rfl⟩
    simp [splitExact, length_flatten, splitLengths_flatten]

end List
