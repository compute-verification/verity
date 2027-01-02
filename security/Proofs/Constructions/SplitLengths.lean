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

/-- Replace a reader by fixed cuts when checking a buffer. Only passing
messages need public lengths and an exact account of what the reader consumes.
The extra condition can, for example, bound the size of each message. -/
theorem any_splitExact (xs : List α) (sizes : List Nat) (read : Option (List (List α)))
    (check : List (List α) → Bool) (fits : Prop)
    (passing : ∀ ms, check ms = true → ms.map length = sizes ∧
      (read = some ms ↔ xs = ms.flatten ∧ fits)) :
    read.any check = true ↔ (sizes.splitExact xs).any check = true ∧ fits := by
  rw [Option.any_eq_true, Option.any_eq_true]
  constructor
  · rintro ⟨ms, h, ok⟩
    obtain ⟨widths, replay⟩ := passing ms ok
    obtain ⟨flat, bound⟩ := replay.mp h
    exact ⟨⟨ms, (splitExact_eq_some ..).mpr ⟨flat, widths⟩, ok⟩, bound⟩
  · rintro ⟨⟨ms, h, ok⟩, bound⟩
    exact ⟨ms, (passing ms ok).2.mpr ⟨((splitExact_eq_some ..).mp h).1, bound⟩, ok⟩

end List
