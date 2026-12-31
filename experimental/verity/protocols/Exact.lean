module

/-! Convert a complete sequence to fixed ports once the expected length
is known. Reading a prefix and deciding when a message ends belong to
the caller. -/
@[expose] public section
set_option autoImplicit false
namespace Verity

variable {α : Type} {n : Nat}

/-- Reject a short or long sequence. On success, index an array shared
by all reads. No default element or padding is needed. -/
def decodeExact (n : Nat) (xs : List α) : Option (Fin n → α) :=
  if h : xs.length = n then
    let a := xs.toArray
    some fun i => a[i.val]'(by simp [a,h])
  else none

@[simp] theorem decodeExact_ofFn (f : Fin n → α) :
    decodeExact n (List.ofFn f) = some f := by
  simp [decodeExact]

theorem decodeExact_eq_some_iff {xs : List α} {f : Fin n → α} :
    decodeExact n xs = some f ↔ xs = List.ofFn f := by
  refine ⟨fun h => ?_, fun h => h ▸ decodeExact_ofFn f⟩
  unfold decodeExact at h
  split at h
  · cases h
    apply List.ext_getElem
    · simp_all
    · intros
      simp
  · contradiction

@[simp] theorem decodeExact_eq_none_iff {xs : List α} :
    decodeExact n xs = none ↔ xs.length ≠ n := by
  simp [decodeExact]

end Verity
