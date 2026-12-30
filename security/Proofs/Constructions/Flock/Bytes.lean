module

public import Mathlib.Data.Nat.Notation
public import Mathlib.Tactic.Common

/-! # A slice of a slice of a byte array -/

@[expose] public section

namespace FlockArgument

theorem extract_extract' {B : ByteArray} {a e c d : ℕ} (he : e ≤ B.size) (h : a + d ≤ e) :
    (B.extract a e).extract c d = B.extract (a + c) (a + d) := by
  apply ByteArray.ext_getElem (by simp only [ByteArray.size_extract]; omega)
  intro p h1 h2
  simp only [ByteArray.getElem_extract, Nat.add_assoc]

end FlockArgument
