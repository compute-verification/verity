module

/-!
# Equality of byte strings, decided

`BEq ByteArray` compares the bytes, so it is lawful. The instance is scoped: a file that reads `==` on byte strings opens
`Verity.Constructions.ByteEq`.
-/

@[expose] public section

namespace Verity.Constructions.ByteEq

scoped instance instLawfulBEqByteArray_proofs : LawfulBEq ByteArray where
  eq_of_beq h := ByteArray.ext (beq_iff_eq.1 h)
  rfl {a} := show (a.data == a.data) = true from beq_iff_eq.2 rfl

end Verity.Constructions.ByteEq
