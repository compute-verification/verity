module

public import Mathlib.Data.FinEnum
public import Mathlib.Data.Fintype.Pi
public import Mathlib.Algebra.Group.Defs

@[expose] public section
namespace Claims.ZKMal

/-- **64 bytes under XOR**, the group of hm96's digests and salt masks. -/
def XorBytes : Type := Fin 64 → UInt8

instance instFintypeXorBytes : Fintype XorBytes := inferInstanceAs (Fintype (Fin 64 → UInt8))

instance instNonemptyXorBytes : Nonempty XorBytes := ⟨fun _ => 0⟩

/-- XOR, bytewise. -/
def xorBytes (a b : Fin 64 → UInt8) : Fin 64 → UInt8 := fun i => a i ^^^ b i

instance instZeroXorBytes : Zero XorBytes := ⟨fun _ => 0⟩

instance instAddXorBytes : Add XorBytes := ⟨xorBytes⟩

instance instNegXorBytes : Neg XorBytes := ⟨id⟩

instance instAddCommGroupXorBytes : AddCommGroup XorBytes where
  add_assoc a b c := funext fun i => UInt8.xor_assoc (a i) (b i) (c i)
  zero_add a := funext fun i => UInt8.zero_xor (a := a i)
  add_zero a := funext fun i => UInt8.xor_zero (a := a i)
  neg_add_cancel a := funext fun i => UInt8.xor_self (a := a i)
  add_comm a b := funext fun i => UInt8.xor_comm (a i) (b i)
  nsmul := nsmulRec
  zsmul := zsmulRec

end Claims.ZKMal
