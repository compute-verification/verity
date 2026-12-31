module

public import Commitments.Hm96
public import constructions.Common.Hm96

/-! Public HM96 parameters for the 512-bit digest. The domain tags use
SHA byte order. The binary matrix numbers bits from the low end. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.Common.Hm96

def big {n : Nat} (x : ByteArray) (i : Fin n) := Flock.Sha512.word x (8*i.val)

def parameters : Params where
  k i := Flock.Sha512.k[i.val]!
  iv i := Flock.Sha512.iv[i.val]!
  key := Word64.run (endian 32) (big Flock.Hm96.Default512.key)
  leafPrefix := big Flock.Hm96.Default512.leafPrefix
  saltPrefix := big Flock.Hm96.Default512.saltPrefix

end Constructions.Common.Hm96
