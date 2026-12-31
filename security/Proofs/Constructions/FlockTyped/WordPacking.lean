module

public import Base.Field
public import constructions.FlockTyped.RingSwitch

/-! The F128 representation shared by the deployed packing proofs and
the native checks of the field programs. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open _root_.Flock (F128)

/-- **The deployed packing**: bit v of a word, its byte j, and the monomial x^v. -/
def packing : Packing F128 where
  bit e v := e.bit v.val
  byte e j := ⟨e.byte j.val, e.byte_lt j.val⟩
  byte_bit e j k := e.testBit_byte j.isLt k.isLt
  basis v := F128.monomial v.val

end Constructions.FlockTyped.Deployed
