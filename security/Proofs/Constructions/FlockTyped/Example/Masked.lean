module

public import Proofs.Constructions.FlockTyped.Example.MaskedRun
public import Proofs.Constructions.FlockTyped.MaskedCompleteness

/-! The fixed tape and block used in the masked example. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Example

/-- The tape holds the salts, as the masked session's laws ask. -/
theorem maskedTape_salted (S : Constraints) (saltBits : ℕ) : (maskedTape S saltBits).Holds saltBits := by
  simp [MaskedTape.Holds, Pads.Salted, maskedTape, pads, streamBits]
  unfold tapeBits maskedTapeLength
  dsimp only
  omega

end Constructions.FlockTyped.Example
