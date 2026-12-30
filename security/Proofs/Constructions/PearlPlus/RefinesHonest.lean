module

public import Proofs.Constructions.PearlPlus.Refines
public import constructions.PearlPlus.Complete

/-! The deployed sampler stays in range. The generic completeness theorem
also needs the actual commitment and wire laws of the honest prover. -/

@[expose] public section

set_option autoImplicit false

namespace Verity.Constructions.PearlPlus.Refines

open Properties.Pouw.PearlPlus
open _root_.Constructions

variable (width t : ℕ)

/-- **The deployed sample draws below the total**, at every total above 0. -/
theorem deployed_sampleBelow : PearlPlus.SampleBelow (deployed width t) := by
  intro source words W hW n hn
  change n ∈ drawSample t source words W at hn
  unfold drawSample at hn
  split at hn
  · split at hn
    · obtain ⟨j, -, rfl⟩ := List.mem_map.1 hn
      cases e : FlockSoundness.Randomness.uniformOn W
          (FlockSoundness.Randomness.stream _ [.str "u", .int j] (PouwCommit.DRAW_WORDS * Flock.Draw.width W)) with
      | none => simpa [e] using hW
      | some r => simpa [e] using uniformOn_lt hW e
    · cases hn
  · cases hn

end Verity.Constructions.PearlPlus.Refines
