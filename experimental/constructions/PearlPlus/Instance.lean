module

public import constructions.PearlPlus.Headline
meta import constructions.PearlPlus.Headline

/-! The count at the toy parameters, by evaluation: the forged prover of `Honest.lean`, whose tile 0
    is wrong, over 64 sample sources at one first challenge. -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.PearlPlus.Toy
open Common

/-- The sources on which a prover's run is accepted, of the first 64. -/
def acceptedSources (σ : Rounds.Execution.Strategy) : Nat :=
  ((List.range 64).filter fun s => verdict scheme 32 32 σ d c1 (word 32 s) == some [true]).length

-- The honest prover is accepted on every source.
#guard acceptedSources (honest scheme work) = 64

-- The forged ticket holds 22 tickets, 3 of them on tile 0. It is accepted on 50 sources: exactly
-- those whose three draws miss tile 0.
#guard total scheme (work.ticket scheme 0) = 22
#guard acceptedSources forged = 50
#guard ((List.range 64).filter fun s => (picks scheme (work.ticket scheme 0) s).all (· != 0)).length = 50

-- Uniform tickets would miss tile 0 on 19^3 of 22^3 sequences, 41.2 sources of 64. The toy sampler is
-- not uniform: on this event it is 9 sources away, and the headline holds of it with η no less.
#guard miss 22 3 3 0 = 19 ^ 3
#guard 50 * 22 ^ 3 ≤ miss 22 3 3 0 * 64 + 9 * 22 ^ 3
#guard ¬(50 * 22 ^ 3 ≤ miss 22 3 3 0 * 64 + 8 * 22 ^ 3)

end Constructions.PearlPlus.Toy
