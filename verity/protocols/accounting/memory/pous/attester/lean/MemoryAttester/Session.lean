/-
What the memory attester's three runs as specs share (`PousVerifier.RunSpec`, `MemoryAttester.WipeSpec`,
`Poub.P2RunSpec`): the verifier's refusal of a record the attester signed as ended late.
-/
module

@[expose] public section

namespace MemoryAttester

/-- The verifier's refusal of a run whose record the memory attester signed as ended late: a timed answer reached the
attester past its limit on the attester's clock, and the attester challenged nothing after it. -/
def LATE_REFUSED : String := "the memory attester signed its record of a late answer"

/-- `LATE_REFUSED` for the timed round `round`, which the attester sent at `sendNs` and received the answer to at
`receiptNs`, on its clock. -/
def late (round : Nat) (sendNs receiptNs : Int) : String :=
  s!"{LATE_REFUSED}: round {round}, sent at {sendNs} ns and answered at {receiptNs} ns"

end MemoryAttester
