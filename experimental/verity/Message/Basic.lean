namespace Verity

inductive Party where
  | prover | verifier | attester (id : Nat)
  deriving DecidableEq

abbrev Bits (n : Nat) := Fin n → Bool
/-- Construct the payload once at send time with Thunk.pure. Reading
    a bit uses the shared payload. Delay expensive work only until send. -/
abbrev Message (n : Nat) := Thunk (Bits n)
@[inline] def Message.get {n} (m : Message n) : Bits n := Thunk.get m

end Verity
