module

@[expose] public section

namespace Verity

abbrev Bits (n : Nat) := Fin n → Bool

end Verity

namespace Rounds

abbrev Message := List Bool

end Rounds
