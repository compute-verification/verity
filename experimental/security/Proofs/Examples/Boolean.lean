module

public import verity.circuits.Query

@[expose] public section
namespace Verity.Binary

inductive Op : Nat → Type where
  | mul : Op 2
  | add : Op 2

def eval : ∀ {n}, Op n → (Fin n → Bool) → Bool
  | _, .mul, x => x 0 && x 1
  | _, .add, x => xor (x 0) (x 1)

end Verity.Binary

namespace Verity.Example
def index (pair member : Bool) : Fin 4 :=
  if pair then (if member then 3 else 2) else (if member then 1 else 0)

end Verity.Example
