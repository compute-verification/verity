module

public import security.Proofs.Examples.Transfer.Product

/-! Common input wires and cell enumeration for binary matrix products. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Transfer.EdgeProducts
open FullHash
variable {V : Type} {n : Nat}

abbrev Draw (V : Type) (n : Nat) := Bits n × (V → Bool)
abbrev Ports (V : Type) (n : Nat) := (Fin n ⊕ Bool) ⊕ V

def X (w : Draw V n) := Sum.elim (raw w.1) w.2

end Verity.Transfer.EdgeProducts

namespace Verity.Transfer.Positive
variable {t m : Nat}

def ids (t m : Nat) := pairs (List.finRange t) (pairs (List.finRange m) (List.finRange m))

theorem length_ids : (ids t m).length = t*(m*m) := by simp [ids]
theorem distinct_ids : (ids t m).Nodup := pairs_unique (List.nodup_finRange _)
  (pairs_unique (List.nodup_finRange _) (List.nodup_finRange _))

end Verity.Transfer.Positive
