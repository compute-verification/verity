import evidence.Examples.Matrix.Run
import security.Proofs.Protocols.Registration

namespace Verity.Matrix
open Accounting

def registeredValues (data : Store.Data) (j : Fin 4) := byte (data (Fin.natAdd 4 j))

/-- Frame equality implies value equality in the transparent encoding. -/
theorem values_agree {d : Declaration} {data : Store.Data} (pin : pinned (register data) d = true) :
    Security.Registered (registeredValues data) registeredAt (recover d) := by
  intro g j ref
  rw [(registeredAt_iff g j).mp ref]
  have eq : root d (registeredInput j) = register data j := by
    funext k
    exact eq_of_beq (List.all_eq_true.mp (List.all_eq_true.mp pin j (List.mem_finRange _))
      k (List.mem_finRange _))
  unfold recover registeredValues
  rw [eq,register,Rows.roundtrip]

end Verity.Matrix
