module

public import evidence.Examples.Matrix.Run
public import security.Proofs.Protocols.Registration

@[expose] public section

namespace Verity.Matrix
open Accounting

theorem unpack_byte (x : Bits 8) (i : Fin 8) :
    (byte x).toBitVec.getLsbD i.val = x i := by
  simp only [byte,UInt8.toBitVec_ofBitVec,BitVec.getLsbD_cast,BitVec.getLsbD_ofBoolListLE,
    List.getD_eq_getElem?_getD,List.getElem?_ofFn,dite_eq_left i.isLt,Option.getD_some]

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
