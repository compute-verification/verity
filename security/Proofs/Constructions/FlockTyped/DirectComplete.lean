module
public import Proofs.Constructions.FlockTyped.ReplayTables
public import Proofs.Constructions.FlockTyped.StatementCompleteness

public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Verity.Security Common

private theorem no_salts (S : Constraints) : tapeBits 0 S = 0 := by
  have h : ∀ sch : List Level, (sch.map fun lv => 2^lv.d * 0).sum = 0 := by
    intro sch
    induction sch <;> simp [*]
  simp only [tapeBits,h,Nat.zero_sub,Nat.add_zero]

private theorem only_challenges {E : Type} (es : List E) (S : Constraints) :
    uniformDraws es 0 S = (everySession es S).map ([],·) := by
  simp [uniformDraws,Transfer.pairs,no_salts,seqs,vectors]

namespace Deployed
open _root_.Flock (F128)
variable {D : CircuitDescription RowOp} {blindBits width : ℕ}
  {commit : Commitment (Bits blindBits) width}
  (C : CommitmentCircuit commit) (s : DecidedStatement D commit) (least : Nat)

local notation "shape" => constraints C s least

/-- The ideal IOP has no commitment hash or salt tape. The same failure
bound holds over the challenges alone. Instantiate the compiler at the
unique digest and empty tape to transfer the algebraic completeness proof. -/
theorem iop_complete (large : 22 ≤ least) (small : least ≤ 35)
    (space : (maskSlot C s).start + 2 ^ maskLog ≤ 2 ^ 35) :
    let challenges := everySession everyNumber shape
    Complete (Statement := Unit) (fun _ a => Relation D RowOp.eval commit s.toCircuitStatement a)
      (fun _ a (_ : Unit) => encode C s least a) id
      (fun z c _ => (c,IOP.prove lagrange skip pinned packing omega low shape z c))
      (fun _ t => IOP.accepts lagrange skip pinned packing omega low shape t.2 t.1 = true) (fun _ _ event =>
        hits challenges (fun c => event ((),c)) ≤ challenges.length / 2 ^ 122) := by
  intro challenges x a rel
  let node := fun (_ _ : Unit) => ()
  let leaf := fun (_ : List Word) (_ : List Bool) => ()
  have base := statement_complete C s omega node leaf 0 low least large small space x a rel
  rw [only_challenges,List.length_map,hits_map] at base
  refine le_trans (hits.mono_mem challenges ?_) base
  intro c hc bad good
  have drawn := drawn_uniform (elements := everyNumber) 0 shape ([],c) (by
    rw [only_challenges]; exact List.mem_map.mpr ⟨c,hc,rfl⟩)
  have same := IOP.replay_prove node leaf 0 lagrange skip pinned packing omega low shape []
    (by rw [no_salts]; exact le_rfl) (encode C s least a) c drawn.1.2.1 drawn.2.1.2.1
  apply bad
  dsimp only [id]
  rw [← same,IOP.replay_compiled (constraints := (constraints C · least)) (tableOf := (encode C · least))]
  exact good

end Deployed
end Constructions.FlockTyped
