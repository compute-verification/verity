import security.Proofs.Accounting.Compute.Sampling
import security.Proofs.Protocols.Circuit

/-! The circuit argument as the base of two-stage SPOT. -/
set_option autoImplicit false
namespace Verity.Compute
open Security PoUW
variable {Block Pos : Type} {Op : Nat → Type} {Blind : Type} {width : Nat}

open Classical in
/-- The reference for one refinement: the stage-one assignment on the
    parent's boundary and the stage-two assignment elsewhere. -/
noncomputable def refine (D : CircuitDescription Op) (parent : D.Gate → Prop) (first second : D.Trace) : D.Trace :=
  fun g => if D.boundary parent g then first g else second g

/-- Two-stage SPOT over the circuit argument. Fix an assignment for
    stage one before the first challenge and one for each refinement
    before the second. For sample w and needed block j the verifier
    selects the statement whose claimed gates are exactly the sampled
    child and whose ports are `ports w j`. A sample is exceptional when it
    is accepted and yet, for some needed block, no witness of that
    statement follows the references: the argument's extraction failed,
    or a witness read a port differently. In the second case that witness
    and any other of a statement sharing the port's commitment are a
    collision (`Holds.collision`). -/
theorem two_stage_argument (b : Batch Pos Block) (t : Target)
    (check : sufficient b.positions.length b.children t = true)
    (D : CircuitDescription Op) (eval : ∀ {n}, Op n → Bits n → Bool)
    (commit : Commitment Blind width)
    (parent : Block → D.Gate → Prop) (child : Block → Fin b.children → D.Gate → Prop)
    (cover : ∀ j g, parent j g ↔ ∃ k, child j k g)
    (apart : ∀ j k l g, child j k g → child j l g → k = l)
    (first : D.Trace) (second : Pos → Block → D.Trace)
    (M : Block → Bool) (bad : ∀ j, M j = true ↔ incorrect D eval (fun g => some (first g)) parent j)
    (one : Pos × Fin b.children → Prop)
    (ports : Pos × Fin b.children → Block → Ports D.Gate width)
    (ported : ∀ w j g, D.boundary (child j w.2) g → ∃ p ∈ ports w j, g ∈ p.1.gates) :
    t.budget ≤ (credited b.positions b.needs M).length + t.residual ∨
      hits b.samples one ≤ t.maxUndetected + hits b.samples fun w => one w ∧ ∃ j ∈ b.needs w.1,
        ¬∃ a : (⟨child j w.2, ports w j⟩ : CircuitStatement D commit).Witness,
          CircuitStatement.Holds _ eval a ∧
            CircuitStatement.Follows _ a (refine D (parent j) first (second w.1 j)) := by
  refine two_stage b t check D eval (fun g => some (first g)) parent child cover apart
    (fun i j g => some (refine D (parent j) first (second i j) g)) (fun i j _ g edge => ?_) M bad one _
    fun w accepted fine j needed => ?_
  · simp [refine, edge]
  · obtain ⟨a, holds, follows⟩ := Classical.not_not.mp fun none => fine ⟨accepted, j, needed, none⟩
    refine holds.locally_correct follows fun g edge => ?_
    obtain ⟨p, mem, inPort⟩ := ported w j g edge
    obtain ⟨i, rfl⟩ := List.get_of_mem mem
    exact ⟨i, inPort⟩

end Verity.Compute
