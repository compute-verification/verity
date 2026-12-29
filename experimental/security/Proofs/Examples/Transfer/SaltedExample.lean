import security.Proofs.Examples.Transfer.Support
import security.Proofs.Examples.Transfer.ParityCircuit
import security.Proofs.Examples.Transfer.Salted

/-! Full verification of salted binary products and a private parity task.
Each tile allows eight gates of reuse for the initial XORs. -/
set_option autoImplicit false
namespace Verity.Transfer.SaltedExample
open Verity Program InputComplexity FullHash Classical Salted
abbrev tiles := 1048576
abbrev columns := 4096
abbrev widthQ := 83886080
abbrev answers := 64
abbrev n := widthQ * answers
abbrev cap := tiles*(6*columns+8)
abbrev left := 16*tiles+699*(8*columns+2)
abbrev budget : Cost := ⟨columns*columns,2*columns,cap,2*(2*tiles+left)⟩
abbrev Tape' := Tape tiles columns
abbrev Target := Index tiles columns
abbrev Hash := (Target → Bool) → Bits 128
def Q (x : Bits n) (y : Bits answers) := y = parity widthQ answers x

theorem prohibited {xs : List (Bits n)} (data : Uniform xs) :
    Task.Hard xs (Within raw · budget) Q 1 (2^64) := by
  refine parity_prohibited (w := widthQ) (r := answers) id FullHash.flip
    (Sum.elim some (fun _ => none)) (fun i => FullHash.twice i)
    (fun _ _ => rfl) ?_ data (by decide)
  rintro i x (j|b) ne
  · have h : j ≠ i := by simpa using ne
    simp [raw,FullHash.flip,h]
  · rfl

theorem task_fits : raw ⟶[BitOp.eval,fun _ => True,cap] parity widthQ answers := by
  obtain ⟨C,cost,f,r,eq⟩ := parity_alone widthQ answers
  exact ⟨C,Nat.le_trans cost (by decide),f,r,eq⟩

theorem end_to_end {C : CircuitDescription BitOp} (fits : C.computedGates.length ≤ cap)
    (row : Row tiles n) {xs : List (Bits n)} {rs : List Tape'} {hs : List Hash}
    (data : Uniform xs) (coins : Uniform rs) (tables : Uniform hs)
    (P : Bits 128 → Prover C tiles columns n) (output : Bits 128 → Fin answers → C.Gate)
    (query : Draw tiles columns n → Target → Bool)
    (before : ∀ z w, (P z).answer w.1 w.2 = query w)
    (reply : Draw tiles columns n → Bits 128 → Bits 128) :
    Task.Joint (pairs (pairs xs rs) hs) (fun p => p.1.1)
      (fun p => reply p.1 (p.2 (query p.1)) = p.2 (T row p.1))
      (fun p => let z := p.2 (query p.1)
                (P z).trace p.1.1 p.1.2 ∘ output z)
      Q (2^128+2^64) (2^64*2^128) := by
  have pos := List.length_pos_of_mem (data.full (fun _ => false))
  have r := Salted.hash_everything (C := C) (B := left) row coins pos threshold
    (Nat.le_trans (Nat.add_le_add_right fits _) (by decide))
    (by decide : 1 ≤ budget.cLoc) (by decide : 2 ≤ budget.kLoc)
    (by decide) (by decide) (prohibited data) tables P output query before reply
  simpa only [Nat.one_mul] using r

end Verity.Transfer.SaltedExample
