module

public import security.Proofs.Examples.Transfer.Five
public import security.Proofs.Examples.Transfer.ParityCircuit
public import security.Proofs.Examples.Transfer.Support
public import security.Proofs.Examples.Transfer.Populated

/-! One query with five bits per cell instead of six. Both the task
    and the verified computation fit individually. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Transfer.FiveExample
open Verity Program FullHash Salted Five InputComplexity

abbrev tiles := 2^32
abbrev columns := 2^13
abbrev widthQ := 2^39
abbrev n := widthQ*64
abbrev cap := tiles*(6*columns+8)
abbrev slack := cap-6*((tiles-10*45403)*columns)
abbrev cost := 2*tiles+(4*slack+64)
abbrev budget : Cost := ⟨1,2,cost,2*cost⟩
abbrev Tape' := Tape tiles columns
abbrev Target' := Target tiles columns
abbrev Hash := (Target' → Bool) → Bits 128

set_option exponentiation.threshold 46000 in
theorem tail : 2^64 * 1023^(45403+1) ≤ 1 * 1024^(45403+1) := by decide

theorem populated :
    ∃ (xs : List (Bits n)) (rs : List Tape') (hs : List Hash),
      Uniform xs ∧ Uniform rs ∧ Uniform hs ∧ 0 < (pairs (pairs xs rs) hs).length :=
  experiment (Bits n) Tape' Hash (fun _ => false) (fun _ _ => false) (fun _ _ => false)

theorem honest_accepts (row : Row tiles n) :
    ∃ C : CircuitDescription BitOp, C.computedGates.length ≤ cap ∧
    ∃ (feed : C.Gate → Port tiles columns n) (pin : Target' → C.Gate),
      ∀ (w : Draw tiles columns n) (H : Hash),
      H (trace C feed X w ∘ pin) = H (checked row w) := by
  obtain ⟨C,P,size,ok⟩ := honest tiles columns n row
  refine ⟨C,Nat.le_trans size (by decide),P.feed,P.pin ∘ pick,?_⟩
  intro w H
  have hi : trace C P.feed X w ∘ P.pin = T row w := ok w.1 w.2
  exact congrArg H ((congrArg (· ∘ pick) hi).trans (select_five row w))

theorem task_fits : raw ⟶[BitOp.eval,fun _ => True,cap] parity widthQ 64 := by
  obtain ⟨C,cost,f,r,eq⟩ := parity_alone widthQ 64
  exact ⟨C,Nat.le_trans cost (by decide),f,r,eq⟩

theorem end_to_end {C : CircuitDescription BitOp} (fits : C.computedGates.length ≤ cap)
    (row : Row tiles n) {xs : List (Bits n)} {rs : List Tape'} {hs : List Hash}
    (data : Uniform xs) (coins : Uniform rs) (tables : Uniform hs)
    (feed : Bits 128 → C.Gate → Port tiles columns n) (pin : Bits 128 → Target' → C.Gate)
    (output : Bits 128 → Fin 64 → C.Gate) (query : Draw tiles columns n → Target' → Bool)
    (before : ∀ z w, trace C (feed z) X w ∘ pin z = query w)
    (reply : Draw tiles columns n → Bits 128 → Bits 128) :
    Task.Joint (pairs (pairs xs rs) hs) (fun p => p.1.1)
      (fun p => reply p.1 (p.2 (query p.1)) = p.2 (checked row p.1))
      (fun p => let z := p.2 (query p.1)
                trace C (feed z) X p.1 ∘ output z)
      (fun x y => y = parity widthQ 64 x) (2^128+2^64) (2^64*2^128) := by
  have pos := List.length_pos_of_mem (data.full (fun _ => false))
  have ban := parity_raw (b := budget) (w := widthQ) (r := 64) data (by decide)
  have corr := vector_correspondence (C := C) (pairs xs rs) X (checked row)
    tables query reply feed pin before
  have answer := corr.joint (α := 1) (task := Prod.fst) output ban (fun z agree large =>
    (Five.transfer row (C := C) (feed := feed z) coins tail agree large).2
      (s := slack) pos (Nat.le_trans fits (by decide)) (by decide) (by decide)
      (by decide) (by decide) (output z))
  simpa only [Nat.max_self,Nat.one_mul] using answer

end Verity.Transfer.FiveExample
