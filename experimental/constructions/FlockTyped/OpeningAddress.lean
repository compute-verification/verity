module

public import constructions.FlockTyped.ReplyChecks

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity.Circuit
open Shape (axis)

/-- A slot fixes the high bits. The challenge supplies the low bits,
zero-extended beyond the portion read by the verifier. -/
def slotAddress (width used depth free slot : Nat) :
    Program BoolGate (axis width) (axis depth) :=
  .let (Frame.verdict _ false) (.id _)
    (.let (Frame.verdict _ true) (.id _)
      (.ret (.ofFn fun j =>
        if j.val < free then
          if h' : j.val < width ∧ j.val < used then .inl (.inl ⟨j.val,h'.1⟩)
          else .inl (.inr 0)
        else if slot.testBit (j.val-free) then .inr 0 else .inl (.inr 0))))

theorem slotAddress_eq {width used : Nat} (depth free slot low : Nat) (x : Fin width → Bool)
    (size : used ≤ width) (bound : low < 2^used)
    (bits : ∀ i : Fin width, i.val < used → x i = low.testBit i.val) :
    (slotAddress width used depth free slot).run @BoolGate.eval id x =
      fun j => ((slot <<< free) ||| low % 2^free).testBit j.val := by
  funext j
  simp only [slotAddress, Program.run_let, Program.run_ret, Program.feed,
    Function.comp_apply, Wiring.get_ofFn, Nat.testBit_or, Nat.testBit_mod_two_pow,
    Nat.testBit_shiftLeft]
  by_cases h : j.val < free
  · by_cases r : j.val < used
    · simp [h, Nat.not_le.mpr h, r, show j.val < width by omega]
      exact bits ⟨j.val,by omega⟩ r
    · have z := Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le bound
        (Nat.pow_le_pow_right (by decide) (Nat.le_of_not_gt r)))
      simp [h, Nat.not_le.mpr h, r, z, Frame.verdict_eq]
  · cases slot.testBit (j.val-free) <;>
      simp [h, Nat.le_of_not_gt h, Frame.verdict_eq]

end Constructions.FlockTyped
