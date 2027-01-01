module

public import constructions.FlockTyped.ReplyChecks

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity.Circuit
open Shape (axis)

def slotSource (width used free slot j : Nat) : (Fin width ⊕ Fin 1) ⊕ Fin 1 :=
  if j < free then
    if h' : j < width ∧ j < used then .inl (.inl ⟨j,h'.1⟩)
    else .inl (.inr 0)
  else if slot.testBit (j-free) then .inr 0 else .inl (.inr 0)

/-- A slot fixes the high bits. The challenge supplies the low bits,
zero-extended beyond the portion read by the verifier. -/
def slotAddress (width used depth free slot : Nat) :
    Program BoolGate (axis width) (axis depth) :=
  .let (Frame.verdict _ false) (.id _)
    (.let (Frame.verdict _ true) (.id _)
      (.ret (.ofFn fun j =>
        slotSource width used free slot j.val)))

theorem slotAddress_eq {width used : Nat} (depth free slot low : Nat) (x : Fin width → Bool)
    (size : used ≤ width) (bound : low < 2^used)
    (bits : ∀ i : Fin width, i.val < used → x i = low.testBit i.val) :
    (slotAddress width used depth free slot).run @BoolGate.eval id x =
      fun j => ((slot <<< free) ||| low % 2^free).testBit j.val := by
  funext j
  simp only [slotAddress, slotSource, Program.run_let, Program.run_ret, Program.feed,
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

abbrev ChallengeWords (q width : Nat) := Shape.prod (axis q) (axis width)

def slotAddresses (q width used depth : Nat) (slots : Fin q → Nat × Nat) :
    Program BoolGate (ChallengeWords q width) (Shape.prod (axis q) ((axis 1).sum (axis depth))) :=
  .let (Frame.verdict _ false) (.id _)
    (.let (Frame.verdict _ true) (.id _)
      (.ret (.ofFn fun (i,t) => match t with
        | .inl _ => .inr 0
        | .inr j => Sum.map (Sum.map (fun b => (i,b)) id) id
            (slotSource width used (slots i).1 (slots i).2 j.val))))

theorem slotAddresses_eq (q width used depth : Nat) (slots : Fin q → Nat × Nat)
    (x : (ChallengeWords q width).Pos → Bool) (i : Fin q) :
    (fun t => (slotAddresses q width used depth slots).run @BoolGate.eval id x (i,t)) =
      Sum.elim (fun _ => true)
        ((slotAddress width used depth (slots i).1 (slots i).2).run @BoolGate.eval id
          (fun b => x (i,b))) := by
  funext t
  simp only [slotAddresses, slotAddress, Program.run_let, Program.run_ret, Program.feed,
    Function.comp_apply, Wiring.get_ofFn]
  cases t with
  | inl => exact Frame.verdict_eq _ _ _
  | inr j =>
    simp only [Sum.elim_inr, Function.comp_apply, Wiring.get_ofFn]
    rcases slotSource width used (slots i).1 (slots i).2 j.val with (b|b)|b
    · rfl
    · have : b = 0 := Subsingleton.elim _ _
      subst b
      simp [Frame.verdict_eq]
    · have : b = 0 := Subsingleton.elim _ _
      subst b
      simp [Frame.verdict_eq]

end Constructions.FlockTyped
