module

public import security.Proofs.Examples.Transfer.RowExample
public import security.Proofs.Examples.Transfer.RawProducts
public import security.Proofs.Examples.Transfer.LongOutputs

/-! How much does it cost to obtain every unmasked scalar NAND
    alongside the checked product? Vary the very same operand bits
    for both problems. Compare the joint lower bound to an actual
    circuit producing everything, including the useful output. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Transfer.LongDot.Shared.Example
open Verity Program Classical InputComplexity
open EdgeProducts (X Ports)
open FullHash (raw wires)

abbrev inputBits := tiles*(2*(side*terms))
abbrev Key := Line tiles side terms → Fin inputBits
abbrev Products := Raw.Term tiles side terms
abbrev extra := cells*terms
abbrev threshold := retain*(terms*5) + (extra - 4*(11*64-1)*side)

theorem feasible :
    (∃ key : Key, Function.Injective key) ∧
    ∃ (xs : List (Bits inputBits)) (rs : List (V → Bool)),
      Uniform xs ∧ Uniform rs ∧ 0 < (pairs (pairs xs rs) (samples (rate*64))).length :=
  ⟨Raw.packed _ _ _,nonempty_draws _ (by decide)⟩

theorem unmasked (key : Key) :
    (@X V inputBits) ⟶[BitOp.eval,fun _ => True,extra] (fun w => Raw.target key w.1) := by
  have start : (@X V inputBits) ⟶[BitOp.eval,fun _ => True,0] (fun w => raw w.1) :=
    wires _ Sum.inl
  obtain ⟨C,le,f,r,ok⟩ := Raw.alone key
  have work : (fun w : EdgeProducts.Draw V inputBits => raw w.1)
      ⟶[BitOp.eval,fun _ => True,extra] (fun w => Raw.target key w.1) :=
    ⟨C,le,f,r,fun w _ => ok w.1 trivial⟩
  have all := Complexity.compose_direct BitOp.eval _ start work
  rwa [Nat.zero_add] at all

theorem both (key : Key) :
    (@X V inputBits) ⟶[BitOp.eval,fun _ => True,cap+extra]
      Complexity.joint (answer (label grid) (Raw.port key)) (fun w => Raw.target key w.1) := by
  exact Complexity.together BitOp.eval _ (honest _ _) (unmasked key)

/-- Relative to the cost of the checked product alone, 15% extra
    budget still gives joint success at most 2^(-63), and 20% suffices
    for both tasks with perfect success. -/
theorem interval : cap * 115 < threshold * 100 ∧ (cap+extra)*100 ≤ cap * 120 ∧
    100*threshold ≥ 96*(cap+extra) := by decide

theorem hard {xs : List (Bits inputBits)} (data : Uniform xs)
    (key : Key) (inj : Function.Injective key) {b : Cost}
    (localCap : b.kLoc ≤ 2) (total : b.kTot + 2*(4*(11*64-1)*side) < 2*extra) :
    Task.Hard xs (Within id · b) (fun x y => y = Raw.target key x) 1 (2^64) :=
  Raw.hard key data inj (by decide) localCap total

theorem joint {C : CircuitDescription BitOp} {xs : List (Bits inputBits)} {rs : List (V → Bool)}
    (data : Uniform xs) (coins : Uniform rs) (room : C.computedGates.length < threshold)
    (key : Key) (inj : Function.Injective key) (feed : C.Gate → Ports V inputBits)
    (pin : J × Slot terms → C.Gate) (out : Sample → Products → C.Gate) :
    let fail := wrong (output (label grid) (Raw.port key)) (fun w => trace C feed X w ∘ pin)
    Task.Joint (pairs (pairs xs rs) (samples (rate*64))) (fun p => p.1.1)
      (fun p => ∀ i ∈ p.2.1, fail p.1 i ≠ true)
      (fun p => trace C feed X p.1 ∘ out p.2) (fun x y => y = Raw.target key x)
      2 (2^64) :=
  sampled_outputs (r := rate) (e := errors) (keep := retain) (d := 89*64-1)
    (output (label grid) (Raw.port key)) (tests (labels grid) (Raw.port key))
    (by decide) coins (by decide) (by decide) (by decide) (by decide) (by decide)
    (Raw.sources key data inj (by decide)) room feed pin out

end Verity.Transfer.LongDot.Shared.Example
