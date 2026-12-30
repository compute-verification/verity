module

public import security.Proofs.Examples.Transfer.RowBatch
public import security.Proofs.Examples.Transfer.LongErrors

/-! An approximate private task on the very same operand bits. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Transfer.LongDot.Shared.Example
open Verity Program Classical
open EdgeProducts (X Ports)

def required (f : Nat) := extra - (3*(45*64-1)*side + 9*f)
def loss (f : Nat) := (4*(45*64-1)*(tags*side) + 90*errors)*(terms*5) + 10*f
def needed (f : Nat) := retain*(terms*5) + required f - loss f

/-- The tolerance is a count of bits, relative to the size of the
    full unmasked vector. The percentage is relative to the cost of
    the checked product including recovery of the ordinary product. -/
theorem tolerances :
    cap * 114 < needed (extra / 1000) * 100 ∧
    cap * 110 < needed (extra / 100) * 100 ∧
    cap * 107 < needed (extra / 50) * 100 ∧
    cap * 102 < needed (extra / 32) * 100 ∧ cap < needed (extra / 26) := by decide

theorem tolerant {C : CircuitDescription BitOp} {xs : List (Bits inputBits)}
    {rs : List (V → Bool)} {as : List (Bits rate)} {bs : List (S → Bool)}
    (data : Uniform xs) (coins : Uniform rs) (a : Uniform as) (b : Uniform bs)
    (f : Nat) (room : C.computedGates.length < needed f)
    (key : Key) (inj : Function.Injective key) (feed : C.Gate → Ports V inputBits)
    (pin : J × S → C.Gate) (out : List Probe → Products → C.Gate) :
    let report := fun w => trace C feed X w ∘ pin
    let target := output (label grid) (Raw.port key)
    Task.Joint (pairs (pairs xs rs) (batches as bs)) (fun p => p.1.1)
      (fun p => ∀ z ∈ p.2, Batch.answer slots (report p.1) z = Batch.answer slots (target p.1) z)
      (fun p => trace C feed X p.1 ∘ out p.2)
      (fun x y => mismatches (Raw.terms tiles side terms) (Raw.target key x) y ≤ f) 2 (2^64) := by
  intro report target
  refine approximate_joint (K := required f) (a := 64) (f := f)
    (e := errors) (keep := retain)
    (check := fun w zs => ∀ z ∈ zs, Batch.answer slots (report w) z = Batch.answer slots (target w) z)
    target (tests (labels grid) (Raw.port key)) coins (by decide) (by decide)
    _ Raw.terms_unique ?_ (Raw.target key) ?_ ?_ feed pin out (batch_error a b report target)
  · rintro ⟨⟨i,j,k⟩,l⟩
    simp [Raw.terms,Positive.ids]
  · intro p read high
    have lower := Raw.approximate key data inj (a := 64) (f := f) (by decide) p read high
    unfold required extra cells
    omega
  unfold needed loss at room
  omega

end Verity.Transfer.LongDot.Shared.Example
