module

public import evidence.Proofs.Examples.Price

@[expose] public section
set_option autoImplicit false
namespace Verity.Example.Price
open Learning
variable {Op : Nat → Type} {eval : ∀ {k}, Op k → Bits k → Bool}
  {d h r s B : Nat} {E : Trial d → Prop} {y : Trial d → Bits d}

/-- For a fractional allowance p/q, u unrestricted gates and n declared
    blocks bought for c units each. k can be smaller than c. Multiplying
    by q*c avoids rounding the price lower bound. -/
theorem priced {p q u n c k : Nat}
    (choice : Trial d → Bits s)
    (each : ∀ i, reconstructible eval (fun w => E w ∧ choice w = i) y
      (u+h) (r+k*n))
    (often : (trials d).length <
      2 * hits (trials d) (fun w => E w ∧ learned w.2 (predict (y w))))
    (capacity : k ≤ c) (allowance : q*u ≤ p*B) (full : u+c*n ≤ B) :
    q*c*d ≤ (q*k + (c-k)*p)*B + q*c*(h+r+2*s) := by
  have needed : d ≤ (u+k*n) + (h+r+2*s) := by
    have := branches_necessary choice each often
    omega
  have decompose : q*c*(u+k*n) = q*k*(u+c*n) + (c-k)*(q*u) := by
    rw [Nat.mul_add,Nat.mul_add,show q*c*u = q*(k+(c-k))*u by
      rw [Nat.add_sub_of_le capacity], Nat.mul_add,Nat.add_mul]
    ac_rfl
  calc
    q*c*d ≤ q*c*((u+k*n) + (h+r+2*s)) := Nat.mul_le_mul_left _ needed
    _ = q*k*(u+c*n) + (c-k)*(q*u) + q*c*(h+r+2*s) := by rw [Nat.mul_add,decompose]
    _ ≤ q*k*B + (c-k)*(p*B) + q*c*(h+r+2*s) :=
      Nat.add_le_add_right (Nat.add_le_add (Nat.mul_le_mul_left _ full)
        (Nat.mul_le_mul_left _ allowance)) _
    _ = (q*k + (c-k)*p)*B + q*c*(h+r+2*s) := by rw [Nat.add_mul,Nat.mul_assoc (c-k)]

#print axioms priced

/-- At arbitrary task dimension d, for the 5 percent policy with two
    useful bits per full 16-unit block. h permits more comparison gates,
    r more supplied bits and s bits of branch selection. -/
theorem scaling (choice : Trial d → Bits s)
    (each : ∀ i, reconstructible eval (fun w => E w ∧ choice w = i) y
      (free B + h) (r + 2 * blocks B))
    (often : (trials d).length <
      2 * hits (trials d) (fun w => E w ∧ learned w.2 (predict (y w)))) :
    160*d ≤ 27*B + 160*(h+r+2*s) := by
  have hcap := branches_necessary choice each often
  unfold blocks free at hcap
  have positive : B / 20 ≤ B := Nat.div_le_self ..
  omega

/-- Rounding the two budgets costs less than three bits of capacity. -/
theorem rounding (B : Nat) :
    160*(free B + 2*blocks B) ≤ 27*B ∧
    27*B < 160*(free B + 2*blocks B + 3) := by
  unfold blocks free
  have positive : B / 20 ≤ B := Nat.div_le_self ..
  omega

#print axioms scaling
#print axioms rounding
end Verity.Example.Price
