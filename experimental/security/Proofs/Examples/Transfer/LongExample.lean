module

public import security.Proofs.Examples.Transfer.LongTransfer
public import security.Proofs.Examples.Transfer.Support
public import security.Proofs.Examples.Transfer.ParityCircuit
public import security.Proofs.Examples.Transfer.Populated

/-! An existence result with 128 terms per dot product. The very large
    parameters expose the losses from certifying whole groups. The
    task fits alone. So does the reference computation. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Transfer.LongDot
open Verity Program InputComplexity Classical SPOT
open EdgeProducts (X Draw Ports)
open FullHash (raw parity parity_alone exists_uniform)

theorem nonempty_draws {V : Type} [FullHash.Listed V] {size t m : Nat} (k : Nat)
    (pos : 0 < t*(m*m)) : ∃ (xs : List (Bits size)) (rs : List (V → Bool)),
    Uniform xs ∧ Uniform rs ∧ 0 < (pairs (pairs xs rs) (pairs (draws (Positive.ids t m) k) [()])).length := by
  obtain ⟨xs,data⟩ := exists_uniform (Bits size)
  obtain ⟨rs,coins⟩ := exists_uniform (V → Bool)
  refine ⟨xs,rs,data,coins,?_⟩
  simp only [pairs_length,draws_length,Positive.length_ids]
  apply Nat.mul_pos (Nat.mul_pos (List.length_pos_of_mem (data.full (fun _ => false)))
    (List.length_pos_of_mem (coins.full (fun _ => false))))
  have positive (a : Nat) : 0 < (t*(m*m))^a * [()].length :=
    Nat.mul_pos (Nat.pow_pos pos) (by decide)
  exact positive k

namespace Example

abbrev tiles := 2^31
abbrev side := 2^18
abbrev terms := 128
abbrev cells := tiles*(side*side)
abbrev widthQ := cells
abbrev count := 128
abbrev size := widthQ * count
abbrev cap := 4*(tiles*(2*(side*terms)))+terms*(5*cells)
abbrev errors := cells/2^24
abbrev retain := cells - (2*(89*64-1)*(side*side) + 256*errors)
abbrev slack := cap - retain*(terms*5)
abbrev work := slack+terms*5*(2*slack+count)
abbrev V := Coin tiles side terms
abbrev J := Cell tiles side
abbrev Sample := List J × Unit

def samples (k : Nat) := pairs (draws (Positive.ids tiles side) k) [()]

theorem populated (k : Nat) : ∃ (xs : List (Bits size)) (rs : List (V → Bool)),
    Uniform xs ∧ Uniform rs ∧ 0 < (pairs (pairs xs rs) (samples k)).length :=
  nonempty_draws k (by decide)

theorem fits (port : Layout tiles side terms size) :
    (@X V size) ⟶[BitOp.eval,fun _ => True,cap] T port := honest port

theorem task_fits : raw ⟶[BitOp.eval,fun _ => True,cap] parity widthQ count := by
  obtain ⟨C,cost,f,r,eq⟩ := parity_alone widthQ count
  exact ⟨C,Nat.le_trans cost (by decide),f,r,eq⟩

theorem security {C : CircuitDescription BitOp} {xs : List (Bits size)} {rs : List (V → Bool)}
    (data : Uniform xs) (coins : Uniform rs)
    (fits : C.computedGates.length ≤ cap)
    (port : Layout tiles side terms size) (feed : C.Gate → Ports V size)
    (pin : J × Slot terms → C.Gate) (out : Sample → Fin count → C.Gate) :
    let fail := wrong (T port) (fun w => trace C feed X w ∘ pin)
    Task.Joint (pairs (pairs xs rs) (samples (2^24*64))) (fun p => p.1.1)
      (fun p => ∀ i ∈ p.2.1, fail p.1 i ≠ true)
      (fun p => trace C feed X p.1 ∘ out p.2) (fun x y => y = parity widthQ count x)
      2 (2^64) := by
  have hard := parity_partial (b := ⟨1,2,work,2*work⟩) (w := widthQ) (r := count)
    (h := 64) data (by decide) (by decide)
  exact sampled_security (r := 2^24) (e := errors) (keep := retain) (s := slack)
    (d := 89*64-1) (T port) (independent port) (by decide) coins (by decide) (by decide) (by decide) (by decide)
    (by decide) (Nat.le_trans fits (by decide))
    (.inl ⟨by decide,by decide,Nat.le_refl _,Nat.le_refl _⟩) hard feed pin out

abbrev loose := cells - (2*(89*64-1)*(side*side) + 256*(cells/8192))
abbrev rest := cap - loose*(terms*5)

/-- Changing only the comparison proof permits 2048 times fewer
    samples for this task. One block can use the full gate budget.
    Counting the external inputs alone still rules out the parities. -/
theorem fewer_samples {C : CircuitDescription BitOp} {xs : List (Bits size)} {rs : List (V → Bool)}
    (data : Uniform xs) (coins : Uniform rs)
    (fits : C.computedGates.length ≤ cap)
    (port : Layout tiles side terms size) (feed : C.Gate → Ports V size)
    (pin : J × Slot terms → C.Gate) (out : Sample → Fin count → C.Gate) :
    let fail := wrong (T port) (fun w => trace C feed X w ∘ pin)
    Task.Joint (pairs (pairs xs rs) (samples (8192*64))) (fun p => p.1.1)
      (fun p => ∀ i ∈ p.2.1, fail p.1 i ≠ true)
      (fun p => trace C feed X p.1 ∘ out p.2) (fun x y => y = parity widthQ count x)
      2 (2^64) := by
  have hard := parity_partial (b := ⟨cap,2*rest,cap,2*rest⟩) (w := widthQ) (r := count)
    (h := 64) data (by decide) (by decide)
  exact sampled_security (r := 8192) (e := cells/8192) (keep := loose) (s := rest)
    (d := 89*64-1) (T port) (independent port) (by decide) coins (by decide) (by decide) (by decide) (by decide)
    (by decide) (Nat.le_trans fits (by decide))
    (.inr ⟨by decide,Nat.le_refl _,by decide,Nat.le_refl _⟩) hard feed pin out

end Example
end Verity.Transfer.LongDot
