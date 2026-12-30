module

public import security.Proofs.Examples.Transfer.RowCost
public import security.Proofs.Examples.Transfer.RowTests
public import security.Proofs.Examples.Transfer.LongExample

/-! A single budget pays for the report and ordinary product.
    All four smaller products, final corrections and inputs to
    the mask expansion are included. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Transfer.LongDot.Shared.Example
open Verity Program InputComplexity Classical SPOT
open EdgeProducts (X Draw Ports)
open FullHash (raw parity_alone)

abbrev tiles := 2^13
abbrev side := 2^18
abbrev terms := 256
abbrev tags := 512
abbrev rate := 2^15
abbrev cells := tiles*(side*side)
abbrev widthQ := 2*cells
abbrev count := 128
abbrev size := widthQ * count
abbrev cap := cost tiles side terms tags
abbrev errors := cells/rate
abbrev retain := cells - (2*4*(89*64-1)*(tags*side) + 256*errors)
abbrev slack := cap - retain*(terms*5)
abbrev V := Source tiles terms tags
abbrev J := Cell tiles side
abbrev Sample := List J × Unit

def samples (k : Nat) := pairs (draws (Positive.ids tiles side) k) [()]

theorem populated (k : Nat) : ∃ (xs : List (Bits size)) (rs : List (V → Bool)),
    Uniform xs ∧ Uniform rs ∧ 0 < (pairs (pairs xs rs) (samples k)).length :=
  nonempty_draws k (by decide)

theorem grid : side ≤ tags*tags := by decide

/-- One matrix uses fewer than one fresh bit per 130,000 cells. -/
theorem seed : 130000 * (4*tags*(terms+1)) < side*side := by decide

theorem fits (port : Layout tiles side terms size) :
    (@X V size) ⟶[BitOp.eval,fun _ => True,cap] answer (label grid) port := honest _ port

theorem task_fits : raw ⟶[BitOp.eval,fun _ => True,cap] FullHash.parity widthQ count := by
  obtain ⟨C,cost,f,r,eq⟩ := parity_alone widthQ count
  exact ⟨C,Nat.le_trans cost (by decide),f,r,eq⟩

/-- Over 95% of the entire cap, conditional on frequent agreement. -/
theorem fraction : 95 * cap ≤ 100 * (retain * (terms * 5)) := by decide

theorem security {C : CircuitDescription BitOp} {xs : List (Bits size)} {rs : List (V → Bool)}
    (data : Uniform xs) (coins : Uniform rs)
    (fits : C.computedGates.length ≤ cap)
    (port : Layout tiles side terms size) (feed : C.Gate → Ports V size)
    (pin : J × Slot terms → C.Gate) (out : Sample → Fin count → C.Gate) :
    let fail := wrong (output (label grid) port) (fun w => trace C feed X w ∘ pin)
    Task.Joint (pairs (pairs xs rs) (samples (rate*64))) (fun p => p.1.1)
      (fun p => ∀ i ∈ p.2.1, fail p.1 i ≠ true)
      (fun p => trace C feed X p.1 ∘ out p.2) (fun x y => y = FullHash.parity widthQ count x)
      2 (2^64) := by
  have hard := parity_partial (b := ⟨cap,2*slack,cap,2*slack⟩) (w := widthQ) (r := count)
    (h := 64) data (by decide) (by decide)
  exact sampled_security (r := rate) (e := errors) (keep := retain) (s := slack)
    (d := 89*64-1) (output (label grid) port) (tests (labels grid) port)
    (by decide) coins (by decide) (by decide) (by decide) (by decide) (by decide)
    (Nat.le_trans fits (by decide))
    (.inr ⟨by decide,Nat.le_refl _,by decide,Nat.le_refl _⟩) hard feed pin out

end Verity.Transfer.LongDot.Shared.Example
