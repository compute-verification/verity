module

public import security.Proofs.Examples.Transfer.RowCost
public import security.Proofs.Examples.Transfer.RowTests
public import security.Proofs.Examples.Transfer.LongExample
public import security.Proofs.Transfer.Reuse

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
abbrev retained (r : Nat) := cells - (2*4*(89*64-1)*(tags*side) + 256*(cells/r))
abbrev retain := retained rate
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

/-- With 64r cell checks, allow s further gates. The selected outputs
    use at most s + count inputs. The parity bound also allows count
    raw outputs, and requires the resulting inequality to be strict. -/
abbrev slack := (count-64+1)*widthQ - 2*count - 1
abbrev gateLimit (r : Nat) := retained r * (terms*5) + slack

theorem regimes : cap ≤ gateLimit 4096 ∧ 105*cap/100 ≤ gateLimit rate := by decide

theorem report_credit {W I : Type} {data : W → I → Bool} {report : W → J × Slot terms → Bool}
    {ws : List W} {L Δ num den g : Nat} {E : W → Prop}
    (reuse : LimitedReuse data report Δ) (hard : SizeLowerBound ws data report L num den)
    (large : num * ws.length < den * hits ws E) (run : Size data report g E) :
    L-Δ ≤ cells*(terms*5) := by
  let js := pairs (Positive.ids tiles side) (pairs (List.finRange terms) (List.finRange 5))
  have h := reuse.credit_le_width hard large run js (by
    rintro ⟨⟨_,_,_⟩,_,_⟩
    simp [js,Positive.ids])
  simpa only [js,pairs_length,Positive.length_ids,List.length_finRange] using h

/-- At the new gate limit, even a perfect report with zero reproduction
    cost cannot fit the parity test using the generic k₀ + 2B estimate.
    This compares sufficient bounds, without claiming optimality. -/
theorem comparison {W I : Type} {data : W → I → Bool} {report : W → J × Slot terms → Bool}
    {ws : List W} {L Δ B k₀ num den g : Nat} {E : W → Prop}
    (reuse : LimitedReuse data report Δ) (hard : SizeLowerBound ws data report L num den)
    (large : num * ws.length < den * hits ws E) (run : Size data report g E)
    (room : gateLimit rate + Δ ≤ L+B) :
    (count-64+1)*widthQ ≤ k₀+2*B ∧ 100*(slack+count) ≤ 62*(k₀+2*B) := by
  have width := report_credit reuse hard large run
  have floor : 2*(gateLimit rate - cells*(terms*5)) ≤ k₀+2*B := by omega
  exact ⟨Nat.le_trans (by decide) floor,
    Nat.le_trans (by decide) (Nat.mul_le_mul_left 62 floor)⟩

theorem security {r : Nat} (enough : 4096 ≤ r)
    {C : CircuitDescription BitOp} {xs : List (Bits size)} {rs : List (V → Bool)}
    (data : Uniform xs) (coins : Uniform rs)
    (fits : C.computedGates.length ≤ gateLimit r)
    (port : Layout tiles side terms size) (feed : C.Gate → Ports V size)
    (pin : J × Slot terms → C.Gate) (out : Sample → Fin count → C.Gate) :
    let fail := wrong (output (label grid) port) (fun w => trace C feed X w ∘ pin)
    Task.Joint (pairs (pairs xs rs) (samples (r*64))) (fun p => p.1.1)
      (fun p => ∀ i ∈ p.2.1, fail p.1 i ≠ true)
      (fun p => trace C feed X p.1 ∘ out p.2) (fun x y => y = FullHash.parity widthQ count x)
      2 (2^64) := by
  have hard := parity_partial (b := ⟨gateLimit r,slack+count,gateLimit r,slack+count⟩)
    (w := widthQ) (r := count)
    (h := 64) data (by decide) (show slack+count+count < (count-64+1)*widthQ by decide)
  have loss : 2*4*(89*64-1)*(tags*side) + 256*(cells/r) ≤ cells :=
    Nat.le_trans (Nat.add_le_add_left (Nat.mul_le_mul_left 256
      (Nat.div_le_div_left enough (by decide))) _) (by decide)
  have keep : retained r + 2*4*(89*64-1)*(tags*side) + 256*(cells/r) ≤ cells := by
    unfold retained
    omega
  exact sampled_security (r := r) (e := cells/r) (keep := retained r) (s := slack)
    (d := 89*64-1) (output (label grid) port) (tests (labels grid) port)
    (by decide) coins (by decide) (by decide) keep (by decide)
    (Nat.le_of_lt (Nat.lt_mul_div_succ _ (by omega))) fits
    (.inr ⟨Nat.le_refl _,Nat.min_le_right _ _,Nat.le_refl _,Nat.min_le_right _ _⟩)
    hard feed pin out

end Verity.Transfer.LongDot.Shared.Example
