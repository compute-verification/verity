module

public import security.Proofs.Examples.Transfer.RowJoint
public import security.Proofs.Transfer.Inspections

/-! At the example's tolerance the least worst-case read count is
    determined to within 64 cells even allowing adaptive inspection. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Transfer.LongDot.Shared.Example
open Verity Security SPOT Program Classical
open Positive (ids length_ids)
open Inspections

set_option exponentiation.threshold 23000
private theorem lo : (32767:Nat)^22712 < 2*32766^22712 := by decide

private theorem hi : 2*(32767:Nat)^22713 ≤ 32768^22713 := by decide

/-- The inspection tape may also specify which combination of the
    selected cells to check. Only the reads on the correct table
    are needed. Every admissible error set must be tested. -/
theorem reads_needed {R : Type} {rs : List R} (pos : 0 < rs.length)
    (reads : R → List J) (pass : List J → R → Prop)
    (same : ∀ S ∈ subsets (errors+1) (ids tiles side),
      ∀ r ∈ rs, (∀ i ∈ S, i ∉ reads r) → pass S r)
    (risk : ∀ S ∈ subsets (errors+1) (ids tiles side), 2^64 * hits rs (pass S) ≤ rs.length) :
    ∃ r ∈ rs, 1453568 < (reads r).length := by
  apply byContradiction
  intro h
  have limit : ∀ r ∈ rs, (reads r).length ≤ 22712*64 :=
    fun r hr => Nat.le_of_not_gt fun ht => h ⟨r,hr,ht⟩
  have req := necessary (a := 1) (b := 2^64) Positive.distinct_ids pos reads limit pass same
    (fun S hs => by rw [Nat.one_mul]; exact risk _ hs)
  rw [length_ids,Nat.one_mul] at req
  exact Nat.not_lt_of_ge req (too_few (r := 32766) (c := 22712) (h := 64)
    (by decide) (by decide) lo (by decide))

/-- Sampling with replacement needs only 1,453,632 exact checks. -/
theorem sufficient :
    Coverage (allChildren (fun _ : J => 1)) (draws (ids tiles side) (22713*64)) [()]
      (fun M => errors < (ids tiles side).countP M) ⟨1,2^64⟩ := by
  exact Inspections.coverage (r := 32768) (e := errors) (c := 22713) (h := 64)
    (ids tiles side) (by rw [length_ids]; decide) (by decide) (by decide)
    (by rw [length_ids]; decide) hi

open EdgeProducts (X Ports)

theorem fewer_reads {C : CircuitDescription BitOp} {xs : List (Bits inputBits)} {rs : List (V → Bool)}
    (data : Uniform xs) (coins : Uniform rs) (room : C.computedGates.length < threshold)
    (key : Key) (inj : Function.Injective key) (feed : C.Gate → Ports V inputBits)
    (pin : J × Slot terms → C.Gate) (out : Sample → Products → C.Gate) :
    let fail := wrong (output (label grid) (Raw.port key)) (fun w => trace C feed X w ∘ pin)
    Task.Joint (pairs (pairs xs rs) (samples (22713*64))) (fun p => p.1.1)
      (fun p => ∀ i ∈ p.2.1, fail p.1 i ≠ true)
      (fun p => trace C feed X p.1 ∘ out p.2) (fun x y => y = Raw.target key x)
      2 (2^64) := by
  intro fail
  exact audited_outputs (e := errors) (keep := retain) (d := 89*64-1) (a := 64)
    (output (label grid) (Raw.port key)) (tests (labels grid) (Raw.port key))
    (by decide) coins (by decide) (by decide)
    (Raw.sources key data inj (by decide)) room feed pin out
    (audit_from_coverage sufficient fail)

end Verity.Transfer.LongDot.Shared.Example
