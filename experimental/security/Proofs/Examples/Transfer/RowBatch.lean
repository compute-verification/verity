module

public import security.Proofs.Examples.Transfer.RowJoint
public import security.Proofs.Transfer.Batch
public import security.Proofs.Transfer.Offsets

/-! Apply the very same transfer with one answer bit per batch.
    These are oracle answers about a fixed report. -/

@[expose] public section
set_option backward.privateInPublic true
set_option backward.privateInPublic.warn false
set_option autoImplicit false
set_option exponentiation.threshold 333
namespace Verity.Transfer.LongDot.Shared.Example
open Verity Program Classical SPOT
open EdgeProducts (X Ports)
open Positive (ids length_ids)

abbrev S := Slot terms
abbrev Probe := Batch.Query J S rate
def slots := pairs (List.finRange terms) (List.finRange 5)

private def mask {n : Nat} (x y : Fin (2^n)) : Fin (2^n) :=
  ⟨x.val ^^^ y.val,Nat.xor_lt_two_pow x.isLt y.isLt⟩

private theorem twice {n : Nat} (x y : Fin (2^n)) : mask x (mask x y) = y :=
  Fin.ext (by simp [mask,← Nat.xor_assoc])

def offset (x y : J) : J :=
  (mask x.1 y.1,mask x.2.1 y.2.1,mask x.2.2 y.2.2)

def indices := Offsets.samples (ids tiles side) offset 15

theorem covers (p : J → Bool) (bad : errors < (ids tiles side).countP p) :
    2 * hits indices (fun xs => ∀ i ∈ xs, p i ≠ true) ≤ indices.length := by
  have u : Uniform (ids tiles side) := ⟨Positive.distinct_ids,fun _ =>
    pairs_mem.mpr ⟨List.mem_finRange _,pairs_mem.mpr ⟨List.mem_finRange _,List.mem_finRange _⟩⟩⟩
  have perm (x : J) : ((ids tiles side).map (offset x)).Perm (ids tiles side) := by
    apply u.perm
    intro y
    simp only [offset,twice]
  have comm (x y : J) : offset x y = offset y x := by
    simp [offset,mask,Nat.xor_comm]
  refine Offsets.coverage (fun x => ?_) perm p (by rw [length_ids]; decide) ?_
  · rw [show (fun u => offset u x) = offset x from funext (fun u => comm u x)]
    exact perm x
  rw [length_ids]
  exact Nat.le_trans (show tiles*(side*side) ≤ 2^15*(errors+1) by decide)
    (Nat.mul_le_mul_left _ bad)

def batches (as : List (Bits rate)) (bs : List (S → Bool)) :=
  draws (Batch.queries indices as bs) 333

theorem populated_batches :
    ∃ (as : List (Bits rate)) (bs : List (S → Bool)),
      Uniform as ∧ Uniform bs ∧ 0 < (batches as bs).length := by
  obtain ⟨as,a⟩ := FullHash.exists_uniform (Bits rate)
  obtain ⟨bs,b⟩ := FullHash.exists_uniform (S → Bool)
  have x : 0 < as.length := List.length_pos_of_mem (a.full (fun _ => false))
  have y : 0 < bs.length := List.length_pos_of_mem (b.full (fun _ => false))
  refine ⟨as,bs,a,b,?_⟩
  unfold batches Batch.queries indices
  rw [draws_length,pairs_length,pairs_length,Offsets.length,length_ids]
  exact Nat.pow_pos (Nat.mul_pos (Nat.pow_pos (by decide)) (Nat.mul_pos x y))

/-- One 49-bit origin and 15 offsets per query. One mask bit per
    sampled cell, one per slot and one answer bit. -/
theorem traffic :
    333*rate = 10911744 ∧
    333*(16*49+rate+terms*5+1) = 11599389 ∧
    240*(333*(16*49+rate+terms*5+1)) ≤ rate*64*(49+terms*5) := by decide

theorem batch_error {W : Type}
    {as : List (Bits rate)} {bs : List (S → Bool)} {h : Nat}
    (a : Uniform as) (b : Uniform bs)
    (report target : EdgeProducts.Draw W h → J × S → Bool)
    {draws : List (EdgeProducts.Draw W h)} :
    AcceptedOutside draws (batches as bs)
      (fun w zs => ∀ z ∈ zs, Batch.answer slots (report w) z = Batch.answer slots (target w) z)
      (fun _ => id)
      (fun _ w => ¬errors < (ids tiles side).countP (wrong target report w)) 1 (2^64) := by
  refine Batch.audit (h := 64) (e := errors) (n := 333) a b
    (ids tiles side) indices (fun _ h => Offsets.size h) covers
    slots (pairs_unique (List.nodup_finRange _) (List.nodup_finRange _))
    (fun _ => pairs_mem.mpr ⟨List.mem_finRange _,List.mem_finRange _⟩) report target (wrong target report) ?_
    (by decide)
  intro w i bad
  obtain ⟨j,_,h⟩ := List.any_eq_true.mp bad
  exact ⟨j,of_decide_eq_true h⟩

theorem batched {C : CircuitDescription BitOp} {xs : List (Bits inputBits)}
    {rs : List (V → Bool)} {as : List (Bits rate)} {bs : List (S → Bool)}
    (data : Uniform xs) (coins : Uniform rs) (a : Uniform as) (b : Uniform bs)
    (room : C.computedGates.length < threshold)
    (key : Key) (inj : Function.Injective key) (feed : C.Gate → Ports V inputBits)
    (pin : J × S → C.Gate) (out : List Probe → Products → C.Gate) :
    let report := fun w => trace C feed X w ∘ pin
    let target := output (label grid) (Raw.port key)
    Task.Joint (pairs (pairs xs rs) (batches as bs)) (fun p => p.1.1)
      (fun p => ∀ z ∈ p.2, Batch.answer slots (report p.1) z = Batch.answer slots (target p.1) z)
      (fun p => trace C feed X p.1 ∘ out p.2) (fun x y => y = Raw.target key x)
      2 (2^64) := by
  intro report target
  refine audited_outputs (e := errors) (keep := retain) (d := 89*64-1) (a := 64)
    (check := fun w zs => ∀ z ∈ zs, Batch.answer slots (report w) z = Batch.answer slots (target w) z)
    target (tests (labels grid) (Raw.port key)) (by decide) coins (by decide) (by decide)
    (Raw.sources key data inj (by decide)) room feed pin out ?_
  exact batch_error a b report target

end Verity.Transfer.LongDot.Shared.Example
