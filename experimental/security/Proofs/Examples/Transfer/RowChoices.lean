module

public import security.Proofs.Transfer.Choices
public import security.Proofs.Examples.Transfer.RowBatch

/-! Vary the prover circuit with the inspection and with the original
    input. Count distinct accepted tables on the first axis and
    distinct circuits on the second. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Transfer.LongDot.Shared.Example
open Verity Program Classical SPOT Accounting
open EdgeProducts (X Draw)

abbrev Table := J × S → Bool

def passes (key : Key) (w : Draw V inputBits) (zs : List Probe) (r : Table) :=
  ∀ z ∈ zs, Batch.answer slots r z =
    Batch.answer slots (output (label grid) (Raw.port key) w) z

private theorem singleton {W Z : Type} {zs : List Z} {w : W} {n : Nat}
    {ok : W → Z → Prop} {g : W → Prop}
    (audit : AcceptedOutside [w] zs ok (fun _ => id) (fun _ => g) 1 n) :
    n * hits zs (fun z => ok w z ∧ ¬g w) ≤ 1 * zs.length := by
  unfold AcceptedOutside at audit
  simpa only [pairs_length,List.length_singleton,Nat.one_mul,count_rows,List.map_cons,
      List.map_nil,List.sum_cons,List.sum_nil,Nat.add_zero] using audit

theorem changing {I : Type} {m n : Nat}
    {xs : List (Bits inputBits)} {rs : List (V → Bool)}
    {as : List (Bits rate)} {bs : List (S → Bool)}
    (data : Uniform xs) (coins : Uniform rs) (a : Uniform as) (b : Uniform bs)
    (key : Key) (inj : Function.Injective key)
    (pick : Draw V inputBits → List Probe → I)
    (R : List Probe → I → Draw V inputBits → Table)
    (Y : List Probe → I → Draw V inputBits → Products → Bool)
    (cost : ∀ z i, ∃ g < threshold,
      X ⟶[BitOp.eval,fun _ => True,g] Complexity.joint (R z i) (Y z i))
    (reports : ∀ w, possibilities (fun z => passes key w z (R z (pick w z) w))
      (fun z => R z (pick w z) w) m)
    (plans : ∀ z, possibilities (fun w => passes key w z (R z (pick w z) w))
      (fun w => pick w z) n) :
    Task.Joint (pairs (pairs xs rs) (batches as bs)) (fun p => p.1.1)
      (fun p => passes key p.1 p.2 (R p.2 (pick p.1 p.2) p.1))
      (fun p => Y p.2 (pick p.1 p.2) p.1)
      (fun x y => y = Raw.target key x) (m+n) (2^64) := by
  let target := output (label grid) (Raw.port key)
  let good := fun (w : Draw V inputBits) r => near target errors w.1 w.2 r
  let win := fun (w : Draw V inputBits) y => y = Raw.target key w.1
  rw [← Nat.mul_one m,← Nat.mul_one n]
  refine joint_choices pick R Y (passes key) good win reports plans ?_ ?_
  · intro w r
    have h := batch_error (draws := [w]) a b (fun _ => r) target
    apply Nat.le_trans (Nat.mul_le_mul_left _ (hits.mono _ ?_)) (singleton h)
    rintro z ⟨pass,err⟩
    exact ⟨pass,fun e => err (Nat.le_of_not_gt e)⟩
  · intro z i
    obtain ⟨g,lt,C,le,feed,pin,ok⟩ := cost z i
    have hard := challenge_hard (d := 89*64-1) (a := 64) (e := errors)
      (keep := retain) target (tests (labels grid) (Raw.port key)) (by decide)
        coins (by decide) (by decide)
    have bound := joint_by_outputs (X := X) (Sum.inl ∘ Sum.inr) (fun _ _ => rfl)
      layout hard (Raw.sources key data inj (by decide))
      (Nat.lt_of_le_of_lt le lt) feed (pin ∘ Sum.inl) (pin ∘ Sum.inr)
    rw [Nat.max_self] at bound
    apply Nat.le_trans (Nat.mul_le_mul_left _ (hits.mono _ ?_)) bound
    intro w both
    have same : trace C feed X w ∘ pin = Complexity.joint (R z i) (Y z i) w := ok w trivial
    change good w ((trace C feed X w ∘ pin) ∘ Sum.inl) ∧ win w ((trace C feed X w ∘ pin) ∘ Sum.inr)
    rw [same]
    exact both

/-- To keep 40 bits it suffices to allow up to 23 bits of choice
    on each axis. Either axis can instead consume most of the sum. -/
theorem allowance {m n : Nat} (report : m ≤ 2^23) (layouts : n ≤ 2^23) :
    (m+n)*2^40 ≤ 2^64 := by omega

end Verity.Transfer.LongDot.Shared.Example
