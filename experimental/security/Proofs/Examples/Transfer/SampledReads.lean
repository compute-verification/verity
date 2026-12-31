module

public import security.Proofs.Examples.Transfer.PairedSeed
public import security.Proofs.Transfer.ReadSampling

/-! Exact local checks, one read per slot. The sample is drawn after
    the address and receipt outputs have been fixed. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Transfer.PairedSeed

variable {Op : Nat → Type} {eval : ∀ {p}, Op p → Bits p → Bool}
  {r n t w b d : Nat}

/-- Uniformly sample t slots with replacement from the fixed schedule.
    Below n + (n-b) gates the acceptance probability is at most
    1/2 + ((n-1)/n)^t, including executions with some correct answers. -/
theorem sampled (binary : ∀ {p}, Op p → p = 2) (pick : Fin n → Fin r) (B : Bits n)
    (name : Fin n → Bits d) (pos : 0 < n) (samples : 0 < t)
    (sent : Inputs n r n → Bits n) (time : Reads.Timely sent) (small : w < n + (n-b))
    (run : Complexity.Prepared eval (fun _ => True) Prod.fst visible
      (Reads.outputs name (fun _ => id) sent) w b) :
    let runs := pairs (draws n r n) (pairs (SPOT.draws (List.finRange n) t) [()])
    (2 * n^t) * hits runs (fun p => ∀ i ∈ p.2.1, sent p.1 i = receipts pick B id p.1 i) ≤
      (n^t + (n-1)^t * 2) * runs.length := by
  let accept (x : Inputs n r n) (z : List (Fin n) × Unit) :=
    ∀ i ∈ z.1, sent x i = receipts pick B id x i
  let right (x : Inputs n r n) := Reads.covered
    (fun j i => x.2 j ^^ encode pick B x.1 i) id (sent x)
  have audit := Reads.sampledSlots (ws := draws n r n) (accept := accept)
    (err := 0) (scale := 1) right (fun _ => id) (fun _ _ _ h => h)
    pos (Nat.le_refl n) samples (fun _ _ => False) (by
      intro x z ok _ i hi
      simpa [right,Reads.covered,receipts,xorReceipts] using ok i hi)
    (by simp [hits])
  have limit := (bound (eval := @eval) pick B binary name b).acceptance (a := fun _ => id) rfl
    (fun _ _ _ _ _ _ _ => rfl) time small run audit
  simpa only [Nat.one_mul,Nat.mul_one,Nat.zero_mul,Nat.add_zero] using limit

-- Read the same slot twice and wire both answers to zero. For either
-- encoding, three challenge pairs earn one credit and just one gets both right.
example (e : Bool) :
    let right (s : Bits 2) := Reads.covered (fun j (_ : Fin 1) => s j ^^ e)
      (fun _ => 0) (fun _ => false)
    (Learning.vectors 2).countP (fun s => (List.finRange 1).countP (right s) == 1) = 3 ∧
    (Learning.vectors 2).countP (fun s => (List.finRange 2).all
      (fun j => (s j ^^ e) == false)) = 1 := by
  cases e <;> decide

-- Two slots, one stored bit, two uniform checks. With only two gates
-- acceptance is at most 3/4. Three gates attain perfect correctness at zero data.
example (B : Bits 2) (sent : Inputs 2 2 2 → Bits 2) (time : Reads.Timely sent)
    (run : Complexity.Prepared Binary.eval (fun _ => True) Prod.fst visible
      (Reads.outputs (fun i _ => i == (1 : Fin 2) : Fin 2 → Bits 1) (fun _ => id) sent) 2 1) :
    let runs := pairs (draws 2 2 2) (pairs (SPOT.draws (List.finRange 2) 2) [()])
    4 * hits runs (fun p => ∀ i ∈ p.2.1, sent p.1 i = receipts id B id p.1 i) ≤
      3 * runs.length := by
  have h := sampled (d := 1) (t := 2) (w := 2) (b := 1)
    (fun {_} op => by cases op <;> rfl) id B (fun i _ => i == 1)
    (by decide) (by decide) sent time (by decide) run
  intro runs
  exact Nat.le_of_mul_le_mul_left (by
    rw [← Nat.mul_assoc,← Nat.mul_assoc]
    exact h) (by decide : 0 < 2)

end Verity.Transfer.PairedSeed
