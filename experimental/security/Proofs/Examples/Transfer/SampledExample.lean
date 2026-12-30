module

public import security.Proofs.Examples.Transfer.EdgeExample
public import security.Proofs.Examples.Transfer.Negative
public import security.Proofs.Transfer.Sampling
public import security.Proofs.Transfer.ShortMasks
public import security.Proofs.Examples.Transfer.FixedProducts

/-! Compare two reports for the same masked inputs and the same private
    task. The experiment samples the actual report, which must be fixed
    before sampling. Nothing here extracts a report from a digest. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Transfer.SampledExample
open Verity Program FullHash InputComplexity EdgeProducts SPOT Classical
open EdgeExample (Vertex left right apart distinct incident degree covers vertices edges)
open Outer (Addr)
open Positive (ids length_ids distinct_ids)

abbrev tiles := 16384
abbrev side := 4096
abbrev widthQ := 2^29
abbrev count := 128
abbrev size := widthQ * count
abbrev J := Addr tiles side
abbrev V := Vertex tiles side
abbrev Sample := List J × Unit
abbrev W := Draw V size
abbrev Inputs := Ports V size
abbrev pairsCount := tiles*(side*side)
abbrev masking := 4*(tiles*(2*side))
abbrev positiveCap := masking + 2*pairsCount
abbrev negativeCap := masking + pairsCount

def samples (r : Nat) := pairs (draws (ids tiles side) (r*64)) [()]

private theorem small {t m depth : Nat} (pos : 0 < depth) (small : t*(2*m)+1 < 2^28) :
    ∃ rows : List (Vertex t m → Bool), rows.length = 28*depth ∧
      PatternBound (ShortMasks.masks rows) id depth 1 := by
  obtain ⟨rs,coins⟩ := exists_uniform (Vertex t m → Bool)
  apply ShortMasks.short coins Listed.items Listed.all
  change (width (Vertex t m)+1)^depth < 2^(28*depth)
  rw [vertices,Nat.pow_mul]
  exact Nat.pow_lt_pow_left small (Nat.ne_of_gt pos)

/-- Only expanded masks enter the experiment. This counts the fresh
    coins of a possible source, excluding the public rows and the
    computation and communication needed to deliver their random sum. -/
theorem short_masks {depth : Nat} (pos : 0 < depth) :
    ∃ rows : List (V → Bool), rows.length = 28*depth ∧
      PatternBound (ShortMasks.masks rows) id depth 1 := by
  exact small pos (by decide)

theorem populated (r depth : Nat) :
    ∃ (xs : List (Bits size)) (rs : List (V → Bool)),
      Uniform xs ∧ PatternBound rs id depth 1 ∧ 0 < (pairs (pairs xs rs) (samples r)).length := by
  obtain ⟨xs,data⟩ := exists_uniform (Bits size)
  obtain ⟨rs,coins⟩ := exists_uniform (V → Bool)
  refine ⟨xs,rs,data,coins.patterns,?_⟩
  simp only [pairs_length,samples,draws_length,length_ids]
  apply Nat.mul_pos (Nat.mul_pos (List.length_pos_of_mem (data.full (fun _ => false)))
    (List.length_pos_of_mem (coins.full (fun _ => false))))
  exact Nat.mul_pos (Nat.pow_pos (by decide)) (by decide)

/-- The required vector fits even if the verifier reads all positions. -/
theorem honest_negative {t m n : Nat} (port : Vertex t m → Fin n ⊕ Bool) :
    (@X (Vertex t m) n) ⟶[BitOp.eval,fun _ => True,4*(t*(2*m))+t*(m*m)]
    (fun w j => !(T port left right w j)) := by
  have h := negative port left right
  rw [vertices,edges] at h
  exact h

theorem honest_positive {t m n : Nat} (port : Vertex t m → Fin n ⊕ Bool) :
    (@X (Vertex t m) n) ⟶[BitOp.eval,fun _ => True,4*(t*(2*m))+2*(t*(m*m))]
    T port left right := by
  have h := honest port left right
  rw [vertices,edges] at h
  exact h

theorem task_fits : raw ⟶[BitOp.eval,fun _ => True,negativeCap] parity widthQ count := by
  obtain ⟨C,cost,f,r,eq⟩ := parity_alone widthQ count
  exact ⟨C,Nat.le_trans cost (by decide),f,r,eq⟩

private theorem compare {xs : List (Bits size)} {rs : List (V → Bool)}
    {g e r : Nat} (enough : pairsCount ≤ r*(e+1)) (wide : 2*g+count < 65*widthQ)
    (data : Uniform xs) (wrong : W → J → Bool) (answer : Sample → W → Bits count)
    (transfer : 1 * (pairs xs rs).length < 2^64 * hits (pairs xs rs)
      (fun w => (ids tiles side).countP (wrong w) ≤ e) →
      ∀ z, InformationalSimplicity (pairs xs rs) Prod.fst xs raw ⟨1,2,g,2*g⟩
        (fun _ => True) (answer z)) :
    Task.Joint (pairs (pairs xs rs) (samples r)) (fun p => p.1.1)
      (fun p => ∀ j ∈ p.2.1, wrong p.1 j ≠ true) (fun p => answer p.2 p.1)
      (fun x y => y = parity widthQ count x) 2 (2^64) := by
  have hard := parity_partial (b := ⟨1,2,g,2*g⟩) (w := widthQ) (r := count)
    (h := 64) data (by decide) wide
  have h := audit (ws := pairs xs rs) (task := Prod.fst) (ids tiles side)
    (by rw [length_ids]; decide) (by rw [length_ids]; exact enough : (ids tiles side).length ≤ r*(e+1))
    (by decide : 0 < 64) wrong answer hard (fun high => transfer (by rwa [Nat.one_mul]))
  apply joint_of_either (a := 2) (b := 1)
  rw [Nat.one_mul]
  exact h

private theorem tail {a b n d : Nat} (eq : d+1 = n*64) (base : 2*a^n ≤ b^n) :
    2^64 * a^(d+1) ≤ 1 * b^(d+1) := by
  rw [eq,Nat.one_mul,Nat.pow_mul,Nat.pow_mul,← Nat.mul_pow]
  exact Nat.pow_le_pow_left base 64

section

variable {C : CircuitDescription BitOp} {t m n q s e : Nat}
  {xs : List (Bits n)} {rs : List (Vertex t m → Bool)}
  (p : Vertex t m → Fin n ⊕ Bool)
  (f : C.Gate → Ports (Vertex t m) n) (i : Addr t m → C.Gate)
  (read : Fin q → C.Gate)
  (a : Draw (Vertex t m) n → Addr t m → Bool)
  (wired : ∀ w, trace C f X w ∘ i = a w)
include wired

set_option exponentiation.threshold 3000 in
private theorem neg (coins : PatternBound rs id (4*(22*64)) 1)
    (room : C.computedGates.length ≤ t*(m*m)-(4*(22*64-1)*m+64*e)+s)
    (often : 1 * (pairs xs rs).length < 2^64 * hits (pairs xs rs)
      (fun w => (ids t m).countP (wrong p left right a w) ≤ e)) :
    InformationalSimplicity (pairs xs rs) Prod.fst xs raw ⟨1,2,3*s+q,2*(3*s+q)⟩
      (fun _ => True) (fun w => trace C f X w ∘ read) := by
  exact negative_transfer p left right apart distinct incident degree covers
    (ids t m) distinct_ids coins (by decide : 1 < 32)
    (num := 1) (den := 2^64) (e := e) (d := 22*64-1) (s := s)
    (by simpa only [Nat.mul_one] using tail (a := 15*32) (b := 16*(32-1)) (n := 22) (d := 22*64-1) (by decide) (by decide))
    (C := C) (feed := f) i a wired often
    (by rw [length_ids]; exact room)
    (Nat.le_refl _) (Nat.le_refl _) (Nat.le_refl _) (Nat.le_refl _) read

set_option exponentiation.threshold 3000 in
private theorem pos (coins : PatternBound rs id (5*(44*64)) 1)
    (room : C.computedGates.length ≤ 2*(t*(m*m)-(5*(44*64-1)*m+256*e))+s)
    (often : 1 * (pairs xs rs).length < 2^64 * hits (pairs xs rs)
      (fun w => (ids t m).countP (mismatch (T p left right) a w) ≤ e)) :
    InformationalSimplicity (pairs xs rs) Prod.fst xs raw ⟨1,2,6*s+2*q,2*(6*s+2*q)⟩
      (fun _ => True) (fun w => trace C f X w ∘ read) := by
  exact approximate_transfer p left right apart distinct incident degree covers
    (ids t m) distinct_ids coins (by decide : 1 < 64)
    (num := 1) (den := 2^64) (e := e) (d := 44*64-1) (s := s)
    (by simpa only [Nat.mul_one] using tail (a := 31*64) (b := 32*(64-1)) (n := 44) (d := 44*64-1) (by decide) (by decide))
    (C := C) (feed := f) i a wired often
    (by rw [length_ids]; exact room)
    (Nat.le_refl _) (Nat.le_refl _) (Nat.le_refl _) (Nat.le_refl _) read

end

set_option exponentiation.threshold 3000 in
private theorem input_transfer {t m n s : Nat} {D : CircuitDescription BitOp}
    {xs : List (Bits n)} {rs : List (Vertex t m → Bool)}
    (u : Uniform xs) (p : Vertex t m → Fin n ⊕ Bool)
    (coins : PatternBound rs id 14080 1)
    (f : D.Gate → Ports (Vertex t m) n) (i : Addr t m → D.Gate)
    (a : Draw (Vertex t m) n → Addr t m → Bool)
    (wired : ∀ w, trace D f X w ∘ i = a w)
    (room : D.computedGates.length ≤ 2*(t*(m*m)-(5*(44*64-1)*m+256*(2^24-1)))+s)
    (often : (pairs xs rs).length < 2^64 * hits (pairs xs rs)
      (fun w => (ids t m).countP (mismatch (T p left right) a w) ≤ 2^24-1)) :
    InformationalSimplicity (pairs xs rs) Prod.fst xs raw
      ⟨D.computedGates.length,194+3*s,D.computedGates.length,194+3*s⟩
      (fun _ => True) (trace D f X) := by
  apply fixed_inputs (C := D) (d := 44*64-1) (e := 2^24-1) (rate := 64)
    (num := 1) (δ := 1) (den := 2^65) (u := 194) (a := 1) (b := 3) (k := 3*s) (s := s)
    p left right apart distinct incident degree covers (ids t m) distinct_ids
    coins (by decide) (by decide) u.patterns (by decide) (by decide) (by decide)
    f i a wired _ (by rw [length_ids]; exact room) (by omega) (Nat.le_refl _)
    (Nat.le_refl _) (Nat.le_refl _) (Nat.le_refl _)
  omega

variable {C : CircuitDescription BitOp} (port : V → Fin size ⊕ Bool)
  {xs : List (Bits size)} {rs : List (V → Bool)}
  (data : Uniform xs)
  (feed : Sample → C.Gate → Inputs) (pin : Sample → J → C.Gate)
  (output : Sample → Fin count → C.Gate)
  (report : W → J → Bool)
  (before : ∀ z a, trace C (feed z) X a ∘ pin z = report a)
include data before

/-- 2^18 independent checks with replacement. -/
theorem negative_bound (coins : PatternBound rs id 5632 1)
    (fits : C.computedGates.length ≤ negativeCap) :
    Task.Joint (pairs (pairs xs rs) (samples (2^12))) (fun p => p.1.1)
      (fun p => ∀ j ∈ p.2.1, wrong port left right report p.1 j ≠ true)
      (fun p => trace C (feed p.2) X p.1 ∘ output p.2)
      (fun x y => y = parity widthQ count x) 2 (2^64) := by
  let s := masking + (4*(22*64-1)*side + 64*(2^26-1))
  refine compare (rs := rs) (g := 3*s+count) (e := 2^26-1) (r := 2^12) (by decide)
    (by unfold s; decide) data (wrong port left right report) (fun z w => trace C (feed z) X w ∘ output z) ?_
  intro large z
  exact neg (s := s) (e := 2^26-1) port (feed z) (pin z) (output z) report
    (before z) coins (Nat.le_trans fits (by unfold s; decide)) large

/-- 2^22 checks for ordinary products. Gate counts include the extra
    NAND per position needed to invert the negated result. -/
theorem positive_bound (coins : PatternBound rs id 14080 1)
    (fits : C.computedGates.length ≤ positiveCap) :
    Task.Joint (pairs (pairs xs rs) (samples (2^16))) (fun p => p.1.1)
      (fun p => ∀ j ∈ p.2.1, report p.1 j = T port left right p.1 j)
      (fun p => trace C (feed p.2) X p.1 ∘ output p.2)
      (fun x y => y = parity widthQ count x) 2 (2^64) := by
  let s := masking + 2*(5*(44*64-1)*side + 256*(2^22-1))
  have h := compare (rs := rs) (g := 6*s+2*count) (e := 2^22-1) (r := 2^16) (by decide)
    (by unfold s; decide) data (mismatch (T port left right) report)
    (fun z w => trace C (feed z) X w ∘ output z) (by
      intro large z
      exact pos (s := s) (e := 2^22-1) port (feed z) (pin z) (output z) report
        (before z) coins (Nat.le_trans fits (by unfold s; decide)) large)
  simpa only [mismatch,ne_eq,decide_eq_true_eq,not_not] using h

/-- The same task, inputs and mask distribution as positive_bound.
    A per-input gate lower bound suffices with a quarter of its samples.
    This task is hard even when one block has the whole gate budget. -/
theorem positive_inputs (coins : PatternBound rs id 14080 1)
    (fits : C.computedGates.length ≤ positiveCap) :
    Task.Joint (pairs (pairs xs rs) (samples (2^14))) (fun p => p.1.1)
      (fun p => ∀ j ∈ p.2.1, report p.1 j = T port left right p.1 j)
      (fun p => trace C (feed p.2) X p.1 ∘ output p.2)
      (fun x y => y = parity widthQ count x) 2 (2^64) := by
  let s := masking + 2*(5*(44*64-1)*side + 256*(2^24-1))
  let cost : Cost := ⟨C.computedGates.length,194+3*s,C.computedGates.length,194+3*s⟩
  have hard := parity_partial (b := cost) (w := widthQ) (r := count) (h := 64)
    data (by decide) (by change 194+3*s+count < _; unfold s; decide)
  have h := audit (ws := pairs xs rs) (task := Prod.fst) (r := 2^14) (e := 2^24-1)
    (ids tiles side) (by rw [length_ids]; decide) (by rw [length_ids]; decide)
    (by decide : 0 < 64) (mismatch (T port left right) report)
    (fun z w => trace C (feed z) X w ∘ output z) hard (fun large z =>
      (input_transfer (s := s) data port coins (feed z) (pin z) report
        (before z) (Nat.le_trans fits (by unfold s; decide)) large).select (output z))
  apply joint_of_either (a := 2) (b := 1)
  simpa only [samples,Nat.one_mul,mismatch,ne_eq,decide_eq_true_eq,not_not] using h

end Verity.Transfer.SampledExample
