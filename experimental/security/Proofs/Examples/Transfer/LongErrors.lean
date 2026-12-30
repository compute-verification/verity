module

public import security.Proofs.Examples.Transfer.LongOutputs
public import security.Proofs.Transfer.Overlap

/-! Comparing two approximate answers from the same actual circuit.
    The errors may change on every draw and may be correlated. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Transfer.LongDot
open Verity Program Classical
open EdgeProducts (X Draw Ports)
open FullHash (Listed raw)
open Positive (ids length_ids distinct_ids)

variable {t m n h u maxDegree e f keep K a : Nat} {J V : Type} [Listed V]
    {rs : List (V → Bool)} {xs : List (Bits h)} {C : CircuitDescription BitOp}

def mismatches (ys : List J) (Q y : J → Bool) := ys.countP (fun i => decide (y i ≠ Q i))

private theorem scale {c b d p q : Nat} (nb : 0 < c) (tail : 2*c^d ≤ b^d)
    (ha : 0 < a) (high : p < 2^a*q) :
    c^(d*a-1+1)*p < b^(d*a-1+1)*q := by
  have nd : d ≠ 0 := by intro h; simp [h] at tail
  have pos := Nat.mul_pos (Nat.pos_of_ne_zero nd) ha
  rw [show d*a-1+1 = d*a by omega,Nat.pow_mul,Nat.pow_mul]
  have le := Nat.pow_le_pow_left tail a
  rw [Nat.mul_pow,Nat.mul_comm (2^a)] at le
  apply Nat.lt_of_lt_of_le (Nat.mul_lt_mul_of_pos_left high (Nat.pow_pos (Nat.pow_pos nb)))
  rw [← Nat.mul_assoc]
  exact Nat.mul_le_mul_right _ le

/-- Passing the matrix check while also producing a private vector
    with at most f incorrect bits leaves little room for shared outputs. -/
theorem approximate_transfer (x : Bits h) (Y : Draw V h → Cell t m × Slot n → Bool)
    (tests : Tests u maxDegree (fun z => Y (x,z))) (coins : Uniform rs) (ha : 0 < a)
    (retain : keep + 2*u*(89*a-1)*maxDegree + 256*e ≤ t*(m*m))
    (feed : C.Gate → Ports V h) (pin : Cell t m × Slot n → C.Gate)
    (ys : List J) (un : ys.Nodup) (all : ∀ i, i ∈ ys)
    (Q : J → Bool) (read : J → C.Gate)
    (high : rs.length < 2^a * hits rs (fun z =>
      (ids t m).countP (wrong Y (fun w => trace C feed X w ∘ pin) (x,z)) ≤ e ∧
      mismatches ys Q (trace C feed X (x,z) ∘ read) ≤ f)) :
    keep*(n*5) + (used C read).length ≤ C.computedGates.length +
      (u*(45*a-1)*maxDegree + 90*e)*(n*5) + 10*f := by
  let bad z := wrong Y (fun w => trace C feed X w ∘ pin) (x,z)
  let E := fun z => (ids t m).countP (bad z) ≤ e ∧
    mismatches ys Q (trace C feed X (x,z) ∘ read) ≤ f
  have main : rs.length < 2^a * hits rs (fun z => (ids t m).countP (bad z) ≤ e) :=
    Nat.lt_of_lt_of_le high (Nat.mul_le_mul_left _ (hits.mono _ (fun _ h => h.1)))
  obtain ⟨rows,nd,enough,diff,fresh,_⟩ := witnessed x Y tests coins retain feed pin
    (scale (d := 89) (by decide) (by decide) ha main)
  let slots := pairs (List.finRange n) (List.finRange 5)
  have size : slots.length = n*5 := by simp [slots]
  rw [← size]
  refine overlap (C := C) (r := 9) (d := 45*a-1) (e := e) (f := f) (E := E)
    _ tests.locality tests.constant Listed.items Listed.all coins
    (scale (d := 45) (by decide) (by decide) ha high)
    (fun z => trace C feed X (x,z)) rows nd enough slots
    (pairs_unique (List.nodup_finRange _) (List.nodup_finRange _)) pin ?_ ?_ bad ?_
    (fun _ _ hz j => correct_cell hz j) ys un all Q read (fun _ he => he.2)
  · rintro ⟨i,p⟩ hi ⟨j,q⟩ hj eq
    exact diff i (pairs_mem.mp hi).1 j (pairs_mem.mp hj).1 p q (fun z => congrArg _ eq)
  · intro p hp
    obtain ⟨⟨i,v⟩,hi,rfl⟩ := List.mem_map.mp hp
    refine List.mem_filter.mpr ⟨List.mem_finRange _,Bool.eq_true_of_ne_false ?_⟩
    intro raw
    exact fresh i (pairs_mem.mp hi).1 v (feed (pin (i,v))) id
      (fun z => C.evaluate_input _ _ _ raw)
  · intro z he
    apply Nat.le_trans _ he.1
    rw [List.countP_eq_length_filter,List.countP_eq_length_filter]
    apply List.Nodup.length_le_of_subset (nd.filter _)
    intro i hi
    exact List.mem_filter.mpr ⟨by rcases i with ⟨a,b,c⟩; simp [ids],(List.mem_filter.mp hi).2⟩

/-- Two independent directions of variation. The task need only
    require K computed sources to achieve the desired accuracy. -/
theorem approximate_joint {Z : Type} {zs : List Z} {check : Draw V h → Z → Prop}
    (Y : Draw V h → Cell t m × Slot n → Bool)
    (tests : ∀ x, Tests u maxDegree (fun z => Y (x,z))) (coins : Uniform rs) (ha : 0 < a)
    (retain : keep + 2*u*(89*a-1)*maxDegree + 256*e ≤ t*(m*m))
    (ys : List J) (un : ys.Nodup) (all : ∀ i, i ∈ ys) (Q : Bits h → J → Bool)
    (need : ∀ (p : C.Gate → Fin h ⊕ Bool) (read : J → C.Gate),
      xs.length < 2^a * hits xs (fun x => mismatches ys (Q x) (trace C p raw x ∘ read) ≤ f) →
      K ≤ (used C read).length)
    (room : C.computedGates.length + (u*(45*a-1)*maxDegree + 90*e)*(n*5) + 10*f < keep*(n*5)+K)
    (feed : C.Gate → Ports V h) (pin : Cell t m × Slot n → C.Gate) (out : Z → J → C.Gate)
    (audit : let fail := wrong Y (fun w => trace C feed X w ∘ pin)
             AcceptedOutside (pairs xs rs) zs check (fun _ => id)
               (fun _ w => ¬e < (ids t m).countP (fail w)) 1 (2^a)) :
    Task.Joint (pairs (pairs xs rs) zs) (fun p => p.1.1)
      (fun p => check p.1 p.2)
      (fun p => trace C feed X p.1 ∘ out p.2)
      (fun x v => mismatches ys (Q x) v ≤ f) 2 (2^a) := by
  let win z (w : Draw V h) := mismatches ys (Q w.1) (trace C feed X w ∘ out z) ≤ f
  refine joint_after_audit audit win ?_
  intro z
  let E := fun w => (ids t m).countP (wrong Y (fun w => trace C feed X w ∘ pin) w) ≤ e ∧ win z w
  simp only [Nat.not_lt]
  apply Nat.le_of_not_gt
  intro high
  obtain ⟨⟨x,row⟩,⟨coin,col⟩⟩ := two_axes (E := E) (α := 1) (δ := 1)
    (den := 2^a) (xs := xs) (rs := rs) (by simpa using high)
  rw [Nat.one_mul] at row col
  have upper := approximate_transfer (f := f) x Y (tests x) coins ha retain feed pin ys
    un all (Q x) (out z) row
  obtain ⟨p,same⟩ := layout (h := h) coin
  have lower := need (p ∘ feed) (out z) (by
    apply Nat.lt_of_lt_of_le col (Nat.mul_le_mul_left _ (hits.mono xs ?_))
    intro w hw
    have law : trace C feed X (w,coin) = trace C (p ∘ feed) raw w := by
      unfold trace
      rw [same]
      rfl
    rw [← law]
    exact hw.2)
  omega

end Verity.Transfer.LongDot
