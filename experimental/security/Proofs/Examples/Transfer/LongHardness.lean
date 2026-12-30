module

public import security.Proofs.Examples.Transfer.LongLaws
public import security.Proofs.Transfer.Declared
public import security.Proofs.Transfer.ProbedGroups

/-! Complexity of the declared matrix checkpoints. Fix the operand data.
    Even with errors in up to e cells, frequent agreement forces distinct
    computed sources. Each source is counted once across all challenges. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Transfer.LongDot
open Verity Program Classical
open FullHash (raw Listed)
open Positive (ids distinct_ids length_ids)
open EdgeProducts (X Ports Draw)

variable {t m n h e keep d u maxDegree a : Nat}
  {C : CircuitDescription BitOp} {V : Type} {rs : List (V → Bool)}

def wrong (Y actual : Draw V h → Cell t m × Slot n → Bool)
    (w : Draw V h) (i : Cell t m) :=
  (pairs (List.finRange n) (List.finRange 5)).any fun a => decide (actual w (i,a) ≠ Y w (i,a))

private theorem ports (x : Bits h) (p : Ports V h) :
    (∃ b, ∀ z, X (x,z) p = b) ∨
      ∃ (v : V) (f : Bool → Bool), ∀ z, X (x,z) p = f (z v) := by
  rcases p with p|v
  · exact .inl ⟨raw x p,fun _ => rfl⟩
  exact .inr ⟨v,id,fun _ => rfl⟩

theorem correct_cell {Y actual : Draw V h → Cell t m × Slot n → Bool}
    {w : Draw V h} {i : Cell t m} (hz : wrong Y actual w i ≠ true) (a : Slot n) :
    actual w (i,a) = Y w (i,a) :=
  byContradiction fun ne => hz (List.any_eq_true.mpr
    ⟨a,pairs_mem.mpr ⟨List.mem_finRange _,List.mem_finRange _⟩,decide_eq_true ne⟩)

/-- Find cells whose output gates inherit the tested distinctions,
    allowing the erroneous cells to vary across draws. -/
theorem witnessed [Listed V] (x : Bits h) (Y : Draw V h → Cell t m × Slot n → Bool)
    (check : Tests u maxDegree (fun z => Y (x,z))) (coins : Uniform rs)
    (retain : keep + 2*u*d*maxDegree + 256*e ≤ t*(m*m))
    (feed : C.Gate → Ports V h) (pin : Cell t m × Slot n → C.Gate)
    (high : (63*128)^(d+1)*rs.length < (64*127)^(d+1)*hits rs (fun z =>
      (ids t m).countP (wrong Y (fun w => trace C feed X w ∘ pin) (x,z)) ≤ e)) :
    let atPin z p := trace C feed X (x,z) (pin p)
    ∃ js : List (Cell t m), js.Nodup ∧ keep ≤ js.length ∧
      (∀ i ∈ js, ∀ j ∈ js, ∀ a b, (∀ z, atPin z (i,a) = atPin z (j,b)) → (i,a) = (j,b)) ∧
      (∀ i ∈ js, ∀ a p (f : Bool → Bool), ¬∀ z, atPin z (i,a) = f (X (x,z) p)) ∧
      ∀ i ∈ js, ∀ j ∈ js, ∀ a b (P : Bool → Bool → Prop),
        Forceable 6 (fun z => P (Y (x,z) (i,a)) (Y (x,z) (j,b))) →
        ∃ z, P (atPin z (i,a)) (atPin z (j,b)) := by
  let draw (z : V → Bool) := (x,z)
  let values z := Y (x,z)
  let bad z := wrong Y (fun w => trace C feed X w ∘ pin) (draw z)
  exact probed_groups (d := d) (e := e) (r := 128) (n := keep)
    draw (ids t m) distinct_ids pin values check.locality
    (ports x) check.different (by
      intro i a b
      obtain ⟨l,size,h⟩ := check.constant i a b
      exact ⟨l,by omega,h⟩) check.single Listed.items Listed.all coins bad
    (fun _ _ hz a => correct_cell hz a)
    high (by rw [length_ids]; exact retain)

def near (Y : Draw V h → Cell t m × Slot n → Bool) (e : Nat) (x : Bits h)
    (z : V → Bool) (y : Cell t m × Slot n → Bool) :=
  (ids t m).countP (wrong Y (fun _ => y) (x,z)) ≤ e

/-- One source per checkpoint in at least keep cells. This counts just
    the computed gates supplying the declared table on the selected wires. -/
theorem sources [Listed V] (Y : Draw V h → Cell t m × Slot n → Bool)
    (tests : ∀ x, Tests u maxDegree (fun z => Y (x,z))) (coins : Uniform rs)
    (depth : d + 1 = 89*a) (retain : keep + 2*u*d*maxDegree + 256*e ≤ t*(m*m))
    (x : Bits h) (feed : C.Gate → Ports V h) (pin : Cell t m × Slot n → C.Gate)
    (often : rs.length < 2^a * hits rs (fun z =>
      near Y e x z (trace C feed X (x,z) ∘ pin))) :
    keep*(n*5) ≤ (used C pin).length := by
  have tail : 2^a * (63*128)^(d+1) ≤ (64*127)^(d+1) := by
    rw [depth,Nat.pow_mul,Nat.pow_mul,← Nat.mul_pow]
    exact Nat.pow_le_pow_left (by decide) a
  have high : (63*128)^(d+1)*rs.length < (64*127)^(d+1)*hits rs (fun z =>
      (ids t m).countP (wrong Y (fun w => trace C feed X w ∘ pin) (x,z)) ≤ e) := by
    apply Nat.lt_of_lt_of_le (Nat.mul_lt_mul_of_pos_left often (Nat.pow_pos (by decide)))
    rw [← Nat.mul_assoc,Nat.mul_comm _ (2^a)]
    exact Nat.mul_le_mul_right _ tail
  obtain ⟨js,nd,enough,diff,fresh,_⟩ := witnessed x Y (tests x) coins retain feed pin high
  let slots := pairs (List.finRange n) (List.finRange 5)
  have uniq : slots.Nodup := pairs_unique (List.nodup_finRange _) (List.nodup_finRange _)
  have len : keep*(n*5) ≤ (pairs js slots).length := by
    simpa [slots] using Nat.mul_le_mul_right (n*5) enough
  refine Nat.le_trans len (count_sources (C := C) (feed := feed) (pin := pin)
    (X := fun z => X (x,z)) (T := fun z => trace C feed X (x,z) ∘ pin)
    (E := fun _ => True) (F := fun _ => True) (fun _ _ => rfl) (fun _ => id)
    _ (pairs_unique nd uniq) ?_ ?_)
  · rintro ⟨i,b⟩ hi ⟨j,c⟩ hj eq
    exact diff i (pairs_mem.mp hi).1 j (pairs_mem.mp hj).1 b c (fun z => eq z trivial)
  · rintro ⟨i,b⟩ hi p eq
    exact fresh i (pairs_mem.mp hi).1 b p id (fun z => eq z trivial)

end Verity.Transfer.LongDot
