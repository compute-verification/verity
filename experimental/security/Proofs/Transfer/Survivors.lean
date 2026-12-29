module

public import security.Proofs.Transfer.Sampling

/-! Quantify the cost of varying the correctly reported coordinates.
    Compare on k correct positions out of N, tolerating e errors.
    Leaving out a fraction at least 2^-a of the correct coordinates
    costs at most a*e bits in the probability exponent. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Transfer
open Verity SPOT InputComplexity

theorem choose_pos {n k : Nat} (le : k ≤ n) : 0 < choose n k := by
  induction n generalizing k with
  | zero => have : k = 0 := by omega
            simp [this,choose]
  | succ n ih =>
    cases k with
    | zero => simp [choose]
    | succ k => exact Nat.lt_of_lt_of_le (ih (k := k) (by omega)) (Nat.le_add_right ..)

private theorem marked (n k : Nat) :
    (k+1)*choose (n+1) (k+1) = (n+1)*choose n k := by
  induction n generalizing k with
  | zero => cases k <;> simp [choose]
  | succ n ih =>
    rw [choose,Nat.mul_add,ih,Nat.succ_mul (n+1)]
    cases k with
    | zero => simp [choose,Nat.add_comm]
    | succ k =>
      rw [Nat.succ_mul (k+1),ih,choose,Nat.mul_add]
      omega

theorem next_choose (n k : Nat) :
    (n+1-k)*choose (n+1) k = (n+1)*choose n k := by
  cases k with
  | zero => simp [choose]
  | succ k =>
    rw [Nat.sub_mul,marked,choose,Nat.mul_add]
    omega

theorem choose_ratio {ℓ k r : Nat} (le : k ≤ ℓ) (pos : 1 ≤ r)
    (room : ℓ ≤ r*(ℓ-k)) (e : Nat) :
    choose (ℓ+e) k ≤ r^e * choose ℓ k := by
  induction e with
  | zero => simp
  | succ e ih =>
    rw [← Nat.add_assoc,Nat.pow_succ',Nat.mul_assoc]
    apply Nat.le_trans _ (Nat.mul_le_mul_left _ ih)
    apply Nat.le_of_mul_le_mul_left (c := ℓ+e+1-k) _ (by omega)
    rw [next_choose,← Nat.mul_assoc,Nat.mul_comm _ r]
    apply Nat.mul_le_mul_right
    rw [show ℓ+e+1-k = ℓ-k+(e+1) by omega,Nat.mul_add,Nat.add_assoc]
    exact Nat.add_le_add room (by simpa using Nat.mul_le_mul_right (e+1) pos)

private theorem scale_cost {n ℓ k e a h hits total : Nat} (size : n = ℓ+e)
    (le : k ≤ ℓ) (room : ℓ ≤ 2^a*(ℓ-k))
    (bound : (choose ℓ k * 2^(h+a*e) * 2^h)*hits ≤
      (choose n k*2^h+choose ℓ k*2^(h+a*e))*total) :
    2^h*hits ≤ 2*total := by
  have factor : choose n k*2^h ≤ choose ℓ k*2^(h+a*e) := by
    rw [size,Nat.pow_add,Nat.pow_mul]
    apply Nat.le_trans (Nat.mul_le_mul_right _ (choose_ratio le (Nat.pow_pos (by decide)) room e))
    exact Nat.le_of_eq (by ac_rfl)
  apply Nat.le_of_mul_le_mul_left (c := choose ℓ k*2^(h+a*e)) _
    (Nat.mul_pos (choose_pos le) (Nat.pow_pos (by decide)))
  rw [← Nat.mul_assoc,← Nat.mul_assoc _ 2 total,Nat.mul_two]
  exact Nat.le_trans bound (Nat.mul_le_mul_right _ (Nat.add_le_add_right factor _))

/-- Prove a transfer on each fixed k-subset. The sample is drawn from
    the entire report and the private readout may depend on it. -/
theorem audit_subsets {W B A Y D : Type} {ws : List W} {xs : List A}
    {task : W → A} {data : A → D → Bool} {b : Cost} {Q : A → (Y → Bool) → Prop}
    {e r h k ℓ a : Nat} (ids : List B) (nd : ids.Nodup)
    (pos : 0 < ids.length) (enough : ids.length ≤ r*(e+1)) (security : 0 < h)
    (size : ids.length = ℓ+e) (le : k ≤ ℓ) (room : ℓ ≤ 2^a*(ℓ-k))
    (wrong : W → B → Bool) (out : List B × Unit → W → Y → Bool)
    (ban : Task.Hard xs (Within data · b) Q 1 (2^(h+a*e)))
    (simple : ∀ js : List B, js.Nodup → js.length = k → js ⊆ ids →
      let E := fun w => ∀ j ∈ js, wrong w j ≠ true
      ws.length < 2^(h+a*e) * hits ws E →
      ∀ z, InformationalSimplicity ws task xs data b E (out z)) :
    Task.Joint (pairs ws (pairs (draws ids (r*h)) [()])) Prod.fst
      (fun p => ∀ j ∈ p.2.1, wrong p.1 j ≠ true)
      (fun p => out p.2 p.1) (fun w => Q (task w)) 2 (2^h) := by
  have outside := audit_error (ws := ws) ids pos enough security wrong
  have main := joint_from_survivors (α := 1) (k := k) (ℓ := ℓ) (out := out) (task := task)
    ⟨id,fun _ _ => rfl⟩ outside ids nd (fun _ w j => decide (¬wrong w j = true)) (by
      intro z w ok
      have cut := List.length_eq_countP_add_countP (wrong w) (l := ids)
      change ¬e < ids.countP (wrong w) at ok
      omega) ban (by
      intro z js uniq len sub E high
      have eq : E = fun w => ∀ j ∈ js, wrong w j ≠ true := by
        funext w
        simp [E]
      rw [eq,Nat.one_mul] at high
      rw [eq]
      exact simple js uniq len sub high z)
  apply scale_cost size le room
  simpa only [Task.Joint,Security.Sound,id_eq,Nat.max_self,Nat.mul_one,Nat.one_mul] using main

end Verity.Transfer
