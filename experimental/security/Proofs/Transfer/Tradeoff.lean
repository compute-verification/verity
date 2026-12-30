module

public import security.Proofs.Transfer.Constants
public import security.Proofs.Transfer.Blocked
public import security.Proofs.Transfer.Projection
public import security.Proofs.Transfer.Survivors

/-! Trade incoming bits for a choice among comparisons. Select gates
    where every direct task input is one. Guessing those gates once
    suffices to simulate the entire computation at every challenge. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Transfer.FixedGates
open Verity Program Classical InputComplexity SPOT
variable {V I A R J O : Type} {C : CircuitDescription BitOp}
  {u : A → V → Bool} {coins : R → I → Bool}
  {feed : C.Gate → (V ⊕ Bool) ⊕ I}
  {num den L s k δ scale : Nat} {rs : List R} {xs : List A} {b : Cost}
  {check : A → R → (J → Bool) → Prop}
  {Q : A → (O → Bool) → Prop}

theorem unblocked (js : List C.Gate) (nd : js.Nodup) (sub : js ⊆ C.computedGates)
    (r : R) (hc : C.computedGates.length ≤ b.cLoc)
    (gc : C.computedGates.length ≤ b.cTot)
    (hk : 2*(C.computedGates.length-js.length) ≤ b.kLoc)
    (gk : 2*(C.computedGates.length-js.length) ≤ b.kTot) :
    Reproducible (data u) b (fun x => ∀ i ∈ js, ¬blocked C feed u x i)
      (fun x => trace C feed (inputs u coins) (x,r)) := by
  let rest := C.computedGates.filter fun i => decide (i ∉ js)
  have bound : rest.length + js.length ≤ C.computedGates.length := by
    have uniq : (rest ++ js).Nodup :=
      List.nodup_append.mpr ⟨((List.nodup_finRange _).filter _).filter _,nd,by
        intro i hi j hj eq
        have missing : i ∉ js := of_decide_eq_true (List.mem_filter.mp hi).2
        exact missing (eq.symm ▸ hj)⟩
    have part : rest ++ js ⊆ C.computedGates := by
      intro i hi
      exact (List.mem_append.mp hi).elim (fun h => (List.mem_filter.mp h).1) (fun h => sub h)
    simpa using uniq.length_le_of_subset part
  let layout (p : C.Gate) := Sum.elim id (fun i => Sum.inr (coins r i)) (feed p)
  let ports := (rest.flatMap C.sources).map layout
  have price : ports.length ≤ 2*(C.computedGates.length-js.length) := by
    unfold ports
    rw [List.length_map]
    exact Nat.le_trans (Parents.source_count rest) (Nat.mul_le_mul_left 2 (by omega))
  have h : (fun x => trace C feed (inputs u coins) (x,r)) = trace C layout (data u) := by
    funext x
    apply congrArg (C.evaluate BitOp.eval)
    funext p
    rcases eq : feed p with j|j <;> simp [layout,eq,inputs,data]
  rw [h]
  refine constant_inputs C _ _ _ Sum.inr (fun _ _ => rfl) ports ?_ hc (Nat.le_trans price hk)
    gc (Nat.le_trans price gk)
  intro i hi p edge raw
  by_cases pick : i ∈ js
  · right
    rcases eq : feed p with (v|t)|j
    · refine ⟨true,fun x hx => ?_⟩
      have on : u x v = true := Bool.eq_true_of_ne_false
        (fun off => hx i pick ⟨p,edge,raw,v,eq,off⟩)
      simp [layout,eq,data,on]
    · exact ⟨t,by simp [layout,eq,data]⟩
    · exact ⟨coins r j,by simp [layout,eq,data]⟩
  left
  exact List.mem_map_of_mem (List.mem_flatMap.mpr
    ⟨i,List.mem_filter.mpr ⟨hi,decide_eq_true pick⟩,edge⟩)

theorem tradeoff [Nonempty R]
    (hard : ∀ x, Task.Hard rs (fun y => ∃ g < L, (fun r => inputs u coins (x,r))
      ⟶[BitOp.eval,fun _ => True,g] y) (check x) num den)
    (pin : J → C.Gate) (read : O → C.Gate)
    (room : C.computedGates.length ≤ L+s)
    (hc : C.computedGates.length ≤ b.cLoc) (gc : C.computedGates.length ≤ b.cTot)
    (hk : 2*(C.computedGates.length-k) ≤ b.kLoc)
    (gk : 2*(C.computedGates.length-k) ≤ b.kTot)
    (ban : Task.Hard xs (Within (data u) · b) Q δ scale) :
    let n := C.computedGates.length
    Task.Joint (pairs xs rs) Prod.fst
      (fun w => check w.1 w.2 (trace C feed (inputs u coins) w ∘ pin))
      (fun w => trace C feed (inputs u coins) w ∘ read) Q
      (num*(choose (n-s) k*scale) + choose n k*δ*den) (den*(choose (n-s) k*scale)) := by
  let part (js : List C.Gate) x := ∀ i ∈ js, ¬blocked C feed u x i
  dsimp only
  rw [← subsets_length k C.computedGates]
  refine by_cases_of_input (subsets k C.computedGates) part ?_ ?_ ban
  · intro x high
    have few := few_blocked (check := check) (feed := feed) x (hard x) pin high room
    let f i := decide (blocked C feed u x i)
    rw [hits.count _ (fun js => js.all (fun i => decide (¬f i = true)))
      (fun js => by simp [part,f,List.all_eq_true]), subsets_count]
    apply choose_mono
    have eq := List.length_eq_countP_add_countP f (l := C.computedGates)
    change C.computedGates.countP f ≤ s at few
    omega
  intro js mem r
  have nd : C.computedGates.Nodup := (List.nodup_finRange _).filter _
  obtain ⟨uniq,size,sub⟩ := subsets_spec nd mem
  rw [← size] at hk gk
  exact (unblocked (u := u) (coins := coins) (feed := feed) js uniq sub r hc gc hk gk).select read

/-- Leave d of the n-s guaranteed unblocked gates unspecified.
    If n-s ≤ t*d, a private task bound at 2*(s+d) incoming bits
    loses a factor at most t^s. The check error is unchanged. -/
theorem multiplicative {t d : Nat} [Nonempty R]
    (hard : ∀ x, Task.Hard rs (fun y => ∃ g < L, (fun r => inputs u coins (x,r))
      ⟶[BitOp.eval,fun _ => True,g] y) (check x) num den)
    (pin : J → C.Gate) (read : O → C.Gate)
    (room : C.computedGates.length ≤ L+s)
    (split : C.computedGates.length = k+d+s) (factor : k+d ≤ t*d) (pos : 1 ≤ t)
    (hc : C.computedGates.length ≤ b.cLoc) (gc : C.computedGates.length ≤ b.cTot)
    (hk : 2*(s+d) ≤ b.kLoc) (gk : 2*(s+d) ≤ b.kTot)
    (ban : Task.Hard xs (Within (data u) · b) Q δ scale) :
    Task.Joint (pairs xs rs) Prod.fst
      (fun w => check w.1 w.2 (trace C feed (inputs u coins) w ∘ pin))
      (fun w => trace C feed (inputs u coins) w ∘ read) Q
      (num*scale + t^s*δ*den) (den*scale) := by
  have eq : C.computedGates.length-k = s+d := by omega
  have base := tradeoff (check := check) (feed := feed) (k := k) hard pin read room hc gc
    (by rwa [eq]) (by rwa [eq]) ban
  dsimp only at base
  rw [split,Nat.add_sub_cancel] at base
  have le : k ≤ k+d := by omega
  have ratio := choose_ratio le pos (by rwa [Nat.add_sub_cancel_left]) s
  unfold Task.Joint Security.Sound at base ⊢
  apply Nat.le_of_mul_le_mul_left (c := choose (k+d) k) _ (choose_pos le)
  rw [← Nat.mul_assoc,← Nat.mul_assoc (choose (k+d) k) (_+_),Nat.mul_add]
  rw [show choose (k+d) k * (den*scale) = den*(choose (k+d) k*scale) by ac_rfl]
  refine Nat.le_trans base (Nat.mul_le_mul_right _ (Nat.add_le_add ?_ ?_))
  · exact Nat.le_of_eq (by ac_rfl)
  · apply Nat.le_trans (Nat.mul_le_mul_right _ (Nat.mul_le_mul_right _ ratio))
    exact Nat.le_of_eq (by ac_rfl)

end Verity.Transfer.FixedGates
