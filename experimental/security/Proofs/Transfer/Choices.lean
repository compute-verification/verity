module

public import security.Proofs.Transfer.Cover

/-! An inspection can affect the report, and the original draw can
    affect the wiring. Count the two sets of alternatives separately. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Transfer
open Verity Classical Accounting
variable {W H I T Y : Type} {ws : List W} {hs : List H} {m n den err bound : Nat}

/-- A choice may depend on the draw. Only count alternatives that
    actually occur on the event of interest. -/
theorem by_choice {event : W → Prop} {choice : W → I}
    (few : possibilities event choice n)
    (part : I → W → Prop)
    (covers : ∀ w, event w → part (choice w) w)
    (each : ∀ i, den * hits ws (part i) ≤ bound * ws.length) :
    den * hits ws event ≤ n * bound * ws.length := by
  obtain ⟨is,len,mem⟩ := few
  have h := bound_by_cover is event part
    (fun w ok => hits_of_witness (mem w ok) (covers w ok)) (fun i _ => each i)
  rw [Nat.one_mul] at h
  exact Nat.le_trans h (Nat.mul_le_mul_right _ (Nat.mul_le_mul_right _ len))

/-- For each w there are at most m different report values across
    accepted inspections. For each inspection, at most n fixed
    computations can supply the report and answer across accepted draws.
    Multiplicity of report values only affects the inspection error.
    Multiplicity of computations only affects the task bound. -/
theorem joint_choices (pick : W → H → I) (report : H → I → W → T)
    (out : H → I → W → Y) (accept : W → H → T → Prop)
    (good : W → T → Prop) (win : W → Y → Prop)
    (reports : ∀ w, possibilities (fun h => accept w h (report h (pick w h) w))
      (fun h => report h (pick w h) w) m)
    (plans : ∀ h, possibilities (fun w => accept w h (report h (pick w h) w))
      (fun w => pick w h) n)
    (audit : ∀ w r, den * hits hs (fun h => accept w h r ∧ ¬good w r) ≤ err * hs.length)
    (fixed : ∀ h i, den * hits ws (fun w => good w (report h i w) ∧ win w (out h i w))
      ≤ bound * ws.length) :
    den * hits (pairs ws hs) (fun p =>
      accept p.1 p.2 (report p.2 (pick p.1 p.2) p.1) ∧ win p.1 (out p.2 (pick p.1 p.2) p.1))
      ≤ (m*err + n*bound) * (pairs ws hs).length := by
  let R := fun (p : W × H) => report p.2 (pick p.1 p.2) p.1
  let bad := fun p : W × H => accept p.1 p.2 (R p) ∧ ¬good p.1 (R p)
  let hit := fun p : W × H => accept p.1 p.2 (R p) ∧ good p.1 (R p) ∧
    win p.1 (out p.2 (pick p.1 p.2) p.1)
  have a := bound_rows ws hs bad (fun _ => True) den (m*err*hs.length) (by
    intro w _
    rw [ite_true]
    obtain ⟨rs,len,all⟩ := reports w
    apply by_choice (choice := fun h => R (w,h)) ⟨rs,len,fun h ok => all h ok.1⟩
      (fun r h => accept w h r ∧ ¬good w r) (fun _ ok => ok) (audit w))
  have b := bound_rows hs ws (fun p => hit p.swap) (fun _ => True) den (n*bound*ws.length) (by
    intro h _
    rw [ite_true]
    obtain ⟨ps,len,all⟩ := plans h
    apply by_choice (choice := fun w => pick w h) ⟨ps,len,fun w ok => all w ok.1⟩
      (fun i w => good w (report h i w) ∧ win w (out h i w)) (fun _ ok => ok.2) (fixed h))
  rw [← swap ws hs hit] at b
  rw [Nat.add_mul,pairs_length]
  refine Nat.le_trans (Nat.mul_le_mul_left den (hits.split (b := bad) (c := hit)
    (pairs ws hs) ?_)) ?_
  · intro p ok
    exact if e : good p.1 (R p) then .inr ⟨ok.1,e,ok.2⟩ else .inl ⟨ok.1,e⟩
  rw [Nat.mul_add]
  simp only [hits,decide_true,List.countP_true] at a b
  apply Nat.add_le_add
  · exact Nat.le_trans a (Nat.le_of_eq (by ac_rfl))
  · exact Nat.le_trans b (Nat.le_of_eq (by ac_rfl))

end Verity.Transfer
