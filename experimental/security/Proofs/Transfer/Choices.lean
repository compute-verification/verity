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
  have h := count_by_cover is event part
    (fun w ok => hits_of_witness (mem w ok) (covers w ok)) (fun i _ => each i)
  rw [Nat.one_mul, ← Nat.mul_assoc] at h
  exact Nat.le_trans h (Nat.mul_le_mul_right _ (Nat.mul_le_mul_right _ len))

/-- Each realized wiring need only supply the joint function on the
    draws that select it. The transfer and task bound always use the
    original distribution, including when the wiring depends on the draw. -/
theorem on_wirings {A D J K : Type} {xs : List A}
    {X : W → K → Bool} {f : W → J → Bool} {g : W → Y → Bool}
    {task : W → A} {data : A → D → Bool} {Q : A → (Y → Bool) → Prop}
    {G α δ : Nat} {b : InputComplexity.Cost} {E : W → Prop} {choice : W → I}
    (few : possibilities E choice n)
    (run : ∀ i, (∃ w, E w ∧ choice w = i) →
      Size X (Complexity.joint f g) G (fun w => E w ∧ choice w = i))
    (transfer : ∀ ⦃F : W → Prop⦄ ⦃y : W → Y → Bool⦄, Size X (Complexity.joint f y) G F →
      α * ws.length < den * hits ws F → DistributionalComm ws task xs data b F y)
    (hard : Task.Hard xs (Comm data · b) Q δ den) :
    den * hits ws (fun w => E w ∧ Q (task w) (g w)) ≤ n * max α δ * ws.length := by
  let part (i : I) (w : W) := E w ∧ choice w = i
  refine by_choice (choice := choice) (few.restrict (fun _ ok => ok.1))
    (fun i w => part i w ∧ Q (task w) (g w)) (fun _ ok => ⟨⟨ok.1,rfl⟩,ok.2⟩) ?_
  intro i
  apply on_matches (task := task) (out := g) (E := part i) hard
  intro large
  have pos : 0 < hits ws (part i) :=
    Nat.pos_of_mul_pos_left (Nat.lt_of_le_of_lt (Nat.zero_le _) large)
  obtain ⟨w,_,ok⟩ := List.countP_pos_iff.mp pos
  exact transfer (run i ⟨w,@of_decide_eq_true (part i w) (Classical.propDecidable _) ok⟩) large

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
