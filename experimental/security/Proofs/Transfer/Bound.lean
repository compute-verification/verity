module

public import security.Proofs.Transfer.DistributionalComm

/-! Security bounds consume properties of the actual answer. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Transfer
open Verity Program InputComplexity Classical
variable {W H Z J A D Y : Type} {C : CircuitDescription BitOp}
  {ws : List W} {hs : List H} {xs : List A} {T : W → J → Bool}
  {task : W → A} {data : A → D → Bool} {Q : A → (Y → Bool) → Prop}
  {α δ num den err scale : Nat} {b : Cost}

/-- Agreement is required only on E. All draws stay in the denominator. -/
theorem CommOn.bound {E : A → Prop} {out : A → Y → Bool}
    (simple : CommOn data b E out) (hard : Task.Hard xs (Comm data · b) Q δ den) :
    den * hits xs (fun x => E x ∧ Q x (out x)) ≤ δ * xs.length := by
  obtain ⟨answer,cheap,ok⟩ := simple
  refine Nat.le_trans (Nat.mul_le_mul_left _ (hits.mono xs ?_)) (hard answer cheap)
  rintro x ⟨valid,yes⟩
  rwa [ok _ valid]

theorem DistributionalComm.bound {E : W → Prop} {out : W → Y → Bool}
    (simple : DistributionalComm ws task xs data b E out)
    (hard : Task.Hard xs (Comm data · b) Q δ den) :
    den * hits ws (fun w => E w ∧ Q (task w) (out w)) ≤ δ * ws.length := by
  obtain ⟨S,seeds,sample,pos,law,each⟩ := simple
  let win := fun w => E w ∧ Q (task w) (out w)
  have one (s : S) : den * hits xs (fun x => win (sample s x)) ≤ δ * xs.length := by
    simpa only [win,(each s).1,Function.comp_apply] using (each s).2.bound hard
  have avg := bound_rows seeds xs (fun p => win (sample p.1 p.2)) (fun _ => True)
    den (δ * xs.length) (fun s _ => by simpa using one s)
  have fixed : den * hits (pairs seeds xs) (fun p => win (sample p.1 p.2)) ≤
      δ * (pairs seeds xs).length := by
    simpa only [hits,decide_true,List.countP_true,pairs_length,Nat.mul_left_comm] using avg
  apply Nat.le_of_mul_le_mul_left _ pos
  change _ * (den * hits ws win) ≤ _
  rw [Nat.mul_left_comm,← law win,Nat.mul_left_comm den]
  exact Nat.le_trans (Nat.mul_le_mul_left _ fixed) (Nat.le_of_eq (by ac_rfl))

/-- If one challenge reveals a task solution for every input, any
    exact reproduction of the joint law solves the task at least
    once per challenge list. The sampler may depend on its input. -/
theorem DistributionalComm.one_challenge {rs : List H} {r : H}
    {out : A × H → Y → Bool}
    (simple : DistributionalComm (pairs xs rs) Prod.fst xs data b (fun _ => True) out)
    (hard : Task.Hard xs (Comm data · b) Q δ den)
    (pos : 0 < xs.length) (mem : r ∈ rs) (solves : ∀ x, Q x (out (x,r))) :
    den ≤ δ * rs.length := by
  let win := fun p : A × H => True ∧ Q p.1 (out p)
  have count (l : List A) : l.length ≤ hits (pairs l rs) win := by
    rw [count_rows]
    induction l with
    | nil => exact Nat.le_refl _
    | cons x l ih =>
      have one : 0 < hits rs (fun s => win (x,s)) :=
        List.countP_pos_iff.mpr ⟨r,mem,by simp [win,solves]⟩
      rw [List.length_cons,List.map_cons,List.sum_cons,Nat.add_comm]
      exact Nat.add_le_add one ih
  have le := Nat.le_trans (Nat.mul_le_mul_left den (count xs)) (simple.bound hard)
  rw [pairs_length,Nat.mul_comm xs.length,← Nat.mul_assoc] at le
  exact Nat.le_of_mul_le_mul_right le pos

/-- On a rare family its mass suffices. Otherwise use the bound for a
    reproducible answer, regardless of how that property was proved. -/
theorem on_matches {E : W → Prop} {out : W → Y → Bool}
    (hard : Task.Hard xs (Comm data · b) Q δ den)
    (simple : α * ws.length < den * hits ws E →
      DistributionalComm ws task xs data b E out) :
    den * hits ws (fun w => E w ∧ Q (task w) (out w)) ≤ max α δ * ws.length := by
  by_cases large : α * ws.length < den * hits ws E
  · exact Nat.le_trans ((simple large).bound hard) (Nat.mul_le_mul_right _ (Nat.le_max_right _ _))
  · exact Nat.le_trans (Nat.mul_le_mul_left _ (hits.mono ws (fun _ h => h.1)))
      (Nat.le_trans (Nat.le_of_not_gt large) (Nat.mul_le_mul_right _ (Nat.le_max_left _ _)))

theorem add_errors {total count good bad : Nat} (split : count ≤ good + bad)
    (main : den * good ≤ num * total) (error : scale * bad ≤ err * total) :
    (den*scale) * count ≤ (num*scale + err*den) * total := by
  have a := Nat.mul_le_mul_left scale main
  rw [← Nat.mul_assoc,← Nat.mul_assoc,Nat.mul_comm scale den,Nat.mul_comm scale num] at a
  have e := Nat.mul_le_mul_left den error
  rw [← Nat.mul_assoc,← Nat.mul_assoc,Nat.mul_comm den err] at e
  refine Nat.le_trans (Nat.mul_le_mul_left _ split) ?_
  rw [Nat.mul_add,Nat.add_mul]
  exact Nat.add_le_add a e

/-- Average over a visible tape whose law is independent of the task draw.
Only the probability of acceptance outside the good event is added. -/
theorem lift_bound {accept : W → H → Prop} {view : W → H → Z} {E win : Z → W → Prop}
    (independent : IndependentView hs view)
    (error : AcceptedOutside ws hs accept view E err scale)
    (valid : ∀ z, den * hits ws (fun w => E z w ∧ win z w) ≤ num * ws.length) :
    let draws := pairs ws hs
    (den*scale) * hits draws (fun p => accept p.1 p.2 ∧ win (view p.1 p.2) p.1)
      ≤ (num*scale + err*den) * draws.length := by
  intro draws
  let good := fun (w : W) z => E z w ∧ win z w
  let bad := fun p : W × H => accept p.1 p.2 ∧ ¬E (view p.1 p.2) p.1
  obtain ⟨ref,law⟩ := independent
  have main : den * hits draws (fun p => good p.1 (view p.1 p.2)) ≤ num * draws.length := by
    have same : hits draws (fun p => good p.1 (view p.1 p.2)) =
        hits draws (fun p => good p.1 (ref p.2)) := by
      unfold draws
      rw [count_rows,count_rows]
      exact congrArg List.sum (congrArg (fun f => List.map f ws) (funext fun w => law w (good w)))
    rw [same,show draws = pairs ws hs from rfl,swap]
    have avg := bound_rows hs ws (fun p => good p.2 (ref p.1)) (fun _ => True)
      den (num * ws.length) (fun i _ => by simpa using valid (ref i))
    simpa [hits,Nat.mul_left_comm,Nat.mul_comm,Nat.mul_assoc] using avg
  have split := hits.split draws
    (a := fun p => accept p.1 p.2 ∧ win (view p.1 p.2) p.1)
    (b := fun p => good p.1 (view p.1 p.2)) (c := bad)
    (fun p ok => if v : E (view p.1 p.2) p.1 then .inl ⟨v,ok.2⟩ else .inr ⟨ok.1,v⟩)
  exact add_errors split main error

/-- One security theorem for any proof that the actual readout is simple
    on every sufficiently large matching family. -/
theorem Correspondence.joint {accept : W → H → Prop} {view : W → H → Z}
    {E : Z → W → Prop} {tr : Z → W → C.Trace}
    (corr : Correspondence (C := C) ws hs accept view E tr T err scale)
    (read : Z → Y → C.Gate)
    (hard : Task.Hard xs (Comm data · b) Q δ den)
    (simple : ∀ z, Matches (E z) (tr z) T (fun _ => True) (fun _ => True) →
      α * ws.length < den * hits ws (E z) →
      DistributionalComm ws task xs data b (E z) (fun w => tr z w ∘ read z)) :
    Task.Joint (pairs ws hs) (fun p => task p.1) (fun p => accept p.1 p.2)
      (fun p => tr (view p.1 p.2) p.1 ∘ read (view p.1 p.2))
      Q (max α δ * scale + err*den) (den*scale) :=
  lift_bound (win := fun z w => Q (task w) (tr z w ∘ read z)) corr.independent corr.error
    (fun z => on_matches hard (simple z (corr.matched z)))


/-- A gate lower bound on a function is a task bound for returning it.
    X can include auxiliary values, in particular the checked values. -/
theorem SizeLowerBound.task_bound {I : Type} {X : W → I → Bool} {L B : Nat}
    (hard : SizeLowerBound ws X T L δ den) (small : B < L) :
    Task.Hard ws (fun y => X ⟶[BitOp.eval,fun _ => True,B] y)
      (fun w y => y = T w) δ den := by
  rintro y ⟨D,g,f,p,ok⟩
  exact hard _ _ ⟨D,g,f,p,fun w good => (ok w trivial).trans good⟩ small

/-- A communication bound implies a conditional gate bound whenever
    the supplied values can be reproduced at the indicated prices.
    This argument also works for auxiliary values other than T. -/
theorem DistributionalComm.conditional {B g K : Nat}
    (simple : DistributionalComm ws task xs data ⟨b.cLoc,b.kLoc,g,K⟩ (fun _ => True) T)
    (hc : 1 ≤ b.cLoc) (hk : 2 ≤ b.kLoc) (work : g+B ≤ b.cTot) (bits : K+2*B ≤ b.kTot)
    (hard : Task.Hard xs (Comm data · b) Q δ den) :
    Task.Hard ws (fun y => T ⟶[BitOp.eval,fun _ => True,B] y)
      (fun w => Q (task w)) δ den := by
  intro y run
  have low := simple.recover (b := b) (fun _ _ => trivial) run hc hk work bits
  simpa only [true_and] using low.bound hard

/-- After transferring a bound on the residual circuit, a task bound
    given the checked values suffices. No communication bound is needed. -/
theorem Correspondence.conditional {I : Type} {X : W → I → Bool} {B : Nat}
    {accept : W → H → Prop} {view : W → H → Z} {Q : W → (Y → Bool) → Prop}
    {E : Z → W → Prop} {tr : Z → W → C.Trace}
    (corr : Correspondence (C := C) ws hs accept view E tr T err scale)
    (read : Z → Y → C.Gate)
    (hard : Task.Hard ws (fun y => Complexity.joint X T ⟶[BitOp.eval,fun _ => True,B] y)
      Q δ den)
    (residual : ∀ z, Matches (E z) (tr z) T (fun _ => True) (fun _ => True) →
      α * ws.length < den * hits ws (E z) →
      Complexity.joint X T ⟶[BitOp.eval,E z,B] tr z) :
    Task.Joint (pairs ws hs) Prod.fst (fun p => accept p.1 p.2)
      (fun p => tr (view p.1 p.2) p.1 ∘ read (view p.1 p.2))
      Q (max α δ * scale + err*den) (den*scale) := by
  apply lift_bound (win := fun z w => Q w (tr z w ∘ read z)) corr.independent corr.error
  intro z
  by_cases large : α * ws.length < den * hits ws (E z)
  · obtain ⟨D,c,f,p,ok⟩ := residual z (corr.matched z) large
    have bound := hard (fun w => trace D f (Complexity.joint X T) w ∘ (p ∘ read z))
      ⟨D,c,f,p ∘ read z,fun _ _ => rfl⟩
    refine Nat.le_trans (Nat.mul_le_mul_left _ (hits.mono _ ?_))
      (Nat.le_trans bound (Nat.mul_le_mul_right _ (Nat.le_max_right _ _)))
    rintro w ⟨hw,win⟩
    exact (congrArg (fun t => Q w (t ∘ read z)) (ok w hw)).mpr win
  exact Nat.le_trans (Nat.mul_le_mul_left _ (hits.mono ws (fun _ h => h.1)))
    (Nat.le_trans (Nat.le_of_not_gt large) (Nat.mul_le_mul_right _ (Nat.le_max_left _ _)))

/-- If sufficiently frequent agreement makes the entire readout simple,
    one of the two marginal probabilities must be small. E is fixed
    before the final draw. The readout can depend on that draw. -/
theorem either_rare {E : W → Prop} {accept : W → H → Prop} {out : H → W → Y → Bool}
    (error : AcceptedOutside ws hs accept (fun _ => id) (fun _ => E) err scale)
    (hard : Task.Hard xs (Comm data · b) Q δ den)
    (simple : α * ws.length < den * hits ws E → ∀ h,
      DistributionalComm ws task xs data b (fun _ => True) (out h)) :
    (den*scale) * hits (pairs ws hs) (fun p => accept p.1 p.2) ≤
        (α*scale + err*den) * (pairs ws hs).length ∨
    den * hits (pairs ws hs) (fun p => Q (task p.1) (out p.2 p.1)) ≤
        δ * (pairs ws hs).length := by
  by_cases large : α * ws.length < den * hits ws E
  · right
    rw [swap]
    have avg := bound_rows hs ws (fun p => Q (task p.2) (out p.1 p.2)) (fun _ => True)
      den (δ * ws.length) (fun i _ => by simpa using (simple large i).bound hard)
    simpa [hits,Nat.mul_left_comm,Nat.mul_comm,Nat.mul_assoc] using avg
  · left
    have h := lift_bound (win := fun _ _ => True) (hs := hs) (den := den) (num := α)
      ⟨id,fun _ _ => rfl⟩ error (fun _ => by simpa using Nat.le_of_not_gt large)
    simpa using h

/-- Either marginal bound also bounds joint success. -/
theorem joint_of_either {R P Y : Type} {runs : List R} {task : R → P} {accept : R → Prop}
    {out : R → Y} {Q : P → Y → Prop} {a b den : Nat}
    (h : den * hits runs accept ≤ a * runs.length ∨
         den * hits runs (fun r => Q (task r) (out r)) ≤ b * runs.length) :
    Task.Joint runs task accept out Q (max a b) den := by
  rcases h with h|h
  · exact Nat.le_trans (Nat.mul_le_mul_left _ (hits.mono _ (fun _ h => h.1)))
      (Nat.le_trans h (Nat.mul_le_mul_right _ (Nat.le_max_left _ _)))
  · exact Nat.le_trans (Nat.mul_le_mul_left _ (hits.mono _ (fun _ h => h.2)))
      (Nat.le_trans h (Nat.mul_le_mul_right _ (Nat.le_max_right _ _)))

end Verity.Transfer
