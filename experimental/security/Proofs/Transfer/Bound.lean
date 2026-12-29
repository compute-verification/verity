import security.Definitions.Transfer
import security.Proofs.Communication
import security.Proofs.Transfer.Finite

/-! Transfer from checked work to task success. A proof for one wiring
can preserve just the private answer. The same argument applies to a
list of possible wirings by bounding each subset of the original draws. -/
set_option autoImplicit false
namespace Verity.Transfer
open Verity Program InputComplexity Classical
variable {W H Z I J A D Y : Type} {C : CircuitDescription BitOp}
  {ws : List W} {hs : List H} {xs : List A} {X : W → I → Bool} {T : W → J → Bool}
  {task : W → A} {data : A → D → Bool} {Q : A → (Y → Bool) → Prop}
  {g K L h B num den err scale : Nat} {b : Cost}

/-- Fix one prover and a family E of matching inputs. On a sufficiently
    large E, any solver for T costs at least L. Each transfer proof uses that
    fact and a low-communication implementation of the supplied values to
    reproduce the private answer. A construction can expose extra byproducts
    V in its implementation without requiring the prover to expose them. -/
theorem on_matches {U : Type} {V : W → U → Bool} {E : W → Prop} {out : W → Y → Bool}
    {α δ : Nat}
    (hard : ComputationalHardness ws X T L α den)
    (simple : InformationalSimplicity ws X V task xs data b.cLoc b.kLoc g K)
    (taskHard : Task.Hard xs (Within data · b) Q δ den)
    (replay : α * ws.length < den * hits ws E →
      (∀ a, (X ⟶[BitOp.eval,E,a] T) → L ≤ a) →
      ∀ draw : A → W, Low b.cLoc b.kLoc data (Complexity.joint X V ∘ draw) g K →
        ∃ answer, Within data answer b ∧ ∀ x, E (draw x) → answer x = out (draw x)) :
    den * hits ws (fun w => E w ∧ Q (task w) (out w)) ≤ max α δ * ws.length := by
  by_cases large : α * ws.length < den * hits ws E
  · have floor (a) (solves : X ⟶[BitOp.eval,E,a] T) : L ≤ a :=
      Nat.le_of_not_lt fun lt => Nat.not_le_of_gt large (hard E a solves lt)
    obtain ⟨S,seeds,sample,pos,law,low⟩ := simple
    let win := fun w => E w ∧ Q (task w) (out w)
    have each (s : S) : den * hits xs (fun x => win (sample s x)) ≤ δ * xs.length := by
      obtain ⟨answer,cheap,ok⟩ := replay large floor _ (low s).2
      refine Nat.le_trans (Nat.mul_le_mul_left _ (hits.mono xs ?_)) (taskHard answer cheap)
      rintro x ⟨valid,yes⟩
      rw [ok _ valid]
      rw [(low s).1 x] at yes
      exact yes
    have avg := bound_rows seeds xs (fun p => win (sample p.1 p.2)) (fun _ => True)
      den (δ * xs.length) (fun s _ => by simpa using each s)
    have fixed : den * hits (pairs seeds xs) (fun p => win (sample p.1 p.2)) ≤
        δ * (pairs seeds xs).length := by
      simpa only [hits,decide_true,List.countP_true,pairs_length,Nat.mul_left_comm] using avg
    apply Nat.le_trans _ (Nat.mul_le_mul_right _ (Nat.le_max_right α δ))
    apply Nat.le_of_mul_le_mul_left _ pos
    change _ * (den * hits ws win) ≤ _
    rw [Nat.mul_left_comm,← law win,Nat.mul_left_comm den]
    exact Nat.le_trans (Nat.mul_le_mul_left _ fixed) (Nat.le_of_eq (by ac_rfl))
  · exact Nat.le_trans (Nat.mul_le_mul_left _ (hits.mono ws (fun _ h => h.1)))
      (Nat.le_trans (Nat.le_of_not_gt large) (Nat.mul_le_mul_right _ (Nat.le_max_left _ _)))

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
  have a := Nat.mul_le_mul_left scale main
  rw [← Nat.mul_assoc,← Nat.mul_assoc,Nat.mul_comm scale den,Nat.mul_comm scale num] at a
  have e := Nat.mul_le_mul_left den error
  rw [← Nat.mul_assoc,← Nat.mul_assoc,Nat.mul_comm den err] at e
  refine Nat.le_trans (Nat.mul_le_mul_left _ split) ?_
  rw [Nat.mul_add,Nat.add_mul]
  exact Nat.add_le_add a e

/-- For a fixed circuit it suffices to bound private success on each
    matching family. The answer comes from wires of that very circuit. -/
theorem Correspondence.joint {accept : W → H → Prop} {view : W → H → Z}
    {E : Z → W → Prop} {tr : Z → W → C.Trace}
    (corr : Correspondence (C := C) ws hs accept view E tr T err scale)
    (read : Z → Y → C.Gate)
    (bound : ∀ z, Matches (E z) (tr z) T (fun _ => True) (fun _ => True) →
      den * hits ws (fun w => E z w ∧ Q (task w) (tr z w ∘ read z)) ≤ num * ws.length) :
    Task.Joint (pairs ws hs) (fun p => task p.1) (fun p => accept p.1 p.2)
      (fun p => tr (view p.1 p.2) p.1 ∘ read (view p.1 p.2))
      Q (num*scale + err*den) (den*scale) :=
  lift_bound (win := fun z w => Q (task w) (tr z w ∘ read z)) corr.independent corr.error
    (fun z => bound z (corr.matched z))

end Verity.Transfer
