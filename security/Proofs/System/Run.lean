module

public import Definitions.System.Run
public import Proofs.Model.Argument
public import Proofs.Model.Secure
public import Proofs.Model.Circuits
public import Proofs.System.Policy

/-!
# A run every subprotocol accepts is not prohibited: the proofs

`SystemSecure` is the security argument (`Argument`) at the subprotocols together (`Composed`), with
`TrainingBounded` as its exclusion, `WorkSecure` the same with `WorkBounded`, and `NoTraining` the same with
`InferenceBounded` at the undeclared gates of `WorkAccounted`. `RemoteNoTraining` is `NoTraining` at the
subprotocol for the declared circuit with the policy's check as its threshold (`PolicyInference`) and each window's
audit at its threshold (`Thresholded`).
-/

@[expose] public section

namespace Slowdown.SecurityProofs

open Verity Slowdown.Security

theorem SystemSecure : Guarantees.SystemSecure := by
  intro L E _ _ α I ps F x_s x_b x_w y_b hw tb sh Y hOn htb hY henf hD P
  exact Verity.SecurityProofs.Argument I (Narrowing.all ps) (H hw) (fun a => Prohibited F tb (Y a))
    (Verity.SecurityProofs.Composed I ps henf)
    (fun a M hM hH => TrainingBounded F _ _ _ _ hw tb sh (Y a) hOn htb (hY a) M hH (hD a M hM hH).1 (hD a M hM hH).2)
    P

theorem WorkSecure : Guarantees.WorkSecure := by
  intro L E _ α I ps F x_w hw tb sh Y hOn hF hY henf hD P
  exact Verity.SecurityProofs.Argument I (Narrowing.all ps) (WorkWithin hw) (fun a => Prohibited F tb (Y a))
    (Verity.SecurityProofs.Composed I ps henf)
    (fun a M hM hH => WorkBounded F (x_w a) hw tb sh (Y a) hOn hF (hY a) M hH (hD a M hM hH).1 (hD a M hM hH).2) P

theorem NoTraining : Guarantees.NoTraining := by
  intro L E _ α I ps F hw c k n f ω x_w q b o Y hOn hω hq hb ho hY henf hD P
  exact Verity.SecurityProofs.Argument I (Narrowing.all ps) (WorkWithin hw ∩ Priced ∩ FanInAtMost f)
    (fun _ => TrainingCircuit F k ω q b o Y) (Verity.SecurityProofs.Composed I ps henf)
    (fun a M hM hH => InferenceBounded F c k n f _ ω q b o Y hω hq hb ho hY M (hD a M hM).1
      (WorkAccounted F hw x_w hOn M hH.1.1 hH.1.2 (hD a M hM).2) hH.2) P

theorem RemoteNoTraining : Guarantees.RemoteNoTraining := by
  classical
  intro L E _ α I F hw c k n f ω x_w q b o Y declared proofs audit amount hOn hω hq hb ho hY hproofs htie haud hsub P
  let th : Fin F.n × Fin F.cuts.J → Narrowing α (Computation L E) := fun w =>
    (audit w.1 w.2).threshold (fun a => x_w w.1 w.2 ≤ amount w.1 w.2 a) (WorkAtLeast F w.1 w.2 (x_w w.1 w.2))
  let pol : Narrowing α (Computation L E) :=
    proofs.threshold (fun a => InferenceOnly.CompliesAtMost c k n (declared a)) (Inference F c k n)
  let ps : List (Narrowing α (Computation L E)) := pol :: (Finset.univ.toList.map th)
  have hth : ∀ w, th w ∈ ps := fun w =>
    List.mem_cons_of_mem _ (List.mem_map.2 ⟨w, Finset.mem_toList.2 (Finset.mem_univ w), rfl⟩)
  have henf : ∀ p ∈ ps, p.Enforces I := by
    intro p hp
    rcases List.mem_cons.1 hp with rfl | hp
    · refine Verity.SecurityProofs.Thresholded I proofs _ _ hproofs fun a ha M hM => ?_
      refine PolicyInference F c k n M ?_
      have hd : M.declaredCircuit F = declared a := htie a hM
      show InferenceOnly.CompliesAtMost c k n (M.declaredCircuit F)
      rw [hd]
      exact ha
    · obtain ⟨w, -, rfl⟩ := List.mem_map.1 hp
      exact Verity.SecurityProofs.Thresholded I (audit w.1 w.2) _ _ (haud w.1 w.2) fun a ha M hM =>
        ha.trans (hsub w.1 w.2 a hM)
  have hD : ∀ a, ∀ M ∈ (Narrowing.all ps).enforced a,
      M ∈ Inference F c k n ∧ ∀ i j, M ∈ WorkAtLeast F i j (x_w i j) := fun a M hM =>
    ⟨hM pol List.mem_cons_self, fun i j => hM _ (hth (i, j))⟩
  have herr : (Narrowing.all ps).error = proofs.error + ∑ i, ∑ j, (audit i j).error := by
    change ((pol :: (Finset.univ.toList.map th)).map (·.error)).sum = _
    rw [List.map_cons, List.sum_cons, List.map_map, Finset.sum_map_toList, Fintype.sum_prod_type]
    simp [pol, th, Narrowing.threshold]
  refine (NoTraining I ps F hw c k n f ω x_w q b o Y hOn hω hq hb ho hY henf hD P).mono (fun a ha p hp => ?_)
    (fun _ h => h) herr.le
  rcases List.mem_cons.1 hp with rfl | hp
  · exact ha.1
  · obtain ⟨w, -, rfl⟩ := List.mem_map.1 hp
    exact ha.2 w.1 w.2

end Slowdown.SecurityProofs
