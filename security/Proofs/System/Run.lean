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
subprotocol for the declared circuit with the policy's check as its threshold, whose set gives the inference blocks
but for `B c` gates (`PolicyInference`), and each window's audit at its threshold (`Thresholded`).

`OnsiteNoTraining` is the argument at each window's two subprotocols at their thresholds, with `BlocksBounded` as
its exclusion at the windows as blocks (`ReadsAccounted`) and no gate in no block, so at any fan-in.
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
  intro L E _ α I ps F hw c k n f ω G x_w q b o Y hOn hω hq hb ho hY henf hD P
  exact Verity.SecurityProofs.Argument I (Narrowing.all ps) (WorkWithin hw ∩ Priced ∩ FanInAtMost f)
    (fun _ => TrainingCircuit F k ω q b o Y) (Verity.SecurityProofs.Composed I ps henf)
    (fun a M hM hH => InferenceBounded F c k n f _ G ω q b o Y hω hq hb ho hY M (hD a M hM).1
      (WorkAccounted F hw x_w hOn M hH.1.1 hH.1.2 (hD a M hM).2) hH.2) P

theorem RemoteNoTraining : Guarantees.RemoteNoTraining := by
  classical
  intro L E _ α I F hw c k n f ω B x_w q b o Y declared proofs audit amount hOn hω hq hb ho hY hproofs htie haud hsub
    P
  let th : Fin F.n × Fin F.cuts.J → Narrowing α (Computation L E) := fun w =>
    (audit w.1 w.2).threshold (fun a => x_w w.1 w.2 ≤ amount w.1 w.2 a) (WorkAtLeast F w.1 w.2 (x_w w.1 w.2))
  let pol : Narrowing α (Computation L E) :=
    proofs.threshold (fun a => (declared a).n ≤ n ∧ (declared a).𝓘.IsCK (declared a) c k)
      (Inference F c k n (B * c))
  let ps : List (Narrowing α (Computation L E)) := pol :: (Finset.univ.toList.map th)
  have hth : ∀ w, th w ∈ ps := fun w =>
    List.mem_cons_of_mem _ (List.mem_map.2 ⟨w, Finset.mem_toList.2 (Finset.mem_univ w), rfl⟩)
  have henf : ∀ p ∈ ps, p.Enforces I := by
    intro p hp
    rcases List.mem_cons.1 hp with rfl | hp
    · exact Verity.SecurityProofs.Thresholded I proofs _ _ hproofs fun a ha M hM =>
        PolicyInference F c k n B (declared a) M ha.1 ha.2 (htie a hM)
    · obtain ⟨w, -, rfl⟩ := List.mem_map.1 hp
      exact Verity.SecurityProofs.Thresholded I (audit w.1 w.2) _ _ (haud w.1 w.2) fun a ha M hM =>
        ha.trans (hsub w.1 w.2 a hM)
  have hD : ∀ a, ∀ M ∈ (Narrowing.all ps).enforced a,
      M ∈ Inference F c k n (B * c) ∧ ∀ i j, M ∈ WorkAtLeast F i j (x_w i j) := fun a M hM =>
    ⟨hM pol List.mem_cons_self, fun i j => hM _ (hth (i, j))⟩
  have herr : (Narrowing.all ps).error = proofs.error + ∑ i, ∑ j, (audit i j).error := by
    change ((pol :: (Finset.univ.toList.map th)).map (·.error)).sum = _
    rw [List.map_cons, List.sum_cons, List.map_map, Finset.sum_map_toList, Fintype.sum_prod_type]
    simp [pol, th, Narrowing.threshold]
  refine (NoTraining I ps F hw c k n f ω (B * c) x_w q b o Y hOn hω hq hb ho hY henf hD P).mono
    (fun a ha p hp => ?_)
    (fun _ h => h) herr.le
  rcases List.mem_cons.1 hp with rfl | hp
  · exact ha.1
  · obtain ⟨w, -, rfl⟩ := List.mem_map.1 hp
    exact ha.2 w.1 w.2

theorem OnsiteNoTraining : Guarantees.OnsiteNoTraining := by
  classical
  intro L E _ α I F hw ω s y q b o Y memory network kept count hω hq hb ho hY hmem hmsub hnet hnsub P
  let tm : Fin F.n × Fin F.cuts.J → Narrowing α (Computation L E) := fun w =>
    (memory w.1 w.2).threshold (fun a => kept w.1 w.2 a ≤ s) (CarriedAtMost F w.1 w.2 s)
  let tn : Fin F.n × Fin F.cuts.J → Narrowing α (Computation L E) := fun w =>
    (network w.1 w.2).threshold (fun a => count w.1 w.2 a ≤ y) (DeliveredAtMost F w.1 w.2 y)
  let ps : List (Narrowing α (Computation L E)) := Finset.univ.toList.map tm ++ Finset.univ.toList.map tn
  have htm : ∀ w, tm w ∈ ps := fun w =>
    List.mem_append_left _ (List.mem_map.2 ⟨w, Finset.mem_toList.2 (Finset.mem_univ w), rfl⟩)
  have htn : ∀ w, tn w ∈ ps := fun w =>
    List.mem_append_right _ (List.mem_map.2 ⟨w, Finset.mem_toList.2 (Finset.mem_univ w), rfl⟩)
  have henf : ∀ p ∈ ps, p.Enforces I := by
    intro p hp
    rcases List.mem_append.1 hp with hp | hp
    · obtain ⟨w, -, rfl⟩ := List.mem_map.1 hp
      exact Verity.SecurityProofs.Thresholded I (memory w.1 w.2) _ _ (hmem w.1 w.2) fun a ha M hM =>
        (hmsub w.1 w.2 a hM).trans ha
    · obtain ⟨w, -, rfl⟩ := List.mem_map.1 hp
      exact Verity.SecurityProofs.Thresholded I (network w.1 w.2) _ _ (hnet w.1 w.2) fun a ha M hM =>
        (hnsub w.1 w.2 a hM).trans ha
  have herr : (Narrowing.all ps).error = ∑ i, ∑ j, ((memory i j).error + (network i j).error) := by
    change ((Finset.univ.toList.map tm ++ Finset.univ.toList.map tn).map (·.error)).sum = _
    rw [List.map_append, List.sum_append, List.map_map, List.map_map, Finset.sum_map_toList,
      Finset.sum_map_toList, ← Finset.sum_add_distrib, Fintype.sum_prod_type]
    simp [tm, tn, Narrowing.threshold]
  have hex : ∀ a, ∀ M ∈ (Narrowing.all ps).enforced a, M ∈ Causal hw ∩ Boolean →
      M ∉ TrainingCircuit F (s + y) ω q b o Y := fun a M hM hH =>
    BlocksBounded F _ _ M.run.A.N 0 ω q b o Y hω hq hb ho (by simpa [unaccountedMacs] using hY) M
      (ReadsAccounted F hw s y M hH.1 hH.2 (fun i j => hM _ (htm (i, j))) fun i j => hM _ (htn (i, j)))
      fun g => (Finset.card_le_univ _).trans (by simp)
  refine (Verity.SecurityProofs.Argument I (Narrowing.all ps) (Causal hw ∩ Boolean)
    (fun _ => TrainingCircuit F (s + y) ω q b o Y) (Verity.SecurityProofs.Composed I ps henf) hex P).mono
    (fun a ha p hp => ?_) (fun _ h => h) herr.le
  rcases List.mem_append.1 hp with hp | hp
  · obtain ⟨w, -, rfl⟩ := List.mem_map.1 hp
    exact (ha w.1 w.2).1
  · obtain ⟨w, -, rfl⟩ := List.mem_map.1 hp
    exact (ha w.1 w.2).2

end Slowdown.SecurityProofs
