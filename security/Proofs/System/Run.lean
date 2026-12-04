module

public import Definitions.System.Run
public import Proofs.Model.Argument
public import Proofs.Model.Circuits
public import Proofs.Model.Resources
public import Proofs.System.Policy
public import Proofs.System.Proof
public import Proofs.System.Accounting.Compute
public import Proofs.System.Accounting.Memory
public import Proofs.System.Accounting.Network
public import Proofs.System.Accounting.Wipe

/-!
# A run every subprotocol accepts is not prohibited: the proofs

`RemoteNoTraining` is `Exhausted` at each window's work, with the compute rate its limit (`work_atMost`) and each
window's audit its proof of use (`audit_enforces`); beside them the subprotocol for the declared circuit with the
policy's check as its threshold, whose set gives the inference blocks but for `B c` gates (`PolicyInference`); and
what a training circuit needs is `TrainingNeedsWork`.

`OnsiteNoTraining` is the argument at each window's two subprotocols at their thresholds, each threshold's set the
feasible computations' bound, with what a training circuit needs outside the registered inputs as its exclusion
(`TrainingNeedsReads`).

`RemoteSecure` is `RemoteNoTraining` at the proof layer's narrowing (`ProofsDeclared`) and PoUW's at each window
(`ComputeWorkRun`). `OnsiteSecure` is `OnsiteNoTraining` at PoUS's at each window (`MemoryRegisteredRun`), which
with the hardware's memory bounds what the server carries (`MemoryAccounted`), and the attester's count on its
links, which with coverage bounds what entered (`CoveredCount`). `OnsiteWipeSecure` is `OnsiteNoTraining` at the
wipe's narrowing at each window (`WipeCarried`), whose set is the bound itself, and the same count.
-/

@[expose] public section

namespace Slowdown.SecurityProofs

open Verity Slowdown.Security

theorem RemoteNoTraining : Guarantees.RemoteNoTraining := by
  classical
  intro L E _ α I F hw c k n f ω B x_w q b o Y declared proofs audit amount hOn hω hq hb ho hY hproofs htie haud hsub
    P
  let pol : Narrowing α (Computation L E) :=
    proofs.threshold (fun a => (declared a).n ≤ n ∧ (declared a).𝓘.IsCK (declared a) c k)
      (Inference F c k n (B * c))
  have hpol : pol.Enforces I := Verity.SecurityProofs.Thresholded I proofs _ _ hproofs fun a ha M hM =>
    PolicyInference F c k n B (declared a) M ha.1 ha.2 (htie a hM)
  have hlim : ∀ (a : α) (w : Fin F.n × Fin F.cuts.J),
      (WorkWithin hw ∩ Priced ∩ FanInAtMost f) ∩ (Narrowing.all [pol]).enforced a ⊆
        (F.work w.1 w.2).AtMost (hw.compute (F.server w.1) * F.len w.2) := fun a w M hM =>
    work_atMost hw (hOn w.1) (F.cuts.τ w.2.castSucc) (F.cuts.τ w.2.succ) hM.1.1.1
  have hneed : ∀ a, Needs (fun w : Fin F.n × Fin F.cuts.J => F.work w.1 w.2) (fun _ => Computation.declared)
      (fun w => hw.compute (F.server w.1) * F.len w.2 - x_w w.1 w.2)
      ((WorkWithin hw ∩ Priced ∩ FanInAtMost f) ∩ (Narrowing.all [pol]).enforced a)
      (TrainingCircuit F k ω q b o Y) := fun a =>
    Needs.mono (TrainingNeedsWork F c k n f ω (B * c) (fun i j => hw.compute (F.server i) * F.len j - x_w i j) q b
      o Y hω hq hb ho hY) (fun _ => le_rfl) fun M hM => ⟨⟨hM.1.1.2, hM.1.2⟩, hM.2 pol List.mem_cons_self⟩
  have herr : ([pol].map (·.error)).sum + ∑ w : Fin F.n × Fin F.cuts.J, (audit w.1 w.2).error =
      proofs.error + ∑ i, ∑ j, (audit i j).error := by
    rw [Fintype.sum_prod_type]
    simp [pol, Narrowing.threshold]
  refine (Exhausted I [pol] (fun w : Fin F.n × Fin F.cuts.J => F.work w.1 w.2) (fun _ => Computation.declared)
    (fun w => (audit w.1 w.2).verdict) (fun w => amount w.1 w.2) (fun w => (audit w.1 w.2).error)
    (fun w => hw.compute (F.server w.1) * F.len w.2) (fun w => x_w w.1 w.2)
    (WorkWithin hw ∩ Priced ∩ FanInAtMost f) (fun _ => TrainingCircuit F k ω q b o Y) hlim
    (fun p hp => by rw [List.mem_singleton.1 hp]; exact hpol)
    (fun w => audit_enforces I (audit w.1 w.2) (F.work w.1 w.2) Computation.declared (amount w.1 w.2)
      (haud w.1 w.2) fun a => (hsub w.1 w.2 a).trans (workAtLeast_eq F w.1 w.2 _).subset)
    hneed P).mono (fun a ha => ⟨fun p hp => ?_, fun w => ha.2 w.1 w.2⟩) (fun _ h => h) herr.le
  rw [List.mem_singleton.1 hp]
  exact ha.1

theorem OnsiteNoTraining : Guarantees.OnsiteNoTraining := by
  classical
  intro L E _ α I F hw H ω s y q b o Y memory network kept count hω hq hb ho hY hH hmem hmsub hnet hnsub P
  let tm : Fin F.n × Fin F.cuts.J → Narrowing α (Computation L E) := fun w =>
    (memory w.1 w.2).threshold (fun a => kept w.1 w.2 a ≤ s) {M | M ∈ H → M ∈ CarriedAtMost F w.1 w.2 s}
  let tn : Fin F.n × Fin F.cuts.J → Narrowing α (Computation L E) := fun w =>
    (network w.1 w.2).threshold (fun a => count w.1 w.2 a ≤ y)
      {M | M ∈ H → M ∈ (F.delivered w.1 w.2).OutsideAtMost Computation.registered y}
  let ps : List (Narrowing α (Computation L E)) := Finset.univ.toList.map tm ++ Finset.univ.toList.map tn
  have htm : ∀ w, tm w ∈ ps := fun w =>
    List.mem_append_left _ (List.mem_map.2 ⟨w, Finset.mem_toList.2 (Finset.mem_univ w), rfl⟩)
  have htn : ∀ w, tn w ∈ ps := fun w =>
    List.mem_append_right _ (List.mem_map.2 ⟨w, Finset.mem_toList.2 (Finset.mem_univ w), rfl⟩)
  have henf : ∀ p ∈ ps, p.Enforces I := by
    intro p hp
    rcases List.mem_append.1 hp with hp | hp
    · obtain ⟨w, -, rfl⟩ := List.mem_map.1 hp
      exact Verity.SecurityProofs.Thresholded I (memory w.1 w.2) _ _ (hmem w.1 w.2) fun a ha M hM hM' =>
        (hmsub w.1 w.2 a ⟨hM', hM⟩).trans ha
    · obtain ⟨w, -, rfl⟩ := List.mem_map.1 hp
      exact Verity.SecurityProofs.Thresholded I (network w.1 w.2) _ _ (hnet w.1 w.2) fun a ha M hM hM' =>
        (hnsub w.1 w.2 a ⟨hM', hM⟩).trans ha
  have herr : (Narrowing.all ps).error = ∑ i, ∑ j, ((memory i j).error + (network i j).error) := by
    change ((Finset.univ.toList.map tm ++ Finset.univ.toList.map tn).map (·.error)).sum = _
    rw [List.map_append, List.sum_append, List.map_map, List.map_map, Finset.sum_map_toList,
      Finset.sum_map_toList, ← Finset.sum_add_distrib, Fintype.sum_prod_type]
    simp [tm, tn, Narrowing.threshold]
  have hex : ∀ a, ∀ M ∈ (Narrowing.all ps).enforced a, M ∈ H → M ∉ TrainingCircuit F (s + y) ω q b o Y :=
    fun a M hM hM' hT => by
    obtain ⟨k, hk⟩ := TrainingNeedsReads F hw ω s y q b o Y hω hq hb ho hY M ⟨hH hM', hT⟩
    rcases k with w | w
    · exact hk ((carriedAtMost_eq F w.1 w.2 s).subset (hM _ (htm w) hM'))
    · exact hk (hM _ (htn w) hM')
  refine (Verity.SecurityProofs.Argument I (Narrowing.all ps) H
    (fun _ => TrainingCircuit F (s + y) ω q b o Y) (Verity.SecurityProofs.Composed I ps henf) hex P).mono
    (fun a ha p hp => ?_) (fun _ h => h) herr.le
  rcases List.mem_append.1 hp with hp | hp
  · obtain ⟨w, -, rfl⟩ := List.mem_map.1 hp
    exact (ha w.1 w.2).1
  · obtain ⟨w, -, rfl⟩ := List.mem_map.1 hp
    exact (ha w.1 w.2).2

theorem RemoteSecure : Guarantees.RemoteSecure := by
  intro L E _ α I F hw d D Reg session A view c k n f ω B x_w q b o Y εks εbind work amount ε hOn hω hq hb ho hY hks
    hbind htie haud P
  exact RemoteNoTraining I F hw c k n f ω B x_w q b o Y (fun _ => d) (proofs F d D view B εks εbind)
    (fun i j => ⟨work i j, fun a => WorkAtLeast F i j (amount i j a), ENNReal.ofReal (ε i j)⟩) amount hOn hω hq hb
    ho hY (ProofsDeclared I F d D Reg session A view B εks εbind hks hbind htie) (fun _ => subset_rfl)
    (fun i j => ComputeWorkRun I F i j (work i j) (amount i j) (ε i j) (haud i j)) (fun _ _ _ => subset_rfl) P

theorem OnsiteSecure : Guarantees.OnsiteSecure := by
  intro L E _ _ α I F hw cert ω s y q b o Y memory network held count ε δ hOn hcov hω hq hb ho hY hmem hnet P
  exact OnsiteNoTraining I F hw (Causal hw ∩ Boolean ∩ HeldWithin hw ∩ DeliveredWithin hw) ω s y q b o Y
    (fun i j => ⟨memory i j, fun a => RegisteredHeldAtLeast F i j (held i j a), ENNReal.ofReal (ε i j)⟩)
    (fun i j => countOn F i j hw cert (network i j) (count i j) (δ i j))
    (fun i j a => hw.M (F.server i) - held i j a) count hω hq hb ho hY (fun _ hM => hM.1.1)
    (fun i j => MemoryRegisteredRun I F i j (memory i j) (held i j) (ε i j) (hmem i j))
    (fun i j a M hM => MemoryAccounted F hw i j (held i j a) hOn M hM.1.1.2 hM.2) hnet
    (fun i j a M hM => atMost_subset_outsideAtMost _ _ _ ((deliveredAtMost_eq F i j (count i j a)).subset
      ((CoveredCount F hw cert i j M (hcov i) hM.1.2).trans (le_of_eq hM.2)))) P

theorem OnsiteWipeSecure : Guarantees.OnsiteWipeSecure := by
  intro L E _ _ α I F hw cert ω s y q b o Y memory network count N kc bl qp M Eg κ g prf adv δ hcov hω hq hb ho hY
    hwipe hnet P
  exact (OnsiteNoTraining I F hw (Causal hw ∩ Boolean ∩ DeliveredWithin hw) ω s y q b o Y
    (fun i j => wipe F i j (memory i j) s (Pous.StreamedWipe.bound N kc bl qp M Eg g + adv))
    (fun i j => countOn F i j hw cert (network i j) (count i j) (δ i j)) (fun _ _ _ => s) count hω hq hb ho hY
    (fun _ hM => hM.1)
    (fun i j => WipeCarried I F i j (memory i j) s N kc bl qp M Eg κ g prf adv (hwipe i j))
    (fun _ _ _ _ hM => hM.2) hnet
    (fun i j a M hM => atMost_subset_outsideAtMost _ _ _ ((deliveredAtMost_eq F i j (count i j a)).subset
      ((CoveredCount F hw cert i j M (hcov i) hM.1.2).trans (le_of_eq hM.2)))) P).mono
    (fun a ha i j => ⟨⟨(ha i j).1, le_rfl⟩, (ha i j).2⟩) (fun _ h => h) le_rfl

end Slowdown.SecurityProofs
