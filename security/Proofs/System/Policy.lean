module

public import Proofs.Model.Argument
public import Definitions.System.Policy
public import Proofs.Core.Game.Draw
public import Proofs.Core.Circuit
public import Proofs.ResourceAccounting.Actual.ServerBlocks

/-!
# The policy: the proof

`PolicyComplies` holds with no error: where the verifier accepts the circuit the developer declares, the
computation's declared circuit is that circuit.

`PolicyInference`: the declared circuit's blocks are the blocks. Each is declared gates of the developer's circuit
(`Computation.declaredGates`), and a set of gates inside a cut reads what it reads in the actual circuit
(`cut_into`), in the declared circuit and in the developer's alike.
-/

@[expose] public section

namespace Slowdown.SecurityProofs

open Verity Slowdown.Security ResourceAccounting ResourceAccounting.SecurityProofs.Actual Finset InferenceOnly

theorem PolicyComplies : Guarantees.PolicyComplies := by
  intro L E _ α I F policy declared h P
  exact sound_of_imp _ fun a (ha : policy (declared a)) =>
    show policy ((I.circuit P a).declaredCircuit F) from h P a ▸ ha

theorem PolicyInference : Guarantees.PolicyInference := by
  classical
  intro L E _ F c k n M hC
  obtain ⟨B, hB, P, hP⟩ := hC
  have hmem : ∀ u, ∀ g : Fin M.run.A.N, g ∈ P.gates u → g ∈ M.declared ∧
      g ∈ M.run.A.region (univ.biUnion F.server) (Set.Iio F.t) ∧ M.run.A.isInput g = false := by
    intro u g hg
    have hc : (M.run.A.cut (M.declaredGates F)).isInput g = false := (mem_filter.1 (P.gates_subset_computed u hg)).2
    have hgd : g ∈ M.declaredGates F := by
      by_contra h
      rw [cut_isInput_of_not_mem M.run.A h] at hc
      exact Bool.noConfusion hc
    exact ⟨(mem_inter.1 hgd).1, (mem_inter.1 hgd).2, (cut_isInput_of_mem M.run.A hgd).symm.trans hc⟩
  refine ⟨B, hB, fun u => P.gates u, fun u v huv => disjoint_left.2 fun g hu hv => huv ?_, ?_, fun u => ⟨hP.card u, ?_⟩⟩
  · exact Option.some_injective _ ((P.mem_gates.1 hu).symm.trans (P.mem_gates.1 hv))
  · ext g
    refine ⟨fun h => ?_, fun h => ?_⟩
    · obtain ⟨u, -, hu⟩ := mem_biUnion.1 h
      obtain ⟨hgd, hR, hgi⟩ := hmem u g hu
      exact mem_inter.2 ⟨mem_filter.2 ⟨mem_univ _, (cut_isInput_of_mem M.run.A hR).trans hgi⟩, hgd⟩
    · obtain ⟨hc, hgd⟩ := mem_inter.1 h
      have hc' : (M.run.A.cut (M.run.A.region (univ.biUnion F.server) (Set.Iio F.t))).isInput g = false :=
        (mem_filter.1 hc).2
      have hR : g ∈ M.run.A.region (univ.biUnion F.server) (Set.Iio F.t) := by
        by_contra h
        rw [cut_isInput_of_not_mem M.run.A h] at hc'
        exact Bool.noConfusion hc'
      have hgi : M.run.A.isInput g = false := (cut_isInput_of_mem M.run.A hR).symm.trans hc'
      have hgD : g ∈ M.declaredGates F := mem_inter.2 ⟨hgd, hR⟩
      have hi : (M.run.A.cut (M.declaredGates F)).isInput g = false := (cut_isInput_of_mem M.run.A hgD).trans hgi
      cases h : P.unit g with
      | none => exact absurd (((P.input_iff g).1 h).symm.trans hi) (by simp)
      | some u => exact mem_biUnion.2 ⟨u, mem_univ _, P.mem_gates.2 h⟩
  · have h1 : (M.run.A.cut (M.run.A.region (univ.biUnion F.server) (Set.Iio F.t))).into (P.gates u) =
        M.run.A.into (P.gates u) := cut_into M.run.A fun g hg => (hmem u g hg).2.1
    have h2 : (M.run.A.cut (M.declaredGates F)).into (P.gates u) = M.run.A.into (P.gates u) :=
      cut_into M.run.A fun g hg => mem_inter.2 ⟨(hmem u g hg).1, (hmem u g hg).2.1⟩
    change ((M.run.A.cut (M.run.A.region (univ.biUnion F.server) (Set.Iio F.t))).into (P.gates u) \
      M.registered).card ≤ k
    rw [h1, ← h2]
    exact hP.reads u

end Slowdown.SecurityProofs
