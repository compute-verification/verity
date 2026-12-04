module

public import Definitions.System.Policy
public import Proofs.Core.Circuit

/-!
# The policy: the proof

`PolicyInference`: the blocks are the images of `d`'s inference blocks that hold none of the `B` proof blocks. A
gate of such a block is in a proof block outside the `B` (a proof block lies inside one inference block), so it is
a declared computed gate that reads only images of what it reads in `d`, and what such a block reads from outside
itself and the registered inputs is the image of what it reads so in `d`. A declared computed gate in no such image
is the image of a gate of one of the other inference blocks, at most `B` of at most `c` gates each.
-/

@[expose] public section

namespace Slowdown.SecurityProofs

open Verity Slowdown.Security ResourceAccounting Finset

theorem PolicyInference : Guarantees.PolicyInference := by
  classical
  intro L E _ F c k n B d M hn hP hM
  obtain ⟨S, hS, gate, hθ, hsurj, hinj, hgood⟩ := hM
  let J : Finset (Fin d.n) := S.image d.refines.parent
  have hJ : J.card ≤ B := card_image_le.trans hS
  have hproof : ∀ g u, d.𝓘.unit g = some u → u ∉ J → ∃ p, d.P.unit g = some p ∧ p ∉ S := by
    intro g u hg hu
    have hsub := d.refines.sub g
    rw [hg] at hsub
    cases hp : d.P.unit g with
    | none =>
      rw [hp] at hsub
      exact absurd hsub (by simp)
    | some p =>
      rw [hp, Option.map_some] at hsub
      refine ⟨p, rfl, fun hpS => hu ?_⟩
      rw [Option.some_injective _ hsub]
      exact mem_image_of_mem _ hpS
  let Q : Fin d.n → Finset (Fin (M.circuit F).D.N) := fun u => if u ∈ J then ∅ else (d.𝓘.gates u).image gate
  have hQin : ∀ u, u ∈ J → Q u = ∅ := fun u hu => if_pos hu
  have hQout : ∀ u, u ∉ J → Q u = (d.𝓘.gates u).image gate := fun u hu => if_neg hu
  refine ⟨d.n, hn, Q, fun u v huv => disjoint_left.2 fun x hxu hxv => huv ?_, fun x hx => ?_, ?_, fun u => ?_⟩
  · by_cases hu : u ∈ J
    · rw [hQin u hu] at hxu
      exact absurd hxu (notMem_empty _)
    by_cases hv : v ∈ J
    · rw [hQin v hv] at hxv
      exact absurd hxv (notMem_empty _)
    rw [hQout u hu] at hxu
    rw [hQout v hv] at hxv
    obtain ⟨g, hg, rfl⟩ := mem_image.1 hxu
    obtain ⟨h, hh, hgh⟩ := mem_image.1 hxv
    obtain ⟨p, hp, hpS⟩ := hproof g u (d.𝓘.mem_gates.1 hg) hu
    obtain ⟨p', hp', hpS'⟩ := hproof h v (d.𝓘.mem_gates.1 hh) hv
    have hEq : h = g := hinj h g p' p hp' hp hpS' hpS hgh
    subst hEq
    exact Option.some_injective _ ((d.𝓘.mem_gates.1 hg).symm.trans (d.𝓘.mem_gates.1 hh))
  · obtain ⟨u, -, hxu⟩ := mem_biUnion.1 hx
    by_cases hu : u ∈ J
    · rw [hQin u hu] at hxu
      exact absurd hxu (notMem_empty _)
    rw [hQout u hu] at hxu
    obtain ⟨g, hg, rfl⟩ := mem_image.1 hxu
    obtain ⟨p, hp, hpS⟩ := hproof g u (d.𝓘.mem_gates.1 hg) hu
    exact (hgood g p hp hpS).1
  · have hsub : ((M.circuit F).D.computed ∩ M.declared) \ univ.biUnion Q ⊆
        (J.biUnion fun u => d.𝓘.gates u).image gate := by
      intro x hx
      obtain ⟨hxd, hxQ⟩ := mem_sdiff.1 hx
      obtain ⟨g, hg, rfl⟩ := mem_image.1 (hsurj hxd)
      have hgi : d.D.isInput g = false := (mem_filter.1 hg).2
      cases hu : d.𝓘.unit g with
      | none => exact absurd (((d.𝓘.input_iff g).1 hu).symm.trans hgi) (by simp)
      | some u =>
        by_cases huJ : u ∈ J
        · exact mem_image_of_mem _ (mem_biUnion.2 ⟨u, huJ, d.𝓘.mem_gates.2 hu⟩)
        · refine absurd (mem_biUnion.2 ⟨u, mem_univ _, ?_⟩) hxQ
          rw [hQout u huJ]
          exact mem_image_of_mem _ (d.𝓘.mem_gates.2 hu)
    calc (((M.circuit F).D.computed ∩ M.declared) \ univ.biUnion Q).card
        ≤ ((J.biUnion fun u => d.𝓘.gates u).image gate).card := card_le_card hsub
      _ ≤ (J.biUnion fun u => d.𝓘.gates u).card := card_image_le
      _ ≤ ∑ u ∈ J, (d.𝓘.gates u).card := card_biUnion_le
      _ ≤ ∑ _u ∈ J, c := sum_le_sum fun u _ => hP.card u
      _ = J.card * c := by rw [sum_const, smul_eq_mul]
      _ ≤ B * c := Nat.mul_le_mul_right c hJ
  · by_cases hu : u ∈ J
    · rw [hQin u hu]
      simp [RegisteredCircuit.unregistered, Circuit.into]
    rw [hQout u hu]
    refine ⟨card_image_le.trans (hP.card u), ?_⟩
    have hsub : (M.circuit F).unregistered ((d.𝓘.gates u).image gate) ⊆
        (d.unregistered (d.𝓘.gates u)).image gate := by
      intro x hx
      obtain ⟨hxin, hxθ⟩ := mem_sdiff.1 hx
      obtain ⟨hxS, y, hy, hxy⟩ := (mem_filter.1 hxin).2
      obtain ⟨g, hg, rfl⟩ := mem_image.1 hy
      obtain ⟨p, hp, hpS⟩ := hproof g u (d.𝓘.mem_gates.1 hg) hu
      obtain ⟨a, ha, rfl⟩ := mem_image.1 ((hgood g p hp hpS).2 hxy)
      exact mem_image_of_mem _ (mem_sdiff.2 ⟨mem_filter.2 ⟨mem_univ _,
        fun haS => hxS (mem_image_of_mem _ haS), g, hg, ha⟩, fun haθ => hxθ (hθ a haθ)⟩)
    exact (card_le_card hsub).trans (card_image_le.trans (hP.reads u))

end Slowdown.SecurityProofs
