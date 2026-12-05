module

public import Definitions.System.Policy.InferenceOnly
public import Proofs.Model.Argument
public import Proofs.Core.Circuit
public import Proofs.InferenceOnly.CompliesCK

/-!
# The policy: the proof

`PolicySound` is `PolicyInference` at every output: the policy's set follows from the proof layer's where its
check passes, so it is sound on it with no error (`Layer.soundOver_of_subset`).

`PolicyInference`: the blocks are the images of the partition's blocks that hold none of the `B` proof blocks. A
gate of such a block is in a proof block outside the `B` (a proof block lies inside one block), so it is a declared
computed gate that reads only images of what it reads in `d`, and what such a block reads from outside itself and
the registered inputs is the image of what it reads so in `d`. A declared computed gate in no such image is the
image of a gate of one of the other blocks, at most `B` of at most `c` gates each.

The registered compiler's inference blocks are such a partition (`compliesNested_of_blocks`), so a Boolean `d`
whose inference blocks comply at a rate passes the check (`compliesNested_of_rate`), and the verdict at nested
blocks gives the policy's own (`compliesAtMost_of_nested`). A `d` with a gate wider than a bit passes it at the bit
level (`compliesNested_bits`): at `d.bits`, its bit-level expansion with its constants registered, whose inference
blocks and proof blocks are the expansions of `d`'s.
-/

@[expose] public section

namespace Verity

/-- **The declared circuit at the bit level, with its blocks**: `d`'s bit-level expansion with its constants
registered (`RegisteredCircuit.constInputs`, `RegisteredCircuit.expand`), its inference blocks and proof blocks the
expansions of `d`'s, a bit in its gate's block and a constant's bits in none. -/
def RegisteredCircuit.bits (d : RegisteredCircuit) : RegisteredCircuit :=
  .ofOutput ⟨d.D.constInputs.expand, d.constInputs.expand.θ, d.constInputs.expand.θ_input, d.n,
    d.𝓘.constInputs.expand, d.m, d.P.constInputs.expand,
    ⟨d.refines.parent, fun b => by
      show (if d.D.isConst (d.D.constInputs.unbit b).1 = true then none
          else d.𝓘.unit (d.D.constInputs.unbit b).1) =
        (if d.D.isConst (d.D.constInputs.unbit b).1 = true then none
          else d.P.unit (d.D.constInputs.unbit b).1).map d.refines.parent
      cases d.D.isConst (d.D.constInputs.unbit b).1
      · simpa using d.refines.sub _
      · simp⟩,
    .flat _, 0, fun _ => le_rfl⟩

end Verity

namespace Slowdown.SecurityProofs

open Verity Slowdown.Security ResourceAccounting Finset

/-- The registered compiler's inference blocks, at most `n` and a `(c, k)`-partition, pass the check. -/
theorem compliesNested_of_blocks {c k n : ℕ} {d : RegisteredCircuit} (hn : d.n ≤ n) (h : d.𝓘.IsCK d c k) :
    CompliesNested c k n d :=
  ⟨d.n, hn, d.𝓘, ⟨d.refines⟩, h⟩

/-- **The policy at a rate, at the inference blocks, passes the check.** A Boolean `d` whose every inference block
has at most `Γ` gates and reads at most `α` unregistered input bits per gate, the bounds
`InferenceOnly.CompliesRate` states, passes the check at `(Γ, ⌊αΓ⌋)` and its own number of inference blocks. -/
theorem compliesNested_of_rate {Γ : ℕ} {α : ℝ} {d : RegisteredCircuit} (hB : d.D.Boolean)
    (h : ∀ u, d.D.size (d.𝓘.gates u) ≤ Γ ∧
      (InferenceOnly.freshInput d (d.𝓘.gates u) : ℝ) ≤ α * d.D.size (d.𝓘.gates u)) :
    CompliesNested Γ ⌊α * Γ⌋₊ d.n d :=
  compliesNested_of_blocks le_rfl (InferenceOnly.SecurityProofs.isCK_of_rate hB h)

/-- **The policy at a rate passes the check at the bit level.** A `d` whose gates are at most `W` bits wide and whose
every inference block has at most `Γ` gates and reads at most `α` unregistered input bits per gate passes the check
at the bit level, at `(ΓW, ⌊αΓW⌋)` and its own number of inference blocks. -/
theorem compliesNested_bits {Γ W : ℕ} {α : ℝ} {d : RegisteredCircuit}
    (h : ∀ u, d.D.size (d.𝓘.gates u) ≤ Γ ∧
      (InferenceOnly.freshInput d (d.𝓘.gates u) : ℝ) ≤ α * d.D.size (d.𝓘.gates u))
    (hW : ∀ g, d.D.w g ≤ W) :
    CompliesNested (Γ * W) ⌊α * (Γ * W : ℕ)⌋₊ d.n d.bits := by
  have hck := InferenceOnly.SecurityProofs.constInputs_expand_isCK h hW
  exact compliesNested_of_blocks le_rfl ⟨hck.boolean, hck.card, hck.reads⟩

/-- The verdict at nested blocks gives the policy's own. -/
theorem compliesAtMost_of_nested {c k n : ℕ} {d : RegisteredCircuit} (h : CompliesNested c k n d) :
    InferenceOnly.CompliesAtMost c k n d := by
  obtain ⟨B, hB, Q, -, hQ⟩ := h
  exact ⟨B, hB, Q, hQ⟩

theorem PolicyInference : Guarantees.PolicyInference := by
  classical
  intro L E _ F c k n B d M hd hM
  obtain ⟨m, hn, T, ⟨r⟩, hP⟩ := hd
  obtain ⟨S, hS, gate, hθ, hsurj, hinj, hgood⟩ := hM
  let J : Finset (Fin m) := S.image r.parent
  have hJ : J.card ≤ B := card_image_le.trans hS
  have hproof : ∀ g u, T.unit g = some u → u ∉ J → ∃ p, d.P.unit g = some p ∧ p ∉ S := by
    intro g u hg hu
    have hsub := r.sub g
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
  let Q : Fin m → Finset (Fin (M.circuit F).D.N) := fun u => if u ∈ J then ∅ else (T.gates u).image gate
  have hQin : ∀ u, u ∈ J → Q u = ∅ := fun u hu => if_pos hu
  have hQout : ∀ u, u ∉ J → Q u = (T.gates u).image gate := fun u hu => if_neg hu
  refine ⟨m, hn, Q, fun u v huv => disjoint_left.2 fun x hxu hxv => huv ?_, fun x hx => ?_, ?_, fun u => ?_⟩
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
    obtain ⟨p, hp, hpS⟩ := hproof g u (T.mem_gates.1 hg) hu
    obtain ⟨p', hp', hpS'⟩ := hproof h v (T.mem_gates.1 hh) hv
    have hEq : h = g := hinj h g p' p hp' hp hpS' hpS hgh
    subst hEq
    exact Option.some_injective _ ((T.mem_gates.1 hg).symm.trans (T.mem_gates.1 hh))
  · obtain ⟨u, -, hxu⟩ := mem_biUnion.1 hx
    by_cases hu : u ∈ J
    · rw [hQin u hu] at hxu
      exact absurd hxu (notMem_empty _)
    rw [hQout u hu] at hxu
    obtain ⟨g, hg, rfl⟩ := mem_image.1 hxu
    obtain ⟨p, hp, hpS⟩ := hproof g u (T.mem_gates.1 hg) hu
    exact (hgood g p hp hpS).1
  · have hsub : ((M.circuit F).D.computed ∩ M.declared) \ univ.biUnion Q ⊆
        (J.biUnion fun u => T.gates u).image gate := by
      intro x hx
      obtain ⟨hxd, hxQ⟩ := mem_sdiff.1 hx
      obtain ⟨g, hg, rfl⟩ := mem_image.1 (hsurj hxd)
      have hgi : d.D.isInput g = false := (mem_filter.1 hg).2
      cases hu : T.unit g with
      | none => exact absurd (((T.input_iff g).1 hu).symm.trans hgi) (by simp)
      | some u =>
        by_cases huJ : u ∈ J
        · exact mem_image_of_mem _ (mem_biUnion.2 ⟨u, huJ, T.mem_gates.2 hu⟩)
        · refine absurd (mem_biUnion.2 ⟨u, mem_univ _, ?_⟩) hxQ
          rw [hQout u huJ]
          exact mem_image_of_mem _ (T.mem_gates.2 hu)
    calc (((M.circuit F).D.computed ∩ M.declared) \ univ.biUnion Q).card
        ≤ ((J.biUnion fun u => T.gates u).image gate).card := card_le_card hsub
      _ ≤ (J.biUnion fun u => T.gates u).card := card_image_le
      _ ≤ ∑ u ∈ J, (T.gates u).card := card_biUnion_le
      _ ≤ ∑ _u ∈ J, c := sum_le_sum fun u _ => hP.card u
      _ = J.card * c := by rw [sum_const, smul_eq_mul]
      _ ≤ B * c := Nat.mul_le_mul_right c hJ
  · by_cases hu : u ∈ J
    · rw [hQin u hu]
      simp [RegisteredCircuit.unregistered, Circuit.into]
    rw [hQout u hu]
    refine ⟨card_image_le.trans (hP.card u), ?_⟩
    have hsub : (M.circuit F).unregistered ((T.gates u).image gate) ⊆
        (d.unregistered (T.gates u)).image gate := by
      intro x hx
      obtain ⟨hxin, hxθ⟩ := mem_sdiff.1 hx
      obtain ⟨hxS, y, hy, hxy⟩ := (mem_filter.1 hxin).2
      obtain ⟨g, hg, rfl⟩ := mem_image.1 hy
      obtain ⟨p, hp, hpS⟩ := hproof g u (T.mem_gates.1 hg) hu
      obtain ⟨a, ha, rfl⟩ := mem_image.1 ((hgood g p hp hpS).2 hxy)
      exact mem_image_of_mem _ (mem_sdiff.2 ⟨mem_filter.2 ⟨mem_univ _,
        fun haS => hxS (mem_image_of_mem _ haS), g, hg, ha⟩, fun haθ => hxθ (hθ a haθ)⟩)
    exact (card_le_card hsub).trans (card_image_le.trans (hP.reads u))

theorem PolicySound : Guarantees.PolicySound := by
  intro L E _ α I F c k n B declared proofs h
  exact Layer.soundOver_of_subset I [proofs] _ fun a ha M hM =>
    PolicyInference F c k n B (declared a) M ha (h a (hM proofs List.mem_cons_self))

end Slowdown.SecurityProofs
