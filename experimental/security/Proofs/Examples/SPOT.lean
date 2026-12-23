import verity.circuits.Repeat
import security.Definitions.Protocols.SPOT
import security.Proofs.Examples.Boolean

namespace Verity.Example.SPOT
open Binary Security

-- x ↦ x XOR x ↦ 0. Only the last bit is a circuit output.
private abbrev d : CircuitDescription Op where
  size := 3
  gate
    | ⟨0,_⟩ => .input
    | ⟨1,_⟩ => .apply .add (fun _ => 0)
    | ⟨2,_⟩ => .apply .add (fun _ => 1)
  outputCount := 1
  output _ := 2

private def block (lastOnly : Bool) (g : Fin 3) := lastOnly = false ∨ g = 2
private def io (g : Fin 3) := some (g == 1)

/-- The two overlapping blocks pass separately. The middle bit is internal
    to the whole circuit, but is a claimed input of the last operation. -/
theorem overlap :
    (∀ b, LocallyCorrect d eval io (block b)) ∧
    ¬Sampled id (fun b t => ∀ g, d.boundary (block b) g → io g = some (t g))
      (fun b t => ∀ g, block b g → d.correctAt eval t g) := by
  constructor
  · rintro (_|_)
    · refine ⟨fun _ => false,?_,?_⟩
      · intro g edge
        by_cases h : g = (1 : Fin 3)
        · subst g
          rcases edge with (⟨_,h⟩ | ⟨h,_⟩) | ⟨_,⟨i,h⟩ | ⟨k,h,_⟩⟩
          · exact absurd h (by decide)
          · exact absurd (.inl rfl) h
          · exact absurd h (by change (2 : Fin 3) ≠ 1; decide)
          · exact absurd (.inl rfl) h
        · change some ((_ : Fin 3) == 1) = some false
          exact congrArg some (beq_eq_false_iff_ne.mpr h)
      · intro g _
        match g with
        | ⟨0,_⟩ => trivial
        | ⟨1,_⟩ | ⟨2,_⟩ => rfl
    · refine ⟨fun g => g == (1 : Fin 3), fun _ _ => rfl, ?_⟩
      rintro g (h|rfl)
      · contradiction
      · rfl
  · rintro ⟨t,h⟩
    have a := (h false).2 (1 : Fin 3) (.inl rfl)
    have b := (h true).1 (1 : Fin 3)
      (.inl (.inr ⟨by unfold block; decide, (2 : Fin 3), .inr rfl, by change (1 : Fin 3) ∈ [1,1]; decide⟩))
    change t (1 : Fin 3) = (t (0 : Fin 3) ^^ t (0 : Fin 3)) at a
    change some true = some (t (1 : Fin 3)) at b
    cases e : t (0 : Fin 3) <;> simp [e] at a <;> simp [a] at b

/-- Checking the leaf returned by the circuit query checks exactly
    the child's gates, including at the ends of a scan. -/
theorem query_child {O : Nat → Type} {u groups width a : Nat}
    (ops : Fin (groups * width) → O a)
    (src : (j : Fin (groups * width)) → Fin a → Fin (u + j.val))
    (b : Fin groups) (k : Fin width) :
    ∃ leaf, (Repeat.scan ops src).query [(Partition.index b k).val] = some leaf ∧
      ∀ g, leaf.contains g = true ↔ (Repeat.grouped u groups width).child b k g := by
  obtain ⟨member,found⟩ := Repeat.grouped_query ops src b k
  refine ⟨_,found,?_⟩
  intro (g : Fin (u + groups * width))
  change (g == Repeat.result u (Partition.index b k)) = true ↔ _
  rw [beq_iff_eq]
  constructor
  · rintro rfl
    exact member
  · intro h
    change (if h : g.val < u then none else
      (Partition.uniform groups width).assign ⟨g.val-u, by omega⟩) = some ⟨b,k⟩ at h
    split at h
    · contradiction
    next outside =>
      have eq := congrArg (fun i : Partition.Child (fun _ : Fin groups => width) =>
        i.fst.val * width + i.snd.val) (Option.some.inj h)
      change (g.val-u) / width * width + (g.val-u) % width = b.val * width + k.val at eq
      rw [Nat.mul_comm, Nat.div_add_mod] at eq
      apply Fin.ext
      change g.val = u + (b.val * width + k.val)
      omega

-- Each parent has two children. Both designs sample every child with
-- probability 1/2. They differ when both parents are incorrect.
private def together : Verity.SPOT.SamplingDesign Unit Bool (fun _ : Bool => 2) :=
  .joint (fun _ => [false,true]) (fun _ r => some [⟨r,0⟩,⟨r,1⟩])

private def across : Verity.SPOT.SamplingDesign Unit Bool (fun _ : Bool => 2) :=
  .joint (fun _ => [false,true]) fun _ r =>
    let k : Fin 2 := if r then 1 else 0
    some [⟨false,k⟩,⟨true,k⟩]

private def frequency (s : Verity.SPOT.SamplingDesign Unit Bool (fun _ : Bool => 2))
    (b : Bool) (k : Fin 2) :=
  [false,true].countP fun r => (s.stageTwo () r).any fun xs =>
    xs.any fun i => i.fst == b && i.snd == k

theorem same_marginals :
    ∀ b k, frequency together b k = 1 ∧ frequency across b k = 1 := by decide

private def both (m : Bool → Bool) := ∀ b, m b = true

/-- Sampling both children of one parent always finds an incorrect child
    if both parents are incorrect. -/
theorem together_coverage : Coverage together [()] [false,true] both ⟨0,1⟩ := by
  refine ⟨by decide,by decide,?_⟩
  intro M lost bad forced
  refine Nat.le_of_eq (List.countP_eq_zero.mpr ?_)
  rintro ⟨a,r⟩ _
  have parent : r ∈ together.stageOne a := by cases a <;> cases r <;> decide
  obtain ⟨k,hk⟩ := forced a (by simp) r parent (lost r)
  intro h
  have good := @of_decide_eq_true (Selected together (a,r) (fun b i => ¬bad a b i))
    (Classical.propDecidable _) h
  have choices : together.stageTwo a r = some [⟨r,0⟩,⟨r,1⟩] := by cases r <;> rfl
  unfold Selected at good
  simp only [choices] at good
  have hk' : k = 0 ∨ k = 1 := (by decide : ∀ i : Fin 2, i = 0 ∨ i = 1) k
  exact good ⟨r,k⟩ (by rcases hk' with rfl|rfl <;> simp) hk

/-- Sampling the same index in both parents can accept if both incorrect
    children have index zero and the challenge selects index one. -/
theorem across_coverage : ¬ Coverage across [()] [false,true] both ⟨0,1⟩ := by
  classical
  intro c
  let bad := fun (_ : Unit) (_ : Bool) (k : Fin 2) => k = 0
  have bound := c.2.2 (fun _ => true) (fun _ => rfl) bad (fun _ _ _ _ _ => ⟨0,rfl⟩)
  have zero := List.countP_eq_zero.mp (Nat.eq_zero_of_le_zero bound)
  apply zero ((),true) (by simp)
  apply decide_eq_true
  change ∀ i ∈ ([⟨false,1⟩,⟨true,1⟩] : List (Partition.Child (fun _ : Bool => 2))), i.2 ≠ 0
  simp

end Verity.Example.SPOT
