module

public import evidence.Proofs.Training.Efficiency
public import security.Proofs.Accounting.Declared

/-! The program can vary its actual computation. Even the declaration may
    change. Here the prior counts the choice of description, selected values
    and registered inputs jointly, conditional on a fixed store. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Learning
open Accounting
variable {Op : Nat → Type} {d g b m a : Nat} {eval : ∀ {i}, Op i → Bits i → Bool}
    {E F one : Trial d → Prop} {y : Trial d → Bits d}

/-- Use the existing policy test inside each choice. The reconstruction
    hypothesis still has to hold across all choices. The selector cannot
    silently act as free instructions to the comparison circuit. -/
theorem from_policy {I J R Block : Type} {u h r n c k : Nat}
    (raw : Trial d → I → Bool) (prior : Trial d → R)
    (D : R → CircuitDescription Op) (x : ∀ a, Trial d → (D a).Trace)
    (reg : ∀ a, (D a).Gate → Bool) (blockOf : ∀ a, (D a).Gate → Fin n)
    (choose : ∀ a, J → (D a).Gate)
    (M : Trial d → Block → Prop) (score : (Block → Prop) → Nat)
    (inputs : ∀ s, separate (fun z => E (s,z)) (fun z => raw (s,z)))
    (budget : ∀ s, possibilities (fun z => E (s,z)) (fun z => prior (s,z)) (2^r))
    (registered : ∀ s a z z', E (s,z) → E (s,z') → prior (s,z) = a → prior (s,z') = a →
      ∀ i, (D a).computed i = false → reg a i = true → x a (s,z) i = x a (s,z') i)
    (policy : ∀ a, (D a).policy (reg a) (blockOf a) c k = true)
    (ops : ∀ a j, (D a).computed (choose a j) = true)
    (spot : ∀ w, E w → score (M w) ≤ h)
    (recoverOutput : ∀ s, (∀ z, E (s,z) → score (M (s,z)) ≤ h) →
      (fun z => let a := prior (s,z)
        Sum.elim (raw (s,z)) ((D a).evaluate eval (x a (s,z)) ∘ choose a)) ⟶[eval, (fun z => E (s,z)), (u+h)] (fun z => y (s,z))) :
    reconstructible eval E y (u+h) (r+k*n) := by
  refine from_work (k := k) (n := n) raw
    (fun w => let a := prior w; (D a).evaluate eval (x a w) ∘ choose a)
    prior M score inputs budget ?_ spot recoverOutput
  intro s a
  let G := fun z => E (s,z) ∧ prior (s,z) = a
  let values := fun z => fun i : {g // (D a).computed g = false ∧ reg a g = true} =>
    x a (s,z) i.val
  have fixed : possibilities G values (2^0) := by
    by_cases existsData : ∃ z, G z
    · obtain ⟨z,hz⟩ := existsData
      refine ⟨[values z],by simp,?_⟩
      intro z' hz'
      apply List.mem_singleton.mpr
      exact funext fun i =>
        registered s a z' z hz'.1 hz.1 hz'.2 hz.2 i.val i.property.1 i.property.2
    · exact ⟨[],Nat.zero_le _,fun z hz => (existsData ⟨z,hz⟩).elim⟩
  have cap := declared (D a) eval G (fun z => x a (s,z)) (reg a) (blockOf a)
    (policy a) fixed (choose a) (ops a)
  rw [Nat.zero_add] at cap
  apply cap.map id
  intro z hz
  dsimp only [id]
  rw [hz.2]

/-- Convert the common observation bound to bits. No assumption of
    independence between exceptional events or between the two services. -/
theorem requirements {δw δi : Nat} (work : reconstructible eval E y g b)
    (link : commonRecord F (fun w => predict (y w)) (2^m) (2^a))
    (missWork : hits (trials d) (fun w => one w ∧ ¬E w) ≤ δw)
    (missLink : hits (trials d) (fun w => one w ∧ ¬F w) ≤ δi)
    (frequent : (trials d).length + 2 * max δw δi <
      2 * hits (trials d) (fun w => one w ∧ learned w.2 (predict (y w)))) :
    d ≤ g+b ∧ 64+d ≤ m+a := by
  obtain ⟨compute,information⟩ := majority work link missWork missLink frequent
  rw [← Nat.pow_add,← Nat.pow_succ',Nat.pow_lt_pow_iff_right (by decide : 1 < 2)] at information
  exact ⟨compute,Nat.le_of_lt_succ information⟩

end Verity.Learning
