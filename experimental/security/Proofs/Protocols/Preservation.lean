module

public import security.Proofs.Protocols.Scripts
public import security.Proofs.Finite

/-! Exact finite security conditions. The prover classes and the auditor
    class are parameters. Pointwise score comparisons do not construct
    uniform efficient reductions. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Security

/-- A bounded natural score has a maximizing strategy even when the
    strategy space itself is infinite. -/
private theorem best {P : Type} [Nonempty P] (score : P → Nat)
    (n : Nat) (bounded : ∀ p, score p ≤ n) :
    ∃ p, ∀ q, score q ≤ score p := by
  classical
  induction n with
  | zero => exact ⟨Classical.choice (inferInstance : Nonempty P),fun q => Nat.le_trans (bounded q) (Nat.zero_le _)⟩
  | succ n ih =>
    by_cases full : ∃ p, score p = n+1
    · obtain ⟨p,h⟩ := full
      exact ⟨p,fun q => h.symm ▸ bounded q⟩
    · apply ih
      intro p
      have ne : score p ≠ n+1 := fun h => full ⟨p,h⟩
      specialize bounded p
      omega

namespace Preserves
variable {P Q : Type} {inner : P → Nat} {wrapped : Q → Nat} {loss : Nat}

/-- Any comparison strategy will do. A uniform reduction supplies such
    strategies, with a separate obligation to account for its cost. -/
theorem of_comparison (h : ∀ q, ∃ p, wrapped q ≤ inner p + loss) :
    Preserves inner wrapped loss := by
  intro b bound q
  obtain ⟨p,le⟩ := h q
  exact Nat.le_trans le (Nat.add_le_add_right (bound p) loss)

/-- The exact numerical criterion. The witness p can even be independent
    of q because one fixed instance has an optimal inner strategy. -/
theorem iff_best [Nonempty P] {n : Nat} (bounded : ∀ p, inner p ≤ n) :
    Preserves inner wrapped loss ↔ ∃ p, ∀ q, wrapped q ≤ inner p + loss := by
  constructor
  · intro h
    obtain ⟨p,optimal⟩ := best inner n bounded
    exact ⟨p,h _ optimal⟩
  · rintro ⟨p,h⟩
    exact of_comparison (fun q => ⟨p,h q⟩)

/-- Compare the two optimal probabilities. Different experiments need
    not have the same tape space. Loss is in units of the wrapped list.
    Require nonempty lists when interpreting counts as probabilities. -/
theorem iff_values [Nonempty P] [Nonempty Q] {I R : Type}
    (is : List I) (rs : List R) (wins : P → I → Prop) (passes : Q → R → Prop)
    (error : Nat) :
    Preserves (fun p => hits is (wins p) * rs.length)
      (fun q => hits rs (passes q) * is.length) (error * is.length) ↔
    ∃ p q, (∀ i, hits is (wins i) ≤ hits is (wins p)) ∧
      (∀ j, hits rs (passes j) ≤ hits rs (passes q)) ∧
      hits rs (passes q) * is.length ≤ hits is (wins p) * rs.length + error * is.length := by
  constructor
  · intro h
    obtain ⟨p,hp⟩ := best (fun i => hits is (wins i)) is.length (fun _ => List.countP_le_length)
    obtain ⟨q,hq⟩ := best (fun j => hits rs (passes j)) rs.length (fun _ => List.countP_le_length)
    exact ⟨p,q,hp,hq,h _ (fun i => Nat.mul_le_mul_right _ (hp i)) q⟩
  · rintro ⟨p,q,_,hq,le⟩
    exact of_comparison (fun j => ⟨p,Nat.le_trans (Nat.mul_le_mul_right _ (hq j)) le⟩)

end Preserves

namespace Leakage
variable {X A V B : Type} {supported : X → Prop} {law : X → List V}

/-- Disintegrate the law at any readable cut. Conditional agreement is
    required only after averaging over the hidden states at that cut. -/
theorem invariant_iff_conditional (read : V → B) :
    Invariant supported law ↔
      Invariant supported (fun x => (law x).map read) ∧ Conditional supported law read := by
  classical
  constructor
  · intro inv
    refine ⟨postprocess inv read,?_⟩
    intro x hx y hy v mass _ _
    have eq := inv x hx y hy
    unfold mass
    rw [eq.count_eq v,(eq.map read).count_eq (read v)]
  · rintro ⟨before,after⟩ x hx y hy
    apply List.perm_iff_count.mpr
    intro v
    have eq := (before x hx y hy).count_eq (read v)
    dsimp only at eq
    by_cases pos : 0 < ((law x).map read).count (read v)
    · have same := after x hx y hy v pos (by dsimp only; omega)
      dsimp only at same
      rw [← eq] at same
      exact Nat.eq_of_mul_eq_mul_right pos same
    · have zero (z) (empty : ¬ 0 < ((law z).map read).count (read v)) :
          (law z).count v = 0 := by
        apply List.count_eq_zero.mpr
        exact fun mem => empty (List.count_pos_iff.mpr (List.mem_map_of_mem mem))
      exact (zero x pos).trans (zero y (eq ▸ pos)).symm

/-- With an arbitrary test class and nonzero error, use the two extremes
    of each test. All intervals must be met by a *single* efficient law.
    Merely bounding each pair of real laws does not provide this law. -/
theorem private_iff_extremes {real : A → X → List V} {size error : Nat}
    {tests : (V → Bool) → Prop} {efficient : List V → Prop}
    (nonempty : ∃ x, supported x)
    (length : ∀ a x, supported x → (real a x).length = size) :
    Private (Dist := List) real supported efficient (Close tests error) ↔
    ∀ a, ∃ sim, efficient sim ∧ sim.length = size ∧
      ∀ test, tests test →
        let score := fun x => (real a x).countP test
        ∃ lo hi, supported lo ∧ supported hi ∧
          (∀ x, supported x → score lo ≤ score x ∧ score x ≤ score hi) ∧
          score hi ≤ sim.countP test + error ∧ sim.countP test ≤ score lo + error := by
  obtain ⟨x₀,support⟩ := nonempty
  haveI : Nonempty (Subtype supported) := ⟨⟨x₀,support⟩⟩
  constructor
  · intro priv a
    obtain ⟨sim,small,close⟩ := priv a
    refine ⟨sim,small,(close x₀ support).1.symm.trans (length a _ support),?_⟩
    intro test allowed score
    have bound (x : Subtype supported) : score x ≤ size :=
      Nat.le_trans List.countP_le_length (Nat.le_of_eq (length a x x.property))
    obtain ⟨hi,upper⟩ := best (fun x : Subtype supported => score x) size bound
    obtain ⟨lo,lower⟩ := best (fun x : Subtype supported => size - score x) size
      (fun _ => Nat.sub_le _ _)
    refine ⟨lo,hi,lo.property,hi.property,?_,((close hi hi.property).2 test allowed).1,
      ((close lo lo.property).2 test allowed).2⟩
    intro x hx
    refine ⟨?_,upper ⟨x,hx⟩⟩
    have h : size - score x ≤ size - score lo := lower ⟨x,hx⟩
    have := bound lo
    omega
  · intro intervals a
    obtain ⟨sim,small,len,bounds⟩ := intervals a
    refine ⟨sim,small,fun x hx => ⟨(length a x hx).trans len.symm,?_⟩⟩
    intro t ht
    obtain ⟨lo,hi,_,_,limits,lower,upper⟩ := bounds t ht
    exact ⟨Nat.le_trans (limits x hx).2 lower,
      Nat.le_trans upper (Nat.add_le_add_right (limits x hx).1 _)⟩

end Leakage
end Verity.Security

namespace Rounds.Recursion
open Verity.Security Verity.Security.Leakage

/-- Exact perfect ZK for Core against adaptive auditors. No separate
    simulator for each conditional law and no hiding assumption. The
    observable cut, e.g. the first k actions in time order, is read
    from the full log, never from private router state. -/
theorem private_cut_iff {I : Inputs} {n : Nat} {R T X B : Type}
    (v : Party) (g : Protocol (Local I) (Fin n) Unit) (inputs : Fin n → Message)
    (rs : List R) (ts : List T) (supply : X → R → T → Supply I)
    (supported : X → Prop) (efficient : List View → Prop)
    (reference : X) (ok : supported reference) (read : (Nat → Option Message) → View → B) :
    let real := fun audit x => views v g audit inputs rs ts (supply x)
    Private (Dist := List) real supported efficient (Close (fun _ => True) 0) ↔
      (∀ cs, Invariant supported (fun x => (real (script cs) x).map (read cs)) ∧
        Conditional supported (real (script cs)) (read cs)) ∧
      Sampleable real efficient reference := by
  intro real
  refine (private_views_iff v g inputs rs ts supply supported efficient reference ok).trans ?_
  exact and_congr (forall_congr' (fun cs => invariant_iff_conditional (read cs))) Iff.rfl

end Rounds.Recursion
