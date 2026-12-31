module

public import Proofs.Constructions.FlockTyped.Counts.Reruns
public import constructions.Common.Break
public import constructions.FlockTyped.Inner

/-! The verifier sees a digest before β and its opening later. Recover
a value fixed before β by rerunning from the digest. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Constructions.Common

section rerun
variable {A X Digest : Type} [DecidableEq Digest] (hash : A → Digest) (sealed : Digest)
    (answer : X → Option A)

/-- From reruns with the same prefix, keep the first opening of the digest. -/
def savedOpening (runs : List X) : Option A :=
  runs.findSome? fun x => (answer x).filter fun a => hash a == sealed

theorem savedOpening_valid {runs : List X} {a : A}
    (found : savedOpening hash sealed answer runs = some a) : hash a = sealed := by
  obtain ⟨x, _, ok⟩ := List.exists_of_findSome?_eq_some found
  simp only [Option.filter_eq_some_iff, beq_iff_eq] at ok
  exact ok.2

/-- Conditional on a fixed prefix, a valid opening on the fresh draw
but none on n independent reruns costs at most 1/(e·n). -/
theorem hits_unopened (draws : List X) (n : ℕ) (pos : 0 < n) :
    let samples := Transfer.pairs draws (seqs draws n)
    (hits samples (fun d => (∃ a, answer d.1 = some a ∧ hash a = sealed) ∧
      savedOpening hash sealed answer d.2 = none) : ℝ) * (Real.exp 1 * n) ≤ samples.length := by
  intro samples
  refine le_trans (mul_le_mul_of_nonneg_right (Nat.cast_le.mpr (hits.mono _ ?_)) (by positivity))
    (fresh_alone draws (fun x => ∃ a, answer x = some a ∧ hash a = sealed) n pos)
  rintro d ⟨fresh, empty⟩
  refine ⟨fresh, ?_⟩
  rintro x hx ⟨a, sent, same⟩
  have miss := List.findSome?_eq_none_iff.mp empty x hx
  simp [sent, same] at miss

end rerun

/-- A passing inner check uses the saved scalar in its dot product
unless the two openings yield a concrete collision of the scalar hash. -/
theorem checkInner_dot {F Digest X : Type} [Field F] [DecidableEq F] [DecidableEq Digest]
    {S : Constraints} (node : Digest → Digest → Digest) (leaf : List Word → List Bool → Digest)
    (tauLeaf : Word → List Bool → Digest) (saltBits : ℕ) (unpack : F → Word)
    (point : ℕ → F) (low : F → ℕ) (root : Digest) (rows : List (Equation (Affine F (padCount S))))
    (r : InnerResponse F Digest) (c : InnerCoins F) (o : InnerOpenings F Digest)
    (inj : Function.Injective unpack) (answer : X → Option (F × List Bool)) (runs : List X)
    (τ : F) (s : List Bool) :
    let test := checkInner (S := S) node leaf tauLeaf saltBits unpack point low root rows r c o
    let l := batchRows (rows ++ tripleRows (S := S) c.sacrifice r.ρ r.σ) c.batch
    let hash := fun a : Word × List Bool => tauLeaf a.1 a.2
    Hold test.1 → test.2 = true →
    savedOpening (fun a : F × List Bool => tauLeaf (unpack a.1) a.2) r.sealed answer runs = some (τ, s) →
    HashCollision.between hash (unpack o.τ, o.salt) (unpack τ, s) = none →
    r.y.length = padCount S + innerPadding ∧ padDot l.coeff r.y = l.const + c.β * τ := by
  intro test l hash eqs ok saved clean
  simp only [test, checkInner, Bool.and_eq_true, beq_iff_eq] at ok
  obtain ⟨⟨⟨⟨⟨⟨⟨⟨⟨_, len⟩, _⟩, _⟩, _⟩, _⟩, _⟩, _⟩, digest⟩, _⟩ := ok
  have same : hash (unpack o.τ, o.salt) = hash (unpack τ, s) :=
    digest.trans (savedOpening_valid _ _ _ saved).symm
  have value : o.τ = τ := by
    by_contra ne
    have hit := HashCollision.between_isSome (fun e => ne (inj (congrArg Prod.fst e))) same
    rw [clean] at hit
    contradiction
  refine ⟨len, ?_⟩
  rw [← value]
  exact eqs _ (List.mem_cons_self ..)

end Constructions.FlockTyped
