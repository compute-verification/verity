module

public import Proofs.Constructions.FlockTyped.DeployedField
public import Proofs.Constructions.FlockTyped.SkipSound

/-! The skip domain's polynomials (`SkipPolynomials`) from interpolation at its nodes (`skipPolynomials_of_nodes`): the
Lagrange bases on the skip points and on the output nodes, and the output nodes' bases times the skip points'
vanishing polynomial; at the deployed skip domain, through `read` (`Deployed.skipPolynomials`), beside the deployed
fixed coordinates' (`Deployed.pinned_independent`). -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Polynomial

section nodes
variable {F : Type} [Field F]

theorem lagrange_at (n : Fin 64 → F) (hn : Function.Injective n) (s k : Fin 64) :
    (Lagrange.basis Finset.univ n s).eval (n k) = if k = s then 1 else 0 := by
  have inj : Set.InjOn n (Finset.univ : Finset (Fin 64)) := fun a _ b _ h => hn h
  by_cases h : k = s
  · subst h; simp only [↓reduceIte]; exact Lagrange.eval_basis_self inj (Finset.mem_univ k)
  · simp only [h, ↓reduceIte]; exact Lagrange.eval_basis_of_ne (Ne.symm h) (Finset.mem_univ k)

theorem lagrange_degree (n : Fin 64 → F) (hn : Function.Injective n) (s : Fin 64) :
    (Lagrange.basis Finset.univ n s).natDegree ≤ 63 := by
  rw [Lagrange.natDegree_basis (fun a _ b _ h => hn h) (Finset.mem_univ s)]; simp

/-- **The skip domain's polynomials from interpolation at its nodes**: where the skip weights `lagS`, the output
    weights `lagΛ` and the vanishing weights `combW` interpolate at the skip points `nS` and the output nodes `nΛ`,
    distinct and apart, there are polynomials as `SkipPolynomials` asks. -/
theorem skipPolynomials_of_nodes (nS nΛ : Fin 64 → F) (hS : Function.Injective nS) (hΛ : Function.Injective nΛ)
    (apart : ∀ s i, nS s ≠ nΛ i) (lagS lagΛ combW : F → Fin 64 → F)
    (hlagS : ∀ p : F[X], p.natDegree < 64 → ∀ ζ, ∑ s, lagS ζ s * p.eval (nS s) = p.eval ζ)
    (hlagΛ : ∀ p : F[X], p.natDegree < 64 → ∀ ζ, ∑ i, lagΛ ζ i * p.eval (nΛ i) = p.eval ζ)
    (hcomb : ∀ p : F[X], p.natDegree < 128 → (∀ s, p.eval (nS s) = 0) →
      ∀ ζ, ∑ i, combW ζ i * p.eval (nΛ i) = p.eval ζ) :
    SkipPolynomials lagS ⟨nΛ, combW, lagΛ⟩ nS (fun s => Lagrange.basis Finset.univ nS s)
      (fun i => Lagrange.basis Finset.univ nΛ i)
      (fun i => C (((∏ s, (X - C (nS s))).eval (nΛ i))⁻¹) * (∏ s, (X - C (nS s))) *
        Lagrange.basis Finset.univ nΛ i) := by
  let Z : F[X] := ∏ s, (X - C (nS s))
  have hZ : Z.natDegree = 64 := by
    rw [natDegree_prod _ _ fun s _ => X_sub_C_ne_zero _]; simp
  have Z0 : ∀ s, Z.eval (nS s) = 0 := fun s => by
    rw [Polynomial.eval_prod]; exact Finset.prod_eq_zero (Finset.mem_univ s) (by simp)
  have Zne : ∀ i, Z.eval (nΛ i) ≠ 0 := fun i => by
    rw [Polynomial.eval_prod, Finset.prod_ne_zero_iff]; intro s _; simp [sub_eq_zero, (apart s i).symm]
  let V : Fin 64 → F[X] := fun i => C ((Z.eval (nΛ i))⁻¹) * Z * Lagrange.basis Finset.univ nΛ i
  have Vdeg : ∀ i, (V i).natDegree ≤ 127 := fun i => by
    refine (natDegree_mul_le).trans ?_
    have := lagrange_degree nΛ hΛ i
    have := (natDegree_mul_le (p := C ((Z.eval (nΛ i))⁻¹)) (q := Z)).trans (by rw [natDegree_C, hZ])
    omega
  have Vat : ∀ i k, (V i).eval (nΛ k) = if k = i then 1 else 0 := fun i k => by
    show Polynomial.eval (nΛ k) (C ((Z.eval (nΛ i))⁻¹) * Z * Lagrange.basis Finset.univ nΛ i) = _
    rw [Polynomial.eval_mul, Polynomial.eval_mul, Polynomial.eval_C, lagrange_at nΛ hΛ]
    split_ifs with h
    · subst h; rw [mul_one, inv_mul_cancel₀ (Zne k)]
    · rw [mul_zero]
  refine ⟨fun s => lagrange_degree nS hS s, fun s k => lagrange_at nS hS s k, fun e s => ?_,
    fun i => lagrange_degree nΛ hΛ i, fun e i => ?_, Vdeg, fun e i => ?_, fun i k => ?_⟩
  · rw [← hlagS _ (by have := lagrange_degree nS hS s; omega) e]
    simp [lagrange_at nS hS]
  · show lagΛ e i = _
    rw [← hlagΛ _ (by have := lagrange_degree nΛ hΛ i; omega) e]
    simp [lagrange_at nΛ hΛ]
  · show combW e i = (V i).eval e
    rw [← hcomb (V i) (by have := Vdeg i; omega) (fun s => by simp [V, Z0]) e]
    simp [Vat]
  · show (V i).eval (nS k) = 0
    simp [V, Z0]

end nodes

namespace Deployed
open _root_.Flock (F128)

/-- The deployed field read into F128's polynomials. -/
noncomputable def toF128 : FlockLevel3.GF128 →+* F128 := read.symm.toRingHom

/-- The deployed skip points, in F128. -/
noncomputable def skipPoints (k : Fin 64) : F128 := read.symm (FlockLevel3.nodeS k)

/-- The deployed skip weights' polynomials: the Lagrange bases on the skip points. -/
noncomputable def skipW (s : Fin 64) : F128[X] := (Lagrange.basis Finset.univ FlockLevel3.nodeS s).map toF128

/-- The deployed output weights' polynomials: the Lagrange bases on the output nodes. -/
noncomputable def skipO (i : Fin 64) : F128[X] := (Lagrange.basis Finset.univ FlockLevel3.nodeΛ i).map toF128

/-- The deployed vanishing weights' polynomials: an output node's basis times the skip points' vanishing polynomial,
    1 at the node. -/
noncomputable def skipV (i : Fin 64) : F128[X] :=
  (C (((∏ s, (X - C (FlockLevel3.nodeS s))).eval (FlockLevel3.nodeΛ i))⁻¹) * (∏ s, (X - C (FlockLevel3.nodeS s))) *
    Lagrange.basis Finset.univ FlockLevel3.nodeΛ i).map toF128

/-- **The deployed skip domain's polynomials**: `skipPolynomials_of_nodes` at `FlockLevel3`'s nodes and weights,
    read back into F128. -/
theorem skipPolynomials : SkipPolynomials lagrange skip skipPoints skipW skipO skipV := by
  obtain ⟨w1, w2, w3, o1, o2, v1, v2, v3⟩ := skipPolynomials_of_nodes FlockLevel3.nodeS FlockLevel3.nodeΛ
    FlockLevel3.nodeS_injective FlockLevel3.nodeΛ_injective FlockLevel3.nodeS_ne_nodeΛ FlockLevel3.lagS
    FlockLevel3.lagΛ FlockLevel3.combW FlockLevel3.lagS_interp FlockLevel3.lagΛ_interp FlockLevel3.combW_interp
  have ev : ∀ (p : FlockLevel3.GF128[X]) (e : F128), (p.map toF128).eval e = read.symm (p.eval (read e)) :=
    fun p e => by
      rw [Polynomial.eval_map, show e = toF128 (read e) from (read.symm_apply_apply e).symm, eval₂_at_apply]
      simp [toF128]
  have deg : ∀ p : FlockLevel3.GF128[X], (p.map toF128).natDegree = p.natDegree :=
    fun p => natDegree_map_eq_of_injective read.symm.injective p
  refine ⟨fun s => (deg _).trans_le (w1 s), fun s k => ?_, fun e s => ?_, fun i => (deg _).trans_le (o1 i),
      fun e i => ?_, fun i => (deg _).trans_le (v1 i), fun e i => ?_, fun i k => ?_⟩
  · rw [skipW, skipPoints, ev, RingEquiv.apply_symm_apply, w2]; split_ifs <;> simp
  · rw [skipW, ev, ← w3]; exact (read.symm_apply_apply _).symm
  · rw [skipO, ev, ← o2]; exact (read.symm_apply_apply _).symm
  · rw [skipV, ev, ← v2]; exact (read.symm_apply_apply _).symm
  · rw [skipV, skipPoints, ev, RingEquiv.apply_symm_apply, v3, map_zero]

end Deployed

end Constructions.FlockTyped
