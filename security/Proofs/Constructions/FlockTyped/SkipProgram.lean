module

public import Proofs.Constructions.FlockTyped.Interpolation
public import Proofs.Constructions.FlockTyped.DeployedField

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open Linear FlockLevel3
open _root_.Flock (F128 phi8 den)

private theorem erased_range {n : Nat} (f : ℕ → GF128) (i : Fin n) :
    (∏ j ∈ Finset.univ.erase i, f j.val) = ∏ j ∈ (Finset.range n).erase i.val, f j := by
  refine Finset.prod_bij (fun j _ => j.val) ?_ ?_ ?_ (by intros; rfl)
  · intro j hj
    exact Finset.mem_erase.mpr ⟨fun h => (Finset.mem_erase.mp hj).1 (Fin.ext h), Finset.mem_range.mpr j.isLt⟩
  · intro j _ k _ e
    exact Fin.ext e
  · intro j hj
    obtain ⟨ne,hj⟩ := Finset.mem_erase.mp hj
    refine ⟨⟨j,Finset.mem_range.mp hj⟩,Finset.mem_erase.mpr ⟨?_,Finset.mem_univ _⟩,rfl⟩
    exact fun h => ne (congrArg Fin.val h)

open Polynomial

private theorem grid {n d : ℕ} (f : ℕ → F128)
    (tr : ∀ k < n, ∏ j ∈ (Finset.range n).erase k, (GF128.of (f k) + GF128.of (f j)) = GF128.of (den d))
    (z : F128) (i : Fin n) :
    read (weights (fun j => f j.val) (den d).inv 1 z i) =
      eval (read z) (Lagrange.basis Finset.univ (fun j : Fin n => read (f j.val)) i) := by
  rw [weights_prod,map_mul,map_prod]
  rw [Lagrange.basis, Polynomial.eval_prod]
  simp only [Lagrange.basisDivisor,Polynomial.eval_mul,Polynomial.eval_C,Polynomial.eval_add,
    eval_X,CharTwo.sub_eq_add,map_add,Finset.prod_mul_distrib,Finset.prod_inv_distrib]
  congr 1
  change (GF128.of (den d).inv) = (∏ j ∈ Finset.univ.erase i, (GF128.of (f i.val) + GF128.of (f j.val)))⁻¹
  rw [of_inv,erased_range (fun j => GF128.of (f i.val) + GF128.of (f j)) i,tr i i.isLt]

open Arithmetic

/-- Execute both scans once for the entire row. -/
def interpolateAt (n d : Nat) (f : Nat → F128) (z : F128) : Vector F128 n :=
  collect (M := Id) (interpolate n) (Sum.elim (scalar z)
    (basis (fun i => f i.val) (den d).inv 1)) Vector.ofFn

private theorem interpolateAt_eq {n d : Nat} (f : Nat → F128)
    (tr : ∀ k < n, ∏ j ∈ (Finset.range n).erase k, (GF128.of (f k) + GF128.of (f j)) = GF128.of (den d))
    (z : F128) (i : Fin n) :
    read (interpolateAt n d f z)[i] =
      eval (read z) (Lagrange.basis Finset.univ (fun j : Fin n => read (f j.val)) i) := by
  change read (entry (interpolateAt n d f z) i) = _
  rw [interpolateAt,collect_eq,interpolate_eq,entry_ofFn]
  exact grid f tr z i

def circuitLagrange (z : F128) := entry (interpolateAt 64 6 phi8 z)

def circuitSkip : SkipDomain F128 where
  nodes := skip.nodes
  other z := entry (interpolateAt 64 6 (fun i => phi8 (64+i)) z)
  vanishing z :=
    let row := interpolateAt 128 7 phi8 z
    fun i => row[64+i.val]'(by omega)

theorem circuitLagrange_eq : circuitLagrange = lagrange := by
  funext z i
  apply read.injective
  rw [circuitLagrange,entry,interpolateAt_eq (n := 64) (d := 6) phi8
    (fun j hj => prod_translate 6 (by decide) j hj) z i]
  change (Lagrange.basis Finset.univ nodeS i).eval (read z) = lagS (read z) i
  rw [← lagS_interp _ (by have := lagrange_degree nodeS nodeS_injective i; omega)]
  simp [lagrange_at nodeS nodeS_injective]

private theorem other_eq (z : F128) : circuitSkip.other z = skip.other z := by
  funext i
  apply read.injective
  change read (interpolateAt 64 6 (fun j => phi8 (64+j)) z)[i] = lagΛ (read z) i
  rw [interpolateAt_eq _ prod_translate_coset z i]
  change (Lagrange.basis Finset.univ nodeΛ i).eval (read z) = _
  rw [← lagΛ_interp _ (by have := lagrange_degree nodeΛ nodeΛ_injective i; omega)]
  simp [lagrange_at nodeΛ nodeΛ_injective]

private theorem vanishing_eq (z : F128) : circuitSkip.vanishing z = skip.vanishing z := by
  funext i
  apply read.injective
  let n := fun j : Fin 128 => read (phi8 j.val)
  let k : Fin 128 := ⟨64+i.val, by omega⟩
  have inj : Function.Injective n := fun a b h => Fin.ext (phi8_inj _ _ a.isLt b.isLt h)
  change read (interpolateAt 128 7 phi8 z)[k] = combW (read z) i
  rw [interpolateAt_eq (n := 128) (d := 7) phi8 (fun j hj => prod_translate 7 (by decide) j hj) z k]
  let p := Lagrange.basis Finset.univ n k
  have hz : ∀ j, p.eval (nodeS j) = 0 := by
    intro j
    change p.eval (n ⟨j.val, by omega⟩) = 0
    rw [show p = Lagrange.basis Finset.univ n k from rfl,lagrange_at n inj,ite_eq_right]
    intro e
    have := congrArg Fin.val e
    dsimp [k] at this
    omega
  have h : ∀ j, p.eval (nodeΛ j) = if j = i then 1 else 0 := by
    intro j
    change p.eval (n ⟨64+j.val, by omega⟩) = _
    simp [p,lagrange_at n inj,k,Fin.ext_iff]
  change p.eval (read z) = _
  rw [← combW_interp p (by have := lagrange_degree n inj k; unfold p; omega) hz]
  simp [h]

theorem circuitSkip_eq : circuitSkip = skip := by
  have a := funext other_eq
  have b := funext vanishing_eq
  exact congrArg₂ (fun v o => (⟨skip.nodes,v,o⟩ : SkipDomain F128)) b a

end Constructions.FlockTyped.Deployed
