import Proofs.Constructions.FlockTyped.ZerocheckPhase
import Proofs.Flock.Level3.Nodes
import Proofs.Flock.Soundness.Refine.Arith

/-! The deployed verifier's skip domain, skip weights and seven fixed coordinates, as the typed zerocheck's data, and
the zerocheck's law at them. Everything is at `F128`, the type the deployed verifier computes in, whose field structure
below has the deployed operations; its laws are `GF128`'s, the same words. -/
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open FlockSoundness.Refine (fOf fOf_add fOf_mul fOf_inv fOf_one fOf_zero fOf_injective)
open _root_.Flock (F128)

instance inverse : Inv F128 := ⟨F128.inv⟩

/-- Given operations that some injection into a field of characteristic 2 respects. -/
def Respected (W : Type) [Add W] [Mul W] [OfNat W 0] [OfNat W 1] [Inv W] : Prop :=
  ∃ (K : Type) (_ : Field K) (_ : CharP K 2) (f : W → K), Function.Injective f ∧ (∀ a b, f (a + b) = f a + f b) ∧
    (∀ a b, f (a * b) = f a * f b) ∧ f 0 = 0 ∧ f 1 = 1 ∧ ∀ a, f a⁻¹ = (f a)⁻¹

/-- The field structure of given operations that such an injection respects. The injection and its field are only in a
    proof, so the structure computes. -/
abbrev transport {W : Type} [Add W] [Mul W] [OfNat W 0] [OfNat W 1] [Inv W] (respected : Respected W) : Field W where
  add := (· + ·)
  mul := (· * ·)
  zero := 0
  one := 1
  neg a := a
  inv a := a⁻¹
  add_assoc a b c := by
    obtain ⟨K, _, _, f, inj, add, -⟩ := respected
    exact inj (by simp only [add, add_assoc])
  zero_add a := by
    obtain ⟨K, _, _, f, inj, add, -, zero, -⟩ := respected
    exact inj ((add 0 a).trans (by rw [zero, zero_add]))
  add_zero a := by
    obtain ⟨K, _, _, f, inj, add, -, zero, -⟩ := respected
    exact inj ((add a 0).trans (by rw [zero, add_zero]))
  add_comm a b := by
    obtain ⟨K, _, _, f, inj, add, -⟩ := respected
    exact inj (by simp only [add, add_comm])
  neg_add_cancel a := by
    obtain ⟨K, _, _, f, inj, add, -, zero, -⟩ := respected
    exact inj ((add a a).trans ((CharTwo.add_self_eq_zero _).trans zero.symm))
  mul_assoc a b c := by
    obtain ⟨K, _, _, f, inj, -, mul, -⟩ := respected
    exact inj (by simp only [mul, mul_assoc])
  one_mul a := by
    obtain ⟨K, _, _, f, inj, -, mul, -, one, -⟩ := respected
    exact inj ((mul 1 a).trans (by rw [one, one_mul]))
  mul_one a := by
    obtain ⟨K, _, _, f, inj, -, mul, -, one, -⟩ := respected
    exact inj ((mul a 1).trans (by rw [one, mul_one]))
  zero_mul a := by
    obtain ⟨K, _, _, f, inj, -, mul, zero, -⟩ := respected
    exact inj ((mul 0 a).trans (by rw [zero, zero_mul]))
  mul_zero a := by
    obtain ⟨K, _, _, f, inj, -, mul, zero, -⟩ := respected
    exact inj ((mul a 0).trans (by rw [zero, mul_zero]))
  mul_comm a b := by
    obtain ⟨K, _, _, f, inj, -, mul, -⟩ := respected
    exact inj (by simp only [mul, mul_comm])
  left_distrib a b c := by
    obtain ⟨K, _, _, f, inj, add, mul, -⟩ := respected
    exact inj (by simp only [mul, add, mul_add])
  right_distrib a b c := by
    obtain ⟨K, _, _, f, inj, add, mul, -⟩ := respected
    exact inj (by simp only [mul, add, add_mul])
  exists_pair_ne := by
    obtain ⟨K, _, _, f, -, -, -, zero, one, -⟩ := respected
    exact ⟨0, 1, fun h => zero_ne_one (α := K) (zero.symm.trans ((congrArg f h).trans one))⟩
  mul_inv_cancel a ha := by
    obtain ⟨K, _, _, f, inj, -, mul, zero, one, inv⟩ := respected
    refine inj ((mul a a⁻¹).trans ?_)
    rw [inv, mul_inv_cancel₀ fun h => ha (inj (h.trans zero.symm))]
    exact one.symm
  inv_zero := by
    obtain ⟨K, _, _, f, inj, -, -, zero, -, inv⟩ := respected
    exact inj ((inv 0).trans (by rw [zero, inv_zero]))
  nsmul := nsmulRec
  zsmul := letI : Neg W := ⟨fun a => a⟩; zsmulRec
  nnqsmul := _
  qsmul := _

/-- **The field of the deployed verifier's words**: its operations are the ones the verifier runs. -/
instance field : Field F128 :=
  transport ⟨_, inferInstance, inferInstance, fOf, fOf_injective, fOf_add, fOf_mul, fOf_zero, fOf_one, fOf_inv⟩

/-- A word as its field element. -/
noncomputable def read : F128 ≃+* FlockLevel3.GF128 where
  toFun := fOf
  invFun a := a
  left_inv _ := rfl
  right_inv _ := rfl
  map_mul' := fOf_mul
  map_add' := fOf_add

instance charTwo : CharP F128 2 := (RingHom.charP_iff read.toRingHom read.injective 2).mpr inferInstance

/-- The skip weights: the deployed `skipWeights`. -/
def lagrange (z : F128) (s : Fin 64) : F128 := (_root_.Flock.skipWeights z)[s.val]!

/-- **The deployed skip domain**: its 64 output nodes, and the two rows the verifier reads at z. -/
def skip : SkipDomain F128 where
  nodes i := _root_.Flock.nodesL[i.val]!
  vanishing z i := (_root_.Flock.combWeights z)[i.val]!
  other z i := (_root_.Flock.lagrange _root_.Flock.nodesL _root_.Flock.den6Inv z)[i.val]!

/-- The deployed seven fixed coordinates. -/
def pinned (i : Fin 7) : F128 := _root_.Flock.pinned[i.val]!

theorem read_node (i : Fin 64) : read (skip.nodes i) = FlockLevel3.nodeΛ i :=
  congrArg fOf (FlockLevel3.getElem!_range_map (fun i => _root_.Flock.phi8 (64 + i)) 64 i i.isLt)

/-- The deployed skip domain has the facts the zerocheck's law takes, at every coin. -/
theorem facts (z : F128) : SkipFacts lagrange skip.nodes z (skip.vanishing z) (skip.other z) := by
  have key := skipFacts_of_nodes FlockLevel3.nodeS FlockLevel3.nodeΛ FlockLevel3.nodeS_injective FlockLevel3.lagS
    FlockLevel3.lagΛ FlockLevel3.combW FlockLevel3.lagS_interp FlockLevel3.lagΛ_interp FlockLevel3.combW_interp (read z)
  have weight : ∀ y s, FlockLevel3.lagS (read y) s = read (lagrange y s) := fun _ _ => rfl
  have combined : ∀ i, FlockLevel3.combW (read z) i = read (skip.vanishing z i) := fun _ => rfl
  have others : ∀ i, FlockLevel3.lagΛ (read z) i = read (skip.other z i) := fun _ => rfl
  refine ⟨fun s => read.injective ?_, fun s t => read.injective ?_⟩
  · have h := key.other_reads s
    simp only [← read_node, weight, others] at h
    simpa only [map_sum, map_mul] using h
  · have h := key.vanishing_reads s t
    simp only [← read_node, weight, combined] at h
    by_cases e : s = t
    · simp only [e, ↓reduceIte] at h ⊢
      simpa only [map_sum, map_mul, map_add] using h
    · simp only [e, ↓reduceIte, add_zero] at h ⊢
      simpa only [map_sum, map_mul] using h

/-- None of the deployed fixed coordinates is 1. -/
theorem fixed (i : Fin 7) : pinned i ≠ 1 := FlockLevel3.pinned_exec_ne_one i

/-- **The zerocheck's law at the deployed data**, on the verifier's coins whose drawn outer coordinates are not 1. -/
theorem zerocheck_deployed_correct : ZerocheckCorrect lagrange skip pinned :=
  zerocheck_phase_correct lagrange skip pinned facts fixed

/-- **The lincheck's law at the deployed skip weights.** -/
theorem lincheck_deployed_correct : LincheckCorrect lagrange := lincheck_phase_correct lagrange

end Constructions.FlockTyped.Deployed
