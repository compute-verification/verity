module

public import Proofs.Constructions.FlockTyped.DeployedZerocheck
public import Proofs.Flock.Soundness.Discharge.ZkExec.VerdictReplay
public import Proofs.Flock.Soundness.Refine.LincheckConverse

/-! **The circuit the deployed lincheck folds is the typed one** (`folded_eq`), where the deployed fold realizes the
constraints' A, B and pin: `FoldRealizes c S.model`, with S read as a statement of the model (`Constraints.model`). -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open FlockSoundness FlockSoundness.Refine
open _root_.Flock (F128 CircuitFold)

/-- The constraints as the model's statement, without the regions, which the lincheck does not read. -/
def _root_.Constructions.FlockTyped.Constraints.model (S : Constraints) : Model.Statement where
  m := S.m
  kLog := S.kLog
  hk := by unfold Constraints.m; omega
  hk6 := S.six
  pin := S.pin
  A₀ i j := if S.A i j then 1 else 0
  B₀ i j := if S.B i j then 1 else 0
  regions := []

theorem read_eqAt {n : ℕ} (p : Fin n → F128) (u : ℕ) : read (eqAt p u) = Model.eqAt (fun i => read (p i)) u := by
  rw [eqAt_prod, map_prod, Model.eqAt]
  refine Finset.prod_congr rfl fun i _ => ?_
  split
  · rfl
  · rw [map_add, map_one]

theorem read_bit (b : Bool) : read (if b then 1 else 0) = (((if b then 1 else 0 : ZMod 2).val : ℕ) : FlockLevel3.GF128) := by
  cases b
  · simp
  · simp [ZMod.val_one]

/-- The typed circuit table is the model's. -/
theorem read_circuit (S : Constraints) (z α β : F128) (ρ : Fin (S.m - 6) → F128) (c : ℕ) :
    read (lincheckCircuit lagrange S z ρ α β c) =
      Model.comb execArith S.model (read z) (read α) (read β) (fun j => read (S.inner ρ j)) c := by
  by_cases hc : c < 2 ^ S.kLog
  · refine (congrArg read (circuit_at lagrange S z ρ α β ⟨c, hc⟩)).trans ?_
    unfold Model.comb
    rw [dite_eq_left (show c < 2 ^ S.model.kLog from hc), map_add, map_sum]
    refine congrArg₂ (· + ·) (Finset.sum_congr rfl fun i _ => ?_) ?_
    · rw [map_mul, map_mul, map_add, map_mul, read_bit, read_bit, read_eqAt, mul_comm (((_ : ℕ) : FlockLevel3.GF128))]
      rfl
    · by_cases h : c = S.pin.val
      · rw [ite_eq_left (Fin.ext h), ite_eq_left (show c = S.model.pin.val from h)]
      · rw [ite_eq_right fun e => h (congrArg Fin.val e), ite_eq_right (show ¬ c = S.model.pin.val from h), map_zero]
  · simp only [lincheckCircuit, hc, ↓reduceDIte, map_zero]
    unfold Model.comb
    rw [dite_eq_right (show ¬ c < 2 ^ S.model.kLog from hc)]

/-- The typed fold is the model's. -/
theorem read_fold : ∀ (n : ℕ) (r : Fin n → F128) (v : ℕ → F128) (i : ℕ),
    read (lincheckFold n r v i) = Model.foldAll (List.ofFn fun j => read (r j)) (64 * 2 ^ n) (fun c => read (v c)) i
  | 0, _, _, _ => by simp [lincheckFold, foldRounds, Model.foldAll]
  | n + 1, r, v, i => by
    have half : 64 * 2 ^ (n + 1) / 2 = 64 * 2 ^ n := by rw [pow_succ]; omega
    rw [List.ofFn_succ, Model.foldAll, half]
    refine (read_fold n (fun j => r j.succ) _ i).trans (congrArg (fun w => Model.foldAll _ _ w i) (funext fun c => ?_))
    simp only [halveHigh, Model.foldTop, map_add, map_mul]

/-- **The deployed 64 entries are the typed folded circuit**, where the circuit fold realizes the constraints. -/
theorem folded_eq (S : Constraints) (c : CircuitFold) (realizes : FoldRealizes c S.model) (α β z : F128)
    (rho ts w : Array F128) (ρ : Fin (S.m - 6) → F128) (r : Fin (S.kLog - 6) → F128) (hrho : rho.size = S.m - 6)
    (hρ : ∀ i : Fin (S.m - 6), rho[i.val]! = ρ i) (hts : ts.size = S.kLog - 6)
    (hr : ∀ j : Fin (S.kLog - 6), ts[j.val]! = r j)
    (hw : c.folded α β (_root_.Flock.skipWeights z) (rho.extract 0 (S.kLog - 6)) ts = .ok w) :
    ∀ i < 64, w[i]! = lincheckFold (S.kLog - 6) r (lincheckCircuit lagrange S z ρ α β) i := by
  intro i hi
  have key := _root_.FlockSoundness.Discharge.ZkExec.folded_rel S.model c realizes α β z rho ts w
    (show S.kLog - 6 ≤ rho.size by rw [hrho]; unfold Constraints.m; omega) hw (fun j => read (S.inner ρ j))
    (fun j => read (r j)) (fun j => congrArg read (hρ _).symm) hts (fun j => congrArg read (hr j).symm) i hi
  refine read.injective (key.symm.trans ?_)
  rw [read_fold, show 64 * 2 ^ (S.kLog - 6) = 2 ^ S.kLog by rw [S.blocks, Nat.mul_comm]]
  exact congrArg (fun v => Model.foldAll _ _ v i) (funext fun c => (read_circuit S z α β ρ c).symm)

/-- A circuit fold that returns gives 64 entries. -/
theorem folded_size (S : Constraints) (c : CircuitFold) (realizes : FoldRealizes c S.model) {α β : F128}
    {lw ρ ts w : Array F128} (hts : ts.size = S.kLog - 6) (hw : c.folded α β lw ρ ts = .ok w) : w.size = 64 := by
  obtain ⟨v, -, hv, rfl⟩ := realizes.folded _ _ _ _ _ _ hw
  have go : ∀ (l : List F128) (a : Array F128),
      (l.foldl (fun acc t => _root_.Flock.halve t acc) a).size = a.size / 2 ^ l.length := by
    intro l
    induction l with
    | nil => intro a; simp
    | cons t l ih =>
      intro a
      rw [List.foldl_cons, ih, FlockLevel3.halve_size, Nat.div_div_eq_div_mul, List.length_cons, pow_succ']
  rw [← Array.foldl_toList, go, Array.size_modify, hv, Array.length_toList, hts]
  show 2 ^ S.kLog / 2 ^ (S.kLog - 6) = 64
  rw [S.blocks]
  exact Nat.mul_div_cancel_left _ (Nat.two_pow_pos _)

end Constructions.FlockTyped.Deployed
