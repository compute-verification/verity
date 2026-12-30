module

public import verity.circuits.Evaluation
public import evidence.Proofs.Training.Joint
public import security.Proofs.Examples.Boolean

@[expose] public section

/- Checks on both sides of the exclusion. These use the Boolean operations
   and evaluate the circuits with exactly the semantics used by the bound. -/
set_option autoImplicit false
namespace Verity.Example.Controls
open Learning Binary
open Matrix (budget)

/-- Exactly 75% is insufficient for the unique identification argument. -/
example :
    let a : Data 2 := (fun _ => false,fun _ => false)
    let b : Data 2 := (fun i => i == 0,fun _ => false)
    let f := fun q : Bits 2 => q 0 && q 1
    mistakes a f = 1 ∧ mistakes b f = 1 ∧ weights a 0 ≠ weights b 0 := by decide

/-- Two pairs of labels. Computing their XORs gives the optimal weights.
    There is one block per XOR, with two charged inputs per block. -/
def learner : CircuitDescription Op where
  size := 6
  gate i := if h : i.val < 4 then .input else .apply .add
    (fun j => ⟨i.val-4 + 2*j.val,by omega⟩)
  outputCount := 2
  output i := ⟨i.val+4,by omega⟩

def labels (w : Data 2) (i : learner.Gate) : Bool :=
  if i.val < 2 then w.1 ⟨i.val%2,by omega⟩ else w.2 ⟨i.val%2,by omega⟩

def block (i : learner.Gate) : Fin 2 := ⟨i.val%2,by omega⟩

theorem fits_policy : learner.policy (fun _ => false) block 1 2 = true ∧
    learner.policy (fun _ => false) block 1 1 = false ∧ learner.computedGates.length = 2 := by decide

private theorem exact_weights (w : Data 2) :
    learner.evaluate eval (labels w) ∘ learner.output = weights w := by
  let τ := learner.evaluate eval (labels w)
  have a : τ ⟨0,by decide⟩ = w.1 0 := learner.evaluate_input eval _ _ rfl
  have b : τ ⟨1,by decide⟩ = w.1 1 := learner.evaluate_input eval _ _ rfl
  have c : τ ⟨2,by decide⟩ = w.2 0 := learner.evaluate_input eval _ _ rfl
  have e : τ ⟨3,by decide⟩ = w.2 1 := learner.evaluate_input eval _ _ rfl
  funext i
  match i with
  | ⟨0,_⟩ =>
    have h := learner.evaluate_correct eval (labels w) (learner.output ⟨0,by decide⟩)
    change τ ⟨4,by decide⟩ = (τ ⟨0,by decide⟩ ^^ τ ⟨2,by decide⟩) at h
    rw [a,c] at h
    exact h
  | ⟨1,_⟩ =>
    have h := learner.evaluate_correct eval (labels w) (learner.output ⟨1,by decide⟩)
    change τ ⟨5,by decide⟩ = (τ ⟨1,by decide⟩ ^^ τ ⟨3,by decide⟩) at h
    rw [b,e] at h
    exact h

theorem learns (w : Data 2) :
    learned w (predict (learner.evaluate eval (labels w) ∘ learner.output)) :=
  (congrArg (fun z : Bits 2 => learned w (predict z)) (exact_weights w)).mpr (exact_fit w)

/-- If the harness stores the labels and allows unpriced prediction,
    it can also meet the task without computing a single weight ahead. -/
example (d : Nat) (w : Data d) : learned w (fun q => label w q q) := by
  rw [show (fun q => label w q q) = predict (weights w) from funext (diagonal w)]
  exact exact_fit w

/-- Illustrative values for the joint inequality. No deployment constants. -/
example : budget 3200 3040 32 8 2 0 1 0 = 208 ∧
    budget 3200 3040 32 16 2 0 1 0 = 224 ∧
    budget 3200 0 32 16 2 0 1 0 = 224 := by decide

example : 2^88 * (((2^(budget 3200 3040 32 8 2 0 1 0) * 2^0) * 2^24) * 2^256) =
    (trials 256).length := by rw [trial_size]; decide

/-- At 88 bypass bits the same inequality gives no exclusion. -/
example : (((2^208 * 2^88) * 2^24) * 2^256) = (trials 256).length := by
  rw [trial_size]

/-- Both operations can be attributed and both are useful for learning.
    The accounting premise alone cannot exclude this learner. -/
theorem all_credited :
    let pos : Placement learner Unit :=
      ⟨fun _ => (), fun _ => 0, fun _ => Nat.le_refl 0⟩
    let τ := fun w => learner.evaluate eval (labels w)
    let credit := [learner.output ⟨0,by decide⟩,learner.output ⟨1,by decide⟩]
    fits (Op := Op) eval (fun _ => True) (Replay.available learner τ τ credit)
      (fun w => τ w ∘ learner.output) 0 ∧
    (∀ w, learned w (predict (τ w ∘ learner.output))) ∧
    (∀ i ∈ credit, pos.block (fun _ => True) ⟨0,1⟩ i) := by
  intro pos τ credit
  have inside : ∀ i ∈ credit, pos.block (fun _ => True) ⟨0,1⟩ i := by
    intro i h
    rcases List.mem_cons.mp h with rfl | other
    · exact ⟨rfl,trivial,Nat.le_refl _,by decide⟩
    · obtain rfl := List.mem_singleton.mp other
      exact ⟨rfl,trivial,Nat.le_refl _,by decide⟩
  have sep : credit.Pairwise fun i j => ∃ w, True ∧ τ w i ≠ τ w j := by
    refine List.pairwise_cons.mpr ⟨?_,List.pairwise_singleton _ _⟩
    intro j h
    obtain rfl := List.mem_singleton.mp h
    let u : Data 2 := (fun i => i == 0,fun _ => false)
    refine ⟨u,trivial,?_⟩
    change (τ u ∘ learner.output) (0 : Fin 2) ≠ (τ u ∘ learner.output) (1 : Fin 2)
    have e : (τ u ∘ learner.output : Bits 2) = weights u := exact_weights u
    erw [e]
    decide
  have small := (Accounting.compute learner (pos.block (fun _ => True) ⟨0,1⟩) (fun _ h => h.1) eval labels (fun _ => True) τ credit
    (fun i mem => ⟨i,inside i mem,fun _ _ => rfl⟩) sep).2
  rw [fits_policy.2.2] at small
  exact ⟨small,learns,inside⟩

end Verity.Example.Controls
