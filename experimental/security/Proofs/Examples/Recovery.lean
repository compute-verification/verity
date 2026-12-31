module

public import verity.circuits.Evaluation
public import security.Proofs.Training.Recovery
public import security.Proofs.Examples.WeightCircuit

@[expose] public section

set_option autoImplicit false
namespace Verity.Example.Weights
open Binary Learning

private theorem initial (w : Input) : τ w 0 = w.1 :=
  actual.evaluate_input eval _ 0 rfl

private theorem update (w : Input) : τ w 3 = (w.1 ^^ w.2.1) := by
  have h := actual.evaluate_correct eval (raw w) 3
  change τ w 3 = (τ w 0 ^^ τ w 1) at h
  have x : τ w 1 = w.2.1 := actual.evaluate_input eval _ 1 rfl
  rwa [initial,x] at h

/-- The declaration computes the update. Its block reads
    θ as a registered input, charges x and performs a single XOR. -/
def declared : CircuitDescription Op where
  size := 3
  gate
    | ⟨0,_⟩ | ⟨1,_⟩ => .input
    | ⟨2,_⟩ => .apply .add id
  outputCount := 1
  output _ := 2

local instance instNeZeroNatSizeOpDeclared : NeZero declared.size := ⟨by decide⟩

def values (w : Input) := declared.evaluate eval (fun i => free w i)

private theorem pinned (g : declared.Gate) (_ : declared.computed g = false)
    (h : (g == 0) = true) : ∃ i, ∀ w, free w i = values w g := by
  have eq : g = 0 := by simpa using h
  subst g
  exact ⟨0,fun w => (declared.evaluate_input eval (fun i => free w i) 0 rfl).symm⟩

private theorem link (w : Input) (eq : declared.correctAt eval (values w) 2) :
    values w 2 = τ w 3 := by
  change values w 2 = (values w 0 ^^ values w 1) at eq
  have a : values w 0 = w.1 := declared.evaluate_input eval _ 0 rfl
  have b : values w 1 = w.2.1 := declared.evaluate_input eval _ 1 rfl
  rw [a,b] at eq
  exact eq.trans (update w).symm

/-- Recover the entire trace by crediting the update and supplying
    the four remaining computed bits as advice. -/
theorem complete : withConstants free ⟶[eval, (fun _ => True), 1, 1+4] τ := by
  refine from_credit (eval := @eval) (t := 1) (c := 1) (k := 1) (u := 4) actual raw
    (fun g _ => ⟨.inr ⟨g.val % 3,by omega⟩,fun _ => rfl⟩)
    declared values (fun g => g == 0) (fun _ => (0 : Fin 1)) (by decide) pinned
    [0] (by decide) (fun _ _ g _ w => declared.evaluate_correct eval _ g)
    ⟨[()],fun _ => [()]⟩ (fun _ => 2) (fun _ => false)
    (fun w _ => declared.correctAt eval (values w) 2)
    (fun _ _ w => declared.evaluate_correct eval _ _) ?_ ?_
    (fun _ _ => ⟨0,by decide,.inl (by decide)⟩) (by decide)
  · intro _ good
    refine ⟨3,by decide,fun w _ => ?_⟩
    exact (link w (good.2 () (by simp) w trivial)).symm
  · exact List.pairwise_singleton _ _

end Verity.Example.Weights
