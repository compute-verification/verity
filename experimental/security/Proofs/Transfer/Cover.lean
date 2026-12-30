module

public import security.Proofs.Transfer.Bound

/-! Use a family of overlapping comparisons. Each draw of interest
    must belong to at least h cases. Bound each case on the original
    experiment, even if the comparison needs a different circuit in
    each case. Multiplicity allows nonuniform weights. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Transfer
open Verity Classical

variable {W L A Y H Z : Type} {ws : List W} {hs : List H}
  {Q : A → Y → Prop} {task : W → A} {den h num err scale : Nat}

theorem bound_by_cover (labels : List L) (event : W → Prop) (part : L → W → Prop)
    (covers : ∀ w, event w → h ≤ hits labels (fun i => part i w))
    (each : ∀ i ∈ labels, den * hits ws (part i) ≤ num * ws.length) :
    (h*den) * hits ws event ≤ (labels.length*num) * ws.length := by
  rw [Nat.mul_assoc labels.length]
  exact count_by_cover labels event part covers each

/-- A bound per case suffices. Each case may itself involve several
    wirings or several sets of correct positions. Only acceptance outside
    M incurs the protocol error, once for the entire experiment. -/
theorem joint_by_cover {accept : W → H → Prop} {view : W → H → Z}
    {out : Z → W → Y} {M : Z → W → Prop}
    (independent : IndependentView hs view)
    (error : AcceptedOutside ws hs accept view M err scale)
    (labels : List L) (part : Z → L → W → Prop)
    (covers : ∀ z w, M z w → h ≤ hits labels (fun i => part z i w))
    (each : ∀ z, ∀ i ∈ labels,
      den * hits ws (fun w => part z i w ∧ Q (task w) (out z w)) ≤ num * ws.length) :
    Task.Joint (pairs ws hs) (fun p => task p.1) (fun p => accept p.1 p.2)
      (fun p => out (view p.1 p.2) p.1)
      Q (labels.length * num * scale + err*(h*den)) (h*den*scale) := by
  apply lift_bound (win := fun z w => Q (task w) (out z w)) independent error
  intro z
  refine bound_by_cover labels _ (fun i w => part z i w ∧ Q (task w) (out z w)) ?_ (each z)
  exact fun w ok => Nat.le_trans (covers z w ok.1) (hits.mono _ (fun _ hi => ⟨hi,ok.2⟩))

end Verity.Transfer
