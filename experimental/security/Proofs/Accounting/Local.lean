module

public import security.Proofs.Accounting.Pebbling

/-! Compare what the same devices can do across runs. Gate indices,
placements and delivery schedules are local to each unrolled circuit. -/

@[expose] public section
set_option autoImplicit false
namespace Verity
namespace Pebbling
variable {Op : Nat → Type} {C : CircuitDescription Op} {L : Type}
  {p : Placement C L} (q : Pebbling p)

/-- Ordered contents, including their length. Any further observable
    choice of slots, addresses or routing belongs in the other inputs. -/
noncomputable def stored (devices : L → Prop) (t : Nat) (τ : C.Trace) :=
  (q.resident devices t).map τ

/-- Values entering the selected devices, preserving empty ticks. -/
noncomputable def arrived (devices : L → Prop) (start n : Nat) (τ : C.Trace) :=
  fun i : Fin n => (q.incoming devices (start+i.val)).map τ

/-- The rule is shared across runs. Any other control or local input
    used by that rule must be supplied in extra. -/
def follows {A Y : Type} {n : Nat} (devices : L → Prop) (start : Nat) (τ : C.Trace)
    (extra : Fin n → A) (out : Fin n → Y)
    (step : Fin n → List Bool → List Bool → A → List Bool × Y) : Prop :=
  ∀ i : Fin n, (q.stored devices (start+i.val+1) τ, out i) =
    step i (q.stored devices (start+i.val) τ) (q.arrived devices start n τ i) (extra i)

end Pebbling

namespace Accounting
variable {Op : Nat → Type} {L W A Y : Type} {C : W → CircuitDescription Op}
  {p : ∀ w, Placement (C w) L}

/-- One fixed rule for a tick suffices. Equal inputs through a cut give
    equal storage at that cut and equal earlier outputs. No equality of
    future inputs, internal gates or gate indices is required. -/
theorem by_tick {n : Nat} (devices : L → Prop) (start : Nat)
    (q : ∀ w, Pebbling (p w)) (τ : ∀ w, (C w).Trace)
    (extra : W → Fin n → A) (out : W → Fin n → Y)
    (step : Fin n → List Bool → List Bool → A → List Bool × Y)
    {E : W → Prop}
    (runs : ∀ w, E w → (q w).follows devices start (τ w) (extra w) (out w) step)
    {u v : W} (hu : E u) (hv : E v) {k : Nat} (le : k ≤ n)
    (initial : (q u).stored devices start (τ u) = (q v).stored devices start (τ v))
    (arrivals : ∀ i : Fin n, i.val < k →
      ((q u).incoming devices (start+i.val)).map (τ u) =
      ((q v).incoming devices (start+i.val)).map (τ v))
    (inputs : ∀ i : Fin n, i.val < k → extra u i = extra v i) :
    (q u).stored devices (start+k) (τ u) = (q v).stored devices (start+k) (τ v) ∧
      ∀ i : Fin n, i.val < k → out u i = out v i := by
  have advance (i : Fin n) (hi : i.val < k)
      (same : (q u).stored devices (start+i.val) (τ u) =
              (q v).stored devices (start+i.val) (τ v)) :
      (q u).stored devices (start+i.val+1) (τ u) =
        (q v).stored devices (start+i.val+1) (τ v) ∧ out u i = out v i := by
    apply Prod.mk.inj
    rw [runs u hu i,runs v hv i,same,inputs i hi]
    simp only [Pebbling.arrived,arrivals i hi]
  have state (t : Nat) (ht : t ≤ k) :
      (q u).stored devices (start+t) (τ u) = (q v).stored devices (start+t) (τ v) := by
    induction t with
    | zero => exact initial
    | succ t ih => exact (advance ⟨t,by omega⟩ ht (ih (by omega))).1
  exact ⟨state k (by omega),fun i hi => (advance i hi (state _ (by omega))).2⟩

end Accounting
end Verity
