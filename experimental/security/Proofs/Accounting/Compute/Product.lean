import security.Proofs.Protocols.PoUW
import security.Definitions.Complexity
import security.Definitions.Models.Hardware

/-! One multiplication under PoUW, from Core's `pouw` round to a computed
    source in the actual circuit C.
    * Declared bit: the formed product (a ⊕ s)·b of private data a, b and
      the salt s, which the prover sends after the salt.
    * Actual source: the gate of C delivered into the verifier's port at a
      fixed slot and tick, under one delivery schedule for the family.
    * Comparison family E: runs varying the data and the salt.
    A delivered bit gives `Materialized`, and a fixed schedule gives
    `Matches`. A computed source needs one more premise: no input gate of C
    carries a function of both the data and the salt. The round and the
    examples are in `Proofs/Examples/Product.lean`. -/
set_option autoImplicit false
namespace Verity.PoUW.Product

/-- The declared bit: one GF(2) product with a salted operand. -/
def product (a b s : Bool) : Bool := (a ^^ s) && b

variable {Op : Nat → Type} {C : CircuitDescription Op} {W : Type}

/-- On E, equal observations give equal values. -/
abbrev FixedOn (E : W → Prop) {H X : Type} (past : W → H) (value : W → X) : Prop :=
  Security.FixedBy (fun w : {w // E w} => past w.1) (fun w => value w.1)

/-- The first gate delivered into `devices` at tick t. -/
noncomputable def delivered {L : Type} {p : Placement C L} (q : Pebbling p)
    (devices : L → Prop) (t : Nat) (_ : Unit) : Option C.Gate :=
  (q.incoming devices t)[0]?

/-- One run. The port carries exactly the declared bit at tick t. -/
theorem materialized_of_port {L : Type} {p : Placement C L} {q : Pebbling p}
    {devices : L → Prop} {t : Nat} {τ : C.Trace} {z : Bool}
    (seen : (q.incoming devices t).map τ = [z]) :
    Materialized τ (fun _ => z) (delivered q devices t) := by
  intro _
  unfold delivered
  cases h : q.incoming devices t with
  | nil => simp [h] at seen
  | cons g rest => simp_all

/-- One schedule for the whole family locates one source for the bit. -/
theorem matches_of_port {L : Type} {p : Placement C L} (q : Pebbling p)
    (devices : L → Prop) (t : Nat) {E : W → Prop} {τ : W → C.Trace} {z : W → Bool}
    (nonempty : ∃ w, E w) (seen : ∀ w, E w → (q.incoming devices t).map (τ w) = [z w]) :
    Matches E τ (fun w (_ : Unit) => z w) (fun _ => True) (fun _ => True) :=
  match_inputs (fun _ _ _ => trivial) nonempty fun w hw => materialized_of_port (seen w hw)

/-- A match moves to computed gates when each input gate of C is fixed on
    E by the data alone or by the salt alone, and no selected bit is. -/
theorem computed_of_separated {D S I : Type} {E : W → Prop} {τ : W → C.Trace}
    {v : W → I → Bool} {selected : I → Prop} (data : W → D) (salt : W → S)
    (h : Matches E τ v (fun _ => True) selected)
    (inputs : ∀ g, C.computed g = false → FixedOn E data (τ · g) ∨ FixedOn E salt (τ · g))
    (fresh : ∀ i, selected i → ¬FixedOn E data (v · i) ∧ ¬FixedOn E salt (v · i)) :
    Matches E τ v (fun g => C.computed g = true) selected := by
  apply h.computed
  intro i hi g input
  apply Classical.byContradiction
  intro none
  have same : ∀ w, E w → τ w g = v w i := fun w hw =>
    Classical.byContradiction fun ne => none ⟨w, hw, ne⟩
  rcases inputs g input with fx | fx
  · exact (fresh i hi).1 fun u u' eq => (same u.1 u.2).symm.trans ((fx eq).trans (same u'.1 u'.2))
  · exact (fresh i hi).2 fun u u' eq => (same u.1 u.2).symm.trans ((fx eq).trans (same u'.1 u'.2))

/-- On a family spanning every data and salt value, the product is fixed
    neither by the data nor by the salt. -/
theorem product_fresh {E : W → Prop} (a b s : W → Bool)
    (spans : ∀ x y z, ∃ w, E w ∧ a w = x ∧ b w = y ∧ s w = z) :
    ¬FixedOn E (fun w => (a w, b w)) (fun w => product (a w) (b w) (s w)) ∧
      ¬FixedOn E s (fun w => product (a w) (b w) (s w)) := by
  obtain ⟨u, hu, au, bu, su⟩ := spans true true false
  obtain ⟨v, hv, av, bv, sv⟩ := spans true true true
  obtain ⟨x, hx, ax, bx, sx⟩ := spans true false false
  constructor
  · intro fixed
    have : product (a u) (b u) (s u) = product (a v) (b v) (s v) :=
      @fixed ⟨u, hu⟩ ⟨v, hv⟩ (by simp [au, bu, av, bv])
    rw [au, bu, su, av, bv, sv] at this
    exact absurd this (by decide)
  · intro fixed
    have : product (a u) (b u) (s u) = product (a x) (b x) (s x) :=
      @fixed ⟨u, hu⟩ ⟨x, hx⟩ (by simp [su, sx])
    rw [au, bu, su, ax, bx, sx] at this
    exact absurd this (by decide)

/-- **One multiplication.** The port carries the formed product on every
    run of a family spanning the data and the salt, under one schedule.
    If each input gate of C is fixed by the data alone or by the salt
    alone, a computed gate of C supplies the product throughout E. -/
theorem product_computed {L : Type} {p : Placement C L} (q : Pebbling p)
    (devices : L → Prop) (t : Nat) {E : W → Prop} (τ : W → C.Trace) (a b s : W → Bool)
    (spans : ∀ x y z, ∃ w, E w ∧ a w = x ∧ b w = y ∧ s w = z)
    (seen : ∀ w, E w → (q.incoming devices t).map (τ w) = [product (a w) (b w) (s w)])
    (inputs : ∀ g, C.computed g = false →
      FixedOn E (fun w => (a w, b w)) (τ · g) ∨ FixedOn E s (τ · g)) :
    Matches E τ (fun w (_ : Unit) => product (a w) (b w) (s w)) (fun g => C.computed g = true)
      (fun _ => True) := by
  obtain ⟨w, hw, -⟩ := spans false false false
  exact computed_of_separated (fun w => (a w, b w)) s (matches_of_port q devices t ⟨w, hw⟩ seen)
    inputs fun _ _ => product_fresh a b s spans

end Verity.PoUW.Product
