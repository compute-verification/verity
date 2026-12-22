import security.Definitions.Models.Hardware

/-! Finite signal speed on a placed circuit. A placement alone lets a wire
    join any two devices within one tick. -/
set_option autoImplicit false
namespace Verity
variable {Op : Nat → Type} {L : Type}

/-- A wire path from g to h, or g itself. -/
inductive CircuitDescription.Reaches (C : CircuitDescription Op) : C.Gate → C.Gate → Prop where
  | refl (g : C.Gate) : Reaches C g g
  | step {g h k : C.Gate} : Reaches C g h → h ∈ C.sources k → Reaches C g k

/-- An event at x has no effect at y for `delay x y` ticks. Zero delay
    everywhere is the placement with no further assumption. -/
structure Placement.Delayed {C : CircuitDescription Op} (p : Placement C L)
    (delay : L → L → Nat) : Prop where
  wire : ∀ {g h}, g ∈ C.sources h → p.tick g + delay (p.device g) (p.device h) ≤ p.tick h
  here : ∀ x, delay x x = 0
  triangle : ∀ x y z, delay x z ≤ delay x y + delay y z

end Verity
