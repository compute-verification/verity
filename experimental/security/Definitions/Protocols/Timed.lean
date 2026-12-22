import security.Definitions.Models.Hardware
import security.Definitions.Protocols.PoUS

/-! One timed read on placed hardware. The memory attester releases a fresh
    address at its port and reads the reply off fixed wires before a
    deadline. The premises below are about the placement and the inputs.
    None is implied by a legal pebbling. -/
set_option autoImplicit false
namespace Verity
variable {Op : Nat → Type} {L : Type}

/-- A wire path from g to h, or g itself. -/
inductive CircuitDescription.Reaches (C : CircuitDescription Op) : C.Gate → C.Gate → Prop where
  | refl (g : C.Gate) : Reaches C g g
  | step {g h k : C.Gate} : Reaches C g h → h ∈ C.sources k → Reaches C g k

variable {C : CircuitDescription Op}

/-- Finite signal speed. An event at x has no effect at y for `delay x y`
    ticks. A placement alone allows a wire between any two devices within
    one tick, which is the case of zero delay. -/
structure Placement.Delayed (p : Placement C L) (delay : L → L → Nat) : Prop where
  wire : ∀ {g h}, g ∈ C.sources h → p.tick g + delay (p.device g) (p.device h) ≤ p.tick h
  here : ∀ x, delay x x = 0
  triangle : ∀ x y z, delay x z ≤ delay x y + delay y z

namespace PoUS

/-- What the attester's port fixes. The window opens at the tick the
    address is released and closes at the first tick that is too late, both
    on the clock that places the gates. The address enters at `address`.
    The reply is the values on `wires`, the same wires for every address. -/
structure Read (p : Placement C L) (r : Nat) where
  port : L
  window : Std.Rco Nat
  address : C.Gate → Prop
  wires : Fin r → C.Gate

variable {p : Placement C L} {r m : Nat} {W : Type}

/-- Close enough for the address to arrive and an answer to return in the window. -/
def Read.near (R : Read p r) (delay : L → L → Nat) (x : L) : Prop :=
  R.window.lower + delay R.port x + delay x R.port < R.window.upper

/-- Each reply wire's value can be at the port before the window closes. -/
def Read.Due (R : Read p r) (delay : L → L → Nat) : Prop :=
  ∀ j, p.tick (R.wires j) + delay (p.device (R.wires j)) R.port < R.window.upper

/-- The address is fresh. It enters at the port and no earlier than the
    window opens, its bits depend on the address alone, and every other
    input of the run is the same whichever address is released. -/
structure Read.Released (R : Read p r) (x : W → Fin (m+1) → C.Trace) : Prop where
  enters : ∀ g, R.address g →
    C.computed g = false ∧ p.device g = R.port ∧ R.window.lower ≤ p.tick g
  common : ∀ u v i g, R.address g → x u i g = x v i g
  fixed : ∀ w i g, C.computed g = false → ¬R.address g → x w i g = x w 0 g

end PoUS
end Verity
