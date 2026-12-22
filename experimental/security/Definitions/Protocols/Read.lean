import security.Definitions.Delay
import security.Definitions.Protocols.PoUS
import verity.protocols.Message

/-! One timed read on placed hardware. The memory attester releases a fresh
    address at its port and reads the reply off fixed wires by a deadline. -/
set_option autoImplicit false
namespace Verity.PoUS
variable {Op : Nat → Type} {L : Type} {C : CircuitDescription Op}

/-- What the attester's port fixes. The address enters at `address`. The
    reply is the values on `wires`, the same wires for every address. -/
structure Read (p : Placement C L) (r : Nat) where
  port : L
  /-- The attester's clock when it releases the address. -/
  release : Nat
  /-- Its clock at the last reading of a reply that passes. -/
  deadline : Nat
  /-- How far its clock can be from the ticks that place the gates. -/
  skew : Nat
  address : C.Gate → Prop
  wires : Fin r → C.Gate

variable {p : Placement C L} {r m c : Nat} {W : Type}

/-- The ticks in which the read can happen, whatever the skew. -/
def Read.window (R : Read p r) : Std.Rco Nat := ⟨R.release - R.skew,R.deadline + R.skew + 1⟩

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

/-- Finite signal speed at one read: who can take part in an answer. Only
    the count of the replies needs it, to charge each delivery once. -/
structure Read.Speed (R : Read p r) (devices : L → Prop) (delay : L → L → Nat) : Prop where
  /-- No signal travels between two devices faster than `delay`. -/
  signal : p.Delayed delay
  /-- The attester's clock, within its skew, bounds when a reply it
      accepts was on the wires. -/
  due : R.Due delay
  /-- Every device a signal can reach and return from in time is charged. -/
  reach : ∀ y, R.near delay y → devices y

/-- The physical assumptions of one timed read. The runs are indexed by a
    world and the address released. `devices` are charged for storage and
    traffic, and `side` holds their other inputs. -/
structure Read.Hardware (R : Read p r) (q : Pebbling p) (devices : L → Prop)
    (delay : L → L → Nat) (x : W → Fin (m+1) → C.Trace) (side : W → Bits c) : Prop where
  /-- One schedule of retained copies and deliveries explains every use. -/
  legal : q.Legal
  /-- Signals have finite speed and the charged devices are all that are in reach. -/
  speed : R.Speed devices delay
  /-- Nothing but the port learns the address, and not before its release. -/
  fresh : R.Released x
  /-- The charged devices' other inputs in the window are the c bits of `side`. -/
  coins : ∀ u v, side u = side v → ∀ g, C.computed g = false → devices (p.device g) →
    R.window.lower ≤ p.tick g → ¬R.address g → x u 0 g = x v 0 g

end Verity.PoUS
