import Circuit

/-! A placement locates each gate of C in space and time. A single
    pebbling accounts for retention and deliveries on that placement.
    Initial data enter as input gates. A recomputation uses a new gate. -/
set_option autoImplicit false
namespace Verity
variable {Op : Nat → Type} {L : Type}

/-- Every event has a device and a tick. An input's tick records when it
    becomes available. Positive delays, occupancy and rates belong to the
    feasibility assumptions on a placement. -/
structure Placement (C : CircuitDescription Op) (L : Type) where
  device : C.Gate → L
  tick : C.Gate → Nat
  forward : ∀ {g h}, g ∈ C.sources h → tick g ≤ tick h

namespace Placement
variable {C : CircuitDescription Op} (p : Placement C L) (devices : L → Prop) (ticks : Std.Rco Nat)

/-- Computed gates on the selected devices in [lower, upper). The result is
    a predicate on gates. Inputs supply values to the block. Empty or reversed
    ranges select no operations. -/
def block (g : C.Gate) : Prop :=
  C.computed g = true ∧ devices (p.device g) ∧ ticks.lower ≤ p.tick g ∧ p.tick g < ticks.upper

end Placement
end Verity

namespace Verity
variable {Op : Nat → Type} {C : CircuitDescription Op} {L : Type}

structure Delivery (L G : Type) where
  src : L
  dst : L
  gate : G

/-- State at the beginning of each tick and ordered deliveries during it.
    Duplicate values occupy separate slots. Gate indices identify the
    values that are held, even when their bits happen to be equal. -/
structure Pebbling (p : Placement C L) where
  held : Nat → List (L × C.Gate)
  moves : Nat → List (Delivery L C.Gate)

namespace Pebbling
variable {p : Placement C L} (q : Pebbling p)

/-- A local source before any copies of this gate in this tick. -/
def localAt (t : Nat) (x : L) (g : C.Gate) :=
  (x,g) ∈ q.held t ∨ (p.device g = x ∧ p.tick g = t)

def available (t : Nat) (x : L) (g : C.Gate) :=
  q.localAt t x g ∨ ∃ d ∈ q.moves t, d.dst = x ∧ d.gate = g

/-- Initial data enter through input gates. Deletion is free. No value can
    be retained without a source, relayed again in the same tick or read early.
    Within a tick the circuit's topological order still applies. -/
structure Legal : Prop where
  initial : q.held 0 = []
  send : ∀ t d, d ∈ q.moves t → d.src ≠ d.dst ∧ q.localAt t d.src d.gate
  keep : ∀ t x g, (x,g) ∈ q.held (t+1) → q.available t x g
  read : ∀ h g, g ∈ C.sources h → q.available (p.tick h) (p.device h) g

open Classical in
/-- Copies resident on the selected devices just before tick t. -/
noncomputable def resident (devices : L → Prop) (t : Nat) :=
  ((q.held t).filter fun z => decide (devices z.1)).map Prod.snd

open Classical in
/-- Preserve the order and multiplicity of transfers on a directed link. -/
noncomputable def link (a b : L) (t : Nat) :=
  (q.moves t).filter fun d => decide (d.src = a ∧ d.dst = b)

open Classical in
/-- Both capacities apply to the same schedule. Rate zero excludes a link.
    Units are one bit per gate in the Boolean model. -/
def Fits (space : L → Nat) (rate : L → L → Nat) :=
  (∀ t x, ((q.held t).filter fun z => decide (z.1 = x)).length ≤ space x) ∧
  (∀ t a b, (q.link a b t).length ≤ rate a b)

theorem resident_bound {space : L → Nat} {rate : L → L → Nat}
    (fits : q.Fits space rate) (x : L) (a : Nat) :
    (q.resident (· = x) a).length ≤ space x := by
  unfold resident
  rw [List.length_map]
  exact fits.1 a x

variable (devices : L → Prop) (ticks : Std.Rco Nat)

open Classical in
/-- All arrivals into X during tick t from devices outside X. -/
noncomputable def incoming (t : Nat) :=
  ((q.moves t).filter fun d => decide (¬ devices d.src ∧ devices d.dst)).map Delivery.gate

/-- All source addresses delivered across the cut, in tick order. -/
noncomputable def received :=
  (List.ofFn fun i : Fin (ticks.upper - ticks.lower) => q.incoming devices (ticks.lower+i.val)).flatten

/-- The physical count includes every bit crossing in this direction,
    regardless of whether it is used in a subsequent operation. -/
noncomputable def delivered := (q.received devices ticks).length

open Classical in
/-- A minimal Boolean hardware model 𝓗. Count each operation on the device
    and tick where it occurs. More specific devices can restrict 𝓗 further. -/
def feasible (operations space : L → Nat) (rate : L → L → Nat) : Prop :=
  q.Legal ∧ q.Fits space rate ∧
  ∀ x t, ((List.finRange C.size).filter fun g =>
    decide (p.block (· = x) ⟨t,t+1⟩ g)).length ≤ operations x

end Pebbling
end Verity
