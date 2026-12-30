module

public import security.Proofs.Protocols.Circuit

/-! The circuit relation on x ↦ ¬x ↦ x with one-bit ports. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Examples.Circuit
open Security

inductive Op : Nat → Type where
  | neg : Op 1

def eval : ∀ {n}, Op n → Bits n → Bool
  | _, .neg, x => !(x 0)

def twice : CircuitDescription Op where
  size := 3
  gate
    | ⟨0, _⟩ => .input
    | ⟨1, _⟩ => .apply .neg fun _ => ⟨0, Nat.zero_lt_one⟩
    | ⟨2, _⟩ => .apply .neg fun _ => ⟨1, Nat.one_lt_two⟩
  outputCount := 1
  output _ := 2

/-- Binds the first bit of a value: the pad and the padded bit. -/
def padded : Commitment Bool 2 := fun _ _ x pad i =>
  if i.val = 0 then pad else ((List.ofFn x).headD false ^^ pad)

/-- Hides everything and binds nothing. -/
def constant : Commitment Bool 2 := fun _ _ _ _ _ => false

def bit (b : Bool) : Bits 2 := padded 0 (n := 1) (fun _ => b) false

/-- Input x at gate 0 and output y at gate 2, every gate claimed. -/
def claim (commit : Commitment Bool 2) (x y : Bits 2) : CircuitStatement twice commit where
  inside _ := True
  ports := [(⟨0, [⟨0, by decide⟩]⟩, x), (⟨1, [⟨2, by decide⟩]⟩, y)]

def run (commit : Commitment Bool 2) (x y : Bits 2) (input : Bool) : (claim commit x y).Witness where
  trace g := if g.val = 1 then !input else input
  blind _ := false

theorem run_correct (commit : Commitment Bool 2) (x y : Bits 2) (input : Bool) (g : twice.Gate) :
    twice.correctAt eval (run commit x y input).trace g := by
  match g with
  | ⟨0, _⟩ => trivial
  | ⟨1, _⟩ => simp [CircuitDescription.correctAt, twice, eval, run, Fin.castLE]
  | ⟨2, _⟩ => simp [CircuitDescription.correctAt, twice, eval, run, Fin.castLE]

/-- The honest witness of a true statement. -/
theorem holds : (claim padded (bit true) (bit true)).Holds eval (run _ _ _ true) := by
  refine ⟨fun g _ => run_correct _ _ _ _ g, fun i => ?_⟩
  match i with
  | ⟨0, _⟩ => funext k; match k with | ⟨0, _⟩ => rfl | ⟨1, _⟩ => rfl
  | ⟨1, _⟩ => funext k; match k with | ⟨0, _⟩ => rfl | ⟨1, _⟩ => rfl

/-- A changed output commitment leaves no witness. -/
theorem changed_output (w : (claim padded (bit true) (bit false)).Witness) :
    ¬(claim padded (bit true) (bit false)).Holds eval w := by
  intro h
  have input := congrFun (h.2 ⟨0, by decide⟩) ⟨1, by decide⟩
  have output := congrFun (h.2 ⟨1, by decide⟩) ⟨1, by decide⟩
  have pad₀ := congrFun (h.2 ⟨0, by decide⟩) ⟨0, by decide⟩
  have pad₁ := congrFun (h.2 ⟨1, by decide⟩) ⟨0, by decide⟩
  have middle := h.1 ⟨1, by decide⟩ trivial
  have last := h.1 ⟨2, by decide⟩ trivial
  simp [claim, padded, bit, Port.read] at input output pad₀ pad₁
  simp [CircuitDescription.correctAt, twice, eval, Fin.castLE] at middle last
  simp_all
  exact absurd (input.symm.trans (last.symm.trans output)) (by decide)

/-- Without binding, one statement has witnesses with different outputs.
    The statement alone then says nothing about the values committed. -/
theorem unbound (input : Bool) :
    (claim constant (fun _ => false) (fun _ => false)).Holds eval (run _ _ _ input) :=
  ⟨fun g _ => run_correct _ _ _ _ g, fun i => by
    match i with
    | ⟨0, _⟩ => rfl
    | ⟨1, _⟩ => rfl⟩

/-- Those two witnesses are the collision. -/
def collision : Collision constant :=
  (unbound true).collision (unbound false) ⟨1, by decide⟩ ⟨1, by decide⟩ rfl fun same => by
    have := congrFun same ⟨0, by decide⟩
    simp [claim, run, Port.read] at this

end Verity.Examples.Circuit
