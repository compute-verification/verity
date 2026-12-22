import security.Proofs.Accounting.Compute.Product
import security.Proofs.Examples.Boolean
import verity.protocols.accounting.compute.PoUW
import verity.runtime.Runtime

/-! One multiplication: Core's `pouw` round for the formed product, and
    three circuits over all eight data and salt values. -/
set_option autoImplicit false
namespace Verity.PoUW.Product
open Binary

/-! ## The round -/
inductive Request (p : Rounds.Party) : Type → Type where
  | data : Request p (Bool × Bool)
  | coin : Request p Rounds.Message

def form (x : Bool × Bool) (s : Rounds.Message) : Option Rounds.Message := do
  return [product x.1 x.2 (← s.head?)]

/-- Opens the operands in the clear: a transparent reference only. -/
def opening (x : Bool × Bool) (_ _ : Rounds.Message) : Option Rounds.Message := some [x.1, x.2]

def check : List Rounds.Message → Bool
  | [_, [s], [z], _, [a, b]] => z == product a b s
  | _ => false

/-- The registered workload at index zero, then Core's `pouw`. -/
def audit : Rounds.Protocol Request :=
  ⟨"V", [], .none, fun _ _ => some [], false⟩ ::
    Rounds.pouw "P" "V" .data .coin .coin form opening check

private def honest (a b s : Bool) : Rounds.Provider Request (Except String) :=
  fun {_ _} r => match r with
    | .data => pure (some (a, b))
    | .coin => pure (some [s])

-- The honest prover is accepted on every data and salt value.
#guard [false,true].all fun a => [false,true].all fun b => [false,true].all fun s =>
  (audit.results (honest a b s)).toOption == some [some [true]]

/-! ## Circuits over all eight runs -/

abbrev Run := Bool × Bool × Bool
def all : Run → Prop := fun _ => True

private theorem spans : ∀ x y z, ∃ w : Run, all w ∧ w.1 = x ∧ w.2.1 = y ∧ w.2.2 = z :=
  fun x y z => ⟨(x, y, z), trivial, rfl, rfl, rfl⟩

/-- Inputs a, b, s; gate 3 forms a ⊕ s and gate 4 multiplies by b. -/
def honestCircuit : CircuitDescription Binary.Op where
  size := 5
  gate
    | ⟨0,_⟩ | ⟨1,_⟩ | ⟨2,_⟩ => .input
    | ⟨3,_⟩ => .apply .add (fun i => if i = 0 then 0 else 2)
    | ⟨4,_⟩ => .apply .mul (fun i => if i = 0 then 3 else 1)
  outputCount := 1
  output _ := 4

def honestTrace (w : Run) (g : honestCircuit.Gate) : Bool :=
  match g.val with
  | 0 => w.1 | 1 => w.2.1 | 2 => w.2.2 | 3 => w.1 ^^ w.2.2 | _ => product w.1 w.2.1 w.2.2

/-- **Positive.** The honest circuit meets the input premise, so its
    computed gate 4 supplies the product throughout the family. -/
theorem honest_computed :
    (∀ w g, honestCircuit.correctAt eval (honestTrace w) g) ∧
    Matches all honestTrace (fun w (_ : Unit) => product w.1 w.2.1 w.2.2)
      (fun g => honestCircuit.computed g = true) (fun _ => True) := by
  refine ⟨fun w g => ?_, ?_⟩
  · match g with
    | ⟨0,_⟩ | ⟨1,_⟩ | ⟨2,_⟩ => trivial
    | ⟨3,_⟩ | ⟨4,_⟩ => obtain ⟨a, b, s⟩ := w; cases a <;> cases b <;> cases s <;> rfl
  refine computed_of_separated (fun w : Run => (w.1, w.2.1)) (fun w : Run => w.2.2)
    (fun _ _ => ⟨⟨4, by decide⟩, trivial, fun _ _ => rfl⟩) ?_
    (fun _ _ => product_fresh (fun w : Run => w.1) (fun w => w.2.1) (fun w => w.2.2) spans)
  intro g input
  match g with
  | ⟨0,_⟩ => exact .inl fun _ _ eq => by simpa [honestTrace] using congrArg Prod.fst eq
  | ⟨1,_⟩ => exact .inl fun _ _ eq => by simpa [honestTrace] using congrArg Prod.snd eq
  | ⟨2,_⟩ => exact .inr fun _ _ eq => by simpa [honestTrace] using eq
  | ⟨3,_⟩ | ⟨4,_⟩ => simp [CircuitDescription.computed, honestCircuit] at input

/-- Inputs a, b, s and a helper bit h; gate 4 multiplies a by b. -/
def helped : CircuitDescription Binary.Op where
  size := 5
  gate
    | ⟨0,_⟩ | ⟨1,_⟩ | ⟨2,_⟩ | ⟨3,_⟩ => .input
    | ⟨4,_⟩ => .apply .mul (fun i => if i = 0 then 0 else 1)
  outputCount := 1
  output _ := 4

/-- The helper delivers the product after the salt. -/
def helpedTrace (w : Run) (g : helped.Gate) : Bool :=
  match g.val with
  | 0 => w.1 | 1 => w.2.1 | 2 => w.2.2 | 3 => product w.1 w.2.1 w.2.2 | _ => w.1 && w.2.1

/-- **Overstatement defeated.** C computes as many gates as one reference
    multiplication, its trace is valid and the product is materialized on
    every run, at a fixed source. Yet no computed gate supplies it: the
    source is an input that the data alone and the salt alone do not fix. -/
theorem helped_not_computed :
    helped.computedGates.length = 1 ∧
    (∀ w g, helped.correctAt eval (helpedTrace w) g) ∧
    (∀ w, Materialized (helpedTrace w) (fun _ : Unit => product w.1 w.2.1 w.2.2) (fun _ => some ⟨3, by decide⟩)) ∧
    ¬Matches all helpedTrace (fun w (_ : Unit) => product w.1 w.2.1 w.2.2)
      (fun g => helped.computed g = true) (fun _ => True) ∧
    ¬(FixedOn all (fun w : Run => (w.1, w.2.1)) (helpedTrace · ⟨3, by decide⟩) ∨
      FixedOn all (fun w : Run => w.2.2) (helpedTrace · ⟨3, by decide⟩)) := by
  refine ⟨by decide, fun w g => ?_, fun _ _ => rfl, ?_, ?_⟩
  · match g with
    | ⟨0,_⟩ | ⟨1,_⟩ | ⟨2,_⟩ | ⟨3,_⟩ => trivial
    | ⟨4,_⟩ => obtain ⟨a, b, s⟩ := w; cases a <;> cases b <;> cases s <;> rfl
  · intro h
    obtain ⟨g, computed, eq⟩ := h () trivial
    have := eq (true, true, true) trivial
    match g with
    | ⟨0,_⟩ | ⟨1,_⟩ | ⟨2,_⟩ | ⟨3,_⟩ => simp [CircuitDescription.computed, helped] at computed
    | ⟨4,_⟩ => simp [helpedTrace, product] at this
  · have := product_fresh (fun w : Run => w.1) (fun w => w.2.1) (fun w => w.2.2) spans
    exact fun h => h.elim this.1 this.2

/-- Inputs a, b, s; gate 3 multiplies a by b, with no salt. -/
def unsalted : CircuitDescription Binary.Op where
  size := 4
  gate
    | ⟨0,_⟩ | ⟨1,_⟩ | ⟨2,_⟩ => .input
    | ⟨3,_⟩ => .apply .mul (fun i => if i = 0 then 0 else 1)
  outputCount := 1
  output _ := 3

def unsaltedTrace (w : Run) (g : unsalted.Gate) : Bool :=
  match g.val with
  | 0 => w.1 | 1 => w.2.1 | 2 => w.2.2 | _ => w.1 && w.2.1

/-- **Exhaustion alone.** C spends exactly the reference cost of one
    multiplication on a valid trace, yet no gate of C carries the formed
    product on every run, so neither `Materialized` nor `Matches` holds. -/
theorem cost_without_source :
    unsalted.computedGates.length = 1 ∧
    (∀ w g, unsalted.correctAt eval (unsaltedTrace w) g) ∧
    ∀ source : Unit → Option unsalted.Gate,
      ¬∀ w, Materialized (unsaltedTrace w) (fun _ => product w.1 w.2.1 w.2.2) source := by
  refine ⟨by decide, fun w g => ?_, fun source h => ?_⟩
  · match g with
    | ⟨0,_⟩ | ⟨1,_⟩ | ⟨2,_⟩ => trivial
    | ⟨3,_⟩ => obtain ⟨a, b, s⟩ := w; cases a <;> cases b <;> cases s <;> rfl
  have := h (true, true, true) ()
  cases hs : source () with
  | none => simp [hs] at this
  | some g =>
    rw [hs] at this
    match g with
    | ⟨0,_⟩ | ⟨1,_⟩ | ⟨2,_⟩ | ⟨3,_⟩ => simp [unsaltedTrace, product] at this

end Verity.PoUW.Product
