module

public import verity.circuits.Evaluation
public import security.Proofs.Accounting.Compute.Block
public import security.Proofs.Complexity.Trace
public import verity.circuits.Growth
public import verity.circuits.Repeat
public import security.Proofs.Examples.Salted

@[expose] public section

/- A minimal example about counting raw product bits. The source circuit
   below computes precisely those bits, with no claim about serving,
   commitment, or proof costs. -/
namespace Verity.Example.SharedWork
open Salted PoUW Binary

/-- Both periods have four products with right operand one.
    The first period's chosen product returns the original left operand. -/
def period (w : Bits 3) (t : Bool) : Bits 19 :=
  trace (w 0) (fun _ => true) (if t then w 2 else w 1)

theorem localOK (w : Bits 3) (t : Bool) (j : Fin 4) : ¬ M (period w t) j := by
  have ok : correct (period w t) j := honest ..
  obtain ⟨a,b,_⟩ := (correct_iff ..).mp ok
  exact fun bad => bad ⟨a,b,product _ _ ok⟩

theorem carry (w : Bits 3) (j : Fin 4) :
    period w true 0 = period w false (resultGate j) := by
  have ok : correct (period w false) j := honest ..
  rw [product _ _ ok]
  change w 0 = (w 0 && period w false (right j))
  have one : period w false (right j) = true := by
    match j with | ⟨0,_⟩ | ⟨1,_⟩ | ⟨2,_⟩ | ⟨3,_⟩ => rfl
  rw [one,Bool.and_true]

abbrev Position := Bool × Fin 4
def value (w : Bits 3) (p : Position) := period w p.1 (witness p.2)

/-- One step takes the initial bit and the current salt. Keep the
    initial bit for the next step. Each XOR feeds four raw products. -/
def step : CircuitDescription Op :=
  Repeat.map (fun _ : Fin 1 => Op.add) (fun _ => id)

theorem step_input (i : Fin 1) : step.gate (i.castLE (by decide)) = .input := by
  obtain rfl : i = 0 := Subsingleton.elim ..
  rfl

def source := (step.unroll (fun (g : Fin 3) (_ : Fin 1) => g)
  (by decide) step_input [0]).1

/-- The second salt enters only after the first XOR. -/
def delivered (w : Bits 3) : source.Trace
  | ⟨0,_⟩ => w 0
  | ⟨1,_⟩ => w 1
  | ⟨3,_⟩ => w 2
  | _ => false

def actual (w : Bits 3) := source.evaluate eval (delivered w)

theorem valid (w : Bits 3) (i : source.Gate) : source.correctAt eval (actual w) i :=
  source.evaluate_correct eval _ i

theorem first_period (w : Bits 3) :
    step.evaluate eval (fun g => if g.val == 0 then w 0 else w 1) =
      actual w ∘ Fin.castLE (by decide : step.size ≤ source.size) := by
  have grow : step.grows source := step.grows_append step (fun _ : Fin 1 => (0 : Fin 3)) (by decide) step_input
  obtain ⟨_,early⟩ := step.prefix_values source eval grow
    (fun g => if g.val == 0 then w 0 else w 1) (delivered w)
  apply early
  intro g hg
  match g with
  | ⟨0,_⟩ | ⟨1,_⟩ => rfl
  | ⟨2,_⟩ => contradiction

theorem values (w : Bits 3) : actual w = fun g =>
    if g.val == 2 then xor (w 0) (w 1) else
    if g.val == 4 then xor (w 0) (w 2) else delivered w g := by
  apply source.evaluate_eq
  · intro g
    match g with
    | ⟨0,_⟩ | ⟨1,_⟩ | ⟨3,_⟩ => trivial
    | ⟨2,_⟩ | ⟨4,_⟩ => rfl
  · intro g hg
    match g with
    | ⟨0,_⟩ | ⟨1,_⟩ | ⟨3,_⟩ => rfl
    | ⟨2,_⟩ | ⟨4,_⟩ => contradiction

/-- All four positions in a period read the same XOR. -/
def atPosition (p : Position) : Option source.Gate :=
  some (if p.1 then (4 : Fin 5) else (2 : Fin 5))

theorem materialized (w : Bits 3) : Materialized (actual w) (value w) atPosition := by
  intro p
  unfold atPosition
  simp only [Option.map_some,Option.some.injEq]
  have sound := localOK w p.1 p.2
  unfold M at sound
  obtain ⟨n,m,_⟩ := Decidable.byContradiction sound
  unfold value
  rw [m,n]
  have one : period w p.1 (right p.2) = true := by
    rcases p with ⟨t,j⟩
    match j with | ⟨0,_⟩ | ⟨1,_⟩ | ⟨2,_⟩ | ⟨3,_⟩ => rfl
  rw [one,Bool.and_true,values]
  rcases p with ⟨t,_⟩
  cases t <;> rfl

theorem supplied : Matches (fun _ => True) actual value
    (fun g => g ∈ source.computedGates) (fun _ => True) := by
  refine match_inputs (source := atPosition) ?_ ⟨fun _ => false,trivial⟩ (fun w _ => materialized w)
  intro p g eq
  unfold atPosition at eq
  cases eq
  cases p.1 <;> decide

private theorem distinct : DistinctOn (fun _ => True) value [(false,0),(true,0)] := by
  simp [DistinctOn,List.pairwise_cons]
  exact ⟨fun i => i == 2,by decide⟩

private theorem boundary (g : source.Gate) (enter : source.enters (fun _ => True) g)
    (w : Bits 3) (_ : True) : delivered w (id g) = actual w g := by
  simp only [CircuitDescription.enters,not_true_eq_false,false_and,or_false,true_and] at enter
  exact (source.evaluate_input eval _ g enter).symm

private theorem whole : Matches (fun _ => True) actual value (fun _ => True) (fun _ => True) := by
  intro p _
  obtain ⟨g,_,eq⟩ := supplied p trivial
  exact ⟨g,trivial,eq⟩

/-- Eight nominated positions across two periods cost exactly two
    gates together. No proper subset of the salt choices is assumed. -/
theorem tuple_cost : delivered ⟶[eval, (fun _ => True), 2] value ∧
    ∀ u, delivered ⟶[eval, (fun _ => True), u] value → 2 ≤ u := by
  constructor
  · have bound := Accounting.producers source (fun _ => True) eval delivered (fun _ => True)
      delivered id boundary value (by simp only [true_or]; exact whole)
    rw [Accounting.units] at bound
    simp only [decide_true] at bound
    exact bound
  · intro u small
    refine small.lower [(false,0),(true,0)] distinct ?_
    · intro p _ use
      obtain ⟨g,all⟩ := use
      have diff : ∀ p : Position, ∀ g : source.Gate,
          delivered (fun _ => true) g ≠ value (fun _ => true) p ∨
          delivered (fun i => i == 0) g ≠ value (fun i => i == 0) p := by
        simp only [Prod.forall]
        decide
      exact (diff p g).elim (fun h => h (all _ trivial)) (fun h => h (all _ trivial))

/-- The joint lower bound transfers to this circuit once across both periods. -/
theorem required_work :
    2 ≤ source.work (fun _ => True) (fun g => if source.computed g then 1 else 0) := by
  exact Accounting.work_lower_bound source (fun _ => True) eval delivered (fun _ => True)
    delivered id boundary value whole tuple_cost.2

/-- The eight labels cannot justify eight substitutions. One per period
    suffices to recover every computed bit for every choice of inputs. -/
theorem two :
    ∃ r : List (source.Gate × Position),
      (source.computedGates.filter fun g => (r.lookup g).isNone).length = 0 ∧
      ∀ w, replay source eval r (inputs source (actual w)) (value w) = actual w := by
  obtain ⟨r,_,bound,ok⟩ := residual source eval (fun _ => True) actual value
    (fun w _ => valid w) ([(false,0),(true,0)] : List Position)
    (fun p => [p]) (fun _ => false) (fun w p => ¬ M (period w p.1) p.2)
    (fun _ _ w _ => localOK w _ _) (fun p _ => supplied p trivial) distinct
  have count : source.computedGates.length = 2 := by decide
  change (source.computedGates.filter fun g => (r.lookup g).isNone).length + 2 ≤ source.computedGates.length at bound
  exact ⟨r,by omega,fun w => ok w trivial⟩

end Verity.Example.SharedWork
