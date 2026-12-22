import security.Proofs.Accounting.Compute.Trace
import security.Proofs.Examples.Boolean
import security.Proofs.Unroll

/-! This example isolates an input-dependent choice of source.
    The private input x is fixed before two fresh bits s and t.
    The required bit is s AND t. One computed position holds it
    across all four salts for each x. The position depends on x. -/
set_option autoImplicit false
namespace Verity.Example.Moving
open Binary

abbrev Run := Bool × Bool × Bool

def actual : CircuitDescription Op where
  size := 6
  gate
    | ⟨0,_⟩ | ⟨1,_⟩ | ⟨2,_⟩ => .input
    | ⟨3,_⟩ => .apply .add (fun i => if i = 0 then 0 else 1)
    | ⟨4,_⟩ => .apply .mul (fun i => if i = 0 then 3 else 2)
    | ⟨5,_⟩ => .apply .add (fun i => if i = 0 then 4 else 2)
  outputCount := 2
  output i := if i = 0 then 4 else 5

local instance : NeZero actual.size := ⟨by decide⟩

def τ (w : Run) : actual.Trace :=
  let (x,s,t) := w
  let a := x ^^ s
  let b := a && t
  fun g => match g with
    | ⟨0,_⟩ => x
    | ⟨1,_⟩ => s
    | ⟨2,_⟩ => t
    | ⟨3,_⟩ => a
    | ⟨4,_⟩ => b
    | ⟨5,_⟩ => b ^^ t

private theorem valid (w : Run) (g : actual.Gate) : actual.correctAt eval (τ w) g := by
  match g with
  | ⟨0,_⟩ | ⟨1,_⟩ | ⟨2,_⟩ => trivial
  | ⟨3,_⟩ | ⟨4,_⟩ | ⟨5,_⟩ => rfl

def target (w : Run) := w.2.1 && w.2.2
def initial (w : Run) : Bool ⊕ Fin 3 → Bool :=
  Sum.elim id (fun i => if i = 0 then w.1 else if i = 1 then w.2.1 else w.2.2)
def available (w : Run) : (Bool ⊕ Fin 3) ⊕ Fin 1 → Bool :=
  Sum.elim (initial w) (fun _ => target w)

open Program

/-- P has x before it gets the challenge bits. It computes both
    outputs of the fixed arithmetic fragment and sends one of them. -/
def prover : Program Op 1 :=
  .receive .challenge (.receive .challenge (
    .compute .add (fun i => if i = 0 then 0 else 1) (
    .compute .mul (fun i => if i = 0 then 3 else 2) (
    .compute .add (fun i => if i = 0 then 4 else 2) (
    .branch 0 (.send 5 .halt) (.send 4 .halt))))))

private def finish (x s t : Bool) : State eval :=
  let first : History Op 1 := .start (fun _ => (.privateInput,x))
  let inputs := (first.input .challenge s).input .challenge t
  let a := inputs.apply .add (fun i => if i = 0 then 0 else 1) (x ^^ s)
  let b := a.apply .mul (fun i => if i = 0 then 3 else 2) ((x ^^ s) && t)
  let c := b.apply .add (fun i => if i = 0 then 4 else 2) (((x ^^ s) && t) ^^ t)
  ⟨6,c.emit (if x then 5 else 4),by
    intro g
    match g with
    | ⟨0,_⟩ | ⟨1,_⟩ | ⟨2,_⟩ => trivial
    | ⟨3,_⟩ | ⟨4,_⟩ | ⟨5,_⟩ => rfl, .halt⟩

/-- Only the output selection changes. The actual gate definitions
    and trace are exactly the ones priced below. -/
theorem sent (x s t : Bool) :
    ∃ q, run (start eval prover (fun _ => (.privateInput,x)))
        [.deliver .challenge s,.deliver .challenge t,.transmit] = some q ∧
      q.finished = true ∧ q.history.operations = 3 ∧
      q.history.sent = [target (x,s,t)] ∧
      q.history.outputs.map Fin.val = [if x then 5 else 4] ∧
      ∃ e : q.size = actual.size, ∀ g : actual.Gate,
        q.history.gate (g.cast e.symm) = actual.gate g ∧
        q.history.value (g.cast e.symm) = τ (x,s,t) g := by
  refine ⟨finish x s t,?_,rfl,rfl,?_,?_,rfl,?_⟩
  · cases x <;> rfl
  all_goals first
    | (intro g
       match g with
       | ⟨0,_⟩ | ⟨1,_⟩ | ⟨2,_⟩ | ⟨3,_⟩ | ⟨4,_⟩ | ⟨5,_⟩ => exact ⟨rfl,rfl⟩)
    | (cases x <;> cases s <;> cases t <;> rfl)

/-- A uniform source for each fixed x need not give a uniform source
    when x varies, even if the actual circuit has the same gates. -/
theorem location :
    (∀ x : Bool, Matches (fun w => w.1 = x) τ (fun w (_ : Unit) => target w)
      (· ∈ actual.computedGates) (fun _ => True)) ∧
    ¬Matches (fun _ => True) τ (fun w (_ : Unit) => target w)
      (fun _ => True) (fun _ => True) := by
  simp only [Matches,forall_const,true_and,Prod.forall]
  decide

theorem each (x : Bool) {u : Nat} :
    (initial ⟶[eval, (fun w => w.1 = x), u] τ ↔ (if x then 3 else 2) ≤ u) ∧
    (available ⟶[eval, (fun w => w.1 = x), u] τ ↔ (if x then 2 else 1) ≤ u) := by
  cases x <;> constructor
  · apply PoUW.price actual _ _ _ eval (fun w _ => valid w) _ [4,5] (by decide)
    all_goals simp only [Prod.forall,Sum.exists] <;> decide
  · apply PoUW.price actual _ _ _ eval (fun w _ => valid w) _ [5] (by decide)
    all_goals simp only [Prod.forall,Sum.exists] <;> decide
  · apply PoUW.price actual _ _ _ eval (fun w _ => valid w) _ [3,4,5] (by decide)
    all_goals simp only [Prod.forall,Sum.exists] <;> decide
  · apply PoUW.price actual _ _ _ eval (fun w _ => valid w) _ [3,4] (by decide)
    all_goals simp only [Prod.forall,Sum.exists] <;> decide

theorem joint {u : Nat} :
    (initial ⟶[eval, (fun _ => True), u] τ ↔ 3 ≤ u) ∧
    (available ⟶[eval, (fun _ => True), u] τ ↔ 3 ≤ u) := by
  constructor
  · apply PoUW.price actual _ _ _ eval (fun w _ => valid w) _ [3,4,5] (by decide)
    all_goals simp only [Prod.forall,Sum.exists] <;> decide
  · apply PoUW.price actual _ _ _ eval (fun w _ => valid w) _ [3,4,5] (by decide)
    all_goals simp only [Prod.forall,Sum.exists] <;> decide

/-- On this trace all splits of the same combined budget are equivalent. -/
theorem trade {c k : Nat} :
    initial ⟶[eval, (fun _ => True), c, k] τ ↔ 3 ≤ c+k := by
  rw [PoUW.trace_advice_iff actual _ _ _ (fun _ => .inl false) eval
    (fun w _ => valid w) (by simp only [Sum.exists,Prod.forall]; decide)]
  exact joint.1

/-- One position agrees for every private input, even when both salts vary.
    No one position agrees for both private inputs. The two nominated bits
    are distinct functions, yet even giving both fails to save a gate. -/
theorem changing_positions :
    let z := fun w (i : Bool) => τ w (if i then 5 else 4)
    let declared := fun w (i : Bool) => target w && (!i || w.1)
    (∀ x : Bool, ∃ i, ∀ s t, declared (x,s,t) i = z (x,s,t) i) ∧
    (¬∃ i, ∀ w, declared w i = z w i) ∧
    DistinctOn (fun _ => True) declared [false,true] ∧
    ((given actual τ z [false,true]) ⟶[eval,(fun _ => True),1] τ) ∧
    (¬ (given actual τ declared [false,true]) ⟶[eval,(fun _ => True),2] τ) := by
  intro z declared
  refine ⟨?_,?_,?_,?_,?_⟩
  · intro x
    exact ⟨x,by revert x; decide⟩
  · simp only [Prod.forall]; decide
  · simp only [DistinctOn,List.pairwise_cons,List.mem_singleton,
      List.not_mem_nil,forall_eq,forall_const,false_implies,true_and,Prod.exists]
    decide
  · refine rebuild_trace eval actual _ τ z _ [(4,false),(5,true)] rfl (by decide) ?_
    intro w _
    apply PoUW.replay_eq actual eval _ (τ w) (z w) (valid w)
    intro p hp
    simp only [List.mem_cons,List.not_mem_nil,or_false] at hp
    rcases hp with rfl | rfl <;> rfl
  · intro small
    have bound := small.lower [3,4,5] (by
      simp only [DistinctOn,List.pairwise_cons,List.mem_cons,List.not_mem_nil,
        forall_eq_or_imp,forall_const,false_implies,true_and,Prod.exists]
      decide) (by
        simp only [List.mem_cons,List.not_mem_nil,forall_eq_or_imp,false_implies,
          Sum.exists,Subtype.exists,Prod.forall]
        decide)
    exact (by decide : ¬3 ≤ 2) bound

end Verity.Example.Moving
