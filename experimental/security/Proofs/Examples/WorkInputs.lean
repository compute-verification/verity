import verity.circuits.Evaluation
import security.Proofs.Accounting.Compute.Trace
import evidence.Examples.Rounds.Matrix
import security.Proofs.Examples.Boolean
import security.Proofs.Unroll

/-! Vary a matrix operand and a private input while holding both
    circuits and the salt support fixed. The measured circuit is
    an arithmetic fragment. It excludes communication and proofs. -/
set_option autoImplicit false
namespace Verity.Example.WorkInputs
open Binary

/-- One salt bit changes the factor for the first row. -/
def salt (s : Bool) : Bits 8 := fun i => s && i == 0

/-- Rows of A are (1,0) and (2y,0). Both B columns are (1,0).
    The last eight bytes are formed and peeled products respectively. -/
def declared (y s : Bool) : Matrix.Trace := fun g =>
  if g.val = 2 then (if y then 2 else 0)
  else if g.val < 8 then (if g.val % 2 = 0 then 1 else 0)
  else if g.val < 10 then (if s then 8 else 5)
  else if g.val < 12 then (if y then 7 else 3)
  else if g.val < 14 then 1 else if y then 2 else 0

theorem tiles : Matrix.validTiles [0,1,2,3] = true ∧ Matrix.policy 4 2 = true ∧
    ∀ y s t, Pearl.checkTile (salt s) t (declared y s ∘ Matrix.ports t) = true := by
  decide

theorem equations (y s : Bool) (t : Fin 4) : Matrix.correct (salt s) t (declared y s) :=
  (Matrix.check_iff ..).mp (tiles.2.2 y s t)

/-- Inputs are two private data bits, a salt and the constant one.
    Gate 4 supplies the changed low bit of both formed products.
    Gates 5 and 6 retain a data parity and its salted version. -/
def actual : CircuitDescription Op where
  size := 7
  gate
    | ⟨0,_⟩ | ⟨1,_⟩ | ⟨2,_⟩ | ⟨3,_⟩ => .input
    | ⟨4,_⟩ => .apply .add (fun i => if i = 0 then 2 else 3)
    | ⟨5,_⟩ => .apply .add (fun i => if i = 0 then 0 else 1)
    | ⟨6,_⟩ => .apply .add (fun i => if i = 0 then 5 else 2)
  outputCount := 1
  output _ := 4

local instance : NeZero actual.size := ⟨by decide⟩

abbrev Data := Bool × Bool
abbrev Run := Data × Bool

def input (w : Run) (i : Fin 3) : Bool :=
  if i = 0 then w.1.1 else if i = 1 then w.1.2 else w.2

def raw (w : Run) (i : actual.Gate) :=
  if h : i.val < 3 then input w ⟨i.val,h⟩ else true

def τ (w : Run) : actual.Trace := fun g =>
  if g.val < 4 then raw w g else if g.val = 4 then w.2 ^^ true
  else if g.val = 5 then w.1.1 ^^ w.1.2 else (w.1.1 ^^ w.1.2) ^^ w.2

theorem evaluated (w : Run) : actual.evaluate eval (raw w) = τ w := by
  apply actual.evaluate_eq
  · intro i
    match i with
    | ⟨0,_⟩ | ⟨1,_⟩ | ⟨2,_⟩ | ⟨3,_⟩ => trivial
    | ⟨4,_⟩ | ⟨5,_⟩ | ⟨6,_⟩ => rfl
  · intro i h
    match i with
    | ⟨0,_⟩ | ⟨1,_⟩ | ⟨2,_⟩ | ⟨3,_⟩ => rfl
    | ⟨4,_⟩ | ⟨5,_⟩ | ⟨6,_⟩ => contradiction

abbrev Bit := Matrix.Gate × Fin 8
def bit (y s : Bool) (p : Bit) := (declared y s p.1).toNat.testBit p.2

/-- The decoder gets constants, the raw inputs and every declared bit. -/
abbrev Index := Bool ⊕ Fin 3 ⊕ Bit
def available (w : Run) : Index → Bool := Sum.elim id (Sum.elim (input w) (bit w.1.2 w.2))
def low : Index := .inr (.inr (Matrix.raw 0,0))

theorem low_bit (w : Run) : available w low = τ w 4 := by
  obtain ⟨⟨_,y⟩,s⟩ := w
  change bit y s (Matrix.raw 0,0) = (s ^^ true)
  cases y <;> cases s <;> decide

/-- Every declared bit is a constant, y, s or the complement of s.
    There is one fixed position for each, even when both inputs vary. -/
theorem bit_functions (p : Bit) :
    (∃ b, ∀ y s, bit y s p = b) ∨ (∀ y s, bit y s p = y) ∨
      (∀ y s, bit y s p = s) ∨ (∀ y s, bit y s p = (s ^^ true)) := by
  obtain ⟨g,i⟩ := p
  revert g i
  decide

private theorem valid (w : Run) (g : actual.Gate) : actual.correctAt eval (τ w) g := by
  rw [← evaluated]
  exact actual.evaluate_correct eval (raw w) g

def initial (w : Run) : Bool ⊕ Fin 3 → Bool := Sum.elim id (input w)

/-- The low bit of the first formed product saves one gate throughout.
    To show it is new, it suffices to vary the salt at x = y = 0. -/
theorem stable :
    let bits := fun (w : Run) => bit w.1.2 w.2
    (PoUW.missing actual (fun _ => True) (fun w => Sum.elim (initial w) (bits w)) τ).length + 1 ≤
      (PoUW.missing actual (fun _ => True) initial τ).length := by
  apply PoUW.across_inputs actual _ _ _ _ (fun w => w.1 = (false,false))
    (fun _ _ => trivial) [(Matrix.raw 0,0)]
  · intro j hj
    refine ⟨4,trivial,fun w _ => ?_⟩
    obtain rfl : j = (Matrix.raw 0,0) := by simpa using hj
    exact (low_bit w).symm
  · intro j hj
    obtain rfl : j = (Matrix.raw 0,0) := by simpa using hj
    simp only [Prod.forall,Sum.exists]
    decide
  · exact List.pairwise_singleton _ _

/-- Price the exact same trace with raw inputs alone and then with
    the entire declaration. Each list names the first gate producing
    each missing function. No gate is needed for its later copies. -/
theorem each (d : Data) {u : Nat} :
    (initial ⟶[eval, (fun w => w.1 = d), u] τ ↔ 1 ≤ u) ∧
    (available ⟶[eval, (fun w => w.1 = d), u] τ ↔ 0 ≤ u) := by
  constructor
  · apply PoUW.price actual _ _ _ eval (fun w _ => valid w) _ [4] (by decide)
    all_goals
      obtain ⟨x,y⟩ := d
      revert x y
      simp only [Prod.forall,Sum.exists] <;> decide
  · apply PoUW.price actual _ _ _ eval (fun w _ => valid w) _ [] (by decide)
    all_goals
      obtain ⟨x,y⟩ := d
      revert x y
      simp only [Prod.forall,Prod.exists,Sum.exists] <;> decide

theorem operand {u : Nat} :
    (initial ⟶[eval, (fun w => w.1.1 = false), u] τ ↔ 2 ≤ u) ∧
    (available ⟶[eval, (fun w => w.1.1 = false), u] τ ↔ 1 ≤ u) := by
  constructor
  · apply PoUW.price actual _ _ _ eval (fun w _ => valid w) _ [4,6] (by decide)
    all_goals simp only [Prod.forall,Sum.exists] <;> decide
  · apply PoUW.price actual _ _ _ eval (fun w _ => valid w) _ [6] (by decide)
    all_goals simp only [Prod.forall,Prod.exists,Sum.exists] <;> decide

theorem joint {u : Nat} :
    (initial ⟶[eval, (fun _ => True), u] τ ↔ 3 ≤ u) ∧
    (available ⟶[eval, (fun _ => True), u] τ ↔ 2 ≤ u) := by
  constructor
  · apply PoUW.price actual _ _ _ eval (fun w _ => valid w) _ [4,5,6] (by decide)
    all_goals simp only [Prod.forall,Sum.exists] <;> decide
  · apply PoUW.price actual _ _ _ eval (fun w _ => valid w) _ [5,6] (by decide)
    all_goals simp only [Prod.forall,Prod.exists,Sum.exists] <;> decide

end Verity.Example.WorkInputs

/-! A second example isolates an input-dependent choice of source.
    The private input x is fixed before two fresh bits s and t.
    The required bit is s AND t. One computed position holds it
    across all four salts for each x. The position depends on x. -/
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
    (∀ x : Bool, PoUW.Matches (fun w => w.1 = x) τ (fun w (_ : Unit) => target w)
      (· ∈ actual.computedGates) (fun _ => True)) ∧
    ¬PoUW.Matches (fun _ => True) τ (fun w (_ : Unit) => target w)
      (fun _ => True) (fun _ => True) := by
  simp only [PoUW.Matches,forall_const,true_and,Prod.forall]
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
    PoUW.DistinctOn (fun _ => True) declared [false,true] ∧
    ((given actual τ z [false,true]) ⟶[eval,(fun _ => True),1] τ) ∧
    (¬ (given actual τ declared [false,true]) ⟶[eval,(fun _ => True),2] τ) := by
  intro z declared
  refine ⟨?_,?_,?_,?_,?_⟩
  · intro x
    exact ⟨x,by revert x; decide⟩
  · simp only [Prod.forall]; decide
  · simp only [PoUW.DistinctOn,List.pairwise_cons,List.mem_singleton,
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
      simp only [PoUW.DistinctOn,List.pairwise_cons,List.mem_cons,List.not_mem_nil,
        forall_eq_or_imp,forall_const,false_implies,true_and,Prod.exists]
      decide) (by
        simp only [List.mem_cons,List.not_mem_nil,forall_eq_or_imp,false_implies,
          Sum.exists,Subtype.exists,Prod.forall]
        decide)
    exact (by decide : ¬3 ≤ 2) bound

end Verity.Example.Moving

namespace Verity.Example.ResultBits
open Rounds.Examples.Matrix

-- The low result bit in each of the four published rows.
def low (x : Store.Data) (i : Fin 4) : Bool :=
  (roots x)[128 + 16*i.val]'(by have size : (roots x).length = 192 := rfl; omega)

def isolate (i : Fin 4) : Store.Data := fun j =>
  bits (if j == Pearl.inputs i 0 || j == Pearl.inputs i 2 then 1 else 0)

/-- The four commitments have different addresses. With these operands
the four low bits are all one, independently of the PoUW salt. -/
theorem fixed : ∀ i, low data i = true := by decide +kernel

theorem salt_only : ¬ PoUW.DistinctOn (fun _ : Bits 8 => True) (fun _ => low data) batch.positions := by
  intro h
  change List.Pairwise _ ((0 : Fin 4) :: [1,2,3]) at h
  obtain ⟨_,_,ne⟩ := (List.pairwise_cons.mp h).1 1 (by simp)
  exact ne ((fixed 0).trans (fixed 1).symm)

/-- Varying both operands lets one product differ from all others.
This verifies separation alone. It does not locate computed gates. -/
theorem varying_operands : PoUW.DistinctOn (fun _ : Store.Data => True) low batch.positions := by
  have sep : ∀ i j : Fin 4, i ≠ j → low (isolate i) i ≠ low (isolate i) j := by decide +kernel
  have nodup : batch.positions.Nodup := List.nodup_finRange _
  exact List.Pairwise.imp (fun {i j} h => ⟨isolate i,trivial,sep i j h⟩) nodup

end Verity.Example.ResultBits
