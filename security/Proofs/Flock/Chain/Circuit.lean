import Definitions.Core.Boolean
import Mathlib.Data.Finset.Sort
import Mathlib.Data.Fin.VecNotation
import verity.circuits.Description

/-!
# The circuit Flock's verifier parses, in the experimental gate language

Flock's lowering (`Definitions.Flock.Lowering`) is stated over `Verity.Boolean.Circuit`, whose gates are
`and`, `xor`, `not` and the row `(⊕ a) ∧ (⊕ b)`. The relation of an argument for one circuit
(`Verity.Security.CircuitStatement`) reads a `CircuitDescription`. `toDescription C` is `C` in that
language: the same gates in the same order, each reading the same sources, with `BoolOp.eval` the
gates' meaning. `correctAt_iff` says a gate is correct in one language exactly when it is in the other.
-/

set_option autoImplicit false

namespace FlockChain

open Verity

/-- The deployed gates by arity. A row reads its `a` sources, then its `b` sources. -/
inductive BoolOp : Nat → Type
  | and : BoolOp 2
  | xor : BoolOp 2
  | not : BoolOp 1
  | row (a b : Nat) : BoolOp (a + b)

/-- What a deployed gate computes from its sources' values (`Verity.Boolean.Op.apply`). -/
def BoolOp.eval : {n : Nat} → BoolOp n → (Fin n → Bool) → Bool
  | _, .and, v => v 0 && v 1
  | _, .xor, v => Bool.xor (v 0) (v 1)
  | _, .not, v => !v 0
  | _, .row a b, v =>
      Boolean.xorSum (List.finRange a) (fun i => v (Fin.castAdd b i)) &&
        Boolean.xorSum (List.finRange b) (fun i => v (Fin.natAdd a i))

/-- A deployed operation at gate index `g`, every argument below `g`, as a gate of the description. -/
def ofOp {N : Nat} (g : Nat) : (o : Boolean.Op N) → (∀ x ∈ o.args, x < g) → Gate BoolOp g
  | .input, _ => .input
  | .and a b, h => .apply BoolOp.and
      ![⟨a, h a (by simp [Boolean.Op.args])⟩, ⟨b, h b (by simp [Boolean.Op.args])⟩]
  | .xor a b, h => .apply BoolOp.xor
      ![⟨a, h a (by simp [Boolean.Op.args])⟩, ⟨b, h b (by simp [Boolean.Op.args])⟩]
  | .not a, h => .apply BoolOp.not ![⟨a, h a (by simp [Boolean.Op.args])⟩]
  | .row a b, h => .apply (BoolOp.row a.length b.length) fun i =>
      ⟨((a ++ b).get (i.cast (List.length_append).symm)).val,
        h _ (by simp only [Boolean.Op.args]; exact List.get_mem _ _)⟩

/-- **The deployed circuit as a description**: its gates in order, its outputs in increasing order. -/
noncomputable def toDescription (C : Boolean.Circuit) : CircuitDescription BoolOp where
  size := C.N
  gate g := ofOp g.val (C.op g) fun x hx => C.topo g x hx
  outputCount := C.outputs.card
  output i := C.outputs.orderEmbOfFin rfl i

theorem xorSum_ofFn_get {N : Nat} (l : List (Fin N)) (v : Fin N → Bool) :
    Boolean.xorSum (List.finRange l.length) (fun i => v (l.get i)) = Boolean.xorSum l v := by
  unfold Boolean.xorSum
  congr 1
  have e : (List.finRange l.length).map l.get = l := List.ext_getElem (by simp) (by simp)
  conv_rhs => rw [← e]
  rw [List.map_map]
  rfl

theorem row_eval {N : Nat} (a b : List (Fin N)) (v : Fin N → Bool) :
    BoolOp.eval (BoolOp.row a.length b.length)
        (fun i => v ((a ++ b).get (i.cast (List.length_append).symm))) =
      (Boolean.xorSum a v && Boolean.xorSum b v) := by
  simp only [BoolOp.eval]
  congr 1
  · rw [← xorSum_ofFn_get a v]
    congr 1
    funext i
    congr 1
    simp [List.get_eq_getElem, List.getElem_append_left]
  · rw [← xorSum_ofFn_get b v]
    congr 1
    funext i
    congr 1
    simp [List.get_eq_getElem, List.getElem_append_right]

/-- What `CircuitDescription.correctAt` asks of one gate, as a function of the gate. -/
def gateHolds {N g : Nat} (τ : Fin N → Bool) (vg : Bool) (cast : Fin g → Fin N) : Gate BoolOp g → Prop
  | .input => True
  | .apply op source => vg = BoolOp.eval op fun i => τ (cast (source i))

/-- Whether a gate computes, as a function of the gate. -/
def gateComputed {g : Nat} : Gate BoolOp g → Bool
  | .input => false
  | .apply .. => true

/-- A gate built from a deployed operation is correct exactly when, unless it is an input, its value is
the operation applied to the values it reads. -/
theorem ofOp_correct {N : Nat} {g : Nat} (o : Boolean.Op N) (h : ∀ x ∈ o.args, x < g)
    (τ : Fin N → Bool) (vg : Bool) (cast : Fin g → Fin N) (hcast : ∀ x : Fin g, (cast x).val = x.val) :
    gateHolds τ vg cast (ofOp g o h) ↔ (o.isInput = false → vg = o.apply τ) := by
  have hc : ∀ (x : Fin N) (hx : x.val < g), cast ⟨x.val, hx⟩ = x := fun x hx => Fin.ext (hcast _)
  cases o with
  | input => simp [ofOp, gateHolds, Boolean.Op.isInput]
  | and a b => simp [ofOp, gateHolds, Boolean.Op.isInput, Boolean.Op.apply, BoolOp.eval, hc]
  | xor a b => simp [ofOp, gateHolds, Boolean.Op.isInput, Boolean.Op.apply, BoolOp.eval, hc]
  | not a => simp [ofOp, gateHolds, Boolean.Op.isInput, Boolean.Op.apply, BoolOp.eval, hc]
  | row a b =>
      simp only [ofOp, gateHolds, Boolean.Op.isInput, Boolean.Op.apply, forall_const, hc]
      rw [row_eval]

theorem ofOp_computed {N : Nat} {g : Nat} (o : Boolean.Op N) (h : ∀ x ∈ o.args, x < g) :
    gateComputed (ofOp g o h) = !o.isInput := by
  cases o <;> rfl

/-- **A gate is correct in the description exactly when it is in the deployed circuit.** -/
theorem correctAt_iff (C : Boolean.Circuit) (τ : Fin C.N → Bool) (g : Fin C.N) :
    (toDescription C).correctAt BoolOp.eval τ g ↔ ((C.op g).isInput = false → τ g = (C.op g).apply τ) := by
  have e : (toDescription C).correctAt BoolOp.eval τ g =
      gateHolds τ (τ g) (fun x => x.castLE (Nat.le_of_lt g.isLt)) ((toDescription C).gate g) := by
    unfold CircuitDescription.correctAt gateHolds
    cases (toDescription C).gate g <;> rfl
  rw [e]
  exact ofOp_correct (C.op g) _ τ (τ g) _ fun _ => rfl

/-- The gates the description computes are the deployed circuit's non-input gates. -/
theorem computed_iff (C : Boolean.Circuit) (g : Fin C.N) :
    (toDescription C).computed g = !(C.op g).isInput := by
  have e : (toDescription C).computed g = gateComputed ((toDescription C).gate g) := by
    unfold CircuitDescription.computed gateComputed
    cases (toDescription C).gate g <;> rfl
  rw [e]
  exact ofOp_computed (C.op g) _

end FlockChain
